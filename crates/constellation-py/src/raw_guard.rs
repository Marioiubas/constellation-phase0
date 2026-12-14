//! In-flight protection for the raw Python `Device` API.
//!
//! The backends' `Device` contract says nobody frees, writes or reads a
//! buffer an in-flight submission uses (GPU backends rely on it in their
//! `unsafe` code). Python callers are not trusted to honour that, so every
//! raw call goes through a [`RawGuard`], shared by all `Device` objects of
//! one runtime device:
//! * only handles allocated through the raw API may be used (runtime-owned
//!   executor buffers are unreachable from Python);
//! * buffers used by a running launch are busy: free/write/read refuse them;
//! * buffers used by a launch whose wait failed (timeout -> abandoned) are
//!   poisoned until a later poll sees that launch complete.

use constellation_core::{Device, Error, Result, Ticket};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

#[derive(Default)]
struct State {
    /// handle -> allocation size in bytes
    owned: HashMap<u64, u64>,
    busy: HashMap<u64, u32>,
    poisoned: HashSet<u64>,
    abandoned: Vec<(Ticket, Vec<u64>)>,
}

#[derive(Default)]
pub struct RawGuard {
    state: Mutex<State>,
}

impl RawGuard {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Poll abandoned launches; unpoison the buffers of those that finished.
    fn reclaim(st: &mut State, dev: &dyn Device) {
        if st.abandoned.is_empty() {
            return;
        }
        let mut still = Vec::new();
        for (t, bufs) in std::mem::take(&mut st.abandoned) {
            match dev.wait(t, Duration::ZERO) {
                Err(e) if e.is_device_fault() => still.push((t, bufs)),
                _ => {}
            }
        }
        st.poisoned = still.iter().flat_map(|(_, b)| b.iter().copied()).collect();
        st.abandoned = still;
    }

    fn check(st: &State, h: u64) -> Result<()> {
        if !st.owned.contains_key(&h) {
            return Err(Error::InvalidArgument(format!(
                "buffer {h} was not allocated through this device's raw API"
            )));
        }
        if st.poisoned.contains(&h) {
            return Err(Error::InvalidArgument(format!(
                "buffer {h} is still used by an abandoned (timed-out) launch"
            )));
        }
        if st.busy.get(&h).is_some_and(|n| *n > 0) {
            return Err(Error::InvalidArgument(format!(
                "buffer {h} is used by a launch in progress"
            )));
        }
        Ok(())
    }

    pub fn alloc(&self, dev: &dyn Device, bytes: u64) -> Result<u64> {
        let h = dev.alloc(bytes)?.0;
        self.lock().owned.insert(h, bytes);
        Ok(h)
    }

    /// Run `f` on an owned, idle buffer (the guard is held during `f`, so
    /// no launch can start using it meanwhile). `release` drops ownership
    /// when `f` succeeds (free). `f` receives the buffer's byte size.
    pub fn with<T>(
        &self,
        dev: &dyn Device,
        h: u64,
        release: bool,
        f: impl FnOnce(u64) -> Result<T>,
    ) -> Result<T> {
        let mut st = self.lock();
        Self::reclaim(&mut st, dev);
        Self::check(&st, h)?;
        let size = st.owned.get(&h).copied().unwrap_or(0);
        let v = f(size)?;
        if release {
            st.owned.remove(&h);
        }
        Ok(v)
    }

    /// Mark `bufs` busy for a launch (all must be owned and usable).
    pub fn begin(&self, dev: &dyn Device, bufs: &[u64]) -> Result<()> {
        let mut st = self.lock();
        Self::reclaim(&mut st, dev);
        for &h in bufs {
            if !st.owned.contains_key(&h) || st.poisoned.contains(&h) {
                return Self::check(&st, h);
            }
        }
        for &h in bufs {
            *st.busy.entry(h).or_default() += 1;
        }
        Ok(())
    }

    /// End a launch. `abandoned`: the ticket whose wait failed (its
    /// buffers stay poisoned until it is seen complete).
    pub fn end(&self, bufs: &[u64], abandoned: Option<Ticket>) {
        let mut st = self.lock();
        for &h in bufs {
            if let Some(n) = st.busy.get_mut(&h) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    st.busy.remove(&h);
                }
            }
        }
        if let Some(t) = abandoned {
            st.poisoned.extend(bufs.iter().copied());
            st.abandoned.push((t, bufs.to_vec()));
        }
    }
}
