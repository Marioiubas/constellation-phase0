//! Backend registry. Core cannot depend on backend crates, so the set of
//! compiled backends is assembled by `constellation_ffi::default_registry()`
//! (used by the FFI, Python and CLI layers) or by hand in tests.

use crate::device::{Backend, Device};
use crate::error::Error;
use crate::types::{BackendKind, DeviceId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Default)]
pub struct BackendRegistry {
    backends: Vec<Box<dyn Backend>>,
}

/// Outcome of probing one backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendStatus {
    pub kind: BackendKind,
    pub available: bool,
    /// Device count when available; 0 otherwise.
    pub devices: usize,
    /// Driver description when available, the `Unavailable` reason otherwise.
    pub detail: String,
}

/// A probed device with its runtime-assigned id.
#[derive(Clone)]
pub struct DeviceSlot {
    pub id: DeviceId,
    pub device: Arc<dyn Device>,
}

impl std::fmt::Debug for DeviceSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSlot")
            .field("id", &self.id)
            .field("name", &self.device.info().name)
            .field("backend", &self.device.info().backend)
            .finish()
    }
}

impl BackendRegistry {
    pub fn new() -> BackendRegistry {
        BackendRegistry::default()
    }

    /// Add a backend. A later backend of the same kind replaces the earlier.
    pub fn register(&mut self, backend: Box<dyn Backend>) -> &mut Self {
        let k = backend.kind();
        self.backends.retain(|b| b.kind() != k);
        self.backends.push(backend);
        self
    }

    pub fn with(mut self, backend: Box<dyn Backend>) -> Self {
        self.register(backend);
        self
    }

    pub fn kinds(&self) -> Vec<BackendKind> {
        self.backends.iter().map(|b| b.kind()).collect()
    }

    pub fn backends(&self) -> &[Box<dyn Backend>] {
        &self.backends
    }

    /// Probe every backend with the default alias preference
    /// ([`DEFAULT_PREFERENCE`]). See [`BackendRegistry::probe_all_with`].
    pub fn probe_all(&self, only: Option<&[BackendKind]>) -> (Vec<DeviceSlot>, Vec<BackendStatus>) {
        self.probe_all_with(only, &DEFAULT_PREFERENCE)
    }

    /// Probe every backend. Unavailable backends are reported in the status
    /// list, never as an error. One physical adapter seen through several
    /// APIs (equal `DeviceInfo::physical_id`) is kept ONCE, through the
    /// backend that comes first in `preference` (kinds absent from
    /// `preference` rank after it, in registration order); the dropped
    /// aliases are listed in that backend's `BackendStatus::detail` as
    /// `"; alias of <kept backend> <name> (<physical_id>)"`. Device ids are
    /// assigned densely in registration order after de-duplication,
    /// optionally filtered to `only` kinds.
    pub fn probe_all_with(
        &self,
        only: Option<&[BackendKind]>,
        preference: &[BackendKind],
    ) -> (Vec<DeviceSlot>, Vec<BackendStatus>) {
        let rank = |k: BackendKind| {
            preference
                .iter()
                .position(|p| *p == k)
                .unwrap_or(preference.len())
        };
        let mut probed: Vec<(BackendKind, Vec<Arc<dyn Device>>)> = Vec::new();
        let mut status = Vec::new();
        for b in &self.backends {
            let k = b.kind();
            if let Some(f) = only
                && !f.contains(&k)
            {
                continue;
            }
            match b.probe() {
                Ok(devs) => {
                    status.push(BackendStatus {
                        kind: k,
                        available: !devs.is_empty(),
                        devices: devs.len(),
                        detail: if devs.is_empty() {
                            "driver present, no devices".into()
                        } else {
                            b.describe()
                        },
                    });
                    probed.push((k, devs));
                }
                Err(e) => status.push(BackendStatus {
                    kind: k,
                    available: false,
                    devices: 0,
                    detail: match e {
                        Error::Unavailable { reason, .. } => reason,
                        other => other.to_string(),
                    },
                }),
            }
        }
        // Winner per physical id: lowest preference rank, then first seen.
        let mut winner: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
        for (bi, (k, devs)) in probed.iter().enumerate() {
            for (di, d) in devs.iter().enumerate() {
                if let Some(pid) = &d.info().physical_id {
                    let cand = (rank(*k), bi, di);
                    winner
                        .entry(pid.clone())
                        .and_modify(|w| {
                            if cand < *w {
                                *w = cand
                            }
                        })
                        .or_insert(cand);
                }
            }
        }
        let mut slots = Vec::new();
        for (bi, (k, devs)) in probed.iter().enumerate() {
            for (di, d) in devs.iter().enumerate() {
                let keep = match &d.info().physical_id {
                    None => true,
                    Some(pid) => {
                        let w = winner[pid];
                        if (w.1, w.2) == (bi, di) {
                            true
                        } else {
                            let kept = &probed[w.1].1[w.2];
                            if let Some(st) = status.iter_mut().find(|s| s.kind == *k) {
                                st.devices = st.devices.saturating_sub(1);
                                st.detail.push_str(&format!(
                                    "; alias of {} {} ({pid})",
                                    kept.info().backend,
                                    kept.info().name
                                ));
                            }
                            false
                        }
                    }
                };
                if keep {
                    slots.push(DeviceSlot {
                        id: DeviceId(slots.len() as u32),
                        device: Arc::clone(d),
                    });
                }
            }
        }
        (slots, status)
    }
}

/// Default alias preference: native compute APIs before portable ones.
pub const DEFAULT_PREFERENCE: [BackendKind; 7] = [
    BackendKind::Cuda,
    BackendKind::Hip,
    BackendKind::LevelZero,
    BackendKind::Metal,
    BackendKind::Vulkan,
    BackendKind::D3d12,
    BackendKind::Cpu,
];
