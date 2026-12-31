//! The backend/device contract every hardware backend implements.
//!
//! Model: a device owns a table of buffers addressed by opaque
//! [`BufferHandle`]s and an in-order queue. The runtime moves data only via
//! `write`/`read` (host staging) and launches only via `submit`; there is no
//! implicit cross-device sharing, so every cross-device move is an explicit,
//! priced transfer (Phase 0 ruling N2: data moves are never free).
//!
//! Submission is asynchronous: `submit` enqueues and returns a [`Ticket`];
//! `wait` blocks (with a deadline) for the [`Completion`], which echoes the
//! [`Generation`] the work was submitted under. A backend that cannot run
//! asynchronously natively must still return from `submit` promptly (use an
//! internal queue thread) so that the executor's deadline applies; see
//! ARCHITECTURE.md section 3.
//!
//! Construction rule (frozen API): `DeviceInfo`, `DeviceCaps` and
//! `Completion` are `#[non_exhaustive]`. Backends build them with
//! [`DeviceInfo::new`], [`DeviceCaps::default`] and [`Completion::new`] and
//! then assign fields; never with struct literals.

use crate::error::{Error, Result};
use crate::op::{Dims, Op, OpKind, OpSet};
use crate::types::{BackendKind, BufferHandle, DeviceKind, Generation, Seconds, Ticket};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// Static description of a device, reported by the backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DeviceInfo {
    pub backend: BackendKind,
    pub kind: DeviceKind,
    /// Human-readable model name, e.g. "Apple M4".
    pub name: String,
    /// Vendor string, e.g. "Apple", "NVIDIA".
    pub vendor: String,
    /// Backend-local ordinal (e.g. CUDA device index).
    pub ordinal: u32,
    /// Stable vendor id when known (NVIDIA `GPU-…` UUID, Metal registryID).
    #[serde(default)]
    pub uuid: Option<String>,
    /// Normalized identity of the *physical* adapter, used to de-duplicate
    /// one GPU seen through several APIs (CUDA + Vulkan + D3D12). Format:
    /// `pci:DDDD:BB:DD.F` (lower-case hex PCI address) when known, else
    /// `luid:<hex>` (Windows adapter LUID), else `uuid:<lower-case uuid>`.
    /// `None` = never merged with another device.
    #[serde(default)]
    pub physical_id: Option<String>,
    /// Driver / API version string when known (ComputeMesh `GpuInfo.driver`).
    #[serde(default)]
    pub driver: Option<String>,
    /// Compute capability / architecture string when known (e.g. "8.9",
    /// "gfx1100", "apple9"); ComputeMesh `GpuInfo.compute_capability`.
    #[serde(default)]
    pub compute_capability: Option<String>,
    /// Device-visible memory in bytes (unified memory: the shared pool).
    pub memory_bytes: u64,
    /// True when host and device share physical memory (Apple Silicon).
    /// Transfers are still explicit and priced.
    pub unified_memory: bool,
    pub caps: DeviceCaps,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DeviceCaps {
    pub ops: OpSet,
    pub max_buffer_bytes: u64,
    /// Completions carry device-side (GPU timestamp) durations.
    pub device_timestamps: bool,
    /// `submit` returns before the work finishes.
    pub async_submit: bool,
    /// Rough peak compute in GFLOP/s, used only to seed the cost model
    /// before calibration. 0 when unknown.
    pub peak_gflops_hint: f64,
    /// Rough device memory bandwidth in GB/s (seed only). 0 when unknown.
    pub mem_bandwidth_gbs_hint: f64,
}

impl Default for DeviceCaps {
    /// Every portable op, unbounded buffers, no timestamps, async submit,
    /// no performance hints. Backends adjust fields after construction.
    fn default() -> Self {
        DeviceCaps {
            ops: OpSet::all(),
            max_buffer_bytes: u64::MAX,
            device_timestamps: false,
            async_submit: true,
            peak_gflops_hint: 0.0,
            mem_bandwidth_gbs_hint: 0.0,
        }
    }
}

impl DeviceInfo {
    /// The only supported constructor. Optional fields start as `None`,
    /// `memory_bytes = 0`, `unified_memory = false`,
    /// `caps = DeviceCaps::default()`; assign the rest afterwards.
    pub fn new(
        backend: BackendKind,
        kind: DeviceKind,
        name: impl Into<String>,
        vendor: impl Into<String>,
        ordinal: u32,
    ) -> DeviceInfo {
        DeviceInfo {
            backend,
            kind,
            name: name.into(),
            vendor: vendor.into(),
            ordinal,
            uuid: None,
            physical_id: None,
            driver: None,
            compute_capability: None,
            memory_bytes: 0,
            unified_memory: false,
            caps: DeviceCaps::default(),
        }
    }

    /// Stable identity across processes (persisted cost-model fits):
    /// `<backend>|<physical_id or uuid or "-">|<name>`.
    pub fn stable_key(&self) -> String {
        let id = self
            .physical_id
            .as_deref()
            .or(self.uuid.as_deref())
            .unwrap_or("-");
        format!("{}|{}|{}", self.backend.name(), id, self.name)
    }
}

/// One kernel launch inside a submission.
#[derive(Debug, Clone, PartialEq)]
pub struct Launch {
    pub op: Op,
    pub dims: Dims,
    /// Input buffers, in op order (see [`crate::op`] table).
    pub inputs: Vec<BufferHandle>,
    pub output: BufferHandle,
}

impl Launch {
    pub fn kind(&self) -> OpKind {
        self.op.kind()
    }
}

/// A batch of launches executed in order on one device queue.
#[derive(Debug, Clone, PartialEq)]
pub struct Submission {
    pub generation: Generation,
    pub launches: Vec<Launch>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CompletionStatus {
    Ok,
    Failed(Error),
}

/// Result of one submission.
///
/// Durations cover the whole submission. Rule (v0.1): whenever the executor
/// needs a per-op cost observation it submits exactly ONE launch per
/// submission, so `duration()` is attributable to that launch. Multi-launch
/// submissions are observed only as a whole (not fed to `observe_compute`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Completion {
    pub ticket: Ticket,
    /// Echo of `Submission::generation`.
    pub generation: Generation,
    pub status: CompletionStatus,
    /// Device-measured execution time (GPU timestamps) when available.
    pub device_time: Option<Seconds>,
    /// Host wall time from submit to completion observed by the backend.
    pub host_time: Seconds,
}

impl Completion {
    /// The only supported constructor for backends.
    pub fn new(
        ticket: Ticket,
        generation: Generation,
        status: CompletionStatus,
        device_time: Option<Seconds>,
        host_time: Seconds,
    ) -> Completion {
        Completion {
            ticket,
            generation,
            status,
            device_time,
            host_time,
        }
    }
    pub fn is_ok(&self) -> bool {
        matches!(self.status, CompletionStatus::Ok)
    }
    /// Preferred duration for cost-model observations.
    pub fn duration(&self) -> Seconds {
        self.device_time.unwrap_or(self.host_time)
    }
}

/// One compute device. Implementations must be thread-safe: the executor
/// may call any method from any thread, concurrently.
///
/// Ordering contract (the executor enforces the caller side):
/// * `write` and `read` are host-immediate copies, NOT ordered against the
///   queue. The caller guarantees that no in-flight submission reads or
///   writes `buf` during a `write`, and that every submission writing `buf`
///   has already completed (been waited on) before a `read`.
/// * Submissions on one device execute in submission order.
/// * After a device is quarantined the executor never calls `synchronize`
///   or `write` on it again during that run. Its buffers go to a
///   deferred-free list, and `free` is called only when none of its work is
///   outstanding: at the end of the same run if nothing was in flight or all
///   of it came back, else in a later run or on restore. `abandon` is called
///   for every ticket given up on.
/// * An `is_device_fault()` error (device error or timeout) or an
///   `OutOfMemory`, from `wait` itself or from `free`, says that the memory
///   may still be in use: the executor keeps the buffer and calls again
///   later. Any other error says that the ticket or buffer is unknown: the
///   executor forgets it, and frees the memory an unknown ticket could use.
/// * `wait` should not return `OutOfMemory`; the executor takes it for a
///   device fault. A launch that ran out of memory is a completion with
///   status `Failed(OutOfMemory)`.
pub trait Device: Send + Sync {
    fn info(&self) -> &DeviceInfo;

    fn supports(&self, op: OpKind) -> bool {
        self.info().caps.ops.contains(op)
    }

    /// Allocate `bytes` of device memory (contents undefined).
    fn alloc(&self, bytes: u64) -> Result<BufferHandle>;

    /// Release a buffer. Freeing an unknown handle is an error.
    fn free(&self, buf: BufferHandle) -> Result<()>;

    /// Host -> device copy into `buf` at byte `offset`. Host-immediate and
    /// blocking; returns once the data is visible to later submissions.
    /// Precondition: no in-flight reader or writer of `buf`.
    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()>;

    /// Device -> host copy from `buf` at byte `offset`. Host-immediate and
    /// blocking. Precondition: every submission writing `buf` has already
    /// completed (the executor waited on it). Must NOT wait on unrelated
    /// queued work, and must not block indefinitely on a hung queue.
    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()>;

    /// Enqueue a submission. Must return `Err(Unsupported)` (not panic) for
    /// ops the device lacks.
    fn submit(&self, work: Submission) -> Result<Ticket>;

    /// Wait for a submission's completion, up to `timeout`. Returns
    /// `Err(Error::Timeout)` when the deadline passes; the ticket stays
    /// outstanding and may still complete later (the executor treats such a
    /// late completion as stale).
    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion>;

    /// Block until the queue is idle (best effort; used at shutdown of a
    /// healthy device only).
    fn synchronize(&self) -> Result<()>;

    /// The executor gave up on `ticket` (timeout / quarantine). Backends may
    /// release bookkeeping for it; they must not free buffers it may still
    /// write. A later `wait` on an abandoned ticket may still return its
    /// real (stale-generation) completion. Default: no-op.
    fn abandon(&self, _ticket: Ticket) {}
}

/// A backend family. `probe` enumerates usable devices or reports cleanly
/// that the driver is missing.
pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;

    /// Probe the driver and enumerate devices. Must return
    /// `Err(Error::Unavailable { .. })` — never panic — when the driver,
    /// loader library or hardware is absent, or when the backend is not
    /// compiled for this platform.
    fn probe(&self) -> Result<Vec<Arc<dyn Device>>>;

    /// Short human description (driver / API version when known).
    fn describe(&self) -> String {
        self.kind().name().to_string()
    }
}

/// Helpers shared by backend implementations.
pub mod helpers {
    use super::*;

    /// Reinterpret an f32 slice as bytes.
    pub fn f32_bytes(v: &[f32]) -> &[u8] {
        // SAFETY: f32 has no padding and any byte pattern is a valid u8.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
    }

    /// Reinterpret a mutable f32 slice as bytes.
    pub fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
        // SAFETY: as above; every byte pattern is a valid f32 bit pattern.
        unsafe {
            std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v))
        }
    }

    /// Check a launch is supported, returning `Error::Unsupported` otherwise.
    pub fn check_supported(info: &DeviceInfo, launch: &Launch) -> Result<()> {
        if info.caps.ops.contains(launch.kind()) {
            Ok(())
        } else {
            Err(Error::Unsupported(format!(
                "{} on {} ({})",
                launch.kind().name(),
                info.name,
                info.backend
            )))
        }
    }
}
