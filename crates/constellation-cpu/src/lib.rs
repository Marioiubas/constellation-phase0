//! CPU backend: one real multi-threaded host device, plus optional
//! *virtual* CPU devices that execute the same reference kernels but are
//! throttled by a slowdown factor (sleep-padded to `slowdown x` the real
//! time), to exercise heterogeneous scheduling with dissimilar devices on a
//! single machine. Virtual devices report `DeviceKind::Virtual`.
//!
//! Every device runs an internal queue thread (`async_submit = true`,
//! `wait` is a Condvar with a deadline) and executes the multi-threaded
//! kernels in [`kernels`], which follow `constellation_core::reference`
//! semantics exactly (see that module for the determinism policy). This is
//! the correctness reference backend and is exercised on real hardware by
//! this crate's tests.

pub mod device;
pub mod host;
pub mod kernels;

pub use device::{CpuDevice, CpuDeviceOptions};
pub use kernels::{WorkSplit, set_high_qos, set_work_split, work_split};

use constellation_core::{Backend, BackendKind, Device, Error, Result};
use std::sync::Arc;
use std::time::Duration;

/// One throttled virtual CPU device.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualCpuSpec {
    pub name: String,
    /// >= 1.0; 3.0 means three times slower than the real CPU device.
    pub slowdown: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CpuConfig {
    /// Worker threads for the real CPU device (0 = available parallelism).
    pub threads: usize,
    /// Expose the real CPU device (false = only virtual devices).
    pub real_device: bool,
    pub virtual_devices: Vec<VirtualCpuSpec>,
}

impl Default for CpuConfig {
    fn default() -> Self {
        CpuConfig {
            threads: 0,
            real_device: true,
            virtual_devices: Vec::new(),
        }
    }
}

impl CpuConfig {
    /// Parse a virtual-CPU spec: a comma list of slowdown factors with
    /// optional names, e.g. `"2,4"`, `"slow:4,slower:8x"`. Empty string =
    /// no virtual devices. Malformed items are an `InvalidArgument` error.
    /// Used by `CONSTELLATION_VIRTUAL_CPUS`, the C ABI
    /// (`cst_context_options.virtual_cpus`), Python and the CLI.
    pub fn parse(spec: &str) -> Result<CpuConfig> {
        let mut c = CpuConfig::default();
        for (i, item) in spec
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .enumerate()
        {
            let (name, f) = match item.split_once(':') {
                Some((n, f)) => (n.trim().to_string(), f.trim()),
                None => (format!("vcpu{i}"), item),
            };
            let slowdown = f
                .trim_end_matches('x')
                .parse::<f64>()
                .map_err(|_| Error::InvalidArgument(format!("virtual cpu spec item {item:?}")))?;
            c.virtual_devices.push(VirtualCpuSpec {
                name,
                slowdown: slowdown.max(1.0),
            });
        }
        Ok(c)
    }

    /// Read `CONSTELLATION_VIRTUAL_CPUS` (see [`CpuConfig::parse`]); a
    /// malformed value yields the default config.
    pub fn from_env() -> CpuConfig {
        std::env::var("CONSTELLATION_VIRTUAL_CPUS")
            .ok()
            .and_then(|v| CpuConfig::parse(&v).ok())
            .unwrap_or_default()
    }
}

#[derive(Debug, Default)]
pub struct CpuBackend {
    pub config: CpuConfig,
}

impl CpuBackend {
    pub fn new() -> CpuBackend {
        CpuBackend {
            config: CpuConfig::from_env(),
        }
    }
    pub fn with_config(config: CpuConfig) -> CpuBackend {
        CpuBackend { config }
    }
}

/// Boxed backend for registries (config from the environment).
pub fn backend() -> Box<dyn Backend> {
    Box::new(CpuBackend::new())
}

impl Backend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }
    fn probe(&self) -> Result<Vec<Arc<dyn Device>>> {
        let devs = self.devices();
        if devs.is_empty() {
            return Err(Error::unavailable(
                BackendKind::Cpu,
                "CPU backend configured with no real and no virtual devices",
            ));
        }
        Ok(devs)
    }

    fn describe(&self) -> String {
        format!(
            "cpu: {} ({} threads){}",
            host::cpu_name(),
            self.effective_threads(),
            if self.config.virtual_devices.is_empty() {
                String::new()
            } else {
                format!(", {} virtual", self.config.virtual_devices.len())
            }
        )
    }
}

impl CpuBackend {
    fn effective_threads(&self) -> usize {
        if self.config.threads == 0 {
            host::available_threads()
        } else {
            self.config.threads
        }
    }

    /// Build the configured devices: the real device first (ordinal 0, when
    /// enabled), then one single-threaded virtual device per spec.
    pub fn devices(&self) -> Vec<Arc<dyn Device>> {
        let mut out: Vec<Arc<dyn Device>> = Vec::new();
        if self.config.real_device {
            out.push(CpuDevice::new(CpuDeviceOptions::real(self.config.threads)).arc());
        }
        for v in &self.config.virtual_devices {
            let o = CpuDeviceOptions::virtual_device(v.name.clone(), v.slowdown)
                .with_ordinal(out.len() as u32);
            out.push(CpuDevice::new(o).arc());
        }
        out
    }
}

/// Factory for a fleet of throttled virtual CPU devices, so heterogeneous
/// scheduling can be tested without GPUs. Device `i` is named
/// `"{prefix}{i}"`, runs `threads` kernel threads, has slowdown
/// `base_slowdown + i * slowdown_step` and adds `latency` per submission.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualFleet {
    pub count: usize,
    pub prefix: String,
    pub base_slowdown: f64,
    pub slowdown_step: f64,
    pub latency: Duration,
    pub threads: usize,
    /// Per-device allocation limit (None = host memory).
    pub memory_limit: Option<u64>,
}

impl Default for VirtualFleet {
    fn default() -> Self {
        VirtualFleet {
            count: 2,
            prefix: "vcpu".into(),
            base_slowdown: 2.0,
            slowdown_step: 2.0,
            latency: Duration::ZERO,
            threads: 1,
            memory_limit: None,
        }
    }
}

impl VirtualFleet {
    pub fn new(count: usize) -> VirtualFleet {
        VirtualFleet {
            count,
            ..Default::default()
        }
    }
    pub fn slowdowns(mut self, base: f64, step: f64) -> Self {
        self.base_slowdown = base;
        self.slowdown_step = step;
        self
    }
    pub fn latency(mut self, latency: Duration) -> Self {
        self.latency = latency;
        self
    }
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }
    pub fn memory_limit(mut self, bytes: u64) -> Self {
        self.memory_limit = Some(bytes);
        self
    }

    /// Per-device options, in order.
    pub fn options(&self) -> Vec<CpuDeviceOptions> {
        (0..self.count)
            .map(|i| {
                let slow = self.base_slowdown + i as f64 * self.slowdown_step;
                let mut o = CpuDeviceOptions::virtual_device(format!("{}{i}", self.prefix), slow)
                    .with_latency(self.latency)
                    .with_threads(self.threads)
                    .with_ordinal(i as u32);
                o.memory_limit = self.memory_limit;
                o
            })
            .collect()
    }

    /// Build the devices.
    pub fn build(&self) -> Vec<Arc<dyn Device>> {
        self.options()
            .into_iter()
            .map(|o| CpuDevice::new(o).arc())
            .collect()
    }
}
