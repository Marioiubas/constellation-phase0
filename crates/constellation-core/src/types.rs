//! Small identifier and descriptor types shared by every layer.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Seconds as `f64`. All cost-model arithmetic is done in seconds.
pub type Seconds = f64;

/// Runtime-assigned device index (position in [`crate::Runtime::devices`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DeviceId(pub u32);

/// Tensor (value) identifier inside one [`crate::Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TensorId(pub u32);

/// Node (op instance) identifier inside one [`crate::Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NodeId(pub u32);

/// Device-local opaque buffer handle, issued by [`crate::Device::alloc`].
/// Only meaningful to the device that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BufferHandle(pub u64);

/// Ticket for one submission, issued by [`crate::Device::submit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Ticket(pub u64);

/// Generation tag. Every device slot carries a current generation; work is
/// submitted under it and completions carrying an older generation are stale
/// and must be rejected (Phase 0 ruling: generation-tagged resources/fences
/// with quarantine of timed-out work).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default,
)]
pub struct Generation(pub u64);

impl Generation {
    pub const ZERO: Generation = Generation(0);
    pub fn next(self) -> Generation {
        Generation(self.0 + 1)
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dev{}", self.0)
    }
}
impl fmt::Display for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "t{}", self.0)
    }
}
impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}
impl fmt::Display for Generation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "g{}", self.0)
    }
}

/// Element type. The portable op set is f32-only in v0.1; the enum exists so
/// the IR, FFI and Python surfaces are typed from day one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub enum DType {
    #[default]
    F32,
}

impl DType {
    pub fn size_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
        }
    }
}

/// Row-major shape. Rank 0 is not used; a scalar is `[1]`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape(pub Vec<u32>);

impl Shape {
    pub fn new(dims: &[u32]) -> Shape {
        Shape(dims.to_vec())
    }
    pub fn vector(n: u32) -> Shape {
        Shape(vec![n])
    }
    pub fn matrix(rows: u32, cols: u32) -> Shape {
        Shape(vec![rows, cols])
    }
    pub fn rank(&self) -> usize {
        self.0.len()
    }
    pub fn dims(&self) -> &[u32] {
        &self.0
    }
    /// Number of elements (product of dims; 0 if any dim is 0), or `None`
    /// when the product overflows `u64`.
    pub fn checked_numel(&self) -> Option<u64> {
        self.0
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
    }
    /// Number of elements, saturating at `u64::MAX` on overflow (never
    /// panics or wraps; graph validation rejects such shapes via
    /// [`Shape::checked_numel`] and `MAX_NUMEL`).
    pub fn numel(&self) -> u64 {
        self.checked_numel().unwrap_or(u64::MAX)
    }
    /// Size in bytes, saturating at `u64::MAX` on overflow.
    pub fn bytes(&self, dtype: DType) -> u64 {
        self.numel().saturating_mul(dtype.size_bytes() as u64)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, d) in self.0.iter().enumerate() {
            if i > 0 {
                write!(f, "x")?;
            }
            write!(f, "{d}")?;
        }
        write!(f, "]")
    }
}

/// Which backend family a device belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BackendKind {
    Cpu,
    Metal,
    Cuda,
    Hip,
    LevelZero,
    Vulkan,
    D3d12,
}

impl BackendKind {
    pub const ALL: [BackendKind; 7] = [
        BackendKind::Cpu,
        BackendKind::Metal,
        BackendKind::Cuda,
        BackendKind::Hip,
        BackendKind::LevelZero,
        BackendKind::Vulkan,
        BackendKind::D3d12,
    ];
    /// Stable lower-case name used by the CLI, FFI and Python layers.
    pub fn name(self) -> &'static str {
        match self {
            BackendKind::Cpu => "cpu",
            BackendKind::Metal => "metal",
            BackendKind::Cuda => "cuda",
            BackendKind::Hip => "hip",
            BackendKind::LevelZero => "level-zero",
            BackendKind::Vulkan => "vulkan",
            BackendKind::D3d12 => "d3d12",
        }
    }
    pub fn from_name(s: &str) -> Option<BackendKind> {
        BackendKind::ALL.into_iter().find(|k| k.name() == s)
    }
    /// Stable integer used by the C ABI (`cst_backend_kind`).
    pub fn code(self) -> u32 {
        match self {
            BackendKind::Cpu => 0,
            BackendKind::Metal => 1,
            BackendKind::Cuda => 2,
            BackendKind::Hip => 3,
            BackendKind::LevelZero => 4,
            BackendKind::Vulkan => 5,
            BackendKind::D3d12 => 6,
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Coarse physical class of a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceKind {
    Cpu,
    IntegratedGpu,
    DiscreteGpu,
    /// Software device that models a slower/different device (e.g. a
    /// throttled virtual CPU used to exercise heterogeneous scheduling).
    Virtual,
}

impl DeviceKind {
    pub fn code(self) -> u32 {
        match self {
            DeviceKind::Cpu => 0,
            DeviceKind::IntegratedGpu => 1,
            DeviceKind::DiscreteGpu => 2,
            DeviceKind::Virtual => 3,
        }
    }
}
