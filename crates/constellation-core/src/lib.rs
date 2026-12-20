//! # constellation-core
//!
//! Core of the Constellation heterogeneous multi-GPU runtime: the portable
//! op set and its reference implementation, the graph IR, the
//! backend/device contract, the topology graph, the cost estimator, the
//! net-margin admission rule, the HEFT scheduler, the liveness memory
//! planner and the fault-tolerant executor. See `docs/runtime/ARCHITECTURE.md`.
//!
//! Public signatures in this crate are FROZEN for v0.1 (after the design
//! review): builders may ADD items but must not change or remove existing
//! public signatures, struct fields or enum variants. Every body is
//! implemented (no `todo!()`/`unimplemented!()` remains).

pub mod admission;
pub mod calibrate;
pub mod calibrated;
pub mod clock_state;
pub mod cost;
pub mod device;
pub mod error;
pub mod executor;
pub mod fault;
pub mod graph;
pub mod memory;
pub mod op;
pub mod reference;
pub mod registry;
pub mod residual;
pub mod runtime;
pub mod scheduler;
pub mod shaders;
pub mod size_table;
pub mod testing;
pub mod topology;
pub mod types;

pub use admission::{AdmissionDecision, AdmissionPolicy, DecisionReason, OffloadCandidate};
pub use calibrate::{CalibrationFailure, CalibrationOptions, CalibrationReport};
pub use clock_state::{ClockState, Heat, HeatParams};
pub use cost::{CalibratedCostModel, CostModel, CostSnapshot, Prediction, PredictionErrorReport};
pub use device::{
    Backend, Completion, CompletionStatus, Device, DeviceCaps, DeviceInfo, Launch, Submission,
};
pub use error::{Error, Result};
pub use executor::{
    ExecutionReport, ExecutionResult, Executor, ExecutorConfig, GenerationGuard, HostTensors,
};
pub use fault::{FaultMode, FaultSpec, FaultyDevice};
pub use graph::{Graph, GraphBuilder, Node, TensorDesc, TensorRole};
pub use memory::{MemoryPlan, plan_memory};
pub use op::{Dims, KernelParams, Op, OpKind, OpSet};
pub use registry::{BackendRegistry, BackendStatus, DEFAULT_PREFERENCE, DeviceSlot};
pub use residual::ResidualMap;
pub use runtime::{RunOptions, Runtime, RuntimeConfig, inputs_by_name};
pub use scheduler::{Plan, ScheduleMode, Scheduler, SchedulerConfig};
pub use topology::{LinkEstimate, LinkKind, Location, Topology};
pub use types::*;

/// Crate version string (exposed through FFI/Python).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
