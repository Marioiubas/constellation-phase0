//! `cst_run`: validate host buffers, execute, copy outputs, fill the report.

use crate::abi::{
    CST_SCHEDULE_AUTO, CST_SCHEDULE_FORCE_HETEROGENEOUS, CST_SCHEDULE_SINGLE_DEVICE, CstRunOptions,
    CstRunReport, CstTensorData, check_out_size, read_versioned, slice,
};
use crate::context::{CstContext, ctx_ref};
use crate::graph::{CstGraph, graph_ref};
use crate::status::{CstStatus, guard, invalid};
use constellation_core::executor::{ExecutionReport, HostTensors};
use constellation_core::{DeviceId, Graph, Result, RunOptions, ScheduleMode, TensorId};
use std::collections::BTreeSet;
use std::time::Duration;

/// Translate `cst_run_options` (v1 prefix) to [`RunOptions`].
///
/// # Safety
/// `o.devices` must be valid for `o.n_devices` reads.
pub unsafe fn run_options(o: &CstRunOptions) -> Result<RunOptions> {
    let mode = match o.mode {
        CST_SCHEDULE_AUTO => ScheduleMode::Auto,
        CST_SCHEDULE_SINGLE_DEVICE => ScheduleMode::SingleDevice(DeviceId(o.device)),
        CST_SCHEDULE_FORCE_HETEROGENEOUS => ScheduleMode::ForceHeterogeneous,
        m => return Err(invalid(format!("unknown schedule mode {m}"))),
    };
    // SAFETY: caller contract.
    let devs = unsafe { slice(o.devices, o.n_devices, "devices")? };
    Ok(RunOptions {
        mode: Some(mode),
        devices: (!o.devices.is_null()).then(|| devs.iter().map(|&d| DeviceId(d)).collect()),
        timeout: (o.timeout_ms > 0).then(|| Duration::from_millis(o.timeout_ms as u64)),
        ..RunOptions::default()
    })
}

/// Check and copy the caller's input buffers.
///
/// # Safety
/// Each `data` pointer must be valid for `len` reads.
unsafe fn collect_inputs(graph: &Graph, inputs: &[CstTensorData]) -> Result<HostTensors> {
    let mut m = HostTensors::new();
    for t in inputs {
        let id = TensorId(t.tensor);
        if !graph.inputs.contains(&id) {
            return Err(invalid(format!("tensor {} is not a graph input", t.tensor)));
        }
        let want = graph.tensor(id).shape.numel() as usize;
        if t.len != want {
            return Err(invalid(format!(
                "input {}: len {} != {want} elements",
                t.tensor, t.len
            )));
        }
        // SAFETY: caller contract.
        let data = unsafe { slice(t.data as *const f32, t.len, "input data")? };
        if m.insert(id, data.to_vec()).is_some() {
            return Err(invalid(format!("input {} supplied twice", t.tensor)));
        }
    }
    if let Some(missing) = graph.inputs.iter().find(|t| !m.contains_key(t)) {
        let name = &graph.tensor(*missing).name;
        return Err(invalid(format!(
            "graph input {missing} ({name}) not supplied"
        )));
    }
    Ok(m)
}

fn check_outputs(graph: &Graph, outputs: &[CstTensorData]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for t in outputs {
        let id = TensorId(t.tensor);
        if !graph.outputs.contains(&id) {
            return Err(invalid(format!(
                "tensor {} is not a graph output (cst_graph_output)",
                t.tensor
            )));
        }
        let want = graph.tensor(id).shape.numel() as usize;
        if t.len != want {
            return Err(invalid(format!(
                "output {}: buffer len {} != {want} elements",
                t.tensor, t.len
            )));
        }
        if t.data.is_null() {
            return Err(invalid(format!("output {}: data is NULL", t.tensor)));
        }
        if !seen.insert(id) {
            return Err(invalid(format!("output {} listed twice", t.tensor)));
        }
    }
    Ok(())
}

/// Summarize an execution report into the C struct (v1 fields).
pub fn summarize(r: &ExecutionReport, struct_size: u32) -> CstRunReport {
    let devices: BTreeSet<DeviceId> = r.nodes.iter().map(|n| n.device).collect();
    let devices_used = if devices.is_empty() {
        r.plan.devices_used().len()
    } else {
        devices.len()
    };
    let cross = r.plan.cross_device_transfers().count()
        + r.replans
            .iter()
            .map(|p| p.cross_device_transfers().count())
            .sum::<usize>();
    CstRunReport {
        struct_size,
        wall_time_s: r.wall_time,
        predicted_makespan_s: r.plan.makespan.mean,
        devices_used: devices_used as u32,
        cross_device_transfers: cross as u32,
        admitted: r.plan.decision.admitted as u32,
        faults: r.faults.len() as u32,
        stale_rejected: r.stale_rejected,
        peak_bytes: r.peak_bytes,
        naive_bytes: r.naive_bytes,
        replans: r.replans.len() as u32,
        abandoned: r.abandoned,
    }
}

/// # Safety
/// `ctx`/`g` live handles; `inputs`/`outputs` valid for their counts with
/// buffers of the stated lengths; `opts`/`report` NULL or CST_INIT'ed.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cst_run(
    ctx: *mut CstContext,
    g: *const CstGraph,
    inputs: *const CstTensorData,
    n_inputs: usize,
    outputs: *mut CstTensorData,
    n_outputs: usize,
    opts: *const CstRunOptions,
    report: *mut CstRunReport,
) -> CstStatus {
    guard(|| {
        // SAFETY: caller contract for every pointer.
        let c = unsafe { ctx_ref(ctx)? };
        let g = unsafe { graph_ref(g)? };
        let ins = unsafe { slice(inputs, n_inputs, "inputs")? };
        let outs = unsafe { slice(outputs as *const CstTensorData, n_outputs, "outputs")? };
        let report_size = if report.is_null() {
            None
        } else {
            Some(unsafe { check_out_size(report, "cst_run_report")? })
        };
        let options = match unsafe { read_versioned(opts, "cst_run_options")? } {
            Some(o) => unsafe { run_options(&o)? },
            None => RunOptions::default(),
        };
        let graph = g.builder.clone().build()?;
        let host = unsafe { collect_inputs(&graph, ins)? };
        check_outputs(&graph, outs)?;
        let result = c.runtime.run_with(&graph, &host, &options)?;
        for t in outs {
            let id = TensorId(t.tensor);
            let v = result
                .outputs
                .get(&id)
                .ok_or_else(|| invalid(format!("runtime returned no data for output {id}")))?;
            if v.len() != t.len {
                return Err(invalid(format!(
                    "output {id}: runtime produced {} elements, buffer holds {}",
                    v.len(),
                    t.len
                )));
            }
            // SAFETY: checked non-NULL and length; caller owns the buffer.
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), t.data, t.len) };
        }
        if let Some(size) = report_size {
            // SAFETY: checked size >= v1 size.
            unsafe { std::ptr::write_unaligned(report, summarize(&result.report, size)) };
        }
        Ok(())
    })
}
