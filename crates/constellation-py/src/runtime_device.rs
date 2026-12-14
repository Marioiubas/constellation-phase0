//! `Device` Python class: raw buffers (alloc / write / read / free) and
//! single-op launches on one device, bypassing the scheduler. Used by
//! research experiments to measure one device in isolation. Launches use
//! generation 0; the runtime's generation guard does not apply here.
//! Every buffer access goes through a [`RawGuard`] (only raw-allocated,
//! idle, non-abandoned buffers may be freed, written or read).

use crate::convert::{f32_vec, guarded, json, make_op, to_py};
use crate::raw_guard::RawGuard;
use constellation_core::{
    BufferHandle, CompletionStatus, Device, Dims, Error, Generation, Launch, Submission,
};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::Arc;
use std::time::Duration;

#[pyclass(name = "Device", module = "constellation._native", frozen)]
pub struct PyDevice {
    pub id: u32,
    pub dev: Arc<dyn Device>,
    /// Shared by every `Device` object of this runtime device.
    pub guard: Arc<RawGuard>,
}

/// Completion of a raw launch: `(ok, error, device_time, host_time)`.
type LaunchResult = (bool, Option<String>, Option<f64>, f64);

#[pymethods]
impl PyDevice {
    #[getter]
    fn id(&self) -> u32 {
        self.id
    }

    /// `DeviceInfo` as JSON.
    fn info_json(&self) -> PyResult<String> {
        json(self.dev.info())
    }

    fn supports(&self, op: &str) -> PyResult<bool> {
        Ok(self.dev.supports(make_op(op, 1.0, 0.0)?.kind()))
    }

    /// Allocate `nbytes` on the device; returns the buffer handle.
    fn alloc(&self, py: Python<'_>, nbytes: u64) -> PyResult<u64> {
        let (d, g) = (&self.dev, &self.guard);
        guarded(py, || g.alloc(d.as_ref(), nbytes))
    }

    /// Free a buffer allocated through this API. Refused while a launch
    /// uses it or after a timed-out launch that may still write it.
    fn free(&self, py: Python<'_>, handle: u64) -> PyResult<()> {
        let (d, g) = (&self.dev, &self.guard);
        guarded(py, || {
            g.with(d.as_ref(), handle, true, |_| d.free(BufferHandle(handle)))
        })
    }

    /// Write LE-f32 bytes (or a list of floats) at a byte offset.
    #[pyo3(signature = (handle, data, offset=0))]
    fn write(
        &self,
        py: Python<'_>,
        handle: u64,
        data: &Bound<'_, PyAny>,
        offset: u64,
    ) -> PyResult<()> {
        let v = f32_vec(data)?;
        let (d, g) = (&self.dev, &self.guard);
        guarded(py, || {
            g.with(d.as_ref(), handle, false, |_| {
                d.write(
                    BufferHandle(handle),
                    offset,
                    constellation_core::device::helpers::f32_bytes(&v),
                )
            })
        })
    }

    /// Read `nbytes` from a byte offset; returns `bytes`.
    #[pyo3(signature = (handle, nbytes, offset=0))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        handle: u64,
        nbytes: usize,
        offset: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let (d, g) = (&self.dev, &self.guard);
        let buf = guarded(py, || {
            g.with(d.as_ref(), handle, false, |size| {
                // Range check BEFORE allocating: a large `nbytes` the
                // allocator would grant lazily must not be zero-filled
                // (touching every page) only to be rejected by `d.read`.
                let fits = offset
                    .checked_add(nbytes as u64)
                    .is_some_and(|end| end <= size);
                if !fits {
                    return Err(Error::InvalidArgument(format!(
                        "read of {nbytes} bytes at offset {offset} exceeds buffer {handle} ({size} bytes)"
                    )));
                }
                // Fallible allocation: an absurd `nbytes` from Python must
                // raise, not abort the interpreter in handle_alloc_error.
                let mut b: Vec<u8> = Vec::new();
                b.try_reserve_exact(nbytes)
                    .map_err(|_| Error::OutOfMemory {
                        device: "host (read staging)".into(),
                        requested: nbytes as u64,
                    })?;
                b.resize(nbytes, 0);
                d.read(BufferHandle(handle), offset, &mut b)?;
                Ok(b)
            })
        })?;
        Ok(PyBytes::new(py, &buf))
    }

    /// Execute one op: inputs/output are buffer handles. Waits up to
    /// `timeout_s`; on timeout the ticket is abandoned and
    /// `ConstellationError(kind="timeout")` is raised.
    #[pyo3(signature = (op, m, n, k, inputs, output, alpha=1.0, value=0.0, timeout_s=10.0))]
    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        py: Python<'_>,
        op: &str,
        m: u32,
        n: u32,
        k: u32,
        inputs: Vec<u64>,
        output: u64,
        alpha: f32,
        value: f32,
        timeout_s: f64,
    ) -> PyResult<LaunchResult> {
        let op = make_op(op, alpha, value)?;
        let timeout = Duration::try_from_secs_f64(timeout_s)
            .map_err(|_| to_py(Error::InvalidArgument(format!("bad timeout {timeout_s}"))))?;
        let mut bufs = inputs.clone();
        bufs.push(output);
        let work = Submission {
            generation: Generation::ZERO,
            launches: vec![Launch {
                op,
                dims: Dims { m, n, k },
                inputs: inputs.into_iter().map(BufferHandle).collect(),
                output: BufferHandle(output),
            }],
        };
        let (d, g) = (&self.dev, &self.guard);
        let c = guarded(py, || {
            g.begin(d.as_ref(), &bufs)?;
            let t = match d.submit(work) {
                Ok(t) => t,
                Err(e) => {
                    g.end(&bufs, None);
                    return Err(e);
                }
            };
            match d.wait(t, timeout) {
                Ok(c) => {
                    g.end(&bufs, None);
                    Ok(c)
                }
                Err(e) => {
                    d.abandon(t);
                    g.end(&bufs, Some(t));
                    Err(e)
                }
            }
        })?;
        let err = match &c.status {
            CompletionStatus::Ok => None,
            CompletionStatus::Failed(e) => Some(e.to_string()),
        };
        Ok((c.is_ok(), err, c.device_time, c.host_time))
    }

    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        let d = &self.dev;
        guarded(py, || d.synchronize())
    }

    fn __repr__(&self) -> String {
        let i = self.dev.info();
        format!(
            "Device(id={}, name={:?}, backend={}, kind={:?})",
            self.id,
            i.name,
            i.backend.name(),
            i.kind
        )
    }
}
