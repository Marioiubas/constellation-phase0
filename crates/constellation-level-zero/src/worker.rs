//! Level Zero queue thread: owns the command list, the fence and the
//! per-op modules/kernels (Level Zero kernels and command lists are not
//! thread-safe). One submission = one command list (launches separated by
//! barriers) executed with a fence; the fence is polled in short slices so
//! a shutdown is never blocked by a hung device.

use crate::device::{ZeContext, ze_err};
use crate::kernels;
use crate::queue::{Job, Tracker};
use crate::ze::{self, H};
use constellation_core::{
    BackendKind, Completion, CompletionStatus, Error, OpKind, Result, Submission, Ticket,
};
use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;

struct Kernels {
    map: HashMap<OpKind, (H, H)>, // op -> (module, kernel)
}

impl Kernels {
    /// Module + kernel for `op`, built from the rspirv OpenCL SPIR-V on
    /// first use.
    fn get(&mut self, ctx: &ZeContext, op: OpKind) -> Result<H> {
        if let Some(&(_, k)) = self.map.get(&op) {
            return Ok(k);
        }
        let words = kernels::opencl_spirv(op)?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let flags = CString::new("").map_err(|e| Error::Internal(e.to_string()))?;
        let desc = ze::ModuleDesc {
            stype: ze::STYPE_MODULE_DESC,
            p_next: std::ptr::null(),
            format: ze::ZE_MODULE_FORMAT_IL_SPIRV,
            input_size: bytes.len(),
            p_input_module: bytes.as_ptr(),
            p_build_flags: flags.as_ptr(),
            p_constants: std::ptr::null(),
        };
        let api = &ctx.api;
        let compile_err = |message: String| Error::KernelCompile {
            backend: BackendKind::LevelZero,
            message,
        };
        // SAFETY: descriptor and SPIR-V bytes outlive the calls; objects
        // are destroyed on error and in `destroy`.
        unsafe {
            let mut module = H::NULL;
            let mut log = H::NULL;
            let r = (api.zeModuleCreate)(ctx.context, ctx.device, &desc, &mut module, &mut log);
            let log_text = build_log(ctx, log);
            if r != ze::ZE_RESULT_SUCCESS {
                return Err(compile_err(format!(
                    "zeModuleCreate {}: {} {log_text}",
                    op.kernel_name(),
                    ze::result_name(r)
                )));
            }
            let name =
                CString::new(op.kernel_name()).map_err(|e| Error::Internal(e.to_string()))?;
            let kdesc = ze::KernelDesc {
                stype: ze::STYPE_KERNEL_DESC,
                p_next: std::ptr::null(),
                flags: 0,
                p_kernel_name: name.as_ptr(),
            };
            let mut kernel = H::NULL;
            let r = (api.zeKernelCreate)(module, &kdesc, &mut kernel);
            if r != ze::ZE_RESULT_SUCCESS {
                (api.zeModuleDestroy)(module);
                return Err(compile_err(format!(
                    "zeKernelCreate {}: {}",
                    op.kernel_name(),
                    ze::result_name(r)
                )));
            }
            let [gx, gy, gz] = kernels::group_size(op);
            let r = (api.zeKernelSetGroupSize)(kernel, gx, gy, gz);
            if r != ze::ZE_RESULT_SUCCESS {
                (api.zeKernelDestroy)(kernel);
                (api.zeModuleDestroy)(module);
                return Err(ze_err(&ctx.name, "zeKernelSetGroupSize", r));
            }
            self.map.insert(op, (module, kernel));
            Ok(kernel)
        }
    }

    fn destroy(&mut self, ctx: &ZeContext) {
        for (_, (m, k)) in self.map.drain() {
            // SAFETY: the queue is idle or abandoned at shutdown.
            unsafe {
                (ctx.api.zeKernelDestroy)(k);
                (ctx.api.zeModuleDestroy)(m);
            }
        }
    }
}

/// Fetch and destroy a module build log (empty string when absent).
///
/// # Safety
/// `log` must be null or a build log returned by `zeModuleCreate`.
unsafe fn build_log(ctx: &ZeContext, log: H) -> String {
    if log == H::NULL {
        return String::new();
    }
    let api = &ctx.api;
    // SAFETY: per the function contract; the buffer is sized by the driver.
    unsafe {
        let mut len = 0usize;
        let mut text = String::new();
        if (api.zeModuleBuildLogGetString)(log, &mut len, std::ptr::null_mut()) == 0 && len > 1 {
            let mut buf = vec![0u8; len];
            if (api.zeModuleBuildLogGetString)(log, &mut len, buf.as_mut_ptr().cast()) == 0 {
                text = String::from_utf8_lossy(&buf[..len.saturating_sub(1)]).into_owned();
            }
        }
        (api.zeModuleBuildLogDestroy)(log);
        text
    }
}

struct Recorder {
    list: H,
    fence: H,
    kernels: Kernels,
    /// Executed and the fence not yet seen signalled.
    in_flight: bool,
}

impl Recorder {
    fn new(ctx: &ZeContext) -> Result<Recorder> {
        let api = &ctx.api;
        // SAFETY: valid context/device/queue; destroyed in `destroy`.
        unsafe {
            let ldesc = ze::CommandListDesc {
                stype: ze::STYPE_COMMAND_LIST_DESC,
                p_next: std::ptr::null(),
                command_queue_group_ordinal: ctx.queue_ordinal,
                flags: 0,
            };
            let mut list = H::NULL;
            let r = (api.zeCommandListCreate)(ctx.context, ctx.device, &ldesc, &mut list);
            if r != ze::ZE_RESULT_SUCCESS {
                return Err(ze_err(&ctx.name, "zeCommandListCreate", r));
            }
            let fdesc = ze::FenceDesc {
                stype: ze::STYPE_FENCE_DESC,
                p_next: std::ptr::null(),
                flags: 0,
            };
            let mut fence = H::NULL;
            let r = (api.zeFenceCreate)(ctx.queue, &fdesc, &mut fence);
            if r != ze::ZE_RESULT_SUCCESS {
                (api.zeCommandListDestroy)(list);
                return Err(ze_err(&ctx.name, "zeFenceCreate", r));
            }
            Ok(Recorder {
                list,
                fence,
                kernels: Kernels {
                    map: HashMap::new(),
                },
                in_flight: false,
            })
        }
    }

    fn destroy(&mut self, ctx: &ZeContext) {
        // SAFETY: called once, at thread exit. Destroying a list, fence or
        // kernel the device may still use is undefined behaviour, so if the
        // queue does not go idle in time everything is leaked and the
        // context is marked hung (its Drop then leaks too), mirroring the
        // Vulkan backend.
        unsafe {
            let idle = (ctx.api.zeCommandQueueSynchronize)(ctx.queue, 5_000_000_000)
                == ze::ZE_RESULT_SUCCESS;
            if !idle {
                ctx.hung.store(true, Ordering::Release);
                return;
            }
            self.in_flight = false;
            self.kernels.destroy(ctx);
            (ctx.api.zeFenceDestroy)(self.fence);
            (ctx.api.zeCommandListDestroy)(self.list);
        }
    }
}

pub fn run(
    ctx: Arc<ZeContext>,
    rx: Receiver<Job>,
    tracker: Arc<Tracker>,
    shutdown: Arc<AtomicBool>,
) {
    let mut rec = Recorder::new(&ctx);
    // Set when a fence wait failed with the list possibly still executing:
    // the list/fence are never reset or reused after that, and every later
    // job fails with the same error.
    let mut poisoned: Option<Error> = None;
    for job in rx.iter() {
        let result = match (rec.as_mut(), &poisoned) {
            (_, Some(e)) => Err(e.clone()),
            (Ok(r), None) => {
                let res = execute(&ctx, r, &job.work, &shutdown);
                if let Err(e) = &res
                    && r.in_flight
                {
                    poisoned = Some(e.clone());
                    ctx.poisoned.store(true, Ordering::Release);
                }
                res
            }
            (Err(e), None) => Err(e.clone()),
        };
        let status = match result {
            Ok(()) => CompletionStatus::Ok,
            Err(e) => CompletionStatus::Failed(e),
        };
        tracker.complete(Completion::new(
            Ticket(job.ticket),
            job.work.generation,
            status,
            None,
            job.submitted_at.elapsed().as_secs_f64(),
        ));
        if shutdown.load(Ordering::Acquire) {
            break;
        }
    }
    if let Ok(r) = rec.as_mut() {
        r.destroy(&ctx);
    }
}

fn check(ctx: &ZeContext, what: &str, r: ze::ZeResult) -> Result<()> {
    if r == ze::ZE_RESULT_SUCCESS {
        Ok(())
    } else {
        Err(ze_err(&ctx.name, what, r))
    }
}

fn execute(
    ctx: &ZeContext,
    rec: &mut Recorder,
    work: &Submission,
    shutdown: &AtomicBool,
) -> Result<()> {
    if work.launches.is_empty() {
        return Ok(());
    }
    // Resolve buffer pointers up front.
    let mut resolved = Vec::with_capacity(work.launches.len());
    {
        let bufs = ctx.buffers.lock().unwrap_or_else(|p| p.into_inner());
        let ptr = |h: u64| {
            bufs.get(&h).map(|b| b.0).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "{}: buffer {h} was freed before execution",
                    ctx.name
                ))
            })
        };
        for l in &work.launches {
            let out = ptr(l.output.0)?;
            let in0 = l
                .inputs
                .first()
                .map(|h| ptr(h.0))
                .transpose()?
                .unwrap_or(out);
            let in1 = l
                .inputs
                .get(1)
                .map(|h| ptr(h.0))
                .transpose()?
                .unwrap_or(out);
            resolved.push(([in0, in1, out], l));
        }
    }
    let api = &ctx.api;
    // SAFETY: the list and fence are idle (previous fence observed); kernel
    // arguments are captured at append time (Level Zero semantics); all
    // pointers are live shared allocations.
    unsafe {
        check(
            ctx,
            "zeCommandListReset",
            (api.zeCommandListReset)(rec.list),
        )?;
        for (i, (ptrs, l)) in resolved.iter().enumerate() {
            let kernel = rec.kernels.get(ctx, l.kind())?;
            for (arg, p) in ptrs.iter().enumerate() {
                let p = *p as *mut c_void;
                check(
                    ctx,
                    "zeKernelSetArgumentValue(ptr)",
                    (api.zeKernelSetArgumentValue)(
                        kernel,
                        arg as u32,
                        std::mem::size_of::<*mut c_void>(),
                        (&p as *const *mut c_void).cast(),
                    ),
                )?;
            }
            let params = l.op.params(l.dims);
            let pb = params.as_bytes();
            check(
                ctx,
                "zeKernelSetArgumentValue(params)",
                (api.zeKernelSetArgumentValue)(kernel, 3, pb.len(), pb.as_ptr().cast()),
            )?;
            if i > 0 {
                check(
                    ctx,
                    "zeCommandListAppendBarrier",
                    (api.zeCommandListAppendBarrier)(rec.list, H::NULL, 0, std::ptr::null_mut()),
                )?;
            }
            let [x, y, z] = kernels::group_counts(l.kind(), l.dims);
            let groups = ze::GroupCount { x, y, z };
            check(
                ctx,
                "zeCommandListAppendLaunchKernel",
                (api.zeCommandListAppendLaunchKernel)(
                    rec.list,
                    kernel,
                    &groups,
                    H::NULL,
                    0,
                    std::ptr::null_mut(),
                ),
            )?;
        }
        check(
            ctx,
            "zeCommandListClose",
            (api.zeCommandListClose)(rec.list),
        )?;
        check(ctx, "zeFenceReset", (api.zeFenceReset)(rec.fence))?;
        let lists = [rec.list];
        check(
            ctx,
            "zeCommandQueueExecuteCommandLists",
            (api.zeCommandQueueExecuteCommandLists)(ctx.queue, 1, lists.as_ptr(), rec.fence),
        )?;
        rec.in_flight = true;
        loop {
            match (api.zeFenceHostSynchronize)(rec.fence, 50_000_000) {
                ze::ZE_RESULT_SUCCESS => {
                    rec.in_flight = false;
                    return Ok(());
                }
                ze::ZE_RESULT_NOT_READY => {
                    if shutdown.load(Ordering::Acquire) {
                        return Err(Error::device(
                            &ctx.name,
                            "device shut down with work in flight",
                        ));
                    }
                }
                // Never OutOfMemory: the list may still be executing, so the
                // fault must be sticky (executor gives up on the device and
                // defers its buffers).
                r => {
                    return Err(Error::device(
                        &ctx.name,
                        format!(
                            "zeFenceHostSynchronize failed with work in flight: {}",
                            ze::result_name(r)
                        ),
                    ));
                }
            }
        }
    }
}
