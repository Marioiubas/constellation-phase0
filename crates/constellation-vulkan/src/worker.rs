//! The per-device queue thread. `submit` hands a [`Job`] to this thread and
//! returns at once; the thread records one command buffer per submission
//! (compute-to-compute barriers between launches, a compute-to-host barrier
//! at the end, optional timestamp queries), submits it with a fence and
//! publishes the [`Completion`] through the [`Tracker`].

use crate::dispatch;
use crate::resources::{Buf, Context, dev_err};
use ash::vk;
use constellation_core::{
    Completion, CompletionStatus, Error, Generation, Result, Submission, Ticket,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Instant;

pub use crate::tracker::Tracker;

pub struct Job {
    pub ticket: u64,
    pub work: Submission,
    pub submitted_at: Instant,
}

/// Bound on the teardown fence wait (nanoseconds).
const TEARDOWN_NS: u64 = 5_000_000_000;

/// Objects owned by the worker thread only.
struct Recorder {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    queries: Option<vk::QueryPool>,
    desc_pool: vk::DescriptorPool,
    desc_cap: u32,
    params: Option<Buf>,
    params_cap: u64,
    /// A submission was made and its fence has not been seen signalled.
    in_flight: bool,
}

impl Recorder {
    fn new(ctx: &Context) -> Result<Recorder> {
        let d = &ctx.device;
        let n = &ctx.name;
        // SAFETY: valid device; objects are destroyed in `destroy`.
        unsafe {
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| dev_err(n, "vkCreateCommandPool", e))?;
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| dev_err(n, "vkAllocateCommandBuffers", e))?[0];
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| dev_err(n, "vkCreateFence", e))?;
            let queries = if ctx.timestamp_bits > 0 && ctx.timestamp_period > 0.0 {
                d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
                .ok()
            } else {
                None
            };
            Ok(Recorder {
                pool,
                cb,
                fence,
                queries,
                desc_pool: vk::DescriptorPool::null(),
                desc_cap: 0,
                params: None,
                params_cap: 0,
                in_flight: false,
            })
        }
    }

    fn ensure_capacity(&mut self, ctx: &Context, launches: u32, align: u64) -> Result<()> {
        let d = &ctx.device;
        if launches > self.desc_cap {
            let cap = launches.next_power_of_two().max(16);
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(3 * cap),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(cap),
            ];
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(cap)
                .pool_sizes(&sizes);
            // SAFETY: the previous pool is idle (the last job's fence passed).
            unsafe {
                if self.desc_pool != vk::DescriptorPool::null() {
                    d.destroy_descriptor_pool(self.desc_pool, None);
                    self.desc_pool = vk::DescriptorPool::null();
                    self.desc_cap = 0;
                }
                self.desc_pool = d
                    .create_descriptor_pool(&info, None)
                    .map_err(|e| dev_err(&ctx.name, "vkCreateDescriptorPool", e))?;
            }
            self.desc_cap = cap;
        }
        let need = u64::from(launches) * align;
        if need > self.params_cap {
            if let Some(old) = self.params.take() {
                ctx.destroy_buffer(&old);
            }
            self.params_cap = 0;
            let cap = need.next_power_of_two().max(4096);
            self.params = Some(ctx.create_buffer(cap, vk::BufferUsageFlags::UNIFORM_BUFFER)?);
            self.params_cap = cap;
        }
        Ok(())
    }

    fn destroy(&mut self, ctx: &Context) {
        let d = &ctx.device;
        // Bounded: only this worker submits to the queue, so the last
        // submission's fence covers all queued work. If it does not signal
        // in time (hung GPU), leak every object it may still use and mark
        // the context hung so its Drop leaks the device too -- teardown
        // must never block forever.
        if self.in_flight {
            // SAFETY: valid fence owned by this recorder.
            let done = unsafe { d.wait_for_fences(&[self.fence], true, TEARDOWN_NS) }.is_ok();
            if !done {
                ctx.hung.store(true, Ordering::Release);
                return;
            }
            self.in_flight = false;
        }
        // SAFETY: no submission is pending (fence signalled or none made).
        unsafe {
            if let Some(p) = self.params.take() {
                ctx.destroy_buffer(&p);
            }
            if self.desc_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.desc_pool, None);
            }
            if let Some(q) = self.queries {
                d.destroy_query_pool(q, None);
            }
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

/// Worker main loop; exits when the sender is dropped or `shutdown` is set.
pub fn run(ctx: Arc<Context>, rx: Receiver<Job>, tracker: Arc<Tracker>, shutdown: Arc<AtomicBool>) {
    let mut rec = match Recorder::new(&ctx) {
        Ok(r) => Some(r),
        Err(e) => {
            // Fail every job with the setup error rather than hanging.
            for job in rx.iter() {
                let c = Completion::new(
                    Ticket(job.ticket),
                    job.work.generation,
                    CompletionStatus::Failed(e.clone()),
                    None,
                    job.submitted_at.elapsed().as_secs_f64(),
                );
                tracker.complete(c);
            }
            None
        }
    };
    if let Some(r) = rec.as_mut() {
        // Set when a fence wait failed (e.g. DEVICE_LOST) with the
        // submission possibly still pending: the command buffer, fence and
        // descriptor pool must never be reset or reused after that, so
        // every later job fails with the same error.
        let mut poisoned: Option<Error> = None;
        for job in rx.iter() {
            let generation: Generation = job.work.generation;
            let result = match &poisoned {
                Some(e) => Err(e.clone()),
                None => execute(&ctx, r, &job.work, &shutdown),
            };
            if let Err(e) = &result
                && r.in_flight
                && poisoned.is_none()
            {
                poisoned = Some(e.clone());
                ctx.poisoned.store(true, Ordering::Release);
            }
            let (status, device_time) = match result {
                Ok(t) => (CompletionStatus::Ok, t),
                Err(e) => (CompletionStatus::Failed(e), None),
            };
            let host = job.submitted_at.elapsed().as_secs_f64();
            tracker.complete(Completion::new(
                Ticket(job.ticket),
                generation,
                status,
                device_time,
                host,
            ));
            if shutdown.load(Ordering::Acquire) {
                break;
            }
        }
        r.destroy(&ctx);
    }
}

/// Record, submit and wait for one submission. Returns the device time.
fn execute(
    ctx: &Context,
    rec: &mut Recorder,
    work: &Submission,
    shutdown: &AtomicBool,
) -> Result<Option<f64>> {
    let d = &ctx.device;
    let name = &ctx.name;
    let n = work.launches.len() as u32;
    if n == 0 {
        return Ok(Some(0.0));
    }
    let align = ctx.limits.min_uniform_buffer_offset_alignment.max(32);
    let max_groups = ctx.limits.max_compute_work_group_count;
    rec.ensure_capacity(ctx, n, align)?;
    // Resolve every buffer and every pipeline before recording anything.
    let mut plan = Vec::with_capacity(work.launches.len());
    {
        let bufs = ctx.buffers.lock().unwrap_or_else(|p| p.into_inner());
        let get = |h: u64| {
            bufs.get(&h).map(|b| b.buffer).ok_or_else(|| {
                Error::InvalidArgument(format!("{name}: buffer {h} was freed before execution"))
            })
        };
        for l in &work.launches {
            let out = get(l.output.0)?;
            let in0 = l
                .inputs
                .first()
                .map(|h| get(h.0))
                .transpose()?
                .unwrap_or(out);
            let in1 = l
                .inputs
                .get(1)
                .map(|h| get(h.0))
                .transpose()?
                .unwrap_or(out);
            let groups = dispatch::group_counts(&l.op, l.dims, max_groups)?;
            plan.push(([in0, in1, out], groups, l));
        }
    }
    let params = rec
        .params
        .as_ref()
        .ok_or_else(|| Error::Internal("no params buffer".into()))?;
    // SAFETY: the previous job's fence has signalled, so the descriptor
    // pool, params buffer and command buffer are idle; all handles below
    // are alive (resolved above, and the executor never frees in-flight
    // buffers).
    unsafe {
        d.reset_descriptor_pool(rec.desc_pool, vk::DescriptorPoolResetFlags::empty())
            .map_err(|e| dev_err(name, "vkResetDescriptorPool", e))?;
        let layouts = vec![ctx.set_layout; plan.len()];
        let sets = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(rec.desc_pool)
                    .set_layouts(&layouts),
            )
            .map_err(|e| dev_err(name, "vkAllocateDescriptorSets", e))?;
        for (i, (bufs, _, l)) in plan.iter().enumerate() {
            let off = i as u64 * align;
            let p = l.op.params(l.dims);
            let src = p.as_bytes();
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                (params.ptr as *mut u8).add(off as usize),
                src.len(),
            );
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
                .iter()
                .map(|&b| {
                    // WHOLE_SIZE = the (16-byte rounded) buffer size, which
                    // `alloc` keeps <= maxStorageBufferRange.
                    [vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .range(vk::WHOLE_SIZE)]
                })
                .chain([[vk::DescriptorBufferInfo::default()
                    .buffer(params.buffer)
                    .offset(off)
                    .range(src.len() as u64)]])
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(b, info)| {
                    let ty = if b == 3 {
                        vk::DescriptorType::UNIFORM_BUFFER
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    };
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[i])
                        .dst_binding(b as u32)
                        .descriptor_type(ty)
                        .buffer_info(info)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);
        }
        let pipelines = plan
            .iter()
            .map(|(_, _, l)| ctx.pipeline(l.kind()))
            .collect::<Result<Vec<_>>>()?;

        let cb = rec.cb;
        d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
            .map_err(|e| dev_err(name, "vkResetCommandBuffer", e))?;
        d.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .map_err(|e| dev_err(name, "vkBeginCommandBuffer", e))?;
        if let Some(q) = rec.queries {
            d.cmd_reset_query_pool(cb, q, 0, 2);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, q, 0);
        }
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        for (i, (_, groups, _)) in plan.iter().enumerate() {
            if i > 0 {
                let b = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                d.cmd_pipeline_barrier(
                    cb,
                    compute,
                    compute,
                    vk::DependencyFlags::empty(),
                    &[b],
                    &[],
                    &[],
                );
            }
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipelines[i]);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                ctx.pipeline_layout,
                0,
                &[sets[i]],
                &[],
            );
            d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
        }
        // Visible to the host and to later submissions: a fence wait alone
        // does not make these writes visible to the next command buffer.
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::HOST_READ
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE,
            );
        d.cmd_pipeline_barrier(
            cb,
            compute,
            vk::PipelineStageFlags::HOST | compute,
            vk::DependencyFlags::empty(),
            &[after],
            &[],
            &[],
        );
        if let Some(q) = rec.queries {
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, q, 1);
        }
        d.end_command_buffer(cb)
            .map_err(|e| dev_err(name, "vkEndCommandBuffer", e))?;

        d.reset_fences(&[rec.fence])
            .map_err(|e| dev_err(name, "vkResetFences", e))?;
        let cbs = [cb];
        let submit = vk::SubmitInfo::default().command_buffers(&cbs);
        d.queue_submit(ctx.queue, &[submit], rec.fence)
            .map_err(|e| dev_err(name, "vkQueueSubmit", e))?;
        rec.in_flight = true;
        loop {
            match d.wait_for_fences(&[rec.fence], true, 50_000_000) {
                Ok(()) => {
                    rec.in_flight = false;
                    break;
                }
                Err(vk::Result::TIMEOUT) => {
                    if shutdown.load(Ordering::Acquire) {
                        return Err(Error::device(name, "device shut down with work in flight"));
                    }
                }
                // Never OutOfMemory here: the submission may still be on
                // the GPU, so the fault must be sticky (the executor then
                // gives up on the device and defers its buffers).
                Err(e) => {
                    return Err(Error::device(
                        name,
                        format!("vkWaitForFences failed with work in flight: {e}"),
                    ));
                }
            }
        }
        let mut device_time = None;
        if let Some(q) = rec.queries {
            let mut ts = [0u64; 2];
            if d.get_query_pool_results(q, 0, &mut ts, vk::QueryResultFlags::TYPE_64)
                .is_ok()
            {
                let mask = if ctx.timestamp_bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << ctx.timestamp_bits) - 1
                };
                let ticks = (ts[1] & mask).wrapping_sub(ts[0] & mask) & mask;
                device_time = Some(ticks as f64 * f64::from(ctx.timestamp_period) * 1e-9);
            }
        }
        Ok(device_time)
    }
}
