//! Per-device Vulkan context: the logical device, the compute queue, the
//! single descriptor-set layout of the uniform kernel ABI, lazily built
//! compute pipelines (one per op, SPIR-V from WGSL via naga) and the buffer
//! table. Buffers live in host-visible, host-coherent memory (preferring
//! device-local + host-visible when the device exposes it), so `write` and
//! `read` are plain memcpys that never touch the queue.

use crate::instance::{InstanceHolder, PhysicalDesc};
use ash::vk;
use constellation_core::op::{BINDING_IN0, BINDING_IN1, BINDING_OUT, BINDING_PARAMS};
use constellation_core::{BackendKind, Error, OpKind, Result, shaders};
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

/// One host-mapped buffer.
pub struct Buf {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    /// Persistently mapped host pointer (usize so the table is Send).
    pub ptr: usize,
    pub size: u64,
}

pub struct Context {
    // Field order matters only for documentation; Drop is explicit.
    pub holder: Arc<InstanceHolder>,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub timestamp_bits: u32,
    pub timestamp_period: f32,
    pub limits: vk::PhysicalDeviceLimits,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub pipelines: Mutex<HashMap<OpKind, vk::Pipeline>>,
    pub buffers: Mutex<HashMap<u64, Buf>>,
    pub name: String,
    /// Set by the worker when a submission never completed: Drop then
    /// leaks every object instead of waiting on a hung device.
    pub hung: AtomicBool,
    /// Set by the worker when a fence wait failed with a submission
    /// possibly still pending: `free` then leaks allocations (the GPU may
    /// still access them) instead of calling vkFreeMemory.
    pub poisoned: AtomicBool,
    /// Buffers freed while the context was poisoned or hung: kept alive
    /// until Drop, which destroys them only once the device is idle.
    pub graveyard: Mutex<Vec<Buf>>,
}

pub fn dev_err(name: &str, what: &str, e: vk::Result) -> Error {
    if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY || e == vk::Result::ERROR_OUT_OF_HOST_MEMORY {
        return Error::OutOfMemory {
            device: name.to_string(),
            requested: 0,
        };
    }
    Error::device(name, format!("{what}: {e}"))
}

impl Context {
    /// Create the logical device and the shared pipeline layout.
    pub fn new(holder: Arc<InstanceHolder>, pd: &PhysicalDesc) -> Result<Context> {
        let name = pd.info.name.clone();
        let prio = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(pd.queue_family)
            .queue_priorities(&prio)];
        let mut exts = Vec::new();
        if pd.portability_subset {
            exts.push(c"VK_KHR_portability_subset".as_ptr());
        }
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&exts);
        // SAFETY: physical device from this instance; infos outlive the call.
        let device = unsafe { holder.instance.create_device(pd.physical, &info, None) }
            .map_err(|e| dev_err(&name, "vkCreateDevice", e))?;
        // SAFETY: family/index were requested in `info`.
        let queue = unsafe { device.get_device_queue(pd.queue_family, 0) };
        let binding = |b: u32, ty: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [
            binding(BINDING_IN0, vk::DescriptorType::STORAGE_BUFFER),
            binding(BINDING_IN1, vk::DescriptorType::STORAGE_BUFFER),
            binding(BINDING_OUT, vk::DescriptorType::STORAGE_BUFFER),
            binding(BINDING_PARAMS, vk::DescriptorType::UNIFORM_BUFFER),
        ];
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: valid device; on failure the device is destroyed below.
        let set_layout = match unsafe { device.create_descriptor_set_layout(&layout_info, None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe { device.destroy_device(None) };
                return Err(dev_err(&name, "vkCreateDescriptorSetLayout", e));
            }
        };
        let layouts = [set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        // SAFETY: valid device and set layout.
        let pipeline_layout = match unsafe { device.create_pipeline_layout(&pl_info, None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe {
                    device.destroy_descriptor_set_layout(set_layout, None);
                    device.destroy_device(None);
                }
                return Err(dev_err(&name, "vkCreatePipelineLayout", e));
            }
        };
        Ok(Context {
            holder,
            device,
            queue,
            queue_family: pd.queue_family,
            timestamp_bits: pd.timestamp_bits,
            timestamp_period: pd.props.limits.timestamp_period,
            limits: pd.props.limits,
            mem: pd.mem,
            set_layout,
            pipeline_layout,
            pipelines: Mutex::new(HashMap::new()),
            buffers: Mutex::new(HashMap::new()),
            name,
            hung: AtomicBool::new(false),
            poisoned: AtomicBool::new(false),
            graveyard: Mutex::new(Vec::new()),
        })
    }

    /// The compute pipeline for `op`, compiling WGSL -> SPIR-V on first use.
    pub fn pipeline(&self, op: OpKind) -> Result<vk::Pipeline> {
        let mut map = self.pipelines.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(&p) = map.get(&op) {
            return Ok(p);
        }
        let words = shaders::wgsl_to_spirv(op.kernel_name())?;
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: naga-validated SPIR-V words; valid device.
        let module = unsafe { self.device.create_shader_module(&sm_info, None) }.map_err(|e| {
            Error::KernelCompile {
                backend: BackendKind::Vulkan,
                message: format!("vkCreateShaderModule {}: {e}", op.kernel_name()),
            }
        })?;
        let entry =
            std::ffi::CString::new(op.kernel_name()).map_err(|e| Error::Internal(e.to_string()))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipeline_layout);
        // SAFETY: module/layout valid; the module may be destroyed after
        // pipeline creation.
        let res = unsafe {
            let r = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            self.device.destroy_shader_module(module, None);
            r
        };
        let pipeline = res.map_err(|(_, e)| Error::KernelCompile {
            backend: BackendKind::Vulkan,
            message: format!("vkCreateComputePipelines {}: {e}", op.kernel_name()),
        })?[0];
        map.insert(op, pipeline);
        Ok(pipeline)
    }

    /// Memory type candidates for host-mapped buffers, best first.
    fn memory_types(&self, type_bits: u32) -> Vec<u32> {
        use vk::MemoryPropertyFlags as F;
        let wanted = [
            F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
            F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
            F::HOST_VISIBLE | F::HOST_COHERENT,
        ];
        let types = &self.mem.memory_types[..self.mem.memory_type_count as usize];
        let mut out = Vec::new();
        for w in wanted {
            for (i, t) in types.iter().enumerate() {
                let i = i as u32;
                if type_bits & (1 << i) != 0 && t.property_flags.contains(w) && !out.contains(&i) {
                    out.push(i);
                }
            }
        }
        out
    }

    /// Create a host-mapped buffer of at least `bytes` (min 16) bytes.
    pub fn create_buffer(&self, bytes: u64, usage: vk::BufferUsageFlags) -> Result<Buf> {
        let size = bytes.max(16).next_multiple_of(16);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let d = &self.device;
        // SAFETY: valid device; every created object is destroyed on error.
        unsafe {
            let buffer = d
                .create_buffer(&info, None)
                .map_err(|e| dev_err(&self.name, "vkCreateBuffer", e))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let mut last = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
            for ty in self.memory_types(req.memory_type_bits) {
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty);
                let memory = match d.allocate_memory(&alloc, None) {
                    Ok(m) => m,
                    Err(e) => {
                        last = e;
                        continue;
                    }
                };
                let bound = d.bind_buffer_memory(buffer, memory, 0).and_then(|_| {
                    d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                });
                match bound {
                    Ok(ptr) => {
                        return Ok(Buf {
                            buffer,
                            memory,
                            ptr: ptr as usize,
                            size,
                        });
                    }
                    Err(e) => {
                        d.free_memory(memory, None);
                        last = e;
                    }
                }
            }
            d.destroy_buffer(buffer, None);
            Err(
                match dev_err(&self.name, "allocate host-visible memory", last) {
                    Error::OutOfMemory { device, .. } => Error::OutOfMemory {
                        device,
                        requested: bytes,
                    },
                    e => e,
                },
            )
        }
    }

    /// Destroy a buffer (memory is unmapped implicitly by vkFreeMemory).
    pub fn destroy_buffer(&self, b: &Buf) {
        // SAFETY: the caller guarantees no in-flight use (executor contract).
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the worker thread has exited (it owns an Arc<Context>), so
        // nothing else uses these objects. A hung GPU makes
        // vkDeviceWaitIdle return DEVICE_LOST rather than block forever on
        // conformant drivers. If the worker saw a submission that never
        // completed, everything is leaked instead (bounded shutdown).
        if *self.hung.get_mut() {
            return;
        }
        unsafe {
            let idle = self.device.device_wait_idle().is_ok();
            if !idle && *self.poisoned.get_mut() {
                // Pending work may still reference these objects.
                return;
            }
            let bufs = std::mem::take(self.buffers.get_mut().unwrap_or_else(|p| p.into_inner()));
            for b in bufs.values() {
                self.destroy_buffer(b);
            }
            let dead = std::mem::take(self.graveyard.get_mut().unwrap_or_else(|p| p.into_inner()));
            for b in &dead {
                self.destroy_buffer(b);
            }
            let pipes = std::mem::take(self.pipelines.get_mut().unwrap_or_else(|p| p.into_inner()));
            for p in pipes.values() {
                self.device.destroy_pipeline(*p, None);
            }
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_device(None);
        }
    }
}
