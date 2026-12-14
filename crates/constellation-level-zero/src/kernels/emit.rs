//! A tiny structured emitter on top of `rspirv::dr::Builder` for
//! OpenCL-flavoured SPIR-V kernels: Physical64 addressing, `CrossWorkgroup`
//! float pointers, a by-value `KernelParams` argument (`Function` pointer
//! decorated `FuncParamAttr ByVal`, as llvm-spirv emits for OpenCL C struct
//! arguments), 64-bit built-in id vectors, structured if/loop helpers.

use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{
    self, AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel,
    FunctionControl, FunctionParameterAttribute, LoopControl, MemoryAccess, MemoryModel,
    SelectionControl, StorageClass, Word,
};
use std::collections::HashMap;

pub type BResult<T> = Result<T, rspirv::dr::Error>;

/// OpenCL.std extended-instruction numbers used by the kernels.
pub const CL_EXP: u32 = 19;
pub const CL_FMA: u32 = 26;
pub const CL_FMAX: u32 = 27;

/// `KernelParams` field indices (core::op::KernelParams, repr(C)).
pub const P_M: u32 = 0;
pub const P_N: u32 = 1;
pub const P_K: u32 = 2;
pub const P_ALPHA: u32 = 4;
pub const P_VALUE: u32 = 5;

/// Workgroup scope (OpenCL `barrier(CLK_LOCAL_MEM_FENCE)` =
/// OpControlBarrier Workgroup Workgroup WorkgroupMemory|SequentiallyConsistent).
const SCOPE_WORKGROUP: u32 = 2;
const SEM_WG_SEQCST: u32 = 0x100 | 0x10;

pub struct Emitter {
    pub b: Builder,
    pub bool_: Word,
    pub u32_: Word,
    pub u64_: Word,
    pub f32_: Word,
    pub v3u64: Word,
    pub p_global: Word,
    p_input_v3: Word,
    p_func_u32: Word,
    p_func_f32: Word,
    p_func_u64: Word,
    p_wg_f32: Word,
    p_wg_arr: Word,
    pub opencl: Word,
    consts: HashMap<(Word, u64), Word>,
    builtins: HashMap<u32, Word>,
    /// Function-local variables must be declared in the entry block.
    pub in0: Word,
    pub in1: Word,
    pub out: Word,
    params: Word,
    fn_id: Word,
}

impl Emitter {
    /// Module preamble plus the kernel function header; the entry block is
    /// open on return.
    pub fn begin() -> BResult<Emitter> {
        let mut b = Builder::new();
        b.set_version(1, 2);
        b.capability(Capability::Addresses);
        b.capability(Capability::Kernel);
        b.capability(Capability::Int64);
        let opencl = b.ext_inst_import("OpenCL.std");
        b.memory_model(AddressingModel::Physical64, MemoryModel::OpenCL);
        let void = b.type_void();
        let bool_ = b.type_bool();
        let u32_ = b.type_int(32, 0);
        let u64_ = b.type_int(64, 0);
        let f32_ = b.type_float(32, None);
        let v3u64 = b.type_vector(u64_, 3);
        // struct KernelParams { u32 m, n, k, _pad0; f32 alpha, value, _pad1[2] }
        let params_ty = b.type_struct([u32_, u32_, u32_, u32_, f32_, f32_, f32_, f32_]);
        let p_global = b.type_pointer(None, StorageClass::CrossWorkgroup, f32_);
        let p_input_v3 = b.type_pointer(None, StorageClass::Input, v3u64);
        let p_func_params = b.type_pointer(None, StorageClass::Function, params_ty);
        let p_func_u32 = b.type_pointer(None, StorageClass::Function, u32_);
        let p_func_f32 = b.type_pointer(None, StorageClass::Function, f32_);
        let p_func_u64 = b.type_pointer(None, StorageClass::Function, u64_);
        let p_wg_f32 = b.type_pointer(None, StorageClass::Workgroup, f32_);
        let c256 = b.constant_bit32(u32_, 256);
        let arr = b.type_array(f32_, c256);
        let p_wg_arr = b.type_pointer(None, StorageClass::Workgroup, arr);
        let fn_ty = b.type_function(void, [p_global, p_global, p_global, p_func_params]);
        let fn_id = b.begin_function(void, None, FunctionControl::NONE, fn_ty)?;
        let in0 = b.function_parameter(p_global)?;
        let in1 = b.function_parameter(p_global)?;
        let out = b.function_parameter(p_global)?;
        let params = b.function_parameter(p_func_params)?;
        b.decorate(
            params,
            Decoration::FuncParamAttr,
            [Operand::FunctionParameterAttribute(
                FunctionParameterAttribute::ByVal,
            )],
        );
        b.decorate(params, Decoration::Alignment, [Operand::LiteralBit32(16)]);
        for p in [in0, in1, out] {
            b.decorate(p, Decoration::Alignment, [Operand::LiteralBit32(4)]);
        }
        b.begin_block(None)?;
        let mut e = Emitter {
            b,
            bool_,
            u32_,
            u64_,
            f32_,
            v3u64,
            p_global,
            p_input_v3,
            p_func_u32,
            p_func_f32,
            p_func_u64,
            p_wg_f32,
            p_wg_arr,
            opencl,
            consts: HashMap::new(),
            builtins: HashMap::new(),
            in0,
            in1,
            out,
            params,
            fn_id,
        };
        e.consts.insert((u32_, 256), c256);
        Ok(e)
    }

    /// Close the function, declare the entry point and assemble the words.
    pub fn finish(mut self, name: &str, local_size: [u32; 3]) -> BResult<Vec<u32>> {
        use rspirv::binary::Assemble;
        self.b.ret()?;
        self.b.end_function()?;
        let interface: Vec<Word> = self.builtins.values().copied().collect();
        self.b
            .entry_point(ExecutionModel::Kernel, self.fn_id, name, interface);
        self.b
            .execution_mode(self.fn_id, ExecutionMode::LocalSize, local_size);
        self.b.name(self.fn_id, name);
        Ok(self.b.module().assemble())
    }

    pub fn const_u32(&mut self, v: u32) -> Word {
        let t = self.u32_;
        *self
            .consts
            .entry((t, u64::from(v)))
            .or_insert_with(|| self.b.constant_bit32(t, v))
    }

    pub fn const_u64(&mut self, v: u64) -> Word {
        let t = self.u64_;
        *self
            .consts
            .entry((t, v))
            .or_insert_with(|| self.b.constant_bit64(t, v))
    }

    pub fn const_f32(&mut self, v: f32) -> Word {
        let t = self.f32_;
        *self
            .consts
            .entry((t, u64::from(v.to_bits())))
            .or_insert_with(|| self.b.constant_bit32(t, v.to_bits()))
    }

    /// Component `c` of a 64-bit built-in id vector (declared on first use).
    pub fn builtin(&mut self, which: BuiltIn, c: u32) -> BResult<Word> {
        let key = which as u32;
        let var = match self.builtins.get(&key) {
            Some(&v) => v,
            None => {
                let v = self.b.id();
                let inst = rspirv::dr::Instruction::new(
                    spirv::Op::Variable,
                    Some(self.p_input_v3),
                    Some(v),
                    vec![Operand::StorageClass(StorageClass::Input)],
                );
                self.b.module_mut().types_global_values.push(inst);
                self.b
                    .decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(which)]);
                self.b.decorate(v, Decoration::Constant, []);
                self.builtins.insert(key, v);
                v
            }
        };
        let vec = self.b.load(
            self.v3u64,
            None,
            var,
            Some(MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(32)],
        )?;
        self.b.composite_extract(self.u64_, None, vec, [c])
    }

    /// A field of the by-value params block (u32 fields are widened to u64).
    pub fn param_u64(&mut self, field: u32) -> BResult<Word> {
        let idx = self.const_u32(field);
        let p = self
            .b
            .in_bounds_access_chain(self.p_func_u32, None, self.params, [idx])?;
        let v = self.b.load(self.u32_, None, p, None, [])?;
        self.b.u_convert(self.u64_, None, v)
    }

    pub fn param_f32(&mut self, field: u32) -> BResult<Word> {
        let idx = self.const_u32(field);
        let p = self
            .b
            .in_bounds_access_chain(self.p_func_f32, None, self.params, [idx])?;
        self.b.load(self.f32_, None, p, None, [])
    }

    fn global_ptr(&mut self, base: Word, idx: Word) -> BResult<Word> {
        self.b
            .in_bounds_ptr_access_chain(self.p_global, None, base, idx, [])
    }

    pub fn load_global(&mut self, base: Word, idx: Word) -> BResult<Word> {
        let p = self.global_ptr(base, idx)?;
        self.b.load(
            self.f32_,
            None,
            p,
            Some(MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(4)],
        )
    }

    pub fn store_global(&mut self, base: Word, idx: Word, v: Word) -> BResult<()> {
        let p = self.global_ptr(base, idx)?;
        self.b.store(
            p,
            v,
            Some(MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(4)],
        )
    }

    /// Module-scope `__local float[256]`.
    pub fn local_array(&mut self) -> Word {
        let v = self.b.id();
        let inst = rspirv::dr::Instruction::new(
            spirv::Op::Variable,
            Some(self.p_wg_arr),
            Some(v),
            vec![Operand::StorageClass(StorageClass::Workgroup)],
        );
        self.b.module_mut().types_global_values.push(inst);
        v
    }

    fn local_ptr(&mut self, arr: Word, idx: Word) -> BResult<Word> {
        self.b
            .in_bounds_access_chain(self.p_wg_f32, None, arr, [idx])
    }

    pub fn load_local(&mut self, arr: Word, idx: Word) -> BResult<Word> {
        let p = self.local_ptr(arr, idx)?;
        self.b.load(self.f32_, None, p, None, [])
    }

    pub fn store_local(&mut self, arr: Word, idx: Word, v: Word) -> BResult<()> {
        let p = self.local_ptr(arr, idx)?;
        self.b.store(p, v, None, [])
    }

    /// Function-local variable (call only while the entry block is open and
    /// before any other instruction is emitted in it).
    pub fn var_u64(&mut self) -> Word {
        self.b
            .variable(self.p_func_u64, None, StorageClass::Function, None)
    }

    pub fn var_f32(&mut self) -> Word {
        self.b
            .variable(self.p_func_f32, None, StorageClass::Function, None)
    }

    pub fn load_u64(&mut self, var: Word) -> BResult<Word> {
        self.b.load(self.u64_, None, var, None, [])
    }

    pub fn load_f32(&mut self, var: Word) -> BResult<Word> {
        self.b.load(self.f32_, None, var, None, [])
    }

    pub fn store(&mut self, var: Word, v: Word) -> BResult<()> {
        self.b.store(var, v, None, [])
    }

    pub fn ult(&mut self, a: Word, b: Word) -> BResult<Word> {
        self.b.u_less_than(self.bool_, None, a, b)
    }

    pub fn and(&mut self, a: Word, b: Word) -> BResult<Word> {
        self.b.logical_and(self.bool_, None, a, b)
    }

    pub fn add_u64(&mut self, a: Word, b: Word) -> BResult<Word> {
        self.b.i_add(self.u64_, None, a, b)
    }

    pub fn mul_u64(&mut self, a: Word, b: Word) -> BResult<Word> {
        self.b.i_mul(self.u64_, None, a, b)
    }

    pub fn cl(&mut self, inst: u32, args: &[Word]) -> BResult<Word> {
        let ops = args.iter().map(|&a| Operand::IdRef(a));
        self.b.ext_inst(self.f32_, None, self.opencl, inst, ops)
    }

    pub fn barrier(&mut self) -> BResult<()> {
        let scope = self.const_u32(SCOPE_WORKGROUP);
        let sem = self.const_u32(SEM_WG_SEQCST);
        self.b.control_barrier(scope, scope, sem)
    }

    /// `if (cond) { then }` with a structured merge.
    pub fn if_then(
        &mut self,
        cond: Word,
        then: impl FnOnce(&mut Emitter) -> BResult<()>,
    ) -> BResult<()> {
        let t = self.b.id();
        let m = self.b.id();
        self.b.selection_merge(m, SelectionControl::NONE)?;
        self.b.branch_conditional(cond, t, m, [])?;
        self.b.begin_block(Some(t))?;
        then(self)?;
        self.b.branch(m)?;
        self.b.begin_block(Some(m))?;
        Ok(())
    }

    /// `for (*var = start; cond(*var); *var = step(*var)) body(*var)`, with
    /// `var` a u64 function variable.
    pub fn for_loop(
        &mut self,
        var: Word,
        start: Word,
        cond: impl FnOnce(&mut Emitter, Word) -> BResult<Word>,
        step: impl FnOnce(&mut Emitter, Word) -> BResult<Word>,
        body: impl FnOnce(&mut Emitter, Word) -> BResult<()>,
    ) -> BResult<()> {
        self.store(var, start)?;
        let (header, check, bodyl, cont, merge) = (
            self.b.id(),
            self.b.id(),
            self.b.id(),
            self.b.id(),
            self.b.id(),
        );
        self.b.branch(header)?;
        self.b.begin_block(Some(header))?;
        self.b.loop_merge(merge, cont, LoopControl::NONE, [])?;
        self.b.branch(check)?;
        self.b.begin_block(Some(check))?;
        let i = self.load_u64(var)?;
        let c = cond(self, i)?;
        self.b.branch_conditional(c, bodyl, merge, [])?;
        self.b.begin_block(Some(bodyl))?;
        let i = self.load_u64(var)?;
        body(self, i)?;
        self.b.branch(cont)?;
        self.b.begin_block(Some(cont))?;
        let i = self.load_u64(var)?;
        let next = step(self, i)?;
        self.store(var, next)?;
        self.b.branch(header)?;
        self.b.begin_block(Some(merge))?;
        Ok(())
    }
}
