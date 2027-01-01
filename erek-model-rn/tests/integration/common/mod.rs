//! Shared programmatic `erek_ir::Module` builder helpers for `erek-model-rn`
//! L1 integration tests (zero binary blobs, 100% `verify_module`-validated).

#![allow(
    dead_code,
    reason = "shared test builder methods used selectively across integration suites"
)]

use erek_ir::consts::{Const, LitMethodKind};
use erek_ir::frame::FrameAbi;
use erek_ir::function::{Block, Edge, EdgeKind, FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{BlockId, ClassId, ConstId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{
    ClassData, ClassRole, EsModule, ExportDecl, FuncRole, FunctionKind, ImportDecl, Module,
    ModuleRecord, ModuleRecordKind, ModuleRequest,
};
use erek_ir::op::{CallKind, DefineClassData, EnvBase, LexEnvKind, ModuleVarKind, Op, PhiInput};
use erek_ir::ty::Ty;

pub struct IrTestBuilder {
    pub module: Module,
    pub global_cid: ClassId,
}

impl IrTestBuilder {
    pub fn new() -> Self {
        let mut module = Module::new();
        let desc = module.sym.intern("L_GLOBAL;");
        let name = module.sym.intern("_GLOBAL");
        let mut cls = ClassData::new(desc, name);
        cls.role = ClassRole::Global;
        let global_cid = ClassId::new(0);
        module.classes.push(cls);
        Self { module, global_cid }
    }

    pub fn intern(&mut self, s: &str) -> Sym {
        self.module.sym.intern(s)
    }

    pub fn add_esm_class(&mut self, rel_path: &str) -> ClassId {
        let desc_s = format!("L{rel_path};");
        let desc = self.module.sym.intern(&desc_s);
        let name = self.module.sym.intern(rel_path);
        let mut cls = ClassData::new(desc, name);
        cls.role = ClassRole::ModuleRecord;
        let cid = ClassId::new(self.module.classes.len() as u32);
        self.module.classes.push(cls);
        cid
    }

    pub fn add_normal_class(&mut self, class_name: &str) -> ClassId {
        let desc = self.module.sym.intern(&format!("L{class_name};"));
        let name = self.module.sym.intern(class_name);
        let cid = ClassId::new(self.module.classes.len() as u32);
        self.module.classes.push(ClassData::new(desc, name));
        cid
    }

    pub fn add_fn(&mut self, c: ClassId, s: &str, n: usize) -> (FuncId, BlockId, Vec<ValueId>) {
        let k = FunctionKind::Function;
        let a = FrameAbi::HERMES_DEFAULT;
        self.add_func(c, s, k, FuncRole::Normal, a, n)
    }

    pub fn add_cjs_fn(&mut self, rel: &str, id: u32) -> (FuncId, BlockId, Vec<ValueId>) {
        let cid = self.add_esm_class(rel);
        let (f, b, p) = self.add_fn(cid, rel, 7);
        let (name, module_id) = (self.intern(rel), Some(id));
        let (owner_class, entry_func) = (Some(cid), Some(f));
        let kind = ModuleRecordKind::Cjs { module_id };
        self.module.add_module_record(ModuleRecord {
            name,
            owner_class,
            entry_func,
            kind,
        });
        (f, b, p)
    }

    pub fn attach_esm_record(
        &mut self,
        cid: ClassId,
        name_str: &str,
        entry_func: FuncId,
        imports: &[(&str, &str, &str)],
        local_exports: &[(&str, &str)],
    ) {
        let name = self.module.sym.intern(name_str);
        let mut esm = EsModule::default();
        for &(local, import_name, req) in imports {
            let req_sym = self.module.sym.intern(req);
            if !esm.module_requests.iter().any(|r| r.specifier == req_sym) {
                esm.module_requests.push(ModuleRequest {
                    specifier: req_sym,
                    lazy: false,
                });
            }
            esm.imports.push(ImportDecl::Regular {
                local_name: self.module.sym.intern(local),
                import_name: self.module.sym.intern(import_name),
                module_request: req_sym,
            });
        }
        for &(local, export_name) in local_exports {
            esm.exports.push(ExportDecl::Local {
                local_name: self.module.sym.intern(local),
                export_name: self.module.sym.intern(export_name),
            });
        }
        self.module.add_module_record(ModuleRecord {
            name,
            owner_class: Some(cid),
            entry_func: Some(entry_func),
            kind: ModuleRecordKind::Esm(esm),
        });
    }

    pub fn add_func(
        &mut self,
        cid: ClassId,
        name: &str,
        kind: FunctionKind,
        role: FuncRole,
        abi: FrameAbi,
        formal_count: usize,
    ) -> (FuncId, BlockId, Vec<ValueId>) {
        let sym = self.module.sym.intern(name);
        let fid = FuncId::new(self.module.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.role = role;
        fd.frame_abi = abi;

        let hidden = match abi {
            FrameAbi::HERMES_DEFAULT => 1usize,
            _ => 3usize,
        };
        let total_params = hidden + formal_count;
        let mut params = Vec::with_capacity(total_params);
        for i in 0..total_params {
            let vid = ValueId::new(self.module.values.len() as u32);
            self.module.values.push(Value {
                def: ValueDef::Param(i as u16),
                ty: Ty::Any,
            });
            params.push(vid);
        }
        fd.params.clone_from(&params);

        let bid = BlockId::new(self.module.blocks.len() as u32);
        self.module.blocks.push(Block {
            preds: Vec::new(),
            insts: Vec::new(),
        });
        fd.blocks.push(bid);

        self.module.functions.push(fd);
        self.module.classes[cid.index()].methods.push(fid);
        (fid, bid, params)
    }

    pub fn emit_val(&mut self, block: BlockId, op: Op) -> (InstId, ValueId) {
        let iid = InstId::new(self.module.insts.len() as u32);
        let vid = ValueId::new(self.module.values.len() as u32);
        self.module.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        self.module.insts.push(Inst {
            op,
            result: Some(vid),
            block,
            loc: None,
        });
        self.module.blocks[block.index()].insts.push(iid);
        (iid, vid)
    }

    pub fn emit_void(&mut self, block: BlockId, op: Op) -> InstId {
        let iid = InstId::new(self.module.insts.len() as u32);
        self.module.insts.push(Inst {
            op,
            result: None,
            block,
            loc: None,
        });
        self.module.blocks[block.index()].insts.push(iid);
        iid
    }

    pub fn const_undef(&mut self, block: BlockId) -> ValueId {
        let cid = self.module.consts.intern(Const::Undefined);
        self.emit_val(block, Op::LoadConst(cid)).1
    }

    pub fn const_i32(&mut self, block: BlockId, n: u32) -> ValueId {
        let cid = self.module.consts.intern(Const::Int32(n));
        self.emit_val(block, Op::LoadConst(cid)).1
    }

    pub fn intern_u32_const(&mut self, n: u32) -> ConstId {
        let c = if i32::try_from(n).is_ok() {
            Const::Int32(n)
        } else {
            Const::Number(f64::from(n).to_bits())
        };
        self.module.consts.intern(c)
    }

    pub fn const_u32(&mut self, block: BlockId, n: u32) -> ValueId {
        let cid = self.intern_u32_const(n);
        self.emit_val(block, Op::LoadConst(cid)).1
    }

    pub fn const_str(&mut self, block: BlockId, s: &str) -> ValueId {
        let sym = self.module.sym.intern(s);
        let cid = self.module.consts.intern(Const::String(sym));
        self.emit_val(block, Op::LoadConst(cid)).1
    }

    pub fn const_u32_array(&mut self, block: BlockId, elems: &[u32]) -> ValueId {
        let items: Vec<ConstId> = elems.iter().map(|&n| self.intern_u32_const(n)).collect();
        let shape = self.module.consts.push_array(items);
        self.emit_val(block, Op::AllocArray { shape: Some(shape) })
            .1
    }

    pub fn empty_object(&mut self, block: BlockId) -> ValueId {
        let shape = self.module.consts.push_object([]);
        self.emit_val(block, Op::AllocObject { shape }).1
    }

    pub fn get_global(&mut self, block: BlockId, name: &str) -> ValueId {
        let undef = self.const_undef(block);
        let sym = self.module.sym.intern(name);
        self.emit_val(
            block,
            Op::TryGetGlobal {
                name: sym,
                default: Some(undef),
            },
        )
        .1
    }

    pub fn load_prop(&mut self, block: BlockId, obj: ValueId, prop: &str) -> ValueId {
        let sym = self.module.sym.intern(prop);
        self.emit_val(
            block,
            Op::LoadProp {
                object: obj,
                name: sym,
            },
        )
        .1
    }

    pub fn load_prop_dyn(&mut self, block: BlockId, obj: ValueId, key: ValueId) -> ValueId {
        self.emit_val(block, Op::LoadPropDyn { object: obj, key }).1
    }

    pub fn load_idx(&mut self, block: BlockId, obj: ValueId, idx: u32) -> ValueId {
        let idx_v = self.const_i32(block, idx);
        self.emit_val(
            block,
            Op::LoadPropIdx {
                object: obj,
                index: idx_v,
            },
        )
        .1
    }

    pub fn store_prop(&mut self, block: BlockId, obj: ValueId, prop: &str, val: ValueId) {
        let sym = self.module.sym.intern(prop);
        self.emit_void(
            block,
            Op::StoreProp {
                object: obj,
                name: sym,
                value: val,
            },
        );
    }

    pub fn store_idx(&mut self, block: BlockId, obj: ValueId, idx: u32, val: ValueId) {
        let idx_v = self.const_i32(block, idx);
        self.emit_void(
            block,
            Op::StorePropIdx {
                object: obj,
                index: idx_v,
                value: val,
            },
        );
    }

    pub fn define_func(&mut self, block: BlockId, body: FuncId, length: u16) -> ValueId {
        self.emit_val(
            block,
            Op::DefineFunc {
                body,
                env: EnvBase::Current,
                captures: Vec::new(),
                length,
            },
        )
        .1
    }

    pub fn define_class(
        &mut self,
        block: BlockId,
        ctor: FuncId,
        heritage: Option<ValueId>,
        methods: &[(&str, FuncId)],
    ) -> ValueId {
        let mut items = Vec::with_capacity(methods.len() * 2);
        for &(mname, mfid) in methods {
            let s = self.module.sym.intern(mname);
            items.push(self.module.consts.intern(Const::String(s)));
            items.push(self.module.consts.intern(Const::MethodRef {
                func: mfid,
                kind: LitMethodKind::Method,
            }));
        }
        let members = self.module.consts.push_array(items);
        self.emit_val(
            block,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage,
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        )
        .1
    }

    pub fn new_lex_env(&mut self, block: BlockId, num_vars: u16) -> ValueId {
        self.emit_val(
            block,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars,
                kind: LexEnvKind::Plain,
            },
        )
        .1
    }

    pub fn put_lex(&mut self, block: BlockId, level: u16, slot: u16, val: ValueId) {
        self.emit_void(
            block,
            Op::PutLexVar {
                env: EnvBase::Current,
                level,
                slot,
                value: val,
                kind: LexEnvKind::Plain,
            },
        );
    }

    pub fn get_lex(&mut self, block: BlockId, level: u16, slot: u16) -> ValueId {
        self.emit_val(
            block,
            Op::GetLexVar {
                env: EnvBase::Current,
                level,
                slot,
                kind: LexEnvKind::Plain,
            },
        )
        .1
    }

    pub fn load_external_var(&mut self, block: BlockId, index: u32) -> ValueId {
        self.emit_val(
            block,
            Op::LoadModuleVar {
                index,
                kind: ModuleVarKind::External,
            },
        )
        .1
    }

    pub fn store_local_var(&mut self, block: BlockId, index: u32, val: ValueId) {
        self.emit_void(block, Op::StoreModuleVar { index, value: val });
    }

    pub fn mov(&mut self, block: BlockId, src: ValueId) -> ValueId {
        self.emit_val(block, Op::Mov { src }).1
    }

    pub fn load_prop_dyn_str(&mut self, b: BlockId, object: ValueId, prop: &str) -> ValueId {
        let key = self.const_str(b, prop);
        self.load_prop_dyn(b, object, key)
    }

    pub fn store_prop_dyn_str(&mut self, b: BlockId, object: ValueId, prop: &str, value: ValueId) {
        let key = self.const_str(b, prop);
        self.emit_void(b, Op::StorePropDyn { object, key, value });
    }

    pub fn require_id(&mut self, b: BlockId, id: u32) -> ValueId {
        let specifier = self.const_u32(b, id);
        self.emit_val(b, Op::RequireModule { specifier }).1
    }

    pub fn add_block(&mut self, fid: FuncId) -> BlockId {
        let bid = BlockId::new(self.module.blocks.len() as u32);
        let (preds, insts) = (Vec::new(), Vec::new());
        self.module.blocks.push(Block { preds, insts });
        self.module.functions[fid.index()].blocks.push(bid);
        bid
    }

    pub fn branch(&mut self, from: BlockId, dest: BlockId) {
        self.emit_void(from, Op::Branch { dest });
        let kind = EdgeKind::Normal;
        self.module.blocks[dest.index()]
            .preds
            .push(Edge { from, kind });
    }

    pub fn cond_branch(&mut self, from: BlockId, cond: ValueId, t: BlockId, f: BlockId) {
        let (true_dest, false_dest, kind) = (t, f, EdgeKind::Normal);
        self.emit_void(
            from,
            Op::CondBranch {
                cond,
                true_dest,
                false_dest,
            },
        );
        for d in [t, f] {
            self.module.blocks[d.index()]
                .preds
                .push(Edge { from, kind });
        }
    }

    pub fn next_cond_arm(&mut self, f: FuncId, cur: &mut BlockId, split: bool) -> BlockId {
        if !split {
            return *cur;
        }
        let cid = self.module.consts.intern(Const::Bool(false));
        let cond = self.emit_val(*cur, Op::LoadConst(cid)).1;
        let (arm, next) = (self.add_block(f), self.add_block(f));
        self.cond_branch(*cur, cond, arm, next);
        *cur = next;
        arm
    }

    pub fn cyclic_phi_hop(&mut self, f: FuncId, b0: BlockId, v0: ValueId) -> (BlockId, ValueId) {
        let cid = self.module.consts.intern(Const::Bool(false));
        let cond = self.emit_val(b0, Op::LoadConst(cid)).1;
        let [b_exit, b_latch, b_hdr] = std::array::from_fn(|_| self.add_block(f));
        self.branch(b0, b_hdr);
        let (phi_iid, phi_v) = self.emit_val(b_hdr, Op::Phi { entries: vec![] });
        self.cond_branch(b_hdr, cond, b_latch, b_exit);
        let back_v = self.mov(b_latch, phi_v);
        self.branch(b_latch, b_hdr);
        let entries = vec![PhiInput::normal(b0, v0), PhiInput::normal(b_latch, back_v)];
        self.module.insts[phi_iid.index()].op = Op::Phi { entries };
        (b_exit, self.mov(b_exit, phi_v))
    }

    pub fn add_reverse_cjs_reexport_chain(&mut self, prefix: &str, start_id: u32, count: u32) {
        for mid in start_id..(start_id + count) {
            let (f, b, p) = self.add_cjs_fn(&format!("src/{prefix}_{mid}.js"), mid);
            let next_mod = self.require_id(b, mid + 1);
            let (b_exit, cyc_mod) = self.cyclic_phi_hop(f, b, next_mod);
            self.store_prop(b_exit, p[5], "exports", cyc_mod);
            self.ret(b_exit, Some(cyc_mod));
        }
    }

    pub fn build_reverse_esm_chain(
        &mut self,
        prefix: &str,
        stages: usize,
        tail_imports: &[(&str, &str, &str)],
        consume_fn: impl FnOnce(&mut Self, BlockId, ValueId),
        produce_fn: impl FnOnce(&mut Self, FuncId, BlockId) -> (BlockId, ValueId),
    ) {
        let cids: Vec<_> = (0..stages)
            .map(|k| self.add_esm_class(&format!("src/{prefix}_{k}.js")))
            .collect();
        let mut consumer = Some(consume_fn);
        let exports = [("out_slot", "v"), ("scratch", "scratch")];
        for (k, &cid) in cids.iter().enumerate().take(stages - 1) {
            let use_lex = k % 2 == 0;
            let (f_h, b_h, _) = self.add_fn(cid, "stage_helper", 0);
            let (f_e, b_e, _) = self.add_fn(cid, "func_main_0", 0);
            self.module.functions[f_e.index()].role = FuncRole::ModuleInit;
            let (rel, next_req) = (
                format!("src/{prefix}_{k}.js"),
                format!("./{prefix}_{}.js", k + 1),
            );
            self.attach_esm_record(cid, &rel, f_e, &[("in_slot", "v", &next_req)], &exports);
            let v_in = if use_lex {
                self.get_lex(b_h, 0, 0)
            } else {
                let kind = ModuleVarKind::Local;
                self.emit_val(b_h, Op::LoadModuleVar { index: 1, kind }).1
            };
            let (b_end, v_cyc) = self.cyclic_phi_hop(f_h, b_h, v_in);
            if use_lex {
                self.put_lex(b_end, 0, 0, v_cyc);
            } else {
                self.store_local_var(b_end, 1, v_cyc);
            }
            if let Some(consume) = consumer.take() {
                consume(self, b_end, v_cyc);
            } else {
                let v_out = self.mov(b_end, v_cyc);
                self.store_local_var(b_end, 0, v_out);
                self.ret(b_end, None);
            }
            let ext_v = self.load_external_var(b_e, 0);
            let ext_mov = self.mov(b_e, ext_v);
            if use_lex {
                let _ = self.new_lex_env(b_e, 1);
                self.put_lex(b_e, 0, 0, ext_mov);
            } else {
                self.store_local_var(b_e, 1, ext_mov);
            }
            let (h_cls, undef) = (self.define_func(b_e, f_h, 0), self.const_undef(b_e));
            let _ = self.call(b_e, h_cls, Some(undef), Vec::new());
            self.ret(b_e, None);
        }
        let last = stages - 1;
        let (f_last, b_last, _) = self.add_fn(cids[last], "func_main_0", 0);
        self.module.functions[f_last.index()].role = FuncRole::ModuleInit;
        let (last_rel, out) = (format!("src/{prefix}_{last}.js"), [("out_slot", "v")]);
        self.attach_esm_record(cids[last], &last_rel, f_last, tail_imports, &out);
        let (b_end, seed_val) = produce_fn(self, f_last, b_last);
        self.store_local_var(b_end, 0, seed_val);
        self.ret(b_end, None);
    }

    pub fn call_global(&mut self, block: BlockId, name: &str, args: Vec<ValueId>) -> ValueId {
        let f = self.get_global(block, name);
        let undef = self.const_undef(block);
        self.call(block, f, Some(undef), args)
    }

    pub fn call(
        &mut self,
        block: BlockId,
        callee: ValueId,
        this: Option<ValueId>,
        args: Vec<ValueId>,
    ) -> ValueId {
        self.emit_val(
            block,
            Op::Call {
                callee,
                this,
                args,
                kind: CallKind::Direct,
            },
        )
        .1
    }

    pub fn call_m(&mut self, b: BlockId, r: ValueId, m: &str, a: &[ValueId]) -> (InstId, ValueId) {
        let f = self.load_prop(b, r, m);
        let v = self.call(b, f, Some(r), a.to_vec());
        (InstId::new(self.module.insts.len() as u32 - 1), v)
    }

    pub fn call_m_s(&mut self, b: BlockId, r: ValueId, m: &str, k: &str) -> (InstId, ValueId) {
        let kv = self.const_str(b, k);
        self.call_m(b, r, m, &[kv])
    }

    pub fn call_m_kv(&mut self, b: BlockId, r: ValueId, m: &str, k: &str, v: ValueId) -> ValueId {
        let kv = self.const_str(b, k);
        self.call_m(b, r, m, &[kv, v]).1
    }

    pub fn call_method(
        &mut self,
        block: BlockId,
        recv: ValueId,
        method: &str,
        args: Vec<ValueId>,
    ) -> ValueId {
        self.call_m(block, recv, method, &args).1
    }

    pub fn call_new(&mut self, block: BlockId, callee: ValueId, args: Vec<ValueId>) -> ValueId {
        self.emit_val(
            block,
            Op::Call {
                callee,
                this: None,
                args,
                kind: CallKind::New,
            },
        )
        .1
    }

    pub fn ret(&mut self, block: BlockId, val: Option<ValueId>) {
        self.emit_void(block, Op::Return { value: val });
    }
}

impl Default for IrTestBuilder {
    fn default() -> Self {
        Self::new()
    }
}
