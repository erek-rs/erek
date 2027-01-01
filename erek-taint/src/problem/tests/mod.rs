mod arity_and_scaling;
mod callee_param_relevance;
mod channel_dispatch;
mod channel_postings;
mod deep_chain_convergence;
mod fact_subsumption;
mod fixpoint_convergence;
mod local_sparse_flow;
mod scaling;
mod scc_widening;
mod sparse;
mod sparse_relevance;
mod worklist_convergence;

use erek_analysis::dataflow::heap::{FieldChain, FieldKey, Rung0AliasOracle};
use erek_analysis::dataflow::ifds::IfdsProblem;
use erek_ir::{CallKind, Const, ValueDef};

use super::*;
use crate::fact::{TaintBase, TaintFact, UNCAUGHT_EXCEPTION_VALUE};
use erek_ir::function::{Block, FunctionData, Inst, Value};
use erek_ir::module::{ClassData, FunctionKind, Modifiers};
use erek_ir::ty::Ty;

#[test]
fn func_bitset_and_lazy_liveness_and_global_reader_index_work_across_boundaries() {
    let mut bs = FuncBitSet::new(131);
    for &idx in &[0usize, 1, 63, 64, 65, 127, 128, 130] {
        assert!(!bs.get(idx));
        assert!(bs.set(idx));
        assert!(!bs.set(idx));
        assert!(bs.get(idx));
    }
    assert!(!bs.get(62));
    assert!(!bs.get(500));

    let all = FuncBitSet::new_all_set(66);
    assert!(all.get(0) && all.get(63) && all.get(65));
    assert!(!all.get(66) && !all.get(127) && !all.get(200));

    // Build >65 functions so `GlobalReaderIndex` and `LocalLiveness` exercise
    // multi-word `FuncBitSet` cones and both `Dense` and `Sparse` `InstLocMap`s.
    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_glob, n_glob));

    let mut fids = Vec::new();
    for i in 0..70 {
        let name = format!("f_{i}");
        let sym = m.sym.intern(&name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[0].methods.push(fid);
        fids.push((fid, bid));
    }

    // `f_0`: first instruction at InstId(0); we will append another instruction to `f_0`
    // after populating `f_1..f_69` so `f_0` exercises `InstLocMap::Sparse`!
    let g_sym = m.sym.intern("SHARED_G");
    let v0 = ValueId::new(m.values.len() as u32);
    let i0 = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::TryGetGlobal {
            name: g_sym,
            default: None,
        },
        result: Some(v0),
        block: fids[0].1,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(i0),
        ty: Ty::Any,
    });
    m.blocks[fids[0].1.index()].insts.push(i0);

    for &(_, bid) in &fids[1..68] {
        let ri = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(ri);
    }

    // `f_68`: reads `globalThis.SHARED_G`.
    let go_v = ValueId::new(m.values.len() as u32);
    let go_i = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadGlobalObject,
        result: Some(go_v),
        block: fids[68].1,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(go_i),
        ty: Ty::Any,
    });
    m.blocks[fids[68].1.index()].insts.push(go_i);
    let gp_v = ValueId::new(m.values.len() as u32);
    let gp_i = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadProp {
            object: go_v,
            name: g_sym,
        },
        result: Some(gp_v),
        block: fids[68].1,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(gp_i),
        ty: Ty::Any,
    });
    m.blocks[fids[68].1.index()].insts.push(gp_i);
    let r68 = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: Some(gp_v) },
        result: None,
        block: fids[68].1,
        loc: None,
    });
    m.blocks[fids[68].1.index()].insts.push(r68);

    // `f_69`: dynamic global reader (`globalThis[idx]`).
    let go2_v = ValueId::new(m.values.len() as u32);
    let go2_i = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadGlobalObject,
        result: Some(go2_v),
        block: fids[69].1,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(go2_i),
        ty: Ty::Any,
    });
    m.blocks[fids[69].1.index()].insts.push(go2_i);
    let idx_cid = m.consts.push(Const::Int32(0));
    let idx_v = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Const(idx_cid),
        ty: Ty::Any,
    });
    let dyn_v = ValueId::new(m.values.len() as u32);
    let dyn_i = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadPropIdx {
            object: go2_v,
            index: idx_v,
        },
        result: Some(dyn_v),
        block: fids[69].1,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(dyn_i),
        ty: Ty::Any,
    });
    m.blocks[fids[69].1.index()].insts.push(dyn_i);
    let r69 = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: Some(dyn_v) },
        result: None,
        block: fids[69].1,
        loc: None,
    });
    m.blocks[fids[69].1.index()].insts.push(r69);

    // Append trailing `Return(v0)` to `f_0` so `f_0`'s instructions span `0..>70` (`Sparse`).
    let r0 = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: Some(v0) },
        result: None,
        block: fids[0].1,
        loc: None,
    });
    m.blocks[fids[0].1.index()].insts.push(r0);

    let other_sym = m.sym.intern("OTHER_G");
    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let reg = SummaryRegistry::new();
    let cfg = TaintConfig::default();
    let prob = TaintProblem::new_with_links(
        &m,
        links.clone(),
        &cg,
        Oracle::Rung0(Rung0AliasOracle::new(&m)),
        &reg,
        &cfg,
    );

    assert!(prob.can_callee_read_global(g_sym, fids[0].0));
    assert!(prob.can_callee_read_global(g_sym, fids[68].0));
    assert!(prob.can_callee_read_global(g_sym, fids[69].0));
    assert!(!prob.can_callee_read_global(g_sym, fids[10].0));
    // Dynamic global reader (`f_69`) can read `other_sym`, while `f_0` and `f_68` cannot.
    assert!(prob.can_callee_read_global(other_sym, fids[69].0));
    assert!(!prob.can_callee_read_global(other_sym, fids[0].0));
    assert!(!prob.can_callee_read_global(other_sym, fids[68].0));

    // Lazy `LocalLiveness`: zero functions built prior to first query!
    assert!(prob.liveness.funcs.borrow().iter().all(Option::is_none));
    assert!(prob.liveness.is_live_at(
        &m,
        links.block_func_slice(),
        prob.coroutine_idx.await_resume_map(),
        r0,
        v0,
    ));
    assert!(prob.liveness.funcs.borrow()[0].is_some());
    assert!(
        prob.liveness.funcs.borrow()[1..]
            .iter()
            .all(Option::is_none)
    );
}

#[test]
fn normal_vs_exceptional_exit_and_harness_heap_isolation_regressions() {
    use erek_analysis::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze_with_links_and_roots};
    use erek_ir::function::{Catch, Edge, EdgeKind, TryRegion};
    use erek_ir::module::{EsModule, ExportDecl};

    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid_host = ClassId::new(0);
    let mut cls_host = ClassData::new(d_glob, n_glob);
    cls_host.role = erek_ir::ClassRole::Global;
    m.classes.push(cls_host);

    let d_a = m.sym.intern("La;");
    let n_a = m.sym.intern("a");
    let cid_a = ClassId::new(1);
    let mut cls_a = ClassData::new(d_a, n_a);
    cls_a.role = erek_ir::ClassRole::ModuleRecord;
    let exp_sym = m.sym.intern("sharedBox");
    m.classes.push(cls_a);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_a,
        owner_class: Some(cid_a),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule {
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                local_name: exp_sym,
                export_name: exp_sym,
            }],
            module_requests: Vec::new(),
        }),
    });

    let d_b = m.sym.intern("Lb;");
    let n_b = m.sym.intern("b");
    let cid_b = ClassId::new(2);
    let mut cls_b = ClassData::new(d_b, n_b);
    cls_b.role = erek_ir::ClassRole::ModuleRecord;
    m.classes.push(cls_b);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_b,
        owner_class: Some(cid_b),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule::default()),
    });

    // `callee_a` in `cid_a`: allocates a purely local object `loc_obj`, has both
    // a normal `Op::Return` exit and an `Op::Throw` exit.
    let fn_a_sym = m.sym.intern("calleeA");
    let fid_a = FuncId::new(m.functions.len() as u32);
    let mut fd_a = FunctionData::new(cid_a, fn_a_sym, FunctionKind::Function);
    fd_a.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let ba_ret = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let ba_thr = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd_a.blocks.extend([ba_ret, ba_thr]);
    m.functions.push(fd_a);
    m.classes[cid_a.index()].methods.push(fid_a);

    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let v_loc_obj = ValueId::new(m.values.len() as u32);
    let iid_loc_alloc = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::AllocObject { shape: empty_shape },
        result: Some(v_loc_obj),
        block: ba_ret,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid_loc_alloc),
        ty: Ty::Any,
    });
    let v_pure_loc = ValueId::new(m.values.len() as u32);
    let iid_pure_loc = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::AllocObject { shape: empty_shape },
        result: Some(v_pure_loc),
        block: ba_ret,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid_pure_loc),
        ty: Ty::Any,
    });
    let iid_store_mod_a = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::StoreModuleVar {
            index: 0,
            value: v_loc_obj,
        },
        result: None,
        block: ba_ret,
        loc: None,
    });
    let v_load_mod_a = ValueId::new(m.values.len() as u32);
    let iid_load_mod_a = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        result: Some(v_load_mod_a),
        block: ba_ret,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid_load_mod_a),
        ty: Ty::Any,
    });
    let iid_ret_a = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: None },
        result: None,
        block: ba_ret,
        loc: None,
    });
    m.blocks[ba_ret.index()].insts.extend([
        iid_loc_alloc,
        iid_pure_loc,
        iid_store_mod_a,
        iid_load_mod_a,
        iid_ret_a,
    ]);

    let iid_thr_a = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Throw { value: v_loc_obj },
        result: None,
        block: ba_thr,
        loc: None,
    });
    m.blocks[ba_thr.index()].insts.push(iid_thr_a);

    // `callee_b` in `cid_b`: unrelated component method that does NOT import `cid_a`.
    let fn_b_sym = m.sym.intern("calleeB");
    let fid_b = FuncId::new(m.functions.len() as u32);
    let mut fd_b = FunctionData::new(cid_b, fn_b_sym, FunctionKind::Function);
    fd_b.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let bb_entry = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd_b.blocks.push(bb_entry);
    m.functions.push(fd_b);
    m.classes[cid_b.index()].methods.push(fid_b);
    let iid_ret_b = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: None },
        result: None,
        block: bb_entry,
        loc: None,
    });
    m.blocks[bb_entry.index()].insts.push(iid_ret_b);

    // `caller_try` in `cid_a`: calls `callee_a` inside `try { ... } catch (e) { ... }`.
    let fn_caller_sym = m.sym.intern("callerTry");
    let fid_caller = FuncId::new(m.functions.len() as u32);
    let mut fd_caller = FunctionData::new(cid_a, fn_caller_sym, FunctionKind::Function);
    fd_caller.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let bc_try = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let bc_norm = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let bc_catch = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let v_exc = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(bc_catch),
        ty: Ty::Any,
    });
    fd_caller.try_regions.push(TryRegion {
        protected: vec![bc_try],
        catches: vec![Catch {
            type_class: None,
            handler: bc_catch,
            exception: v_exc,
        }],
    });
    fd_caller.blocks.extend([bc_try, bc_norm, bc_catch]);
    m.functions.push(fd_caller);
    m.classes[cid_a.index()].methods.push(fid_caller);

    let c_ref_a = m.consts.push(Const::MethodRef {
        func: fid_a,
        kind: erek_ir::LitMethodKind::Method,
    });
    let v_ref_a = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Const(c_ref_a),
        ty: Ty::Any,
    });
    let iid_call_try = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Call {
            callee: v_ref_a,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        result: None,
        block: bc_try,
        loc: None,
    });
    let iid_br_norm = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Branch { dest: bc_norm },
        result: None,
        block: bc_try,
        loc: None,
    });
    m.blocks[bc_try.index()]
        .insts
        .extend([iid_call_try, iid_br_norm]);
    m.blocks[bc_norm.index()].preds.push(Edge {
        from: bc_try,
        kind: EdgeKind::Normal,
    });
    m.blocks[bc_catch.index()].preds.push(Edge {
        from: bc_try,
        kind: EdgeKind::Exceptional,
    });

    let v_read_g = ValueId::new(m.values.len() as u32);
    let iid_rs_norm = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::TryGetGlobal {
            name: exp_sym,
            default: None,
        },
        result: Some(v_read_g),
        block: bc_norm,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid_rs_norm),
        ty: Ty::Any,
    });
    let iid_ret_norm = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return {
            value: Some(v_read_g),
        },
        result: None,
        block: bc_norm,
        loc: None,
    });
    m.blocks[bc_norm.index()]
        .insts
        .extend([iid_rs_norm, iid_ret_norm]);

    let iid_rs_catch = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: Some(v_exc) },
        result: None,
        block: bc_catch,
        loc: None,
    });
    m.blocks[bc_catch.index()].insts.push(iid_rs_catch);

    // `mid_uncaught` in `cid_a`: unprotected intermediate frame calling `fid_a`,
    // invoked inside `fid_top`'s `try` block so `mid_uncaught` IS in `uncaught_observer_cone`.
    let fn_mid_sym = m.sym.intern("midUncaught");
    let fid_mid = FuncId::new(m.functions.len() as u32);
    let mut fd_mid = FunctionData::new(cid_a, fn_mid_sym, FunctionKind::Function);
    fd_mid.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let bm_entry = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd_mid.blocks.push(bm_entry);
    m.functions.push(fd_mid);
    m.classes[cid_a.index()].methods.push(fid_mid);
    let iid_call_mid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Call {
            callee: v_ref_a,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        result: None,
        block: bm_entry,
        loc: None,
    });
    let iid_ret_mid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: None },
        result: None,
        block: bm_entry,
        loc: None,
    });
    m.blocks[bm_entry.index()]
        .insts
        .extend([iid_call_mid, iid_ret_mid]);

    // `top_catch` in `cid_a`: calls `fid_mid` inside `try { fid_mid(); } catch (e) { ... }`
    // and dereferences exported `ModuleVar(0)` (`v_loc_obj`) in the catch handler.
    let fn_top_sym = m.sym.intern("topCatch");
    let fid_top = FuncId::new(m.functions.len() as u32);
    let mut fd_top = FunctionData::new(cid_a, fn_top_sym, FunctionKind::Function);
    fd_top.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let bt_try = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let bt_catch = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let vt_exc = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(bt_catch),
        ty: Ty::Any,
    });
    fd_top.try_regions.push(TryRegion {
        protected: vec![bt_try],
        catches: vec![Catch {
            type_class: None,
            handler: bt_catch,
            exception: vt_exc,
        }],
    });
    fd_top.blocks.extend([bt_try, bt_catch]);
    m.functions.push(fd_top);
    m.classes[cid_a.index()].methods.push(fid_top);
    let c_ref_mid = m.consts.push(Const::MethodRef {
        func: fid_mid,
        kind: erek_ir::LitMethodKind::Method,
    });
    let v_ref_mid = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Const(c_ref_mid),
        ty: Ty::Any,
    });
    let iid_call_top = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Call {
            callee: v_ref_mid,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        result: None,
        block: bt_try,
        loc: None,
    });
    let iid_ret_top_try = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: None },
        result: None,
        block: bt_try,
        loc: None,
    });
    m.blocks[bt_try.index()]
        .insts
        .extend([iid_call_top, iid_ret_top_try]);
    m.blocks[bt_catch.index()].preds.push(Edge {
        from: bt_try,
        kind: EdgeKind::Exceptional,
    });
    let vt_mod = ValueId::new(m.values.len() as u32);
    let iid_t_mod = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        result: Some(vt_mod),
        block: bt_catch,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid_t_mod),
        ty: Ty::Any,
    });
    let vt_prop = ValueId::new(m.values.len() as u32);
    let iid_t_prop = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadProp {
            object: vt_mod,
            name: exp_sym,
        },
        result: Some(vt_prop),
        block: bt_catch,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid_t_prop),
        ty: Ty::Any,
    });
    let iid_t_ret = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return {
            value: Some(vt_prop),
        },
        result: None,
        block: bt_catch,
        loc: None,
    });
    m.blocks[bt_catch.index()]
        .insts
        .extend([iid_t_mod, iid_t_prop, iid_t_ret]);

    // Synthetic `__erek_lifecycle_harness__` calling `fid_a`, `fid_b`, `fid_caller`, and `fid_top`.
    let h_sym = m.sym.intern("__erek_lifecycle_harness__");
    let h_fid = FuncId::new(m.functions.len() as u32);
    let mut fd_h = FunctionData::new(cid_host, h_sym, FunctionKind::Function);
    fd_h.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd_h.role = erek_ir::FuncRole::SyntheticHarness;
    let bh = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd_h.blocks.push(bh);
    m.functions.push(fd_h);
    m.classes[cid_host.index()].methods.push(h_fid);

    let c_ref_b = m.consts.push(Const::MethodRef {
        func: fid_b,
        kind: erek_ir::LitMethodKind::Method,
    });
    let v_ref_b = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Const(c_ref_b),
        ty: Ty::Any,
    });
    let c_ref_caller = m.consts.push(Const::MethodRef {
        func: fid_caller,
        kind: erek_ir::LitMethodKind::Method,
    });
    let v_ref_caller = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Const(c_ref_caller),
        ty: Ty::Any,
    });
    let c_ref_top = m.consts.push(Const::MethodRef {
        func: fid_top,
        kind: erek_ir::LitMethodKind::Method,
    });
    let v_ref_top = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Const(c_ref_top),
        ty: Ty::Any,
    });
    let iid_h_call_a = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Call {
            callee: v_ref_a,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        result: None,
        block: bh,
        loc: None,
    });
    let iid_h_call_b = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Call {
            callee: v_ref_b,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        result: None,
        block: bh,
        loc: None,
    });
    let iid_h_call_caller = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Call {
            callee: v_ref_caller,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        result: None,
        block: bh,
        loc: None,
    });
    let iid_h_call_top = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Call {
            callee: v_ref_top,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        result: None,
        block: bh,
        loc: None,
    });
    let iid_h_ret = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op: Op::Return { value: None },
        result: None,
        block: bh,
        loc: None,
    });
    m.blocks[bh.index()].insts.extend([
        iid_h_call_a,
        iid_h_call_b,
        iid_h_call_caller,
        iid_h_call_top,
        iid_h_ret,
    ]);

    let dead_sym = m.sym.intern("unreadGlobalSym");
    let links = ModuleLinkTable::build_with_harness(&m, Some(h_fid));
    let base_cg = CallGraph::build_with_links(&m, &links);
    let pta_cfg = PtaConfig {
        harness_func: Some(h_fid),
        ..PtaConfig::default()
    };
    let erek_analysis::dataflow::pta::PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None).into_parts();
    let reg = SummaryRegistry::new();
    let cfg = TaintConfig::default();
    let prob = TaintProblem::new_with_harness(
        &m,
        links,
        &cg,
        Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
        &reg,
        &cfg,
        Some(h_fid),
    );

    let dead_fact = Fact::of(TaintFact {
        base: TaintBase::Global(dead_sym),
        fields: FieldChain::new(),
    });
    let g_fact = Fact::of(TaintFact {
        base: TaintBase::Global(exp_sym),
        fields: FieldChain::new(),
    });
    let heap_fact = Fact::of(TaintFact {
        base: TaintBase::Heap(crate::fact::HeapKey::strong(iid_loc_alloc)),
        fields: FieldChain::new(),
    });

    // 1. `call_uncaught_exit_flow`:
    //    (a) When the caller (`fid_mid`) has a catching caller ancestor (`fid_top`),
    //        normal `Op::Return` emits nothing, whereas `Op::Throw` propagates state + `UNCAUGHT_EXCEPTION_VALUE`.
    //    (b) When the caller (`fid_caller`) has zero catching caller ancestors (called only by `h_fid`),
    //        uncaught unwinding out of `fid_caller` is soundly pruned (`out.is_empty()`).
    let mut out = Vec::new();
    prob.call_uncaught_exit_flow(&m, iid_call_mid, fid_a, iid_ret_a, &g_fact, &mut out);
    assert!(
        out.is_empty(),
        "normal Op::Return must never trigger call_uncaught_exit_flow: {out:?}"
    );
    prob.call_uncaught_exit_flow(&m, iid_call_mid, fid_a, iid_thr_a, &heap_fact, &mut out);
    assert!(out.contains(&heap_fact));
    assert!(out.contains(&Fact::of(TaintFact::local(UNCAUGHT_EXCEPTION_VALUE))));

    out.clear();
    prob.call_uncaught_exit_flow(&m, iid_call_try, fid_a, iid_thr_a, &heap_fact, &mut out);
    assert!(
        out.is_empty(),
        "uncaught unwind out of caller with zero catching ancestors must be pruned: {out:?}"
    );

    // 2. `return_flow`: normal `Op::Return` state facts route only to `iid_rs_norm`,
    //    and `Op::Throw` state facts route only to `iid_rs_catch`.
    out.clear();
    prob.return_flow(
        &m,
        Some(iid_call_try),
        fid_a,
        iid_ret_a,
        Some(iid_rs_catch),
        &g_fact,
        &mut out,
    );
    assert!(
        out.is_empty(),
        "Op::Return state must not route to catch handler: {out:?}"
    );
    prob.return_flow(
        &m,
        Some(iid_call_try),
        fid_a,
        iid_ret_a,
        Some(iid_rs_norm),
        &g_fact,
        &mut out,
    );
    assert_eq!(out, vec![g_fact.clone()]);

    out.clear();
    prob.return_flow(
        &m,
        Some(iid_call_try),
        fid_a,
        iid_ret_a,
        Some(iid_rs_norm),
        &dead_fact,
        &mut out,
    );
    assert!(
        out.is_empty(),
        "unread state fact must be pruned across return_flow: {out:?}"
    );

    out.clear();
    prob.return_flow(
        &m,
        Some(iid_call_try),
        fid_a,
        iid_thr_a,
        Some(iid_rs_norm),
        &g_fact,
        &mut out,
    );
    assert!(
        out.is_empty(),
        "Op::Throw state must not route to normal continuation: {out:?}"
    );
    prob.return_flow(
        &m,
        Some(iid_call_try),
        fid_a,
        iid_thr_a,
        Some(iid_rs_catch),
        &g_fact,
        &mut out,
    );
    assert_eq!(out, vec![g_fact]);

    // 3. Cross-harness heap isolation: exported `iid_loc_alloc` in `cid_a` can exit and
    //    re-enter `fid_a` across harness, MUST NOT enter unrelated `fid_b` (`cid_b`), and
    //    unexported local `iid_pure_loc` MUST NOT even exit into harness.
    let Fact::Taint(ref tf_heap) = heap_fact else {
        panic!("expected taint fact");
    };
    let tf_pure = TaintFact {
        base: TaintBase::Heap(crate::fact::HeapKey::strong(iid_pure_loc)),
        fields: FieldChain::new(),
    };
    assert!(prob.allow_state_across_harness(iid_h_call_a, fid_a, tf_heap, false));
    assert!(prob.allow_state_across_harness(iid_h_call_a, fid_a, tf_heap, true));
    assert!(!prob.allow_state_across_harness(iid_h_call_b, fid_b, tf_heap, true));
    assert!(!prob.allow_state_across_harness(iid_h_call_a, fid_a, &tf_pure, false));
    assert!(!prob.allow_state_across_harness(iid_h_call_a, fid_a, &tf_pure, true));
}

#[test]
fn classify_dyn_prop_key_rejects_string_concat_and_non_numeric_phi_seeds() {
    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_glob, n_glob));
    let fname = m.sym.intern("func_main_0");
    let mut fd = FunctionData::new(cid, fname, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);

    let b_entry = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_loop_str = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_loop_num = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks = vec![b_entry, b_loop_str, b_loop_num];
    m.functions.push(fd);

    let push_val_inst = |m: &mut Module, b: BlockId, op: Op| -> ValueId {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
        vid
    };

    let s_pref = m.sym.intern("prefix");
    let c_pref = m.consts.intern(Const::String(s_pref));
    let c_zero = m.consts.intern(Const::Int32(0));
    let c_one = m.consts.intern(Const::Int32(1));

    let v_pref = push_val_inst(&mut m, b_entry, Op::LoadConst(c_pref));
    let v_zero = push_val_inst(&mut m, b_entry, Op::LoadConst(c_zero));
    let v_one = push_val_inst(&mut m, b_entry, Op::LoadConst(c_one));

    // 1. `"prefix" + 1` evaluates to `"prefix1"` (string concatenation), NOT a numeric index.
    let v_str_concat = push_val_inst(
        &mut m,
        b_entry,
        Op::BinaryOp {
            op: erek_ir::BinOp::Add,
            lhs: v_pref,
            rhs: v_one,
        },
    );
    assert_eq!(
        classify_dyn_prop_key(&m, v_str_concat),
        FieldKey::AnyDynamic
    );

    // 2. `k = phi("prefix", k + 1)` has a string initial seed -> `FieldKey::AnyDynamic`.
    let phi_str_iid = InstId::new(m.insts.len() as u32);
    let v_phi_str = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Inst(phi_str_iid),
        ty: Ty::Any,
    });
    m.insts.push(Inst {
        op: Op::Phi {
            entries: Vec::new(),
        },
        result: Some(v_phi_str),
        block: b_loop_str,
        loc: None,
    });
    m.blocks[b_loop_str.index()].insts.push(phi_str_iid);
    let v_str_step = push_val_inst(
        &mut m,
        b_loop_str,
        Op::BinaryOp {
            op: erek_ir::BinOp::Add,
            lhs: v_phi_str,
            rhs: v_one,
        },
    );
    m.insts[phi_str_iid.index()].op = Op::Phi {
        entries: vec![
            erek_ir::PhiInput::normal(b_entry, v_pref),
            erek_ir::PhiInput::normal(b_loop_str, v_str_step),
        ],
    };
    assert_eq!(classify_dyn_prop_key(&m, v_phi_str), FieldKey::AnyDynamic);

    // 3. `i = phi(0, i + 1)` has numeric seed and numeric step -> `FieldKey::AnyIndex`.
    let phi_num_iid = InstId::new(m.insts.len() as u32);
    let v_phi_num = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Inst(phi_num_iid),
        ty: Ty::Any,
    });
    m.insts.push(Inst {
        op: Op::Phi {
            entries: Vec::new(),
        },
        result: Some(v_phi_num),
        block: b_loop_num,
        loc: None,
    });
    m.blocks[b_loop_num.index()].insts.push(phi_num_iid);
    let v_num_step = push_val_inst(
        &mut m,
        b_loop_num,
        Op::BinaryOp {
            op: erek_ir::BinOp::Add,
            lhs: v_phi_num,
            rhs: v_one,
        },
    );
    m.insts[phi_num_iid.index()].op = Op::Phi {
        entries: vec![
            erek_ir::PhiInput::normal(b_entry, v_zero),
            erek_ir::PhiInput::normal(b_loop_num, v_num_step),
        ],
    };
    assert_eq!(classify_dyn_prop_key(&m, v_phi_num), FieldKey::AnyIndex);
}

#[test]
fn propagate_summary_elem_readers_handles_cycles_diamonds_and_hubs_linearly() {
    use super::transfer::propagate_summary_elem_readers;

    let mut edges: HashMap<InstId, Box<[InstId]>> = HashMap::new();
    let mut by_site: HashMap<InstId, Vec<FuncId>> = HashMap::new();

    // 1. Upstream feeder `s4 -> s0`, 3-cycle `s0 -> s1 -> s2 -> s0`, diamond tail
    // `s1 -> s3` & `s2 -> s3`, plus reader-free island `s90 -> s91`.
    let (s0, s1, s2, s3, s4) = (
        InstId::new(10),
        InstId::new(11),
        InstId::new(12),
        InstId::new(13),
        InstId::new(14),
    );
    let (s90, s91) = (InstId::new(90), InstId::new(91));
    edges.insert(s4, Box::new([s0]));
    edges.insert(s0, Box::new([s1]));
    edges.insert(s1, Box::new([s2, s3]));
    edges.insert(s2, Box::new([s0, s3]));
    edges.insert(s90, Box::new([s91]));

    by_site.insert(s4, vec![FuncId::new(40), FuncId::new(40)]);
    by_site.insert(s0, vec![FuncId::new(10)]);
    by_site.insert(s2, vec![FuncId::new(20)]);
    by_site.insert(s3, vec![FuncId::new(30)]);

    // 2. Dense 500-in x 2-cycle-hub x 500-out biclique stress subgraph:
    // `in_k -> hub_a <-> hub_b -> out_k` with overlapping reader sets.
    let hub_a = InstId::new(1_000);
    let hub_b = InstId::new(1_001);
    let mut hub_outs = Vec::with_capacity(500);
    for k in 0..500u32 {
        let in_s = InstId::new(2_000 + k);
        let out_s = InstId::new(3_000 + k);
        edges.insert(in_s, Box::new([hub_a]));
        hub_outs.push(out_s);
        by_site.insert(in_s, vec![FuncId::new(100 + (k % 32)), FuncId::new(50)]);
    }
    edges.insert(hub_a, Box::new([hub_b]));
    let mut hub_b_targets = vec![hub_a];
    hub_b_targets.extend_from_slice(&hub_outs);
    hub_b_targets.sort_unstable();
    edges.insert(hub_b, hub_b_targets.into_boxed_slice());
    by_site.insert(hub_a, vec![FuncId::new(999)]);

    propagate_summary_elem_readers(&edges, &mut by_site);

    assert_eq!(by_site.get(&s4), Some(&vec![FuncId::new(40)]));
    let expected_cycle = vec![FuncId::new(10), FuncId::new(20), FuncId::new(40)];
    assert_eq!(by_site.get(&s0), Some(&expected_cycle));
    assert_eq!(by_site.get(&s1), Some(&expected_cycle));
    assert_eq!(by_site.get(&s2), Some(&expected_cycle));
    assert_eq!(
        by_site.get(&s3),
        Some(&vec![
            FuncId::new(10),
            FuncId::new(20),
            FuncId::new(30),
            FuncId::new(40),
        ])
    );
    assert!(!by_site.contains_key(&s90));
    assert!(!by_site.contains_key(&s91));

    let mut expected_hub: Vec<FuncId> = vec![FuncId::new(50), FuncId::new(999)];
    for r in 0..32u32 {
        expected_hub.push(FuncId::new(100 + r));
    }
    expected_hub.sort_unstable();
    assert_eq!(by_site.get(&hub_a), Some(&expected_hub));
    assert_eq!(by_site.get(&hub_b), Some(&expected_hub));
    for &out_s in &hub_outs {
        assert_eq!(by_site.get(&out_s), Some(&expected_hub));
    }
}

#[test]
fn heap_fact_reader_cone_matches_uncached_predicate_across_multi_component_module() {
    use erek_analysis::dataflow::ifds::FactId;
    use erek_analysis::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze_with_links_and_roots};
    use erek_ir::module::{EsModule, ExportDecl};

    let mut m = Module::new();
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let tok_sym = m.sym.intern("token");
    let other_sym = m.sym.intern("other");
    let synth_sym = super::lex_env::lex_slot_sym(0);

    let add_record = |m: &mut Module, desc: &str, name: &str| -> ClassId {
        let d = m.sym.intern(desc);
        let n = m.sym.intern(name);
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(d, n);
        cls.role = erek_ir::ClassRole::ModuleRecord;
        let exp = m.sym.intern("shared");
        m.classes.push(cls);
        m.add_module_record(erek_ir::ModuleRecord {
            name: d,
            owner_class: Some(cid),
            entry_func: None,
            kind: erek_ir::ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: exp,
                    export_name: exp,
                }],
                module_requests: Vec::new(),
            }),
        });
        cid
    };
    let cid_a = add_record(&mut m, "LcompA;", "compA");
    let cid_b = add_record(&mut m, "LcompB;", "compB");

    let add_fn = |m: &mut Module, cid: ClassId, name: &str, n_params: usize| -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        for i in 0..n_params {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i as u16),
                ty: Ty::Any,
            });
            fd.params.push(pv);
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    };
    let push_inst = |m: &mut Module, bid: BlockId, op: Op, with_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = if with_res {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            Some(v)
        } else {
            None
        };
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    // 1. `producer_a` (`cid_a`): allocates escaping `s_esc`, local `s_local`, `s_env`, `s_rest`.
    let (fid_prod, b_prod) = add_fn(&mut m, cid_a, "producerA", 1);
    let (s_esc, v_esc) = push_inst(&mut m, b_prod, Op::AllocObject { shape: empty_shape }, true);
    let (s_local, _v_local) =
        push_inst(&mut m, b_prod, Op::AllocObject { shape: empty_shape }, true);
    let (s_env, _) = push_inst(
        &mut m,
        b_prod,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 2,
            kind: erek_ir::LexEnvKind::Plain,
        },
        true,
    );
    let (s_rest, _v_rest) = push_inst(&mut m, b_prod, Op::CopyRestArgs { start_index: 0 }, true);
    let _ = push_inst(
        &mut m,
        b_prod,
        Op::StoreGlobal {
            name: tok_sym,
            value: v_esc,
        },
        false,
    );
    let _ = push_inst(&mut m, b_prod, Op::Return { value: Some(v_esc) }, false);

    // 2. `reader_named` (`cid_a`): reads `g.token` on unknown global receiver.
    let (_fid_rn, b_rn) = add_fn(&mut m, cid_a, "readerNamed", 0);
    let (_, vg) = push_inst(
        &mut m,
        b_rn,
        Op::TryGetGlobal {
            name: tok_sym,
            default: None,
        },
        true,
    );
    let (_, vp) = push_inst(
        &mut m,
        b_rn,
        Op::LoadProp {
            object: vg,
            name: tok_sym,
        },
        true,
    );
    let _ = push_inst(&mut m, b_rn, Op::Return { value: Some(vp) }, false);

    // 3. `reader_idx_b` (`cid_b`): dynamic index read + `GetLexVar` in `cid_b`.
    let (_fid_ib, b_ib) = add_fn(&mut m, cid_b, "readerIdxB", 1);
    let p_ib = m.functions[_fid_ib.index()].params[0];
    let c0 = m.consts.push(Const::Int32(0));
    let (_, v0) = push_inst(&mut m, b_ib, Op::LoadConst(c0), true);
    let (_, vi) = push_inst(
        &mut m,
        b_ib,
        Op::LoadPropIdx {
            object: p_ib,
            index: v0,
        },
        true,
    );
    let (_, vl) = push_inst(
        &mut m,
        b_ib,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::LexEnvKind::Plain,
        },
        true,
    );
    let _ = push_inst(&mut m, b_ib, Op::Return { value: Some(vi) }, false);
    let _ = vl;

    // 4. `caller_sink` (`cid_a`): calls `producerA` and passes result to configured sink `print`.
    let (_fid_cs, b_cs) = add_fn(&mut m, cid_a, "callerSink", 0);
    let cref = m.consts.push(Const::MethodRef {
        func: fid_prod,
        kind: erek_ir::LitMethodKind::Method,
    });
    let v_cref = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Const(cref),
        ty: Ty::Any,
    });
    m.functions[_fid_cs.index()].frame_init_consts.push(v_cref);
    let (_, v_prod_res) = push_inst(
        &mut m,
        b_cs,
        Op::Call {
            callee: v_cref,
            this: None,
            args: vec![v_cref],
            kind: CallKind::Direct,
        },
        true,
    );
    let print_sym = m.sym.intern("print");
    let (_, v_print) = push_inst(
        &mut m,
        b_cs,
        Op::TryGetGlobal {
            name: print_sym,
            default: None,
        },
        true,
    );
    let _ = push_inst(
        &mut m,
        b_cs,
        Op::Call {
            callee: v_print,
            this: None,
            args: vec![v_prod_res],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_inst(&mut m, b_cs, Op::Return { value: None }, false);

    // 5. `silent_b` (`cid_b`): pure empty return.
    let (_, b_sb) = add_fn(&mut m, cid_b, "silentB", 0);
    let _ = push_inst(&mut m, b_sb, Op::Return { value: None }, false);

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let erek_analysis::dataflow::pta::PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let oracle = Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats));
    let reg = SummaryRegistry::new();
    let cfg = TaintConfig {
        sinks: vec![crate::driver::SinkSpec::Call {
            name: "print".to_owned(),
        }],
        ..TaintConfig::default()
    };
    let prob = TaintProblem::new_with_links(&m, links, &cg, oracle, &reg, &cfg);

    let heap_keys = [
        crate::fact::HeapKey::strong(s_esc),
        crate::fact::HeapKey::strong(s_local),
        crate::fact::HeapKey::strong(s_rest),
        crate::fact::HeapKey::strong(s_env),
        crate::fact::HeapKey::weak(s_esc),
        crate::fact::HeapKey::weak(s_env),
    ];
    let chains = [
        FieldChain::new(),
        FieldChain::new().pushed(FieldKey::Named(tok_sym), 5),
        FieldChain::new().pushed(FieldKey::Named(other_sym), 5),
        FieldChain::new().pushed(FieldKey::Named(synth_sym), 5),
        FieldChain::new().pushed(FieldKey::AnyIndex, 5),
        FieldChain::new().pushed(FieldKey::AnyDynamic, 5),
    ];

    let mut next_fid = 1u32;
    for &hk in &heap_keys {
        for fields in &chains {
            let tf = TaintFact {
                base: TaintBase::Heap(hk),
                fields: fields.clone(),
            };
            let fid_id = FactId(next_fid);
            next_fid += 1;
            let cone = prob.heap_fact_reader_cone(fid_id, &tf, hk);
            for fi in 0..m.functions.len() {
                let callee = FuncId::new(fi as u32);
                let expected = prob.allow_nonempty_heap_into_callee_uncached(callee, &tf, hk);
                assert_eq!(
                    cone.get(fi),
                    expected,
                    "reader cone mismatch at func {fi} for {tf:?}"
                );
            }
        }
    }
}

#[test]
fn dead_unreachable_functions_do_not_poison_cones_and_platform_date_summaries_hold() {
    use erek_analysis::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze_with_links_and_roots};
    use erek_ir::ModuleVarKind;
    use erek_ir::module::{EsModule, ExportDecl, ImportDecl, ModuleRequest};

    let mut m = Module::new();
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let exp_sym = m.sym.intern("sharedBox");
    let secret_prop = m.sym.intern("secretProp");
    let src_sym = m.sym.intern("LIVE_SRC");
    let sink_sym = m.sym.intern("print");
    let a_req = m.sym.intern("./recA");

    let d_a = m.sym.intern("LrecA;");
    let mut cls_a = ClassData::new(d_a, d_a);
    cls_a.role = erek_ir::ClassRole::ModuleRecord;
    let cid_a = ClassId::new(0);
    m.classes.push(cls_a);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_a,
        owner_class: Some(cid_a),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule {
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                local_name: exp_sym,
                export_name: exp_sym,
            }],
            module_requests: Vec::new(),
        }),
    });

    let d_b = m.sym.intern("LrecB;");
    let mut cls_b = ClassData::new(d_b, d_b);
    cls_b.role = erek_ir::ClassRole::ModuleRecord;
    let cid_b = ClassId::new(1);
    m.classes.push(cls_b);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_b,
        owner_class: Some(cid_b),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: a_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                module_request: a_req,
                import_name: exp_sym,
                local_name: exp_sym,
            }],
            exports: Vec::new(),
        }),
    });

    let add_fn = |m: &mut Module, cid: ClassId, name: &str, n_params: usize| -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        for i in 0..n_params {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i as u16),
                ty: Ty::Any,
            });
            fd.params.push(pv);
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    };
    let push_inst = |m: &mut Module, bid: BlockId, op: Op, with_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = if with_res {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            Some(v)
        } else {
            None
        };
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    // 1. Live `func_main_0` in `cid_a`: allocates `sharedBox`, stores to `ModuleVar(0)`,
    //    taints `sharedBox.secretProp = LIVE_SRC`, and calls `Column.pop()`, `If.branchId(0)`, `Date.now()`.
    let (fid_main_a, b_ma) = add_fn(&mut m, cid_a, "func_main_0", 0);
    let (s_shared_box, v_box) =
        push_inst(&mut m, b_ma, Op::AllocObject { shape: empty_shape }, true);
    let _ = push_inst(
        &mut m,
        b_ma,
        Op::StoreModuleVar {
            index: 0,
            value: v_box,
        },
        false,
    );
    let (_, v_src) = push_inst(
        &mut m,
        b_ma,
        Op::TryGetGlobal {
            name: src_sym,
            default: None,
        },
        true,
    );
    let _ = push_inst(
        &mut m,
        b_ma,
        Op::StoreProp {
            object: v_box,
            name: secret_prop,
            value: v_src,
        },
        false,
    );

    let s_col = m.sym.intern("Column");
    let s_pop = m.sym.intern("pop");
    let s_if = m.sym.intern("If");
    let s_branch = m.sym.intern("branchId");
    let s_date = m.sym.intern("Date");
    let s_now = m.sym.intern("now");

    let (_, v_col) = push_inst(
        &mut m,
        b_ma,
        Op::TryGetGlobal {
            name: s_col,
            default: None,
        },
        true,
    );
    let (_, v_col_pop) = push_inst(
        &mut m,
        b_ma,
        Op::LoadProp {
            object: v_col,
            name: s_pop,
        },
        true,
    );
    let (iid_col_pop, _) = push_inst(
        &mut m,
        b_ma,
        Op::Call {
            callee: v_col_pop,
            this: Some(v_col),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
        false,
    );

    let (_, v_if) = push_inst(
        &mut m,
        b_ma,
        Op::TryGetGlobal {
            name: s_if,
            default: None,
        },
        true,
    );
    let (_, v_if_br) = push_inst(
        &mut m,
        b_ma,
        Op::LoadProp {
            object: v_if,
            name: s_branch,
        },
        true,
    );
    let c0 = m.consts.push(Const::Int32(0));
    let (_, v_zero) = push_inst(&mut m, b_ma, Op::LoadConst(c0), true);
    let (iid_if_const, _) = push_inst(
        &mut m,
        b_ma,
        Op::Call {
            callee: v_if_br,
            this: Some(v_if),
            args: vec![v_zero],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let (s_other_obj, v_other_obj) =
        push_inst(&mut m, b_ma, Op::AllocObject { shape: empty_shape }, true);
    let (iid_if_obj, _) = push_inst(
        &mut m,
        b_ma,
        Op::Call {
            callee: v_if_br,
            this: Some(v_if),
            args: vec![v_other_obj],
            kind: CallKind::Dynamic,
        },
        false,
    );

    let (_, v_date) = push_inst(
        &mut m,
        b_ma,
        Op::TryGetGlobal {
            name: s_date,
            default: None,
        },
        true,
    );
    let (_, v_date_now_fn) = push_inst(
        &mut m,
        b_ma,
        Op::LoadProp {
            object: v_date,
            name: s_now,
        },
        true,
    );
    let (iid_date_now, v_date_now_res) = push_inst(
        &mut m,
        b_ma,
        Op::Call {
            callee: v_date_now_fn,
            this: Some(v_date),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
        true,
    );
    let _ = push_inst(&mut m, b_ma, Op::Return { value: None }, false);

    // 2. Dead unreachable function `deadFn` in `cid_b` (unscanned by demand-driven PTA!):
    //    executes `LoadModuleVar` of `cid_a::sharedBox` AND `LoadPropDyn` on unknown param + key!
    let (fid_dead, b_dead) = add_fn(&mut m, cid_b, "deadUnreachableFn", 2);
    let p_obj = m.functions[fid_dead.index()].params[0];
    let p_key = m.functions[fid_dead.index()].params[1];
    let _ = push_inst(
        &mut m,
        b_dead,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_dyn) = push_inst(
        &mut m,
        b_dead,
        Op::LoadPropDyn {
            object: p_obj,
            key: p_key,
        },
        true,
    );
    let _ = push_inst(&mut m, b_dead, Op::Return { value: Some(v_dyn) }, false);

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    // Demand-driven PTA rooted ONLY at `fid_main_a` so `fid_dead` is unscanned (`has_unknown == true`).
    let erek_analysis::dataflow::pta::PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(
        &m,
        &links,
        &base_cg,
        &PtaConfig::default(),
        Some(&[fid_main_a]),
    )
    .into_parts();
    assert!(stats.root_sliced);
    let oracle = Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats));
    #[derive(Debug)]
    struct NonEscapeTestRules;
    impl crate::platform::PlatformNameRules for NonEscapeTestRules {
        fn is_non_escaping_call(&self, cand: &str, arg_count: usize, arg0_non_heap: bool) -> bool {
            (cand.ends_with(".pop") && arg_count == 0)
                || (cand == "If.branchId" && arg_count == 1 && arg0_non_heap)
        }
    }

    let reg = SummaryRegistry::with_builtins();
    let cfg = TaintConfig {
        sources: vec![crate::driver::SourceSpec::GlobalLoad {
            name: "LIVE_SRC".to_owned(),
        }],
        sinks: vec![crate::driver::SinkSpec::Call {
            name: "print".to_owned(),
        }],
        platform_model: Some(
            crate::platform::test_support::TestHostModel::new()
                .with_name_rules(std::sync::Arc::new(NonEscapeTestRules))
                .into_arc(),
        ),
        ..TaintConfig::default()
    };
    let prob = TaintProblem::new_with_links(&m, links, &cg, oracle, &reg, &cfg);
    let _ = sink_sym;

    assert!(prob.active_funcs.get(fid_main_a.index()));
    assert!(
        !prob.active_funcs.get(fid_dead.index()),
        "unreachable deadFn must be excluded from active_funcs"
    );
    assert!(
        !prob.site_may_reach_unknown(s_shared_box),
        "deadFn LoadModuleVar + If.branchId(0) + Column.pop() must NOT escape sharedBox"
    );
    assert!(
        prob.site_may_reach_unknown(s_other_obj),
        "If.branchId(userObj) with heap argument must still treat userObj as escaping"
    );
    prob.ensure_prop_touch_index();
    assert!(
        prob.prop_touch_index
            .borrow()
            .as_ref()
            .is_some_and(|idx| idx.unk_named_wild_funcs.is_empty()),
        "deadFn LoadPropDyn must NOT poison unk_named_wild_funcs"
    );
    assert!(prob.is_primitive_or_fresh_summary("Date.now", 0));
    assert_eq!(prob.fresh_result_site(v_date_now_res), Some(iid_date_now));
    assert!(prob.is_known_non_escaping_void_call(
        fid_main_a,
        iid_col_pop,
        m.inst(iid_col_pop).unwrap(),
    ));
    assert!(prob.is_known_non_escaping_void_call(
        fid_main_a,
        iid_if_const,
        m.inst(iid_if_const).unwrap(),
    ));
    assert!(!prob.is_known_non_escaping_void_call(
        fid_main_a,
        iid_if_obj,
        m.inst(iid_if_obj).unwrap(),
    ));
}

fn assert_stage0_dense_sparse_equiv(
    dense: &crate::driver::TaintReport,
    sparse: &crate::driver::TaintReport,
) {
    assert_eq!(
        sparse.hits.len(),
        dense.hits.len(),
        "hit count mismatch:\n  sparse={:?}\n  dense={:?}",
        sparse.hits,
        dense.hits
    );
    for (sh, dh) in sparse.hits.iter().zip(dense.hits.iter()) {
        assert!(!sh.path.is_empty(), "sparse witness path must be non-empty");
        assert!(!dh.path.is_empty(), "dense witness path must be non-empty");
        assert_eq!(
            (
                &sh.sink,
                sh.call,
                sh.loc,
                &sh.position,
                &sh.fact,
                &sh.seed,
                sh.path.first(),
                sh.path.last(),
            ),
            (
                &dh.sink,
                dh.call,
                dh.loc,
                &dh.position,
                &dh.fact,
                &dh.seed,
                dh.path.first(),
                dh.path.last(),
            ),
            "dense vs sparse hit endpoint mismatch:\n  sparse={sh:?}\n  dense={dh:?}"
        );
    }
}

/// Stage 0 (`#107`): Explicit SSA `EnvBase::Value` + `Op::GetEnv` cross-closure
/// lexical taint propagation reaches `sink` across 1-hop and 2-hop closures while
/// keeping sibling slots untainted across Rungs 0, 1, and 2 (dense == sparse).
#[test]
fn explicit_ssa_env_base_value_and_getenv_cross_closure_reaches_sink() {
    use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint_with_sparse_for_test};
    use erek_ir::op::LexEnvKind;
    use erek_ir::{ClassRole, EnvBase, FuncRole};

    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    let mut cls = ClassData::new(d_glob, n_glob);
    cls.role = ClassRole::Global;
    m.classes.push(cls);

    let add_fn = |m: &mut Module, name: &str, role: FuncRole| -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd.role = role;
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    };
    let emit_val = |m: &mut Module, bid: BlockId, op: Op| -> ValueId {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        vid
    };
    let emit_void = |m: &mut Module, bid: BlockId, op: Op| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        iid
    };

    let s_src = m.sym.intern("TAINT_SRC");
    let s_sink = m.sym.intern("sink");
    let s_clean_sink = m.sym.intern("clean_sink");
    let s_clean_lit = m.sym.intern("safe");
    let c_clean = m.consts.push(Const::String(s_clean_lit));

    // `leaf_fn`: 2-hop inner closure capturing `mid_env` (`parent = v_outer_env`),
    // traverses `e_outer = GetEnv { env: Current, level: 1 }` and reads `slot: 0` + `slot: 1`.
    let (leaf_fn, b_leaf) = add_fn(&mut m, "leafClosure", FuncRole::Normal);
    let e_outer_in_leaf = emit_val(
        &mut m,
        b_leaf,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 1,
        },
    );
    let leaf_tainted = emit_val(
        &mut m,
        b_leaf,
        Op::GetLexVar {
            env: EnvBase::Value(e_outer_in_leaf),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let leaf_clean = emit_val(
        &mut m,
        b_leaf,
        Op::GetLexVar {
            env: EnvBase::Value(e_outer_in_leaf),
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let v_sink_leaf = emit_val(
        &mut m,
        b_leaf,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_leaf,
        Op::Call {
            callee: v_sink_leaf,
            this: None,
            args: vec![leaf_tainted],
            kind: CallKind::Direct,
        },
    );
    let v_csink_leaf = emit_val(
        &mut m,
        b_leaf,
        Op::TryGetGlobal {
            name: s_clean_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_leaf,
        Op::Call {
            callee: v_csink_leaf,
            this: None,
            args: vec![leaf_clean],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_leaf, Op::Return { value: None });

    // `mid_fn`: 1-hop closure receiving `v_outer_env` via `DefineFunc.env`:
    // reads `e0 = GetEnv { env: Current, level: 0 }`, `GetLexVar { env: Value(e0), slot: 0 }` -> `sink`,
    // creates child env `v_mid_env = NewLexEnv { parent: Value(e0) }`, and invokes `leaf_fn`.
    let (mid_fn, b_mid) = add_fn(&mut m, "midClosure", FuncRole::Normal);
    let e0 = emit_val(
        &mut m,
        b_mid,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let mid_tainted = emit_val(
        &mut m,
        b_mid,
        Op::GetLexVar {
            env: EnvBase::Value(e0),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let v_sink_mid = emit_val(
        &mut m,
        b_mid,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_mid,
        Op::Call {
            callee: v_sink_mid,
            this: None,
            args: vec![mid_tainted],
            kind: CallKind::Direct,
        },
    );
    let v_mid_env = emit_val(
        &mut m,
        b_mid,
        Op::NewLexEnv {
            parent: EnvBase::Value(e0),
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let v_leaf_fn = emit_val(
        &mut m,
        b_mid,
        Op::DefineFunc {
            body: leaf_fn,
            env: EnvBase::Value(v_mid_env),
            captures: Vec::new(),
            length: 0,
        },
    );
    let _ = emit_val(
        &mut m,
        b_mid,
        Op::Call {
            callee: v_leaf_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_mid, Op::Return { value: None });

    // `func_main_0`: allocates `v_outer_env = NewLexEnv`, writes taint to `slot: 0`
    // and clean string to `slot: 1` via `EnvBase::Value(v_outer_env)`, and invokes `mid_fn`.
    let (_main_fn, b_main) = add_fn(&mut m, "func_main_0", FuncRole::ModuleInit);
    let v_outer_env = emit_val(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
    );
    let v_src = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    let v_clean = emit_val(&mut m, b_main, Op::LoadConst(c_clean));
    emit_void(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Value(v_outer_env),
            level: 0,
            slot: 0,
            value: v_src,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Value(v_outer_env),
            level: 0,
            slot: 1,
            value: v_clean,
            kind: LexEnvKind::Plain,
        },
    );
    let v_mid_fn = emit_val(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: mid_fn,
            env: EnvBase::Value(v_outer_env),
            captures: Vec::new(),
            length: 0,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: v_mid_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);

    for rung in [0u8, 1, 2] {
        let cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SRC".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink".to_owned(),
                },
                SinkSpec::Call {
                    name: "clean_sink".to_owned(),
                },
            ],
            alias_rung: rung,
            ..TaintConfig::default()
        };
        let (rep_sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
        let (rep_dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
        assert_stage0_dense_sparse_equiv(&rep_dense, &rep_sparse);
        let sink_hits: Vec<_> = rep_sparse
            .hits
            .iter()
            .filter(|h| h.sink == "sink")
            .collect();
        let clean_hits: Vec<_> = rep_sparse
            .hits
            .iter()
            .filter(|h| h.sink == "clean_sink")
            .collect();
        assert_eq!(
            sink_hits.len(),
            2,
            "rung {rung}: both 1-hop and 2-hop explicit GetEnv closures must reach `sink`: {:?}",
            rep_sparse.hits
        );
        assert!(
            clean_hits.is_empty(),
            "rung {rung}: sibling slot 1 in explicit SSA env must stay clean: {:?}",
            clean_hits
        );
    }
}

/// Stage 0 (`#107`): Multi-way `Op::Switch(Box<SwitchData>)` (`NormalSuccs::Spill`)
/// propagates taint inside matching case arms through `Phi` to `sink` while keeping
/// non-tainted arms clean (dense == sparse).
#[test]
fn switch_terminator_branch_propagates_taint_to_sink() {
    use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint_with_sparse_for_test};
    use erek_ir::function::{Edge, EdgeKind};
    use erek_ir::op::SwitchData;
    use erek_ir::{ClassRole, FuncRole};

    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    let mut cls = ClassData::new(d_glob, n_glob);
    cls.role = ClassRole::Global;
    m.classes.push(cls);

    let s_main = m.sym.intern("func_main_0");
    let fid = FuncId::new(0);
    let mut fd = FunctionData::new(cid, s_main, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd.role = FuncRole::ModuleInit;

    let mk_block = |m: &mut Module, fd: &mut FunctionData| -> BlockId {
        let b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(b);
        b
    };
    let b_entry = mk_block(&mut m, &mut fd);
    let b_case0 = mk_block(&mut m, &mut fd);
    let b_case1 = mk_block(&mut m, &mut fd);
    let b_case2 = mk_block(&mut m, &mut fd);
    let b_default = mk_block(&mut m, &mut fd);
    let b_join = mk_block(&mut m, &mut fd);
    m.functions.push(fd);
    m.classes[0].methods.push(fid);

    let link_norm = |m: &mut Module, from: BlockId, to: BlockId| {
        m.blocks[to.index()].preds.push(Edge {
            from,
            kind: EdgeKind::Normal,
        });
    };
    let emit_val = |m: &mut Module, bid: BlockId, op: Op| -> ValueId {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        vid
    };
    let emit_void = |m: &mut Module, bid: BlockId, op: Op| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        iid
    };

    let s_disc = m.sym.intern("DISC");
    let s_src = m.sym.intern("TAINT_SRC");
    let s_sink = m.sym.intern("sink");
    let s_clean_sink = m.sym.intern("clean_sink");
    let s_safe = m.sym.intern("safe");

    let c0 = m.consts.push(Const::Int32(0));
    let c1 = m.consts.push(Const::Int32(1));
    let c2 = m.consts.push(Const::Int32(2));
    let c_safe = m.consts.push(Const::String(s_safe));

    let v_disc = emit_val(
        &mut m,
        b_entry,
        Op::TryGetGlobal {
            name: s_disc,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_entry,
        Op::Switch(Box::new(SwitchData {
            discriminant: v_disc,
            cases: vec![
                erek_ir::SwitchCase::new(c0, b_case0),
                erek_ir::SwitchCase::new(c1, b_case1),
                erek_ir::SwitchCase::new(c2, b_case2),
            ],
            default_dest: b_default,
        })),
    );
    for &arm in &[b_case0, b_case1, b_case2, b_default] {
        link_norm(&mut m, b_entry, arm);
    }

    let v_c0 = emit_val(&mut m, b_case0, Op::LoadConst(c_safe));
    let v_csink = emit_val(
        &mut m,
        b_case0,
        Op::TryGetGlobal {
            name: s_clean_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_case0,
        Op::Call {
            callee: v_csink,
            this: None,
            args: vec![v_c0],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_case0, Op::Branch { dest: b_join });
    link_norm(&mut m, b_case0, b_join);

    let v_c1 = emit_val(&mut m, b_case1, Op::LoadConst(c_safe));
    emit_void(&mut m, b_case1, Op::Branch { dest: b_join });
    link_norm(&mut m, b_case1, b_join);

    // Case 2 loads tainted source!
    let v_c2 = emit_val(
        &mut m,
        b_case2,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    emit_void(&mut m, b_case2, Op::Branch { dest: b_join });
    link_norm(&mut m, b_case2, b_join);

    let v_def = emit_val(&mut m, b_default, Op::LoadConst(c_safe));
    emit_void(&mut m, b_default, Op::Branch { dest: b_join });
    link_norm(&mut m, b_default, b_join);

    let v_merged = emit_val(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::normal(b_case0, v_c0),
                erek_ir::PhiInput::normal(b_case1, v_c1),
                erek_ir::PhiInput::normal(b_case2, v_c2),
                erek_ir::PhiInput::normal(b_default, v_def),
            ],
        },
    );
    let v_sink = emit_val(
        &mut m,
        b_join,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let sink_call = emit_void(
        &mut m,
        b_join,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_merged],
            kind: CallKind::Direct,
        },
    );
    // Note: `Op::Call` has a result in EREK IR; wire a dummy result value so `verify_module` passes!
    let sink_res = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Inst(sink_call),
        ty: Ty::Any,
    });
    m.insts[sink_call.index()].result = Some(sink_res);
    emit_void(&mut m, b_join, Op::Return { value: None });

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_SRC".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink".to_owned(),
            },
            SinkSpec::Call {
                name: "clean_sink".to_owned(),
            },
        ],
        ..TaintConfig::default()
    };
    let (rep_sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
    let (rep_dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
    assert_stage0_dense_sparse_equiv(&rep_dense, &rep_sparse);
    assert_eq!(rep_sparse.hits.len(), 1);
    assert_eq!(rep_sparse.hits[0].sink, "sink");
    assert_eq!(rep_sparse.hits[0].call, sink_call);
    assert!(!rep_sparse.hits[0].path.is_empty());
}

/// Stage 0 (`#107`): `Op::RequireModule { specifier }` propagates module exports,
/// `ModuleImport` sources, `SummaryRegistry` summaries, and tainted dynamic specifiers.
#[test]
fn require_module_propagates_exports_and_summary_and_tainted_specifier() {
    use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint_with_sparse_for_test};
    use crate::summary::{Endpoint, Summary};
    use erek_ir::{ClassRole, FuncRole, ModuleRecord, ModuleRecordKind};

    let mut m = Module::new();
    let d_cjs = m.sym.intern("Llib;");
    let n_cjs = m.sym.intern("./lib");
    let mut cls_cjs = ClassData::new(d_cjs, n_cjs);
    cls_cjs.role = ClassRole::ModuleRecord;
    let cid_cjs = ClassId::new(0);
    m.classes.push(cls_cjs);

    let d_app = m.sym.intern("Lapp;");
    let n_app = m.sym.intern("./app");
    let mut cls_app = ClassData::new(d_app, n_app);
    cls_app.role = ClassRole::ModuleRecord;
    let cid_app = ClassId::new(1);
    m.classes.push(cls_app);

    let add_fn = |m: &mut Module, cid: ClassId, name: &str, role: FuncRole| -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd.role = role;
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    };
    let emit_val = |m: &mut Module, bid: BlockId, op: Op| -> ValueId {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        vid
    };
    let emit_void = |m: &mut Module, bid: BlockId, op: Op| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        iid
    };

    let (f_cjs, b_cjs) = add_fn(&mut m, cid_cjs, "func_main_0", FuncRole::ModuleInit);
    let (f_app, b_app) = add_fn(&mut m, cid_app, "func_main_0", FuncRole::ModuleInit);
    m.add_module_record(ModuleRecord {
        name: n_cjs,
        owner_class: Some(cid_cjs),
        entry_func: Some(f_cjs),
        kind: ModuleRecordKind::Cjs { module_id: Some(7) },
    });
    m.add_module_record(ModuleRecord {
        name: n_app,
        owner_class: Some(cid_app),
        entry_func: Some(f_app),
        kind: ModuleRecordKind::Cjs { module_id: None },
    });

    let s_src = m.sym.intern("CJS_SECRET");
    let s_dyn_spec = m.sym.intern("DYN_SPEC");
    let s_sum_mod = m.sym.intern("native-secret-mod");
    let s_sink_cjs = m.sym.intern("sink_cjs");
    let s_sink_sum = m.sym.intern("sink_sum");
    let s_sink_dyn = m.sym.intern("sink_dyn");

    // `./lib` returns tainted value from its CJS entry function.
    let v_cjs_secret = emit_val(
        &mut m,
        b_cjs,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_cjs,
        Op::Return {
            value: Some(v_cjs_secret),
        },
    );

    // `./app`:
    // 1. `v1 = RequireModule(7)` (bundled CJS numeric ID -> `./lib`) -> `sink_cjs(v1)`
    let c_id7 = m.consts.push(Const::Int32(7));
    let v_id7 = emit_val(&mut m, b_app, Op::LoadConst(c_id7));
    let v_req_cjs = emit_val(&mut m, b_app, Op::RequireModule { specifier: v_id7 });
    let fn_s1 = emit_val(
        &mut m,
        b_app,
        Op::TryGetGlobal {
            name: s_sink_cjs,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_app,
        Op::Call {
            callee: fn_s1,
            this: None,
            args: vec![v_req_cjs],
            kind: CallKind::Direct,
        },
    );

    // 2. `v2 = RequireModule("native-secret-mod")` matched by `SummaryRegistry` source/summary -> `sink_sum(v2)`
    let c_sum = m.consts.push(Const::String(s_sum_mod));
    let v_sum_spec = emit_val(&mut m, b_app, Op::LoadConst(c_sum));
    let v_req_sum = emit_val(
        &mut m,
        b_app,
        Op::RequireModule {
            specifier: v_sum_spec,
        },
    );
    let fn_s2 = emit_val(
        &mut m,
        b_app,
        Op::TryGetGlobal {
            name: s_sink_sum,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_app,
        Op::Call {
            callee: fn_s2,
            this: None,
            args: vec![v_req_sum],
            kind: CallKind::Direct,
        },
    );

    // 3. `v3 = RequireModule(tainted_spec)` -> `sink_dyn(v3)` AND `"require"` sink on `specifier`!
    let v_tainted_spec = emit_val(
        &mut m,
        b_app,
        Op::TryGetGlobal {
            name: s_dyn_spec,
            default: None,
        },
    );
    let v_req_dyn = emit_val(
        &mut m,
        b_app,
        Op::RequireModule {
            specifier: v_tainted_spec,
        },
    );
    let fn_s3 = emit_val(
        &mut m,
        b_app,
        Op::TryGetGlobal {
            name: s_sink_dyn,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_app,
        Op::Call {
            callee: fn_s3,
            this: None,
            args: vec![v_req_dyn],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_app, Op::Return { value: None });

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);

    let cfg = TaintConfig {
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "CJS_SECRET".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "DYN_SPEC".to_owned(),
            },
            SourceSpec::ModuleImport {
                specifier: "native-secret-mod".to_owned(),
                import_name: None,
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_cjs".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_sum".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_dyn".to_owned(),
            },
            SinkSpec::Call {
                name: "require".to_owned(),
            },
        ],
        extra_summaries: vec![crate::summary::SummaryRule::exact(
            "native-secret-mod",
            1,
            Summary::new("native module summary").flow(Endpoint::Param(0), Endpoint::Return),
        )],
        ..TaintConfig::default()
    };
    let (rep_sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
    let (rep_dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
    assert_stage0_dense_sparse_equiv(&rep_dense, &rep_sparse);
    for expected_sink in ["sink_cjs", "sink_sum", "sink_dyn", "require"] {
        assert!(
            rep_sparse.hits.iter().any(|h| h.sink == expected_sink),
            "RequireModule must reach sink `{expected_sink}`: {:?}",
            rep_sparse.hits
        );
    }
}

/// Indexed `resolve_require_module_info` (`ModuleLinkTable::resolve_require_module_records`
/// and `resolve_require_module_records_by_key`) resolves relative `./` specifiers and
/// `PlatformNameRules::normalize_specifier`-normalized keys in `O(1)` while rejecting
/// negative signed `Const::Int32` values (`-1`) in `const_uint_specifier`.
#[test]
fn require_module_indexed_resolution_handles_relative_name_rules_and_rejects_neg_int32() {
    use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint};
    use crate::platform::{PlatformNameRules, test_support::TestHostModel};
    use crate::problem::indexes::{const_uint_specifier, resolve_require_module_info};
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::module::{EsModule, ExportDecl};
    use erek_ir::{ClassRole, FuncRole, ModuleRecord, ModuleRecordKind};
    use std::borrow::Cow;
    use std::sync::Arc;

    #[derive(Debug)]
    struct ColonExtRules;
    impl PlatformNameRules for ColonExtRules {
        fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
            if let Some(rest) = raw.strip_prefix("@ext:") {
                Cow::Owned(format!("@ext.{rest}"))
            } else {
                Cow::Borrowed(raw)
            }
        }
    }

    let mut m = Module::new();
    let add_rec_cls = |m: &mut Module, desc: &str, name: &str| -> (ClassId, Sym) {
        let d = m.sym.intern(desc);
        let n = m.sym.intern(name);
        let mut cls = ClassData::new(d, n);
        cls.role = ClassRole::ModuleRecord;
        let cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(cls);
        (cid, n)
    };
    let add_fn = |m: &mut Module, cid: ClassId, name: &str, role: FuncRole| -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd.role = role;
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    };
    let emit_val = |m: &mut Module, bid: BlockId, op: Op| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, vid)
    };
    let emit_void = |m: &mut Module, bid: BlockId, op: Op| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        iid
    };

    // 0: `src/helper` (ESM exporting `default`), resolved relatively via `./helper` from `src/app`.
    let (cid_rel, n_rel) = add_rec_cls(&mut m, "Lsrc/helper;", "src/helper");
    let (f_rel, b_rel) = add_fn(&mut m, cid_rel, "func_main_0", FuncRole::ModuleInit);
    let sym_default = m.sym.intern("default");
    m.add_module_record(ModuleRecord {
        name: n_rel,
        owner_class: Some(cid_rel),
        entry_func: Some(f_rel),
        kind: ModuleRecordKind::Esm(EsModule {
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: sym_default,
                local_name: sym_default,
            }],
            module_requests: Vec::new(),
        }),
    });

    // 1: `@ext.secret` (ESM exporting `default`), resolved via `PlatformNameRules` from `@ext:secret`.
    let (cid_norm, n_norm) = add_rec_cls(&mut m, "L@ext.secret;", "@ext.secret");
    let (f_norm, b_norm) = add_fn(&mut m, cid_norm, "func_main_0", FuncRole::ModuleInit);
    m.add_module_record(ModuleRecord {
        name: n_norm,
        owner_class: Some(cid_norm),
        entry_func: Some(f_norm),
        kind: ModuleRecordKind::Esm(EsModule {
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: sym_default,
                local_name: sym_default,
            }],
            module_requests: Vec::new(),
        }),
    });

    // 2: CJS record with `module_id: u32::MAX` — must NEVER match `Const::Int32((-1i32) as u32)`!
    let (cid_max, n_max) = add_rec_cls(&mut m, "Lmax_id;", "max_id");
    let (f_max, b_max) = add_fn(&mut m, cid_max, "func_main_0", FuncRole::ModuleInit);
    m.add_module_record(ModuleRecord {
        name: n_max,
        owner_class: Some(cid_max),
        entry_func: Some(f_max),
        kind: ModuleRecordKind::Cjs {
            module_id: Some(u32::MAX),
        },
    });

    // 3: `src/app` caller.
    let (cid_app, n_app) = add_rec_cls(&mut m, "Lsrc/app;", "src/app");
    let (f_app, b_app) = add_fn(&mut m, cid_app, "func_main_0", FuncRole::ModuleInit);
    m.add_module_record(ModuleRecord {
        name: n_app,
        owner_class: Some(cid_app),
        entry_func: Some(f_app),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_rel_src = m.sym.intern("REL_SECRET");
    let s_norm_src = m.sym.intern("NORM_SECRET");
    let s_max_src = m.sym.intern("MAX_SECRET");
    let (_, v_rel_taint) = emit_val(
        &mut m,
        b_rel,
        Op::TryGetGlobal {
            name: s_rel_src,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_rel,
        Op::StoreModuleVar {
            index: 0,
            value: v_rel_taint,
        },
    );
    emit_void(&mut m, b_rel, Op::Return { value: None });

    let (_, v_norm_taint) = emit_val(
        &mut m,
        b_norm,
        Op::TryGetGlobal {
            name: s_norm_src,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_norm,
        Op::StoreModuleVar {
            index: 0,
            value: v_norm_taint,
        },
    );
    emit_void(&mut m, b_norm, Op::Return { value: None });

    let (_, v_max_taint) = emit_val(
        &mut m,
        b_max,
        Op::TryGetGlobal {
            name: s_max_src,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_max,
        Op::Return {
            value: Some(v_max_taint),
        },
    );

    let sym_rel_spec = m.sym.intern("./helper");
    let c_rel_spec = m.consts.push(Const::String(sym_rel_spec));
    let (_, v_rel_spec) = emit_val(&mut m, b_app, Op::LoadConst(c_rel_spec));
    let (iid_req_rel, v_req_rel) = emit_val(
        &mut m,
        b_app,
        Op::RequireModule {
            specifier: v_rel_spec,
        },
    );
    let s_sink_rel = m.sym.intern("sink_rel");
    let (_, fn_s_rel) = emit_val(
        &mut m,
        b_app,
        Op::TryGetGlobal {
            name: s_sink_rel,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_app,
        Op::Call {
            callee: fn_s_rel,
            this: None,
            args: vec![v_req_rel],
            kind: CallKind::Direct,
        },
    );

    let sym_norm_spec = m.sym.intern("@ext:secret");
    let c_norm_spec = m.consts.push(Const::String(sym_norm_spec));
    let (_, v_norm_spec) = emit_val(&mut m, b_app, Op::LoadConst(c_norm_spec));
    let (iid_req_norm, v_req_norm) = emit_val(
        &mut m,
        b_app,
        Op::RequireModule {
            specifier: v_norm_spec,
        },
    );
    let s_sink_norm = m.sym.intern("sink_norm");
    let (_, fn_s_norm) = emit_val(
        &mut m,
        b_app,
        Op::TryGetGlobal {
            name: s_sink_norm,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_app,
        Op::Call {
            callee: fn_s_norm,
            this: None,
            args: vec![v_req_norm],
            kind: CallKind::Direct,
        },
    );

    let c_neg1 = m.consts.push(Const::Int32((-1i32) as u32));
    let (_, v_neg1) = emit_val(&mut m, b_app, Op::LoadConst(c_neg1));
    let (iid_req_neg1, v_req_neg1) =
        emit_val(&mut m, b_app, Op::RequireModule { specifier: v_neg1 });
    let s_sink_neg1 = m.sym.intern("sink_neg1");
    let (_, fn_s_neg1) = emit_val(
        &mut m,
        b_app,
        Op::TryGetGlobal {
            name: s_sink_neg1,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_app,
        Op::Call {
            callee: fn_s_neg1,
            this: None,
            args: vec![v_req_neg1],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_app, Op::Return { value: None });

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);

    assert_eq!(const_uint_specifier(&m, v_neg1), None);
    let links = ModuleLinkTable::build(&m);
    let rules = ColonExtRules;
    let info_rel = resolve_require_module_info(&m, &links, None, iid_req_rel, v_rel_spec, None);
    assert_eq!(info_rel.owner_classes, vec![cid_rel]);
    assert_eq!(info_rel.entry_funcs, vec![f_rel]);

    let info_norm =
        resolve_require_module_info(&m, &links, None, iid_req_norm, v_norm_spec, Some(&rules));
    assert_eq!(info_norm.owner_classes, vec![cid_norm]);
    assert_eq!(info_norm.entry_funcs, vec![f_norm]);

    let info_neg1 =
        resolve_require_module_info(&m, &links, None, iid_req_neg1, v_neg1, Some(&rules));
    assert!(info_neg1.owner_classes.is_empty());
    assert!(info_neg1.entry_funcs.is_empty());
    assert_eq!(info_neg1.spec_str, None);

    let cfg = TaintConfig {
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "REL_SECRET".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "NORM_SECRET".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "MAX_SECRET".to_owned(),
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_rel".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_norm".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_neg1".to_owned(),
            },
        ],
        platform_model: Some(
            TestHostModel::new()
                .with_name_rules(Arc::new(ColonExtRules))
                .into_arc(),
        ),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_rel"),
        "relative RequireModule must propagate taint: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_norm"),
        "PlatformNameRules-normalized RequireModule must propagate taint: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.sink == "sink_neg1"),
        "negative Const::Int32(-1) RequireModule must not match module_id u32::MAX: {:?}",
        rep.hits
    );
}

/// Stage 0 (`#107`, `P2-2(a)`): Implicit function frame (`ExplicitScopeKey::ImplicitFunc`)
/// resolves `PutLexVar { env: Current, level: 0 }` and `ie = GetEnv { env: Current, level: 0 };
/// GetLexVar { env: Value(ie), level: 0 }` to the exact same `ExplicitLexEnvIndex` scope ID,
/// and `TaintProblem::lex_env_ids_at` never falls back to `StaticLexEnvIndex`'s disjoint ID space
/// on unknown `EnvBase::Value` instructions.
#[test]
fn explicit_ssa_implicit_func_frame_and_mixed_unknown_env_never_mix_id_spaces() {
    use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint_with_sparse_for_test};
    use erek_ir::op::LexEnvKind;
    use erek_ir::{ClassRole, EnvBase, FuncRole};

    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    let mut cls = ClassData::new(d_glob, n_glob);
    cls.role = ClassRole::Global;
    m.classes.push(cls);

    let add_fn = |m: &mut Module, name: &str, role: FuncRole| -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd.role = role;
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    };
    let emit_val = |m: &mut Module, bid: BlockId, op: Op| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, vid)
    };
    let emit_void = |m: &mut Module, bid: BlockId, op: Op| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        iid
    };

    let s_src = m.sym.intern("TAINT_SRC");
    let s_unk_env = m.sym.intern("UNKNOWN_ENV");
    let s_sink_imp = m.sym.intern("sink_implicit");
    let s_sink_child = m.sym.intern("sink_implicit_child");
    let s_sink_unk = m.sym.intern("sink_mixed_unk");
    let s_clean_sink = m.sym.intern("clean_sink");

    // Prefix helper with explicit `NewLexEnv` scopes so `StaticLexEnvIndex` and
    // `ExplicitLexEnvIndex` assign distinct numeric offsets to subsequent functions.
    let (f_pad, b_pad) = add_fn(&mut m, "padScopes", FuncRole::Normal);
    let (_, v_pad_env) = emit_val(
        &mut m,
        b_pad,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, v_pad_val) = emit_val(
        &mut m,
        b_pad,
        Op::GetLexVar {
            env: EnvBase::Value(v_pad_env),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(&mut m, b_pad, Op::PopLexEnv);
    emit_void(
        &mut m,
        b_pad,
        Op::Return {
            value: Some(v_pad_val),
        },
    );

    // Child closure capturing `implicit_fn`'s implicit frame via `DefineFunc { env: Value(ie) }`.
    let (f_child, b_child) = add_fn(&mut m, "implicitChild", FuncRole::Normal);
    let (_, v_child_read) = emit_val(
        &mut m,
        b_child,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, fn_sink_child) = emit_val(
        &mut m,
        b_child,
        Op::TryGetGlobal {
            name: s_sink_child,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_child,
        Op::Call {
            callee: fn_sink_child,
            this: None,
            args: vec![v_child_read],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_child, Op::Return { value: None });

    // `f_implicit`: NO `NewLexEnv`; writes via `EnvBase::Current` and reads via `GetEnv` + `EnvBase::Value`.
    let (f_implicit, b_imp) = add_fn(&mut m, "implicitOwner", FuncRole::Normal);
    let (_, v_taint) = emit_val(
        &mut m,
        b_imp,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    let put_imp_iid = emit_void(
        &mut m,
        b_imp,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_taint,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, v_ie) = emit_val(
        &mut m,
        b_imp,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let (get_imp_iid, v_imp_got) = emit_val(
        &mut m,
        b_imp,
        Op::GetLexVar {
            env: EnvBase::Value(v_ie),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, fn_sink_imp) = emit_val(
        &mut m,
        b_imp,
        Op::TryGetGlobal {
            name: s_sink_imp,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_imp,
        Op::Call {
            callee: fn_sink_imp,
            this: None,
            args: vec![v_imp_got],
            kind: CallKind::Direct,
        },
    );
    let (_, v_child_clos) = emit_val(
        &mut m,
        b_imp,
        Op::DefineFunc {
            body: f_child,
            env: EnvBase::Value(v_ie),
            captures: vec![],
            length: 0,
        },
    );
    let _ = emit_val(
        &mut m,
        b_imp,
        Op::Call {
            callee: v_child_clos,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_imp, Op::Return { value: None });

    // Unrelated function with its own implicit frame: slot 0 must stay isolated and clean.
    let (f_other_imp, b_other) = add_fn(&mut m, "unrelatedImplicit", FuncRole::Normal);
    let (_, v_ie_other) = emit_val(
        &mut m,
        b_other,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let (other_get_iid, v_other_got) = emit_val(
        &mut m,
        b_other,
        Op::GetLexVar {
            env: EnvBase::Value(v_ie_other),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, fn_clean_sink) = emit_val(
        &mut m,
        b_other,
        Op::TryGetGlobal {
            name: s_clean_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_other,
        Op::Call {
            callee: fn_clean_sink,
            this: None,
            args: vec![v_other_got],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_other, Op::Return { value: None });

    // Function reading `GetLexVar` from an unknown SSA `EnvBase::Value`: must NOT fall back
    // to `StaticLexEnvIndex` IDs (`lex_env_ids_at` must be empty) and must conservatively hit.
    let (f_unk, b_unk) = add_fn(&mut m, "mixedUnknownReader", FuncRole::Normal);
    let (_, v_unk) = emit_val(
        &mut m,
        b_unk,
        Op::TryGetGlobal {
            name: s_unk_env,
            default: None,
        },
    );
    let (unk_get_iid, v_unk_got) = emit_val(
        &mut m,
        b_unk,
        Op::GetLexVar {
            env: EnvBase::Value(v_unk),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, fn_sink_unk) = emit_val(
        &mut m,
        b_unk,
        Op::TryGetGlobal {
            name: s_sink_unk,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_unk,
        Op::Call {
            callee: fn_sink_unk,
            this: None,
            args: vec![v_unk_got],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_unk, Op::Return { value: None });

    // `func_main_0`: invokes `f_pad`, `f_implicit`, `f_other_imp`, and `f_unk` as independent
    // top-level functions via `Const::method_ref` + `frame_init_consts` + `CallKind::Direct`
    // (NOT `DefineFunc`, which would capture `func_main_0`'s lexical frame).
    let (f_main, b_main) = add_fn(&mut m, "func_main_0", FuncRole::ModuleInit);
    for callee_fid in [f_pad, f_implicit, f_other_imp, f_unk] {
        let c_fn = m.consts.push(Const::method_ref(callee_fid));
        let v_fn = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Const(c_fn),
            ty: Ty::Any,
        });
        m.functions[f_main.index()].frame_init_consts.push(v_fn);
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_fn,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
    }
    emit_void(&mut m, b_main, Op::Return { value: None });

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let reg = SummaryRegistry::new();
    let cfg_prob = TaintConfig::default();
    let prob = TaintProblem::new_with_links(
        &m,
        links,
        &cg,
        Oracle::Rung0(Rung0AliasOracle::new(&m)),
        &reg,
        &cfg_prob,
    );
    assert!(prob.explicit_lex_env.has_explicit_ssa());
    assert!(
        !prob.lex_env_ids_at(put_imp_iid).is_empty(),
        "implicit PutLexVar must receive an ExplicitScopeKey::ImplicitFunc ID"
    );
    assert_eq!(
        prob.lex_env_ids_at(put_imp_iid),
        prob.lex_env_ids_at(get_imp_iid),
        "PutLexVar(Current) and GetLexVar(Value(GetEnv(Current))) must share the exact same ID"
    );
    assert_ne!(
        prob.lex_env_ids_at(put_imp_iid),
        prob.lex_env_ids_at(other_get_iid),
        "independent NewLexEnv-free functions must receive distinct ImplicitFunc IDs"
    );
    assert!(
        prob.lex_env_ids_at(unk_get_iid).is_empty(),
        "unknown EnvBase::Value must never fall back to StaticLexEnvIndex IDs"
    );

    for rung in [0u8, 1, 2] {
        let cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SRC".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_implicit".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_implicit_child".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_mixed_unk".to_owned(),
                },
                SinkSpec::Call {
                    name: "clean_sink".to_owned(),
                },
            ],
            alias_rung: rung,
            ..TaintConfig::default()
        };
        let (rep_sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
        let (rep_dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
        assert_stage0_dense_sparse_equiv(&rep_dense, &rep_sparse);
        for expected in ["sink_implicit", "sink_implicit_child", "sink_mixed_unk"] {
            assert!(
                rep_sparse.hits.iter().any(|h| h.sink == expected),
                "rung {rung}: expected hit on `{expected}`, got {:?}",
                rep_sparse.hits
            );
        }
        assert!(
            !rep_sparse.hits.iter().any(|h| h.sink == "clean_sink"),
            "rung {rung}: unrelated implicit function frame must remain isolated: {:?}",
            rep_sparse.hits
        );
    }
}

/// Stage 0 (`#107`, `P2-2(b)`): `TaintBase::LexVar(LEX_ENV_WILDCARD_ID, slot)` (`0x1FFF_FFFF`)
/// matches `Op::GetLexVar` unconditionally across Rungs 0, 1, and 2—including when
/// `env` is `EnvBase::Value(param)` whose Rung-2 PTA sites are closed (`!resolved.has_unknown`)
/// while `ExplicitLexEnvIndex::env_ids_at` is empty.
#[test]
fn explicit_ssa_lex_var_wildcard_id_matches_unconditionally_across_rungs() {
    use super::lex_env::LEX_ENV_WILDCARD_ID;
    use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint_with_sparse_for_test};
    use erek_analysis::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze_with_links_and_roots};
    use erek_ir::op::LexEnvKind;
    use erek_ir::{ClassRole, EnvBase, FuncRole};

    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    let mut cls = ClassData::new(d_glob, n_glob);
    cls.role = ClassRole::Global;
    m.classes.push(cls);

    let emit_val = |m: &mut Module, bid: BlockId, op: Op| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, vid)
    };
    let emit_void = |m: &mut Module, bid: BlockId, op: Op| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        iid
    };

    let s_src = m.sym.intern("TAINT_SRC");
    let s_unk_env = m.sym.intern("UNKNOWN_ENV");
    let s_sink_param = m.sym.intern("sink_closed_param");
    let s_sink_conc = m.sym.intern("sink_concrete");
    let s_clean_sink = m.sym.intern("clean_sink");

    // `f_param_reader(func, new_target, this, p_env)` (`DynamicEcma` user arg0 = `params[3]`):
    // receives ONLY concrete `NewLexEnv` site `v_conc_env`, so Rung 2 closes `p_env`
    // (`resolved.has_unknown == false`), while `ExplicitLexEnvIndex` leaves `ids` empty.
    let sym_reader = m.sym.intern("closedParamReader");
    let f_param_reader = FuncId::new(m.functions.len() as u32);
    let mut fd_reader = FunctionData::new(cid, sym_reader, FunctionKind::Function);
    fd_reader.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd_reader.role = FuncRole::Normal;
    let mut reader_params = Vec::with_capacity(4);
    for idx in 0..4u16 {
        let pv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        reader_params.push(pv);
    }
    fd_reader.params = reader_params.clone();
    let b_reader = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd_reader.blocks.push(b_reader);
    m.functions.push(fd_reader);
    m.classes[cid.index()].methods.push(f_param_reader);

    let p_env = reader_params[3];
    let (param_get_iid, v_param_slot3) = emit_val(
        &mut m,
        b_reader,
        Op::GetLexVar {
            env: EnvBase::Value(p_env),
            level: 0,
            slot: 3,
            kind: LexEnvKind::Plain,
        },
    );
    let (param_ret_iid, fn_sink_param) = emit_val(
        &mut m,
        b_reader,
        Op::TryGetGlobal {
            name: s_sink_param,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_reader,
        Op::Call {
            callee: fn_sink_param,
            this: None,
            args: vec![v_param_slot3],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_reader, Op::Return { value: None });

    // `func_main_0`: mints `LexVar(LEX_ENV_WILDCARD_ID, 3)` via unknown `PutLexVar`, then calls
    // `f_param_reader(v_conc_env)` and also reads `v_conc_env` directly.
    let sym_main = m.sym.intern("func_main_0");
    let f_main = FuncId::new(m.functions.len() as u32);
    let mut fd_main = FunctionData::new(cid, sym_main, FunctionKind::Function);
    fd_main.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd_main.role = FuncRole::ModuleInit;
    let b_main = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd_main.blocks.push(b_main);
    m.functions.push(fd_main);
    m.classes[cid.index()].methods.push(f_main);

    let (_, v_taint) = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    let (_, v_unk_env) = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_unk_env,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Value(v_unk_env),
            level: 0,
            slot: 3,
            value: v_taint,
            kind: LexEnvKind::Plain,
        },
    );

    let (_, v_conc_env) = emit_val(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 4,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(&mut m, b_main, Op::PopLexEnv);

    let (_, v_reader_fn) = emit_val(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_param_reader,
            env: EnvBase::Current,
            captures: vec![],
            length: 1,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: v_reader_fn,
            this: None,
            args: vec![v_conc_env],
            kind: CallKind::Dynamic,
        },
    );

    let (_, v_conc_slot3) = emit_val(
        &mut m,
        b_main,
        Op::GetLexVar {
            env: EnvBase::Value(v_conc_env),
            level: 0,
            slot: 3,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, fn_sink_conc) = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_sink_conc,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_sink_conc,
            this: None,
            args: vec![v_conc_slot3],
            kind: CallKind::Direct,
        },
    );

    let (_, v_conc_slot1) = emit_val(
        &mut m,
        b_main,
        Op::GetLexVar {
            env: EnvBase::Value(v_conc_env),
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, fn_clean_sink) = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_clean_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_clean_sink,
            this: None,
            args: vec![v_conc_slot1],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);

    // Direct Rung-2 predicate & transfer check on `LexVar(LEX_ENV_WILDCARD_ID, 3)` (`0x1FFF_FFFF`).
    assert_eq!(LEX_ENV_WILDCARD_ID, 0x1FFF_FFFF);
    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let erek_analysis::dataflow::pta::PtaParts {
        graph: r2_graph,
        tables: r2_tables,
        stats: r2_stats,
    } = analyze_with_links_and_roots(&m, &links, &cg, &PtaConfig::default(), None).into_parts();
    let reg = SummaryRegistry::new();
    let cfg_r2 = TaintConfig {
        alias_rung: 2,
        ..TaintConfig::default()
    };
    let prob_r2 = TaintProblem::new_with_links(
        &m,
        links,
        &r2_graph,
        Oracle::rung2(Rung2AliasOracle::new(&m, r2_tables, r2_stats)),
        &reg,
        &cfg_r2,
    );
    assert!(prob_r2.lex_env_ids_at(param_get_iid).is_empty());
    assert!(prob_r2.lex_var_matches_at(param_get_iid, LEX_ENV_WILDCARD_ID));
    let wildcard_fact = Fact::of(TaintFact {
        base: TaintBase::LexVar(LEX_ENV_WILDCARD_ID, 3),
        fields: FieldChain::new(),
    });
    let mut flow_out = Vec::new();
    prob_r2.normal_flow(
        &m,
        param_get_iid,
        param_ret_iid,
        &wildcard_fact,
        &mut flow_out,
    );
    assert!(
        flow_out.contains(&Fact::of(TaintFact {
            base: TaintBase::Local(v_param_slot3),
            fields: FieldChain::new(),
        })),
        "LexVar(LEX_ENV_WILDCARD_ID, 3) must materialize Local(result) unconditionally: {:?}",
        flow_out
    );

    for rung in [0u8, 1, 2] {
        let cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SRC".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_closed_param".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_concrete".to_owned(),
                },
                SinkSpec::Call {
                    name: "clean_sink".to_owned(),
                },
            ],
            alias_rung: rung,
            ..TaintConfig::default()
        };
        let (rep_sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
        let (rep_dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
        assert_stage0_dense_sparse_equiv(&rep_dense, &rep_sparse);
        assert!(
            rep_sparse
                .hits
                .iter()
                .any(|h| h.sink == "sink_closed_param"),
            "rung {rung}: LexVar(LEX_ENV_WILDCARD_ID, 3) must hit `sink_closed_param`: {:?}",
            rep_sparse.hits
        );
        assert!(
            rep_sparse.hits.iter().any(|h| h.sink == "sink_concrete"),
            "rung {rung}: LexVar(LEX_ENV_WILDCARD_ID, 3) must hit `sink_concrete`: {:?}",
            rep_sparse.hits
        );
        assert!(
            !rep_sparse.hits.iter().any(|h| h.sink == "clean_sink"),
            "rung {rung}: non-matching slot 1 must stay clean: {:?}",
            rep_sparse.hits
        );
    }
}

/// Stage 0 (`#107`, `P3-3`): Pushing `> 32` nested `NewLexEnv` frames (`MAX_DEPTH = 32`)
/// followed by matching `PopLexEnv` instructions sets `overflowed = true` and surfaces
/// `LocalFrameItem::Unknown` (`has_unknown = true`) rather than falling back to `FuncEntry`,
/// preserving sound taint propagation across Rungs 0, 1, and 2 (dense == sparse).
#[test]
fn explicit_ssa_deep_new_lex_env_overflow_and_pop_propagates_conservatively() {
    use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint_with_sparse_for_test};
    use erek_ir::op::LexEnvKind;
    use erek_ir::{ClassRole, EnvBase, FuncRole};

    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    let mut cls = ClassData::new(d_glob, n_glob);
    cls.role = ClassRole::Global;
    m.classes.push(cls);

    let sym_main = m.sym.intern("func_main_0");
    let f_main = FuncId::new(0);
    let mut fd_main = FunctionData::new(cid, sym_main, FunctionKind::Function);
    fd_main.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd_main.role = FuncRole::ModuleInit;
    let b_main = BlockId::new(0);
    m.blocks.push(Block::default());
    fd_main.blocks.push(b_main);
    m.functions.push(fd_main);
    m.classes[0].methods.push(f_main);

    let emit_val = |m: &mut Module, bid: BlockId, op: Op| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, vid)
    };
    let emit_void = |m: &mut Module, bid: BlockId, op: Op| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        iid
    };

    let s_src = m.sym.intern("TAINT_SRC");
    let s_sink = m.sym.intern("sink_after_overflow");
    let s_sink_getenv = m.sym.intern("sink_getenv_after_overflow");

    // Outer `NewLexEnv` storing taint at `slot: 0`.
    let _ = emit_val(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, v_src) = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_src,
            kind: LexEnvKind::Plain,
        },
    );

    // Push 34 nested `NewLexEnv` frames (`> MAX_DEPTH = 32`, evicting the outer `NewLexEnv`),
    // then pop all 34 nested frames back to the evicted outer `NewLexEnv`.
    const NESTED_DEPTH: usize = 34;
    for _ in 0..NESTED_DEPTH {
        let _ = emit_val(
            &mut m,
            b_main,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
    }
    for _ in 0..NESTED_DEPTH {
        emit_void(&mut m, b_main, Op::PopLexEnv);
    }

    let (get_after_pops_iid, v_after_pops) = emit_val(
        &mut m,
        b_main,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, fn_sink) = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_sink,
            this: None,
            args: vec![v_after_pops],
            kind: CallKind::Direct,
        },
    );

    // Also test explicit `GetEnv` + `EnvBase::Value` after the overflowed `PopLexEnv` sequence
    // (which also activates `ExplicitLexEnvIndex::has_explicit_ssa`).
    let (_, v_env_after) = emit_val(
        &mut m,
        b_main,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let (_, v_via_getenv) = emit_val(
        &mut m,
        b_main,
        Op::GetLexVar {
            env: EnvBase::Value(v_env_after),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, fn_sink_ge) = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_sink_getenv,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_sink_ge,
            this: None,
            args: vec![v_via_getenv],
            kind: CallKind::Direct,
        },
    );

    emit_void(&mut m, b_main, Op::PopLexEnv);
    emit_void(&mut m, b_main, Op::Return { value: None });

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let reg = SummaryRegistry::new();
    let cfg_prob = TaintConfig::default();
    let prob = TaintProblem::new_with_links(
        &m,
        links,
        &cg,
        Oracle::Rung0(Rung0AliasOracle::new(&m)),
        &reg,
        &cfg_prob,
    );
    assert!(prob.explicit_lex_env.has_explicit_ssa());
    assert!(
        prob.resolve_lex_env_sites(get_after_pops_iid, EnvBase::Current, 0)
            .has_unknown,
        "post-overflow PopLexEnv must conservatively report has_unknown = true"
    );
    assert!(
        prob.lex_env_ids_at(get_after_pops_iid).is_empty(),
        "post-overflow PopLexEnv must not resolve to bogus FuncEntry scope IDs"
    );

    for rung in [0u8, 1, 2] {
        let cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SRC".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_after_overflow".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_getenv_after_overflow".to_owned(),
                },
            ],
            alias_rung: rung,
            ..TaintConfig::default()
        };
        let (rep_sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
        let (rep_dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
        assert_stage0_dense_sparse_equiv(&rep_dense, &rep_sparse);
        assert!(
            rep_sparse
                .hits
                .iter()
                .any(|h| h.sink == "sink_after_overflow"),
            "rung {rung}: >32 NewLexEnv + PopLexEnv must conservatively hit `sink_after_overflow`: {:?}",
            rep_sparse.hits
        );
        assert!(
            rep_sparse
                .hits
                .iter()
                .any(|h| h.sink == "sink_getenv_after_overflow"),
            "rung {rung}: >32 NewLexEnv + PopLexEnv + GetEnv must hit `sink_getenv_after_overflow`: {:?}",
            rep_sparse.hits
        );
    }
}

#[test]
fn canonical_class_member_projection_handles_sendable_object_literals_and_deep_nested_composites() {
    use crate::problem::indexes::collect_class_static_method_sites;
    use crate::problem::liveness::{build_proxy_bridge_prop_index, collect_proxy_bridge_seeds};
    use crate::reactive::ReactiveTaintIndex;
    use erek_analysis::callgraph::ReactiveModelIndex;
    use erek_analysis::dataflow::StaticLexEnvIndex;
    use erek_ir::consts::ObjectEntry;
    use erek_ir::op::{DefineClassData, MemberAttrs};
    use erek_ir::{ConstId, LitMethodKind};

    let mut m = Module::new();
    let rec_sym = m.sym.intern("Lproj_test;");
    let mut rec_cls = ClassData::new(rec_sym, rec_sym);
    rec_cls.role = erek_ir::module::ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(rec_cls);

    let add_fn =
        |m: &mut Module, name: &str, kind: FunctionKind, n_params: u16| -> (FuncId, BlockId) {
            let s = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, s, kind);
            fd.frame_abi = erek_ir::FrameAbi::DYNAMIC_DEFAULT;
            fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            if name == "func_main_0" {
                fd.role = erek_ir::module::FuncRole::ModuleInit;
            }
            for i in 0..n_params {
                let pv = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(i),
                    ty: Ty::Any,
                });
                fd.params.push(pv);
            }
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            (fid, bid)
        };
    let push_op = |m: &mut Module, bid: BlockId, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };
    let wrap_nested_composites =
        |m: &mut Module, key: ConstId, mut cur: ConstId, hops: usize| -> ConstId {
            for i in 0..hops {
                if i % 2 == 0 {
                    cur = m.consts.push(Const::ArrayLiteral(vec![cur]));
                } else {
                    cur = m
                        .consts
                        .push(Const::ObjectLiteral(vec![ObjectEntry::new(key, cur)]));
                }
            }
            cur
        };

    // 1. Sendable class functions (1 instance bridge method, 1 `toJSON`, 1 static method, 1 nested closure).
    let (send_ctor, b_sc) = add_fn(&mut m, "SendableCtor", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_sc, Op::Return { value: None }, false);

    let (send_nested_cb, b_snc) = add_fn(&mut m, "sendableNestedCb", FunctionKind::Function, 3);
    let _ = push_op(&mut m, b_snc, Op::Return { value: None }, false);

    let (send_inst_m, b_sim) = add_fn(&mut m, "onSendableMsg", FunctionKind::Function, 4);
    let p_send_msg = m.functions[send_inst_m.index()].params[3];
    let _ = push_op(
        &mut m,
        b_sim,
        Op::DefineFunc {
            body: send_nested_cb,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(&mut m, b_sim, Op::Return { value: None }, false);

    let (send_to_json, b_stj) = add_fn(&mut m, "sendableToJson", FunctionKind::Function, 3);
    let _ = push_op(&mut m, b_stj, Op::Return { value: None }, false);

    let (send_unlisted, b_sul) = add_fn(&mut m, "unlistedSendable", FunctionKind::Function, 4);
    let _ = push_op(&mut m, b_sul, Op::Return { value: None }, false);

    let (send_static_m, b_ssm) = add_fn(&mut m, "sendableStatic", FunctionKind::Function, 3);
    let _ = push_op(&mut m, b_ssm, Op::Return { value: None }, false);

    // 2. ObjectLiteral class functions (getter/setter bridge + instance method + nested closure + static method + `toJSON`).
    let (obj_ctor, b_oc) = add_fn(&mut m, "ObjCtor", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_oc, Op::Return { value: None }, false);

    let s_backing = m.sym.intern("__stateVal");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let (obj_getter, b_og) = add_fn(&mut m, "get_stateVal", FunctionKind::Getter, 3);
    {
        let this_v = m.functions[obj_getter.index()].params[2];
        let (_, w) = push_op(
            &mut m,
            b_og,
            Op::LoadProp {
                object: this_v,
                name: s_backing,
            },
            true,
        );
        let (_, gf) = push_op(
            &mut m,
            b_og,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
            true,
        );
        let (_, rv) = push_op(
            &mut m,
            b_og,
            Op::Call {
                callee: gf,
                this: Some(w),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
            true,
        );
        let _ = push_op(&mut m, b_og, Op::Return { value: Some(rv) }, false);
    }
    let (obj_setter, b_os) = add_fn(&mut m, "set_stateVal", FunctionKind::Setter, 4);
    {
        let this_v = m.functions[obj_setter.index()].params[2];
        let nv = m.functions[obj_setter.index()].params[3];
        let (_, w) = push_op(
            &mut m,
            b_os,
            Op::LoadProp {
                object: this_v,
                name: s_backing,
            },
            true,
        );
        let (_, sf) = push_op(
            &mut m,
            b_os,
            Op::LoadProp {
                object: w,
                name: s_set,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_os,
            Op::Call {
                callee: sf,
                this: Some(w),
                args: vec![nv],
                kind: CallKind::Dynamic,
            },
            true,
        );
        let _ = push_op(&mut m, b_os, Op::Return { value: None }, false);
    }

    let (obj_nested_cb, b_onc) = add_fn(&mut m, "objNestedCb", FunctionKind::Function, 3);
    let _ = push_op(&mut m, b_onc, Op::Return { value: None }, false);

    let (obj_inst_m, b_oim) = add_fn(&mut m, "onObjectMsg", FunctionKind::Function, 4);
    let p_obj_msg = m.functions[obj_inst_m.index()].params[3];
    let _ = push_op(
        &mut m,
        b_oim,
        Op::DefineFunc {
            body: obj_nested_cb,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(&mut m, b_oim, Op::Return { value: None }, false);

    let (obj_to_json, b_otj) = add_fn(&mut m, "objToJson", FunctionKind::Function, 3);
    let _ = push_op(&mut m, b_otj, Op::Return { value: None }, false);

    let (obj_static_m, b_osm) = add_fn(&mut m, "objStatic", FunctionKind::Function, 3);
    let _ = push_op(&mut m, b_osm, Op::Return { value: None }, false);

    // 3. Decoy class with `"toJSON"` only in VALUE position of `ArrayLiteral`.
    let (decoy_ctor, b_dc) = add_fn(&mut m, "DecoyCtor", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_dc, Op::Return { value: None }, false);

    // Build `func_main_0`.
    let (f_main, b_main) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(erek_ir::module::ModuleRecord {
        name: rec_sym,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: erek_ir::module::ModuleRecordKind::Esm(erek_ir::module::EsModule::default()),
    });

    let intern_str = |m: &mut Module, s: &str| -> ConstId {
        let sym = m.sym.intern(s);
        m.consts.intern(Const::String(sym))
    };

    // Sendable buffer: 3 non-static methods (`onSendableMsg`, `toJSON`, `unlistedSendable`) +
    // 1 static method (`sendableStatic`) with `nonStaticNum = 3`, `member_attrs = []`,
    // and a trailing sendable field-layout `ArrayLiteral`!
    let k_send_msg = intern_str(&mut m, "onSendableMsg");
    let v_send_msg = m.consts.push(Const::method_ref(send_inst_m));
    let c_aff = m.consts.push(Const::MethodAffiliate(1));
    let k_to_json = intern_str(&mut m, "toJSON");
    let v_send_tj = m.consts.push(Const::method_ref(send_to_json));
    let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
    let k_unlisted = intern_str(&mut m, "unlistedSendable");
    let v_unlisted = m.consts.push(Const::method_ref(send_unlisted));
    let k_send_stat = intern_str(&mut m, "sendableStatic");
    let v_send_stat = m.consts.push(Const::method_ref(send_static_m));
    let c_non_static_3 = m.consts.push(Const::Int32(3));
    let field_layout_arr = m.consts.push_array(Vec::new());
    let send_members = m.consts.push_array(vec![
        k_send_msg,
        v_send_msg,
        c_aff,
        k_to_json,
        v_send_tj,
        c_aff0,
        k_unlisted,
        v_unlisted,
        c_aff,
        k_send_stat,
        v_send_stat,
        c_aff0,
        c_non_static_3,
        field_layout_arr,
    ]);
    let (send_cls_iid, v_send_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineSendableClass(Box::new(DefineClassData {
            ctor: send_ctor,
            heritage: None,
            members: send_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (send_new_iid, v_send_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_send_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );

    // ObjectLiteral class buffer with a 40-hop nested `ArrayLiteral`/`ObjectLiteral` data member
    // carrying `Const::AccessorPlaceholder`.
    let k_state = intern_str(&mut m, "stateVal");
    let v_og = m.consts.push(Const::MethodRef {
        func: obj_getter,
        kind: LitMethodKind::Getter,
    });
    let v_os = m.consts.push(Const::MethodRef {
        func: obj_setter,
        kind: LitMethodKind::Setter,
    });
    let k_obj_msg = intern_str(&mut m, "onObjectMsg");
    let v_obj_msg = m.consts.push(Const::method_ref(obj_inst_m));
    let v_obj_tj = m.consts.push(Const::method_ref(obj_to_json));
    let k_obj_stat = intern_str(&mut m, "objStatic");
    let v_obj_stat = m.consts.push(Const::method_ref(obj_static_m));
    let k_nested_meta = intern_str(&mut m, "nestedMeta");
    let c_acc_ph = m.consts.push(Const::AccessorPlaceholder);
    let v_nested_40 = wrap_nested_composites(&mut m, k_nested_meta, c_acc_ph, 40);
    let obj_members = m.consts.push(Const::ObjectLiteral(vec![
        ObjectEntry {
            key: k_state,
            value: v_og,
        },
        ObjectEntry {
            key: k_state,
            value: v_os,
        },
        ObjectEntry {
            key: k_obj_msg,
            value: v_obj_msg,
        },
        ObjectEntry {
            key: k_to_json,
            value: v_obj_tj,
        },
        ObjectEntry {
            key: k_obj_stat,
            value: v_obj_stat,
        },
        ObjectEntry {
            key: k_nested_meta,
            value: v_nested_40,
        },
    ]));
    let (obj_cls_iid, v_obj_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: obj_ctor,
            heritage: None,
            members: obj_members,
            member_attrs: vec![
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                },
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Setter,
                },
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                },
            ],
            count: 0,
        })),
        true,
    );
    let (_, v_obj_cls_mov) = push_op(&mut m, b_main, Op::Mov { src: v_obj_cls }, true);
    let (obj_new_iid, v_obj_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_obj_cls_mov,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );

    // Decoy buffer: `"label" -> "toJSON"` in VALUE position!
    let k_label = intern_str(&mut m, "label");
    let c_non_static_1 = m.consts.push(Const::Int32(1));
    let decoy_arr = m
        .consts
        .push_array(vec![k_label, k_to_json, c_non_static_1]);
    let (_, v_decoy_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: decoy_ctor,
            heritage: None,
            members: decoy_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (decoy_new_iid, v_decoy_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_decoy_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );

    // Allowed method list `["onSendableMsg", "onObjectMsg"]` for proxy bridge seed discovery.
    let list_arr = m.consts.push_array(vec![k_send_msg, k_obj_msg]);
    let (_, v_method_list) = push_op(
        &mut m,
        b_main,
        Op::AllocArray {
            shape: Some(list_arr),
        },
        true,
    );
    let (ret_iid, _) = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "fixture must pass verify_module: {vrep:?}");

    // Check 1: `collect_class_static_method_sites`
    let mut static_sites = std::collections::HashMap::new();
    collect_class_static_method_sites(
        &m,
        &m.inst(send_cls_iid).unwrap().op,
        send_cls_iid,
        &mut static_sites,
    );
    collect_class_static_method_sites(
        &m,
        &m.inst(obj_cls_iid).unwrap().op,
        obj_cls_iid,
        &mut static_sites,
    );
    assert_eq!(
        static_sites.get(&send_static_m).map(Vec::as_slice),
        Some(&[send_cls_iid][..]),
        "DefineSendableClass trailing layout + nonStaticNum fallback must discover static method"
    );
    assert!(
        !static_sites.contains_key(&send_inst_m) && !static_sites.contains_key(&send_to_json),
        "non-static sendable methods must not be classified as static"
    );
    assert_eq!(
        static_sites.get(&obj_static_m).map(Vec::as_slice),
        Some(&[obj_cls_iid][..]),
        "ObjectLiteral class must discover static method"
    );
    assert!(!static_sites.contains_key(&obj_inst_m));

    // Check 2: `ensure_to_json_hazard_sites` / `is_non_escaping_json_stringify`
    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let reg = SummaryRegistry::with_builtins();
    let cfg_prob = TaintConfig::default();
    let prob = TaintProblem::new_with_links(
        &m,
        links.clone(),
        &cg,
        Oracle::Rung0(Rung0AliasOracle::new(&m)),
        &reg,
        &cfg_prob,
    );
    assert!(
        !prob.is_non_escaping_json_stringify(&[v_send_inst], Some(send_new_iid)),
        "DefineSendableClass `toJSON` must be flagged as a toJSON hazard"
    );
    assert!(
        !prob.is_non_escaping_json_stringify(&[v_obj_inst], Some(obj_new_iid)),
        "ObjectLiteral `toJSON` must be flagged as a toJSON hazard"
    );
    assert!(
        prob.is_non_escaping_json_stringify(&[v_decoy_inst], Some(decoy_new_iid)),
        "`\"toJSON\"` in ArrayLiteral VALUE position must NOT be falsely flagged as a toJSON hazard"
    );

    // Check 3: `collect_proxy_bridge_seeds` (`liveness.rs`)
    let prop_idx = build_proxy_bridge_prop_index(&m);
    let oracle = Oracle::Rung0(Rung0AliasOracle::new(&m));
    let mut seeds = Vec::new();
    collect_proxy_bridge_seeds(
        &m,
        &oracle,
        &prop_idx,
        v_send_inst,
        Some(v_method_list),
        ret_iid,
        &mut seeds,
    );
    collect_proxy_bridge_seeds(
        &m,
        &oracle,
        &prop_idx,
        v_obj_inst,
        Some(v_method_list),
        ret_iid,
        &mut seeds,
    );
    assert_eq!(
        seeds,
        vec![
            (send_inst_m, vec![p_send_msg]),
            (obj_inst_m, vec![p_obj_msg]),
        ],
        "proxy bridge seed discovery must handle Sendable & Mov-peeled ObjectLiteral classes while filtering unlisted methods"
    );

    // Check 4: `ReactiveTaintIndex::init_class_bridges` (`reactive.rs`)
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let mut rm = ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    rm.ctor_to_class_site.insert(obj_ctor, obj_cls_iid);
    crate::platform::test_support::populate_test_reactive_bridges(&m, &mut rm);
    let r_idx = ReactiveTaintIndex::from_reactive_model_bridges(&m, &rm);
    assert_eq!(
        r_idx.func_class_sites[send_inst_m.index()],
        Some(send_cls_iid)
    );
    assert_eq!(
        r_idx.func_class_sites[send_nested_cb.index()],
        Some(send_cls_iid),
        "nested closure inside DefineSendableClass method must inherit class site"
    );
    assert_eq!(
        r_idx.func_class_sites[obj_inst_m.index()],
        Some(obj_cls_iid)
    );
    assert_eq!(
        r_idx.func_class_sites[obj_nested_cb.index()],
        Some(obj_cls_iid),
        "nested closure inside ObjectLiteral class method must inherit class site"
    );
    let state_sym = m.sym.intern("stateVal");
    assert_eq!(
        r_idx.bridged_peers.get(&state_sym).map(Vec::as_slice),
        Some(&[s_backing][..])
    );
}
