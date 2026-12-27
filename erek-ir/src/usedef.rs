//! Per-function ([`UseDefChains`]) and whole-module CSR ([`ModuleUses`])
//! reverse use-def indices in deterministic program order (`N20`).
//!
//! Definitions are already `O(1)` in the IR ([`crate::Value::def`]); what an
//! analysis or optimization pass repeatedly needs is the reverse consumer map:
//!
//! - [`UseDefChains`] builds per-function non-phi and incoming-edge
//!   [`Op::Phi`] consumer lists for single-function passes.
//! - [`ModuleUses`] builds a single linear-time (`O(|Module|)`), flat CSR
//!   whole-module consumer, block/instruction owner, and cycle-safe
//!   [`Op::Mov`]-root index with zero per-value [`Vec`] heap allocations for
//!   interprocedural dataflow, call-graph, and taint solvers.

use crate::collections::{BitSet, DetHashMap};
use crate::function::{Edge, ValueDef};
use crate::id::{BlockId, FuncId, InstId, ValueId};
use crate::module::Module;
use crate::op::{Arity, Op};

/// Per-function use-def chains.
#[derive(Clone, Debug)]
pub struct UseDefChains {
    /// The function these chains describe.
    pub func: FuncId,
    /// Value → using instructions, in deterministic program order
    /// (function block order, instruction order, operand order).
    uses: DetHashMap<ValueId, Vec<InstId>>,
    /// Value → phi instructions using it with the incoming edge each use
    /// arrives on (phi uses are edge uses on incoming predecessor edges).
    phi_uses: DetHashMap<ValueId, Vec<(InstId, Edge)>>,
}

impl UseDefChains {
    /// Build the chains of `func` (empty for an unknown/bodyless one).
    #[must_use]
    pub fn build(module: &Module, func: FuncId) -> Self {
        let mut chains = UseDefChains {
            func,
            uses: DetHashMap::default(),
            phi_uses: DetHashMap::default(),
        };
        let Some(f) = module.func(func) else {
            return chains;
        };
        for &b in &f.blocks {
            let Some(block) = module.block(b) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::Phi { entries } = &inst.op {
                    for entry in entries {
                        chains
                            .phi_uses
                            .entry(entry.value)
                            .or_default()
                            .push((iid, entry.edge));
                    }
                    // Phi entries also appear in `for_each_operand`; skip the
                    // plain use list for phis so each use is reported once
                    // (with its edge, which is the semantically meaningful
                    // form).
                    continue;
                }
                inst.op.for_each_operand(|v| {
                    chains.uses.entry(v).or_default().push(iid);
                });
            }
        }
        chains
    }

    /// The definition of `value` (straight from the IR arena).
    #[must_use]
    pub fn def_of(module: &Module, value: ValueId) -> Option<ValueDef> {
        module.value(value).map(|v| v.def)
    }

    /// The instructions using `value` (phi uses excluded — see
    /// [`UseDefChains::phi_users`]; phis are edge uses and are reported
    /// with their incoming edge instead).
    #[must_use]
    pub fn users_of(&self, value: ValueId) -> &[InstId] {
        self.uses.get(&value).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Alias for [`Self::users_of`]: non-phi instructions directly using `val`.
    #[must_use]
    #[inline]
    pub fn uses_of(&self, val: ValueId) -> &[InstId] {
        self.users_of(val)
    }

    /// The phi uses of `value`: `(phi instruction, incoming edge)` pairs.
    #[must_use]
    pub fn phi_users(&self, value: ValueId) -> &[(InstId, Edge)] {
        self.phi_uses.get(&value).map(Vec::as_slice).unwrap_or(&[])
    }

    /// All instructions using `value` (plain + phi), phi entries last in
    /// `(inst)` form. Convenience for clients that do not care about the
    /// edge provenance.
    #[must_use]
    pub fn all_users(&self, value: ValueId) -> Vec<InstId> {
        let mut all = self.users_of(value).to_vec();
        all.extend(self.phi_users(value).iter().map(|(i, _)| *i));
        all
    }

    /// Total number of operand uses of `val` across both non-phi instructions
    /// and [`Op::Phi`] incoming edges (`O(1)`, zero allocation).
    #[must_use]
    #[inline]
    pub fn use_count(&self, val: ValueId) -> usize {
        self.users_of(val).len() + self.phi_users(val).len()
    }

    /// Return `true` iff `val` has at least one plain or phi operand use.
    #[must_use]
    #[inline]
    pub fn has_uses(&self, val: ValueId) -> bool {
        self.use_count(val) > 0
    }

    /// All values used by `inst` (the op's operand list).
    #[must_use]
    pub fn used_by(module: &Module, inst: InstId) -> Vec<ValueId> {
        let Some(i) = module.inst(inst) else {
            return Vec::new();
        };
        let mut out = match i.op.arity() {
            Arity::Exact(n) => Vec::with_capacity(n),
            Arity::Variadic => Vec::new(),
        };
        i.op.for_each_operand(|v| out.push(v));
        out
    }
}

/// Sentinel stored in [`ModuleUses`] owner tables for orphan or unattached IDs.
const NO_OWNER: u32 = u32::MAX;

/// Incoming-edge-qualified [`Op::Phi`] operand use in [`ModuleUses`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhiEdgeUse {
    /// The [`Op::Phi`] instruction consuming the value.
    pub inst: InstId,
    /// The incoming CFG predecessor edge carrying the value.
    pub edge: Edge,
}

/// Whole-module compact CSR reverse use-def, entity-ownership, and
/// [`Op::Mov`]-root index (`N20`).
///
/// Built in two linear passes over live blocks and instructions in
/// `(FuncId ascending, fd.blocks order, block.insts order, operand order)`
/// without per-value [`Vec`] allocations, skipping orphan blocks or
/// instructions not attached to any [`crate::FunctionData::blocks`].
#[derive(Clone, Debug)]
pub struct ModuleUses {
    inst_owners: Vec<u32>,
    block_owners: Vec<u32>,
    mov_roots: Vec<ValueId>,
    non_phi_offs: Vec<u32>,
    non_phi_data: Vec<InstId>,
    phi_offs: Vec<u32>,
    phi_data: Vec<PhiEdgeUse>,
    all_offs: Vec<u32>,
    all_data: Vec<InstId>,
}

#[inline]
fn step_mov(module: &Module, val: ValueId) -> Option<ValueId> {
    let ValueDef::Inst(iid) = module.value(val)?.def else {
        return None;
    };
    match &module.inst(iid)?.op {
        Op::Mov { src } => Some(*src),
        _ => None,
    }
}

fn compute_mov_roots(module: &Module) -> Vec<ValueId> {
    let n = module.values.len();
    let mut roots: Vec<ValueId> = (0..n).map(|i| ValueId::new(i as u32)).collect();
    // 0 = unvisited, 1 = on active path, 2 = resolved
    let mut state = vec![0u8; n];
    let mut path: Vec<usize> = Vec::new();

    for start in 0..n {
        if state[start] != 0 {
            continue;
        }
        let mut cur = start;
        let root = loop {
            state[cur] = 1;
            path.push(cur);
            let Some(src) = step_mov(module, ValueId::new(cur as u32)) else {
                break ValueId::new(cur as u32);
            };
            let si = src.index();
            if si >= n {
                // Out-of-arena `Mov` source: peel stops at `src`.
                break src;
            }
            match state[si] {
                0 => {
                    cur = si;
                }
                1 => {
                    // Malformed cyclic `Op::Mov` chain: stop deterministically at
                    // the canonical minimum `ValueId` on the cycle (`N20`).
                    let mut min_idx = si;
                    for &p in path.iter().rev() {
                        if p < min_idx {
                            min_idx = p;
                        }
                        if p == si {
                            break;
                        }
                    }
                    break ValueId::new(min_idx as u32);
                }
                _ => {
                    break roots[si];
                }
            }
        };
        for &idx in &path {
            roots[idx] = root;
            state[idx] = 2;
        }
        path.clear();
    }
    roots
}

#[inline]
fn csr_prefix_sum(offs: &mut [u32]) -> usize {
    for i in 1..offs.len() {
        offs[i] = offs[i].saturating_add(offs[i - 1]);
    }
    offs.last().copied().unwrap_or(0) as usize
}

#[inline]
fn csr_restore_offsets(offs: &mut [u32], num_values: usize) {
    if num_values > 0 {
        offs.copy_within(0..num_values, 1);
        offs[0] = 0;
    }
}

#[inline]
fn csr_slice<'a, T>(offs: &'a [u32], data: &'a [T], val: ValueId) -> &'a [T] {
    let idx = val.index();
    let Some(&start) = offs.get(idx) else {
        return &[];
    };
    let Some(&end) = offs.get(idx + 1) else {
        return &[];
    };
    data.get(start as usize..end as usize).unwrap_or(&[])
}

#[inline]
fn vec_cap_bytes<T>(v: &Vec<T>) -> u64 {
    (v.capacity() as u64).saturating_mul(core::mem::size_of::<T>() as u64)
}

impl ModuleUses {
    /// Build the whole-module CSR use-def, ownership, and [`Op::Mov`]-root
    /// index over `module` in deterministic `(FuncId, fd.blocks, block.insts,
    /// operand)` program order (`N20`).
    #[must_use]
    pub fn build(module: &Module) -> Self {
        let num_blocks = module.blocks.len();
        let num_insts = module.insts.len();
        let num_values = module.values.len();

        let mut inst_owners = vec![NO_OWNER; num_insts];
        let mut block_owners = vec![NO_OWNER; num_blocks];
        let mut non_phi_offs = vec![0u32; num_values + 1];
        let mut phi_offs = vec![0u32; num_values + 1];
        let mut all_offs = vec![0u32; num_values + 1];

        let mut inst_seen = BitSet::new(num_insts);
        let mut last_all_inst = vec![usize::MAX; num_values];

        // Pass 1: record live block/instruction owners and count CSR degrees.
        for (fi, fd) in module.functions.iter().enumerate() {
            let fi_u32 = u32::try_from(fi).unwrap_or(NO_OWNER);
            for &bid in &fd.blocks {
                let Some(block) = module.block(bid) else {
                    continue;
                };
                let bi = bid.index();
                if block_owners[bi] == NO_OWNER {
                    block_owners[bi] = fi_u32;
                }
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let ii = iid.index();
                    if inst_owners[ii] == NO_OWNER {
                        inst_owners[ii] = fi_u32;
                    }
                    let first_inst_visit = inst_seen.set(ii);
                    if let Op::Phi { entries } = &inst.op {
                        for entry in entries {
                            let vi = entry.value.index();
                            if vi < num_values {
                                phi_offs[vi + 1] = phi_offs[vi + 1].saturating_add(1);
                                if first_inst_visit && last_all_inst[vi] != ii {
                                    last_all_inst[vi] = ii;
                                    all_offs[vi + 1] = all_offs[vi + 1].saturating_add(1);
                                }
                            }
                        }
                    } else {
                        inst.op.for_each_operand(|v| {
                            let vi = v.index();
                            if vi < num_values {
                                non_phi_offs[vi + 1] = non_phi_offs[vi + 1].saturating_add(1);
                                if first_inst_visit && last_all_inst[vi] != ii {
                                    last_all_inst[vi] = ii;
                                    all_offs[vi + 1] = all_offs[vi + 1].saturating_add(1);
                                }
                            }
                        });
                    }
                }
            }
        }

        let total_non_phi = csr_prefix_sum(&mut non_phi_offs);
        let total_phi = csr_prefix_sum(&mut phi_offs);
        let total_all = csr_prefix_sum(&mut all_offs);

        let dummy_edge = Edge {
            from: BlockId::new(0),
            kind: crate::function::EdgeKind::Normal,
        };
        let mut non_phi_data = vec![InstId::new(0); total_non_phi];
        let mut phi_data = vec![
            PhiEdgeUse {
                inst: InstId::new(0),
                edge: dummy_edge,
            };
            total_phi
        ];
        let mut all_data = vec![InstId::new(0); total_all];

        // Pass 2: scatter user lists into flat CSR arrays using `*_offs[vi]` as write cursors.
        if total_non_phi > 0 || total_phi > 0 || total_all > 0 {
            inst_seen.clear_all();
            last_all_inst.fill(usize::MAX);

            for fd in &module.functions {
                for &bid in &fd.blocks {
                    let Some(block) = module.block(bid) else {
                        continue;
                    };
                    for &iid in &block.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        let ii = iid.index();
                        let first_inst_visit = inst_seen.set(ii);
                        if let Op::Phi { entries } = &inst.op {
                            for entry in entries {
                                let vi = entry.value.index();
                                if vi < num_values {
                                    let p_pos = phi_offs[vi] as usize;
                                    if let Some(slot) = phi_data.get_mut(p_pos) {
                                        *slot = PhiEdgeUse {
                                            inst: iid,
                                            edge: entry.edge,
                                        };
                                    }
                                    phi_offs[vi] = phi_offs[vi].saturating_add(1);
                                    if first_inst_visit && last_all_inst[vi] != ii {
                                        last_all_inst[vi] = ii;
                                        let a_pos = all_offs[vi] as usize;
                                        if let Some(slot) = all_data.get_mut(a_pos) {
                                            *slot = iid;
                                        }
                                        all_offs[vi] = all_offs[vi].saturating_add(1);
                                    }
                                }
                            }
                        } else {
                            inst.op.for_each_operand(|v| {
                                let vi = v.index();
                                if vi < num_values {
                                    let np_pos = non_phi_offs[vi] as usize;
                                    if let Some(slot) = non_phi_data.get_mut(np_pos) {
                                        *slot = iid;
                                    }
                                    non_phi_offs[vi] = non_phi_offs[vi].saturating_add(1);
                                    if first_inst_visit && last_all_inst[vi] != ii {
                                        last_all_inst[vi] = ii;
                                        let a_pos = all_offs[vi] as usize;
                                        if let Some(slot) = all_data.get_mut(a_pos) {
                                            *slot = iid;
                                        }
                                        all_offs[vi] = all_offs[vi].saturating_add(1);
                                    }
                                }
                            });
                        }
                    }
                }
            }

            csr_restore_offsets(&mut non_phi_offs, num_values);
            csr_restore_offsets(&mut phi_offs, num_values);
            csr_restore_offsets(&mut all_offs, num_values);
        }

        let mov_roots = compute_mov_roots(module);

        Self {
            inst_owners,
            block_owners,
            mov_roots,
            non_phi_offs,
            non_phi_data,
            phi_offs,
            phi_data,
            all_offs,
            all_data,
        }
    }

    /// Owning [`FuncId`] of `iid` (`None` if `iid` is unattached or out of bounds).
    #[must_use]
    #[inline]
    pub fn inst_owner(&self, iid: InstId) -> Option<FuncId> {
        let raw = *self.inst_owners.get(iid.index())?;
        (raw != NO_OWNER).then_some(FuncId::new(raw))
    }

    /// Owning [`FuncId`] of `bid` (`None` if `bid` is unattached or out of bounds).
    #[must_use]
    #[inline]
    pub fn block_owner(&self, bid: BlockId) -> Option<FuncId> {
        let raw = *self.block_owners.get(bid.index())?;
        (raw != NO_OWNER).then_some(FuncId::new(raw))
    }

    /// Precomputed root [`ValueId`] of `val` after iteratively peeling
    /// [`Op::Mov`] chains with cycle protection (returns `val` unchanged when
    /// `val` is out of bounds).
    #[must_use]
    #[inline]
    pub fn mov_root(&self, val: ValueId) -> ValueId {
        self.mov_roots.get(val.index()).copied().unwrap_or(val)
    }

    /// Non-[`Op::Phi`] instructions directly consuming `val` in deterministic
    /// program order (matching [`UseDefChains::users_of`] within `val`'s
    /// owning function).
    #[must_use]
    #[inline]
    pub fn non_phi_users(&self, val: ValueId) -> &[InstId] {
        csr_slice(&self.non_phi_offs, &self.non_phi_data, val)
    }

    /// Incoming-edge-qualified [`Op::Phi`] uses of `val` in deterministic
    /// program order (matching [`UseDefChains::phi_users`]).
    #[must_use]
    #[inline]
    pub fn phi_users(&self, val: ValueId) -> &[PhiEdgeUse] {
        csr_slice(&self.phi_offs, &self.phi_data, val)
    }

    /// Deduplicated instructions (both non-[`Op::Phi`] and [`Op::Phi`])
    /// consuming `val`, ordered by deterministic first appearance in program
    /// order (`O(1)` zero-allocation slice lookup for sparse worklist wakeup).
    #[must_use]
    #[inline]
    pub fn all_user_insts(&self, val: ValueId) -> &[InstId] {
        csr_slice(&self.all_offs, &self.all_data, val)
    }

    /// Approximate heap memory retained by this index in bytes (32/64-bit safe
    /// saturating arithmetic).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        vec_cap_bytes(&self.inst_owners)
            .saturating_add(vec_cap_bytes(&self.block_owners))
            .saturating_add(vec_cap_bytes(&self.mov_roots))
            .saturating_add(vec_cap_bytes(&self.non_phi_offs))
            .saturating_add(vec_cap_bytes(&self.non_phi_data))
            .saturating_add(vec_cap_bytes(&self.phi_offs))
            .saturating_add(vec_cap_bytes(&self.phi_data))
            .saturating_add(vec_cap_bytes(&self.all_offs))
            .saturating_add(vec_cap_bytes(&self.all_data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::Const;
    use crate::function::{Block, EdgeKind, FunctionData, Inst, Value};
    use crate::id::{BlockId, ClassId};
    use crate::module::{ClassData, FunctionKind};
    use crate::op::{BinOp, PhiInput};
    use crate::ty::Ty;

    fn mk_module() -> (Module, FuncId, BlockId) {
        let mut m = Module::new();
        let desc = m.sym.intern("LMain;");
        m.classes.push(ClassData::new(desc, desc));
        let f = FuncId::new(0);
        let b0 = BlockId::new(0);
        m.blocks.push(Block::default());
        let mut fd = FunctionData::new(ClassId::new(0), desc, FunctionKind::Function);
        fd.blocks.push(b0);
        m.functions.push(fd);
        m.classes[0].methods.push(f);
        (m, f, b0)
    }

    fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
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
    }

    fn emit_void(m: &mut Module, b: BlockId, op: Op) -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
        iid
    }

    #[test]
    fn uses_defs_phi_edges_and_counts() {
        let (mut m, f, entry) = mk_module();
        let p = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        m.functions[f.index()].params.push(p);

        let t = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f.index()].blocks.extend([t, join]);

        let a = emit_val(
            &mut m,
            entry,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: p,
                rhs: p,
            },
        );
        emit_void(
            &mut m,
            entry,
            Op::CondBranch {
                cond: a,
                true_dest: t,
                false_dest: join,
            },
        );
        let c1 = m.consts.intern(Const::Int32(1));
        let x = emit_val(&mut m, t, Op::LoadConst(c1));
        emit_void(&mut m, t, Op::Branch { dest: join });

        m.blocks[t.index()].preds.push(Edge {
            from: entry,
            kind: EdgeKind::Normal,
        });
        m.blocks[join.index()].preds.extend([
            Edge {
                from: entry,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: t,
                kind: EdgeKind::Normal,
            },
        ]);

        let phi = emit_val(
            &mut m,
            join,
            Op::Phi {
                entries: vec![PhiInput::normal(entry, a), PhiInput::normal(t, x)],
            },
        );
        let ret_iid = emit_void(&mut m, join, Op::Return { value: Some(phi) });

        let chains = UseDefChains::build(&m, f);
        assert_eq!(chains.users_of(p).len(), 2);
        assert_eq!(chains.uses_of(p).len(), 2);
        assert_eq!(chains.use_count(p), 2);
        assert!(chains.has_uses(p));
        assert_eq!(UseDefChains::def_of(&m, p), Some(ValueDef::Param(0)));

        assert_eq!(chains.users_of(x).len(), 0);
        assert_eq!(chains.phi_users(x).len(), 1);
        assert_eq!(chains.phi_users(x)[0].1.from, t);
        assert_eq!(chains.all_users(x).len(), 1);
        assert_eq!(chains.use_count(x), 1);
        assert!(chains.has_uses(x));

        assert_eq!(UseDefChains::used_by(&m, ret_iid), vec![phi]);
        assert!(!chains.has_uses(ValueId::new(999)));
    }

    #[test]
    fn module_uses_multi_func_dedup_mov_cycles_orphans_and_usedef_parity() {
        use crate::op::CallKind;

        let empty_module = Module::new();
        let empty_uses = ModuleUses::build(&empty_module);
        assert_eq!(empty_uses.inst_owner(InstId::new(0)), None);
        assert_eq!(empty_uses.block_owner(BlockId::new(0)), None);
        assert_eq!(empty_uses.mov_root(ValueId::new(42)), ValueId::new(42));
        assert!(empty_uses.non_phi_users(ValueId::new(0)).is_empty());
        assert!(empty_uses.phi_users(ValueId::new(0)).is_empty());
        assert!(empty_uses.all_user_insts(ValueId::new(0)).is_empty());

        let (mut m, f0, f0_b0) = mk_module();
        let p0 = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        m.functions[f0.index()].params.push(p0);

        let f0_b1 = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let f0_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f0.index()].blocks.extend([f0_b1, f0_join]);

        // Multi-operand same-value instruction (`p0 + p0`), followed by a 3-hop Mov chain.
        let sum_val = emit_val(
            &mut m,
            f0_b0,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: p0,
                rhs: p0,
            },
        );
        let sum_iid = match m.values[sum_val.index()].def {
            ValueDef::Inst(i) => i,
            _ => unreachable!(),
        };
        let mov1 = emit_val(&mut m, f0_b0, Op::Mov { src: p0 });
        let mov1_iid = match m.values[mov1.index()].def {
            ValueDef::Inst(i) => i,
            _ => unreachable!(),
        };
        let mov2 = emit_val(&mut m, f0_b0, Op::Mov { src: mov1 });
        let mov3 = emit_val(&mut m, f0_b0, Op::Mov { src: mov2 });
        let br0_iid = emit_void(
            &mut m,
            f0_b0,
            Op::CondBranch {
                cond: sum_val,
                true_dest: f0_b1,
                false_dest: f0_join,
            },
        );

        let call_val = emit_val(
            &mut m,
            f0_b1,
            Op::Call {
                callee: mov3,
                this: Some(p0),
                args: vec![p0, sum_val, p0],
                kind: CallKind::Dynamic,
            },
        );
        let call_iid = match m.values[call_val.index()].def {
            ValueDef::Inst(i) => i,
            _ => unreachable!(),
        };
        emit_void(&mut m, f0_b1, Op::Branch { dest: f0_join });

        m.blocks[f0_b1.index()].preds.push(Edge {
            from: f0_b0,
            kind: EdgeKind::Normal,
        });
        m.blocks[f0_join.index()].preds.extend([
            Edge {
                from: f0_b0,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: f0_b1,
                kind: EdgeKind::Normal,
            },
        ]);

        // Phi taking the SAME value `p0` across both incoming edges.
        let phi_p0 = emit_val(
            &mut m,
            f0_join,
            Op::Phi {
                entries: vec![PhiInput::normal(f0_b0, p0), PhiInput::normal(f0_b1, p0)],
            },
        );
        let phi_p0_iid = match m.values[phi_p0.index()].def {
            ValueDef::Inst(i) => i,
            _ => unreachable!(),
        };
        let post_phi_val = emit_val(
            &mut m,
            f0_join,
            Op::BinaryOp {
                op: BinOp::Sub,
                lhs: phi_p0,
                rhs: p0,
            },
        );
        let post_phi_iid = match m.values[post_phi_val.index()].def {
            ValueDef::Inst(i) => i,
            _ => unreachable!(),
        };
        emit_void(
            &mut m,
            f0_join,
            Op::Return {
                value: Some(post_phi_val),
            },
        );

        // Second function `f1` with normal uses + degenerate Mov self-loop and 2-cycle.
        let f1_name = m.sym.intern("f1");
        let f1 = FuncId::new(m.functions.len() as u32);
        let f1_b0 = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let mut fd1 = FunctionData::new(ClassId::new(0), f1_name, FunctionKind::Function);
        fd1.blocks.push(f1_b0);
        let f1_p0 = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        fd1.params.push(f1_p0);
        m.functions.push(fd1);
        m.classes[0].methods.push(f1);

        // Degenerate Mov self-loop: `self_mov = Mov(self_mov)`
        let self_mov_iid = InstId::new(m.insts.len() as u32);
        let self_mov_val = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(self_mov_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::Mov { src: self_mov_val },
            result: Some(self_mov_val),
            block: f1_b0,
            loc: None,
        });
        m.blocks[f1_b0.index()].insts.push(self_mov_iid);

        // Degenerate 2-node Mov cycle (`cyc_a <-> cyc_b`) with tail `cyc_tail -> cyc_b`.
        let cyc_a_iid = InstId::new(m.insts.len() as u32);
        let cyc_a_val = ValueId::new(m.values.len() as u32);
        let cyc_b_iid = InstId::new(counter_add(m.insts.len() as u32, 1));
        let cyc_b_val = ValueId::new(counter_add(m.values.len() as u32, 1));
        m.values.push(Value {
            def: ValueDef::Inst(cyc_a_iid),
            ty: Ty::Any,
        });
        m.values.push(Value {
            def: ValueDef::Inst(cyc_b_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::Mov { src: cyc_b_val },
            result: Some(cyc_a_val),
            block: f1_b0,
            loc: None,
        });
        m.insts.push(Inst {
            op: Op::Mov { src: cyc_a_val },
            result: Some(cyc_b_val),
            block: f1_b0,
            loc: None,
        });
        m.blocks[f1_b0.index()].insts.extend([cyc_a_iid, cyc_b_iid]);
        let cyc_tail = emit_val(&mut m, f1_b0, Op::Mov { src: cyc_b_val });
        let f1_ret_iid = emit_void(&mut m, f1_b0, Op::Return { value: Some(f1_p0) });

        // Orphan block and orphan instruction not attached to any `fd.blocks`.
        let orphan_block = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let orphan_iid = emit_void(&mut m, orphan_block, Op::Return { value: Some(p0) });

        let mu = ModuleUses::build(&m);
        assert!(mu.approx_heap_bytes() > 0);

        // Ownership queries (live vs orphan vs out-of-bounds).
        assert_eq!(mu.block_owner(f0_b0), Some(f0));
        assert_eq!(mu.block_owner(f0_b1), Some(f0));
        assert_eq!(mu.block_owner(f0_join), Some(f0));
        assert_eq!(mu.block_owner(f1_b0), Some(f1));
        assert_eq!(mu.block_owner(orphan_block), None);
        assert_eq!(mu.block_owner(BlockId::new(u32::MAX)), None);

        assert_eq!(mu.inst_owner(sum_iid), Some(f0));
        assert_eq!(mu.inst_owner(br0_iid), Some(f0));
        assert_eq!(mu.inst_owner(phi_p0_iid), Some(f0));
        assert_eq!(mu.inst_owner(f1_ret_iid), Some(f1));
        assert_eq!(mu.inst_owner(orphan_iid), None);
        assert_eq!(mu.inst_owner(InstId::new(u32::MAX)), None);

        // Mov-chain peeling, self-loop, 2-cycle with tail, and out-of-bounds ValueId.
        assert_eq!(mu.mov_root(p0), p0);
        assert_eq!(mu.mov_root(mov1), p0);
        assert_eq!(mu.mov_root(mov2), p0);
        assert_eq!(mu.mov_root(mov3), p0);
        assert_eq!(mu.mov_root(self_mov_val), self_mov_val);
        assert_eq!(mu.mov_root(cyc_a_val), cyc_a_val);
        assert_eq!(mu.mov_root(cyc_b_val), cyc_a_val);
        assert_eq!(mu.mov_root(cyc_tail), cyc_a_val);
        assert_eq!(mu.mov_root(ValueId::new(u32::MAX)), ValueId::new(u32::MAX));

        // Deduplicated `all_user_insts(p0)` preserves program order across blocks & phis,
        // deduplicating multi-operand uses (`sum_iid`, `call_iid`) and multi-edge phi (`phi_p0_iid`),
        // and excluding `orphan_iid`!
        assert_eq!(
            mu.non_phi_users(p0),
            &[
                sum_iid,
                sum_iid,
                mov1_iid,
                call_iid,
                call_iid,
                call_iid,
                post_phi_iid
            ]
        );
        assert_eq!(
            mu.phi_users(p0),
            &[
                PhiEdgeUse {
                    inst: phi_p0_iid,
                    edge: Edge {
                        from: f0_b0,
                        kind: EdgeKind::Normal,
                    },
                },
                PhiEdgeUse {
                    inst: phi_p0_iid,
                    edge: Edge {
                        from: f0_b1,
                        kind: EdgeKind::Normal,
                    },
                },
            ]
        );
        assert_eq!(
            mu.all_user_insts(p0),
            &[sum_iid, mov1_iid, call_iid, phi_p0_iid, post_phi_iid]
        );

        // Out-of-bounds ValueId CSR queries return empty slices without panicking.
        let oob_v = ValueId::new(u32::MAX);
        assert!(mu.non_phi_users(oob_v).is_empty());
        assert!(mu.phi_users(oob_v).is_empty());
        assert!(mu.all_user_insts(oob_v).is_empty());

        // Exact parity with per-function `UseDefChains` across all live values of `f0` and `f1`.
        let c0 = UseDefChains::build(&m, f0);
        for &v in &[
            p0,
            sum_val,
            mov1,
            mov2,
            mov3,
            call_val,
            phi_p0,
            post_phi_val,
        ] {
            assert_eq!(mu.non_phi_users(v), c0.users_of(v));
            let expected_phis: Vec<PhiEdgeUse> = c0
                .phi_users(v)
                .iter()
                .map(|&(inst, edge)| PhiEdgeUse { inst, edge })
                .collect();
            assert_eq!(mu.phi_users(v), expected_phis.as_slice());
            assert_eq!(mu.mov_root(v), crate::peel_movs(&m, v));
        }
        let c1 = UseDefChains::build(&m, f1);
        for &v in &[f1_p0, self_mov_val, cyc_a_val, cyc_b_val, cyc_tail] {
            assert_eq!(mu.non_phi_users(v), c1.users_of(v));
            let expected_phis: Vec<PhiEdgeUse> = c1
                .phi_users(v)
                .iter()
                .map(|&(inst, edge)| PhiEdgeUse { inst, edge })
                .collect();
            assert_eq!(mu.phi_users(v), expected_phis.as_slice());
            assert_eq!(mu.mov_root(v), crate::peel_movs(&m, v));
        }
    }

    fn counter_add(a: u32, b: u32) -> u32 {
        a + b
    }
}
