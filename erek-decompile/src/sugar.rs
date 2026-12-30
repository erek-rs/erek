//! Public extension and syntax-sugar authoring surface for downstream platform
//! model crates (`#148`).
//!
//! Downstream model crates implement [`DecompileExtension`] and
//! [`SplitPathPolicy`] on top of the Stage-A/B/C AST types, literal/identifier
//! helpers, and [`Emitter`] methods re-exported here, without duplicating core
//! recovery, structuring, or pretty-printing logic.

pub use erek_ir::op::MemberAttrs;

pub use crate::consts::{
    ConstMethodRefCache, lit_of, render_mutf8_string, render_pool_string, render_string,
    render_sym_string, sym_str,
};
pub use crate::decorators::{
    ClassDecoratorPlan, ClassDecorators, DecoratedMemberKey, extract_ts_decorators,
};
pub use crate::emit::{
    DecompileExtension, DecompileStats, EmitOptions, EmittedParamsRet, Emitter, FoldStats,
    PreparedDecompile, PreparedFunc, StructStats, TopLevelSugarEmit, escaped_temps, lex_decls,
    stmt_exprs,
};
pub use crate::expr::{
    ArrayElem, ClassMember, Expr, IterOp, Lit, LogicalOp, NodeStatus, ObjEntry, ObjKey,
    OptionalStep,
};
pub use crate::folds::{
    expr_children, expr_children_mut, fold, leaf_exprs, push_expr_children, push_expr_children_rev,
};
pub use crate::legalize::{Legalizer, is_ident_name, is_legal_ident, sanitize, sanitize_cow};
pub use crate::names::{DecompileIndex, RecordModuleEnv};
pub use crate::recover::{RecoveredFunc, Stmt, effective_kind};
pub use crate::split::{
    PlannedSplitFile, RecordPathMap, SplitPathPolicy, normalize_record_path,
    normalize_record_path_with_policy, strip_known_ext,
};
pub use crate::static_folds::{
    format_static_class_ty, format_static_descriptor, format_static_scalar_ty, format_static_ty,
    is_static_async_func, is_static_global_class, sanitize_static_field_name,
};
pub use crate::structure::{CatchClause, Leaf, SNode, SwitchCase};
