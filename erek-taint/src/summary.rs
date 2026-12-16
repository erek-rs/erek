//! Builtin and library summary registry.
//!
//! One flat record per builtin, keyed by `(Sym, Arity)`. The registry
//! owns its interner, so keys are module-independent and one registry
//! can serve many modules; lookups match registered names by `&str`
//! without interning misses.
//!
//! ## What a summary can express
//!
//! - `flows`: `(from, to)` pairs over `{Param(i), AnyParamFrom(start), Base,
//!   Return, Field(path), ReturnField(path)}`. Leftover source fields below a
//!   matched prefix append to the sink path.
//! - `clears`: endpoints whose taint is killed (a cleared taint does not
//!   survive the call-to-return edge).
//! - `is_alias` on a flow: the reference itself is stored, not just the
//!   data (mutators like `push` / `Object.assign`). At rung 0 the alias
//!   trigger is a no-op (`Rung0AliasOracle::aliases_of_store` injects
//!   nothing — aliasing is resolved at the fact key); the flag is
//!   recorded for refined alias rungs and documentation.
//! - `callback`: the callback-gap specification ("invokes `param(i)`
//!   with elements of the base", `forEach`/`map`/…). Two channels:
//!   1. the mini-gap tag — the callback value is tagged with an
//!      `[AnyIndex]` field chain on the call-to-return edge; if user
//!      code calls that value directly (resolvable by the call graph),
//!      the tag maps onto the callback's first formal parameter;
//!   2. the full gap propagator — when the callback value resolves to
//!      user bodies (closure alloc / direct callee / points-to), the
//!      summary call site grows a synthetic call edge into each body
//!      ([`crate::gap`]): the gap's `enter` rules map matching taint
//!      onto the callback's formals, normal IFDS runs the body, and the
//!      callback's RETURN flows back onto the call result per
//!      `return_to_result` (map: the result array's `[AnyIndex]`
//!      elements; forEach: `None` — the result is undefined). An
//!      unresolved callback falls back to the tag alone (honest
//!      documented imprecision — the wrapper counters record it).
//! - `exclusive`: the summary is a COMPLETE model of the callee — the
//!   call edge into the callee body is killed, never merged. The gap
//!   edge into a resolved user CALLBACK body is NOT killed:
//!   exclusive-with-callback still enters the user callback. Default
//!   false.
//!
//! ## The fallback ladder
//!
//! 1. user-registered direct-name summary → apply on the call-to-return
//!    edge (exclusive also kills the call edge into the callee and
//!    field-bearing operand bypass taints);
//! 2. callee has a body → step into the body (normal IFDS; user code
//!    wins over preloaded builtin summaries);
//! 3. preloaded builtin direct-name summary → apply on the
//!    call-to-return edge;
//! 4. no summary, no body, receiver types to a prototype family
//!    (`crate::prototype`) → apply the `Family.prototype.m` summary
//!    ADDITIVELY (prototype-path applications are never exclusive — a
//!    may-typed receiver must not kill);
//! 5. no summary, callee is native/external/unknown-but-named →
//!    conservative keep: the incoming taint passes through untouched
//!    (never sanitizes), plus the optional identity heuristic (`tainted
//!    base or param ⇒ tainted return`);
//! 6. no name resolvable at all → same conservative keep, counted
//!    separately.
//!
//! Miss counters are first-class ([`RegistryStats`]): the named-miss log
//! tracks unresolved builtin candidates for summary expansion.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use erek_analysis::dataflow::heap::{FieldChain, FieldKey};
use erek_ir::{Sym, SymbolTable};

use crate::platform::TaintPlatformModel;

/// A flow endpoint of a summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// Call argument `i` (0-based over `Op::Call::args`).
    Param(u16),
    /// Any call argument at index `>= start` (0-based over `Op::Call::args`),
    /// modeling variadic builtins without a fixed arity cap.
    AnyParamFrom(u16),
    /// The receiver: the call's explicit `this`, or the object of the
    /// property load that produced the callee value.
    Base,
    /// The call's result value.
    Return,
    /// A field path below the base object.
    Field(FieldChain),
    /// A field path below the call's RESULT value (sink-only — never a
    /// flow source): the filter shape, `base elements → result
    /// elements`, is `flow(Field([AnyIndex]), ReturnField([AnyIndex]))`.
    ReturnField(FieldChain),
}

impl Endpoint {
    /// Parse a textual summary endpoint specification (`"base"`, `"return"`,
    /// `"param:N"`, or `"any_param_from:N"`).
    ///
    /// Returns a descriptive error message when `text` does not match a known
    /// endpoint syntax or its parameter index is not a valid `u16`.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "base" => Ok(Self::Base),
            "return" => Ok(Self::Return),
            _ => {
                if let Some(rest) = text.strip_prefix("param:") {
                    if rest.is_empty() {
                        return Err(format!(
                            "invalid summary endpoint '{text}': missing parameter index after 'param:'"
                        ));
                    }
                    let idx = rest.parse::<u16>().map_err(|_| {
                        format!(
                            "invalid summary endpoint '{text}': expected u16 parameter index after 'param:'"
                        )
                    })?;
                    Ok(Self::Param(idx))
                } else if let Some(rest) = text.strip_prefix("any_param_from:") {
                    if rest.is_empty() {
                        return Err(format!(
                            "invalid summary endpoint '{text}': missing parameter index after 'any_param_from:'"
                        ));
                    }
                    let idx = rest.parse::<u16>().map_err(|_| {
                        format!(
                            "invalid summary endpoint '{text}': expected u16 parameter index after 'any_param_from:'"
                        )
                    })?;
                    Ok(Self::AnyParamFrom(idx))
                } else {
                    Err(format!(
                        "unknown summary endpoint '{text}': expected 'base', 'return', 'param:N', or 'any_param_from:N'"
                    ))
                }
            }
        }
    }

    /// Whether this endpoint can serve as the `from` (source) side of a
    /// [`Flow`] rule (`false` for [`Endpoint::Return`] and sink-only
    /// [`Endpoint::ReturnField`]).
    #[must_use]
    pub fn is_valid_flow_source(&self) -> bool {
        !matches!(self, Self::Return | Self::ReturnField(_))
    }
}

/// One gap-enter rule of a callback summary: taint matching `from` at
/// the summary call site enters the callback body on formal `formal`
/// (0-based over the callback's declared formals — the implicit frame
/// slots are skipped by the N66 binding).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GapEnter {
    /// The source endpoint at the summary call site (e.g.
    /// `Field([AnyIndex])` = the base's elements, `Base` = the whole
    /// receiver).
    pub from: Endpoint,
    /// The callback formal the taint enters on (0 = the element).
    pub formal: u16,
}

/// Callback-gap specification for a higher-order summary. The mini-gap tag
/// (the callback value's `[AnyIndex]` marker for DIRECT user calls of
/// the value) keys off `param` alone; `enter`/`return_to_result` drive
/// the full propagator ([`crate::gap`]) once the callback value
/// resolves to user bodies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallbackGap {
    /// Which call argument is the callback value.
    pub param: u16,
    /// Taint INTO the callback's formals (empty = mini-gap only unless
    /// `spawn_always` is set).
    pub enter: Vec<GapEnter>,
    /// Where the callback's RETURN flows at the summary call site:
    /// `Some(chain)` = onto the call result with `chain` prepended to
    /// the returned taint's fields (map: `[AnyIndex]` — the result
    /// array's elements); `None` = the callback return carries nothing
    /// (forEach: the result is undefined; filter: the predicate's
    /// boolean does not taint the result array).
    pub return_to_result: Option<FieldChain>,
    /// Spawn a synthetic gap call edge into resolved callback bodies even
    /// when `enter` is empty (e.g. declarative component render or event
    /// closures that read/write `Heap(this_site)` state).
    pub spawn_always: bool,
    /// Additional `(obj_param_index, prop_name)` object-property callbacks
    /// resolved at the call site and spawned alongside `param`.
    pub prop_callbacks: Vec<(u16, Box<str>)>,
}

/// One propagation rule of a summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flow {
    /// Source endpoint.
    pub from: Endpoint,
    /// Sink endpoint.
    pub to: Endpoint,
    /// Whether the reference itself is stored (mutators), not just the
    /// data — the alias-trigger marker for refined alias rungs.
    pub is_alias: bool,
}

/// Taint propagation model for one builtin or library callable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    /// Human-readable semantics note (also rendered in the report).
    pub doc: String,
    /// Propagation flows.
    pub flows: Vec<Flow>,
    /// Endpoints whose taint is killed.
    pub clears: Vec<Endpoint>,
    /// Complete model: kills the call edge into the callee body.
    pub exclusive: bool,
    /// Gap: `Some(_)` = the builtin invokes argument `param` with
    /// elements of the base (may-call user code). The mini-gap tag
    /// works off `param` alone; the full propagator consumes
    /// `enter` / `return_to_result` when the callback value resolves.
    pub callback: Option<CallbackGap>,
    /// Whether the callable returns a primitive scalar (string/number/boolean),
    /// never a user heap reference.
    pub returns_primitive: bool,
    /// Whether the callable has `JSON.stringify`-like serialization semantics
    /// (primitive string return, 1-arg non-escaping fast path when no `toJSON`
    /// hazard exists, and custom `replacer` hazard on `argc >= 2`).
    pub json_stringify_like: bool,
}

impl Summary {
    /// A builder starting point: doc + arity are set by registration.
    pub fn new(doc: &str) -> Self {
        Summary {
            doc: doc.to_owned(),
            flows: Vec::new(),
            clears: Vec::new(),
            exclusive: false,
            callback: None,
            returns_primitive: false,
            json_stringify_like: false,
        }
    }

    /// Add a flow.
    pub fn flow(mut self, from: Endpoint, to: Endpoint) -> Self {
        self.flows.push(Flow {
            from,
            to,
            is_alias: false,
        });
        self
    }

    /// Add an aliasing flow.
    pub fn alias_flow(mut self, from: Endpoint, to: Endpoint) -> Self {
        self.flows.push(Flow {
            from,
            to,
            is_alias: true,
        });
        self
    }

    /// Add a clear.
    pub fn clear(mut self, endpoint: Endpoint) -> Self {
        self.clears.push(endpoint);
        self
    }

    /// Mark exclusive.
    pub fn exclusive(mut self) -> Self {
        self.exclusive = true;
        self
    }

    /// Mark the callable as returning a primitive scalar (never a heap object).
    #[must_use]
    pub fn with_returns_primitive(mut self) -> Self {
        self.returns_primitive = true;
        self
    }

    /// Mark the callable as having `JSON.stringify`-like serialization semantics.
    #[must_use]
    pub fn with_json_stringify_like(mut self) -> Self {
        self.json_stringify_like = true;
        self
    }

    /// Mark the callback gap: the builtin invokes argument `param` with
    /// elements of the base. On its own this enables only the mini-gap
    /// tag; add [`Summary::gap_enter`] / [`Summary::gap_return`] rules
    /// for the full propagator.
    pub fn callback(mut self, param: u16) -> Self {
        self.callback = Some(CallbackGap {
            param,
            enter: Vec::new(),
            return_to_result: None,
            spawn_always: false,
            prop_callbacks: Vec::new(),
        });
        self
    }

    /// Spawn a gap call edge into resolved callback bodies at `param` even
    /// when no formal-parameter `enter` taint mapping is declared.
    pub fn spawn_callback(mut self, param: u16) -> Self {
        self.callback = Some(CallbackGap {
            param,
            enter: Vec::new(),
            return_to_result: None,
            spawn_always: true,
            prop_callbacks: Vec::new(),
        });
        self
    }

    /// Also resolve and spawn callbacks stored on `args[obj_param].<prop_name>`
    /// at the summary call site. No-op unless [`Summary::callback`] or
    /// [`Summary::spawn_callback`] was set first.
    #[must_use]
    pub fn gap_prop_callback(mut self, obj_param: u16, prop_name: &str) -> Self {
        if let Some(cb) = self.callback.as_mut() {
            cb.prop_callbacks.push((obj_param, prop_name.into()));
        }
        self
    }

    /// Add a gap-enter rule: taint matching `from` at the summary call
    /// site enters the callback body on formal `formal`. No-op unless
    /// [`Summary::callback`] or [`Summary::spawn_callback`] was set first.
    pub fn gap_enter(mut self, from: Endpoint, formal: u16) -> Self {
        if let Some(cb) = self.callback.as_mut() {
            cb.enter.push(GapEnter { from, formal });
        }
        self
    }

    /// Set the gap return channel: the callback's return flows onto the
    /// call result with `chain` prepended (map: `[AnyIndex]`). No-op unless
    /// [`Summary::callback`] or [`Summary::spawn_callback`] was set first.
    pub fn gap_return(mut self, chain: FieldChain) -> Self {
        if let Some(cb) = self.callback.as_mut() {
            cb.return_to_result = Some(chain);
        }
        self
    }
}

/// Argument-count matching policy for a [`SummaryRule`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArityMatch {
    /// Variadic rule matching any call-site argument count when no [`Self::Exact`]
    /// rule is registered at the same precedence tier.
    #[default]
    Any,
    /// Exact argument-count rule matching only call sites with `argc` explicit arguments.
    Exact(usize),
}

impl ArityMatch {
    /// Convert an `Option<usize>` arity key (`None` → [`Self::Any`],
    /// `Some(n)` → [`Self::Exact`]`(n)`).
    #[must_use]
    #[inline]
    pub const fn from_option(arity: Option<usize>) -> Self {
        match arity {
            None => Self::Any,
            Some(n) => Self::Exact(n),
        }
    }

    /// Convert to an `Option<usize>` arity key (`None` for [`Self::Any`],
    /// `Some(n)` for [`Self::Exact`]`(n)`).
    #[must_use]
    #[inline]
    pub const fn to_option(self) -> Option<usize> {
        match self {
            Self::Any => None,
            Self::Exact(n) => Some(n),
        }
    }

    /// Return `true` when this arity selector accepts `argc` explicit arguments.
    #[must_use]
    #[inline]
    pub const fn matches(self, argc: usize) -> bool {
        match self {
            Self::Any => true,
            Self::Exact(n) => n == argc,
        }
    }
}

/// Declarative summary registration record pairing a canonical callable name and
/// [`ArityMatch`] with its taint [`Summary`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryRule {
    /// Canonical callable or prototype-qualified name (e.g. `"Object.assign"`
    /// or `"Array.prototype.map"`).
    pub name: Cow<'static, str>,
    /// Argument-count selector (`Any` or `Exact(argc)`).
    pub arity: ArityMatch,
    /// Taint propagation, clear, and callback-gap specification.
    pub summary: Summary,
}

impl SummaryRule {
    /// Construct a [`SummaryRule`] with an explicit [`ArityMatch`].
    #[must_use]
    pub fn new(name: impl Into<Cow<'static, str>>, arity: ArityMatch, summary: Summary) -> Self {
        Self {
            name: name.into(),
            arity,
            summary,
        }
    }

    /// Construct a variadic ([`ArityMatch::Any`]) [`SummaryRule`].
    #[must_use]
    pub fn any(name: impl Into<Cow<'static, str>>, summary: Summary) -> Self {
        Self::new(name, ArityMatch::Any, summary)
    }

    /// Construct an exact-arity ([`ArityMatch::Exact`]) [`SummaryRule`].
    #[must_use]
    pub fn exact(name: impl Into<Cow<'static, str>>, argc: usize, summary: Summary) -> Self {
        Self::new(name, ArityMatch::Exact(argc), summary)
    }
}

/// Registry miss/hit counters.
#[derive(Clone, Debug, Default)]
pub struct RegistryStats {
    /// Summary lookups performed.
    pub lookups: usize,
    /// Negative-cache hits (name already known to have no summary).
    pub negative_cache_hits: usize,
    /// Call sites where a summary applied, per builtin name.
    pub hits: BTreeMap<Sym, usize>,
    /// Call sites with a resolvable name but no summary, per name —
    /// the "report missing" backlog. Counted by the problem
    /// ([`SummaryRegistry::record_miss`]) once per tried candidate
    /// name at sites where NO candidate (direct or
    /// prototype-qualified) produced a summary — a name that resolved
    /// through the prototype path is deliberately NOT logged as a
    /// direct-name miss (it is no longer backlog).
    pub misses_named: BTreeMap<Sym, usize>,
    /// Call sites stepped into (no summary, callee has a body).
    pub sites_body_step: usize,
    /// Call sites conservatively kept (no summary; external callee or
    /// unknown-but-named callee — the native/builtin fallback).
    pub sites_native_keep: usize,
    /// Call sites with no resolvable name at all (conservative keep).
    pub sites_unknown: usize,
}

/// The registry: `Map<(Sym, Arity), Summary>` + negative caching +
/// counters. Arity key: `Some(n)` = exact argument count, `None` =
/// variadic (matches any arity when no exact key exists).
pub struct SummaryRegistry {
    by_name: HashMap<String, Sym>,
    by_key: HashMap<(Sym, Option<usize>), Summary>,
    builtin_keys: HashSet<(Sym, Option<usize>)>,
    framework_keys: HashSet<(Sym, Option<usize>)>,
    callback_leaves: HashSet<String>,
    platform: Option<Arc<dyn TaintPlatformModel>>,
    syms: RefCell<SymbolTable>,
    /// Unregistered candidate names already known to miss across all arities (zero-interning cache).
    neg_names: RefCell<HashSet<Box<str>>>,
    /// Platform-served names that missed at specific argument counts without interning `Sym`.
    neg_platform_arity: RefCell<HashMap<Box<str>, Vec<usize>>>,
    /// Registered `(sym, argc)` pairs known to miss across all three summary tiers.
    neg_arity: RefCell<HashSet<(Sym, usize)>>,
    stats: RefCell<RegistryStats>,
}

#[expect(
    clippy::new_without_default,
    reason = "callers construct new() or with_builtins() explicitly"
)]
impl SummaryRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        SummaryRegistry {
            by_name: HashMap::new(),
            by_key: HashMap::new(),
            builtin_keys: HashSet::new(),
            framework_keys: HashSet::new(),
            callback_leaves: HashSet::new(),
            platform: None,
            syms: RefCell::new(SymbolTable::new()),
            neg_names: RefCell::new(HashSet::new()),
            neg_platform_arity: RefCell::new(HashMap::new()),
            neg_arity: RefCell::new(HashSet::new()),
            stats: RefCell::new(RegistryStats::default()),
        }
    }

    /// A registry with no core ECMAScript builtins, attaching `platform` so its
    /// framework summaries (both eager [`TaintPlatformModel::framework_summaries`]
    /// and zero-allocation [`TaintPlatformModel::lookup_framework_summary`]) remain active.
    #[must_use]
    pub fn with_platform(platform: Option<Arc<dyn TaintPlatformModel>>) -> Self {
        let mut r = Self::new();
        if let Some(model) = platform.as_deref() {
            for rule in model.framework_summaries() {
                r.register_framework_rule(rule);
            }
        }
        r.platform = platform;
        r
    }

    /// The registry preloaded with standard ECMAScript and static-stdlib builtins.
    pub fn with_builtins() -> Self {
        let mut r = Self::new();
        for rule in builtin_summaries() {
            r.register_builtin_rule(rule);
        }
        r
    }

    /// The registry preloaded with standard ECMAScript builtins plus any
    /// framework summaries exposed by `platform` (both eager
    /// [`TaintPlatformModel::framework_summaries`] and zero-allocation
    /// [`TaintPlatformModel::lookup_framework_summary`]).
    #[must_use]
    pub fn with_builtins_and_platform(platform: Option<Arc<dyn TaintPlatformModel>>) -> Self {
        let mut r = Self::with_builtins();
        if let Some(model) = platform.as_deref() {
            for rule in model.framework_summaries() {
                r.register_framework_rule(rule);
            }
        }
        r.platform = platform;
        r
    }

    fn register_builtin_rule(&mut self, rule: SummaryRule) {
        let arity = rule.arity.to_option();
        self.register(&rule.name, arity, rule.summary);
        if let Some(&sym) = self.by_name.get(rule.name.as_ref()) {
            self.builtin_keys.insert((sym, arity));
        }
    }

    /// Register a framework/SDK [`SummaryRule`] supplied by a [`crate::platform::TaintPlatformModel`].
    ///
    /// Framework summaries take precedence over core ECMAScript builtins while yielding
    /// to concrete internal function bodies and user [`Self::register_rule`] / [`Self::register`] overrides.
    pub fn register_framework_rule(&mut self, rule: SummaryRule) {
        self.register_framework(&rule.name, rule.arity.to_option(), rule.summary);
    }

    /// Register a framework/SDK summary supplied by a [`crate::platform::TaintPlatformModel`].
    ///
    /// Framework summaries take precedence over core ECMAScript builtins while yielding
    /// to concrete internal function bodies and user [`Self::register`] overrides.
    pub fn register_framework(&mut self, name: &str, arity: Option<usize>, summary: Summary) {
        if let Some(&sym) = self.by_name.get(name) {
            let key = (sym, arity);
            if self.by_key.contains_key(&key) && self.is_user_key(&key) {
                return;
            }
        }
        self.register(name, arity, summary);
        if let Some(&sym) = self.by_name.get(name) {
            self.framework_keys.insert((sym, arity));
        }
    }

    /// Register a user [`SummaryRule`].
    ///
    /// User registrations override platform framework summaries and preloaded builtins
    /// at `(rule.name, rule.arity)` and therefore take precedence over resolved function
    /// bodies when `exclusive`.
    pub fn register_rule(&mut self, rule: SummaryRule) {
        self.register(&rule.name, rule.arity.to_option(), rule.summary);
    }

    /// Register a summary under `(name, arity)` (`None` = variadic).
    ///
    /// User registrations override platform framework summaries and preloaded builtins
    /// at `(name, arity)` and therefore take precedence over resolved function bodies
    /// when `exclusive`.
    pub fn register(&mut self, name: &str, arity: Option<usize>, summary: Summary) {
        if summary.callback.is_some() {
            self.callback_leaves.insert(name.to_owned());
            self.callback_leaves
                .insert(name.rsplit('.').next().unwrap_or(name).to_owned());
        }
        let sym = self.syms.borrow_mut().intern(name);
        self.by_name.insert(name.to_owned(), sym);
        self.neg_names.get_mut().remove(name);
        match arity {
            Some(argc) => {
                self.neg_arity.get_mut().remove(&(sym, argc));
                if let Some(arities) = self.neg_platform_arity.get_mut().get_mut(name) {
                    arities.retain(|&a| a != argc);
                }
            }
            None => {
                self.neg_arity.get_mut().retain(|&(s, _)| s != sym);
                self.neg_platform_arity.get_mut().remove(name);
            }
        }
        self.builtin_keys.remove(&(sym, arity));
        self.framework_keys.remove(&(sym, arity));
        self.by_key.insert((sym, arity), summary);
    }

    #[inline]
    fn is_user_key(&self, key: &(Sym, Option<usize>)) -> bool {
        !self.builtin_keys.contains(key) && !self.framework_keys.contains(key)
    }

    #[inline]
    fn lookup_user_by_sym(&self, sym: Sym, argc: usize) -> Option<&Summary> {
        let exact = (sym, Some(argc));
        if self.is_user_key(&exact)
            && let Some(s) = self.by_key.get(&exact)
        {
            return Some(s);
        }
        let var = (sym, None);
        if self.is_user_key(&var)
            && let Some(s) = self.by_key.get(&var)
        {
            return Some(s);
        }
        None
    }

    #[inline]
    fn lookup_framework_tier(&self, sym: Option<Sym>, name: &str, argc: usize) -> Option<&Summary> {
        if let Some(sym) = sym {
            let exact = (sym, Some(argc));
            if self.framework_keys.contains(&exact)
                && let Some(s) = self.by_key.get(&exact)
            {
                return Some(s);
            }
        }
        if let Some(s) = self
            .platform
            .as_deref()
            .and_then(|p| p.lookup_framework_summary(name, argc))
        {
            return Some(s);
        }
        if let Some(sym) = sym {
            let var = (sym, None);
            if self.framework_keys.contains(&var)
                && let Some(s) = self.by_key.get(&var)
            {
                return Some(s);
            }
        }
        None
    }

    #[inline]
    fn lookup_core_builtin_by_sym(&self, sym: Sym, argc: usize) -> Option<&Summary> {
        let exact = (sym, Some(argc));
        if self.builtin_keys.contains(&exact)
            && let Some(s) = self.by_key.get(&exact)
        {
            return Some(s);
        }
        let var = (sym, None);
        if self.builtin_keys.contains(&var)
            && let Some(s) = self.by_key.get(&var)
        {
            return Some(s);
        }
        None
    }

    /// Whether the summary matching `(name, argc)` comes from the platform framework
    /// tier ([`TaintPlatformModel::lookup_framework_summary`] / [`Self::register_framework`])
    /// or core ECMAScript builtins ([`Self::with_builtins`]) rather than a user
    /// [`Self::register`] override (counter-free).
    pub(crate) fn is_builtin_hit(&self, name: &str, argc: usize) -> bool {
        let sym = self.by_name.get(name).copied();
        if sym.and_then(|s| self.lookup_user_by_sym(s, argc)).is_some() {
            return false;
        }
        if self.lookup_framework_tier(sym, name, argc).is_some() {
            return true;
        }
        sym.and_then(|s| self.lookup_core_builtin_by_sym(s, argc))
            .is_some()
    }

    /// Whether any registered or platform-served callback-bearing summary matches
    /// `leaf` (either as a full name or as its final `.`-delimited segment).
    pub fn has_callback_leaf(&self, leaf: &str) -> bool {
        self.callback_leaves.contains(leaf)
            || self
                .platform
                .as_deref()
                .is_some_and(|p| p.has_framework_callback_leaf(leaf))
    }

    /// Look up `name` at argument count `argc` across the 3-tier hierarchy:
    /// 1. User-registered summaries (`(sym, Some(argc))` then `(sym, None)`)
    /// 2. Platform framework summaries (`lookup_framework_summary` / `register_framework`)
    /// 3. Core ECMAScript builtin summaries (`(sym, Some(argc))` then `(sym, None)`).
    ///
    /// Negative results are cached without interning unknown names (repeat lookups
    /// of the same name are `O(1)` and zero-allocation); MISS COUNTING is the
    /// caller's job ([`SummaryRegistry::record_miss`]) — only the problem knows
    /// whether some LATER candidate (direct or prototype-qualified) rescued the
    /// site, and a rescued name is not backlog.
    pub fn lookup(&self, name: &str, argc: usize) -> Option<&Summary> {
        self.stats.borrow_mut().lookups += 1;
        if let Some(&sym) = self.by_name.get(name) {
            if self.neg_arity.borrow().contains(&(sym, argc)) {
                self.stats.borrow_mut().negative_cache_hits += 1;
                return None;
            }
            if let Some(s) = self.lookup_user_by_sym(sym, argc) {
                return Some(s);
            }
            if let Some(s) = self.lookup_framework_tier(Some(sym), name, argc) {
                return Some(s);
            }
            if let Some(s) = self.lookup_core_builtin_by_sym(sym, argc) {
                return Some(s);
            }
            self.neg_arity.borrow_mut().insert((sym, argc));
            return None;
        }
        if self.neg_names.borrow().contains(name) {
            self.stats.borrow_mut().negative_cache_hits += 1;
            return None;
        }
        if self
            .neg_platform_arity
            .borrow()
            .get(name)
            .is_some_and(|arities| arities.contains(&argc))
        {
            self.stats.borrow_mut().negative_cache_hits += 1;
            return None;
        }
        if let Some(s) = self.lookup_framework_tier(None, name, argc) {
            return Some(s);
        }
        if self
            .platform
            .as_deref()
            .is_some_and(|p| p.has_any_framework_summary(name))
        {
            let mut map = self.neg_platform_arity.borrow_mut();
            if let Some(arities) = map.get_mut(name) {
                if !arities.contains(&argc) {
                    arities.push(argc);
                }
            } else {
                map.insert(name.into(), vec![argc]);
            }
            return None;
        }
        self.neg_names.borrow_mut().insert(name.into());
        None
    }

    /// A counter-free lookup (no stats, no symbol interning, no negative-cache
    /// mutation) — the eager gap scan ([`crate::gap`]) must not perturb the
    /// fallback-ladder counters, which classify only solver-processed sites.
    pub fn peek(&self, name: &str, argc: usize) -> Option<&Summary> {
        let sym = self.by_name.get(name).copied();
        if let Some(s) = sym.and_then(|s| self.lookup_user_by_sym(s, argc)) {
            return Some(s);
        }
        if let Some(s) = self.lookup_framework_tier(sym, name, argc) {
            return Some(s);
        }
        sym.and_then(|s| self.lookup_core_builtin_by_sym(s, argc))
    }

    /// Record a named miss (the backlog log) — called by the problem
    /// once per tried candidate name at sites where no summary
    /// applied.
    pub fn record_miss(&self, name: &str) {
        let sym = self.syms.borrow_mut().intern(name);
        *self.stats.borrow_mut().misses_named.entry(sym).or_insert(0) += 1;
    }

    /// Record a call site where `name`'s summary applied (hit counter).
    pub fn record_hit(&self, name: &str) {
        let sym = self.syms.borrow_mut().intern(name);
        *self.stats.borrow_mut().hits.entry(sym).or_insert(0) += 1;
    }

    /// Record a fallback-ladder step for a site with no summary.
    pub fn record_fallback(&self, step: FallbackStep) {
        let mut stats = self.stats.borrow_mut();
        match step {
            FallbackStep::BodyStep => stats.sites_body_step += 1,
            FallbackStep::NativeKeep => stats.sites_native_keep += 1,
            FallbackStep::Unknown => stats.sites_unknown += 1,
        }
    }

    /// The counters snapshot.
    pub fn stats(&self) -> RegistryStats {
        self.stats.borrow().clone()
    }

    /// Render a `Sym` from the counters back to its name.
    pub fn resolve(&self, sym: Sym) -> Option<String> {
        self.syms.borrow().resolve(sym).map(str::to_owned)
    }
}

/// The fallback-ladder rung taken at a summary-less call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackStep {
    /// The callee has a body: normal IFDS steps into it.
    BodyStep,
    /// External or unknown-but-named callee: conservative keep.
    NativeKeep,
    /// No name resolvable: conservative keep.
    Unknown,
}

/// The builtin summaries, seeded by corpus frequency of global-name
/// call sites across the 1,149 runtime-passed fixtures plus prototype,
/// higher-order callback, and `Promise` models.
///
/// Corpus evidence (5625 call sites, 5079 with a resolvable name):
/// `print` dominates at 3795; the rest of the head is user-defined test
/// globals (`foo` 117, `f` 90, `A` 69, `testXxx` 18×…), not builtins.
/// The genuine ECMAScript builtins exercised through global-name chains
/// are: `Object.is` 36, `RegExp` 36, `Number.isNaN` 18,
/// `Object.setPrototypeOf` 18, `Proxy` 18, `String.raw` 18, `Symbol` 18,
/// `Uint8Array` 18 (entries 1–9 below, corpus counts in their docs).
/// Prototype-method calls (`a.pop`, `s.charCodeAt`, `r.test`, `s.next`,
/// 18–54 each) resolve to USER-global-qualified names
/// (`TryGetGlobal("a").pop`) — the prototype-resolution path
/// (`crate::prototype`) types the receiver through points-to alloc
/// kinds / constant def chains / global-store provenance and re-keys
/// the lookup to the `X.prototype.m` entries at the bottom of this
/// list (matched ONLY through that path, never through direct name
/// resolution).
/// Entries 10–20 are canonical ECMAScript namespace builtins,
/// registered preemptively alongside miss-log-driven prototype and
/// global builtins (`String.prototype.replace`, `RegExp.prototype.test`,
/// `String.prototype.split`, `Array.prototype.join`, `parseInt`,
/// `Number.parseInt`, and `Promise` async propagation).
pub fn builtin_summaries() -> Vec<SummaryRule> {
    let mut rules = Vec::with_capacity(640);
    let mut out = BuiltinSummaryAcc(&mut rules);
    push_core_and_object_builtins(&mut out);
    push_collection_and_typed_array_builtins(&mut out);
    push_array_builtins(&mut out);
    push_string_and_regexp_builtins(&mut out);
    push_async_and_global_builtins(&mut out);
    push_static_stdlib_builtins(&mut out);
    rules
}

struct BuiltinSummaryAcc<'a>(&'a mut Vec<SummaryRule>);

impl BuiltinSummaryAcc<'_> {
    #[inline]
    fn push(&mut self, (name, arity, summary): (&'static str, Option<usize>, Summary)) {
        self.0.push(SummaryRule::new(
            Cow::Borrowed(name),
            ArityMatch::from_option(arity),
            summary,
        ));
    }
}

#[inline(never)]
fn push_core_and_object_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;
    // ── Corpus-evidenced (frequency in the doc string) ───────────
    // print (3795): the corpus' dominant call; a SINK in the smoke
    // config. The model is an exclusive no-op: print returns
    // undefined and mutates nothing.
    out.push((
        "print",
        None,
        Summary::new("corpus-freq 3795; sink; no propagation, no mutation").exclusive(),
    ));
    // Object.is (36): pure comparison; fresh boolean, copies nothing.
    out.push((
        "Object.is",
        Some(2),
        Summary::new("corpus-freq 36; pure test; fresh boolean result").exclusive(),
    ));
    // RegExp (36): constructor; the pattern/flags taint the new
    // RegExp object (its `.source` and `test` results derive from it).
    out.push((
        "RegExp",
        None,
        Summary::new("corpus-freq 36; ctor; pattern taint → new RegExp object")
            .flow(Param(0), Return),
    ));
    // Number.isNaN (18): pure test; fresh boolean.
    out.push((
        "Number.isNaN",
        Some(1),
        Summary::new("corpus-freq 18; pure test; fresh boolean result").exclusive(),
    ));
    // Object.setPrototypeOf (18): mutator — the tainted prototype is
    // reachable through reads on the target (coarse: whole-target
    // taint; field-precise proto-chain taint is a rung-1 matter).
    out.push((
        "Object.setPrototypeOf",
        Some(2),
        Summary::new("corpus-freq 18; proto taint → target (coarse)")
            .alias_flow(Param(1), Param(0)),
    ));
    // Proxy (18): constructor; a tainted target's reads flow through
    // traps (unmodeled user code) — conservatively taint the proxy.
    out.push((
        "Proxy",
        None,
        Summary::new("corpus-freq 18; ctor; target taint → proxy").flow(Param(0), Return),
    ));
    // String.raw (18): template cook; any tainted substitution or
    // template taints the cooked string (variadic across all arguments).
    out.push((
        "String.raw",
        None,
        Summary::new("corpus-freq 18; template cook; any tainted part → string")
            .flow(AnyParamFrom(0), Return)
            .exclusive(),
    ));
    // Symbol (18): the description is carried by the symbol value
    // (readable via `.description`); conservative param→return.
    out.push((
        "Symbol",
        None,
        Summary::new("corpus-freq 18; description taint → symbol value")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // Uint8Array (18): constructor; source-buffer taint → the typed
    // array's contents.
    out.push((
        "Uint8Array",
        None,
        Summary::new("corpus-freq 18; ctor; source taint → typed array").flow(Param(0), Return),
    ));
    // ── Canonical namespace builtins (corpus-freq 0, preemptive) ──
    // JSON.parse:
    // - 1-arg `JSON.parse(text)`: string taint → parsed object graph.
    // - 2-arg dynamic `JSON.parse(text, reviver)`: string taint → parsed object
    //   graph + `reviver(key, value)` callback gap; `reviver` return → parsed result.
    out.push((
        "JSON.parse",
        Some(1),
        Summary::new("canonical; string taint → parsed object graph")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    out.push((
        "JSON.parse",
        Some(2),
        Summary::new(
            "canonical; string taint → parsed object graph + reviver(key, value); reviver return → parsed result",
        )
        .flow(Param(0), Return)
        .callback(1)
        .gap_enter(Param(0), 0)
        .gap_enter(Param(0), 1)
        .gap_return(FieldChain::new())
        .exclusive(),
    ));
    // JSON.stringify: value taint → the JSON string.
    out.push((
        "JSON.stringify",
        None,
        Summary::new("canonical; value taint → JSON string")
            .flow(Param(0), Return)
            .exclusive()
            .with_returns_primitive()
            .with_json_stringify_like(),
    ));
    // Object.keys: the own-key set derives from the object.
    out.push((
        "Object.keys",
        Some(1),
        Summary::new("canonical; object taint → key array")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // Object.values: own values carry the object's field taint.
    out.push((
        "Object.values",
        Some(1),
        Summary::new("canonical; object field taint → value array")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // Object.entries: [key, value] pairs carry the object's taint.
    out.push((
        "Object.entries",
        Some(1),
        Summary::new("canonical; object taint → entry array")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // Object.assign: the mutator — each source's fields flow into
    // param 0 (alias: the reference is mutated, not copied). The
    // result IS param 0 (assign returns its target): param
    // taints therefore also flow to Return, so the
    // `let o = Object.assign({}, src)` shape is covered (probe
    // e23; field-precise heap taint matches via `match_flow_endpoint`,
    // probe e5).
    out.push((
        "Object.assign",
        None,
        Summary::new("canonical; srcs → dst (mutates param 0); the result IS param 0")
            .alias_flow(AnyParamFrom(1), Param(0))
            .flow(Param(0), Return)
            .flow(AnyParamFrom(1), Return),
    ));
    // Object.create: the new object's prototype-chain reads reach
    // the proto's fields.
    out.push((
        "Object.create",
        Some(1),
        Summary::new("canonical; prototype taint → new object").flow(Param(0), Return),
    ));
    // Object.hasOwn: pure own-property verdict; fresh boolean.
    out.push((
        "Object.hasOwn",
        Some(2),
        Summary::new("canonical; pure test; fresh boolean result").exclusive(),
    ));
}

#[inline(never)]
fn push_collection_and_typed_array_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;
    // Array.isArray: pure test; fresh boolean.
    out.push((
        "Array.isArray",
        Some(1),
        Summary::new("canonical; pure test; fresh boolean result").exclusive(),
    ));
    // Array.from: iterable/element taint → the new array.
    out.push((
        "Array.from",
        None,
        Summary::new("canonical; iterable taint → new array")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // Boolean coercion: operand taint → boolean (`Boolean(x)` never escapes `x`).
    out.push((
        "Boolean",
        None,
        Summary::new("canonical; coercion; operand taint → boolean")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // Number coercion: operand taint → number.
    out.push((
        "Number",
        None,
        Summary::new("canonical; coercion; operand taint → number")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // String coercion: operand taint → string.
    out.push((
        "String",
        None,
        Summary::new("canonical; coercion; operand taint → string")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // BigInt coercion: operand taint → bigint.
    out.push((
        "BigInt",
        None,
        Summary::new("canonical; coercion; operand taint → bigint")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    // Pure numeric predicates (`isNaN`, `isFinite`, `Number.is*`): fresh boolean.
    out.push((
        "isNaN",
        Some(1),
        Summary::new("canonical; pure test; fresh boolean result").exclusive(),
    ));
    out.push((
        "isFinite",
        Some(1),
        Summary::new("canonical; pure test; fresh boolean result").exclusive(),
    ));
    out.push((
        "Number.isFinite",
        Some(1),
        Summary::new("canonical; pure test; fresh boolean result").exclusive(),
    ));
    out.push((
        "Number.isInteger",
        Some(1),
        Summary::new("canonical; pure test; fresh boolean result").exclusive(),
    ));
    out.push((
        "Number.isSafeInteger",
        Some(1),
        Summary::new("canonical; pure test; fresh boolean result").exclusive(),
    ));
    out.push((
        "Date.now",
        Some(0),
        Summary::new("epoch timestamp -> fresh number"),
    ));
}

#[inline(never)]
fn push_array_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;
    // ── Prototype-family builtins (matched through the ───────────
    // receiver-type path, prototype.rs — NEVER through direct name
    // resolution, which produces user-global-qualified names like
    // `a.pop`). All entries are deliberately NON-exclusive: a
    // method call never untaints its receiver, and the receiver
    // type is a may-answer, so application is additive-only (flows
    // are added, incoming taint is retained — the may-direction
    // over-approximation is documented in prototype.rs).
    //
    // Array.prototype.pop (corpus `a.pop` ×18): removes and
    // returns the last element.
    out.push((
        "Array.prototype.pop",
        Some(0),
        Summary::new("corpus a.pop ×18; element/whole-array taint → popped value")
            .flow(Base, Return)
            .flow(
                Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
                Return,
            ),
    ));
    // Array.prototype.push: the mutator — each pushed value becomes
    // an element of the base (alias: the reference is stored, not
    // copied). Variadic across all arguments from index 0.
    out.push((
        "Array.prototype.push",
        None,
        Summary::new("corpus-evidenced pair of pop; args → base elements (mutates)").alias_flow(
            AnyParamFrom(0),
            Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
        ),
    ));
    // String.prototype.charCodeAt (corpus `s.charCodeAt` ×36): the
    // result is a code-unit number DERIVED from the string's content.
    out.push((
        "String.prototype.charCodeAt",
        Some(1),
        Summary::new("corpus s.charCodeAt ×36; content-derived code unit → number")
            .flow(Base, Return),
    ));
    // String.prototype.repeat: the repeated string derives from
    // the base's content; the count argument does NOT taint the result.
    out.push((
        "String.prototype.repeat",
        Some(1),
        Summary::new("content-derived repetition → string; count does not taint")
            .flow(Base, Return),
    ));
    // String.prototype.slice: the substring derives from the base's content.
    out.push((
        "String.prototype.slice",
        None,
        Summary::new("content-derived substring → string").flow(Base, Return),
    ));
    // Iterator.prototype.next: returns `{value, done}` wrapper carrying source taint.
    out.push((
        "Iterator.prototype.next",
        Some(0),
        Summary::new("for-of protocol; source/element taint → {value,done} wrapper")
            .flow(Base, Return)
            .flow(
                Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
                Return,
            ),
    ));
    // Iterator.prototype.return: for-of early-exit cleanup protocol.
    out.push((
        "Iterator.prototype.return",
        Some(0),
        Summary::new("for-of cleanup protocol; same wrapper shape as next()")
            .flow(Base, Return)
            .flow(
                Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
                Return,
            ),
    ));
    // ── Higher-order array callbacks (forEach / map / filter) ────
    out.push((
        "Array.prototype.forEach",
        None,
        Summary::new("gap: base elements → cb(elem); cb return discarded (undefined result)")
            .callback(0)
            .gap_enter(Base, 0)
            .gap_enter(Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)), 0),
    ));
    out.push((
        "Array.prototype.map",
        None,
        Summary::new("gap: base elements → cb(elem); cb return → result[any]")
            .callback(0)
            .gap_enter(Base, 0)
            .gap_enter(Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)), 0)
            .gap_return(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
    ));
    out.push((
        "Array.prototype.filter",
        None,
        Summary::new(
            "gap: base elements → cb(elem) predicate; result[any] ← base elements (cb return is a fresh boolean)",
        )
        .flow(
            Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
            ReturnField(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
        )
        .flow(
            Base,
            ReturnField(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
        )
        .callback(0)
        .gap_enter(Base, 0)
        .gap_enter(Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)), 0),
    ));
}

#[inline(never)]
fn push_string_and_regexp_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;
    // ── String / RegExp builtins ─────────────────────────────────
    out.push((
        "String.prototype.replace",
        Some(2),
        Summary::new(
            "corpus ×18 (regexp.js); dual: string replacement Base+Param(1)→Return (pattern is control); function replacement = gap Base→cb(match), cb return→result",
        )
        .flow(Base, Return)
        .flow(Param(1), Return)
        .callback(1)
        .gap_enter(Base, 0)
        .gap_return(FieldChain::new()),
    ));
    out.push((
        "RegExp.prototype.test",
        Some(1),
        Summary::new(
            "corpus r.test ×18; pure match verdict; fresh boolean carries nothing (Object.is discipline)",
        ),
    ));
    out.push((
        "String.prototype.split",
        None,
        Summary::new(
            "canonical; content-derived pieces → result array; separator/limit are control",
        )
        .flow(Base, Return),
    ));
    out.push((
        "Array.prototype.join",
        None,
        Summary::new("canonical; base/element taint + verbatim separator → joined string")
            .flow(Base, Return)
            .flow(
                Field(FieldChain::new().pushed(FieldKey::AnyIndex, 5)),
                Return,
            )
            .flow(Param(0), Return),
    ));
}

#[inline(never)]
fn push_async_and_global_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;
    // ── Global parse* & Promise async propagation ────────────────
    out.push((
        "parseInt",
        None,
        Summary::new("canonical; content-derived digit parse → number; radix is control")
            .flow(Param(0), Return),
    ));
    out.push((
        "Number.parseInt",
        None,
        Summary::new("canonical; content-derived digit parse → number; radix is control")
            .flow(Param(0), Return),
    ));
    out.push((
        "parseFloat",
        None,
        Summary::new("canonical; content-derived float parse → number").flow(Param(0), Return),
    ));
    out.push((
        "Number.parseFloat",
        None,
        Summary::new("canonical; content-derived float parse → number").flow(Param(0), Return),
    ));
    out.push((
        "Promise.resolve",
        Some(1),
        Summary::new("canonical; value taint → resolved Promise")
            .flow(Param(0), Return)
            .exclusive(),
    ));
    out.push((
        "Promise.prototype.then",
        None,
        Summary::new(
            "gap: fulfilled Promise taint → onFulfilled(val); cb return → chained Promise",
        )
        .callback(0)
        .gap_enter(Base, 0)
        .gap_return(FieldChain::new()),
    ));
    out.push((
        "Promise.prototype.catch",
        Some(1),
        Summary::new("fulfilled Promise taint passes through catch").flow(Base, Return),
    ));
    out.push((
        "Promise.prototype.finally",
        Some(1),
        Summary::new("fulfilled Promise taint passes through finally")
            .flow(Base, Return)
            .callback(0),
    ));
}

#[inline(never)]
fn push_static_stdlib_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;
    // ── Static runtime stdlib types (`std.core.*` / `escompat.*`) ──
    for prefix in ["std.core.StringBuilder", "StringBuilder"] {
        let ctor_key: &'static str = match prefix {
            "std.core.StringBuilder" => "std.core.StringBuilder.<ctor>",
            _ => "StringBuilder.<ctor>",
        };
        let append_key: &'static str = match prefix {
            "std.core.StringBuilder" => "std.core.StringBuilder.append",
            _ => "StringBuilder.append",
        };
        let to_string_key: &'static str = match prefix {
            "std.core.StringBuilder" => "std.core.StringBuilder.toString",
            _ => "StringBuilder.toString",
        };
        out.push((
            ctor_key,
            None,
            Summary::new("static StringBuilder.<ctor>; initial argument taint → receiver")
                .flow(Param(0), Base),
        ));
        out.push((
            append_key,
            None,
            Summary::new(
                "static StringBuilder.append; argument + receiver taint → receiver & return",
            )
            .flow(Param(0), Base)
            .flow(Param(0), Return)
            .flow(Base, Return),
        ));
        out.push((
            to_string_key,
            None,
            Summary::new("static StringBuilder.toString; receiver taint → string")
                .flow(Base, Return)
                .with_returns_primitive(),
        ));
    }

    for name in ["std.core.String.concat", "String.concat"] {
        out.push((
            name,
            None,
            Summary::new("static String.concat; receiver + arguments taint → string")
                .flow(Base, Return)
                .flow(AnyParamFrom(0), Return)
                .with_returns_primitive(),
        ));
    }
    for name in [
        "std.core.String.substring",
        "String.substring",
        "std.core.String.slice",
        "String.slice",
        "std.core.String.trim",
        "String.trim",
        "std.core.String.trimLeft",
        "String.trimLeft",
        "std.core.String.trimRight",
        "String.trimRight",
        "std.core.String.toLowerCase",
        "String.toLowerCase",
        "std.core.String.toUpperCase",
        "String.toUpperCase",
        "std.core.String.repeat",
        "String.repeat",
    ] {
        out.push((
            name,
            None,
            Summary::new("static String projection; receiver taint → string")
                .flow(Base, Return)
                .with_returns_primitive(),
        ));
    }
    for name in [
        "std.core.String.padStart",
        "String.padStart",
        "std.core.String.padEnd",
        "String.padEnd",
    ] {
        out.push((
            name,
            None,
            Summary::new("static String.pad*; receiver + fillString taint → string")
                .flow(Base, Return)
                .flow(Param(1), Return)
                .with_returns_primitive(),
        ));
    }
    for name in [
        "std.core.String.replace",
        "String.replace",
        "std.core.String.replaceAll",
        "String.replaceAll",
    ] {
        out.push((
            name,
            None,
            Summary::new(
                "static String.replace*; receiver + replacement taint → string; replacer callback gap",
            )
            .flow(Base, Return)
            .flow(Param(1), Return)
            .callback(1)
            .gap_enter(Base, 0)
            .gap_return(FieldChain::new())
            .with_returns_primitive(),
        ));
    }
    for name in ["std.core.String.split", "String.split"] {
        out.push((
            name,
            None,
            Summary::new("static String.split; receiver taint → string array").flow(Base, Return),
        ));
    }

    for name in ["escompat.JSON.stringify", "std.core.JSON.stringify"] {
        out.push((
            name,
            None,
            Summary::new("static JSON.stringify; value taint → JSON string")
                .flow(Param(0), Return)
                .exclusive()
                .with_returns_primitive()
                .with_json_stringify_like(),
        ));
    }
    for name in ["escompat.JSON.parse", "std.core.JSON.parse"] {
        out.push((
            name,
            None,
            Summary::new("static JSON.parse; string taint → parsed object graph")
                .flow(Param(0), Return)
                .exclusive(),
        ));
    }

    for name in ["std.core.Promise.then", "Promise.then"] {
        out.push((
            name,
            None,
            Summary::new(
                "gap: fulfilled static Promise taint → onFulfilled(val); cb return → chained Promise",
            )
            .callback(0)
            .gap_enter(Base, 0)
            .gap_return(FieldChain::new()),
        ));
    }

    push_static_interop_builtins(out);
}

#[inline(never)]
fn push_prefixed_interop_group(
    out: &mut BuiltinSummaryAcc<'_>,
    keys: &[&'static str],
    summary: Summary,
) {
    if let Some((&last, rest)) = keys.split_last() {
        for &key in rest {
            out.push((key, None, summary.clone()));
        }
        out.push((last, None, summary));
    }
}

#[inline(never)]
fn push_static_interop_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    push_static_esvalue_builtins(out);
    push_static_jsruntime_builtins(out);
    push_static_dyn_fn_and_transfer_builtins(out);
}

#[inline(never)]
fn push_static_esvalue_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;

    macro_rules! push_esvalue {
        ($([$($m:literal),+ $(,)?] => $build:expr),+ $(,)?) => {
            $(
                push_prefixed_interop_group(
                    out,
                    &[
                        $(
                            concat!("std.interop.ESValue.", $m),
                            concat!("std.interop.js.ESValue.", $m),
                            concat!("std.interop.esvalue.ESValue.", $m),
                            concat!("escompat.ESValue.", $m),
                            concat!("ESValue.", $m),
                        )+
                    ],
                    $build,
                );
            )+
        };
    }

    push_esvalue!(
        ["<ctor>"] => Summary::new("static ESValue.<ctor>; wrapped value taint → receiver")
            .flow(Param(0), Base),
        ["instantiateEmptyObject", "instantiateEmptyArray"] => Summary::new(
            "static ESValue fresh empty container allocation",
        ),
        [
            "wrap",
            "wrapString",
            "wrapNumber",
            "wrapBoolean",
            "wrapBigInt",
            "wrapByte",
            "wrapShort",
            "wrapInt",
            "wrapLong",
            "wrapLongLossy",
            "wrapFloat",
            "wrapDouble",
            "from",
        ] => Summary::new("static ESValue.wrap*; argument taint → wrapped ESValue")
            .flow(Param(0), Return),
        [
            "unwrap",
            "toStaticObject",
            "toPromise",
            "values",
            "entries",
            "$_iterator",
            "iterator",
            "getProperty",
            "getPropertySafe",
            "getIndex",
            "getPropertyByIndex",
            "getPropertyByIndexSafe",
        ] => Summary::new("static ESValue projection; receiver taint → return")
            .flow(Base, Return),
        ["toString", "toNumber", "toBigInt", "toBoolean"] => Summary::new(
            "static ESValue primitive unwrap; receiver taint → primitive return",
        )
        .flow(Base, Return)
        .with_returns_primitive(),
        [
            "toUndefined",
            "toNull",
            "isBoolean",
            "isString",
            "isNumber",
            "isBigInt",
            "isUndefined",
            "isNull",
            "isStaticObject",
            "isECMAObject",
            "isObject",
            "isFunction",
            "isPromise",
            "typeOf",
            "hasProperty",
            "hasOwnProperty",
            "instanceOf",
            "isEqualTo",
            "isStrictlyEqualTo",
            "isEqualToSafe",
            "areEqual",
            "areStrictlyEqual",
            "areEqualSafe",
        ] => Summary::new("static ESValue type/equality predicate; pure primitive result")
            .with_returns_primitive(),
        ["setProperty", "setIndex", "setPropertyByIndex"] => Summary::new(
            "static ESValue.setProperty; value taint → receiver",
        )
        .flow(Param(1), Base),
        ["invoke", "invokeWithRecv", "instantiate"] => Summary::new(
            "static ESValue dynamic call fallback; receiver + varargs taint → return",
        )
        .flow(Base, Return)
        .flow(AnyParamFrom(0), Return),
        ["invokeMethod"] => Summary::new(
            "static ESValue.invokeMethod fallback; receiver + varargs taint → return",
        )
        .flow(Base, Return)
        .flow(AnyParamFrom(1), Return),
        ["load"] => Summary::new("static ESValue.load; module specifier taint → module ESValue")
            .flow(Param(0), Return),
    );

    push_prefixed_interop_group(
        out,
        &["std.interop.js.JSValue.toString", "JSValue.toString"],
        Summary::new("static JSValue.toString; receiver taint → string")
            .flow(Base, Return)
            .with_returns_primitive(),
    );
}

#[inline(never)]
fn push_static_jsruntime_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;

    macro_rules! push_jsruntime {
        ($([$($m:literal),+ $(,)?] => $build:expr),+ $(,)?) => {
            $(
                push_prefixed_interop_group(
                    out,
                    &[
                        $(
                            concat!("std.interop.js.JSRuntime.", $m),
                            concat!("std.interop.JSRuntime.", $m),
                            concat!("escompat.JSRuntime.", $m),
                            concat!("JSRuntime.", $m),
                        )+
                    ],
                    $build,
                );
            )+
        };
    }

    push_jsruntime!(
        ["createObject", "createArray"] => Summary::new(
            "static JSRuntime fresh empty container allocation",
        ),
        [
            "newJSValueBoolean",
            "newJSValueByte",
            "newJSValueChar",
            "newJSValueShort",
            "newJSValueInt",
            "newJSValueInt32",
            "newJSValueLong",
            "newJSValueFloat",
            "newJSValueDouble",
            "newJSValueString",
            "newJSValueObject",
            "newJSValueBigInt",
            "getValueObject",
            "getPropertyJSValue",
            "getPropertyObject",
            "getProperty",
            "getElement",
            "getElementJSValue",
            "getElementObject",
            "getPropertyByIndex",
            "getPropertyByIndexJSValue",
            "getPropertyByIndexObject",
            "loadModule",
            "loadModuleWithBundleName",
            "CreateIterator",
            "__createLambdaProxy",
        ] => Summary::new("static JSRuntime wrap/read; first argument taint → return")
            .flow(Param(0), Return),
        [
            "getValueBoolean",
            "getValueInt",
            "getValueInt32",
            "getValueDouble",
            "getValueString",
            "getPropertyBoolean",
            "getPropertyByte",
            "getPropertyChar",
            "getPropertyShort",
            "getPropertyInt",
            "getPropertyInt32",
            "getPropertyLong",
            "getPropertyFloat",
            "getPropertyDouble",
            "getPropertyString",
            "getElementBoolean",
            "getElementByte",
            "getElementChar",
            "getElementShort",
            "getElementInt",
            "getElementInt32",
            "getElementLong",
            "getElementFloat",
            "getElementDouble",
            "getElementString",
            "getPropertyByIndexBoolean",
            "getPropertyByIndexByte",
            "getPropertyByIndexChar",
            "getPropertyByIndexShort",
            "getPropertyByIndexInt",
            "getPropertyByIndexInt32",
            "getPropertyByIndexLong",
            "getPropertyByIndexFloat",
            "getPropertyByIndexDouble",
            "getPropertyByIndexString",
        ] => Summary::new("static JSRuntime primitive read; object taint → primitive return")
            .flow(Param(0), Return)
            .with_returns_primitive(),
        [
            "setPropertyBoolean",
            "setPropertyByte",
            "setPropertyChar",
            "setPropertyShort",
            "setPropertyInt",
            "setPropertyInt32",
            "setPropertyLong",
            "setPropertyFloat",
            "setPropertyDouble",
            "setPropertyString",
            "setPropertyJSValue",
            "setPropertyObject",
            "setProperty",
            "setElement",
            "setElementBoolean",
            "setElementByte",
            "setElementChar",
            "setElementShort",
            "setElementInt",
            "setElementInt32",
            "setElementLong",
            "setElementFloat",
            "setElementDouble",
            "setElementString",
            "setElementJSValue",
            "setElementObject",
            "setPropertyByIndex",
            "setPropertyByIndexBoolean",
            "setPropertyByIndexByte",
            "setPropertyByIndexChar",
            "setPropertyByIndexShort",
            "setPropertyByIndexInt",
            "setPropertyByIndexInt32",
            "setPropertyByIndexLong",
            "setPropertyByIndexFloat",
            "setPropertyByIndexDouble",
            "setPropertyByIndexString",
            "setPropertyByIndexJSValue",
            "setPropertyByIndexObject",
        ] => Summary::new("static JSRuntime property/element write; value taint → target object")
            .flow(Param(2), Param(0)),
        ["invoke", "invokeDynamicFunction", "instantiate"] => Summary::new(
            "static JSRuntime dynamic call fallback; arguments taint → return",
        )
        .flow(AnyParamFrom(0), Return),
        ["iterate"] => Summary::new(
            "gap: static JSRuntime.iterate; iterable taint → callback(elem)",
        )
        .callback(1)
        .gap_enter(Param(0), 0),
        [
            "isJSValue",
            "isStaticValue",
            "isPromise",
            "typeOf",
            "hasProperty",
            "hasPropertyObject",
            "hasElement",
            "hasOwnProperty",
            "hasOwnPropertyJSValue",
            "instanceOfStaticType",
            "instanceOfDynamic",
            "instanceOfStatic",
            "strictEqual",
            "getUndefined",
            "getNull",
        ] => Summary::new("static JSRuntime predicate/constant; pure primitive result")
            .with_returns_primitive(),
    );
}

#[inline(never)]
fn push_static_dyn_fn_and_transfer_builtins(out: &mut BuiltinSummaryAcc<'_>) {
    use Endpoint::*;

    macro_rules! push_dyn_fn {
        ($($m:literal),+ $(,)?) => {
            push_prefixed_interop_group(
                out,
                &[
                    $(
                        concat!("std.interop.js.DynamicFunction.", $m),
                        concat!("DynamicFunction.", $m),
                    )+
                ],
                Summary::new(
                    "static DynamicFunction invocation fallback; receiver + arguments taint → return",
                )
                .flow(Base, Return)
                .flow(AnyParamFrom(0), Return),
            );
        };
    }

    push_dyn_fn!(
        "invoke0",
        "invoke1",
        "invoke2",
        "invoke3",
        "invoke4",
        "invoke5",
        "invoke6",
        "invoke7",
        "invoke8",
        "invoke9",
        "invoke10",
        "invoke11",
        "invoke12",
        "invoke13",
        "invoke14",
        "invoke15",
        "invoke16",
        "invokeR0",
        "invokeR1",
        "invokeR2",
        "invokeR3",
        "invokeR4",
        "invokeR5",
        "invokeR6",
        "invokeR7",
        "invokeR8",
        "invokeR9",
        "invokeR10",
        "invokeR11",
        "invokeR12",
        "invokeR13",
        "invokeR14",
        "invokeR15",
        "invokeR16",
        "unsafeCall",
        "invokeDynamic",
    );

    macro_rules! push_transfer_helper {
        ($($m:literal),+ $(,)?) => {
            push_prefixed_interop_group(
                out,
                &[
                    $(
                        concat!("std.interop.js.InteropTransferHelper.", $m),
                        concat!("InteropTransferHelper.", $m),
                    )+
                ],
                Summary::new(
                    "static InteropTransferHelper buffer transfer; input taint → transferred buffer",
                )
                .flow(Param(0), Return),
            );
        };
    }

    push_transfer_helper!(
        "transferArrayBufferToStatic",
        "transferArrayBufferToDynamic",
        "transferInt8ArrayToStatic",
        "transferInt8ArrayToDynamic",
        "transferUint8ArrayToStatic",
        "transferUint8ArrayToDynamic",
        "transferUint8ClampedArrayToStatic",
        "transferUint8ClampedArrayToDynamic",
        "transferInt16ArrayToStatic",
        "transferInt16ArrayToDynamic",
        "transferUint16ArrayToStatic",
        "transferUint16ArrayToDynamic",
        "transferInt32ArrayToStatic",
        "transferInt32ArrayToDynamic",
        "transferUint32ArrayToStatic",
        "transferUint32ArrayToDynamic",
        "transferFloat32ArrayToStatic",
        "transferFloat32ArrayToDynamic",
        "transferFloat64ArrayToStatic",
        "transferFloat64ArrayToDynamic",
        "transferBigInt64ArrayToStatic",
        "transferBigInt64ArrayToDynamic",
        "transferBigUint64ArrayToStatic",
        "transferBigUint64ArrayToDynamic",
        "transferDataViewToStatic",
        "transferDataViewToDynamic",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_and_peek_do_not_intern_misses() {
        let mut r = SummaryRegistry::new();
        r.register("Object.is", Some(2), Summary::new("exact-2").exclusive());
        assert_eq!(r.syms.borrow().len(), 1);

        // `peek` touches neither `syms` nor `stats` nor negative caches.
        assert!(r.peek("Unknown.fn", 1).is_none());
        assert!(r.peek("Object.is", 1).is_none());
        assert!(r.peek("Object.is", 2).is_some());
        assert_eq!(r.syms.borrow().len(), 1);
        assert_eq!(r.stats().lookups, 0);
        assert_eq!(r.stats().negative_cache_hits, 0);

        // Unregistered name misses populate `neg_names` without interning into `syms`.
        assert!(r.lookup("Unknown.fn", 1).is_none());
        assert_eq!(r.syms.borrow().len(), 1);
        assert_eq!(r.stats().lookups, 1);
        assert_eq!(r.stats().negative_cache_hits, 0);

        // Repeat lookup on the unregistered name hits `neg_names` at any arity.
        assert!(r.lookup("Unknown.fn", 3).is_none());
        assert_eq!(r.syms.borrow().len(), 1);
        assert_eq!(r.stats().lookups, 2);
        assert_eq!(r.stats().negative_cache_hits, 1);

        // Registered name at wrong arity populates `neg_arity` and hits on repeat.
        assert!(r.lookup("Object.is", 1).is_none());
        assert_eq!(r.stats().lookups, 3);
        assert_eq!(r.stats().negative_cache_hits, 1);

        assert!(r.lookup("Object.is", 1).is_none());
        assert_eq!(r.stats().lookups, 4);
        assert_eq!(r.stats().negative_cache_hits, 2);

        // Exact arity still resolves.
        assert!(r.lookup("Object.is", 2).is_some());
        assert_eq!(r.syms.borrow().len(), 1);
    }

    #[test]
    fn gap_builder_without_callback_is_panic_free_noop() {
        let s = Summary::new("missing-callback")
            .gap_enter(Endpoint::Base, 0)
            .gap_return(FieldChain::new());
        assert!(s.callback.is_none());
        assert_eq!(
            crate::UNCAUGHT_EXCEPTION_VALUE,
            erek_ir::ValueId::new(u32::MAX)
        );
    }

    #[test]
    fn endpoint_parse_and_flow_source_validation() {
        assert_eq!(Endpoint::parse("base"), Ok(Endpoint::Base));
        assert_eq!(Endpoint::parse("return"), Ok(Endpoint::Return));
        assert_eq!(Endpoint::parse("param:0"), Ok(Endpoint::Param(0)));
        assert_eq!(Endpoint::parse("param:42"), Ok(Endpoint::Param(42)));
        assert_eq!(
            Endpoint::parse("param:65535"),
            Ok(Endpoint::Param(u16::MAX))
        );
        assert_eq!(
            Endpoint::parse("any_param_from:0"),
            Ok(Endpoint::AnyParamFrom(0))
        );
        assert_eq!(
            Endpoint::parse("any_param_from:3"),
            Ok(Endpoint::AnyParamFrom(3))
        );

        assert!(Endpoint::Base.is_valid_flow_source());
        assert!(Endpoint::Param(0).is_valid_flow_source());
        assert!(Endpoint::AnyParamFrom(1).is_valid_flow_source());
        assert!(Endpoint::Field(FieldChain::new()).is_valid_flow_source());
        assert!(!Endpoint::Return.is_valid_flow_source());
        assert!(!Endpoint::ReturnField(FieldChain::new()).is_valid_flow_source());

        assert!(Endpoint::parse("").is_err());
        assert!(Endpoint::parse("this").is_err());
        assert!(Endpoint::parse("param:").is_err());
        assert!(Endpoint::parse("param:-1").is_err());
        assert!(Endpoint::parse("param:65536").is_err());
        assert!(Endpoint::parse("param:abc").is_err());
        assert!(Endpoint::parse("any_param_from:").is_err());
        assert!(Endpoint::parse("any_param_from:-1").is_err());
        assert!(Endpoint::parse("any_param_from:70000").is_err());
    }

    #[test]
    fn platform_lookup_framework_summary_arity_precedence_and_non_poisoning_neg_cache() {
        use crate::platform::AnalysisPlatform;

        #[derive(Debug)]
        struct ZeroAllocPlatform {
            exact_two: Summary,
            overload_one: Summary,
            overload_var: Summary,
            cb_sub: Summary,
            legacy_fw: Summary,
        }

        impl ZeroAllocPlatform {
            fn new() -> Self {
                Self {
                    exact_two: Summary::new("sdk-exact-2")
                        .flow(Endpoint::Param(0), Endpoint::Return),
                    overload_one: Summary::new("sdk-overload-1").exclusive(),
                    overload_var: Summary::new("sdk-overload-var")
                        .flow(Endpoint::AnyParamFrom(0), Endpoint::Return),
                    cb_sub: Summary::new("sdk-cb-sub")
                        .callback(0)
                        .gap_enter(Endpoint::Param(1), 0),
                    legacy_fw: Summary::new("legacy-fw").exclusive(),
                }
            }
        }

        impl AnalysisPlatform for ZeroAllocPlatform {}

        impl TaintPlatformModel for ZeroAllocPlatform {
            fn framework_summaries(&self) -> Vec<SummaryRule> {
                vec![SummaryRule::exact("Sdk.legacy", 1, self.legacy_fw.clone())]
            }

            fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
                match (name, argc) {
                    ("Sdk.exact2", 2) => Some(&self.exact_two),
                    ("Sdk.overload", 1) => Some(&self.overload_one),
                    ("Sdk.overload", _) => Some(&self.overload_var),
                    ("Sdk.bus.onTopic", 2) => Some(&self.cb_sub),
                    _ => None,
                }
            }

            fn has_any_framework_summary(&self, name: &str) -> bool {
                matches!(name, "Sdk.exact2" | "Sdk.overload" | "Sdk.bus.onTopic")
            }

            fn has_framework_callback_leaf(&self, leaf: &str) -> bool {
                matches!(leaf, "Sdk.bus.onTopic" | "onTopic")
            }
        }

        let mut r =
            SummaryRegistry::with_builtins_and_platform(Some(Arc::new(ZeroAllocPlatform::new())));
        let initial_syms = r.syms.borrow().len();

        // Legacy `framework_summaries()` still registers as builtin-tier.
        assert_eq!(
            r.peek("Sdk.legacy", 1).map(|s| s.doc.as_str()),
            Some("legacy-fw")
        );
        assert!(r.is_builtin_hit("Sdk.legacy", 1));

        // `peek` resolves exact and variadic platform entries with zero stats/interning.
        assert!(r.peek("Sdk.exact2", 1).is_none());
        assert_eq!(
            r.peek("Sdk.exact2", 2).map(|s| s.doc.as_str()),
            Some("sdk-exact-2")
        );
        assert_eq!(
            r.peek("Sdk.overload", 1).map(|s| s.doc.as_str()),
            Some("sdk-overload-1")
        );
        assert_eq!(
            r.peek("Sdk.overload", 4).map(|s| s.doc.as_str()),
            Some("sdk-overload-var")
        );
        assert_eq!(r.stats().lookups, 0);
        assert_eq!(r.syms.borrow().len(), initial_syms);

        // Callback leaf queries include platform callback leaves alongside builtin leaves.
        assert!(r.has_callback_leaf("forEach"));
        assert!(r.has_callback_leaf("onTopic"));
        assert!(r.has_callback_leaf("Sdk.bus.onTopic"));
        assert!(!r.has_callback_leaf("unknownLeaf"));

        // Non-poisoning negative cache: missing `Sdk.exact2` at arity 1 caches `(name, 1)`
        // without poisoning `neg_names` across arities or interning into `syms`.
        assert!(r.lookup("Sdk.exact2", 1).is_none());
        assert_eq!(r.stats().lookups, 1);
        assert_eq!(r.stats().negative_cache_hits, 0);
        assert_eq!(r.syms.borrow().len(), initial_syms);

        // Repeat miss at `(Sdk.exact2, 1)` hits the per-arity negative cache.
        assert!(r.lookup("Sdk.exact2", 1).is_none());
        assert_eq!(r.stats().lookups, 2);
        assert_eq!(r.stats().negative_cache_hits, 1);
        assert_eq!(r.syms.borrow().len(), initial_syms);

        // Subsequent call at matching arity 2 MUST hit cleanly!
        assert_eq!(
            r.lookup("Sdk.exact2", 2).map(|s| s.doc.as_str()),
            Some("sdk-exact-2")
        );
        assert!(r.is_builtin_hit("Sdk.exact2", 2));
        assert!(!r.is_builtin_hit("Sdk.exact2", 1));
        assert_eq!(r.syms.borrow().len(), initial_syms);

        // Truly absent names still populate `neg_names` across all arities.
        assert!(r.lookup("Absent.fn", 1).is_none());
        assert_eq!(r.stats().negative_cache_hits, 1);
        assert!(r.lookup("Absent.fn", 2).is_none());
        assert_eq!(r.stats().negative_cache_hits, 2);
        assert_eq!(r.syms.borrow().len(), initial_syms);

        // User `register` overrides platform entries and clears `is_builtin_hit` ONLY for the
        // overridden arity while preserving platform fallback at non-overridden arities.
        r.register(
            "Sdk.overload",
            Some(1),
            Summary::new("user-override-1").exclusive(),
        );
        assert_eq!(
            r.lookup("Sdk.overload", 1).map(|s| s.doc.as_str()),
            Some("user-override-1")
        );
        assert!(!r.is_builtin_hit("Sdk.overload", 1));
        assert_eq!(
            r.lookup("Sdk.overload", 3).map(|s| s.doc.as_str()),
            Some("sdk-overload-var")
        );
        assert!(r.is_builtin_hit("Sdk.overload", 3));

        r.register(
            "Sdk.exact2",
            Some(2),
            Summary::new("user-override-exact2").exclusive(),
        );
        assert_eq!(
            r.peek("Sdk.exact2", 2).map(|s| s.doc.as_str()),
            Some("user-override-exact2")
        );
        assert!(!r.is_builtin_hit("Sdk.exact2", 2));
    }

    #[test]
    fn default_has_any_framework_summary_and_with_platform_never_poison_valid_arity() {
        use crate::platform::AnalysisPlatform;

        #[derive(Debug)]
        struct LookupOnlyPlatform {
            only_two: Summary,
        }

        impl AnalysisPlatform for LookupOnlyPlatform {}

        // Deliberately implements ONLY `lookup_framework_summary`, relying on default
        // `has_any_framework_summary() == true`!
        impl TaintPlatformModel for LookupOnlyPlatform {
            fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
                match (name, argc) {
                    ("Custom.onlyTwo", 2) => Some(&self.only_two),
                    _ => None,
                }
            }
        }

        let model: Arc<dyn TaintPlatformModel> = Arc::new(LookupOnlyPlatform {
            only_two: Summary::new("custom-only-two")
                .flow(Endpoint::Param(0), Endpoint::Return)
                .exclusive(),
        });
        assert!(model.has_any_framework_summary("Custom.onlyTwo"));

        let r = SummaryRegistry::with_platform(Some(model));
        // Core JS builtins must be absent under `with_platform`.
        assert!(r.peek("Object.is", 2).is_none());
        assert!(r.lookup("Object.is", 2).is_none());

        // Wrong-arity miss at arity 1 must NOT poison `Custom.onlyTwo` at arity 2!
        assert!(r.lookup("Custom.onlyTwo", 1).is_none());
        let neg_before = r.stats().negative_cache_hits;
        assert!(r.lookup("Custom.onlyTwo", 1).is_none());
        assert_eq!(r.stats().negative_cache_hits, neg_before + 1);

        assert_eq!(
            r.lookup("Custom.onlyTwo", 2).map(|s| s.doc.as_str()),
            Some("custom-only-two")
        );
        assert_eq!(
            r.peek("Custom.onlyTwo", 2).map(|s| s.doc.as_str()),
            Some("custom-only-two")
        );
        assert!(r.is_builtin_hit("Custom.onlyTwo", 2));
        assert!(!r.is_builtin_hit("Custom.onlyTwo", 1));
    }

    #[test]
    fn three_tier_summary_precedence_user_over_platform_over_builtins() {
        use crate::platform::AnalysisPlatform;

        #[derive(Debug)]
        struct TierPlatform {
            raw_two: Summary,
            obj_is_one: Summary,
            obj_is_two: Summary,
        }

        impl AnalysisPlatform for TierPlatform {}

        impl TaintPlatformModel for TierPlatform {
            fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
                match (name, argc) {
                    // Exact-arity 2 override on a name where core JS builtins has variadic `(sym, None)`!
                    ("String.raw", 2) => Some(&self.raw_two),
                    // Arity 1 & 2 entries on a name where core JS builtins only has `Some(2)`!
                    ("Object.is", 1) => Some(&self.obj_is_one),
                    ("Object.is", 2) => Some(&self.obj_is_two),
                    _ => None,
                }
            }
        }

        let mut r = SummaryRegistry::with_builtins_and_platform(Some(Arc::new(TierPlatform {
            raw_two: Summary::new("platform-string-raw-2").exclusive(),
            obj_is_one: Summary::new("platform-object-is-1")
                .flow(Endpoint::Param(0), Endpoint::Return),
            obj_is_two: Summary::new("platform-object-is-2")
                .flow(Endpoint::Param(0), Endpoint::Return),
        })));

        // 1. Platform exact-arity 2 beats core JS builtin variadic `("String.raw", None)`!
        assert_eq!(
            r.peek("String.raw", 2).map(|s| s.doc.as_str()),
            Some("platform-string-raw-2")
        );
        assert_eq!(
            r.lookup("String.raw", 2).map(|s| s.doc.as_str()),
            Some("platform-string-raw-2")
        );
        assert!(r.is_builtin_hit("String.raw", 2));

        // Non-overridden arities of `String.raw` still fall through Tier 2 to Tier 3 builtin variadic!
        let b_doc = r
            .peek("String.raw", 1)
            .map(|s| s.doc.clone())
            .expect("core builtin String.raw variadic");
        assert_ne!(b_doc, "platform-string-raw-2");
        assert_eq!(
            r.lookup("String.raw", 1).map(|s| s.doc.as_str()),
            Some(b_doc.as_str())
        );
        assert!(r.is_builtin_hit("String.raw", 1));

        // 2. `Object.is` is in `by_name` from builtin `Some(2)`:
        //    - arity 3 misses all 3 tiers and populates `neg_arity` without affecting arity 1 or 2;
        //    - arity 1 hits platform `platform-object-is-1`;
        //    - arity 2 hits platform `platform-object-is-2` (beating core JS builtin `Some(2)`).
        assert!(r.lookup("Object.is", 3).is_none());
        let neg_before = r.stats().negative_cache_hits;
        assert!(r.lookup("Object.is", 3).is_none());
        assert_eq!(r.stats().negative_cache_hits, neg_before + 1);

        assert_eq!(
            r.peek("Object.is", 1).map(|s| s.doc.as_str()),
            Some("platform-object-is-1")
        );
        assert_eq!(
            r.lookup("Object.is", 1).map(|s| s.doc.as_str()),
            Some("platform-object-is-1")
        );
        assert!(r.is_builtin_hit("Object.is", 1));

        assert_eq!(
            r.peek("Object.is", 2).map(|s| s.doc.as_str()),
            Some("platform-object-is-2")
        );
        assert_eq!(
            r.lookup("Object.is", 2).map(|s| s.doc.as_str()),
            Some("platform-object-is-2")
        );
        assert!(r.is_builtin_hit("Object.is", 2));

        // 3. User `register` (both exact and variadic) beats BOTH platform and core JS builtins!
        r.register(
            "String.raw",
            Some(2),
            Summary::new("user-string-raw-2").exclusive(),
        );
        assert_eq!(
            r.peek("String.raw", 2).map(|s| s.doc.as_str()),
            Some("user-string-raw-2")
        );
        assert_eq!(
            r.lookup("String.raw", 2).map(|s| s.doc.as_str()),
            Some("user-string-raw-2")
        );
        assert!(!r.is_builtin_hit("String.raw", 2));
        // `String.raw` at arity 3 still falls through to core JS builtin variadic (`is_builtin_hit == true`).
        assert!(r.is_builtin_hit("String.raw", 3));

        // Variadic user override beats exact platform AND exact core JS builtin!
        r.register(
            "Object.is",
            None,
            Summary::new("user-object-is-var").exclusive(),
        );
        for argc in [1, 2, 3] {
            assert_eq!(
                r.peek("Object.is", argc).map(|s| s.doc.as_str()),
                Some("user-object-is-var")
            );
            assert_eq!(
                r.lookup("Object.is", argc).map(|s| s.doc.as_str()),
                Some("user-object-is-var")
            );
            assert!(!r.is_builtin_hit("Object.is", argc));
        }
    }
}
