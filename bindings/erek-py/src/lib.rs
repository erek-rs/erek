//! Python (`PyO3` `abi3-py39`) bindings for **EREK** (**E**CMAScript **R**everse
//! **E**ngineering **K**it).
//!
//! Exposes both low-level magic/ZIP/ISA primitives and high-level GIL-releasing
//! pipelines (`info_bytes`, `disassemble_bytes`, `assemble_pa`, `decompile_bytes`,
//! `analyze_bytes`, `taint_bytes`, `rewrite_bytes`) backed by the unified
//! zero-feature `erek` Rust SDK (`ADR-27`, `#125`).

use std::sync::Arc;

use ::erek::error::{ErrorCode, ErrorStage};
use ::erek::model_ohos::NameCache;
use ::erek::pipeline::analyze::{AnalyzeOptions, AnalyzeReport};
use ::erek::pipeline::decompile::DecompileOptions;
use ::erek::pipeline::info::InfoReport;
use ::erek::pipeline::rewrite::RewriteOptions;
use ::erek::pipeline::taint::{LocReport, TaintOptions, TaintPipelineReport};
use ::erek::{
    ErekError, ExecOptions, InputModule, ModuleSelection, NoopObserver, PayloadFormat, PoolConfig,
    abc, abc_isa, classify_payload as rust_classify, hbc_isa, input, pkg, preset,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::{PyBackedBytes, PyBackedStr};
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

fn to_py_err(err: ErekError) -> PyErr {
    let kind = err.kind().as_str();
    let stage = err.stage().as_str();
    let code = err.code().as_str();
    let msg = err.into_message();
    Python::with_gil(|py| {
        let py_err = PyValueError::new_err(msg);
        let val = py_err.value(py);
        let _ = val.setattr("erek_kind", kind);
        let _ = val.setattr("erek_stage", stage);
        let _ = val.setattr("erek_code", code);
        py_err
    })
}

enum RawNameCache {
    Str(PyBackedStr),
    Bytes(PyBackedBytes),
}

fn extract_raw_name_cache(arg: Option<&Bound<'_, PyAny>>) -> PyResult<Option<RawNameCache>> {
    let Some(obj) = arg else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if obj.is_instance_of::<PyString>() {
        let s = obj.extract::<PyBackedStr>().map_err(|_| {
            to_py_err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidConfig,
                "name_cache string is not valid UTF-8",
            ))
        })?;
        return Ok(Some(RawNameCache::Str(s)));
    }
    if let Ok(b) = obj.extract::<PyBackedBytes>() {
        return Ok(Some(RawNameCache::Bytes(b)));
    }
    Err(PyTypeError::new_err(
        "name_cache must be a JSON str or bytes",
    ))
}

fn parse_raw_name_cache(raw: Option<RawNameCache>) -> ::erek::Result<Option<Arc<NameCache>>> {
    match raw {
        None => Ok(None),
        Some(RawNameCache::Str(s)) => NameCache::from_json_str(&s)
            .map(|nc| Some(Arc::new(nc)))
            .map_err(|e| {
                ErekError::new(ErrorStage::Config, ErrorCode::InvalidConfig, e.to_string())
                    .with_source(e)
            }),
        Some(RawNameCache::Bytes(b)) => NameCache::from_json_slice(&b)
            .map(|nc| Some(Arc::new(nc)))
            .map_err(|e| {
                ErekError::new(ErrorStage::Config, ErrorCode::InvalidConfig, e.to_string())
                    .with_source(e)
            }),
    }
}

fn load_selected_one(
    bytes: &[u8],
    source_name: &str,
    module_name: Option<&str>,
) -> ::erek::Result<InputModule> {
    let sel = match module_name {
        Some(name) => ModuleSelection::Named(name),
        None => ModuleSelection::Single,
    };
    input::load_one_bytes(bytes, source_name, sel)
}

fn parse_abc_version_str(s: &str) -> Result<abc::Version, ErekError> {
    s.parse::<abc::Version>()
        .map_err(|e| ErekError::user(format!("invalid .abc version: {e}")))
}

fn loc_to_py<'py>(py: Python<'py>, loc: Option<LocReport>) -> PyResult<PyObject> {
    match loc {
        Some(l) => {
            let d = PyDict::new(py);
            d.set_item("line", l.line)?;
            d.set_item("column", l.column)?;
            Ok(d.into_any().unbind())
        }
        None => Ok(py.None()),
    }
}

/// Classify a raw byte buffer by its leading wire magic bytes (`abc`, `hbc`,
/// `hbc_delta`, `zip`, or `unknown`).
#[pyfunction]
fn classify_payload<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match rust_classify(data) {
        PayloadFormat::Abc { version } => {
            out.set_item("kind", "abc")?;
            let ver = version.map(|v| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]));
            out.set_item("version", ver)?;
        }
        PayloadFormat::Hbc { version } => {
            out.set_item("kind", "hbc")?;
            out.set_item("version", version)?;
        }
        PayloadFormat::HbcDelta { version } => {
            out.set_item("kind", "hbc_delta")?;
            out.set_item("version", version)?;
        }
        PayloadFormat::ZipArchive => {
            out.set_item("kind", "zip")?;
            out.set_item("version", py.None())?;
        }
        PayloadFormat::Unknown => {
            out.set_item("kind", "unknown")?;
            out.set_item("version", py.None())?;
        }
    }
    Ok(out)
}

/// Inspect a PKZIP-based container (`.hap`, `.hsp`, `.app`, `.hqf`, `.apk`, `.ipa`)
/// and return central-directory entry metadata without writing to disk.
#[pyfunction]
fn inspect_zip_entries<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyList>> {
    let archive = pkg::ZipArchive::open(data).map_err(|e| {
        to_py_err(
            ErekError::new(
                ErrorStage::Container,
                ErrorCode::ContainerFormat,
                e.to_string(),
            )
            .with_source(e),
        )
    })?;
    let list = PyList::empty(py);
    for entry in archive.entries() {
        let name: &str = &entry.name;
        let row = PyDict::new(py);
        row.set_item("name", name)?;
        row.set_item("compressed_size", entry.compressed_size)?;
        row.set_item("uncompressed_size", entry.uncompressed_size)?;
        row.set_item("crc32", entry.crc32)?;
        list.append(row)?;
    }
    Ok(list)
}

/// Extract `.abc` bytecode modules and manifest metadata from an OpenHarmony
/// `.hap`, `.hsp`, `.app`, or `.hqf` archive in memory (enforcing IEEE CRC-32
/// and decompression-bomb limits).
#[pyfunction]
fn extract_abc_modules<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyList>> {
    let modules = pkg::abc_modules(data).map_err(|e| {
        to_py_err(
            ErekError::new(
                ErrorStage::Container,
                ErrorCode::ContainerFormat,
                e.to_string(),
            )
            .with_source(e),
        )
    })?;
    let list = PyList::empty(py);
    for m in &modules {
        let entry_name: &str = &m.entry_name;
        let row = PyDict::new(py);
        row.set_item("container_path", &m.container_path)?;
        row.set_item("entry_name", entry_name)?;
        row.set_item("data", PyBytes::new(py, m.data.as_slice()))?;
        list.append(row)?;
    }
    Ok(list)
}

/// Decode an ArkCompiler (`.abc`) method bytecode stream into a list of
/// `{"offset": int, "mnemonic": str, "text": str}` dictionaries (`legacy=True`
/// selects legacy `0.0.0.2` dynamic ISA; `static_isa=True` selects ArkTS 1.2
/// `static_core` `0.0.0.6`–`0.1.0.7` ISA).
#[pyfunction]
#[pyo3(signature = (code, legacy = false, static_isa = false))]
fn decode_abc_bytecode<'py>(
    py: Python<'py>,
    code: &[u8],
    legacy: bool,
    static_isa: bool,
) -> PyResult<Bound<'py, PyList>> {
    if legacy && static_isa {
        return Err(to_py_err(ErekError::user(
            "legacy and static_isa cannot both be True",
        )));
    }
    let list = PyList::empty(py);
    if static_isa {
        let decoded = abc_isa::decode_static(code).map_err(|e| {
            to_py_err(
                ErekError::new(ErrorStage::Decode, ErrorCode::Decode, e.to_string()).with_source(e),
            )
        })?;
        for (op, offset) in &decoded {
            let text = op.to_string();
            let mnemonic = op.mnemonic();
            let row = PyDict::new(py);
            row.set_item("offset", *offset)?;
            row.set_item("mnemonic", mnemonic)?;
            row.set_item("text", &text)?;
            list.append(row)?;
        }
        return Ok(list);
    }
    let decoded = if legacy {
        abc_isa::decode_legacy(code)
    } else {
        abc_isa::decode(code)
    }
    .map_err(|e| {
        to_py_err(
            ErekError::new(ErrorStage::Decode, ErrorCode::Decode, e.to_string()).with_source(e),
        )
    })?;

    for (op, offset) in &decoded {
        let text = op.to_string();
        let mnemonic = text.split_whitespace().next().unwrap_or("");
        let row = PyDict::new(py);
        row.set_item("offset", *offset)?;
        row.set_item("mnemonic", mnemonic)?;
        row.set_item("text", &text)?;
        list.append(row)?;
    }
    Ok(list)
}

/// Extract magic-verified `.abc` and `.hbc` bytecode modules from any supported
/// mobile archive (`.hap`, `.hsp`, `.app`, `.hqf`, `.apk`, `.aab`, `.ipa`, `.zip`,
/// including RNOH hybrid packages) in memory.
#[pyfunction]
fn extract_pkg_modules<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyList>> {
    let modules = pkg::pkg_modules(data).map_err(|e| {
        to_py_err(
            ErekError::new(
                ErrorStage::Container,
                ErrorCode::ContainerFormat,
                e.to_string(),
            )
            .with_source(e),
        )
    })?;
    let list = PyList::empty(py);
    for m in &modules {
        let bytecode_kind = match m.kind {
            pkg::BytecodeKind::Abc => "abc",
            pkg::BytecodeKind::Hbc => "hbc",
            pkg::BytecodeKind::HbcDelta => "hbc_delta",
        };
        let container_kind = match m.container_kind {
            pkg::ContainerKind::HarmonyModule => "harmony_module",
            pkg::ContainerKind::HarmonyApp => "harmony_app",
            pkg::ContainerKind::AndroidApk => "android_apk",
            pkg::ContainerKind::AndroidAab => "android_aab",
            pkg::ContainerKind::IosIpa => "ios_ipa",
            pkg::ContainerKind::GenericZip => "generic_zip",
        };
        let row = PyDict::new(py);
        row.set_item("container_path", &m.container_path)?;
        row.set_item("entry_name", &m.entry_name)?;
        row.set_item("bytecode_kind", bytecode_kind)?;
        row.set_item("container_kind", container_kind)?;
        row.set_item("data", PyBytes::new(py, m.data.as_slice()))?;
        list.append(row)?;
    }
    Ok(list)
}

/// Decode a Meta Hermes (`.hbc` `v84`–`v99`) function bytecode stream into a list
/// of `{"offset": int, "byte_len": int, "mnemonic": str, "op": str}` dictionaries.
#[pyfunction]
#[pyo3(signature = (code, jump_tables = None, base_align_mod4 = 0, version = 96))]
fn decode_hbc_bytecode<'py>(
    py: Python<'py>,
    code: &[u8],
    jump_tables: Option<&[u8]>,
    base_align_mod4: u8,
    version: u32,
) -> PyResult<Bound<'py, PyList>> {
    let ver = hbc_isa::HbcVersion::from_u32(version).ok_or_else(|| {
        to_py_err(ErekError::user(format!(
            "unsupported Hermes bytecode version {version} (expected 84, 85, 89, 90, 94, 96, 98, or 99)"
        )))
    })?;
    let slice = hbc_isa::CodeSlice::new(code, jump_tables.unwrap_or(&[]), base_align_mod4);
    let decoded = hbc_isa::decode(ver, slice).map_err(|e| {
        to_py_err(
            ErekError::new(ErrorStage::Decode, ErrorCode::Decode, e.to_string()).with_source(e),
        )
    })?;

    let list = PyList::empty(py);
    for inst in &decoded {
        let row = PyDict::new(py);
        row.set_item("offset", inst.byte_offset)?;
        row.set_item("byte_len", inst.byte_len)?;
        row.set_item("mnemonic", inst.raw_mnemonic.name())?;
        row.set_item("op", format!("{:?}", inst.op))?;
        list.append(row)?;
    }
    Ok(list)
}

/// Inspect header metadata, entity counts, and optional full bytecode verification
/// of an `.abc`, `.hbc`, or ZIP container module (`module` selects a named entry
/// on multi-module archives).
#[pyfunction]
#[pyo3(signature = (data, source_name = "input.abc", verify = false, module = None))]
fn info_bytes<'py>(
    py: Python<'py>,
    data: PyBackedBytes,
    source_name: &str,
    verify: bool,
    module: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let source = source_name.to_owned();
    let mod_sel = module.map(str::to_owned);
    let rep: InfoReport = py
        .allow_threads(move || {
            let m = load_selected_one(&data, &source, mod_sel.as_deref())?;
            ::erek::pipeline::info::report(&m, verify)
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("module", &rep.module)?;
    out.set_item("provenance", &rep.provenance)?;
    out.set_item("input_bytes", rep.input_bytes)?;
    out.set_item("format_version", &rep.format_version)?;
    out.set_item("file_type", &rep.file_type)?;
    out.set_item("checksum", rep.checksum)?;
    out.set_item("header_size", rep.header_size)?;

    let counts = PyDict::new(py);
    counts.set_item("strings", rep.counts.strings)?;
    counts.set_item("classes", rep.counts.classes)?;
    counts.set_item("external_classes", rep.counts.external_classes)?;
    counts.set_item("methods", rep.counts.methods)?;
    counts.set_item("methods_with_body", rep.counts.methods_with_body)?;
    counts.set_item("fields", rep.counts.fields)?;
    counts.set_item("literal_arrays", rep.counts.literal_arrays)?;
    counts.set_item("entity_index_entries", rep.counts.entity_index_entries)?;
    counts.set_item("debug_infos", rep.counts.debug_infos)?;
    counts.set_item("lossy_strings", rep.counts.lossy_strings)?;
    if let Some(hbc) = &rep.counts.hbc {
        let hd = PyDict::new(py);
        hd.set_item("reg_exps", hbc.reg_exps)?;
        hd.set_item("bigints", hbc.bigints)?;
        hd.set_item("cjs_modules", hbc.cjs_modules)?;
        hd.set_item("function_sources", hbc.function_sources)?;
        hd.set_item("v98_variant", hbc.v98_variant)?;
        hd.set_item("obj_shape_tables", hbc.obj_shape_tables)?;
        hd.set_item("string_switch_imms", hbc.string_switch_imms)?;
        hd.set_item("footer_sha1", &hbc.footer_sha1)?;
        counts.set_item("hbc", hd)?;
    } else {
        counts.set_item("hbc", py.None())?;
    }
    out.set_item("counts", counts)?;

    if let Some(v) = rep.verify {
        let vd = PyDict::new(py);
        vd.set_item("methods_checked", v.methods_checked)?;
        vd.set_item("instructions_decoded", v.instructions_decoded)?;
        vd.set_item("verdict", v.verdict)?;
        out.set_item("verify", vd)?;
    } else {
        out.set_item("verify", py.None())?;
    }
    Ok(out)
}

/// Disassemble an `.abc` (to pandasm `.pa` bytes) or `.hbc` (to Hermes `.hasm`
/// bytes), releasing the GIL during disassembly.
#[pyfunction]
#[pyo3(signature = (data, source_name = "input.abc", module = None))]
fn disassemble_bytes<'py>(
    py: Python<'py>,
    data: PyBackedBytes,
    source_name: &str,
    module: Option<&str>,
) -> PyResult<Bound<'py, PyBytes>> {
    let source = source_name.to_owned();
    let mod_sel = module.map(str::to_owned);
    let raw = py
        .allow_threads(move || {
            let m = load_selected_one(&data, &source, mod_sel.as_deref())?;
            ::erek::pipeline::dis::disassemble_owned(m, ExecOptions::default(), &mut NoopObserver)
        })
        .map_err(to_py_err)?;
    Ok(PyBytes::new(py, &raw))
}

/// Assemble dynamic (`.language ECMAScript`) or static ArkTS 1.2 (`.language eTS`,
/// `0.0.0.6`–`0.1.0.7`) pandasm `.pa` text bytes into an `.abc` container.
#[pyfunction]
#[pyo3(signature = (pa, source_name = "input.pa", version = None, check = true))]
fn assemble_pa<'py>(
    py: Python<'py>,
    pa: PyBackedBytes,
    source_name: &str,
    version: Option<&str>,
    check: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let parsed_ver = version
        .map(parse_abc_version_str)
        .transpose()
        .map_err(to_py_err)?;
    let source = source_name.to_owned();
    let abc_bytes = py
        .allow_threads(move || ::erek::pipeline::asm::assemble(&pa, &source, parsed_ver, check))
        .map_err(to_py_err)?;
    Ok(PyBytes::new(py, &abc_bytes))
}

/// Decompile an `.abc`, `.hbc`, or ZIP container module to JavaScript / TypeScript /
/// ArkTS (`str`, or `dict[str, str]` when `split_modules=True`), optionally
/// restoring OpenHarmony `arkguard` symbols & paths from `name_cache` (`str | bytes`).
#[pyfunction]
#[pyo3(signature = (
    data,
    source_name = "input.abc",
    ts = false,
    line_anchors = false,
    call_entry = false,
    arkui = false,
    split_modules = false,
    module = None,
    jobs = None,
    name_cache = None,
    guard_comments = false
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keyword options mirror DecompileOptions, module selector, jobs, and name_cache"
)]
fn decompile_bytes<'py>(
    py: Python<'py>,
    data: PyBackedBytes,
    source_name: &str,
    ts: bool,
    line_anchors: bool,
    call_entry: bool,
    arkui: bool,
    split_modules: bool,
    module: Option<&str>,
    jobs: Option<usize>,
    name_cache: Option<&Bound<'py, PyAny>>,
    guard_comments: bool,
) -> PyResult<PyObject> {
    let opts = DecompileOptions {
        ts,
        line_anchors,
        call_entry,
        arkui,
        guard_comments,
        ..DecompileOptions::default()
    };
    let raw_nc = extract_raw_name_cache(name_cache)?;
    let source = source_name.to_owned();
    let mod_sel = module.map(str::to_owned);
    if split_modules {
        let split = py
            .allow_threads(move || {
                let nc = parse_raw_name_cache(raw_nc)?;
                let opts = opts.with_name_cache(nc);
                let m = load_selected_one(&data, &source, mod_sel.as_deref())?;
                PoolConfig::run_with_jobs(jobs, || {
                    ::erek::pipeline::decompile::decompile_split_owned(
                        m,
                        opts,
                        ExecOptions::default(),
                        &mut NoopObserver,
                    )
                })
            })
            .map_err(to_py_err)?;
        let out = PyDict::new(py);
        for sf in split.files {
            out.set_item(sf.rel_path, sf.text)?;
        }
        Ok(out.into_any().unbind())
    } else {
        let dec = py
            .allow_threads(move || {
                let nc = parse_raw_name_cache(raw_nc)?;
                let opts = opts.with_name_cache(nc);
                let m = load_selected_one(&data, &source, mod_sel.as_deref())?;
                PoolConfig::run_with_jobs(jobs, || {
                    ::erek::pipeline::decompile::decompile_owned(
                        m,
                        opts,
                        ExecOptions::default(),
                        &mut NoopObserver,
                    )
                })
            })
            .map_err(to_py_err)?;
        Ok(PyString::new(py, &dec.text).into_any().unbind())
    }
}

/// Run structural call-graph, dominator, and optional Rung-2 pointer analysis
/// on an `.abc`, `.hbc`, or ZIP container module, optionally symbolicating
/// OpenHarmony `arkguard` function names from `name_cache` (`str | bytes`).
#[pyfunction]
#[pyo3(signature = (
    data,
    source_name = "input.abc",
    callgraph = false,
    dominators = false,
    alias_rung = 0,
    pta_budget = None,
    module = None,
    jobs = None,
    name_cache = None
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keyword options mirror AnalyzeOptions, module selector, jobs, and name_cache"
)]
fn analyze_bytes<'py>(
    py: Python<'py>,
    data: PyBackedBytes,
    source_name: &str,
    callgraph: bool,
    dominators: bool,
    alias_rung: u8,
    pta_budget: Option<usize>,
    module: Option<&str>,
    jobs: Option<usize>,
    name_cache: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = AnalyzeOptions {
        callgraph,
        dominators,
        alias_rung,
        pta_budget,
        name_cache: None,
    };
    let raw_nc = extract_raw_name_cache(name_cache)?;
    let source = source_name.to_owned();
    let mod_sel = module.map(str::to_owned);
    let rep: AnalyzeReport = py
        .allow_threads(move || {
            let nc = parse_raw_name_cache(raw_nc)?;
            let opts = opts.with_name_cache(nc);
            let m = load_selected_one(&data, &source, mod_sel.as_deref())?;
            PoolConfig::run_with_jobs(jobs, || {
                ::erek::pipeline::analyze::report_owned(
                    m,
                    opts,
                    ExecOptions::default(),
                    &mut NoopObserver,
                )
            })
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("module", &rep.module)?;
    out.set_item("provenance", &rep.provenance)?;
    out.set_item("input_bytes", rep.input_bytes)?;

    let summary = PyDict::new(py);
    summary.set_item("functions", rep.summary.functions)?;
    summary.set_item("external_functions", rep.summary.external_functions)?;
    summary.set_item("blocks", rep.summary.blocks)?;
    summary.set_item("instructions", rep.summary.instructions)?;
    summary.set_item("call_sites", rep.summary.call_sites)?;
    summary.set_item("entry", &rep.summary.entry)?;
    let res = PyDict::new(py);
    res.set_item(
        "resolved_internal",
        rep.summary.resolution.resolved_internal,
    )?;
    res.set_item(
        "resolved_external",
        rep.summary.resolution.resolved_external,
    )?;
    res.set_item("resolved_mixed", rep.summary.resolution.resolved_mixed)?;
    res.set_item("unknown", rep.summary.resolution.unknown)?;
    summary.set_item("resolution", res)?;
    out.set_item("summary", summary)?;

    if let Some(pta) = rep.pta {
        let pd = PyDict::new(py);
        pd.set_item("alias_rung_used", pta.alias_rung_used)?;
        pd.set_item("activations", pta.activations)?;
        pd.set_item("facts", pta.facts)?;
        pd.set_item("flow_edges", pta.flow_edges)?;
        pd.set_item("call_edges_resolved", pta.call_edges_resolved)?;
        pd.set_item("call_sites_partial", pta.call_sites_partial)?;
        pd.set_item("env_rounds", pta.env_rounds)?;
        pd.set_item("collapsed_0cfa_funcs", pta.collapsed_0cfa_funcs)?;
        pd.set_item("capped", pta.capped)?;
        pd.set_item("root_sliced", pta.root_sliced)?;
        out.set_item("pta", pd)?;
    } else {
        out.set_item("pta", py.None())?;
    }

    if let Some(cg) = rep.callgraph {
        let fn_list = PyList::empty(py);
        for f in cg.functions {
            let fd = PyDict::new(py);
            fd.set_item("function_index", f.function_index)?;
            fd.set_item("function", f.function)?;
            let sites = PyList::empty(py);
            for s in f.sites {
                let sd = PyDict::new(py);
                sd.set_item("inst", s.inst)?;
                sd.set_item("kind", s.kind)?;
                sd.set_item("edge_kind", s.edge_kind)?;
                sd.set_item("resolution_complete", s.resolution_complete)?;
                let targets = PyList::empty(py);
                for t in s.targets {
                    let td = PyDict::new(py);
                    td.set_item("index", t.index)?;
                    td.set_item("name", t.name)?;
                    td.set_item("external", t.external)?;
                    targets.append(td)?;
                }
                sd.set_item("targets", targets)?;
                sites.append(sd)?;
            }
            fd.set_item("sites", sites)?;
            fn_list.append(fd)?;
        }
        let cgd = PyDict::new(py);
        cgd.set_item("functions", fn_list)?;
        out.set_item("callgraph", cgd)?;
    } else {
        out.set_item("callgraph", py.None())?;
    }

    if let Some(doms) = rep.dominators {
        let dom_list = PyList::empty(py);
        for tree in doms {
            let td = PyDict::new(py);
            td.set_item("function_index", tree.function_index)?;
            td.set_item("function", tree.function)?;
            td.set_item("blocks", tree.blocks)?;
            td.set_item("reachable", tree.reachable)?;
            let nodes = PyList::empty(py);
            for n in tree.nodes {
                let nd = PyDict::new(py);
                nd.set_item("block", n.block)?;
                nd.set_item("idom", n.idom)?;
                nd.set_item("depth", n.depth)?;
                nodes.append(nd)?;
            }
            td.set_item("nodes", nodes)?;
            dom_list.append(td)?;
        }
        out.set_item("dominators", dom_list)?;
    } else {
        out.set_item("dominators", py.None())?;
    }

    Ok(out)
}

/// Run IFDS interprocedural taint analysis over `.abc`, `.hbc`, or multi-module /
/// hybrid RNOH ZIP containers (`preset="ohos" | "rn" | "rnoh"` and/or `config_toml`),
/// optionally symbolicating OpenHarmony `arkguard` function & property names from
/// `name_cache` (`str | bytes`).
///
/// When `module` is `None` on a multi-module container, all modules in the
/// archive are linked (including hybrid RNOH `.abc` + `.hbc` bridge pairing);
/// pass `module="<name>"` to analyze a single named module.
#[pyfunction]
#[pyo3(signature = (
    data,
    source_name = "input.abc",
    preset = None,
    config_toml = None,
    alias_rung = None,
    pta_budget = None,
    ifds_budget = None,
    module = None,
    jobs = None,
    name_cache = None
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keyword options cover preset, TOML rules, budgets, module selector, jobs, and name_cache"
)]
fn taint_bytes<'py>(
    py: Python<'py>,
    data: PyBackedBytes,
    source_name: &str,
    preset: Option<&str>,
    config_toml: Option<&str>,
    alias_rung: Option<u8>,
    pta_budget: Option<usize>,
    ifds_budget: Option<usize>,
    module: Option<&str>,
    jobs: Option<usize>,
    name_cache: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if preset.is_none() && config_toml.is_none() {
        return Err(to_py_err(ErekError::user(
            "taint_bytes requires at least one of `preset` (\"ohos\", \"rn\", \"rnoh\") or `config_toml`",
        )));
    }
    let raw_nc = extract_raw_name_cache(name_cache)?;
    let mut cfg = match config_toml {
        Some(toml_text) => preset::parse_taint_toml(toml_text).map_err(to_py_err)?,
        None => ::erek::taint::TaintConfig::default(),
    };
    if let Some(p) = preset {
        preset::apply_preset_by_name(&mut cfg, p).map_err(to_py_err)?;
    }
    if let Some(r) = alias_rung {
        cfg.alias_rung = r;
    }
    if let Some(b) = pta_budget {
        cfg.pta_step_budget = Some(b);
    }
    if let Some(b) = ifds_budget {
        cfg.ifds_step_budget = Some(b);
    }
    if pta_budget.is_some() && cfg.alias_rung < 2 {
        return Err(to_py_err(ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidConfig,
            format!(
                "pta_budget requires alias_rung == 2, got effective alias_rung {}",
                cfg.alias_rung
            ),
        )));
    }

    let source = source_name.to_owned();
    let mod_sel = module.map(str::to_owned);
    let rep: TaintPipelineReport = py
        .allow_threads(move || {
            let nc = parse_raw_name_cache(raw_nc)?;
            let taint_opts = TaintOptions::new(cfg).with_name_cache(nc);
            let selection = match mod_sel.as_deref() {
                Some(name) => ModuleSelection::Named(name),
                None if input::is_container(&data) => ModuleSelection::All,
                None => ModuleSelection::Single,
            };
            let modules = input::load_bytes(&data, &source, selection)?;
            PoolConfig::run_with_jobs(jobs, || {
                ::erek::pipeline::taint::report_linked_owned(
                    modules,
                    &taint_opts,
                    ExecOptions::default(),
                    &mut NoopObserver,
                )
            })
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("module", &rep.module)?;
    out.set_item("provenance", &rep.provenance)?;
    out.set_item("alias_rung_used", rep.alias_rung_used)?;
    out.set_item("pta_root_sliced", rep.pta_root_sliced)?;
    out.set_item("path_edges", rep.path_edges)?;
    out.set_item("gap_sites_resolved", rep.gap_sites_resolved)?;
    out.set_item("gap_sites_unresolved", rep.gap_sites_unresolved)?;
    out.set_item("ifds_steps", rep.ifds_steps)?;
    out.set_item("ifds_capped", rep.ifds_capped)?;

    let hits = PyList::empty(py);
    for h in rep.hits {
        let hd = PyDict::new(py);
        hd.set_item("sink", h.sink)?;
        hd.set_item("call", h.call)?;
        hd.set_item("location", loc_to_py(py, h.location)?)?;
        hd.set_item("position", h.position)?;
        hd.set_item("fact", h.fact)?;
        let seed = PyDict::new(py);
        seed.set_item("function", h.seed.function)?;
        seed.set_item("function_name", h.seed.function_name)?;
        seed.set_item("fact", h.seed.fact)?;
        hd.set_item("seed", seed)?;
        let path = PyList::empty(py);
        for step in h.path {
            let sd = PyDict::new(py);
            sd.set_item("inst", step.inst)?;
            sd.set_item("location", loc_to_py(py, step.location)?)?;
            sd.set_item("op", step.op)?;
            path.append(sd)?;
        }
        hd.set_item("path", path)?;
        hits.append(hd)?;
    }
    out.set_item("hits", hits)?;

    let stats = PyDict::new(py);
    stats.set_item("lookups", rep.stats.lookups)?;
    stats.set_item("negative_cache_hits", rep.stats.negative_cache_hits)?;
    stats.set_item("sites_body_step", rep.stats.sites_body_step)?;
    stats.set_item("sites_native_keep", rep.stats.sites_native_keep)?;
    stats.set_item("sites_unknown", rep.stats.sites_unknown)?;
    out.set_item("stats", stats)?;
    out.set_item("summary_hits", rep.summary_hits)?;
    out.set_item("summary_misses", rep.summary_misses)?;
    Ok(out)
}

/// Rewrite a dynamic or static ArkTS 1.2 `.abc` (`0.0.0.6`–`0.1.0.7`, `9.0.0.0`–`24.0.0.0`)
/// or `.hbc` (`v84`–`v99` -> `v99`) module through `decode -> lift -> [opt] -> lower -> encode`
/// in memory.
#[pyfunction]
#[pyo3(signature = (data, source_name = "input.abc", optimize = false, check = true, module = None, jobs = None))]
fn rewrite_bytes<'py>(
    py: Python<'py>,
    data: PyBackedBytes,
    source_name: &str,
    optimize: bool,
    check: bool,
    module: Option<&str>,
    jobs: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = RewriteOptions { optimize, check };
    let source = source_name.to_owned();
    let mod_sel = module.map(str::to_owned);
    let rw = py
        .allow_threads(move || {
            let m = load_selected_one(&data, &source, mod_sel.as_deref())?;
            PoolConfig::run_with_jobs(jobs, || {
                ::erek::pipeline::rewrite::rewrite_owned(m, opts, &mut NoopObserver)
            })
        })
        .map_err(to_py_err)?;

    let kind = match rw.kind {
        pkg::BytecodeKind::Abc => "abc",
        pkg::BytecodeKind::Hbc => "hbc",
        pkg::BytecodeKind::HbcDelta => "hbc_delta",
    };
    let stats = PyDict::new(py);
    stats.set_item("methods", rw.stats.methods)?;
    stats.set_item("lowered", rw.stats.lowered)?;
    stats.set_item("input_instructions", rw.stats.input_instructions)?;
    stats.set_item("output_instructions", rw.stats.output_instructions)?;
    stats.set_item("optimized_changed", rw.stats.optimized_changed)?;

    let out = PyDict::new(py);
    out.set_item("name", rw.name)?;
    out.set_item("kind", kind)?;
    out.set_item("provenance", rw.provenance)?;
    out.set_item("data", PyBytes::new(py, &rw.abc))?;
    out.set_item("stats", stats)?;
    Ok(out)
}

/// Native Rust extension module for `erek`.
#[pymodule]
fn erek(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let pep440_version = env!("CARGO_PKG_VERSION")
        .replace("-alpha.", "a")
        .replace("-beta.", "b")
        .replace("-rc.", "rc");
    m.add("__version__", pep440_version)?;
    m.add_function(wrap_pyfunction!(classify_payload, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_zip_entries, m)?)?;
    m.add_function(wrap_pyfunction!(extract_abc_modules, m)?)?;
    m.add_function(wrap_pyfunction!(extract_pkg_modules, m)?)?;
    m.add_function(wrap_pyfunction!(decode_abc_bytecode, m)?)?;
    m.add_function(wrap_pyfunction!(decode_hbc_bytecode, m)?)?;
    m.add_function(wrap_pyfunction!(info_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(disassemble_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_pa, m)?)?;
    m.add_function(wrap_pyfunction!(decompile_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(taint_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(rewrite_bytes, m)?)?;
    Ok(())
}
