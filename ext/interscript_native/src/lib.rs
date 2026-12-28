//! The native Python binding for the interscript engine (PyO3).
//!
//! The package's native engine: the interscript-rs core as a cargo
//! dependency (`interscript`, pinned by `Cargo.lock`) behind the same
//! engine the C ABI and the `.wasm` module wrap. `interscript.native` is
//! the Python-side host over this module (`src/interscript/native/`).
//!
//! Python surface (module `interscript._native`):
//!
//! ```python
//! from interscript import _native
//!
//! engine = _native.Engine()
//! engine.load_map("iso-rus-Cyrl-Latn-9-1995", source)   # ISC source
//! engine.transliterate("iso-rus-Cyrl-Latn-9-1995", "Кириллица")
//! _native.version()
//! ```
//!
//! Every refusal is the engine's own text in a typed exception
//! (`ParseError`, `MapNotFoundError`, ... under `InterscriptError`).
//!
//! No `unsafe`: the engine keeps its parsed documents behind `Rc`, so it
//! is not `Send` and the class is declared `unsendable` — an engine
//! reached from another thread panics instead of racing. One engine per
//! thread is the contract (the wasm host's, too).

use std::borrow::Cow;
use std::cell::RefCell;

use interscript_rs::{engine::LoadReport, engine::TestReport, Error, MapInfo};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

create_exception!(
    interscript._native,
    InterscriptError,
    PyException,
    "The engine refused a call."
);
create_exception!(
    interscript._native,
    ParseError,
    InterscriptError,
    "A map source did not parse."
);
create_exception!(
    interscript._native,
    MapNotFoundError,
    InterscriptError,
    "The map is not loaded in this engine."
);
create_exception!(
    interscript._native,
    DependencyCycleError,
    InterscriptError,
    "A dependency chain closed on itself."
);
create_exception!(
    interscript._native,
    UnsupportedError,
    InterscriptError,
    "The map uses a construct the engine does not implement."
);
create_exception!(
    interscript._native,
    MapLogicError,
    InterscriptError,
    "A semantic error in the map."
);
create_exception!(
    interscript._native,
    ModelError,
    InterscriptError,
    "An IMF v1 artifact / registry error."
);
create_exception!(
    interscript._native,
    IoError,
    InterscriptError,
    "A filesystem / IO failure."
);

/// The engine's error as the typed exception of its kind, the message
/// verbatim — the same text the C ABI reports through `iscrs_last_error`.
fn to_py(error: Error) -> PyErr {
    let message = error.to_string();
    match error {
        Error::Parse { .. } => ParseError::new_err(message),
        Error::MapNotFound(_) => MapNotFoundError::new_err(message),
        Error::DependencyCycle(_) => DependencyCycleError::new_err(message),
        Error::Unsupported(_) => UnsupportedError::new_err(message),
        Error::MapLogic(_) => MapLogicError::new_err(message),
        Error::Model(_) => ModelError::new_err(message),
        Error::Io(_) => IoError::new_err(message),
    }
}

/// A source handed to the engine as `str` or `bytes`: bytes are decoded
/// with U+FFFD in place of invalid sequences — the engine's own contract
/// (the C ABI's `input_str`), so a stray byte reaches the engine as a
/// parse verdict instead of a decode error here.
fn source_text(source: Borrowed<'_, '_, PyAny>) -> PyResult<String> {
    if let Ok(text) = source.cast::<PyString>() {
        return text.to_cow().map(Cow::into_owned);
    }
    if let Ok(bytes) = source.cast::<PyBytes>() {
        return Ok(String::from_utf8_lossy(bytes.as_bytes()).into_owned());
    }
    Err(PyTypeError::new_err("a map source must be str or bytes"))
}

/// `MapInfo` with the keys the C ABI's JSON has.
fn map_info(py: Python<'_>, info: &MapInfo) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &info.name)?;
    dict.set_item("system_code", &info.system_code)?;
    dict.set_item("stages", info.stages.as_slice())?;
    dict.set_item("rulesets", info.rulesets.as_slice())?;
    dict.set_item("dependencies", info.dependencies.as_slice())?;
    dict.set_item("languages", info.languages.as_slice())?;
    dict.set_item("tests", info.tests)?;
    Ok(dict.unbind())
}

/// An embedded-test run: `{passed, failed, failures}`.
fn test_report(py: Python<'_>, report: &TestReport) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("passed", report.passed)?;
    dict.set_item("failed", report.failed)?;
    dict.set_item("failures", report.failures.as_slice())?;
    Ok(dict.unbind())
}

/// A bundle load's `LoadReport` in the C ABI's JSON shape: the maps that
/// built as `MapInfo` dicts, the maps that did not as `[name, message]`.
fn load_report(py: Python<'_>, report: &LoadReport) -> PyResult<Py<PyDict>> {
    let loaded = PyList::empty(py);
    for info in &report.loaded {
        loaded.append(map_info(py, info)?)?;
    }
    let failed = PyList::empty(py);
    for (name, message) in &report.failed {
        failed.append(PyList::new(py, [name.as_str(), message.as_str()])?)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("loaded", loaded)?;
    dict.set_item("failed", failed)?;
    Ok(dict.unbind())
}

/// One engine over the sources loaded into it: the maps are parsed and
/// built here, the same bytes `iscrs` parses. An engine shares nothing
/// with any other and belongs to the thread that created it.
#[pyclass(module = "interscript._native", unsendable)]
struct Engine(RefCell<interscript_rs::Engine>);

#[pymethods]
impl Engine {
    #[new]
    fn new() -> Self {
        Engine(RefCell::new(interscript_rs::Engine::new()))
    }

    /// Load one ISC source under ``name``. Its dependencies must already
    /// be loaded (the error names every one that is not); loading an
    /// existing name replaces it. Returns the map's ``MapInfo``.
    fn load_map(
        &self,
        py: Python<'_>,
        name: &str,
        source: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        let source = source_text(source.as_borrowed())?;
        let info = self.0.borrow_mut().load_map(name, &source).map_err(to_py)?;
        map_info(py, &info)
    }

    /// Load a bundle document (``{"format": "interscript-isc-bundle",
    /// "version": 1, "maps": {name: source}}`` as JSON). Per-map
    /// tolerant: only a malformed document raises; a map that cannot
    /// build fails itself and its importers and is named in the report.
    fn load_bundle(&self, py: Python<'_>, document: &Bound<'_, PyAny>) -> PyResult<Py<PyDict>> {
        let document = source_text(document.as_borrowed())?;
        let report = self
            .0
            .borrow_mut()
            .load_bundle_json(&document)
            .map_err(to_py)?;
        load_report(py, &report)
    }

    /// Run ``name``'s ``main`` stage; ``language`` selects one of the
    /// map's declared languages (an undeclared one leaves every guard inert).
    #[pyo3(signature = (name, text, language = None))]
    fn transliterate(&self, name: &str, text: &str, language: Option<&str>) -> PyResult<String> {
        self.0
            .borrow()
            .transliterate_lang(name, text, language)
            .map_err(to_py)
    }

    /// Run one named stage of ``name``.
    #[pyo3(signature = (name, stage, text, language = None))]
    fn transliterate_stage(
        &self,
        name: &str,
        stage: &str,
        text: &str,
        language: Option<&str>,
    ) -> PyResult<String> {
        self.0
            .borrow()
            .transliterate_stage(name, stage, text, language)
            .map_err(to_py)
    }

    /// ``Interscript.transliterate_each``: every combination of the
    /// to-side ``any(...)`` alternatives, in the engine's enumeration
    /// order (the first choice varies slowest).
    #[pyo3(signature = (name, text, language = None))]
    fn transliterate_each(
        &self,
        name: &str,
        text: &str,
        language: Option<&str>,
    ) -> PyResult<Vec<String>> {
        let mut out = Vec::new();
        self.0
            .borrow()
            .transliterate_each_stage(name, "main", text, language, &mut |s| {
                out.push(s.to_string())
            })
            .map_err(to_py)?;
        Ok(out)
    }

    /// The map's own embedded tests: ``{passed, failed, failures}``.
    fn run_map_tests(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyDict>> {
        let report = self.0.borrow().run_tests(name).map_err(to_py)?;
        test_report(py, &report)
    }

    /// ``MapInfo`` of a loaded map, or ``None`` when it is not loaded.
    fn map_info(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyDict>>> {
        match self.0.borrow().info(name) {
            Some(info) => Ok(Some(map_info(py, &info)?)),
            None => Ok(None),
        }
    }

    fn map_names(&self) -> Vec<String> {
        self.0.borrow().map_names()
    }

    fn map_count(&self) -> usize {
        self.0.borrow().len()
    }

    fn has_map(&self, name: &str) -> bool {
        self.0.borrow().contains(name)
    }
}

/// The engine's version, not this crate's: it is what the C ABI and the
/// wasm facade report, so every host of the engine names the same thing.
#[pyfunction]
fn version() -> &'static str {
    interscript_rs::VERSION
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add("InterscriptError", m.py().get_type::<InterscriptError>())?;
    m.add("ParseError", m.py().get_type::<ParseError>())?;
    m.add("MapNotFoundError", m.py().get_type::<MapNotFoundError>())?;
    m.add(
        "DependencyCycleError",
        m.py().get_type::<DependencyCycleError>(),
    )?;
    m.add("UnsupportedError", m.py().get_type::<UnsupportedError>())?;
    m.add("MapLogicError", m.py().get_type::<MapLogicError>())?;
    m.add("ModelError", m.py().get_type::<ModelError>())?;
    m.add("IoError", m.py().get_type::<IoError>())?;
    Ok(())
}
