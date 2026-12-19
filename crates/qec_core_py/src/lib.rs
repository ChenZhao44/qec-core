//! `qec_core._core`: PyO3 bindings to `qec-gf2` and `qec-graph`.

use std::collections::BTreeMap;
use std::sync::Arc;

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString, PyType};
use qec_gf2::{reduce_in_place, BitMat, Gf2Error};
use qec_graph::{
    check_degrees, connected_components, count_four_cycles, degree_distribution,
    girth_bounded_cancellable, induced_subgraph, variable_degrees, CyclicParityCheck, FiniteGroup,
    GraphError, GroupAlgebraParityCheck, GroupBlock, Side, SparseParityCheck, TannerGraph,
    MAX_TABLE_ORDER,
};

type PyArray1I64<'py> = Bound<'py, PyArray1<i64>>;
type PyArray2U8<'py> = Bound<'py, PyArray2<u8>>;
type PyArray2U32<'py> = Bound<'py, PyArray2<u32>>;
type CsrLogicals<'py> = (
    usize,
    PyArray1I64<'py>,
    PyArray1I64<'py>,
    PyArray1I64<'py>,
    PyArray1I64<'py>,
);
type ComponentList = Vec<(Vec<usize>, Vec<usize>)>;
type DegreeDistribution = (BTreeMap<usize, usize>, BTreeMap<usize, usize>);
type SparseReduce<'py> = (
    Bound<'py, PyType>,
    (usize, usize, PyArray1I64<'py>, PyArray1I64<'py>),
    Option<Py<PyAny>>,
);
type CyclicReduce<'py> = (
    Bound<'py, PyType>,
    (Vec<Vec<Vec<i64>>>, usize),
    Option<Py<PyAny>>,
);
type GroupBlockTuple = (usize, usize, String, Vec<usize>);
type RawCyclicLift<'py> = (
    PyCyclicParityCheck,
    PyArray1I64<'py>,
    PyArray1I64<'py>,
    Vec<usize>,
    Vec<usize>,
    String,
    bool,
);
type GroupAlgebraReduce<'py> = (
    Py<PyAny>,
    (
        Bound<'py, PyType>,
        PyFiniteGroup,
        (usize, usize),
        Vec<GroupBlockTuple>,
        Option<Vec<usize>>,
    ),
    Option<Py<PyAny>>,
);
type FiniteGroupReduce<'py> = (
    Py<PyAny>,
    (Bound<'py, PyType>, String, Py<PyAny>),
    Option<Py<PyAny>>,
);

fn gf2_err_to_py(err: Gf2Error) -> PyErr {
    match err {
        Gf2Error::Memory(msg) => PyMemoryError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn graph_err_to_py(err: GraphError) -> PyErr {
    match err {
        GraphError::Index(msg) => PyIndexError::new_err(msg),
        GraphError::Memory(msg) => PyMemoryError::new_err(msg),
        GraphError::Shape(msg) | GraphError::Value(msg) => PyValueError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn slice_to_i64_array<'py>(py: Python<'py>, slice: &[usize]) -> PyArray1I64<'py> {
    Array1::from_iter(slice.iter().map(|&x| x as i64)).into_pyarray(py)
}

fn range_err(as_index: bool, msg: String) -> PyErr {
    if as_index {
        PyIndexError::new_err(msg)
    } else {
        PyValueError::new_err(msg)
    }
}

fn extract_nonneg_usize(obj: &Bound<'_, PyAny>, name: &str, as_index: bool) -> PyResult<usize> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be an integer, not bool"
        )));
    }
    match obj.extract::<i128>() {
        Ok(v) if v < 0 => Err(range_err(
            as_index,
            format!("{name} must be nonnegative, got {v}"),
        )),
        Ok(v) => {
            usize::try_from(v).map_err(|_| range_err(as_index, format!("{name} out of range: {v}")))
        }
        Err(err) => {
            if err.is_instance_of::<PyOverflowError>(obj.py()) {
                Err(range_err(as_index, format!("{name} out of range")))
            } else {
                Err(err)
            }
        }
    }
}

fn extract_i64_strict(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<i64> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be an integer, not bool"
        )));
    }
    obj.extract::<i64>().map_err(|err| {
        if err.is_instance_of::<PyOverflowError>(obj.py()) {
            PyValueError::new_err(format!("{name} out of i64 range"))
        } else {
            err
        }
    })
}

fn instance_dict_state(obj: &Bound<'_, PyAny>) -> PyResult<Option<Py<PyAny>>> {
    match obj.getattr("__dict__") {
        Ok(dict) => {
            if dict.is_truthy()? {
                Ok(Some(dict.unbind()))
            } else {
                Ok(None)
            }
        }
        Err(_) => Ok(None),
    }
}

fn try_alloc_usize_vec(len: usize) -> PyResult<Vec<usize>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err(format!("failed to allocate {len} indices")))?;
    Ok(out)
}

fn extract_usize_vec(obj: &Bound<'_, PyAny>, name: &str, as_index: bool) -> PyResult<Vec<usize>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a sequence of integers, not {}",
            obj.get_type().name()?
        )));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let view = arr.as_array();
        let mut out = try_alloc_usize_vec(view.len())?;
        for &v in view.iter() {
            if v < 0 {
                return Err(range_err(
                    as_index,
                    format!("{name} must be nonnegative, got {v}"),
                ));
            }
            out.push(
                usize::try_from(v)
                    .map_err(|_| range_err(as_index, format!("{name} out of range: {v}")))?,
            );
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let view = arr.as_array();
        let mut out = try_alloc_usize_vec(view.len())?;
        for &v in view.iter() {
            if v < 0 {
                return Err(range_err(
                    as_index,
                    format!("{name} must be nonnegative, got {v}"),
                ));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        let view = arr.as_array();
        let mut out = try_alloc_usize_vec(view.len())?;
        for &v in view.iter() {
            out.push(
                usize::try_from(v)
                    .map_err(|_| range_err(as_index, format!("{name} out of range: {v}")))?,
            );
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u32>>() {
        let view = arr.as_array();
        let mut out = try_alloc_usize_vec(view.len())?;
        for &v in view.iter() {
            out.push(v as usize);
        }
        return Ok(out);
    }

    let iter = obj.try_iter()?;
    let mut out = Vec::new();
    for item in iter {
        let item = item?;
        out.push(extract_nonneg_usize(&item, name, as_index)?);
    }
    Ok(out)
}

fn extract_check_to_vars(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "check_to_vars must be a sequence of integer sequences",
        ));
    }
    let mut rows = Vec::new();
    for row in obj.try_iter()? {
        let row = row?;
        rows.push(extract_usize_vec(&row, "variable index", true)?);
    }
    Ok(rows)
}

fn extract_data_bits(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "data_bits must be a 1D binary integer/bool sequence",
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
        let view = arr.as_array();
        let mut out = Vec::new();
        out.try_reserve_exact(view.len())
            .map_err(|_| PyMemoryError::new_err("failed to allocate data_bits"))?;
        out.extend(view.iter().map(|&b| b & 1));
        return Ok(out);
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        if item.is_instance_of::<PyBool>() {
            out.push(u8::from(item.extract::<bool>()?));
        } else {
            let v: i128 = item.extract()?;
            out.push((v & 1) as u8);
        }
    }
    Ok(out)
}

fn extract_blocks(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Vec<i64>>>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "blocks must be a 3D sequence of integer shifts",
        ));
    }
    let mut blocks = Vec::new();
    for row_obj in obj.try_iter()? {
        let row_obj = row_obj?;
        if row_obj.is_instance_of::<PyString>() || row_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(
                "blocks must be a 3D sequence of integer shifts",
            ));
        }
        let mut row = Vec::new();
        for cell_obj in row_obj.try_iter()? {
            let cell_obj = cell_obj?;
            if cell_obj.is_instance_of::<PyString>() || cell_obj.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(
                    "block shift list must be a sequence of integers",
                ));
            }
            let mut shifts = Vec::new();
            for shift_obj in cell_obj.try_iter()? {
                let shift_obj = shift_obj?;
                shifts.push(extract_i64_strict(&shift_obj, "circulant shift")?);
            }
            row.push(shifts);
        }
        blocks.push(row);
    }
    Ok(blocks)
}

fn instantiate_sparse_cls(
    py: Python<'_>,
    cls: &Bound<'_, PyType>,
    inner: SparseParityCheck,
) -> PyResult<Py<PyAny>> {
    let raw = Py::new(
        py,
        PySparseParityCheck {
            inner: Arc::new(inner),
        },
    )?;
    if cls.hasattr("_from_inner")? {
        return Ok(cls.call_method1("_from_inner", (raw,))?.unbind());
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("_inner", raw.bind(py))?;
    let obj = cls.call_method("__new__", (cls,), Some(&kwargs))?;
    let object_init = py
        .import("builtins")?
        .getattr("object")?
        .getattr("__init__")?;
    let cls_init = cls.getattr("__init__")?;
    if !cls_init.is(&object_init) {
        let borrowed = raw.borrow(py);
        let inner_ref = borrowed.inner.as_ref();
        obj.call_method1(
            "__init__",
            (
                inner_ref.num_checks(),
                inner_ref.num_variables(),
                slice_to_i64_array(py, inner_ref.check_offsets()),
                slice_to_i64_array(py, inner_ref.check_vars()),
            ),
        )?;
    }
    Ok(obj.unbind())
}

fn bitmat_from_py(a: &PyReadonlyArray2<'_, u8>) -> BitMat {
    let v = a.as_array();
    let (nrows, ncols) = v.dim();
    let mut m = BitMat::zeros(nrows, ncols);
    if nrows == 0 || ncols == 0 {
        return m;
    }
    if let Some(slice) = v.as_slice() {
        return BitMat::from_dense(nrows, ncols, slice);
    }
    for (r, row) in v.outer_iter().enumerate() {
        for (c, &b) in row.iter().enumerate() {
            if b & 1 != 0 {
                m.set(r, c);
            }
        }
    }
    m
}

fn bitmat_to_py<'py>(py: Python<'py>, m: &BitMat) -> PyArray2U8<'py> {
    Array2::from_shape_vec((m.nrows(), m.ncols()), m.to_dense())
        .expect("BitMat shape matches dense buffer")
        .into_pyarray(py)
}

fn check_rref_args(rref: &BitMat, pivots: &[usize], vecs: &BitMat) -> PyResult<()> {
    if pivots.len() > rref.nrows() {
        return Err(PyValueError::new_err("more pivots than RREF rows"));
    }
    if rref.ncols() != vecs.ncols() {
        return Err(PyValueError::new_err("column count mismatch"));
    }
    if pivots.iter().any(|&p| p >= vecs.ncols()) {
        return Err(PyValueError::new_err("pivot column out of range"));
    }
    Ok(())
}

/// Reduced row echelon form over GF(2): `(nonzero_rows, pivot_columns)`.
#[pyfunction]
fn gf2_rref<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, u8>,
) -> PyResult<(PyArray2U8<'py>, Vec<usize>)> {
    let m = bitmat_from_py(&a);
    let (r, piv) = py.detach(|| m.rref());
    Ok((bitmat_to_py(py, &r), piv))
}

/// Rank over GF(2).
#[pyfunction]
fn gf2_rank(py: Python<'_>, a: PyReadonlyArray2<'_, u8>) -> PyResult<usize> {
    let m = bitmat_from_py(&a);
    Ok(py.detach(|| m.rank()))
}

/// Rank over GF(2) directly from CSR arrays (duplicates within a row cancel mod 2).
#[pyfunction]
fn gf2_rank_csr(
    py: Python<'_>,
    nrows: &Bound<'_, PyAny>,
    ncols: &Bound<'_, PyAny>,
    indptr: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
) -> PyResult<usize> {
    let nrows = extract_nonneg_usize(nrows, "nrows", false)?;
    let ncols = extract_nonneg_usize(ncols, "ncols", false)?;
    let indptr = extract_usize_vec(indptr, "indptr", false)?;
    let indices = extract_usize_vec(indices, "indices", false)?;
    py.detach(|| {
        let m = BitMat::try_from_csr(nrows, ncols, &indptr, &indices)?;
        Ok(m.rank())
    })
    .map_err(gf2_err_to_py)
}

/// Binary matrix product `A @ B (mod 2)`.
#[pyfunction]
fn gf2_matmul<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, u8>,
    b: PyReadonlyArray2<'py, u8>,
) -> PyResult<PyArray2U8<'py>> {
    let am = bitmat_from_py(&a);
    let bm = bitmat_from_py(&b);
    let out = py.detach(|| am.matmul(&bm)).map_err(gf2_err_to_py)?;
    Ok(bitmat_to_py(py, &out))
}

/// Binary matrix product `A @ B^T (mod 2)`.
#[pyfunction]
fn gf2_matmul_transpose<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, u8>,
    b: PyReadonlyArray2<'py, u8>,
) -> PyResult<PyArray2U8<'py>> {
    let am = bitmat_from_py(&a);
    let bm = bitmat_from_py(&b);
    let out = py
        .detach(|| am.matmul_transpose(&bm))
        .map_err(gf2_err_to_py)?;
    Ok(bitmat_to_py(py, &out))
}

/// Binary symplectic inner product matrix between rows of `u` and `v`.
#[pyfunction]
fn gf2_symplectic_product<'py>(
    py: Python<'py>,
    u: PyReadonlyArray2<'py, u8>,
    v: PyReadonlyArray2<'py, u8>,
) -> PyResult<PyArray2U8<'py>> {
    let um = bitmat_from_py(&u);
    let vm = bitmat_from_py(&v);
    let out = py
        .detach(|| um.symplectic_product(&vm))
        .map_err(gf2_err_to_py)?;
    Ok(bitmat_to_py(py, &out))
}

/// Greedy symplectic Gram-Schmidt over GF(2) on a non-degenerate `2k x 2n` quotient basis.
#[pyfunction]
fn gf2_symplectic_gram_schmidt<'py>(
    py: Python<'py>,
    quotient: PyReadonlyArray2<'py, u8>,
) -> PyResult<(PyArray2U8<'py>, PyArray2U8<'py>)> {
    let qm = bitmat_from_py(&quotient);
    let (lx, lz) = py
        .detach(|| qm.symplectic_gram_schmidt())
        .map_err(gf2_err_to_py)?;
    Ok((bitmat_to_py(py, &lx), bitmat_to_py(py, &lz)))
}

/// Right-kernel basis over GF(2), one basis vector per row.
#[pyfunction]
fn gf2_kernel<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, u8>) -> PyResult<PyArray2U8<'py>> {
    let m = bitmat_from_py(&a);
    let k = py.detach(|| m.kernel());
    Ok(bitmat_to_py(py, &k))
}

/// Batch rowspace membership: for each row of `vecs`, whether it lies in the
/// rowspace described by `(rref_rows, pivots)`.
#[pyfunction]
fn gf2_in_rowspace(
    py: Python<'_>,
    rref_rows: PyReadonlyArray2<'_, u8>,
    pivots: Vec<usize>,
    vecs: PyReadonlyArray2<'_, u8>,
) -> PyResult<Vec<bool>> {
    let r = bitmat_from_py(&rref_rows);
    let mut v = bitmat_from_py(&vecs);
    check_rref_args(&r, &pivots, &v)?;
    Ok(py.detach(|| {
        (0..v.nrows())
            .map(|i| reduce_in_place(v.row_mut(i), &r, &pivots))
            .collect()
    }))
}

/// Batch coset reduction: residual of each row of `vecs` modulo `(rref_rows, pivots)`.
#[pyfunction]
fn gf2_reduce<'py>(
    py: Python<'py>,
    rref_rows: PyReadonlyArray2<'_, u8>,
    pivots: Vec<usize>,
    vecs: PyReadonlyArray2<'_, u8>,
) -> PyResult<PyArray2U8<'py>> {
    let r = bitmat_from_py(&rref_rows);
    let mut v = bitmat_from_py(&vecs);
    check_rref_args(&r, &pivots, &v)?;
    py.detach(|| {
        for i in 0..v.nrows() {
            reduce_in_place(v.row_mut(i), &r, &pivots);
        }
    });
    Ok(bitmat_to_py(py, &v))
}

/// Batch syndrome test: for each row `v` of `vecs`, whether `H @ v == 0 (mod 2)`.
#[pyfunction]
fn gf2_zero_syndrome(
    py: Python<'_>,
    h: PyReadonlyArray2<'_, u8>,
    vecs: PyReadonlyArray2<'_, u8>,
) -> PyResult<Vec<bool>> {
    let hm = bitmat_from_py(&h);
    let v = bitmat_from_py(&vecs);
    py.detach(|| hm.zero_syndrome(&v)).map_err(gf2_err_to_py)
}

/// Solve `A @ X = B (mod 2)` for a square invertible binary matrix `A`.
#[pyfunction]
fn gf2_solve_square<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, u8>,
    b: PyReadonlyArray2<'py, u8>,
) -> PyResult<PyArray2U8<'py>> {
    let am = bitmat_from_py(&a);
    let bm = bitmat_from_py(&b);
    let x = py.detach(|| am.solve_square(&bm)).map_err(gf2_err_to_py)?;
    Ok(bitmat_to_py(py, &x))
}

/// Basis of the quotient `ker(h_check) / rowspace(h_stab)` in RREF form.
#[pyfunction]
fn gf2_logical_basis<'py>(
    py: Python<'py>,
    h_check: PyReadonlyArray2<'py, u8>,
    h_stab: PyReadonlyArray2<'py, u8>,
) -> PyResult<PyArray2U8<'py>> {
    let hc = bitmat_from_py(&h_check);
    let hs = bitmat_from_py(&h_stab);
    let l = py
        .detach(|| BitMat::logical_basis(&hc, &hs))
        .map_err(gf2_err_to_py)?;
    Ok(bitmat_to_py(py, &l))
}

/// Canonical dual CSS logical operator bases `(Lx, Lz)` satisfying `Lx @ Lz^T == I_k (mod 2)`.
#[pyfunction]
fn gf2_css_logicals<'py>(
    py: Python<'py>,
    hx: PyReadonlyArray2<'py, u8>,
    hz: PyReadonlyArray2<'py, u8>,
) -> PyResult<(PyArray2U8<'py>, PyArray2U8<'py>)> {
    let hxm = bitmat_from_py(&hx);
    let hzm = bitmat_from_py(&hz);
    let (lx, lz) = py
        .detach(|| BitMat::css_logicals(&hxm, &hzm))
        .map_err(gf2_err_to_py)?;
    Ok((bitmat_to_py(py, &lx), bitmat_to_py(py, &lz)))
}

/// Canonical dual CSS logical operator bases `(Lx, Lz)` directly from CSR inputs to CSR outputs.
///
/// Returns `(k, lx_indptr, lx_indices, lz_indptr, lz_indices)` for shapes `(k, ncols)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gf2_css_logicals_csr<'py>(
    py: Python<'py>,
    nrows_x: &Bound<'py, PyAny>,
    ncols: &Bound<'py, PyAny>,
    indptr_x: &Bound<'py, PyAny>,
    indices_x: &Bound<'py, PyAny>,
    nrows_z: &Bound<'py, PyAny>,
    indptr_z: &Bound<'py, PyAny>,
    indices_z: &Bound<'py, PyAny>,
) -> PyResult<CsrLogicals<'py>> {
    let nrows_x = extract_nonneg_usize(nrows_x, "nrows_x", false)?;
    let ncols = extract_nonneg_usize(ncols, "ncols", false)?;
    let nrows_z = extract_nonneg_usize(nrows_z, "nrows_z", false)?;
    let indptr_x = extract_usize_vec(indptr_x, "indptr_x", false)?;
    let indices_x = extract_usize_vec(indices_x, "indices_x", false)?;
    let indptr_z = extract_usize_vec(indptr_z, "indptr_z", false)?;
    let indices_z = extract_usize_vec(indices_z, "indices_z", false)?;
    let (k, lx_ptr, lx_idx, lz_ptr, lz_idx) = py
        .detach(|| -> Result<_, Gf2Error> {
            let (lx, lz) = BitMat::css_logicals_from_csr(
                nrows_x, ncols, &indptr_x, &indices_x, nrows_z, &indptr_z, &indices_z,
            )?;
            let k = lx.nrows();
            let (lx_ptr, lx_idx) = lx.try_to_csr_parts()?;
            let (lz_ptr, lz_idx) = lz.try_to_csr_parts()?;
            Ok((k, lx_ptr, lx_idx, lz_ptr, lz_idx))
        })
        .map_err(gf2_err_to_py)?;
    Ok((
        k,
        slice_to_i64_array(py, &lx_ptr),
        slice_to_i64_array(py, &lx_idx),
        slice_to_i64_array(py, &lz_ptr),
        slice_to_i64_array(py, &lz_idx),
    ))
}

// ------------------------------------------------------------------ qec-graph

#[pyclass(name = "SparseParityCheck", module = "qec_core._core", subclass, eq)]
#[derive(Clone, PartialEq, Eq)]
struct PySparseParityCheck {
    inner: Arc<SparseParityCheck>,
}

#[pymethods]
impl PySparseParityCheck {
    #[new]
    #[pyo3(signature = (num_checks=None, num_variables=None, indptr=None, indices=None, data_bits=None, *, _inner=None))]
    fn new(
        num_checks: Option<&Bound<'_, PyAny>>,
        num_variables: Option<&Bound<'_, PyAny>>,
        indptr: Option<&Bound<'_, PyAny>>,
        indices: Option<&Bound<'_, PyAny>>,
        data_bits: Option<&Bound<'_, PyAny>>,
        _inner: Option<PyRef<'_, PySparseParityCheck>>,
    ) -> PyResult<Self> {
        if let Some(raw) = _inner {
            return Ok(Self {
                inner: Arc::clone(&raw.inner),
            });
        }
        let num_checks = extract_nonneg_usize(
            num_checks.ok_or_else(|| PyTypeError::new_err("missing argument 'num_checks'"))?,
            "num_checks",
            false,
        )?;
        let num_variables = extract_nonneg_usize(
            num_variables
                .ok_or_else(|| PyTypeError::new_err("missing argument 'num_variables'"))?,
            "num_variables",
            false,
        )?;
        let indptr = extract_usize_vec(
            indptr.ok_or_else(|| PyTypeError::new_err("missing argument 'indptr'"))?,
            "indptr",
            false,
        )?;
        let indices = extract_usize_vec(
            indices.ok_or_else(|| PyTypeError::new_err("missing argument 'indices'"))?,
            "indices",
            true,
        )?;
        let data_bits = match data_bits {
            Some(obj) => Some(extract_data_bits(obj)?),
            None => None,
        };
        let inner = SparseParityCheck::from_csr_binary(
            num_checks,
            num_variables,
            &indptr,
            &indices,
            data_bits.as_deref(),
        )
        .map_err(graph_err_to_py)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[classmethod]
    #[pyo3(signature = (num_checks, num_variables, indptr, indices, data_bits=None))]
    fn from_csc(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        num_checks: &Bound<'_, PyAny>,
        num_variables: &Bound<'_, PyAny>,
        indptr: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        data_bits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let num_checks = extract_nonneg_usize(num_checks, "num_checks", false)?;
        let num_variables = extract_nonneg_usize(num_variables, "num_variables", false)?;
        let indptr = extract_usize_vec(indptr, "indptr", false)?;
        let indices = extract_usize_vec(indices, "indices", true)?;
        let data_bits = match data_bits {
            Some(obj) => Some(extract_data_bits(obj)?),
            None => None,
        };
        let inner = py
            .detach(|| {
                SparseParityCheck::from_csc_binary(
                    num_checks,
                    num_variables,
                    &indptr,
                    &indices,
                    data_bits.as_deref(),
                )
            })
            .map_err(graph_err_to_py)?;
        instantiate_sparse_cls(py, cls, inner)
    }

    #[classmethod]
    fn from_check_to_vars(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        num_variables: &Bound<'_, PyAny>,
        check_to_vars: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let num_variables = extract_nonneg_usize(num_variables, "num_variables", false)?;
        let check_to_vars = extract_check_to_vars(check_to_vars)?;
        let inner = py
            .detach(|| SparseParityCheck::from_check_to_vars(num_variables, check_to_vars))
            .map_err(graph_err_to_py)?;
        instantiate_sparse_cls(py, cls, inner)
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.num_checks(), self.inner.num_variables())
    }

    #[getter]
    fn num_checks(&self) -> usize {
        self.inner.num_checks()
    }

    #[getter]
    fn num_variables(&self) -> usize {
        self.inner.num_variables()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    #[getter]
    fn max_check_degree(&self) -> usize {
        self.inner.max_check_degree()
    }

    #[getter]
    fn max_variable_degree(&self) -> usize {
        self.inner.max_variable_degree()
    }

    #[getter]
    fn check_offsets<'py>(&self, py: Python<'py>) -> PyArray1I64<'py> {
        slice_to_i64_array(py, self.inner.check_offsets())
    }

    #[getter]
    fn check_vars<'py>(&self, py: Python<'py>) -> PyArray1I64<'py> {
        slice_to_i64_array(py, self.inner.check_vars())
    }

    #[getter]
    fn variable_offsets<'py>(&self, py: Python<'py>) -> PyArray1I64<'py> {
        slice_to_i64_array(py, self.inner.variable_offsets())
    }

    #[getter]
    fn variable_checks<'py>(&self, py: Python<'py>) -> PyArray1I64<'py> {
        slice_to_i64_array(py, self.inner.variable_checks())
    }

    #[getter]
    fn edge_list(&self, py: Python<'_>) -> Vec<(usize, usize)> {
        let inner = Arc::clone(&self.inner);
        py.detach(|| {
            let mut edges = Vec::with_capacity(inner.num_edges());
            for c in 0..inner.num_checks() {
                for &v in inner.check_neighbors(c) {
                    edges.push((c, v));
                }
            }
            edges
        })
    }

    fn check_neighbors(&self, check: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let check = extract_nonneg_usize(check, "check index", true)?;
        if check >= self.inner.num_checks() {
            return Err(PyIndexError::new_err(format!(
                "check index {check} out of range for {} checks",
                self.inner.num_checks()
            )));
        }
        Ok(self.inner.check_neighbors(check).to_vec())
    }

    fn variable_neighbors(&self, variable: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let variable = extract_nonneg_usize(variable, "variable index", true)?;
        if variable >= self.inner.num_variables() {
            return Err(PyIndexError::new_err(format!(
                "variable index {variable} out of range for {} variables",
                self.inner.num_variables()
            )));
        }
        Ok(self.inner.variable_neighbors(variable).to_vec())
    }

    fn check_degrees(&self) -> Vec<usize> {
        check_degrees(self.inner.as_ref())
    }

    fn variable_degrees(&self) -> Vec<usize> {
        variable_degrees(self.inner.as_ref())
    }

    fn degree_distribution(&self) -> DegreeDistribution {
        degree_distribution(self.inner.as_ref())
    }

    fn connected_components(&self, py: Python<'_>) -> ComponentList {
        let inner = Arc::clone(&self.inner);
        py.detach(|| connected_components(inner.as_ref()))
    }

    fn induced_subgraph(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        checks: &Bound<'_, PyAny>,
        variables: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let checks = extract_usize_vec(checks, "check index", true)?;
        let variables = extract_usize_vec(variables, "variable index", true)?;
        let inner = Arc::clone(&slf.borrow().inner);
        let sub = py
            .detach(|| induced_subgraph(inner.as_ref(), &checks, &variables))
            .map_err(graph_err_to_py)?;
        instantiate_sparse_cls(py, &slf.get_type(), sub)
    }

    fn count_four_cycles(&self, py: Python<'_>) -> u128 {
        let inner = Arc::clone(&self.inner);
        py.detach(|| count_four_cycles(inner.as_ref()))
    }

    #[pyo3(signature = (max_girth=None))]
    fn girth(
        &self,
        py: Python<'_>,
        max_girth: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<usize>> {
        let limit = match max_girth {
            Some(obj) => Some(extract_nonneg_usize(obj, "max_girth", false)?),
            None => None,
        };
        let inner = Arc::clone(&self.inner);
        py.detach(|| {
            girth_bounded_cancellable(inner.as_ref(), limit, || {
                Python::attach(|py| py.check_signals())
            })
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<SparseReduce<'py>> {
        let state = instance_dict_state(slf.as_any())?;
        let borrowed = slf.borrow();
        let inner = borrowed.inner.as_ref();
        Ok((
            slf.get_type(),
            (
                inner.num_checks(),
                inner.num_variables(),
                slice_to_i64_array(py, inner.check_offsets()),
                slice_to_i64_array(py, inner.check_vars()),
            ),
            state,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "SparseParityCheck(num_checks={}, num_variables={}, num_edges={})",
            self.inner.num_checks(),
            self.inner.num_variables(),
            self.inner.num_edges(),
        )
    }
}

#[pyclass(name = "CyclicParityCheck", module = "qec_core._core", subclass, eq)]
#[derive(Clone, PartialEq, Eq)]
struct PyCyclicParityCheck {
    inner: Arc<CyclicParityCheck>,
}

#[pymethods]
impl PyCyclicParityCheck {
    #[new]
    #[pyo3(signature = (blocks=None, lift=None, *, _inner=None))]
    fn new(
        blocks: Option<&Bound<'_, PyAny>>,
        lift: Option<&Bound<'_, PyAny>>,
        _inner: Option<PyRef<'_, PyCyclicParityCheck>>,
    ) -> PyResult<Self> {
        if let Some(inner) = _inner {
            return Ok(Self {
                inner: Arc::clone(&inner.inner),
            });
        }
        let blocks = blocks.ok_or_else(|| PyTypeError::new_err("blocks is required"))?;
        let lift = lift.ok_or_else(|| PyTypeError::new_err("lift is required"))?;
        let blocks = extract_blocks(blocks)?;
        let lift = extract_nonneg_usize(lift, "lift", false)?;
        let inner = CyclicParityCheck::new(blocks, lift).map_err(graph_err_to_py)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.num_checks(), self.inner.num_variables())
    }

    #[getter]
    fn lift(&self) -> usize {
        self.inner.lift()
    }

    #[getter]
    fn blocks(&self) -> Vec<Vec<Vec<i64>>> {
        self.inner.base_blocks()
    }

    #[getter]
    fn num_checks(&self) -> usize {
        self.inner.num_checks()
    }

    #[getter]
    fn num_variables(&self) -> usize {
        self.inner.num_variables()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    #[getter]
    fn num_base_edges(&self) -> usize {
        self.inner.num_base_edges()
    }

    #[getter]
    fn max_check_degree(&self) -> usize {
        self.inner.max_check_degree()
    }

    #[getter]
    fn max_variable_degree(&self) -> usize {
        self.inner.max_variable_degree()
    }

    #[getter]
    fn check_offsets<'py>(&self, py: Python<'py>) -> PyArray1I64<'py> {
        slice_to_i64_array(py, self.inner.check_offsets())
    }

    #[getter]
    fn variable_offsets<'py>(&self, py: Python<'py>) -> PyArray1I64<'py> {
        slice_to_i64_array(py, self.inner.variable_offsets())
    }

    #[getter]
    fn edge_list(&self, py: Python<'_>) -> Vec<(usize, usize)> {
        let inner = Arc::clone(&self.inner);
        py.detach(|| {
            let mut edges = Vec::with_capacity(inner.num_edges());
            for c in 0..inner.num_checks() {
                for v in inner.check_variables(c) {
                    edges.push((c, v));
                }
            }
            edges
        })
    }

    fn check_neighbors(&self, check: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let check = extract_nonneg_usize(check, "check index", true)?;
        if check >= self.inner.num_checks() {
            return Err(PyIndexError::new_err(format!(
                "check index {check} out of range for {} checks",
                self.inner.num_checks()
            )));
        }
        Ok(self.inner.check_variables(check).collect())
    }

    fn variable_neighbors(&self, variable: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let variable = extract_nonneg_usize(variable, "variable index", true)?;
        if variable >= self.inner.num_variables() {
            return Err(PyIndexError::new_err(format!(
                "variable index {variable} out of range for {} variables",
                self.inner.num_variables()
            )));
        }
        Ok(self.inner.variable_checks_iter(variable).collect())
    }

    fn to_sparse(&self, py: Python<'_>) -> PyResult<PySparseParityCheck> {
        let inner = Arc::clone(&self.inner);
        let sparse = py.detach(|| inner.to_sparse()).map_err(graph_err_to_py)?;
        Ok(PySparseParityCheck {
            inner: Arc::new(sparse),
        })
    }

    fn check_degrees(&self) -> Vec<usize> {
        check_degrees(self.inner.as_ref())
    }

    fn variable_degrees(&self) -> Vec<usize> {
        variable_degrees(self.inner.as_ref())
    }

    fn degree_distribution(&self) -> DegreeDistribution {
        degree_distribution(self.inner.as_ref())
    }

    fn connected_components(&self, py: Python<'_>) -> ComponentList {
        let inner = Arc::clone(&self.inner);
        py.detach(|| connected_components(inner.as_ref()))
    }

    fn induced_subgraph(
        &self,
        py: Python<'_>,
        checks: &Bound<'_, PyAny>,
        variables: &Bound<'_, PyAny>,
    ) -> PyResult<PySparseParityCheck> {
        let checks = extract_usize_vec(checks, "check index", true)?;
        let variables = extract_usize_vec(variables, "variable index", true)?;
        let inner = Arc::clone(&self.inner);
        let sub = py
            .detach(|| induced_subgraph(inner.as_ref(), &checks, &variables))
            .map_err(graph_err_to_py)?;
        Ok(PySparseParityCheck {
            inner: Arc::new(sub),
        })
    }

    fn count_four_cycles(&self, py: Python<'_>) -> u128 {
        let inner = Arc::clone(&self.inner);
        py.detach(|| count_four_cycles(inner.as_ref()))
    }

    #[pyo3(signature = (max_girth=None))]
    fn girth(
        &self,
        py: Python<'_>,
        max_girth: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<usize>> {
        let limit = match max_girth {
            Some(obj) => Some(extract_nonneg_usize(obj, "max_girth", false)?),
            None => None,
        };
        let inner = Arc::clone(&self.inner);
        py.detach(|| {
            girth_bounded_cancellable(inner.as_ref(), limit, || {
                Python::attach(|py| py.check_signals())
            })
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<CyclicReduce<'py>> {
        let state = instance_dict_state(slf.as_any())?;
        let borrowed = slf.borrow();
        Ok((
            slf.get_type(),
            (borrowed.inner.base_blocks(), borrowed.inner.lift()),
            state,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "CyclicParityCheck(shape={:?}, lift={}, num_base_edges={})",
            self.shape(),
            self.inner.lift(),
            self.inner.num_base_edges(),
        )
    }
}

const MAX_PY_CONJUGACY_ORDER: usize = 65_536;

fn parse_side(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Side> {
    let s: String = obj
        .extract()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be 'L'/'left' or 'R'/'right'")))?;
    match s.to_ascii_lowercase().as_str() {
        "l" | "left" => Ok(Side::Left),
        "r" | "right" => Ok(Side::Right),
        _ => Err(PyValueError::new_err(format!(
            "invalid {name} {s:?}; expected 'L'/'left' or 'R'/'right'"
        ))),
    }
}

fn side_to_short(side: Side) -> String {
    match side {
        Side::Left => "L".to_owned(),
        Side::Right => "R".to_owned(),
    }
}

fn side_to_long(side: Side) -> String {
    match side {
        Side::Left => "left".to_owned(),
        Side::Right => "right".to_owned(),
    }
}

fn extract_mul_table_2d(obj: &Bound<'_, PyAny>) -> PyResult<(usize, Vec<u32>)> {
    macro_rules! try_signed {
        ($ty:ty) => {
            if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, $ty>>() {
                let view = arr.as_array();
                let (nrows, ncols) = view.dim();
                if nrows == 0 || nrows != ncols {
                    return Err(PyValueError::new_err(format!(
                        "mul_table must be a nonempty square 2D array, got shape ({nrows}, {ncols})"
                    )));
                }
                if nrows > MAX_TABLE_ORDER {
                    return Err(PyMemoryError::new_err(format!(
                        "group table order {nrows} exceeds maximum {MAX_TABLE_ORDER}"
                    )));
                }
                let mut out = Vec::new();
                out.try_reserve_exact(nrows * ncols)
                    .map_err(|_| PyMemoryError::new_err("failed to allocate mul_table"))?;
                for &v in view.iter() {
                    if v < 0 {
                        return Err(PyIndexError::new_err(format!(
                            "mul_table entry {v} must be nonnegative"
                        )));
                    }
                    let u = u32::try_from(v).map_err(|_| {
                        PyIndexError::new_err(format!("mul_table entry {v} out of range"))
                    })?;
                    out.push(u);
                }
                return Ok((nrows, out));
            }
        };
    }
    macro_rules! try_unsigned {
        ($ty:ty) => {
            if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, $ty>>() {
                let view = arr.as_array();
                let (nrows, ncols) = view.dim();
                if nrows == 0 || nrows != ncols {
                    return Err(PyValueError::new_err(format!(
                        "mul_table must be a nonempty square 2D array, got shape ({nrows}, {ncols})"
                    )));
                }
                if nrows > MAX_TABLE_ORDER {
                    return Err(PyMemoryError::new_err(format!(
                        "group table order {nrows} exceeds maximum {MAX_TABLE_ORDER}"
                    )));
                }
                let mut out = Vec::new();
                out.try_reserve_exact(nrows * ncols)
                    .map_err(|_| PyMemoryError::new_err("failed to allocate mul_table"))?;
                for &v in view.iter() {
                    let u = u32::try_from(v).map_err(|_| {
                        PyIndexError::new_err(format!("mul_table entry {v} out of range"))
                    })?;
                    out.push(u);
                }
                return Ok((nrows, out));
            }
        };
    }

    if obj.extract::<PyReadonlyArray2<'_, bool>>().is_ok() {
        return Err(PyTypeError::new_err(
            "mul_table must have integer dtype, not bool",
        ));
    }
    try_unsigned!(u32);
    try_signed!(i64);
    try_signed!(i32);
    try_unsigned!(u64);
    try_unsigned!(u16);
    try_signed!(i16);
    try_unsigned!(u8);
    try_signed!(i8);

    Err(PyTypeError::new_err(
        "mul_table must be a 2D integer numpy ndarray",
    ))
}

fn check_elem_index(group: &FiniteGroup, elem: usize) -> PyResult<usize> {
    let n = group.order();
    if elem >= n {
        return Err(PyIndexError::new_err(format!(
            "group element {elem} out of range 0..{n}"
        )));
    }
    Ok(elem)
}

#[pyclass(name = "FiniteGroup", module = "qec_core._core", subclass, eq)]
#[derive(Clone, PartialEq, Eq)]
struct PyFiniteGroup {
    inner: Arc<FiniteGroup>,
}

#[pymethods]
impl PyFiniteGroup {
    #[new]
    #[pyo3(signature = (*, _inner=None))]
    fn new(_inner: Option<PyRef<'_, PyFiniteGroup>>) -> PyResult<Self> {
        if let Some(inner) = _inner {
            return Ok(Self {
                inner: Arc::clone(&inner.inner),
            });
        }
        Err(PyTypeError::new_err(
            "use FiniteGroup.cyclic(), FiniteGroup.abelian(), or FiniteGroup.from_mul_table()",
        ))
    }

    #[classmethod]
    fn cyclic(cls: &Bound<'_, PyType>, order: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let order = extract_nonneg_usize(order, "order", false)?;
        let inner = FiniteGroup::cyclic(order).map_err(graph_err_to_py)?;
        Self::wrap_for_cls(cls, Arc::new(inner))
    }

    #[classmethod]
    fn abelian(cls: &Bound<'_, PyType>, moduli: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let moduli = extract_usize_vec(moduli, "moduli", false)?;
        let inner = FiniteGroup::abelian(&moduli).map_err(graph_err_to_py)?;
        Self::wrap_for_cls(cls, Arc::new(inner))
    }

    #[classmethod]
    fn from_mul_table(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        mul_table: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (order, table) = extract_mul_table_2d(mul_table)?;
        let inner = py
            .detach(|| FiniteGroup::from_mul_table(order, table))
            .map_err(graph_err_to_py)?;
        Self::wrap_for_cls(cls, Arc::new(inner))
    }

    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }

    #[getter]
    fn moduli(&self) -> Option<Vec<usize>> {
        self.inner.moduli().map(<[usize]>::to_vec)
    }

    #[getter]
    fn is_abelian(&self) -> bool {
        self.inner.is_abelian()
    }

    fn mul(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<usize> {
        let a = check_elem_index(&self.inner, extract_nonneg_usize(a, "a", true)?)?;
        let b = check_elem_index(&self.inner, extract_nonneg_usize(b, "b", true)?)?;
        Ok(self.inner.mul(a, b))
    }

    fn inv(&self, a: &Bound<'_, PyAny>) -> PyResult<usize> {
        let a = check_elem_index(&self.inner, extract_nonneg_usize(a, "a", true)?)?;
        Ok(self.inner.inv(a))
    }

    fn pow(&self, a: &Bound<'_, PyAny>, exp: &Bound<'_, PyAny>) -> PyResult<usize> {
        let a = check_elem_index(&self.inner, extract_nonneg_usize(a, "a", true)?)?;
        let exp = extract_i64_strict(exp, "exp")?;
        Ok(self.inner.pow(a, exp))
    }

    fn element_order(&self, a: &Bound<'_, PyAny>) -> PyResult<usize> {
        let a = check_elem_index(&self.inner, extract_nonneg_usize(a, "a", true)?)?;
        Ok(self.inner.element_order(a))
    }

    fn to_mul_table<'py>(&self, py: Python<'py>) -> PyResult<PyArray2U32<'py>> {
        let inner = Arc::clone(&self.inner);
        let n = inner.order();
        let flat = py
            .detach(|| inner.to_mul_table())
            .map_err(graph_err_to_py)?;
        let arr = Array2::from_shape_vec((n, n), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    fn conjugacy_classes(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        let n = self.inner.order();
        if n > MAX_PY_CONJUGACY_ORDER {
            return Err(PyMemoryError::new_err(format!(
                "group order {n} exceeds maximum order {MAX_PY_CONJUGACY_ORDER} for conjugacy_classes"
            )));
        }
        let inner = Arc::clone(&self.inner);
        Ok(py.detach(|| inner.conjugacy_classes()))
    }

    fn is_subgroup(&self, elems: &Bound<'_, PyAny>) -> PyResult<bool> {
        let parsed = match extract_usize_vec(elems, "elems", true) {
            Ok(v) => v,
            Err(err) if err.is_instance_of::<PyIndexError>(elems.py()) => return Ok(false),
            Err(err) => return Err(err),
        };
        Ok(self.inner.is_subgroup(&parsed))
    }

    fn is_normal_subgroup(&self, elems: &Bound<'_, PyAny>) -> PyResult<bool> {
        let parsed = match extract_usize_vec(elems, "elems", true) {
            Ok(v) => v,
            Err(err) if err.is_instance_of::<PyIndexError>(elems.py()) => return Ok(false),
            Err(err) => return Err(err),
        };
        Ok(self.inner.is_normal_subgroup(&parsed))
    }

    fn normalizer(&self, py: Python<'_>, subgroup: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let sub = extract_usize_vec(subgroup, "subgroup", true)?;
        let inner = Arc::clone(&self.inner);
        py.detach(|| inner.normalizer(&sub))
            .map_err(graph_err_to_py)
    }

    fn core(&self, py: Python<'_>, subgroup: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let sub = extract_usize_vec(subgroup, "subgroup", true)?;
        let inner = Arc::clone(&self.inner);
        py.detach(|| inner.core(&sub)).map_err(graph_err_to_py)
    }

    #[pyo3(signature = (limit=None))]
    fn normal_subgroups(
        &self,
        py: Python<'_>,
        limit: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Vec<usize>>> {
        let limit = match limit {
            Some(obj) => extract_nonneg_usize(obj, "limit", false)?,
            None => 1024,
        };
        let inner = Arc::clone(&self.inner);
        py.detach(|| inner.normal_subgroups(limit))
            .map_err(graph_err_to_py)
    }

    fn quotient<'py>(
        &self,
        py: Python<'py>,
        normal: &Bound<'py, PyAny>,
    ) -> PyResult<(PyFiniteGroup, PyArray1I64<'py>)> {
        let normal = extract_usize_vec(normal, "normal", true)?;
        let inner = Arc::clone(&self.inner);
        let (q, proj) = py
            .detach(|| inner.quotient(&normal))
            .map_err(graph_err_to_py)?;
        Ok((
            PyFiniteGroup { inner: Arc::new(q) },
            slice_to_i64_array(py, &proj),
        ))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<FiniteGroupReduce<'py>> {
        let py = slf.py();
        let state = instance_dict_state(slf.as_any())?;
        let borrowed = slf.borrow();
        let (kind, payload): (String, Py<PyAny>) = match borrowed.inner.moduli() {
            Some(moduli) => (
                "abelian".to_owned(),
                moduli.to_vec().into_pyobject(py)?.unbind(),
            ),
            None => {
                let tbl = borrowed.to_mul_table(py)?;
                ("table".to_owned(), tbl.into_any().unbind())
            }
        };
        let unpickler = py
            .import("qec_core._core")?
            .getattr("_unpickle_finite_group")?;
        Ok((unpickler.unbind(), (slf.get_type(), kind, payload), state))
    }

    fn __repr__(&self) -> String {
        match self.inner.moduli() {
            Some(m) => format!("FiniteGroup(order={}, moduli={m:?})", self.inner.order()),
            None => format!(
                "FiniteGroup(order={}, abelian={})",
                self.inner.order(),
                self.inner.is_abelian()
            ),
        }
    }
}

impl PyFiniteGroup {
    fn wrap_for_cls(cls: &Bound<'_, PyType>, inner: Arc<FiniteGroup>) -> PyResult<Py<PyAny>> {
        let py = cls.py();
        let raw = Py::new(py, PyFiniteGroup { inner })?;
        if cls.hasattr("_from_inner")? {
            return Ok(cls.call_method1("_from_inner", (raw,))?.unbind());
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("_inner", raw.bind(py))?;
        let obj = cls.call_method("__new__", (cls,), Some(&kwargs))?;
        let object_init = py
            .import("builtins")?
            .getattr("object")?
            .getattr("__init__")?;
        let cls_init = cls.getattr("__init__")?;
        if !cls_init.is(&object_init) {
            obj.call_method0("__init__")?;
        }
        Ok(obj.unbind())
    }
}

#[pyfunction]
fn _unpickle_finite_group(
    cls: &Bound<'_, PyType>,
    kind: &str,
    payload: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !cls.is_subclass_of::<PyFiniteGroup>()? {
        return Err(PyTypeError::new_err(
            "cls must be FiniteGroup or a subclass",
        ));
    }
    match kind {
        "abelian" => PyFiniteGroup::abelian(cls, payload),
        "table" => PyFiniteGroup::from_mul_table(cls, cls.py(), payload),
        _ => Err(PyValueError::new_err(format!(
            "unknown FiniteGroup pickle kind {kind:?}"
        ))),
    }
}

#[pyclass(
    name = "GroupAlgebraParityCheck",
    module = "qec_core._core",
    subclass,
    eq
)]
#[derive(Clone, PartialEq, Eq)]
struct PyGroupAlgebraParityCheck {
    inner: Arc<GroupAlgebraParityCheck>,
}

fn extract_block_shape(obj: &Bound<'_, PyAny>) -> PyResult<(usize, usize)> {
    let mut iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("block_shape must be a 2-tuple of positive integers"))?;
    let r = iter
        .next()
        .ok_or_else(|| PyValueError::new_err("block_shape must have length 2"))??;
    let c = iter
        .next()
        .ok_or_else(|| PyValueError::new_err("block_shape must have length 2"))??;
    if iter.next().is_some() {
        return Err(PyValueError::new_err("block_shape must have length 2"));
    }
    Ok((
        extract_nonneg_usize(&r, "block_rows", false)?,
        extract_nonneg_usize(&c, "block_cols", false)?,
    ))
}

fn extract_group_blocks(obj: &Bound<'_, PyAny>) -> PyResult<Vec<GroupBlock>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        let mut parts = item.try_iter().map_err(|_| {
            PyTypeError::new_err("each block must be a 4-tuple (row, col, side, elems)")
        })?;
        let r = parts
            .next()
            .ok_or_else(|| PyValueError::new_err("block tuple must have 4 items"))??;
        let c = parts
            .next()
            .ok_or_else(|| PyValueError::new_err("block tuple must have 4 items"))??;
        let s = parts
            .next()
            .ok_or_else(|| PyValueError::new_err("block tuple must have 4 items"))??;
        let e = parts
            .next()
            .ok_or_else(|| PyValueError::new_err("block tuple must have 4 items"))??;
        if parts.next().is_some() {
            return Err(PyValueError::new_err("block tuple must have 4 items"));
        }
        out.push(GroupBlock {
            row: extract_nonneg_usize(&r, "block row", true)?,
            col: extract_nonneg_usize(&c, "block col", true)?,
            side: parse_side(&s, "side")?,
            elems: extract_usize_vec(&e, "elems", true)?,
        });
    }
    Ok(out)
}

fn extract_sides_grid(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Side>>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "sides must be a 2D sequence of 'L'/'R' strings",
        ));
    }
    let mut grid = Vec::new();
    for row_obj in obj.try_iter()? {
        let row_obj = row_obj?;
        if let Ok(s) = row_obj.extract::<String>() {
            let mut row = Vec::with_capacity(s.len());
            for ch in s.chars() {
                match ch.to_ascii_lowercase() {
                    'l' => row.push(Side::Left),
                    'r' => row.push(Side::Right),
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "invalid side character {ch:?}; expected 'L' or 'R'"
                        )))
                    }
                }
            }
            grid.push(row);
        } else {
            let mut row = Vec::new();
            for cell in row_obj.try_iter()? {
                row.push(parse_side(&cell?, "side")?);
            }
            grid.push(row);
        }
    }
    Ok(grid)
}

#[pymethods]
impl PyGroupAlgebraParityCheck {
    #[new]
    #[pyo3(signature = (group=None, block_shape=None, blocks=None, *, stabilizer=None, _inner=None))]
    fn new(
        group: Option<PyRef<'_, PyFiniteGroup>>,
        block_shape: Option<&Bound<'_, PyAny>>,
        blocks: Option<&Bound<'_, PyAny>>,
        stabilizer: Option<&Bound<'_, PyAny>>,
        _inner: Option<PyRef<'_, PyGroupAlgebraParityCheck>>,
    ) -> PyResult<Self> {
        if let Some(inner) = _inner {
            return Ok(Self {
                inner: Arc::clone(&inner.inner),
            });
        }
        let group = group.ok_or_else(|| PyTypeError::new_err("group is required"))?;
        let block_shape =
            block_shape.ok_or_else(|| PyTypeError::new_err("block_shape is required"))?;
        let blocks = blocks.ok_or_else(|| PyTypeError::new_err("blocks is required"))?;
        let (br, bc) = extract_block_shape(block_shape)?;
        let parsed_blocks = extract_group_blocks(blocks)?;
        let stab_vec = match stabilizer {
            Some(obj) => Some(extract_usize_vec(obj, "stabilizer", true)?),
            None => None,
        };
        let inner = GroupAlgebraParityCheck::with_stabilizer(
            Arc::clone(&group.inner),
            stab_vec.as_deref(),
            br,
            bc,
            parsed_blocks,
        )
        .map_err(graph_err_to_py)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[classmethod]
    #[pyo3(signature = (group, a_elems, b_elems, *, stabilizer=None))]
    fn two_block(
        cls: &Bound<'_, PyType>,
        group: PyRef<'_, PyFiniteGroup>,
        a_elems: &Bound<'_, PyAny>,
        b_elems: &Bound<'_, PyAny>,
        stabilizer: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let a = extract_usize_vec(a_elems, "a_elems", true)?;
        let b = extract_usize_vec(b_elems, "b_elems", true)?;
        let stab_vec = match stabilizer {
            Some(obj) => Some(extract_usize_vec(obj, "stabilizer", true)?),
            None => None,
        };
        let (hx, hz) = GroupAlgebraParityCheck::two_block_with_stabilizer(
            Arc::clone(&group.inner),
            stab_vec.as_deref(),
            &a,
            &b,
        )
        .map_err(graph_err_to_py)?;
        Ok((
            Self::wrap_for_cls(cls, Arc::new(hx))?,
            Self::wrap_for_cls(cls, Arc::new(hz))?,
        ))
    }

    #[classmethod]
    #[pyo3(signature = (h, group, sides, *, stabilizer=None))]
    fn from_sparse(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        h: PyRef<'_, PySparseParityCheck>,
        group: PyRef<'_, PyFiniteGroup>,
        sides: &Bound<'_, PyAny>,
        stabilizer: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let grid = extract_sides_grid(sides)?;
        let stab_vec = match stabilizer {
            Some(obj) => Some(extract_usize_vec(obj, "stabilizer", true)?),
            None => None,
        };
        let sp = Arc::clone(&h.inner);
        let grp = Arc::clone(&group.inner);
        let inner = py
            .detach(|| {
                GroupAlgebraParityCheck::from_matrix_with_stabilizer(
                    sp.as_ref(),
                    grp,
                    stab_vec.as_deref(),
                    &grid,
                )
            })
            .map_err(graph_err_to_py)?;
        Self::wrap_for_cls(cls, Arc::new(inner))
    }

    #[getter]
    fn group(&self) -> PyFiniteGroup {
        PyFiniteGroup {
            inner: Arc::clone(self.inner.group()),
        }
    }

    #[getter]
    fn stabilizer(&self) -> Vec<usize> {
        self.inner.stabilizer().to_vec()
    }

    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree()
    }

    #[getter]
    fn coset_reps(&self) -> PyResult<Vec<usize>> {
        self.inner.coset_reps().map_err(graph_err_to_py)
    }

    #[getter]
    fn is_regular(&self) -> bool {
        self.inner.is_regular()
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.num_checks(), self.inner.num_variables())
    }

    #[getter]
    fn block_shape(&self) -> (usize, usize) {
        (self.inner.block_rows(), self.inner.block_cols())
    }

    #[getter]
    fn num_checks(&self) -> usize {
        self.inner.num_checks()
    }

    #[getter]
    fn num_variables(&self) -> usize {
        self.inner.num_variables()
    }

    #[getter]
    fn num_base_edges(&self) -> usize {
        self.inner.num_base_edges()
    }

    #[getter]
    fn blocks(&self) -> Vec<GroupBlockTuple> {
        self.inner
            .blocks()
            .iter()
            .map(|b| (b.row, b.col, side_to_short(b.side), b.elems.clone()))
            .collect()
    }

    fn transpose(&self) -> PyGroupAlgebraParityCheck {
        PyGroupAlgebraParityCheck {
            inner: Arc::new(self.inner.transpose()),
        }
    }

    fn to_sparse(&self, py: Python<'_>) -> PyResult<PySparseParityCheck> {
        let inner = Arc::clone(&self.inner);
        let sp = py.detach(|| inner.to_sparse()).map_err(graph_err_to_py)?;
        Ok(PySparseParityCheck {
            inner: Arc::new(sp),
        })
    }

    fn quotient<'py>(
        &self,
        py: Python<'py>,
        normal: &Bound<'py, PyAny>,
    ) -> PyResult<(PyGroupAlgebraParityCheck, PyArray1I64<'py>)> {
        let normal = extract_usize_vec(normal, "normal", true)?;
        let inner = Arc::clone(&self.inner);
        let (qmat, proj) = py
            .detach(|| inner.quotient(&normal))
            .map_err(graph_err_to_py)?;
        Ok((
            PyGroupAlgebraParityCheck {
                inner: Arc::new(qmat),
            },
            slice_to_i64_array(py, &proj),
        ))
    }

    #[pyo3(signature = (generator, cosets=None))]
    fn to_cyclic<'py>(
        &self,
        py: Python<'py>,
        generator: &Bound<'py, PyAny>,
        cosets: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<RawCyclicLift<'py>> {
        let generator = extract_nonneg_usize(generator, "generator", true)?;
        let cosets = match cosets {
            Some(obj) => parse_side(obj, "cosets")?,
            None => Side::Left,
        };
        let inner = Arc::clone(&self.inner);
        let lift = py
            .detach(|| inner.to_cyclic(generator, cosets))
            .map_err(graph_err_to_py)?;
        let monomial = lift.check.monomial_rows().is_some();
        Ok((
            PyCyclicParityCheck {
                inner: Arc::new(lift.check),
            },
            slice_to_i64_array(py, &lift.check_perm),
            slice_to_i64_array(py, &lift.variable_perm),
            lift.check_generators,
            lift.variable_generators,
            side_to_long(lift.cosets),
            monomial,
        ))
    }

    #[pyo3(signature = (variable_generators, cosets=None))]
    fn to_cyclic_with_variable_generators<'py>(
        &self,
        py: Python<'py>,
        variable_generators: &Bound<'py, PyAny>,
        cosets: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<RawCyclicLift<'py>> {
        let vgens = extract_usize_vec(variable_generators, "variable_generators", true)?;
        let cosets = match cosets {
            Some(obj) => parse_side(obj, "cosets")?,
            None => Side::Left,
        };
        let inner = Arc::clone(&self.inner);
        let lift = py
            .detach(|| inner.to_cyclic_with_variable_generators(&vgens, cosets))
            .map_err(graph_err_to_py)?;
        let monomial = lift.check.monomial_rows().is_some();
        Ok((
            PyCyclicParityCheck {
                inner: Arc::new(lift.check),
            },
            slice_to_i64_array(py, &lift.check_perm),
            slice_to_i64_array(py, &lift.variable_perm),
            lift.check_generators,
            lift.variable_generators,
            side_to_long(lift.cosets),
            monomial,
        ))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<GroupAlgebraReduce<'py>> {
        let py = slf.py();
        let state = instance_dict_state(slf.as_any())?;
        let borrowed = slf.borrow();
        let stab = if borrowed.inner.is_regular() {
            None
        } else {
            Some(borrowed.inner.stabilizer().to_vec())
        };
        let unpickler = py
            .import("qec_core._core")?
            .getattr("_unpickle_group_algebra")?;
        Ok((
            unpickler.unbind(),
            (
                slf.get_type(),
                borrowed.group(),
                borrowed.block_shape(),
                borrowed.blocks(),
                stab,
            ),
            state,
        ))
    }

    fn __repr__(&self) -> String {
        if self.inner.is_regular() {
            format!(
                "GroupAlgebraParityCheck(shape={:?}, block_shape={:?}, group_order={}, num_base_edges={})",
                self.shape(),
                self.block_shape(),
                self.inner.group().order(),
                self.inner.num_base_edges(),
            )
        } else {
            format!(
                "GroupAlgebraParityCheck(shape={:?}, block_shape={:?}, group_order={}, degree={}, num_base_edges={})",
                self.shape(),
                self.block_shape(),
                self.inner.group().order(),
                self.inner.degree(),
                self.inner.num_base_edges(),
            )
        }
    }
}

#[pyfunction]
fn _unpickle_group_algebra(
    cls: &Bound<'_, PyType>,
    group: PyRef<'_, PyFiniteGroup>,
    block_shape: &Bound<'_, PyAny>,
    blocks: &Bound<'_, PyAny>,
    stabilizer: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if !cls.is_subclass_of::<PyGroupAlgebraParityCheck>()? {
        return Err(PyTypeError::new_err(
            "cls must be GroupAlgebraParityCheck or a subclass",
        ));
    }
    let (br, bc) = extract_block_shape(block_shape)?;
    let parsed_blocks = extract_group_blocks(blocks)?;
    let stab_vec = match stabilizer {
        Some(obj) => Some(extract_usize_vec(obj, "stabilizer", true)?),
        None => None,
    };
    let inner = GroupAlgebraParityCheck::with_stabilizer(
        Arc::clone(&group.inner),
        stab_vec.as_deref(),
        br,
        bc,
        parsed_blocks,
    )
    .map_err(graph_err_to_py)?;
    PyGroupAlgebraParityCheck::wrap_for_cls(cls, Arc::new(inner))
}

impl PyGroupAlgebraParityCheck {
    fn wrap_for_cls(
        cls: &Bound<'_, PyType>,
        inner: Arc<GroupAlgebraParityCheck>,
    ) -> PyResult<Py<PyAny>> {
        let py = cls.py();
        let raw = Py::new(py, PyGroupAlgebraParityCheck { inner })?;
        if cls.hasattr("_from_inner")? {
            return Ok(cls.call_method1("_from_inner", (raw,))?.unbind());
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("_inner", raw.bind(py))?;
        let obj = cls.call_method("__new__", (cls,), Some(&kwargs))?;
        let object_init = py
            .import("builtins")?
            .getattr("object")?
            .getattr("__init__")?;
        let cls_init = cls.getattr("__init__")?;
        if !cls_init.is(&object_init) {
            let borrowed = raw.borrow(py);
            obj.call_method1(
                "__init__",
                (borrowed.group(), borrowed.block_shape(), borrowed.blocks()),
            )?;
        }
        Ok(obj.unbind())
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gf2_rref, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_rank, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_rank_csr, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_matmul_transpose, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_symplectic_product, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_symplectic_gram_schmidt, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_in_rowspace, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_zero_syndrome, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_solve_square, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_logical_basis, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_css_logicals, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_css_logicals_csr, m)?)?;
    m.add_function(wrap_pyfunction!(_unpickle_finite_group, m)?)?;
    m.add_function(wrap_pyfunction!(_unpickle_group_algebra, m)?)?;
    m.add_class::<PySparseParityCheck>()?;
    m.add_class::<PyCyclicParityCheck>()?;
    m.add_class::<PyFiniteGroup>()?;
    m.add_class::<PyGroupAlgebraParityCheck>()?;
    Ok(())
}
