//! `qec_core._core`: PyO3 bindings to `qec-gf2` and `qec-graph`.

use std::collections::BTreeMap;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use qec_gf2::{reduce_in_place, BitMat, Gf2Error};
use qec_graph::{
    check_degrees, connected_components, count_four_cycles, degree_distribution, girth,
    induced_subgraph, variable_degrees, CyclicParityCheck, GraphError, SparseParityCheck,
    TannerGraph,
};

type PyArray2U8<'py> = Bound<'py, PyArray2<u8>>;
type ComponentList = Vec<(Vec<usize>, Vec<usize>)>;
type DegreeDistribution = (BTreeMap<usize, usize>, BTreeMap<usize, usize>);

fn gf2_err_to_py(err: Gf2Error) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn graph_err_to_py(err: GraphError) -> PyErr {
    match err {
        GraphError::Index(msg) => PyIndexError::new_err(msg),
        GraphError::Shape(msg) | GraphError::Value(msg) => PyValueError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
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
    let v = bitmat_from_py(&vecs);
    check_rref_args(&r, &pivots, &v)?;
    Ok(py.detach(|| {
        (0..v.nrows())
            .map(|i| {
                let mut row = v.row(i).to_vec();
                reduce_in_place(&mut row, &r, &pivots)
            })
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

// ------------------------------------------------------------------ qec-graph

#[pyclass(name = "SparseParityCheck", subclass)]
#[derive(Clone)]
struct PySparseParityCheck {
    inner: SparseParityCheck,
}

#[pymethods]
impl PySparseParityCheck {
    #[new]
    #[pyo3(signature = (num_checks, num_variables, indptr, indices, data_bits=None))]
    fn new(
        num_checks: usize,
        num_variables: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data_bits: Option<Vec<u8>>,
    ) -> PyResult<Self> {
        let inner = SparseParityCheck::from_csr_binary(
            num_checks,
            num_variables,
            &indptr,
            &indices,
            data_bits.as_deref(),
        )
        .map_err(graph_err_to_py)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (num_checks, num_variables, indptr, indices, data_bits=None))]
    fn from_csc(
        num_checks: usize,
        num_variables: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data_bits: Option<Vec<u8>>,
    ) -> PyResult<Self> {
        let inner = SparseParityCheck::from_csc_binary(
            num_checks,
            num_variables,
            &indptr,
            &indices,
            data_bits.as_deref(),
        )
        .map_err(graph_err_to_py)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_check_to_vars(num_variables: usize, check_to_vars: Vec<Vec<usize>>) -> PyResult<Self> {
        let inner = SparseParityCheck::from_check_to_vars(num_variables, check_to_vars)
            .map_err(graph_err_to_py)?;
        Ok(Self { inner })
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
    fn check_offsets(&self) -> Vec<usize> {
        self.inner.check_offsets().to_vec()
    }

    #[getter]
    fn check_vars(&self) -> Vec<usize> {
        self.inner.check_vars().to_vec()
    }

    #[getter]
    fn variable_offsets(&self) -> Vec<usize> {
        self.inner.variable_offsets().to_vec()
    }

    #[getter]
    fn variable_checks(&self) -> Vec<usize> {
        self.inner.variable_checks().to_vec()
    }

    fn check_neighbors(&self, check: usize) -> PyResult<Vec<usize>> {
        if check >= self.inner.num_checks() {
            return Err(PyIndexError::new_err(format!(
                "check index {check} out of range for {} checks",
                self.inner.num_checks()
            )));
        }
        Ok(self.inner.check_neighbors(check).to_vec())
    }

    fn variable_neighbors(&self, variable: usize) -> PyResult<Vec<usize>> {
        if variable >= self.inner.num_variables() {
            return Err(PyIndexError::new_err(format!(
                "variable index {variable} out of range for {} variables",
                self.inner.num_variables()
            )));
        }
        Ok(self.inner.variable_neighbors(variable).to_vec())
    }

    fn check_degrees(&self) -> Vec<usize> {
        check_degrees(&self.inner)
    }

    fn variable_degrees(&self) -> Vec<usize> {
        variable_degrees(&self.inner)
    }

    fn degree_distribution(&self) -> DegreeDistribution {
        degree_distribution(&self.inner)
    }

    fn connected_components(&self, py: Python<'_>) -> ComponentList {
        py.detach(|| connected_components(&self.inner))
    }

    fn induced_subgraph(
        &self,
        py: Python<'_>,
        checks: Vec<usize>,
        variables: Vec<usize>,
    ) -> PyResult<Self> {
        let inner = py
            .detach(|| induced_subgraph(&self.inner, &checks, &variables))
            .map_err(graph_err_to_py)?;
        Ok(Self { inner })
    }

    fn count_four_cycles(&self, py: Python<'_>) -> u64 {
        py.detach(|| count_four_cycles(&self.inner))
    }

    fn girth(&self, py: Python<'_>) -> Option<usize> {
        py.detach(|| girth(&self.inner))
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

#[pyclass(name = "CyclicParityCheck", subclass)]
#[derive(Clone)]
struct PyCyclicParityCheck {
    inner: CyclicParityCheck,
}

#[pymethods]
impl PyCyclicParityCheck {
    #[new]
    fn new(blocks: Vec<Vec<Vec<i64>>>, lift: usize) -> PyResult<Self> {
        let inner = CyclicParityCheck::new(blocks, lift).map_err(graph_err_to_py)?;
        Ok(Self { inner })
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
    fn edge_list(&self, py: Python<'_>) -> Vec<(usize, usize)> {
        py.detach(|| {
            let mut edges = Vec::with_capacity(self.inner.num_edges());
            for c in 0..self.inner.num_checks() {
                for v in self.inner.check_variables(c) {
                    edges.push((c, v));
                }
            }
            edges
        })
    }

    fn check_neighbors(&self, check: usize) -> PyResult<Vec<usize>> {
        if check >= self.inner.num_checks() {
            return Err(PyIndexError::new_err(format!(
                "check index {check} out of range for {} checks",
                self.inner.num_checks()
            )));
        }
        Ok(self.inner.check_variables(check).collect())
    }

    fn variable_neighbors(&self, variable: usize) -> PyResult<Vec<usize>> {
        if variable >= self.inner.num_variables() {
            return Err(PyIndexError::new_err(format!(
                "variable index {variable} out of range for {} variables",
                self.inner.num_variables()
            )));
        }
        Ok(self.inner.variable_checks_iter(variable).collect())
    }

    fn to_sparse(&self, py: Python<'_>) -> PyResult<PySparseParityCheck> {
        let inner = py
            .detach(|| self.inner.to_sparse())
            .map_err(graph_err_to_py)?;
        Ok(PySparseParityCheck { inner })
    }

    fn check_degrees(&self) -> Vec<usize> {
        check_degrees(&self.inner)
    }

    fn variable_degrees(&self) -> Vec<usize> {
        variable_degrees(&self.inner)
    }

    fn degree_distribution(&self) -> DegreeDistribution {
        degree_distribution(&self.inner)
    }

    fn connected_components(&self, py: Python<'_>) -> ComponentList {
        py.detach(|| connected_components(&self.inner))
    }

    fn induced_subgraph(
        &self,
        py: Python<'_>,
        checks: Vec<usize>,
        variables: Vec<usize>,
    ) -> PyResult<PySparseParityCheck> {
        let inner = py
            .detach(|| induced_subgraph(&self.inner, &checks, &variables))
            .map_err(graph_err_to_py)?;
        Ok(PySparseParityCheck { inner })
    }

    fn count_four_cycles(&self, py: Python<'_>) -> u64 {
        py.detach(|| count_four_cycles(&self.inner))
    }

    fn girth(&self, py: Python<'_>) -> Option<usize> {
        py.detach(|| girth(&self.inner))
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gf2_rref, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_rank, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_in_rowspace, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_zero_syndrome, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_solve_square, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_logical_basis, m)?)?;
    m.add_function(wrap_pyfunction!(gf2_css_logicals, m)?)?;
    m.add_class::<PySparseParityCheck>()?;
    m.add_class::<PyCyclicParityCheck>()?;
    Ok(())
}
