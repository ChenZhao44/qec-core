//! `qec_core._core`: PyO3 bindings to `qec-gf2`.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qec_gf2::{reduce_in_place, BitMat, Gf2Error};

type PyArray2U8<'py> = Bound<'py, PyArray2<u8>>;

fn gf2_err_to_py(err: Gf2Error) -> PyErr {
    PyValueError::new_err(err.to_string())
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
    Ok(())
}
