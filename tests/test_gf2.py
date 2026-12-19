from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import given, settings
from hypothesis import strategies as st
from qec_core import gf2


def _steane() -> np.ndarray:
    return np.array(
        [
            [1, 0, 0, 1, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 1],
            [0, 0, 1, 0, 1, 1, 1],
        ],
        dtype=np.uint8,
    )


def _toric_l2() -> tuple[np.ndarray, np.ndarray]:
    hx = np.array(
        [
            [1, 1, 0, 0, 1, 0, 1, 0],
            [1, 1, 0, 0, 0, 1, 0, 1],
            [0, 0, 1, 1, 1, 0, 1, 0],
            [0, 0, 1, 1, 0, 1, 0, 1],
        ],
        dtype=np.uint8,
    )
    hz = np.array(
        [
            [1, 0, 1, 0, 1, 1, 0, 0],
            [0, 1, 0, 1, 1, 1, 0, 0],
            [1, 0, 1, 0, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 0, 1, 1],
        ],
        dtype=np.uint8,
    )
    return hx, hz


@pytest.mark.parametrize("use_rust", [True, False])
def test_steane_and_toric_operations(monkeypatch: pytest.MonkeyPatch, use_rust: bool) -> None:
    if not use_rust:
        monkeypatch.setattr(gf2, "_core", None)
    else:
        pytest.importorskip("qec_core._core")

    h = _steane()
    assert gf2.rank(h) == 3
    rows, piv = gf2.rref(h)
    assert piv == [0, 1, 2]
    assert rows.shape == (3, 7)

    ker = gf2.kernel(h)
    assert ker.shape == (4, 7)
    assert np.all(gf2.zero_syndrome(h, ker))

    basis, k = gf2.logical_basis(h, h)
    assert k == 1
    assert basis.shape == (1, 7)
    assert np.all(gf2.zero_syndrome(h, basis))
    assert not gf2.in_rowspace(basis[0], rows, piv)

    lx, lz = gf2.css_logicals(h, h)
    assert lx.shape == (1, 7)
    assert lz.shape == (1, 7)
    assert np.array_equal((lx @ lz.T) % 2, np.eye(1, dtype=np.uint8))
    lx_csr, lz_csr = gf2.css_logicals_csr(sp.csr_matrix(h), sp.csr_matrix(h))
    assert np.array_equal(lx_csr.toarray(), lx)
    assert np.array_equal(lz_csr.toarray(), lz)
    assert lx_csr.dtype == np.uint8 and lz_csr.dtype == np.uint8
    assert lx_csr.has_sorted_indices and lx_csr.has_canonical_format
    assert lz_csr.has_sorted_indices and lz_csr.has_canonical_format

    hx, hz = _toric_l2()
    lx, lz = gf2.css_logicals(hx, hz)
    assert lx.shape == (2, 8)
    assert lz.shape == (2, 8)
    assert not np.any((lx.astype(int) @ hz.astype(int).T) % 2)
    assert not np.any((lz.astype(int) @ hx.astype(int).T) % 2)
    assert np.array_equal((lx.astype(int) @ lz.astype(int).T) % 2, np.eye(2, dtype=np.uint8))
    lx_csr, lz_csr = gf2.css_logicals_csr(hx, hz)
    assert np.array_equal(lx_csr.toarray(), lx)
    assert np.array_equal(lz_csr.toarray(), lz)


@pytest.mark.parametrize("use_rust", [True, False])
def test_sparse_and_non_contiguous_inputs(monkeypatch: pytest.MonkeyPatch, use_rust: bool) -> None:
    if not use_rust:
        monkeypatch.setattr(gf2, "_core", None)
    else:
        pytest.importorskip("qec_core._core")

    h = _steane()
    h_csr = sp.csr_matrix(h)
    rows_d, piv_d = gf2.rref(h)
    rows_s, piv_s = gf2.rref(h_csr)
    assert piv_d == piv_s
    assert np.array_equal(rows_d, rows_s)
    assert gf2.rank(h_csr) == 3
    assert np.array_equal(gf2.kernel(h_csr), gf2.kernel(h))
    assert np.all(gf2.in_rowspace_batch(h_csr, rows_s, piv_s))
    assert np.all(gf2.zero_syndrome(h_csr, sp.csr_matrix(gf2.kernel(h))))

    # Non-contiguous slice (strided) and values > 1 mod 2.
    h_big = np.zeros((6, 14), dtype=np.int64)
    h_big[::2, ::2] = h * 3 + 2
    sub = h_big[::2, ::2]
    assert not sub.flags["C_CONTIGUOUS"]
    rows_sub, piv_sub = gf2.rref(sub)
    assert piv_sub == piv_d
    assert np.array_equal(rows_sub, rows_d)

    # Boolean arrays are accepted.
    rows_b, piv_b = gf2.rref(h.astype(bool))
    assert piv_b == piv_d
    assert np.array_equal(rows_b, rows_d)

    # Exact finite integral float arrays (float16/32/64/longdouble), scipy float sparse matrices,
    # empty float arrays, nested empty lists, and integer object arrays are accepted.
    for dt in (np.float16, np.float32, np.float64, np.longdouble):
        assert gf2.rank(np.eye(3, dtype=dt)) == 3
    assert gf2.rank(sp.eye(3, format="csr")) == 3
    assert gf2.rank(np.zeros((0, 4))) == 0
    assert gf2.rank([[]]) == 0
    assert gf2.rank([[1.0, 0.0], [0.0, 1.0]]) == 2
    assert gf2.rank(np.array([[1, 0], [0, 2**70 + 1]], dtype=object)) == 2
    lx_empty, lz_empty = gf2.css_logicals(np.eye(4, dtype=np.uint8), np.zeros((0, 4)))
    assert lx_empty.shape == (0, 4) and lz_empty.shape == (0, 4)
    assert np.array_equal(
        gf2.reduce(np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]), rows_d, piv_d),
        np.zeros(7, dtype=np.uint8),
    )


@pytest.mark.parametrize("use_rust", [True, False])
def test_empty_and_edge_shapes(monkeypatch: pytest.MonkeyPatch, use_rust: bool) -> None:
    if not use_rust:
        monkeypatch.setattr(gf2, "_core", None)
    else:
        pytest.importorskip("qec_core._core")

    for shape in [(0, 0), (0, 5), (5, 0), (0, 130), (130, 0)]:
        m = np.zeros(shape, dtype=np.uint8)
        assert gf2.rank(m) == 0
        rows, piv = gf2.rref(m)
        assert rows.shape == (0, shape[1])
        assert piv == []
        ker = gf2.kernel(m)
        assert ker.shape == (shape[1], shape[1])
        assert np.array_equal(ker, np.eye(shape[1], dtype=np.uint8))

    # Empty batch inputs.
    h = _steane()
    rows, piv = gf2.rref(h)
    empty_vecs = np.zeros((0, 7), dtype=np.uint8)
    assert gf2.reduce_batch(empty_vecs, rows, piv).shape == (0, 7)
    assert gf2.in_rowspace_batch(empty_vecs, rows, piv).shape == (0,)
    assert gf2.zero_syndrome(h, empty_vecs).shape == (0,)

    # Empty square solve.
    x = gf2.solve_square(np.zeros((0, 0), dtype=np.uint8), np.zeros((0, 3), dtype=np.uint8))
    assert x.shape == (0, 3)

    # Zero-logical CSS code (k = 0): Lx and Lz must be distinct array objects (B2 regression).
    lx, lz = gf2.css_logicals(np.eye(4, dtype=np.uint8), np.zeros((0, 4), dtype=np.uint8))
    assert lx.shape == (0, 4)
    assert lz.shape == (0, 4)
    assert lx is not lz
    lx_c, lz_c = gf2.css_logicals_csr(np.eye(4, dtype=np.uint8), np.zeros((0, 4), dtype=np.uint8))
    assert lx_c.shape == (0, 4) and lz_c.shape == (0, 4) and lx_c is not lz_c

    # Zero-qubit CSS code (n = 0).
    lx0, lz0 = gf2.css_logicals(np.zeros((0, 0), dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8))
    assert lx0.shape == (0, 0) and lz0.shape == (0, 0) and lx0 is not lz0
    lx0_c, lz0_c = gf2.css_logicals_csr(
        np.zeros((0, 0), dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8)
    )
    assert lx0_c.shape == (0, 0) and lz0_c.shape == (0, 0) and lx0_c is not lz0_c

    # Full-logical CSS code (k = n): Hx and Hz both empty.
    lx_full, lz_full = gf2.css_logicals(
        np.zeros((0, 5), dtype=np.uint8), np.zeros((0, 5), dtype=np.uint8)
    )
    assert lx_full.shape == (5, 5)
    assert lz_full.shape == (5, 5)
    assert np.array_equal(
        (lx_full.astype(np.int64) @ lz_full.astype(np.int64).T) % 2,
        np.eye(5, dtype=np.uint8),
    )
    lx_fc, lz_fc = gf2.css_logicals_csr(
        np.zeros((0, 5), dtype=np.uint8), np.zeros((0, 5), dtype=np.uint8)
    )
    assert np.array_equal(lx_fc.toarray(), lx_full)
    assert np.array_equal(lz_fc.toarray(), lz_full)


@pytest.mark.parametrize("use_rust", [True, False])
def test_error_validation(monkeypatch: pytest.MonkeyPatch, use_rust: bool) -> None:
    if not use_rust:
        monkeypatch.setattr(gf2, "_core", None)
    else:
        pytest.importorskip("qec_core._core")

    h = _steane()
    rows, piv = gf2.rref(h)
    with pytest.raises(ValueError):
        gf2.rref(np.zeros((7,), dtype=np.uint8))
    with pytest.raises(ValueError):
        gf2.in_rowspace_batch(np.zeros((2, 6), dtype=np.uint8), rows, piv)
    with pytest.raises(ValueError):
        gf2.reduce_batch(np.zeros((2, 7), dtype=np.uint8), rows, [0, 1, 2, 3])
    with pytest.raises(ValueError):
        gf2.reduce_batch(np.zeros((2, 7), dtype=np.uint8), rows, [-1])
    with pytest.raises(ValueError):
        gf2.reduce_batch(np.zeros((2, 7), dtype=np.uint8), rows, [7])
    with pytest.raises(ValueError):
        gf2.reduce(np.zeros(7, dtype=np.uint8), rows, [1.5])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        gf2.reduce_batch(np.zeros((2, 7), dtype=np.uint8), rows, [1.5])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        gf2.reduce(np.zeros(7, dtype=np.uint8), rows, [True])
    with pytest.raises(ValueError):
        gf2.reduce_batch(np.zeros((2, 7), dtype=np.uint8), rows, [True])
    with pytest.raises(ValueError):
        gf2.zero_syndrome(h, np.zeros((2, 6), dtype=np.uint8))
    with pytest.raises(ValueError):
        gf2.solve_square(np.ones((2, 2), dtype=np.uint8), np.eye(2, dtype=np.uint8))
    with pytest.raises(ValueError):
        gf2.solve_square(np.eye(2, dtype=np.uint8), np.eye(3, dtype=np.uint8))
    with pytest.raises(ValueError):
        gf2.css_logicals(
            np.array([[1, 0, 0]], dtype=np.uint8), np.array([[1, 0, 0]], dtype=np.uint8)
        )
    with pytest.raises(ValueError):
        gf2.css_logicals_csr(
            np.array([[1, 0, 0]], dtype=np.uint8), np.array([[1, 0, 0]], dtype=np.uint8)
        )
    with pytest.raises(ValueError):
        gf2.css_logicals_csr(np.zeros((1, 3), dtype=np.uint8), np.zeros((1, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        gf2.as_binary_csr(sp.csr_matrix((3, 4), dtype=np.complex128))
    with pytest.raises(ValueError):
        gf2.as_binary_dense(sp.csr_matrix((3, 4), dtype=np.complex128))
    with pytest.raises(ValueError):
        gf2.logical_basis(np.zeros((1, 4), dtype=np.uint8), np.zeros((1, 5), dtype=np.uint8))
    # B1 regression: non-orthogonal logical_basis must raise ValueError.
    with pytest.raises(ValueError):
        gf2.logical_basis(
            np.array([[1, 1, 0, 0]], dtype=np.uint8),
            np.array([[1, 0, 0, 0]], dtype=np.uint8),
        )

    # N2 / B-R2-1 regression: reject non-integral/non-finite/out-of-range floats, complex, and bad object arrays.
    for bad in [
        np.array([[0.5, 1.0]]),
        np.array([[np.nan, 0.0]]),
        np.array([[np.inf, 0.0]]),
        np.array([[1e20, 0.0]]),
        np.array([[1 + 2j, 0j]]),
        np.zeros((0, 3), dtype=np.complex128),
        np.array([["1", "0"]], dtype=object),
        np.array([[0.5, 0]], dtype=object),
        np.array([[None, 0]], dtype=object),
    ]:
        with pytest.raises(ValueError):
            gf2.rref(bad)
    if np.finfo(np.longdouble).nmant > 53:
        with pytest.raises(ValueError):
            gf2.rref(np.array([[np.longdouble(1 << 53) + np.longdouble(1), np.longdouble(0)]]))
    with pytest.raises(ValueError):
        gf2.reduce(np.array([0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), rows, piv)


@settings(max_examples=80, deadline=None)
@given(st.integers(1, 40), st.integers(1, 140), st.integers(0, 2**32 - 1))
def test_rust_matches_public_fallback_differential(r: int, c: int, seed: int) -> None:
    core = pytest.importorskip("qec_core._core")
    rng = np.random.default_rng(seed)
    m = (rng.random((r, c)) < 0.3).astype(np.uint8)
    vecs = (rng.random((6, c)) < 0.5).astype(np.uint8)

    rows_rs, piv_rs = gf2.rref(m)
    rank_rs = gf2.rank(m)
    ker_rs = gf2.kernel(m)
    red_rs = gf2.reduce_batch(vecs, rows_rs, piv_rs)
    mem_rs = gf2.in_rowspace_batch(vecs, rows_rs, piv_rs)
    zs_rs = gf2.zero_syndrome(m, vecs)

    gf2._core = None
    try:
        rows_py, piv_py = gf2.rref(m)
        rank_py = gf2.rank(m)
        ker_py = gf2.kernel(m)
        red_py = gf2.reduce_batch(vecs, rows_py, piv_py)
        mem_py = gf2.in_rowspace_batch(vecs, rows_py, piv_py)
        zs_py = gf2.zero_syndrome(m, vecs)
    finally:
        gf2._core = core

    assert piv_rs == piv_py
    assert rank_rs == rank_py == len(piv_rs)
    assert np.array_equal(rows_rs, rows_py)
    assert np.array_equal(ker_rs, ker_py)
    assert ker_rs.shape[0] == c - len(piv_rs)
    assert not np.any((m.astype(np.int64) @ ker_rs.astype(np.int64).T) % 2)
    assert gf2.rank(ker_rs) == ker_rs.shape[0]
    assert np.array_equal(red_rs, red_py)
    assert np.array_equal(mem_rs, mem_py)
    assert np.all(gf2.in_rowspace_batch(m, rows_rs, piv_rs))
    assert np.array_equal(zs_rs, zs_py)
    zs_expected = ~np.any((vecs.astype(np.int64) @ m.astype(np.int64).T) % 2, axis=1)
    assert np.array_equal(zs_rs, zs_expected)


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 140), st.integers(1, 10), st.integers(0, 2**32 - 1))
def test_solve_square_and_css_public_parity(n: int, rhs_cols: int, seed: int) -> None:
    core = pytest.importorskip("qec_core._core")
    rng = np.random.default_rng(seed)

    # Invertible A = L @ U over GF(2).
    lower = np.tril((rng.random((n, n)) < 0.3).astype(np.uint8), -1) | np.eye(n, dtype=np.uint8)
    upper = np.triu((rng.random((n, n)) < 0.3).astype(np.uint8), 1) | np.eye(n, dtype=np.uint8)
    a = ((lower.astype(np.int64) @ upper.astype(np.int64)) % 2).astype(np.uint8)
    b = (rng.random((n, rhs_cols)) < 0.5).astype(np.uint8)

    rx = max(1, n // 4)
    hx = (rng.random((rx, n)) < 0.25).astype(np.uint8)
    ker_x = gf2.kernel(hx)
    if ker_x.shape[0] > 0:
        rz = max(1, ker_x.shape[0] // 2)
        coeffs = (rng.random((rz, ker_x.shape[0])) < 0.3).astype(np.uint8)
        hz = ((coeffs.astype(np.int64) @ ker_x.astype(np.int64)) % 2).astype(np.uint8)
    else:
        hz = np.zeros((0, n), dtype=np.uint8)

    x_rs = gf2.solve_square(a, b)
    lx_rs, lz_rs = gf2.css_logicals(hx, hz)
    lx_csr_rs, lz_csr_rs = gf2.css_logicals_csr(sp.csr_matrix(hx), sp.csr_matrix(hz))
    lb_rs, k_rs = gf2.logical_basis(hz, hx)

    gf2._core = None
    try:
        x_py = gf2.solve_square(a, b)
        lx_py, lz_py = gf2.css_logicals(hx, hz)
        lx_csr_py, lz_csr_py = gf2.css_logicals_csr(sp.csr_matrix(hx), sp.csr_matrix(hz))
        lb_py, k_py = gf2.logical_basis(hz, hx)
    finally:
        gf2._core = core

    assert np.array_equal(x_rs, x_py)
    assert np.array_equal((a.astype(np.int64) @ x_rs.astype(np.int64)) % 2, b)

    k_expected = n - gf2.rank(hx) - gf2.rank(hz)
    assert lx_rs.shape == (k_expected, n)
    assert lz_rs.shape == (k_expected, n)
    assert np.array_equal(lx_rs, lx_py)
    assert np.array_equal(lz_rs, lz_py)
    assert np.array_equal(lx_csr_rs.toarray(), lx_rs)
    assert np.array_equal(lz_csr_rs.toarray(), lz_rs)
    assert np.array_equal(lx_csr_py.toarray(), lx_rs)
    assert np.array_equal(lz_csr_py.toarray(), lz_rs)
    assert lx_py is not lz_py
    if k_expected > 0:
        assert not np.any((lx_rs.astype(np.int64) @ hz.astype(np.int64).T) % 2)
        assert not np.any((lz_rs.astype(np.int64) @ hx.astype(np.int64).T) % 2)
        assert np.array_equal(
            (lx_rs.astype(np.int64) @ lz_rs.astype(np.int64).T) % 2,
            np.eye(k_expected, dtype=np.uint8),
        )
        assert gf2.rank(np.vstack([hx, lx_rs])) == gf2.rank(hx) + k_expected
        assert gf2.rank(np.vstack([hz, lz_rs])) == gf2.rank(hz) + k_expected
        _, pz = gf2.rref(hz)
        if pz:
            assert not np.any(lz_rs[:, pz])

    assert k_rs == k_py == k_expected
    assert np.array_equal(lb_rs, lb_py)
    if k_expected > 0:
        assert np.all(gf2.zero_syndrome(hz, lb_rs))


def test_core_gf2_css_logicals_csr_validation() -> None:
    core = pytest.importorskip("qec_core._core")
    with pytest.raises(TypeError):
        core.gf2_css_logicals_csr(True, 3, [0, 0], [], 0, [0], [])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        core.gf2_css_logicals_csr(-1, 3, [0], [], 0, [0], [])
    with pytest.raises(ValueError):
        core.gf2_css_logicals_csr(1, 3, [0, 1], [3], 0, [0], [])
    with pytest.raises(ValueError):
        core.gf2_css_logicals_csr(1, 3, [0, 2], [0], 0, [0], [])
    with pytest.raises(ValueError):
        core.gf2_css_logicals_csr(1, 3, [0, 1], [0], 1, [0, 1], [0])
    # MINOR-1 regression: nrows == 2**64 - 1 with ncols <= 64 must return ValueError, not PanicException.
    u64_max = (1 << 64) - 1
    for ncols in (0, 1, 64, 65):
        with pytest.raises(ValueError):
            core.gf2_css_logicals_csr(u64_max, ncols, [], [], 0, [0], [])
        with pytest.raises(ValueError):
            core.gf2_css_logicals_csr(0, ncols, [0], [], u64_max, [], [])
    # MINOR-2 / MINOR-A regression: huge ncols or TiB-scale sparse inputs must raise
    # MemoryError cleanly (never abort/SIGKILL on overcommitting platforms).
    for huge_n in (1 << 19, 1 << 22, 1 << 25, 1 << 45, 1 << 62, u64_max):
        with pytest.raises(MemoryError):
            core.gf2_css_logicals_csr(0, huge_n, [0], [], 0, [0], [])
    with pytest.raises(MemoryError):
        core.gf2_css_logicals_csr(1, 1 << 45, [0, 0], [], 0, [0], [])
    # Bad indptr with huge ncols still reports shape ValueError before memory check.
    with pytest.raises(ValueError):
        core.gf2_css_logicals_csr(0, 1 << 45, [], [], 0, [0], [])
    empty_huge = sp.csr_matrix((0, 1 << 45), dtype=np.uint8)
    with pytest.raises(MemoryError):
        gf2.css_logicals_csr(empty_huge, empty_huge)
    # R2 MINOR-A repro: nrows_x + nrows_z >= ncols (k_lower == 0) with 1 TiB dense input.
    empty_wide = sp.csr_matrix((1 << 21, 1 << 22), dtype=np.uint8)
    with pytest.raises(MemoryError):
        gf2.css_logicals_csr(empty_wide, empty_wide)


def test_stage3_csr_rank_matmul_1d_reduce_and_canonical_csr_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = pytest.importorskip("qec_core._core")
    rng = np.random.default_rng(1234)

    # Canonical CSR fast path preserves defensive copy and falls back on non-1 uint8 entries.
    a = rng.integers(0, 2, size=(12, 70), dtype=np.uint8)
    csr = gf2.as_binary_csr(a)
    csr_fast = gf2.as_binary_csr(csr)
    assert csr_fast is not csr
    assert csr_fast.has_canonical_format and csr_fast.has_sorted_indices
    csr_fast.data[:] = 0
    assert csr.nnz == int(a.sum())

    csr_twos = csr.copy()
    csr_twos.data[:] = 2
    assert gf2.as_binary_csr(csr_twos).nnz == 0

    # MOD-1 regression: malformed CSR with out-of-bounds or negative indices, or stale
    # has_canonical_format after manual index mutation, must never bypass validation.
    bad_oob = sp.csr_matrix(
        (np.array([1], dtype=np.uint8), np.array([10], dtype=np.int32), np.array([0, 1, 1])),
        shape=(2, 3),
    )
    bad_oob.has_canonical_format = True
    bad_oob.has_sorted_indices = True
    with pytest.raises(ValueError):
        gf2.as_binary_csr(bad_oob)
    with pytest.raises(ValueError):
        gf2.as_binary_dense(bad_oob)

    bad_neg = sp.csr_matrix(
        (np.array([1], dtype=np.uint8), np.array([-1], dtype=np.int32), np.array([0, 1, 1])),
        shape=(2, 3),
    )
    bad_neg.has_canonical_format = True
    bad_neg.has_sorted_indices = True
    with pytest.raises(ValueError):
        gf2.as_binary_csr(bad_neg)
    with pytest.raises(ValueError):
        gf2.as_binary_dense(bad_neg)

    stale_dup = sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 0]], dtype=np.uint8))
    stale_dup.sort_indices()
    stale_dup.has_canonical_format = True
    stale_dup.indices[1] = 0  # manually introduce duplicate in row 0 with stale flag
    cleaned_dup = gf2.as_binary_csr(stale_dup)
    assert np.array_equal(cleaned_dup.toarray(), np.array([[0, 0, 0], [0, 1, 0]], dtype=np.uint8))

    # Sparse rank matches dense rank and rejects oversized/malformed inputs.
    assert gf2.rank(csr) == gf2.rank(a)
    assert core.gf2_rank_csr(12, 70, csr.indptr, csr.indices) == gf2.rank(a)
    with pytest.raises(MemoryError):
        core.gf2_rank_csr(1 << 21, 1 << 22, [0] * ((1 << 21) + 1), [])
    with pytest.raises(ValueError):
        core.gf2_rank_csr(1, 3, [0, 1], [3])

    # gf2_matmul and gf2_matmul_transpose match int64 mod 2 across word boundaries.
    b = rng.integers(0, 2, size=(70, 65), dtype=np.uint8)
    c = rng.integers(0, 2, size=(15, 70), dtype=np.uint8)
    assert np.array_equal(core.gf2_matmul(a, b), (a.astype(np.int64) @ b.astype(np.int64)) % 2)
    assert np.array_equal(
        core.gf2_matmul_transpose(a, c), (a.astype(np.int64) @ c.astype(np.int64).T) % 2
    )

    # 1D reduce & in_rowspace Rust vs Python fallback parity (including non-0/1 uint8 & empty).
    rref_rows, piv = gf2.rref(a)
    v_non01 = rng.integers(0, 10, size=70, dtype=np.uint8)
    res_rs = gf2.reduce(v_non01, rref_rows, piv)
    in_rs = gf2.in_rowspace(v_non01, rref_rows, piv)
    empty_res_rs = gf2.reduce(np.zeros(0, dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8), [])
    empty_in_rs = gf2.in_rowspace(np.zeros(0, dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8), [])
    no_piv_rs = gf2.reduce(v_non01, np.zeros((0, 70), dtype=np.uint8), [])

    monkeypatch.setattr(gf2, "_core", None)
    assert np.array_equal(res_rs, gf2.reduce(v_non01, rref_rows, piv))
    assert in_rs == gf2.in_rowspace(v_non01, rref_rows, piv)
    assert np.array_equal(
        empty_res_rs, gf2.reduce(np.zeros(0, dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8), [])
    )
    assert empty_in_rs is True
    assert np.array_equal(no_piv_rs, v_non01 & 1)
