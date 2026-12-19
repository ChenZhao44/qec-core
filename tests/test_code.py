from __future__ import annotations

import hashlib
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
import scipy.sparse as sp
from qec_core import CSSCode, StabilizerCode, gf2, io, symplectic


def _steane_h() -> np.ndarray:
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
def test_css_code_basics_and_defensive_copies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_rust: bool
) -> None:
    if not use_rust:
        monkeypatch.setattr(gf2, "_core", None)
    else:
        pytest.importorskip("qec_core._core")

    h = _steane_h()
    code = CSSCode(h, h, name="steane")
    assert code.n == 7
    assert code.num_checks_x == 3
    assert code.num_checks_z == 3
    assert code.rank_x == 3
    assert code.rank_z == 3
    assert code.k == 1
    assert code.is_orthogonal()
    assert code.max_check_weight() == (4, 4)
    assert code.max_qubit_degree() == (3, 3)

    # Mutating returned matrices must not corrupt internal state.
    hx_copy = code.hx
    hx_copy.data[:] = 0
    hx_copy.eliminate_zeros()
    assert code.hx.nnz == 12

    assert np.array_equal((code.lx_dense @ code.lz_dense.T) % 2, np.eye(1, dtype=np.uint8))

    sx = code.sector("x")
    sz = code.sector("z")
    assert sx.n == 7 and sz.n == 7
    assert np.array_equal(sx.h_check_dense, h)
    assert np.array_equal(sz.h_stab_dense, h)

    # Round-trip via .npz and .mtx.
    npz_path = tmp_path / "steane.npz"
    code.to_npz(npz_path, include_logicals=True)
    loaded = CSSCode.from_npz(npz_path)
    assert loaded.fingerprint() == code.fingerprint()
    assert np.array_equal(loaded.lx_dense, code.lx_dense)
    assert np.array_equal(loaded.lz_dense, code.lz_dense)

    px, pz = code.to_mtx(tmp_path / "steane")
    loaded_mtx = CSSCode.from_file(px, pz)
    assert loaded_mtx.fingerprint() == code.fingerprint()
    loaded_stem = CSSCode.from_file(tmp_path / "steane_")
    assert loaded_stem.fingerprint() == code.fingerprint()


@pytest.mark.parametrize("use_rust", [True, False])
def test_css_code_supplied_logicals_edge_cases_and_from_any(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_rust: bool
) -> None:
    if not use_rust:
        monkeypatch.setattr(gf2, "_core", None)
    else:
        pytest.importorskip("qec_core._core")

    hx, hz = _toric_l2()
    lx, lz = gf2.css_logicals(hx, hz)

    # Supplying both canonical duals succeeds.
    c_both = CSSCode(hx, hz, lx=lx, lz=lz, name="toric")
    assert c_both.k == 2
    assert np.array_equal(c_both.lx_dense, lx)
    assert np.array_equal(c_both.lz_dense, lz)

    # Supplying only lx or only lz automatically computes the exact dual partner.
    c_only_x = CSSCode(hx, hz, lx=lx)
    assert np.array_equal(
        (c_only_x.lx_dense.astype(np.int64) @ c_only_x.lz_dense.astype(np.int64).T) % 2,
        np.eye(2, dtype=np.uint8),
    )
    c_only_z = CSSCode(hx, hz, lz=lz)
    assert np.array_equal(
        (c_only_z.lx_dense.astype(np.int64) @ c_only_z.lz_dense.astype(np.int64).T) % 2,
        np.eye(2, dtype=np.uint8),
    )

    # Rank-deficient / dependent lx is rejected.
    lx_dep = np.vstack([lx[0], lx[0] ^ hx[0]])
    with pytest.raises(ValueError):
        CSSCode(hx, hz, lx=lx_dep)

    # Swapped non-dual pair rejected when require_dual_logicals=True, accepted when False.
    lz_swapped = lz[[1, 0]]
    with pytest.raises(ValueError):
        CSSCode(hx, hz, lx=lx, lz=lz_swapped)
    c_nondual = CSSCode(hx, hz, lx=lx, lz=lz_swapped, require_dual_logicals=False)
    assert c_nondual.k == 2
    assert (
        CSSCode.from_any(
            MappingProxyType({"Hx": hx, "Hz": hz, "Lx": lx, "Lz": lz_swapped}),
            require_dual_logicals=False,
        ).k
        == 2
    )

    # validate=False with wrong logical row count still computes true k from ranks (N7).
    steane_h = _steane_h()
    bad_l = np.zeros((2, 7), dtype=np.uint8)
    c_unval = CSSCode(steane_h, steane_h, lx=bad_l, lz=bad_l, validate=False)
    assert c_unval.k == 1

    # Edge dimensions: mx=0, mz=0, and n=0.
    c_no_x = CSSCode(np.zeros((0, 4), dtype=np.uint8), np.eye(4, dtype=np.uint8))
    assert c_no_x.k == 0 and c_no_x.lx.shape == (0, 4) and c_no_x.lz.shape == (0, 4)
    c_no_z = CSSCode(np.zeros((0, 4), dtype=np.uint8), np.zeros((0, 4), dtype=np.uint8))
    assert c_no_z.k == 4 and c_no_z.lx.shape == (4, 4)
    c_zero_n = CSSCode(np.zeros((0, 0), dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8))
    assert c_zero_n.n == 0 and c_zero_n.k == 0

    # Dual swaps X and Z and accepts optional metadata.
    dual = c_both.dual(metadata={"role": "dual"})
    assert np.array_equal(dual.hx_dense, hz)
    assert np.array_equal(dual.hz_dense, hx)
    assert np.array_equal(dual.lx_dense, lz)
    assert np.array_equal(dual.lz_dense, lx)
    assert dual.metadata == {"role": "dual"}

    # Directory discovery ignores Lx/Lz and handles hx_matrix/hz_matrix & glob chars (N3).
    dir_lx = tmp_path / "with_logicals"
    dir_lx.mkdir()
    io.write_matrix(dir_lx / "Hx.npy", hx)
    io.write_matrix(dir_lx / "Hz.npy", hz)
    io.write_matrix(dir_lx / "Lx.npy", lx)
    io.write_matrix(dir_lx / "Lz.npy", lz)
    assert CSSCode.from_file(dir_lx).fingerprint() == c_both.fingerprint()

    dir_mat = tmp_path / "matrix_names"
    dir_mat.mkdir()
    io.write_mtx(dir_mat / "hx_matrix.mtx", hx)
    io.write_mtx(dir_mat / "hz_matrix.mtx", hz)
    assert CSSCode.from_file(dir_mat).fingerprint() == c_both.fingerprint()

    glob_stem = tmp_path / "code[1]"
    io.write_mtx(tmp_path / "code[1]_Hx.mtx", hx)
    io.write_mtx(tmp_path / "code[1]_Hz.mtx", hz)
    assert CSSCode.from_file(glob_stem).fingerprint() == c_both.fingerprint()

    # B2 regression: bare stems without separator (<stem>X.mtx, <stem>Hx.alist, Q<sector>40.mtx).
    io.write_mtx(tmp_path / "tryX.mtx", hx)
    io.write_mtx(tmp_path / "tryZ.mtx", hz)
    assert CSSCode.from_file(tmp_path / "try").fingerprint() == c_both.fingerprint()
    io.write_alist(tmp_path / "stHx.alist", hx)
    io.write_alist(tmp_path / "stHz.alist", hz)
    assert CSSCode.from_file(tmp_path / "st").fingerprint() == c_both.fingerprint()
    io.write_mtx(tmp_path / "QX40.mtx", hx)
    io.write_mtx(tmp_path / "QZ40.mtx", hz)
    assert CSSCode.from_file(tmp_path / "Q").fingerprint() == c_both.fingerprint()

    # from_any variants.
    assert CSSCode.from_any(c_both) is c_both
    assert CSSCode.from_any((hx, hz)).fingerprint() == c_both.fingerprint()
    assert CSSCode.from_any({"Hx": hx, "Hz": hz}).fingerprint() == c_both.fingerprint()

    class _Duck:
        matrix_x = hx
        matrix_z = hz

    assert CSSCode.from_any(_Duck()).fingerprint() == c_both.fingerprint()

    with pytest.raises(TypeError):
        CSSCode.from_any(12345)


@pytest.mark.parametrize("use_rust", [True, False])
def test_stabilizer_code_five_qubit_isometry_and_brute_force(
    monkeypatch: pytest.MonkeyPatch, use_rust: bool
) -> None:
    if not use_rust:
        monkeypatch.setattr(gf2, "_core", None)
    else:
        pytest.importorskip("qec_core._core")

    gens = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    # Include a redundant generator (product of first two: XZZXI * IXZZX = XYIYX) and an identity row.
    gens_redundant = gens + ["XYIYX", "IIIII"]
    code = StabilizerCode.from_paulis(gens_redundant, name="five_qubit")
    assert code.n == 5
    assert code.num_generators == 6
    assert code.rank == 4
    assert code.k == 1
    assert code.is_commuting()
    assert code.paulis() == gens_redundant

    assert not code.is_logical("IIIII")
    assert not code.is_logical("XZZXI")
    assert not code.is_logical("XYIYX")
    assert not code.is_logical("XIIII")
    assert code.is_logical("XXXXX")
    assert code.is_logical("ZZZZZ")

    lx, lz = code.logicals()
    assert lx.shape == (1, 10) and lz.shape == (1, 10)
    assert code.is_logical(lx[0])
    assert code.is_logical(lz[0])
    assert np.array_equal(symplectic.symplectic_product(lx, lz), np.eye(1, dtype=np.uint8))

    # Exhaustive brute-force check on a [[3, 1, 1]] code: is_logical and d_X(iso) == 2*d(S).
    small = StabilizerCode.from_paulis(["ZZI", "IZZ"], name="rep3_z")
    iso = small.to_css_isometry()
    assert iso.n == 9 and iso.is_orthogonal()
    r_s, p_s = gf2.rref(small.s_dense)
    min_stab_d = 999
    for bits in range(1, 1 << 6):
        u = np.array([(bits >> i) & 1 for i in range(6)], dtype=np.uint8)
        commutes = not np.any(symplectic.symplectic_product(small.s_dense, u))
        in_stab = gf2.in_rowspace(u, r_s, p_s)
        expected = commutes and not in_stab
        assert small.is_logical(u) == expected
        if expected:
            min_stab_d = min(min_stab_d, symplectic.symplectic_weight(u))
    assert min_stab_d == 1

    # Brute-force X-sector distance of Bierbrauer isometry over F_2^9.
    r_hx, p_hx = gf2.rref(iso.hx_dense)
    min_iso_dx = 999
    for bits in range(1, 1 << 9):
        y = np.array([(bits >> i) & 1 for i in range(9)], dtype=np.uint8)
        if np.all(gf2.zero_syndrome(iso.hz_dense, y)) and not gf2.in_rowspace(y, r_hx, p_hx):
            min_iso_dx = min(min_iso_dx, int(y.sum()))
    assert min_iso_dx == 2 * min_stab_d

    # CSS -> Stabilizer round-trip preserves k.
    steane = CSSCode(_steane_h(), _steane_h(), name="steane")
    stab = steane.to_stabilizer()
    assert stab.n == 7 and stab.k == 1 and stab.is_commuting()
    assert len(stab.fingerprint()) == 64


def test_as_binary_csr_bool_duplicates_cancel_mod2() -> None:
    coo = sp.coo_matrix(
        (np.array([True, True, True], dtype=bool), ([0, 0, 1], [1, 1, 2])),
        shape=(2, 3),
    )
    csr = gf2.as_binary_csr(coo)
    expected = np.array([[0, 0, 0], [0, 0, 1]], dtype=np.uint8)
    assert np.array_equal(csr.toarray(), expected)
    assert csr.dtype == np.uint8
    assert csr.nnz == 1


@pytest.mark.parametrize(
    ("n", "mx", "mz"),
    [(0, 0, 0), (7, 3, 3), (8, 4, 4), (9, 0, 3), (9, 3, 0), (17, 520, 4)],
)
def test_css_fingerprint_matches_qecdist_v1_formula_edge_sizes(n: int, mx: int, mz: int) -> None:
    rng = np.random.default_rng(1000 + n * 17 + mx)
    hx = rng.integers(0, 2, size=(mx, n), dtype=np.uint8)
    hz = rng.integers(0, 2, size=(mz, n), dtype=np.uint8)
    h = hashlib.sha256()
    h.update(f"qecdist-css-v1:{n}:{mx}:{mz}:".encode())
    h.update(np.packbits(hx, axis=1).tobytes())
    h.update(b"|")
    h.update(np.packbits(hz, axis=1).tobytes())
    assert io.css_fingerprint(hx, hz) == h.hexdigest()
    assert io.css_fingerprint(sp.csr_matrix(hx), sp.csr_matrix(hz)) == h.hexdigest()
