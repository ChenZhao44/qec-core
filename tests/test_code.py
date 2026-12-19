from __future__ import annotations

from pathlib import Path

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


def test_css_code_basics_and_defensive_copies(tmp_path: Path) -> None:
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


def test_css_code_supplied_logicals_and_from_any() -> None:
    hx, hz = _toric_l2()
    lx, lz = gf2.css_logicals(hx, hz)

    # Supplying both canonical duals succeeds.
    c_both = CSSCode(hx, hz, lx=lx, lz=lz, name="toric")
    assert c_both.k == 2
    assert np.array_equal(c_both.lx_dense, lx)
    assert np.array_equal(c_both.lz_dense, lz)

    # Supplying only lx automatically computes the exact dual lz.
    c_only_x = CSSCode(hx, hz, lx=lx)
    assert np.array_equal(
        (c_only_x.lx_dense.astype(np.int64) @ c_only_x.lz_dense.astype(np.int64).T) % 2,
        np.eye(2, dtype=np.uint8),
    )

    # Swapped non-dual pair rejected when require_dual_logicals=True, accepted when False.
    lz_swapped = lz[[1, 0]]
    with pytest.raises(ValueError):
        CSSCode(hx, hz, lx=lx, lz=lz_swapped)
    c_nondual = CSSCode(hx, hz, lx=lx, lz=lz_swapped, require_dual_logicals=False)
    assert c_nondual.k == 2

    # Dual swaps X and Z.
    dual = c_both.dual()
    assert np.array_equal(dual.hx_dense, hz)
    assert np.array_equal(dual.hz_dense, hx)
    assert np.array_equal(dual.lx_dense, lz)
    assert np.array_equal(dual.lz_dense, lx)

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


def test_stabilizer_code_five_qubit_and_isometry() -> None:
    gens = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    code = StabilizerCode.from_paulis(gens, name="five_qubit")
    assert code.n == 5
    assert code.num_generators == 4
    assert code.rank == 4
    assert code.k == 1
    assert code.is_commuting()
    assert code.paulis() == gens

    # Stabilizers and identity are not nontrivial logicals; XXXXX and ZZZZZ are.
    assert not code.is_logical("IIIII")
    assert not code.is_logical("XZZXI")
    assert not code.is_logical("XIIII")
    assert code.is_logical("XXXXX")
    assert code.is_logical("ZZZZZ")

    lx, lz = code.logicals()
    assert lx.shape == (1, 10) and lz.shape == (1, 10)
    assert code.is_logical(lx[0])
    assert code.is_logical(lz[0])
    assert np.array_equal(symplectic.symplectic_product(lx, lz), np.eye(1, dtype=np.uint8))

    # Bierbrauer isometry CSS code has valid orthogonality and width 3n.
    iso = code.to_css_isometry()
    assert iso.n == 15
    assert iso.is_orthogonal()
    # Map logical XXXXX -> (a, b, a^b) = (11111, 00000, 11111), weight 10 = 2 * 5.
    u = symplectic.pauli_to_symplectic("XXXXX")
    y = np.concatenate([u[:5], u[5:], u[:5] ^ u[5:]])
    assert np.all(gf2.zero_syndrome(iso.hz_dense, y))
    r_iso, p_iso = gf2.rref(iso.hx_dense)
    assert not gf2.in_rowspace(y, r_iso, p_iso)

    # CSS -> Stabilizer round-trip preserves k.
    steane = CSSCode(_steane_h(), _steane_h(), name="steane")
    stab = steane.to_stabilizer()
    assert stab.n == 7 and stab.k == 1 and stab.is_commuting()
    assert len(stab.fingerprint()) == 64


def test_as_binary_csr_bool_duplicates_cancel_mod2() -> None:
    # Duplicate entries in bool sparse matrices must cancel mod 2 (not OR to 1).
    coo = sp.coo_matrix(
        (np.array([True, True, True], dtype=bool), ([0, 0, 1], [1, 1, 2])),
        shape=(2, 3),
    )
    csr = gf2.as_binary_csr(coo)
    expected = np.array([[0, 0, 0], [0, 0, 1]], dtype=np.uint8)
    assert np.array_equal(csr.toarray(), expected)
    assert csr.dtype == np.uint8
    assert csr.nnz == 1


def test_css_fingerprint_matches_qecdist_v1_formula() -> None:
    import hashlib

    hx, hz = _toric_l2()
    h = hashlib.sha256()
    h.update(f"qecdist-css-v1:{hx.shape[1]}:{hx.shape[0]}:{hz.shape[0]}:".encode())
    h.update(np.packbits(hx, axis=1).tobytes())
    h.update(b"|")
    h.update(np.packbits(hz, axis=1).tobytes())
    assert io.css_fingerprint(hx, hz) == h.hexdigest()
