from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qec_core import gf2, symplectic


def _five_qubit_paulis() -> list[str]:
    return ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]


def test_pauli_round_trip_and_weights() -> None:
    single = symplectic.pauli_to_symplectic("IXYZ_")
    assert single.shape == (10,)
    assert symplectic.symplectic_to_pauli(single) == "IXYZI"
    assert symplectic.symplectic_weight(single) == 3

    mat = symplectic.pauli_to_symplectic(_five_qubit_paulis())
    assert mat.shape == (4, 10)
    assert [symplectic.symplectic_to_pauli(mat[i], 5) for i in range(4)] == _five_qubit_paulis()
    assert np.array_equal(symplectic.symplectic_weights(mat), np.array([4, 4, 4, 4]))
    assert symplectic.symplectic_is_commuting(mat)

    empty = symplectic.pauli_to_symplectic([], n=5)
    assert empty.shape == (0, 10)
    assert symplectic.symplectic_to_pauli(np.zeros(0, dtype=np.uint8)) == ""
    assert symplectic.symplectic_weight(np.zeros(0, dtype=np.uint8)) == 0


@pytest.mark.parametrize("use_rust", [True, False])
def test_five_qubit_symplectic_logicals(monkeypatch: pytest.MonkeyPatch, use_rust: bool) -> None:
    if not use_rust:
        monkeypatch.setattr(gf2, "_core", None)
    else:
        pytest.importorskip("qec_core._core")

    s = symplectic.pauli_to_symplectic(_five_qubit_paulis())
    lx, lz = symplectic.symplectic_logicals(s)
    assert lx.shape == (1, 10)
    assert lz.shape == (1, 10)
    assert not np.any(symplectic.symplectic_product(lx, s))
    assert not np.any(symplectic.symplectic_product(lz, s))
    assert not np.any(symplectic.symplectic_product(lx, lx))
    assert not np.any(symplectic.symplectic_product(lz, lz))
    assert np.array_equal(symplectic.symplectic_product(lx, lz), np.eye(1, dtype=np.uint8))
    assert gf2.rank(np.vstack([s, lx, lz])) == 6


def test_symplectic_validation_errors() -> None:
    with pytest.raises(ValueError):
        symplectic.pauli_to_symplectic("IXQ")
    with pytest.raises(ValueError):
        symplectic.pauli_to_symplectic(["IX", "XYZ"])
    with pytest.raises(ValueError):
        symplectic.pauli_to_symplectic("IX", n=3)
    with pytest.raises(ValueError):
        symplectic.symplectic_to_pauli(np.zeros(3, dtype=np.uint8))
    with pytest.raises(ValueError):
        symplectic.symplectic_to_pauli(np.zeros(4, dtype=np.uint8), n=3)
    with pytest.raises(ValueError):
        symplectic.symplectic_weight(np.zeros(3, dtype=np.uint8))
    with pytest.raises(ValueError):
        symplectic.symplectic_product(
            np.zeros((1, 4), dtype=np.uint8), np.zeros((1, 6), dtype=np.uint8)
        )
    # Non-commuting generators (X and Z on qubit 0).
    bad = symplectic.pauli_to_symplectic(["XI", "ZI"])
    assert not symplectic.symplectic_is_commuting(bad)
    with pytest.raises(ValueError):
        symplectic.symplectic_logicals(bad)


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 20), st.integers(0, 2**32 - 1))
def test_random_stabilizer_symplectic_logicals(n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    # Build a random commuting isotropic subspace incrementally.
    rows: list[np.ndarray] = []
    target_r = int(rng.integers(0, n + 1))
    for _ in range(target_r * 4):
        if len(rows) >= target_r:
            break
        cand = rng.integers(0, 2, size=2 * n, dtype=np.uint8)
        if not cand.any():
            continue
        if rows and np.any(symplectic.symplectic_product(np.stack(rows), cand)):
            continue
        rows.append(cand)
    s = np.stack(rows) if rows else np.zeros((0, 2 * n), dtype=np.uint8)
    assert symplectic.symplectic_is_commuting(s)

    r_s = gf2.rank(s)
    k = n - r_s
    lx, lz = symplectic.symplectic_logicals(s)
    assert lx.shape == (k, 2 * n)
    assert lz.shape == (k, 2 * n)
    assert lx is not lz
    if k > 0:
        assert not np.any(symplectic.symplectic_product(lx, s))
        assert not np.any(symplectic.symplectic_product(lz, s))
        assert not np.any(symplectic.symplectic_product(lx, lx))
        assert not np.any(symplectic.symplectic_product(lz, lz))
        assert np.array_equal(symplectic.symplectic_product(lx, lz), np.eye(k, dtype=np.uint8))
        assert gf2.rank(np.vstack([s, lx, lz])) == r_s + 2 * k


def test_symplectic_rust_and_python_bit_identical_across_word_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("qec_core._core")
    rng = np.random.default_rng(777)

    # Case-insensitive, whitespace, empty, and non-ASCII error handling for Pauli parsing.
    assert np.array_equal(
        symplectic.pauli_to_symplectic("  i x y z _  ".replace(" ", "")),
        symplectic.pauli_to_symplectic("IXYZ_"),
    )
    assert np.array_equal(
        symplectic.pauli_to_symplectic("  ixyz_  "),
        symplectic.pauli_to_symplectic("IXYZ_"),
    )
    assert symplectic.pauli_to_symplectic("").shape == (0,)
    assert symplectic.pauli_to_symplectic(["", ""]).shape == (2, 0)
    with pytest.raises(ValueError, match="Invalid Pauli character"):
        symplectic.pauli_to_symplectic("XΩZ")
    with pytest.raises(ValueError, match="row 1, index 1"):
        symplectic.pauli_to_symplectic(["IX", "XΩ"])
    # MINOR-1 regression: Turkish dotless 'ı' (U+0131, upper-cases to 'I') must raise ValueError.
    for bad_dotless in ("ı", "ı" * 40, "X" * 35 + "ı"):
        with pytest.raises(ValueError, match="Invalid Pauli character"):
            symplectic.pauli_to_symplectic(bad_dotless)
    with pytest.raises(ValueError, match="row 1, index 0"):
        symplectic.pauli_to_symplectic(["X", "ı"])

    for n in (1, 63, 64, 65, 130):
        u = rng.integers(0, 2, size=(11, 2 * n), dtype=np.uint8)
        v = rng.integers(0, 2, size=(13, 2 * n), dtype=np.uint8)
        prod_rs = symplectic.symplectic_product(u, v)

        # Build a commuting stabilizer set (pure X generators) to compare logicals bit-for-bit.
        s = np.zeros((min(5, n), 2 * n), dtype=np.uint8)
        for r in range(s.shape[0]):
            s[r, r] = 1
            if n > 64:
                s[r, 64] = 1
        lx_rs, lz_rs = symplectic.symplectic_logicals(s)

        monkeypatch.setattr(gf2, "_core", None)
        prod_py = symplectic.symplectic_product(u, v)
        lx_py, lz_py = symplectic.symplectic_logicals(s)
        monkeypatch.undo()

        assert np.array_equal(prod_rs, prod_py)
        assert np.array_equal(lx_rs, lx_py)
        assert np.array_equal(lz_rs, lz_py)
