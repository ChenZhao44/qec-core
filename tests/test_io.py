from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from qec_core import io


def _sample_matrix() -> np.ndarray:
    return np.array(
        [
            [1, 0, 0, 1, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 1],
            [0, 0, 1, 0, 1, 1, 1],
        ],
        dtype=np.uint8,
    )


def test_npz_dense_and_csr_round_trip(tmp_path: Path) -> None:
    h = _sample_matrix()
    p_csr = tmp_path / "code_csr.npz"
    io.save_npz(p_csr, h, h, extra_tag=42)
    loaded = io.load_npz(p_csr)
    assert np.array_equal(loaded["Hx"].toarray(), h)
    assert np.array_equal(loaded["Hz"].toarray(), h)

    # Lowercase dense keys also supported.
    p_dense = tmp_path / "code_dense.npz"
    np.savez(p_dense, hx=h, hz=h)
    loaded_d = io.load_npz(p_dense)
    assert np.array_equal(loaded_d["Hx"].toarray(), h)
    assert np.array_equal(loaded_d["Hz"].toarray(), h)

    # Malformed CSR indptr rejected.
    p_bad = tmp_path / "bad.npz"
    np.savez(
        p_bad,
        Hx_indptr=np.array([0, 2, 1], dtype=np.int64),
        Hx_indices=np.array([0], dtype=np.int64),
        Hx_shape=np.array([2, 3], dtype=np.int64),
        Hz=h,
    )
    with pytest.raises(ValueError):
        io.load_npz(p_bad)


def test_mtx_coordinate_array_symmetric_and_errors(tmp_path: Path) -> None:
    h = _sample_matrix()
    p = tmp_path / "h.mtx"
    io.write_mtx(p, h, comment="Steane H")
    assert np.array_equal(io.read_mtx(p).toarray(), h)

    # Symmetric coordinate matrix.
    p_sym = tmp_path / "sym.mtx"
    p_sym.write_text("%%MatrixMarket matrix coordinate pattern symmetric\n3 3 2\n1 1\n3 1\n")
    expected_sym = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.uint8)
    assert np.array_equal(io.read_mtx(p_sym).toarray(), expected_sym)

    # Dense array format (column-major).
    p_arr = tmp_path / "arr.mtx"
    p_arr.write_text("%%MatrixMarket matrix array integer general\n2 3\n1\n0\n0\n1\n3\n2\n")
    expected_arr = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.uint8)
    assert np.array_equal(io.read_mtx(p_arr).toarray(), expected_arr)

    # Duplicate coordinate rejected by default, cancels mod 2 when allow_duplicates=True.
    p_dup = tmp_path / "dup.mtx"
    p_dup.write_text("%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 1\n1 1 1\n")
    with pytest.raises(ValueError):
        io.read_mtx(p_dup)
    assert io.read_mtx(p_dup, allow_duplicates=True).nnz == 0

    # Non-integer real value rejected.
    p_real = tmp_path / "bad_real.mtx"
    p_real.write_text("%%MatrixMarket matrix coordinate real general\n2 2 1\n1 1 0.5\n")
    with pytest.raises(ValueError):
        io.read_mtx(p_real)


def test_cpm_round_trip_and_validation(tmp_path: Path) -> None:
    p = tmp_path / "sample.cpm"
    e = [[0, 1, 3], [2, 4, 5]]
    d = [[1, 2, 0], [3, 0, 4]]
    io.write_cpm(p, 7, e, d, name="toy_cpm")
    lift, e_out, d_out = io.read_cpm(p)
    assert lift == 7
    assert e_out == e
    assert d_out == d

    # Extra trailing token rejected.
    p_bad = tmp_path / "bad.cpm"
    p_bad.write_text(p.read_text() + "99\n")
    with pytest.raises(ValueError):
        io.read_cpm(p_bad)


def test_alist_01txt_npy_dispatch_round_trip(tmp_path: Path) -> None:
    h = _sample_matrix()
    for ext in (".mtx", ".alist", ".txt", ".npy"):
        p = tmp_path / f"mat{ext}"
        io.write_matrix(p, h)
        got = io.read_matrix(p)
        assert np.array_equal(got.toarray(), h), ext

    # Padded alist (trailing 0s up to max weight).
    p_pad = tmp_path / "padded.alist"
    p_pad.write_text("3 2\n2 2\n1 2 1\n2 2\n1 0\n1 2\n2 0\n1 2\n2 3\n")
    expected = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    assert np.array_equal(io.read_alist(p_pad).toarray(), expected)

    # Ragged 01txt rejected.
    p_rag = tmp_path / "rag.txt"
    p_rag.write_text("101\n10\n")
    with pytest.raises(ValueError):
        io.read_01txt(p_rag)
