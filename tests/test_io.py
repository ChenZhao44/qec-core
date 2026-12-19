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


def test_npz_dense_csr_suffix_and_validation(tmp_path: Path) -> None:
    h = _sample_matrix()
    p_csr = tmp_path / "code_csr.npz"
    out_p = io.save_npz(p_csr, h, h, extra_tag=42)
    assert out_p == p_csr and out_p.exists()
    loaded = io.load_npz(p_csr)
    assert np.array_equal(loaded["Hx"].toarray(), h)
    assert np.array_equal(loaded["Hz"].toarray(), h)

    # Non-.npz and uppercase .NPZ paths must exist at the exact returned path (N2).
    for fname in ("no_suffix", "UPPER.NPZ"):
        target = tmp_path / fname
        saved = io.save_npz(target, h, h)
        assert saved == target and saved.exists()
        assert np.array_equal(io.load_npz(saved)["Hx"].toarray(), h)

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

    # Incomplete CSR triple raises ValueError (not KeyError) (N6).
    p_inc = tmp_path / "incomplete.npz"
    np.savez(p_inc, Hx_indptr=np.array([0, 1], dtype=np.int64), Hz=h)
    with pytest.raises(ValueError):
        io.load_npz(p_inc)

    # Float shape rejected (N6).
    p_fshape = tmp_path / "fshape.npz"
    np.savez(
        p_fshape,
        Hx_indptr=np.array([0, 1], dtype=np.int64),
        Hx_indices=np.array([0], dtype=np.int64),
        Hx_shape=np.array([1.0, 2.7]),
        Hz=h,
    )
    with pytest.raises(ValueError):
        io.load_npz(p_fshape)

    # Duplicate CSR indices rejected by default, cancel mod 2 when allow_duplicates=True (N5).
    p_dup = tmp_path / "dup_csr.npz"
    np.savez(
        p_dup,
        Hx_indptr=np.array([0, 2], dtype=np.int64),
        Hx_indices=np.array([1, 1], dtype=np.int64),
        Hx_shape=np.array([1, 3], dtype=np.int64),
        Hz=np.zeros((1, 3), dtype=np.uint8),
    )
    with pytest.raises(ValueError):
        io.load_npz(p_dup)
    assert io.load_npz(p_dup, allow_duplicates=True)["Hx"].nnz == 0

    # Out-of-bounds CSR index rejected.
    p_oob = tmp_path / "oob_csr.npz"
    np.savez(
        p_oob,
        Hx_indptr=np.array([0, 1], dtype=np.int64),
        Hx_indices=np.array([3], dtype=np.int64),
        Hx_shape=np.array([1, 3], dtype=np.int64),
        Hz=np.zeros((1, 3), dtype=np.uint8),
    )
    with pytest.raises(ValueError):
        io.load_npz(p_oob)


def test_mtx_coordinate_array_symmetric_skew_and_errors(tmp_path: Path) -> None:
    h = _sample_matrix()
    p = tmp_path / "h.mtx"
    io.write_mtx(p, h, comment="Steane H")
    assert np.array_equal(io.read_mtx(p).toarray(), h)

    # Symmetric coordinate matrix.
    p_sym = tmp_path / "sym.mtx"
    p_sym.write_text("%%MatrixMarket matrix coordinate pattern symmetric\n3 3 2\n1 1\n3 1\n")
    expected_sym = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.uint8)
    assert np.array_equal(io.read_mtx(p_sym).toarray(), expected_sym)

    # Skew-symmetric array format stores strict lower triangle: n(n-1)/2 values (N4).
    p_skew = tmp_path / "skew.mtx"
    p_skew.write_text("%%MatrixMarket matrix array integer skew-symmetric\n3 3\n1\n0\n1\n")
    expected_skew = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.uint8)
    assert np.array_equal(io.read_mtx(p_skew).toarray(), expected_skew)

    # Skew-symmetric coordinate format forbids diagonal entries (N15).
    p_skew_diag = tmp_path / "skew_diag.mtx"
    p_skew_diag.write_text(
        "%%MatrixMarket matrix coordinate integer skew-symmetric\n3 3 1\n1 1 1\n"
    )
    with pytest.raises(ValueError):
        io.read_mtx(p_skew_diag)

    # Dense array format (column-major) with exact real values.
    p_arr = tmp_path / "arr.mtx"
    p_arr.write_text(
        "%%MatrixMarket matrix array real general\n2 3\n1.0\n0.0\n0.0\n1.0\n3.0\n2.0\n"
    )
    expected_arr = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.uint8)
    assert np.array_equal(io.read_mtx(p_arr).toarray(), expected_arr)

    # Complex and hermitian headers rejected (N4).
    for hdr in (
        "%%MatrixMarket matrix coordinate complex general\n",
        "%%MatrixMarket matrix coordinate integer hermitian\n",
    ):
        p_cx = tmp_path / "cx.mtx"
        p_cx.write_text(hdr + "2 2 1\n1 1 1 0\n")
        with pytest.raises(ValueError):
            io.read_mtx(p_cx)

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
    e = [[0, 1, -1], [2, 4, 5]]
    d = [[1, 2, 0], [3, -1, 4]]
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


def test_alist_padding_crosscheck_and_validation(tmp_path: Path) -> None:
    h = _sample_matrix()
    for ext in (".mtx", ".alist", ".txt", ".npy"):
        p = tmp_path / f"mat{ext}"
        io.write_matrix(p, h)
        got = io.read_matrix(p)
        assert np.array_equal(got.toarray(), h), ext

    # Both sections padded.
    p_pad = tmp_path / "padded.alist"
    p_pad.write_text("3 2\n2 2\n1 2 1\n2 2\n1 0\n1 2\n2 0\n1 2\n2 3\n")
    expected_3x2 = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    assert np.array_equal(io.read_alist(p_pad).toarray(), expected_3x2)

    # B1 regression: padded columns + unpadded rows.
    p_mixed = tmp_path / "mixed.alist"
    p_mixed.write_text("4 2\n2 3\n1 2 1 1\n3 2\n1 0\n1 2\n2 0\n1 0\n1 2 4\n2 3\n")
    expected_mixed = np.array([[1, 1, 0, 1], [0, 1, 1, 0]], dtype=np.uint8)
    assert np.array_equal(io.read_alist(p_mixed).toarray(), expected_mixed)

    # B1 regression: padded columns with omitted row section.
    p_norow = tmp_path / "norow.alist"
    p_norow.write_text("3 2\n2 2\n1 2 1\n2 2\n1 0\n1 2\n2 0\n")
    assert np.array_equal(io.read_alist(p_norow).toarray(), expected_3x2)

    # B1 regression: inconsistent row vs column section rejected.
    p_mismatch = tmp_path / "mismatch.alist"
    p_mismatch.write_text("3 2\n2 2\n1 2 1\n2 2\n1 0\n1 2\n2 0\n1 3\n2 3\n")
    with pytest.raises(ValueError):
        io.read_alist(p_mismatch)

    # B1 regression: col_w > max_cw rejected.
    p_hdr = tmp_path / "bad_hdr.alist"
    p_hdr.write_text("2 2\n1 2\n2 1\n2 1\n1 2\n1\n1 2\n1\n")
    with pytest.raises(ValueError):
        io.read_alist(p_hdr)

    # B1 regression: duplicate row index inside a column rejected.
    p_dup = tmp_path / "dup.alist"
    p_dup.write_text("2 2\n2 2\n2 0\n2 0\n1 1\n1 1\n")
    with pytest.raises(ValueError):
        io.read_alist(p_dup)

    # Ragged 01txt rejected.
    p_rag = tmp_path / "rag.txt"
    p_rag.write_text("101\n10\n")
    with pytest.raises(ValueError):
        io.read_01txt(p_rag)
