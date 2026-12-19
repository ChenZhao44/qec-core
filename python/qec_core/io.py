"""Reading, writing, and fingerprinting QEC parity-check matrices and codes.

Supported formats:
- ``.npz``: compressed CSR triples (``Hx_indptr``/``Hx_indices``/``Hx_shape``) or dense arrays.
- ``.mtx``: MatrixMarket coordinate and dense array formats (mod 2).
- ``.cpm``: ``CPM_CSS_V1`` circulant-permutation exponent files.
- ``.alist``: MacKay alist sparse format.
- ``.txt`` / ``.dat``: dense rows of ``0``/``1`` characters.
- ``.npy``: NumPy dense 2D binary array.
"""

from __future__ import annotations

import hashlib
import io as _io
import math
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from . import gf2

__all__ = [
    "css_fingerprint",
    "load_npz",
    "read_01txt",
    "read_alist",
    "read_cpm",
    "read_matrix",
    "read_mtx",
    "save_npz",
    "stabilizer_fingerprint",
    "write_01txt",
    "write_alist",
    "write_cpm",
    "write_matrix",
    "write_mtx",
]


def _shape2(mat: sp.csr_matrix) -> tuple[int, int]:
    shape = mat.shape
    assert shape is not None and len(shape) == 2
    return int(shape[0]), int(shape[1])


def _parse_mod2_scalar(val_str: str, path: str | Path) -> int:
    try:
        return int(val_str) & 1
    except ValueError:
        try:
            fval = float(val_str)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid numeric value {val_str!r}") from exc
        if not math.isfinite(fval) or abs(fval) > float(1 << 53) or not fval.is_integer():
            raise ValueError(f"{path}: non-integral MatrixMarket value {val_str!r}") from None
        return int(fval) & 1


# -------------------------------------------------------------------- CSR npz


def _csr_from_triples(
    indptr: Any, indices: Any, shape: Any, path: str | Path, key: str
) -> sp.csr_matrix:
    ip = np.asarray(indptr, dtype=np.int64)
    ix = np.asarray(indices, dtype=np.int64)
    sh = tuple(int(x) for x in np.asarray(shape).ravel())
    if len(sh) != 2 or sh[0] < 0 or sh[1] < 0:
        raise ValueError(f"{path}: invalid {key}_shape {sh!r}")
    nrows, ncols = sh
    if ip.ndim != 1 or ip.shape[0] != nrows + 1:
        raise ValueError(f"{path}: {key}_indptr has shape {ip.shape}, expected ({nrows + 1},)")
    if ix.ndim != 1:
        raise ValueError(f"{path}: {key}_indices must be 1D, got shape {ix.shape}")
    if ip[0] != 0 or ip[-1] != ix.shape[0] or np.any(ip[1:] < ip[:-1]):
        raise ValueError(f"{path}: malformed {key}_indptr array")
    if ix.size > 0 and (int(ix.min()) < 0 or int(ix.max()) >= ncols):
        raise ValueError(f"{path}: {key}_indices out of bounds for {ncols} columns")
    ones = np.ones(ix.shape[0], dtype=np.int64)
    mat = sp.csr_matrix((ones, ix, ip), shape=(nrows, ncols), dtype=np.int64)
    mat.sum_duplicates()
    mat.data = (np.asarray(mat.data, dtype=np.int64) & 1).astype(np.uint8)
    mat.eliminate_zeros()
    mat.sort_indices()
    return mat


def load_npz(path: str | Path) -> dict[str, sp.csr_matrix]:
    """Load ``Hx``/``Hz`` (and optional ``Lx``/``Lz``) from a ``.npz`` archive.

    Supports both compressed CSR triples (``Hx_indptr``/``Hx_indices``/``Hx_shape``)
    and dense arrays (``Hx``/``Hz`` or lowercase ``hx``/``hz``).
    """
    p = Path(path)
    out: dict[str, sp.csr_matrix] = {}
    with np.load(p, allow_pickle=False) as data:
        keys = set(data.files)
        for name in ("Hx", "Hz", "Lx", "Lz"):
            low = name.lower()
            if f"{name}_indptr" in keys:
                out[name] = _csr_from_triples(
                    data[f"{name}_indptr"],
                    data[f"{name}_indices"],
                    data[f"{name}_shape"],
                    p,
                    name,
                )
            elif f"{low}_indptr" in keys:
                out[name] = _csr_from_triples(
                    data[f"{low}_indptr"],
                    data[f"{low}_indices"],
                    data[f"{low}_shape"],
                    p,
                    low,
                )
            elif name in keys:
                out[name] = gf2.as_binary_csr(data[name])
            elif low in keys:
                out[name] = gf2.as_binary_csr(data[low])
    if "Hx" not in out or "Hz" not in out:
        raise ValueError(f"{p}: missing Hx or Hz arrays")
    return out


def save_npz(
    path: str | Path,
    hx: Any,
    hz: Any,
    lx: Any | None = None,
    lz: Any | None = None,
    **meta: Any,
) -> Path:
    """Save binary CSS matrices to compressed CSR ``.npz`` format."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for key, mat in (("Hx", hx), ("Hz", hz), ("Lx", lx), ("Lz", lz)):
        if mat is None:
            continue
        csr = gf2.as_binary_csr(mat)
        payload[f"{key}_indptr"] = csr.indptr.astype(np.int64)
        payload[f"{key}_indices"] = csr.indices.astype(np.int64)
        payload[f"{key}_shape"] = np.array(csr.shape, dtype=np.int64)
    for k, v in meta.items():
        payload[f"meta_{k}"] = np.asarray(v)
    np.savez_compressed(str(p), **payload)  # pyright: ignore[reportArgumentType]
    return p


# ---------------------------------------------------------------- MatrixMarket


def read_mtx(path: str | Path, *, allow_duplicates: bool = False) -> sp.csr_matrix:
    """Read a MatrixMarket file into a canonical binary CSR matrix (mod 2).

    Supports ``coordinate`` and dense ``array`` formats, ``pattern``/``integer``/``real``
    fields, and ``general``/``symmetric``/``skew-symmetric``/``hermitian`` headers.
    Duplicate coordinate entries raise ``ValueError`` unless ``allow_duplicates=True``
    (in which case duplicates cancel mod 2).
    """
    p = Path(path)
    raw_lines = p.read_text().splitlines()
    symmetric = False
    is_pattern = False
    is_array = False
    if raw_lines and raw_lines[0].startswith("%%MatrixMarket"):
        hdr = raw_lines[0].lower().split()
        is_array = "array" in hdr
        symmetric = any(tag in hdr for tag in ("symmetric", "skew-symmetric", "hermitian"))
        is_pattern = "pattern" in hdr

    lines = [ln.strip() for ln in raw_lines if ln.strip() and not ln.lstrip().startswith("%")]
    if not lines:
        raise ValueError(f"{p}: empty MatrixMarket file")

    if is_array:
        dims = lines[0].split()
        if len(dims) < 2:
            raise ValueError(f"{p}: malformed MatrixMarket array header")
        nrows, ncols = int(dims[0]), int(dims[1])
        if nrows < 0 or ncols < 0:
            raise ValueError(f"{p}: negative MatrixMarket dimensions {(nrows, ncols)}")
        if symmetric:
            if nrows != ncols:
                raise ValueError(f"{p}: symmetric array must be square, got {(nrows, ncols)}")
            expected = nrows * (nrows + 1) // 2
            if len(lines) - 1 < expected:
                raise ValueError(f"{p}: expected {expected} values, found {len(lines) - 1}")
            dense = np.zeros((nrows, ncols), dtype=np.uint8)
            idx = 1
            for col in range(ncols):
                for row in range(col, nrows):
                    bit = _parse_mod2_scalar(lines[idx], p)
                    idx += 1
                    if bit:
                        dense[row, col] = 1
                        dense[col, row] = 1
            return gf2.as_binary_csr(dense)
        expected = nrows * ncols
        if len(lines) - 1 < expected:
            raise ValueError(f"{p}: expected {expected} values, found {len(lines) - 1}")
        vals = np.array(
            [_parse_mod2_scalar(ln, p) for ln in lines[1 : 1 + expected]],
            dtype=np.uint8,
        )
        return gf2.as_binary_csr(vals.reshape(ncols, nrows).T)

    dims = lines[0].split()
    if len(dims) < 3:
        raise ValueError(f"{p}: malformed MatrixMarket coordinate header")
    nrows, ncols, nnz = int(dims[0]), int(dims[1]), int(dims[2])
    if nrows < 0 or ncols < 0 or nnz < 0:
        raise ValueError(f"{p}: negative MatrixMarket dimensions {(nrows, ncols, nnz)}")
    if symmetric and nrows != ncols:
        raise ValueError(f"{p}: symmetric MatrixMarket matrix must be square, got {(nrows, ncols)}")
    if nnz == 0:
        return sp.csr_matrix((nrows, ncols), dtype=np.uint8)
    if len(lines) - 1 < nnz:
        raise ValueError(f"{p}: expected {nnz} coordinate lines, found {len(lines) - 1}")

    seen: set[tuple[int, int]] = set()
    rows: list[int] = []
    cols: list[int] = []
    for ln in lines[1 : 1 + nnz]:
        parts = ln.split()
        if len(parts) < 2:
            raise ValueError(f"{p}: malformed coordinate line {ln!r}")
        r = int(parts[0]) - 1
        c = int(parts[1]) - 1
        if not (0 <= r < nrows and 0 <= c < ncols):
            raise ValueError(
                f"{p}: coordinate ({r + 1}, {c + 1}) out of bounds for {nrows}x{ncols}"
            )
        if not allow_duplicates and (r, c) in seen:
            raise ValueError(f"{p}: duplicate coordinate ({r + 1}, {c + 1})")
        seen.add((r, c))

        bit = 1
        if not is_pattern and len(parts) >= 3:
            bit = _parse_mod2_scalar(parts[2], p)

        if bit:
            rows.append(r)
            cols.append(c)
            if symmetric and r != c:
                if not allow_duplicates and (c, r) in seen:
                    raise ValueError(f"{p}: symmetric duplicate ({c + 1}, {r + 1})")
                seen.add((c, r))
                rows.append(c)
                cols.append(r)

    mat = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.int64), (rows, cols)),
        shape=(nrows, ncols),
        dtype=np.int64,
    )
    mat.sum_duplicates()
    mat.data = (np.asarray(mat.data, dtype=np.int64) & 1).astype(np.uint8)
    mat.eliminate_zeros()
    mat.sort_indices()
    return mat


def write_mtx(path: str | Path, mat: Any, comment: str | None = None) -> Path:
    """Write a binary matrix as MatrixMarket ``coordinate integer general``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    csr = gf2.as_binary_csr(mat)
    nrows, ncols = _shape2(csr)
    coo = csr.tocoo()
    buf = _io.StringIO()
    buf.write("%%MatrixMarket matrix coordinate integer general\n")
    if comment:
        for ln in comment.splitlines():
            buf.write(f"% {ln}\n")
    buf.write(f"{nrows} {ncols} {coo.nnz}\n")
    for r, c in zip(coo.row, coo.col, strict=True):
        buf.write(f"{int(r) + 1} {int(c) + 1} 1\n")
    p.write_text(buf.getvalue())
    return p


# ------------------------------------------------------------------ CPM_CSS_V1


def read_cpm(path: str | Path) -> tuple[int, list[list[int]], list[list[int]]]:
    """Parse a ``CPM_CSS_V1`` exponent file.

    Returns ``(P, E, D)`` where ``E`` has shape ``(Jx, L)`` and ``D`` has shape ``(Jz, L)``.
    """
    p = Path(path)
    tokens = p.read_text().split()
    if len(tokens) < 6 or tokens[0] != "CPM_CSS_V1":
        raise ValueError(f"{p}: expected CPM_CSS_V1 header")
    lift, num_blocks, jx, jz = map(int, tokens[2:6])
    if min(lift, num_blocks, jx, jz) <= 0:
        raise ValueError(
            f"{p}: dimensions (P, L, Jx, Jz) must be positive, got {(lift, num_blocks, jx, jz)}"
        )
    expected = (jx + jz) * num_blocks
    body = tokens[6:]
    if len(body) != expected:
        raise ValueError(f"{p}: expected {expected} exponents, found {len(body)}")
    vals = [int(x) for x in body]
    e_exp = [vals[i * num_blocks : (i + 1) * num_blocks] for i in range(jx)]
    d_exp = [vals[(jx + i) * num_blocks : (jx + i + 1) * num_blocks] for i in range(jz)]
    return lift, e_exp, d_exp


def write_cpm(
    path: str | Path,
    lift: int,
    e_exponents: list[list[int]],
    d_exponents: list[list[int]],
    *,
    name: str = "code",
) -> Path:
    """Write a ``CPM_CSS_V1`` exponent file."""
    if lift <= 0:
        raise ValueError(f"lift must be positive, got {lift}")
    if not e_exponents or not d_exponents:
        raise ValueError("E and D exponent tables must be non-empty")
    num_blocks = len(e_exponents[0])
    if num_blocks <= 0:
        raise ValueError("Exponent rows must be non-empty")
    if any(len(row) != num_blocks for row in e_exponents) or any(
        len(row) != num_blocks for row in d_exponents
    ):
        raise ValueError("Ragged exponent rows in CPM_CSS_V1")
    clean_name = name.strip()
    if not clean_name or any(ch.isspace() for ch in clean_name):
        raise ValueError(f"CPM_CSS_V1 name must be a single non-empty token, got {name!r}")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"CPM_CSS_V1 {clean_name} {lift} {num_blocks} {len(e_exponents)} {len(d_exponents)}"]
    for row in e_exponents:
        lines.append(" ".join(str(int(v)) for v in row))
    for row in d_exponents:
        lines.append(" ".join(str(int(v)) for v in row))
    p.write_text("\n".join(lines) + "\n")
    return p


# ----------------------------------------------------------------------- alist


def read_alist(path: str | Path) -> sp.csr_matrix:
    """Read a MacKay alist file into a canonical binary CSR matrix."""
    p = Path(path)
    toks = p.read_text().split()
    if len(toks) < 4:
        raise ValueError(f"{p}: truncated alist header")
    vals = [int(t) for t in toks]
    n_cols, n_rows, max_cw, max_rw = vals[0], vals[1], vals[2], vals[3]
    if min(n_cols, n_rows, max_cw, max_rw) < 0:
        raise ValueError(f"{p}: negative dimensions in alist header")
    pos = 4
    if pos + n_cols + n_rows > len(vals):
        raise ValueError(f"{p}: truncated alist weight lists")
    col_w = vals[pos : pos + n_cols]
    pos += n_cols
    _row_w = vals[pos : pos + n_rows]
    pos += n_rows
    if any(w < 0 for w in col_w):
        raise ValueError(f"{p}: negative column weight in alist")

    # Alist files either store exact `col_w[j]` entries per column or pad each
    # column to `max_cw` entries with trailing zeros. Detect both cleanly.
    remaining = len(vals) - pos
    padded_total = n_cols * max_cw + n_rows * max_rw
    exact_total = sum(col_w) + sum(_row_w)
    if remaining == padded_total and padded_total != exact_total:
        col_stride: list[int] = [max_cw] * n_cols
    elif remaining >= sum(col_w):
        col_stride = col_w
    else:
        raise ValueError(f"{p}: truncated alist column indices")

    rows: list[int] = []
    cols: list[int] = []
    for j, count in enumerate(col_stride):
        if pos + count > len(vals):
            raise ValueError(f"{p}: truncated alist column {j}")
        for idx in vals[pos : pos + count]:
            if idx == 0:
                continue
            if not (1 <= idx <= n_rows):
                raise ValueError(f"{p}: alist row index {idx} out of range 1..{n_rows}")
            rows.append(idx - 1)
            cols.append(j)
        pos += count

    mat = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.int64), (rows, cols)),
        shape=(n_rows, n_cols),
        dtype=np.int64,
    )
    mat.sum_duplicates()
    mat.data = (np.asarray(mat.data, dtype=np.int64) & 1).astype(np.uint8)
    mat.eliminate_zeros()
    mat.sort_indices()
    return mat


def write_alist(path: str | Path, mat: Any) -> Path:
    """Write a binary matrix in MacKay alist format."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    csr = gf2.as_binary_csr(mat)
    csc = csr.tocsc()
    m, n = _shape2(csr)
    cw = np.diff(csc.indptr).astype(int)
    rw = np.diff(csr.indptr).astype(int)
    out = [
        f"{n} {m}",
        f"{int(cw.max(initial=0))} {int(rw.max(initial=0))}",
        " ".join(map(str, cw.tolist())),
        " ".join(map(str, rw.tolist())),
    ]
    for j in range(n):
        col_rows = csc.indices[csc.indptr[j] : csc.indptr[j + 1]]
        out.append(" ".join(str(int(i) + 1) for i in col_rows))
    for i in range(m):
        row_cols = csr.indices[csr.indptr[i] : csr.indptr[i + 1]]
        out.append(" ".join(str(int(j) + 1) for j in row_cols))
    p.write_text("\n".join(out) + "\n")
    return p


# ------------------------------------------------------------------- 0/1 text


def read_01txt(path: str | Path) -> sp.csr_matrix:
    """Read a dense text file of ``0``/``1`` rows into canonical binary CSR."""
    p = Path(path)
    rows: list[list[int]] = []
    for line_no, ln in enumerate(p.read_text().splitlines(), start=1):
        stripped = ln.strip()
        if not stripped:
            continue
        cleaned = "".join(ch for ch in stripped if not ch.isspace())
        if any(ch not in "01" for ch in cleaned):
            raise ValueError(f"{p}:{line_no}: unexpected non-binary character in 0/1 text")
        rows.append([int(ch) for ch in cleaned])
    if not rows:
        return sp.csr_matrix((0, 0), dtype=np.uint8)
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError(f"{p}: ragged 0/1 rows")
    return gf2.as_binary_csr(np.array(rows, dtype=np.uint8))


def write_01txt(path: str | Path, mat: Any) -> Path:
    """Write a binary matrix as dense ``0``/``1`` text lines."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    dense = gf2.as_binary_dense(mat)
    text = "\n".join("".join("1" if v else "0" for v in row) for row in dense)
    p.write_text(text + ("\n" if dense.shape[0] else ""))
    return p


# ------------------------------------------------------------------- dispatch


def read_matrix(path: str | Path) -> sp.csr_matrix:
    """Read a single binary matrix by file extension (``.mtx``, ``.alist``, ``.npy``, ``.txt``)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".mtx":
        return read_mtx(p)
    if suf == ".alist":
        return read_alist(p)
    if suf == ".npy":
        return gf2.as_binary_csr(np.load(p, allow_pickle=False))
    if suf in (".txt", ".dat", ""):
        return read_01txt(p)
    raise ValueError(f"unknown matrix format: {p.name}")


def write_matrix(path: str | Path, mat: Any) -> Path:
    """Write a single binary matrix by file extension (``.mtx``, ``.alist``, ``.npy``, ``.txt``)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".mtx":
        return write_mtx(p, mat)
    if suf == ".alist":
        return write_alist(p, mat)
    if suf == ".npy":
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, gf2.as_binary_dense(mat))
        return p
    if suf in (".txt", ".dat"):
        return write_01txt(p, mat)
    raise ValueError(f"unknown matrix format: {p.name}")


# --------------------------------------------------------------- fingerprints


def css_fingerprint(hx: Any, hz: Any) -> str:
    """Deterministic SHA-256 fingerprint of ``(Hx, Hz)`` (``qecdist-css-v1``).

    Hashes ``"qecdist-css-v1:{n}:{mx}:{mz}:" + packbits(Hx, axis=1) + b"|" + packbits(Hz, axis=1)``
    in row chunks so large sparse codes stay memory-bounded.
    """
    hx_c = gf2.as_binary_csr(hx)
    hz_c = gf2.as_binary_csr(hz)
    mx, n = _shape2(hx_c)
    mz, n_z = _shape2(hz_c)
    if n != n_z:
        raise ValueError(f"Hx and Hz width mismatch: {n} != {n_z}")
    h = hashlib.sha256()
    h.update(f"qecdist-css-v1:{n}:{mx}:{mz}:".encode())
    chunk = 512
    for idx, (mat, nrows) in enumerate(((hx_c, mx), (hz_c, mz))):
        if idx == 1:
            h.update(b"|")
        for start in range(0, nrows, chunk):
            end = min(start + chunk, nrows)
            block = np.asarray(mat[start:end].toarray(), dtype=np.uint8)
            h.update(np.packbits(block, axis=1).tobytes())
    return h.hexdigest()


def stabilizer_fingerprint(s_mat: Any) -> str:
    """Deterministic SHA-256 fingerprint of a stabilizer generator matrix ``S`` (``qec-core-stab-v1``)."""
    s_c = gf2.as_binary_csr(s_mat)
    r, width = _shape2(s_c)
    if width % 2 != 0:
        raise ValueError(f"Stabilizer matrix must have even width 2n, got {width}")
    n = width // 2
    h = hashlib.sha256()
    h.update(f"qec-core-stab-v1:{n}:{r}:".encode())
    chunk = 512
    for start in range(0, r, chunk):
        end = min(start + chunk, r)
        block = np.asarray(s_c[start:end].toarray(), dtype=np.uint8)
        h.update(np.packbits(block, axis=1).tobytes())
    return h.hexdigest()
