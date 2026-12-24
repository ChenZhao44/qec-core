"""Core quantum error-correcting code containers: ``CSSCode`` and ``StabilizerCode``."""

from __future__ import annotations

import glob
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from . import gf2, symplectic
from . import io as qio
from .algebra import CSSAlgebra

__all__ = [
    "CSSCode",
    "Sector",
    "StabilizerCode",
]


def _shape2(mat: sp.csr_matrix) -> tuple[int, int]:
    shape = mat.shape
    assert shape is not None and len(shape) == 2
    return int(shape[0]), int(shape[1])


def _is_zero_mod2_product(a: sp.csr_matrix, b: sp.csr_matrix) -> bool:
    prod = (a.astype(np.int64) @ b.astype(np.int64).T).tocsr()
    if prod.nnz == 0:
        return True
    return bool(np.all((prod.data & 1) == 0))


def _is_identity_mod2_product(a: sp.csr_matrix, b: sp.csr_matrix) -> bool:
    k = _shape2(a)[0]
    prod = (a.astype(np.int64) @ b.astype(np.int64).T).tocsr()
    prod.sum_duplicates()
    prod.data = (prod.data & 1).astype(np.uint8)
    prod.eliminate_zeros()
    if prod.nnz != k:
        return False
    rows, cols = prod.nonzero()
    return bool(np.array_equal(rows, np.arange(k)) and np.array_equal(cols, np.arange(k)))


def _quotient_rank(
    basis: sp.csr_matrix, stab: sp.csr_matrix, *, stab_rank: int | None = None
) -> int:
    """Rank of ``rowspace(basis) / (rowspace(basis) ∩ rowspace(stab))``."""
    stacked = sp.vstack([stab, basis], format="csr")
    base_rank = gf2.rank(stab) if stab_rank is None else stab_rank
    return gf2.rank(stacked) - base_rank


def _dual_partner(
    given_l: NDArray[np.uint8], h_check_other: sp.csr_matrix, h_stab_other: sp.csr_matrix
) -> NDArray[np.uint8]:
    """Compute canonical dual partner ``L_other`` satisfying ``given_l @ L_other.T == I_k (mod 2)``."""
    k, n = given_l.shape
    if k == 0:
        return np.zeros((0, n), dtype=np.uint8)
    other_raw, k_other = gf2.logical_basis(h_check_other, h_stab_other)
    if k_other != k:
        raise ValueError(f"CSS logical dimension mismatch: {k} != {k_other}")
    gram = gf2._matmul_transpose(given_l, other_raw)
    gram_inv = gf2.solve_square(gram, np.eye(k, dtype=np.uint8))
    return gf2._matmul(np.ascontiguousarray(gram_inv.T), other_raw)


@dataclass(frozen=True)
class Sector:
    """One sector of a CSS code: ``ker(h_check) / rowspace(h_stab)``."""

    name: str
    h_check: sp.csr_matrix
    h_stab: sp.csr_matrix

    @property
    def n(self) -> int:
        return _shape2(self.h_check)[1]

    @property
    def h_check_dense(self) -> NDArray[np.uint8]:
        return np.ascontiguousarray(self.h_check.toarray(), dtype=np.uint8)

    @property
    def h_stab_dense(self) -> NDArray[np.uint8]:
        return np.ascontiguousarray(self.h_stab.toarray(), dtype=np.uint8)


class CSSCode:
    """A binary CSS quantum error-correcting code defined by ``Hx`` and ``Hz``.

    Matrices are stored privately in canonical binary CSR format (``uint8`` with
    explicit 1s only). Public properties ``hx``, ``hz``, ``lx``, and ``lz`` return
    defensive copies so callers cannot mutate cached internal state.
    """

    # Pickles written before v0.6 have no instance attribute for this field.
    _algebra: CSSAlgebra | None = None

    def __init__(
        self,
        hx: Any,
        hz: Any,
        *,
        lx: Any | None = None,
        lz: Any | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        validate: bool = True,
        require_dual_logicals: bool = True,
        algebra: CSSAlgebra | None = None,
    ) -> None:
        self._hx: sp.csr_matrix = gf2.as_binary_csr(hx)
        self._hz: sp.csr_matrix = gf2.as_binary_csr(hz)
        _, nx = _shape2(self._hx)
        _, nz = _shape2(self._hz)
        if nx != nz:
            raise ValueError(f"Hx and Hz must have the same number of qubits: {nx} != {nz}")
        if algebra is not None:
            if not isinstance(algebra, CSSAlgebra):
                raise TypeError("algebra must be a CSSAlgebra")
            if (algebra.n, algebra.num_checks_x, algebra.num_checks_z) != (
                nx,
                self.num_checks_x,
                self.num_checks_z,
            ):
                raise ValueError("algebra dimensions do not match Hx and Hz")
            if validate and not algebra.matches(self._hx, self._hz):
                raise ValueError("algebra does not match Hx and Hz")
        self._algebra = algebra
        if validate and not self.is_orthogonal():
            raise ValueError("Hx and Hz are not orthogonal over GF(2): Hx @ Hz.T != 0")

        self._lx: sp.csr_matrix | None = gf2.as_binary_csr(lx) if lx is not None else None
        self._lz: sp.csr_matrix | None = gf2.as_binary_csr(lz) if lz is not None else None
        self._rx: int | None = None
        self._rz: int | None = None
        self._k: int | None = None
        self._fp: str | None = None

        # Validate supplied logical bases. When both canonical duals are provided,
        # Lx @ Hz^T == 0, Lz @ Hx^T == 0, kx == kz == k, and Lx @ Lz^T == I_k
        # algebraically implies full quotient rank k for both Lx and Lz without
        # running two extra RREFs; fall back on any failure to preserve exact error order.
        dual_verified = False
        lz_commutes: bool | None = None
        if self._lx is not None:
            kx, nlx = _shape2(self._lx)
            if nlx != self.n:
                raise ValueError(f"Lx width {nlx} does not match code length n={self.n}")
            if validate:
                if not _is_zero_mod2_product(self._lx, self._hz):
                    raise ValueError("Supplied Lx does not commute with Hz: Lx @ Hz.T != 0 (mod 2)")
                expected_k = self.k
                if (
                    require_dual_logicals
                    and self._lz is not None
                    and kx == expected_k
                    and _shape2(self._lz) == (expected_k, self.n)
                ):
                    lz_commutes = _is_zero_mod2_product(self._lz, self._hx)
                    if lz_commutes and _is_identity_mod2_product(self._lx, self._lz):
                        dual_verified = True
                if not dual_verified and (
                    kx != expected_k
                    or _quotient_rank(self._lx, self._hx, stab_rank=self.rank_x) != expected_k
                ):
                    raise ValueError(
                        f"Supplied Lx is not a full basis of ker(Hz)/rowspace(Hx) (k={expected_k})"
                    )
        if not dual_verified:
            if self._lz is not None:
                kz, nlz = _shape2(self._lz)
                if nlz != self.n:
                    raise ValueError(f"Lz width {nlz} does not match code length n={self.n}")
                if validate:
                    if lz_commutes is None:
                        lz_commutes = _is_zero_mod2_product(self._lz, self._hx)
                    if not lz_commutes:
                        raise ValueError(
                            "Supplied Lz does not commute with Hx: Lz @ Hx.T != 0 (mod 2)"
                        )
                    expected_k = self.k
                    if (
                        kz != expected_k
                        or _quotient_rank(self._lz, self._hz, stab_rank=self.rank_z) != expected_k
                    ):
                        raise ValueError(
                            f"Supplied Lz is not a full basis of ker(Hx)/rowspace(Hz) (k={expected_k})"
                        )
            if self._lx is not None and self._lz is not None:
                kx, _ = _shape2(self._lx)
                kz, _ = _shape2(self._lz)
                if kx != kz:
                    raise ValueError(f"Lx and Lz row counts differ: {kx} != {kz}")
                if (
                    validate
                    and require_dual_logicals
                    and not _is_identity_mod2_product(self._lx, self._lz)
                ):
                    raise ValueError(
                        "Supplied logicals are not canonical dual pairs: Lx @ Lz.T != I_k (mod 2)"
                    )

        self.name: str = name or f"css_{self.n}"
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}

    @property
    def algebra(self) -> CSSAlgebra | None:
        """Optional action description of both check matrices."""
        return self._algebra

    @classmethod
    def from_algebra(
        cls,
        algebra: CSSAlgebra,
        *,
        lx: Any = None,
        lz: Any = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        validate: bool = True,
        require_dual_logicals: bool = True,
    ) -> CSSCode:
        """Expand a layout and validate the CSS and logical constraints."""
        if not isinstance(algebra, CSSAlgebra):
            raise TypeError("algebra must be a CSSAlgebra")
        hx, hz = algebra.matrices()
        return cls(
            hx,
            hz,
            algebra=algebra,
            lx=lx,
            lz=lz,
            name=name,
            metadata=metadata,
            validate=validate,
            require_dual_logicals=require_dual_logicals,
        )

    @property
    def hx(self) -> sp.csr_matrix:
        """X-stabilizer parity-check matrix (defensive CSR uint8 copy)."""
        return self._hx.copy()

    @property
    def hz(self) -> sp.csr_matrix:
        """Z-stabilizer parity-check matrix (defensive CSR uint8 copy)."""
        return self._hz.copy()

    @property
    def hx_dense(self) -> NDArray[np.uint8]:
        return np.ascontiguousarray(self._hx.toarray(), dtype=np.uint8)

    @property
    def hz_dense(self) -> NDArray[np.uint8]:
        return np.ascontiguousarray(self._hz.toarray(), dtype=np.uint8)

    @property
    def n(self) -> int:
        """Number of physical data qubits."""
        return _shape2(self._hx)[1]

    @property
    def num_checks_x(self) -> int:
        return _shape2(self._hx)[0]

    @property
    def num_checks_z(self) -> int:
        return _shape2(self._hz)[0]

    @property
    def rank_x(self) -> int:
        if self._rx is None:
            self._rx = gf2.rank(self._hx)
        return self._rx

    @property
    def rank_z(self) -> int:
        if self._rz is None:
            self._rz = gf2.rank(self._hz)
        return self._rz

    @property
    def k(self) -> int:
        """Number of logical qubits ``n - rank(Hx) - rank(Hz)``."""
        if self._k is None:
            self._k = self.n - self.rank_x - self.rank_z
        return self._k

    def _ensure_logicals(self) -> None:
        if self._lx is not None and self._lz is not None:
            return
        if self._lx is None and self._lz is None:
            self._lx, self._lz = gf2.css_logicals_csr(self._hx, self._hz)
            self._k = _shape2(self._lx)[0]
        elif self._lx is not None:
            lz_d = _dual_partner(
                np.ascontiguousarray(self._lx.toarray(), dtype=np.uint8),
                self._hx,
                self._hz,
            )
            self._lz = gf2.as_binary_csr(lz_d)
        else:
            assert self._lz is not None
            lx_d = _dual_partner(
                np.ascontiguousarray(self._lz.toarray(), dtype=np.uint8),
                self._hz,
                self._hx,
            )
            self._lx = gf2.as_binary_csr(lx_d)

    @property
    def lx(self) -> sp.csr_matrix:
        """X logical operator basis (defensive CSR uint8 copy, shape ``(k, n)``)."""
        self._ensure_logicals()
        assert self._lx is not None
        return self._lx.copy()

    @property
    def lz(self) -> sp.csr_matrix:
        """Z logical operator basis (defensive CSR uint8 copy, shape ``(k, n)``)."""
        self._ensure_logicals()
        assert self._lz is not None
        return self._lz.copy()

    @property
    def lx_dense(self) -> NDArray[np.uint8]:
        return np.ascontiguousarray(self.lx.toarray(), dtype=np.uint8)

    @property
    def lz_dense(self) -> NDArray[np.uint8]:
        return np.ascontiguousarray(self.lz.toarray(), dtype=np.uint8)

    def sector(self, name: str) -> Sector:
        """Return ``Sector("x", hz, hx)`` or ``Sector("z", hx, hz)``."""
        if name == "x":
            return Sector("x", self._hz.copy(), self._hx.copy())
        if name == "z":
            return Sector("z", self._hx.copy(), self._hz.copy())
        raise ValueError(f"sector must be 'x' or 'z', got {name!r}")

    def is_orthogonal(self) -> bool:
        """True iff ``Hx @ Hz.T == 0 (mod 2)``."""
        return _is_zero_mod2_product(self._hx, self._hz)

    def max_check_weight(self) -> tuple[int, int]:
        """Return ``(max_x_weight, max_z_weight)``."""
        wx = int(np.diff(self._hx.indptr).max(initial=0))
        wz = int(np.diff(self._hz.indptr).max(initial=0))
        return wx, wz

    def max_qubit_degree(self) -> tuple[int, int]:
        """Return ``(max_x_degree, max_z_degree)`` across data qubits."""
        dx = int(np.bincount(self._hx.indices, minlength=self.n).max(initial=0))
        dz = int(np.bincount(self._hz.indices, minlength=self.n).max(initial=0))
        return dx, dz

    def fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of ``(Hx, Hz)`` (``qecdist-css-v1``)."""
        if self._fp is None:
            self._fp = qio.css_fingerprint(self._hx, self._hz)
        return self._fp

    def dual(
        self,
        *,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CSSCode:
        """Return the X/Z-swapped dual CSS code.

        Metadata is not copied automatically because structural keys (such as
        X/Z gate layers) may be sector-specific; pass ``metadata`` explicitly
        if needed.
        """
        return CSSCode(
            self._hz,
            self._hx,
            lx=self._lz,
            lz=self._lx,
            name=name or f"{self.name}_dual",
            metadata=metadata,
            validate=False,
            algebra=self._algebra.dual() if self._algebra is not None else None,
        )

    def to_stabilizer(self) -> StabilizerCode:
        """Convert to a general binary symplectic :class:`StabilizerCode`."""
        return StabilizerCode.from_css(self)

    def to_npz(
        self, path: str | Path, *, include_logicals: bool = False, include_algebra: bool = True
    ) -> Path:
        """Write code matrices to compressed CSR ``.npz``."""
        lx = self.lx if include_logicals else None
        lz = self.lz if include_logicals else None
        meta = {}
        if include_algebra and self._algebra is not None and self._algebra.degree > 1:
            meta = self._algebra.to_npz_dict()
        return qio.save_npz(path, self._hx, self._hz, lx, lz, **meta)

    def to_mtx(self, stem: str | Path) -> tuple[Path, Path]:
        """Write ``<stem>_Hx.mtx`` and ``<stem>_Hz.mtx``."""
        px = Path(f"{stem}_Hx.mtx")
        pz = Path(f"{stem}_Hz.mtx")
        qio.write_mtx(px, self._hx)
        qio.write_mtx(pz, self._hz)
        return px, pz

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        name: str | None = None,
        validate: bool = True,
        require_dual_logicals: bool = True,
    ) -> CSSCode:
        p = Path(path)
        d = qio.load_npz(p)
        meta = qio.load_npz_meta(p, prefix="alg_")
        algebra = CSSAlgebra.from_npz_dict(meta) if meta else None
        if algebra is not None and not algebra.matches(d["Hx"], d["Hz"]):
            logging.getLogger("qec_core").warning(
                "Ignoring algebra inconsistent with matrices in %s", p
            )
            algebra = None
        # Keep algebra-free archives compatible with older subclass constructors.
        extra: dict[str, Any] = {"algebra": algebra} if algebra is not None else {}
        return cls(
            d["Hx"],
            d["Hz"],
            lx=d.get("Lx"),
            lz=d.get("Lz"),
            name=name or p.stem,
            validate=validate,
            require_dual_logicals=require_dual_logicals,
            **extra,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        path_z: str | Path | None = None,
        *,
        name: str | None = None,
        validate: bool = True,
        require_dual_logicals: bool = True,
    ) -> CSSCode:
        """Load from ``.npz``, from two matrix files ``(path, path_z)``, or a stem/directory."""
        p = Path(path)
        if path_z is not None:
            return cls(
                qio.read_matrix(p),
                qio.read_matrix(path_z),
                name=name or p.stem,
                validate=validate,
                require_dual_logicals=require_dual_logicals,
            )
        if p.suffix.lower() == ".npz":
            return cls.from_npz(
                p,
                name=name,
                validate=validate,
                require_dual_logicals=require_dual_logicals,
            )
        if p.is_dir():
            cand = sorted(p.iterdir())
            hx_files = [c for c in cand if _looks_like_sector(c.name, "x")]
            hz_files = [c for c in cand if _looks_like_sector(c.name, "z")]
        else:
            cand = sorted(p.parent.glob(glob.escape(p.name) + "*"))
            prefix_len = len(p.name)
            hx_files = [c for c in cand if _looks_like_stem_suffix(c.name[prefix_len:], "x")]
            hz_files = [c for c in cand if _looks_like_stem_suffix(c.name[prefix_len:], "z")]
        if len(hx_files) == 1 and len(hz_files) == 1:
            return cls(
                qio.read_matrix(hx_files[0]),
                qio.read_matrix(hz_files[0]),
                name=name or p.stem,
                validate=validate,
                require_dual_logicals=require_dual_logicals,
            )
        raise ValueError(f"Could not find a unique Hx/Hz pair for {path}")

    @classmethod
    def from_any(
        cls,
        obj: Any,
        *,
        name: str | None = None,
        validate: bool = True,
        require_dual_logicals: bool = True,
    ) -> CSSCode:
        """Wrap ``obj`` as a :class:`CSSCode`.

        Accepts ``CSSCode``, ``CSSAlgebra``, ``(Hx, Hz)`` pair, mapping with ``Hx``/``Hz``, a file/directory
        path, or objects exposing ``(hx, hz)``, ``(Hx, Hz)``, ``(HX, HZ)``, or
        ``(matrix_x, matrix_z)``.
        """
        if isinstance(obj, CSSAlgebra):
            return cls.from_algebra(
                obj, name=name, validate=validate, require_dual_logicals=require_dual_logicals
            )
        if isinstance(obj, CSSCode):
            return obj
        if isinstance(obj, (str, Path)):
            return cls.from_file(
                obj,
                name=name,
                validate=validate,
                require_dual_logicals=require_dual_logicals,
            )
        if isinstance(obj, Mapping):
            low = {str(k).lower(): v for k, v in obj.items()}
            if "hx" not in low or "hz" not in low:
                raise ValueError("Mapping must contain 'hx' and 'hz' entries")
            return cls(
                low["hx"],
                low["hz"],
                lx=low.get("lx"),
                lz=low.get("lz"),
                name=name or low.get("name"),
                validate=validate,
                require_dual_logicals=require_dual_logicals,
            )
        if isinstance(obj, (tuple, list)) and len(obj) == 2:
            return cls(
                obj[0],
                obj[1],
                name=name,
                validate=validate,
                require_dual_logicals=require_dual_logicals,
            )
        for ax, az in (("matrix_x", "matrix_z"), ("hx", "hz"), ("Hx", "Hz"), ("HX", "HZ")):
            if hasattr(obj, ax) and hasattr(obj, az):
                return cls(
                    getattr(obj, ax),
                    getattr(obj, az),
                    name=name or getattr(obj, "name", None),
                    validate=validate,
                    require_dual_logicals=require_dual_logicals,
                )
        raise TypeError(f"Cannot interpret {type(obj).__name__} as a CSSCode")

    def __repr__(self) -> str:
        return (
            f"<CSSCode {self.name!r} [[{self.n},{self.k}]] Hx {self._hx.shape} Hz {self._hz.shape}>"
        )


def _looks_like_sector(fname: str, sector: str) -> bool:
    f = fname.lower()
    if not f.endswith((".mtx", ".alist", ".npy", ".txt")):
        return False
    stem = f.rsplit(".", 1)[0]
    if re.fullmatch(r"(?:.*[_\-.])?l[xz](?:[_\-.].*)?", stem):
        return False
    return bool(
        re.fullmatch(rf"(?:.*[_\-.])?h?{sector}", stem) or re.fullmatch(rf"h{sector}[_\-.].*", stem)
    )


def _looks_like_stem_suffix(rem: str, sector: str) -> bool:
    r = rem.lower()
    if not r.endswith((".mtx", ".alist", ".npy", ".txt")):
        return False
    body = r.rsplit(".", 1)[0]
    if re.fullmatch(r"[_\-.]?l[xz](?:[_\-.0-9].*)?", body):
        return False
    return bool(re.fullmatch(rf"[_\-.]?h?{sector}(?:[_\-.0-9].*)?", body))


class StabilizerCode:
    """A general (possibly non-CSS) stabilizer code defined by binary symplectic generators.

    Generators are stored as rows of ``S = [S_x | S_z]`` of shape ``(r, 2n)`` in canonical
    binary CSR format.
    """

    def __init__(
        self,
        s: Any,
        *,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        validate: bool = True,
    ) -> None:
        self._s: sp.csr_matrix = gf2.as_binary_csr(s)
        _, width = _shape2(self._s)
        if width % 2 != 0:
            raise ValueError(f"Stabilizer generator matrix must have even width 2n, got {width}")
        if validate and not self.is_commuting():
            raise ValueError("Stabilizer generators do not mutually commute")
        self._rank: int | None = None
        self._rref_cache: tuple[NDArray[np.uint8], list[int]] | None = None
        self._logicals_cache: tuple[NDArray[np.uint8], NDArray[np.uint8]] | None = None
        self._fp: str | None = None
        self.name: str = name or f"stab_{self.n}"
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}

    @classmethod
    def from_paulis(
        cls,
        paulis: Sequence[str],
        *,
        n: int | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        validate: bool = True,
    ) -> StabilizerCode:
        """Build from Pauli generator strings such as ``["XZZXI", "IXZZX", ...]``."""
        s = symplectic.pauli_to_symplectic(paulis, n=n)
        return cls(s, name=name, metadata=metadata, validate=validate)

    @classmethod
    def from_css(
        cls, code: CSSCode, *, name: str | None = None, validate: bool = True
    ) -> StabilizerCode:
        """Embed a :class:`CSSCode` as ``[[Hx, 0], [0, Hz]]``."""
        zero_x = sp.csr_matrix((code.num_checks_x, code.n), dtype=np.uint8)
        zero_z = sp.csr_matrix((code.num_checks_z, code.n), dtype=np.uint8)
        top = sp.hstack([code.hx, zero_x], format="csr", dtype=np.uint8)
        bot = sp.hstack([zero_z, code.hz], format="csr", dtype=np.uint8)
        s = sp.vstack([top, bot], format="csr", dtype=np.uint8)
        return cls(s, name=name or code.name, validate=validate)

    @property
    def s(self) -> sp.csr_matrix:
        """Binary symplectic generator matrix ``[S_x | S_z]`` (defensive CSR uint8 copy)."""
        return self._s.copy()

    @property
    def s_dense(self) -> NDArray[np.uint8]:
        return np.ascontiguousarray(self._s.toarray(), dtype=np.uint8)

    @property
    def sx(self) -> sp.csr_matrix:
        return self._s[:, : self.n].tocsr()

    @property
    def sz(self) -> sp.csr_matrix:
        return self._s[:, self.n :].tocsr()

    @property
    def n(self) -> int:
        return _shape2(self._s)[1] // 2

    @property
    def num_generators(self) -> int:
        return _shape2(self._s)[0]

    @property
    def rank(self) -> int:
        if self._rank is None:
            self._rank = gf2.rank(self._s)
        return self._rank

    @property
    def k(self) -> int:
        return self.n - self.rank

    def is_commuting(self) -> bool:
        """True iff all generators mutually commute."""
        return symplectic.symplectic_is_commuting(self._s)

    def paulis(self) -> list[str]:
        """Return the generator rows as Pauli strings."""
        dense = self.s_dense
        return [symplectic.symplectic_to_pauli(dense[i], self.n) for i in range(dense.shape[0])]

    def is_logical(self, u: Any) -> bool:
        """True iff ``u`` (symplectic vector or Pauli string) is a nontrivial logical Pauli."""
        vec = (
            symplectic.pauli_to_symplectic(u, n=self.n)
            if isinstance(u, str)
            else gf2._as_binary_1d(u)
        )
        if vec.shape[0] != 2 * self.n:
            raise ValueError(f"Expected vector of length 2n={2 * self.n}, got {vec.shape[0]}")
        if not vec.any():
            return False
        # Sparse symplectic commutation check: S_x @ u_z + S_z @ u_x == 0 (mod 2).
        n = self.n
        twisted = np.concatenate([vec[n:], vec[:n]]).astype(np.int64)
        syn = self._s.astype(np.int64) @ twisted
        if np.any(syn & 1):
            return False
        if self._rref_cache is None:
            self._rref_cache = gf2.rref(self._s)
        rows, piv = self._rref_cache
        return not gf2.in_rowspace(vec, rows, piv)

    def logicals(self) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        """Canonical symplectic logical operator bases ``(Lx, Lz)`` (defensive copies)."""
        if self._logicals_cache is None:
            self._logicals_cache = symplectic.symplectic_logicals(self._s)
        lx, lz = self._logicals_cache
        return lx.copy(), lz.copy()

    def to_css_isometry(self) -> CSSCode:
        """Bierbrauer isometry CSS code whose X-sector distance equals ``2 * d(S)``.

        Maps ``(a, b) -> (a, b, a ^ b)`` in ``F_2^{3n}`` with ``Hx = [S_x | S_z | S_x ^ S_z]``
        and ``Hz = [[S_z | S_x | 0], [I | I | I]]``.
        """
        n = self.n
        sx = self.sx
        sz = self.sz
        sx_xor_sz = gf2.as_binary_csr(sx + sz)
        phi_s = sp.hstack([sx, sz, sx_xor_sz], format="csr", dtype=np.uint8)
        zero = sp.csr_matrix((self.num_generators, n), dtype=np.uint8)
        eye = sp.csr_matrix(
            (np.ones(n, dtype=np.uint8), (np.arange(n), np.arange(n))),
            shape=(n, n),
            dtype=np.uint8,
        )
        h_top = sp.hstack([sz, sx, zero], format="csr", dtype=np.uint8)
        h_bot = sp.hstack([eye, eye, eye], format="csr", dtype=np.uint8)
        h = sp.vstack([h_top, h_bot], format="csr", dtype=np.uint8)
        return CSSCode(phi_s, h, name=f"{self.name}:isometry", validate=True)

    def fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of ``S`` (``qec-core-stab-v1``)."""
        if self._fp is None:
            self._fp = qio.stabilizer_fingerprint(self._s)
        return self._fp

    def __repr__(self) -> str:
        return (
            f"<StabilizerCode {self.name!r} [[{self.n},{self.k}]] {self.num_generators} generators>"
        )
