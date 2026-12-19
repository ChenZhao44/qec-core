"""Detector Error Model (DEM) frontend, exact reduction, and verification.

Unifies the sparse ``(H, L, p)`` representation of Stim detector error models
across QEC decoders and circuit-level distance solvers:

- Flattening and normalizing Stim ``Circuit`` / ``DetectorErrorModel`` objects
  (``stim`` is an optional extra: ``pip install 'qec-core[stim]'``).
- Exact independent Bernoulli XOR-parity probability synthesis for duplicate
  error mechanisms (``parity_probability``, ``merge_duplicate_mechanisms``).
- Exact fault-distance- and marginal-preserving sector reduction
  (``reduce_dem``, ``DEMReduction``) and time-slice folding (``fold_dem``).
- Syndrome, observable-flip, logical-error, and correction verification
  (both index-support and binary-vector APIs).
"""

from __future__ import annotations

import hashlib
import math
import operator
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, SupportsIndex, overload

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from . import gf2
from .graph import SparseParityCheck

__all__ = [
    "DEMProblem",
    "DEMReduction",
    "combine_xor_probability",
    "dem_to_matrices",
    "flatten_dem",
    "fold_dem",
    "llr_weights",
    "merge_duplicate_mechanisms",
    "parity_probability",
    "reduce_dem",
]


def _require_stim() -> Any:
    try:
        import stim
    except ImportError as exc:
        raise ImportError(
            "stim is required for Stim DEM/Circuit import; "
            "install it with `pip install 'qec-core[stim]'`"
        ) from exc
    return stim


def _strict_nonneg_int(value: Any, name: str, *, as_index: bool = False) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    val = operator.index(value)
    if val < 0:
        if as_index:
            raise IndexError(f"{name} must be nonnegative, got {val}")
        raise ValueError(f"{name} must be nonnegative, got {val}")
    return val


def _strict_probability(value: Any, name: str = "probability") -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real number, not complex")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    p = float(value)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
    return p + 0.0


def _validate_probabilities(probabilities: Any, expected_len: int) -> NDArray[np.float64]:
    if isinstance(probabilities, (str, bytes)) or not isinstance(
        probabilities, (Sequence, np.ndarray)
    ):
        raise TypeError("probabilities must be an ordered 1D sequence or ndarray of real numbers")
    if isinstance(probabilities, np.ndarray):
        if probabilities.ndim != 1:
            raise ValueError(f"probabilities must be 1D, got shape {probabilities.shape}")
        if probabilities.shape[0] != expected_len:
            raise ValueError(
                f"probabilities length {probabilities.shape[0]} does not match "
                f"num_mechanisms {expected_len}"
            )
        if np.issubdtype(probabilities.dtype, np.bool_):
            raise TypeError("probabilities must be real numbers, not bool")
        if np.issubdtype(probabilities.dtype, np.complexfloating):
            raise TypeError("probabilities must be real numbers, not complex")
        if np.issubdtype(probabilities.dtype, np.floating) or np.issubdtype(
            probabilities.dtype, np.integer
        ):
            arr = np.array(probabilities, dtype=np.float64, copy=True)
            if arr.size > 0 and (
                not np.all(np.isfinite(arr)) or bool(np.any((arr < 0.0) | (arr > 1.0)))
            ):
                raise ValueError("probabilities must be finite and in [0, 1]")
            arr += 0.0
            arr.setflags(write=False)
            return arr
        # Object or non-numeric ndarray: validate element-by-element.
        vals = [_strict_probability(x, "probability") for x in probabilities.tolist()]
        arr = np.asarray(vals, dtype=np.float64)
        arr.setflags(write=False)
        return arr

    vals = [_strict_probability(x, "probability") for x in probabilities]
    if len(vals) != expected_len:
        raise ValueError(
            f"probabilities length {len(vals)} does not match num_mechanisms {expected_len}"
        )
    arr = np.asarray(vals, dtype=np.float64)
    arr.setflags(write=False)
    return arr


def _mod2_indices(indices: Any, limit: int, name: str) -> tuple[int, ...]:
    if isinstance(indices, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of integer indices")
    if isinstance(indices, np.ndarray) and indices.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {indices.shape}")
    acc: set[int] = set()
    for raw in indices:
        idx = _strict_nonneg_int(raw, name, as_index=True)
        if idx >= limit:
            raise IndexError(f"{name} {idx} out of range for size {limit}")
        if idx in acc:
            acc.remove(idx)
        else:
            acc.add(idx)
    return tuple(sorted(acc))


def _binary_vector_1d(vec: Any, expected_len: int, name: str) -> NDArray[np.uint8]:
    if isinstance(vec, (str, bytes)):
        raise TypeError(f"{name} must be a 1D binary array or sequence")
    arr = np.asarray(vec)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.shape[0] != expected_len:
        raise ValueError(f"{name} length {arr.shape[0]} does not match expected {expected_len}")
    return gf2._to_binary_array(arr)


def combine_xor_probability(p1: float, p2: float) -> float:
    """Probability that exactly one of two independent Bernoulli events occurs.

    Computes ``p1 * (1 - p2) + (1 - p1) * p2``, which stays in ``[0, 1]`` and
    avoids cancellation near both 0 and 1.
    """
    a = _strict_probability(p1, "p1")
    b = _strict_probability(p2, "p2")
    return a * (1.0 - b) + (1.0 - a) * b


def parity_probability(probabilities: Iterable[float]) -> float:
    """Probability that an odd number of independent Bernoulli events occur.

    Uses the symmetric recurrence ``q = p * (1 - q) + (1 - p) * q``, which is
    better conditioned near ``p = 1`` than ``p + (1 - 2 * p) * q`` (mathematically
    identical; may differ slightly in float64 rounding).
    """
    if isinstance(probabilities, (str, bytes, set, frozenset, Mapping)):
        raise TypeError("probabilities must be an ordered iterable of real numbers")
    q = 0.0
    for raw in probabilities:
        p = _strict_probability(raw, "probability")
        q = p * (1.0 - q) + (1.0 - p) * q
    return q + 0.0


def llr_weights(probabilities: Any) -> NDArray[np.float64]:
    """Log-likelihood ratios ``log((1 - p) / p)`` for independent probabilities in ``(0, 1)``."""
    if isinstance(probabilities, (str, bytes, set, frozenset, Mapping)):
        raise TypeError("probabilities must be an ordered 1D sequence of probabilities")
    if isinstance(probabilities, np.ndarray):
        arr = _validate_probabilities(
            probabilities, probabilities.shape[0] if probabilities.ndim == 1 else -1
        )
    else:
        vals = [_strict_probability(x, "probability") for x in probabilities]
        arr = np.asarray(vals, dtype=np.float64)
    if arr.size > 0 and bool(np.any((arr <= 0.0) | (arr >= 1.0))):
        raise ValueError("probabilities must be strictly between 0 and 1 for finite LLR weights")
    return np.asarray(np.log1p(-arr) - np.log(arr), dtype=np.float64)


class DEMProblem:
    """Normalized sparse representation of a Detector Error Model ``(H, L, p)``.

    Columns ``0 .. num_mechanisms - 1`` are independent fault mechanisms. Column ``j``
    triggers detectors ``col_dets[j]`` and flips logical observables ``col_obs[j]``
    modulo 2 (repeated indices within a column cancel mod 2, matching GF(2) and
    Stim), with optional independent probability ``probabilities[j]``.

    Internal structures (including input probability arrays) are defensively copied
    and stored immutably so callers cannot invalidate cached sparse views or invariants.
    """

    def __init__(
        self,
        col_dets: Sequence[Iterable[int]],
        col_obs: Sequence[Iterable[int]],
        num_detectors: SupportsIndex,
        num_observables: SupportsIndex,
        *,
        probabilities: Any | None = None,
        name: str | None = None,
        dem_text: str | None = None,
        circuit_text: str | None = None,
    ) -> None:
        if isinstance(col_dets, (str, bytes)) or isinstance(col_obs, (str, bytes)):
            raise TypeError("col_dets and col_obs must be sequences of index iterables")
        nd = _strict_nonneg_int(num_detectors, "num_detectors")
        no = _strict_nonneg_int(num_observables, "num_observables")
        if len(col_dets) != len(col_obs):
            raise ValueError(
                f"col_dets length {len(col_dets)} does not match col_obs length {len(col_obs)}"
            )
        dets = tuple(_mod2_indices(col, nd, "detector index") for col in col_dets)
        obs = tuple(_mod2_indices(col, no, "observable index") for col in col_obs)
        n = len(dets)
        probs = None if probabilities is None else _validate_probabilities(probabilities, n)

        self._col_dets: tuple[tuple[int, ...], ...] = dets
        self._col_obs: tuple[tuple[int, ...], ...] = obs
        self._num_detectors: int = nd
        self._num_observables: int = no
        self._probabilities: NDArray[np.float64] | None = probs
        self._name: str | None = name
        self._dem_text: str | None = dem_text
        self._circuit_text: str | None = circuit_text
        self._h_csc_cache: sp.csc_matrix | None = None
        self._l_csc_cache: sp.csc_matrix | None = None

    @classmethod
    def _from_validated(
        cls,
        col_dets: tuple[tuple[int, ...], ...],
        col_obs: tuple[tuple[int, ...], ...],
        num_detectors: int,
        num_observables: int,
        *,
        probabilities: NDArray[np.float64] | None = None,
        name: str | None = None,
        dem_text: str | None = None,
        circuit_text: str | None = None,
    ) -> DEMProblem:
        """Internal constructor skipping re-validation on already canonicalized columns."""
        obj = cls.__new__(cls)
        obj._col_dets = col_dets
        obj._col_obs = col_obs
        obj._num_detectors = num_detectors
        obj._num_observables = num_observables
        if probabilities is not None:
            probabilities.setflags(write=False)
        obj._probabilities = probabilities
        obj._name = name
        obj._dem_text = dem_text
        obj._circuit_text = circuit_text
        obj._h_csc_cache = None
        obj._l_csc_cache = None
        return obj

    # ------------------------------------------------------------------ builders

    @classmethod
    def from_matrices(
        cls,
        h: Any,
        l_mat: Any,
        *,
        probabilities: Any | None = None,
        name: str | None = None,
    ) -> DEMProblem:
        """Build from detector matrix ``H`` and observable matrix ``L`` (sparse or dense, mod 2)."""
        h_csc = gf2.as_binary_csr(h).tocsc()
        l_csc = gf2.as_binary_csr(l_mat).tocsc()
        h_csc.sort_indices()
        l_csc.sort_indices()
        assert h_csc.shape is not None and l_csc.shape is not None
        nd, nh = int(h_csc.shape[0]), int(h_csc.shape[1])
        no, nl = int(l_csc.shape[0]), int(l_csc.shape[1])
        if nh != nl:
            raise ValueError(f"H and L must have the same number of mechanisms: {nh} != {nl}")
        col_dets = tuple(
            tuple(h_csc.indices[int(h_csc.indptr[j]) : int(h_csc.indptr[j + 1])].tolist())
            for j in range(nh)
        )
        col_obs = tuple(
            tuple(l_csc.indices[int(l_csc.indptr[j]) : int(l_csc.indptr[j + 1])].tolist())
            for j in range(nl)
        )
        probs = None if probabilities is None else _validate_probabilities(probabilities, nh)
        return cls._from_validated(col_dets, col_obs, nd, no, probabilities=probs, name=name)

    @classmethod
    def from_stim(
        cls,
        obj: Any,
        *,
        approximate_disjoint_errors: bool = True,
        allow_decomposed: bool = False,
        merge_duplicates: bool = False,
        drop_zero_probability: bool = False,
        name: str | None = None,
    ) -> DEMProblem:
        """Build from a ``stim.Circuit`` or ``stim.DetectorErrorModel``.

        Requires the optional ``stim`` dependency (``pip install 'qec-core[stim]'``).

        - ``stim.Circuit`` is converted with ``decompose_errors=False`` and
          ``approximate_disjoint_errors=approximate_disjoint_errors``.
        - ``repeat`` blocks and ``shift_detectors`` are resolved via ``dem.flattened()``.
        - Decomposed mechanisms containing ``^`` separators raise ``ValueError``
          unless ``allow_decomposed=True`` (which merges all targets on the line mod 2).
        - If ``merge_duplicates=True``, identical ``(detectors, observables)`` columns
          are merged via exact XOR-parity probability synthesis and empty ``((), ())``
          columns are dropped.
        """
        stim = _require_stim()
        circuit_text: str | None = None
        if isinstance(obj, stim.Circuit):
            circuit_text = str(obj)
            dem = obj.detector_error_model(
                decompose_errors=False,
                approximate_disjoint_errors=approximate_disjoint_errors,
            )
        elif isinstance(obj, stim.DetectorErrorModel):
            dem = obj
        else:
            raise TypeError(
                f"expected stim.Circuit or stim.DetectorErrorModel, got {type(obj).__name__}"
            )

        flat = dem.flattened()
        col_dets: list[tuple[int, ...]] = []
        col_obs: list[tuple[int, ...]] = []
        probs: list[float] = []
        dropped_any = False
        saw_separator = False

        for inst in flat:
            if not isinstance(inst, stim.DemInstruction):
                raise ValueError(f"unexpected unflattened DEM block: {inst!r}")
            if inst.type in ("detector", "logical_observable"):
                continue
            if inst.type != "error":
                raise ValueError(f"unsupported DEM instruction type {inst.type!r}")
            args = inst.args_copy()
            if len(args) != 1:
                raise ValueError(f"error instruction must have exactly one probability: {inst}")
            p = _strict_probability(args[0], "DEM error probability")
            if drop_zero_probability and p == 0.0:
                dropped_any = True
                continue
            ds: set[int] = set()
            os_: set[int] = set()
            for target in inst.targets_copy():
                if not isinstance(target, stim.DemTarget):
                    raise ValueError(f"unsupported DEM target {target!r} in {inst}")
                if target.is_separator():
                    if not allow_decomposed:
                        raise ValueError(
                            "decomposed error mechanisms (^ separators) are not supported "
                            "unless allow_decomposed=True"
                        )
                    saw_separator = True
                    continue
                if target.is_relative_detector_id():
                    ds.symmetric_difference_update((target.val,))
                elif target.is_logical_observable_id():
                    os_.symmetric_difference_update((target.val,))
                else:
                    raise ValueError(f"unsupported DEM target {target!r} in {inst}")
            col_dets.append(tuple(sorted(ds)))
            col_obs.append(tuple(sorted(os_)))
            probs.append(p)

        raw_dem_text = None if (dropped_any or saw_separator or merge_duplicates) else str(flat)
        probs_arr = np.asarray(probs, dtype=np.float64)
        pb = cls._from_validated(
            tuple(col_dets),
            tuple(col_obs),
            int(flat.num_detectors),
            int(flat.num_observables),
            probabilities=probs_arr,
            name=name,
            dem_text=raw_dem_text,
            circuit_text=circuit_text,
        )
        if merge_duplicates:
            merged = merge_duplicate_mechanisms(pb, drop_empty=True).problem
            return cls._from_validated(
                merged._col_dets,
                merged._col_obs,
                merged._num_detectors,
                merged._num_observables,
                probabilities=None
                if merged._probabilities is None
                else merged._probabilities.copy(),
                name=name,
                circuit_text=circuit_text,
            )
        return pb

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        *,
        approximate_disjoint_errors: bool = True,
        allow_decomposed: bool = False,
        merge_duplicates: bool = False,
        drop_zero_probability: bool = False,
        name: str | None = None,
    ) -> DEMProblem:
        """Load from a ``.dem`` (Stim detector error model) or ``.stim`` (Stim circuit) file."""
        stim = _require_stim()
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix not in (".dem", ".stim"):
            raise ValueError(f"expected a .dem or .stim file, got suffix {p.suffix!r}")
        text = p.read_text(encoding="utf-8")
        obj = stim.DetectorErrorModel(text) if suffix == ".dem" else stim.Circuit(text)
        return cls.from_stim(
            obj,
            approximate_disjoint_errors=approximate_disjoint_errors,
            allow_decomposed=allow_decomposed,
            merge_duplicates=merge_duplicates,
            drop_zero_probability=drop_zero_probability,
            name=name if name is not None else p.stem,
        )

    # ------------------------------------------------------------------ properties

    @property
    def num_mechanisms(self) -> int:
        return len(self._col_dets)

    @property
    def n(self) -> int:
        """Alias for :attr:`num_mechanisms`."""
        return len(self._col_dets)

    @property
    def num_detectors(self) -> int:
        return self._num_detectors

    @property
    def num_observables(self) -> int:
        return self._num_observables

    @property
    def shape(self) -> tuple[int, int]:
        """Shape ``(num_detectors, num_mechanisms)`` of the detector matrix ``H``."""
        return (self._num_detectors, len(self._col_dets))

    @property
    def col_dets(self) -> tuple[tuple[int, ...], ...]:
        return self._col_dets

    @property
    def col_obs(self) -> tuple[tuple[int, ...], ...]:
        return self._col_obs

    @property
    def probabilities(self) -> NDArray[np.float64] | None:
        return None if self._probabilities is None else self._probabilities.copy()

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def dem_text(self) -> str | None:
        return self._dem_text

    @property
    def circuit_text(self) -> str | None:
        return self._circuit_text

    # ------------------------------------------------------------------ matrix views

    def _build_csc_pair(self) -> tuple[sp.csc_matrix, sp.csc_matrix]:
        if self._h_csc_cache is None or self._l_csc_cache is None:
            n = self.num_mechanisms
            h_indptr = np.empty(n + 1, dtype=np.int64)
            l_indptr = np.empty(n + 1, dtype=np.int64)
            h_indptr[0] = 0
            l_indptr[0] = 0
            h_rows: list[int] = []
            l_rows: list[int] = []
            for j, (ds, os_) in enumerate(zip(self._col_dets, self._col_obs, strict=True)):
                h_rows.extend(ds)
                l_rows.extend(os_)
                h_indptr[j + 1] = len(h_rows)
                l_indptr[j + 1] = len(l_rows)
            h_mat = sp.csc_matrix(
                (
                    np.ones(len(h_rows), dtype=np.uint8),
                    np.asarray(h_rows, dtype=np.int64),
                    h_indptr,
                ),
                shape=(self._num_detectors, n),
                dtype=np.uint8,
            )
            l_mat = sp.csc_matrix(
                (
                    np.ones(len(l_rows), dtype=np.uint8),
                    np.asarray(l_rows, dtype=np.int64),
                    l_indptr,
                ),
                shape=(self._num_observables, n),
                dtype=np.uint8,
            )
            h_mat.has_sorted_indices = True
            h_mat.has_canonical_format = True
            l_mat.has_sorted_indices = True
            l_mat.has_canonical_format = True
            self._h_csc_cache = h_mat
            self._l_csc_cache = l_mat
        return self._h_csc_cache, self._l_csc_cache

    def to_scipy_csc(self) -> tuple[sp.csc_matrix, sp.csc_matrix]:
        """Return defensive copies of canonical binary CSC matrices ``(H, L)``."""
        h_csc, l_csc = self._build_csc_pair()
        return h_csc.copy(), l_csc.copy()

    def to_scipy_csr(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """Return canonical binary CSR matrices ``(H, L)``."""
        h_csc, l_csc = self._build_csc_pair()
        h_csr = sp.csr_matrix(h_csc, dtype=np.uint8)
        l_csr = sp.csr_matrix(l_csc, dtype=np.uint8)
        h_csr.sort_indices()
        l_csr.sort_indices()
        return h_csr, l_csr

    def to_dense(self) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        """Return dense contiguous ``uint8`` binary matrices ``(H, L)``."""
        h_csc, l_csc = self._build_csc_pair()
        return (
            np.ascontiguousarray(h_csc.toarray(), dtype=np.uint8),
            np.ascontiguousarray(l_csc.toarray(), dtype=np.uint8),
        )

    def to_tanner_graph(self) -> SparseParityCheck:
        """Build a :class:`~qec_core.SparseParityCheck` Tanner graph from ``H``."""
        h_csc, _ = self._build_csc_pair()
        return SparseParityCheck.from_csc(
            self._num_detectors,
            self.num_mechanisms,
            h_csc.indptr,
            h_csc.indices,
        )

    def llr_weights(self) -> NDArray[np.float64]:
        """Log-likelihood ratios ``log((1 - p) / p)`` aligned with the DEM columns."""
        if self._probabilities is None:
            raise ValueError("DEM probabilities are unavailable")
        return llr_weights(self._probabilities)

    # ------------------------------------------------------------------ verification

    def syndrome(self, support: Iterable[int]) -> tuple[int, ...]:
        """Sorted detector IDs triggered by mechanism index ``support`` (counted mod 2)."""
        sup = _mod2_indices(support, self.num_mechanisms, "mechanism index")
        s: set[int] = set()
        for j in sup:
            s.symmetric_difference_update(self._col_dets[j])
        return tuple(sorted(s))

    def observable_flips(self, support: Iterable[int]) -> tuple[int, ...]:
        """Sorted observable IDs flipped by mechanism index ``support`` (counted mod 2)."""
        sup = _mod2_indices(support, self.num_mechanisms, "mechanism index")
        f: set[int] = set()
        for j in sup:
            f.symmetric_difference_update(self._col_obs[j])
        return tuple(sorted(f))

    def is_undetectable(self, support: Iterable[int]) -> bool:
        """Whether mechanism index ``support`` triggers zero detectors (``H e == 0``)."""
        return len(self.syndrome(support)) == 0

    def is_logical(self, support: Iterable[int]) -> bool:
        """Whether ``support`` (mod 2) has zero syndrome and flips at least one observable."""
        sup = _mod2_indices(support, self.num_mechanisms, "mechanism index")
        if not sup:
            return False
        s: set[int] = set()
        f: set[int] = set()
        for j in sup:
            s.symmetric_difference_update(self._col_dets[j])
            f.symmetric_difference_update(self._col_obs[j])
        return not s and bool(f)

    def eval_error(self, error: Any) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        """Evaluate binary error vector ``e`` returning ``(H e mod 2, L e mod 2)``.

        Entries follow :mod:`qec_core.gf2` input conventions (booleans, integers, or
        exact finite integral floats reduced modulo 2 via ``x & 1``).
        """
        e = _binary_vector_1d(error, self.num_mechanisms, "error")
        if self.num_mechanisms == 0:
            return (
                np.zeros(self._num_detectors, dtype=np.uint8),
                np.zeros(self._num_observables, dtype=np.uint8),
            )
        cnt = int(np.count_nonzero(e))
        if cnt == 0:
            return (
                np.zeros(self._num_detectors, dtype=np.uint8),
                np.zeros(self._num_observables, dtype=np.uint8),
            )
        if cnt <= 256 and (cnt <= 32 or cnt * 64 <= self.num_mechanisms):
            nz = np.flatnonzero(e)
            syn = np.zeros(self._num_detectors, dtype=np.uint8)
            obs = np.zeros(self._num_observables, dtype=np.uint8)
            col_dets = self._col_dets
            col_obs = self._col_obs
            for j in nz.tolist():
                for d in col_dets[j]:
                    syn[d] ^= 1
                for o in col_obs[j]:
                    obs[o] ^= 1
            return syn, obs
        h_csc, l_csc = self._build_csc_pair()
        e_i64 = e.astype(np.int64, copy=False)
        syn = np.asarray((h_csc @ e_i64) & 1, dtype=np.uint8)
        obs = np.asarray((l_csc @ e_i64) & 1, dtype=np.uint8)
        return np.ascontiguousarray(syn), np.ascontiguousarray(obs)

    def verify_correction(
        self,
        syndrome: Any,
        correction: Any,
        *,
        expected_observable_flips: Any | None = None,
    ) -> bool:
        """Check whether binary ``correction`` satisfies ``H @ correction == syndrome (mod 2)``.

        When ``expected_observable_flips`` is supplied, also checks
        ``L @ correction == expected_observable_flips (mod 2)``. All vector inputs
        are validated upfront using :mod:`qec_core.gf2` binary conventions (booleans,
        integers, or exact finite integral floats reduced modulo 2).
        """
        target_s = _binary_vector_1d(syndrome, self._num_detectors, "syndrome")
        target_l = (
            None
            if expected_observable_flips is None
            else _binary_vector_1d(
                expected_observable_flips, self._num_observables, "expected_observable_flips"
            )
        )
        actual_s, actual_l = self.eval_error(correction)
        if not bool(np.array_equal(actual_s, target_s)):
            return False
        if target_l is not None:
            return bool(np.array_equal(actual_l, target_l))
        return True

    def verify_support_correction(
        self,
        syndrome_detectors: Iterable[int],
        support: Iterable[int],
        *,
        expected_observables: Iterable[int] | None = None,
    ) -> bool:
        """Index-support counterpart of :meth:`verify_correction` (all indices reduced mod 2)."""
        target_s = _mod2_indices(syndrome_detectors, self._num_detectors, "detector index")
        target_l = (
            None
            if expected_observables is None
            else _mod2_indices(expected_observables, self._num_observables, "observable index")
        )
        sup = _mod2_indices(support, self.num_mechanisms, "mechanism index")
        if self.syndrome(sup) != target_s:
            return False
        if target_l is not None:
            return self.observable_flips(sup) == target_l
        return True

    # ------------------------------------------------------------------ serialization & identity

    def fingerprint(self) -> str:
        """Canonical SHA-256 topology fingerprint (``qecdist-dem-v1`` format).

        Matches ``qecdist.circuit.DEMProblem.fingerprint`` byte-for-byte whenever
        column index lists are already deduplicated (note that ``DEMProblem`` reduces
        repeated indices within a column modulo 2, whereas legacy ``qecdist``
        deduplicates with ``set``).
        """
        h = hashlib.sha256(
            f"qecdist-dem-v1:{self.num_mechanisms}:{self._num_detectors}:"
            f"{self._num_observables}:".encode()
        )
        for ds, os_ in zip(self._col_dets, self._col_obs, strict=True):
            h.update((",".join(map(str, ds)) + "|" + ",".join(map(str, os_)) + ";").encode())
        return h.hexdigest()

    def write_dem(
        self,
        path: str | os.PathLike[str],
        *,
        default_probability: float = 0.001,
        preserve_dem_text: bool = True,
    ) -> Path:
        """Write a flat Stim ``.dem`` file preserving mechanisms, order, and dimensions.

        When ``preserve_dem_text=True`` (default) and ``self.dem_text`` is present,
        writes the original flattened Stim DEM text verbatim (preserving detector
        coordinates and Stim's float formatting, which may differ by ~1 ULP on reload).
        Pass ``preserve_dem_text=False`` to regenerate from structured columns with
        full-precision ``repr`` probabilities for bit-exact float64 round-trips.
        """
        p = Path(path)
        if preserve_dem_text and self._dem_text is not None:
            text = self._dem_text if self._dem_text.endswith("\n") else self._dem_text + "\n"
            p.write_text(text, encoding="utf-8")
            return p

        if self._probabilities is None:
            default_p = _strict_probability(default_probability, "default_probability")
            probs: Sequence[float] = [default_p] * self.num_mechanisms
        else:
            probs = self._probabilities.tolist()

        lines: list[str] = []
        max_det = -1
        max_obs = -1
        for prob, ds, os_ in zip(probs, self._col_dets, self._col_obs, strict=True):
            if ds and ds[-1] > max_det:
                max_det = ds[-1]
            if os_ and os_[-1] > max_obs:
                max_obs = os_[-1]
            targets = " ".join([f"D{d}" for d in ds] + [f"L{o}" for o in os_])
            if targets:
                lines.append(f"error({prob!r}) {targets}")
            else:
                lines.append(f"error({prob!r})")
        if self._num_detectors > 0 and max_det < self._num_detectors - 1:
            lines.append(f"detector D{self._num_detectors - 1}")
        if self._num_observables > 0 and max_obs < self._num_observables - 1:
            lines.append(f"logical_observable L{self._num_observables - 1}")
        content = "\n".join(lines) + ("\n" if lines else "")
        p.write_text(content, encoding="utf-8")
        return p

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DEMProblem):
            return NotImplemented
        if (
            self._num_detectors != other._num_detectors
            or self._num_observables != other._num_observables
            or self._col_dets != other._col_dets
            or self._col_obs != other._col_obs
        ):
            return False
        if self._probabilities is None or other._probabilities is None:
            return self._probabilities is None and other._probabilities is None
        return bool(np.array_equal(self._probabilities, other._probabilities))

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        label = f" {self._name!r}" if self._name else ""
        return (
            f"DEMProblem({label.lstrip()}{', ' if label else ''}"
            f"mechanisms={self.num_mechanisms}, "
            f"detectors={self._num_detectors}, "
            f"observables={self._num_observables})"
        )


# ------------------------------------------------------------------ Stim helpers


def flatten_dem(dem: Any, *, strip_coordinates: bool = False) -> Any:
    """Flatten ``repeat`` blocks and ``shift_detectors`` in a ``stim.DetectorErrorModel``.

    If ``strip_coordinates=True``, detector coordinates are stripped via Stim's
    instruction API while preserving all detector and observable declarations.
    """
    stim = _require_stim()
    if not isinstance(dem, stim.DetectorErrorModel):
        raise TypeError(f"expected stim.DetectorErrorModel, got {type(dem).__name__}")
    flat = dem.flattened()
    if not strip_coordinates:
        return flat
    out = stim.DetectorErrorModel()
    for inst in flat:
        if inst.type == "detector":
            out.append(stim.DemInstruction("detector", [], inst.targets_copy()))
        else:
            out.append(inst)
    return out


@overload
def dem_to_matrices(
    obj: Any,
    *,
    sparse: Literal[True] = True,
    approximate_disjoint_errors: bool = True,
    allow_decomposed: bool = False,
    merge_duplicates: bool = False,
    drop_zero_probability: bool = False,
) -> tuple[sp.csc_matrix, sp.csc_matrix, NDArray[np.float64]]: ...


@overload
def dem_to_matrices(
    obj: Any,
    *,
    sparse: Literal[False],
    approximate_disjoint_errors: bool = True,
    allow_decomposed: bool = False,
    merge_duplicates: bool = False,
    drop_zero_probability: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.float64]]: ...


def dem_to_matrices(
    obj: Any,
    *,
    sparse: bool = True,
    approximate_disjoint_errors: bool = True,
    allow_decomposed: bool = False,
    merge_duplicates: bool = False,
    drop_zero_probability: bool = False,
) -> (
    tuple[sp.csc_matrix, sp.csc_matrix, NDArray[np.float64]]
    | tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.float64]]
):
    """Extract ``(H, L, priors)`` from a ``stim.Circuit`` or ``stim.DetectorErrorModel``."""
    pb = DEMProblem.from_stim(
        obj,
        approximate_disjoint_errors=approximate_disjoint_errors,
        allow_decomposed=allow_decomposed,
        merge_duplicates=merge_duplicates,
        drop_zero_probability=drop_zero_probability,
    )
    probs = pb.probabilities
    assert probs is not None
    if sparse:
        h_csc, l_csc = pb.to_scipy_csc()
        return h_csc, l_csc, probs
    h_dense, l_dense = pb.to_dense()
    return h_dense, l_dense, probs


# ------------------------------------------------------------------ exact reduction & folding


@dataclass(frozen=True)
class DEMReduction:
    """Result of an exact fault-distance- and marginal-preserving DEM reduction.

    - ``problem`` is the reduced :class:`DEMProblem`.
    - ``rep[j]`` is an original mechanism index touching no removed detector that
      acts as a structural representative for reduced mechanism ``j``.
    - ``projected_classes[j]`` lists every original mechanism merged into reduced
      mechanism ``j``; when probabilities are available, reduced probability ``j``
      is ``parity_probability(original.probabilities[k] for k in projected_classes[j])``.
    - ``removed_detectors`` lists original detector indices dropped by sector reduction.
    """

    original: DEMProblem
    problem: DEMProblem
    rep: tuple[int, ...]
    projected_classes: tuple[tuple[int, ...], ...]
    removed_detectors: tuple[int, ...]
    stats: dict[str, Any]

    def lift(self, support: Iterable[int]) -> list[int]:
        """Lift a reduced mechanism support back to original representative mechanism IDs (mod 2)."""
        sup = _mod2_indices(support, self.problem.num_mechanisms, "reduced mechanism index")
        acc: set[int] = set()
        for j in sup:
            orig_j = self.rep[j]
            if orig_j in acc:
                acc.remove(orig_j)
            else:
                acc.add(orig_j)
        return sorted(acc)


def _composite_columns(
    unique_cols: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
) -> set[int]:
    """Indices in ``unique_cols`` equal to the disjoint union of two other present columns."""
    sig = set(unique_cols)
    by_det: dict[int, list[int]] = {}
    det_sets: list[frozenset[int]] = []
    obs_sets: list[frozenset[int]] = []
    for j, (ds, os_) in enumerate(unique_cols):
        det_sets.append(frozenset(ds))
        obs_sets.append(frozenset(os_))
        for d in ds:
            by_det.setdefault(d, []).append(j)
    comp: set[int] = set()
    for j, (ds, os_) in enumerate(unique_cols):
        tot = len(ds) + len(os_)
        if tot < 2 or not ds:
            continue
        s_set = det_sets[j]
        o_set = obs_sets[j]
        d_min = min(ds, key=lambda d: len(by_det[d]))
        for a in by_det[d_min]:
            if a == j:
                continue
            da, oa = unique_cols[a]
            if len(da) + len(oa) >= tot:
                continue
            da_set = det_sets[a]
            oa_set = obs_sets[a]
            if da_set <= s_set and oa_set <= o_set:
                rest = (tuple(sorted(s_set - da_set)), tuple(sorted(o_set - oa_set)))
                if rest != ((), ()) and rest in sig:
                    comp.add(j)
                    break
    return comp


def _candidate_removable(
    unique_cols: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    num_detectors: int,
) -> list[list[int]]:
    """Detector components built from non-composite mechanisms that touch no observable."""
    comp = _composite_columns(unique_cols)
    parent = list(range(num_detectors))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for j, (ds, _) in enumerate(unique_cols):
        if j in comp or len(ds) < 2:
            continue
        r0 = find(ds[0])
        for d in ds[1:]:
            r = find(d)
            if r != r0:
                parent[r] = r0

    obs_roots = {
        find(d) for j, (ds, os_) in enumerate(unique_cols) if os_ and j not in comp for d in ds
    }
    groups: dict[int, list[int]] = {}
    used = {d for ds, _ in unique_cols for d in ds}
    for d in sorted(used):
        r = find(d)
        if r not in obs_roots:
            groups.setdefault(r, []).append(d)
    return list(groups.values())


def _project(
    cols: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    removed: set[int],
    *,
    drop_empty: bool = True,
) -> tuple[dict[tuple[tuple[int, ...], tuple[int, ...]], int | None], bool]:
    """Project columns by dropping ``removed`` detectors.

    Returns ``(best, ok)`` where ``best[key]`` is the first original column index
    touching no removed detector (a pure representative), or ``None`` if no such
    member exists. ``ok`` is ``True`` iff every kept class has a pure representative.
    """
    best: dict[tuple[tuple[int, ...], tuple[int, ...]], int | None] = {}
    for j, (ds, os_) in enumerate(cols):
        kd = tuple(d for d in ds if d not in removed)
        key = (kd, os_)
        if drop_empty and key == ((), ()):
            continue
        pure = len(kd) == len(ds)
        cur = best.get(key)
        if cur is None:
            best[key] = j if pure else None
    ok = all(v is not None for v in best.values())
    return best, ok


def _projection_has_pure_reps(
    unique_cols: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    removed: set[int],
    *,
    drop_empty: bool = True,
) -> bool:
    """Whether every non-empty projected class retains at least one pure column."""
    has_pure: dict[tuple[tuple[int, ...], tuple[int, ...]], bool] = {}
    for ds, os_ in unique_cols:
        kd = tuple(d for d in ds if d not in removed)
        key = (kd, os_)
        if drop_empty and key == ((), ()):
            continue
        pure = len(kd) == len(ds)
        if pure:
            has_pure[key] = True
        elif key not in has_pure:
            has_pure[key] = False
    return all(has_pure.values())


def merge_duplicate_mechanisms(
    pb: DEMProblem,
    *,
    drop_empty: bool = True,
) -> DEMReduction:
    """Merge mechanisms with identical ``(detectors, observables)`` columns.

    Combines independent mechanism probabilities via :func:`parity_probability`.
    When ``drop_empty=True`` (default), empty ``((), ())`` columns that trigger
    no detector and flip no observable are dropped.
    """
    cols = list(zip(pb.col_dets, pb.col_obs, strict=True))
    return _build_reduction(pb, cols, set(), drop_empty=drop_empty)


def reduce_dem(pb: DEMProblem, *, sector: bool = True) -> DEMReduction:
    """Exact fault-distance- and marginal-preserving DEM reduction.

    - Merges duplicate projected mechanisms and synthesizes their marginal parity
      probability via :func:`parity_probability`.
    - Drops empty ``((), ())`` projected columns.
    - When ``sector=True``, drops detector components unrelated to the logical
      observables whenever every surviving projected class retains a pure
      representative touching no removed detector (guaranteeing exact fault-distance
      preservation and exact same-weight lifting via :meth:`DEMReduction.lift`).
    """
    cols = list(zip(pb.col_dets, pb.col_obs, strict=True))
    removed: set[int] = set()
    if sector and pb.num_observables > 0:
        unique_cols = list(dict.fromkeys(cols))
        groups = _candidate_removable(unique_cols, pb.num_detectors)
        all_cand = {d for g in groups for d in g}
        if all_cand:
            if _projection_has_pure_reps(unique_cols, all_cand, drop_empty=True):
                removed = all_cand
            else:
                for g in sorted(groups, key=len, reverse=True):
                    trial = removed | set(g)
                    if _projection_has_pure_reps(unique_cols, trial, drop_empty=True):
                        removed = trial
    return _build_reduction(pb, cols, removed, drop_empty=True)


def _build_reduction(
    pb: DEMProblem,
    cols: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    removed: set[int],
    *,
    drop_empty: bool,
) -> DEMReduction:
    keep_dets = [d for d in range(pb.num_detectors) if d not in removed]
    new_id = {d: i for i, d in enumerate(keep_dets)}
    best: dict[tuple[tuple[int, ...], tuple[int, ...]], int | None] = {}
    members_by_key: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
    if removed:
        for j, (ds, os_) in enumerate(cols):
            kd = tuple(d for d in ds if d not in removed)
            key = (kd, os_)
            if drop_empty and key == ((), ()):
                continue
            members_by_key.setdefault(key, []).append(j)
            cur = best.get(key)
            if cur is None:
                best[key] = j if len(kd) == len(ds) else None
    else:
        for j, key in enumerate(cols):
            if drop_empty and key == ((), ()):
                continue
            members = members_by_key.get(key)
            if members is None:
                members_by_key[key] = [j]
                best[key] = j
            else:
                members.append(j)

    assert all(v is not None for v in best.values())
    raw_probs = pb._probabilities
    rep: list[int] = []
    projected_classes: list[tuple[int, ...]] = []
    red_probs: list[float] | None = [] if raw_probs is not None else None
    cd: list[tuple[int, ...]] = []
    co: list[tuple[int, ...]] = []

    ordered = sorted(
        ((key, rep_idx) for key, rep_idx in best.items() if rep_idx is not None),
        key=lambda kv: kv[1],
    )
    for (kd, os_), rep_idx in ordered:
        members = members_by_key[(kd, os_)]
        rep.append(rep_idx)
        projected_classes.append(tuple(members))
        if red_probs is not None and raw_probs is not None:
            if len(members) == 1:
                red_probs.append(float(raw_probs[members[0]]))
            else:
                q = 0.0
                for k in members:
                    p = float(raw_probs[k])
                    q = p * (1.0 - q) + (1.0 - p) * q
                red_probs.append(q + 0.0)
        cd.append(tuple(new_id[d] for d in kd) if removed else kd)
        co.append(os_)

    red = DEMProblem._from_validated(
        tuple(cd),
        tuple(co),
        len(keep_dets),
        pb.num_observables,
        probabilities=None if red_probs is None else np.asarray(red_probs, dtype=np.float64),
        name=(pb.name or "dem") + ":reduced",
    )
    stats: dict[str, Any] = {
        "mechanisms": [pb.num_mechanisms, red.num_mechanisms],
        "detectors": [pb.num_detectors, red.num_detectors],
        "removed_detectors": len(removed),
        "merged_or_dropped_mechanisms": pb.num_mechanisms - red.num_mechanisms,
        "probability_model": "marginal_parity" if red_probs is not None else "unknown",
        "largest_projected_class": max((len(c) for c in projected_classes), default=0),
    }
    return DEMReduction(
        original=pb,
        problem=red,
        rep=tuple(rep),
        projected_classes=tuple(projected_classes),
        removed_detectors=tuple(sorted(removed)),
        stats=stats,
    )


def fold_dem(pb: DEMProblem, slice_width: SupportsIndex) -> DEMProblem:
    """XOR consecutive detector slices of equal ``slice_width``, retaining all mechanisms.

    Detector ``t * slice_width + i`` maps to row ``i`` modulo 2. Every undetectable
    fault support of ``pb`` remains undetectable on the folded DEM with the same
    observable flip, so folded fault distance is a sound lower bound.
    """
    width = _strict_nonneg_int(slice_width, "slice_width")
    if width == 0 or width > pb.num_detectors or pb.num_detectors % width != 0:
        raise ValueError(
            f"slice_width must be a positive integer dividing num_detectors ({pb.num_detectors}), "
            f"got {width}"
        )
    folded_dets = tuple(
        _mod2_indices((d % width for d in ds), width, "detector index") for ds in pb.col_dets
    )
    return DEMProblem._from_validated(
        folded_dets,
        pb.col_obs,
        width,
        pb.num_observables,
        probabilities=pb.probabilities,
        name=(pb.name or "dem") + ":folded",
    )
