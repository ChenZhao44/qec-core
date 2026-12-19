from __future__ import annotations

import copy
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import given, settings
from hypothesis import strategies as st
from qec_core import DEMProblem, DEMReduction, SparseParityCheck, dem


def _brute_force_min_logical_weight(pb: DEMProblem) -> int | None:
    """Exact minimum logical fault weight by exhaustive enumeration (for small n)."""
    best: int | None = None
    for mask in range(1, 1 << pb.num_mechanisms):
        sup = [j for j in range(pb.num_mechanisms) if (mask >> j) & 1]
        if pb.is_logical(sup):
            w = len(sup)
            if best is None or w < best:
                best = w
    return best


def _exact_marginal_distribution(
    pb: DEMProblem,
    keep_dets: tuple[int, ...],
) -> dict[tuple[tuple[int, ...], tuple[int, ...]], float]:
    """Exact joint distribution of (kept_detectors, observables) over all 2^n fault realizations."""
    probs = pb.probabilities
    assert probs is not None
    keep_set = set(keep_dets)
    remap = {d: i for i, d in enumerate(keep_dets)}
    dist: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    for mask in range(1 << pb.num_mechanisms):
        weight_p = 1.0
        ds: set[int] = set()
        os_: set[int] = set()
        for j in range(pb.num_mechanisms):
            if (mask >> j) & 1:
                weight_p *= float(probs[j])
                ds.symmetric_difference_update(remap[d] for d in pb.col_dets[j] if d in keep_set)
                os_.symmetric_difference_update(pb.col_obs[j])
            else:
                weight_p *= 1.0 - float(probs[j])
        key = (tuple(sorted(ds)), tuple(sorted(os_)))
        dist[key] = dist.get(key, 0.0) + weight_p
    return dist


# ------------------------------------------------------------------ core (no stim needed)


def test_parity_and_xor_probability_accuracy_and_validation() -> None:
    assert dem.combine_xor_probability(0.0, 0.0) == 0.0
    assert dem.combine_xor_probability(1.0, 0.0) == 1.0
    assert dem.combine_xor_probability(1.0, 1.0) == 0.0
    assert dem.combine_xor_probability(0.5, 0.123) == pytest.approx(0.5)
    assert dem.combine_xor_probability(0.1, 0.2) == pytest.approx(0.1 * 0.8 + 0.9 * 0.2)

    # Accuracy near p = 1 (avoids catastrophic cancellation).
    eps = 1e-12
    p = 1.0 - eps
    assert dem.combine_xor_probability(p, p) == pytest.approx(2.0 * eps * (1.0 - eps), rel=1e-12)

    # Parity of independent events matches exact 2^m enumeration.
    ps = [0.05, 0.17, 0.31, 0.42]
    exact = 0.0
    for mask in range(1 << len(ps)):
        if mask.bit_count() & 1:
            term = 1.0
            for i, pi in enumerate(ps):
                term *= pi if ((mask >> i) & 1) else (1.0 - pi)
            exact += term
    assert dem.parity_probability(ps) == pytest.approx(exact, abs=1e-15)
    assert dem.parity_probability([]) == 0.0

    # Validation.
    for bad in (-0.1, 1.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            dem.combine_xor_probability(bad, 0.1)
        with pytest.raises(ValueError):
            dem.parity_probability([0.1, bad])
    for bad_type in (True, 1 + 0j, "0.1"):
        with pytest.raises(TypeError):
            dem.combine_xor_probability(bad_type, 0.1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dem.parity_probability("0.1")  # type: ignore[arg-type]


def test_llr_weights_values_and_validation() -> None:
    w = dem.llr_weights([0.1, 0.5, 0.9])
    assert w.dtype == np.float64
    assert np.allclose(w, [np.log(9.0), 0.0, -np.log(9.0)])
    assert dem.llr_weights([]).shape == (0,)
    assert np.allclose(dem.llr_weights(p for p in [0.25]), [np.log(3.0)])

    for bad in ([0.0], [1.0], [-0.1], [1.2], [float("nan")]):
        with pytest.raises(ValueError):
            dem.llr_weights(bad)
    with pytest.raises(ValueError):
        dem.llr_weights(np.full((2, 2), 0.1))
    with pytest.raises(TypeError):
        dem.llr_weights(np.array([True, False]))
    with pytest.raises(TypeError):
        dem.llr_weights("0.1")


def test_dem_problem_matrices_tanner_verification_and_immutability() -> None:
    # Repetition-like 3-mechanism DEM: d = 3 logical {0, 1, 2}.
    pb = DEMProblem(
        [[0], [0, 1], [1]],
        [[], [], [0]],
        2,
        1,
        probabilities=[0.01, 0.02, 0.03],
        name="rep3",
    )
    assert pb.num_mechanisms == 3
    assert pb.n == 3
    assert pb.num_detectors == 2
    assert pb.num_observables == 1
    assert pb.shape == (2, 3)
    assert pb.name == "rep3"
    assert "rep3" in repr(pb)

    # Matrix views (CSC, CSR, dense) and from_matrices round-trip.
    h_csc, l_csc = pb.to_scipy_csc()
    h_csr, l_csr = pb.to_scipy_csr()
    h_dense, l_dense = pb.to_dense()
    assert h_csc.shape == (2, 3) and l_csc.shape == (1, 3)
    assert np.array_equal(h_csc.toarray(), h_dense)
    assert np.array_equal(h_csr.toarray(), h_dense)
    assert np.array_equal(l_csc.toarray(), l_dense)
    assert np.array_equal(l_csr.toarray(), l_dense)

    rebuilt = DEMProblem.from_matrices(h_csc, l_csc, probabilities=pb.probabilities, name="rep3")
    assert rebuilt == pb
    assert rebuilt.fingerprint() == pb.fingerprint()

    # Defensive copies: mutating returned arrays/matrices OR input probability buffer cannot corrupt pb.
    raw_p = np.array([0.01, 0.02, 0.03], dtype=np.float64)
    pb_buf = DEMProblem([[0], [0, 1], [1]], [[], [], [0]], 2, 1, probabilities=raw_p)
    pb_mat = DEMProblem.from_matrices(h_csc, l_csc, probabilities=raw_p)
    raw_p *= 2.0
    raw_p[0] = float("nan")
    assert pb_buf.probabilities is not None and np.array_equal(
        pb_buf.probabilities, [0.01, 0.02, 0.03]
    )
    assert pb_mat.probabilities is not None and np.array_equal(
        pb_mat.probabilities, [0.01, 0.02, 0.03]
    )

    probs_copy = pb.probabilities
    assert probs_copy is not None
    probs_copy[0] = 0.99
    assert pb.probabilities is not None and pb.probabilities[0] == 0.01
    h_csc[0, 0] = 0
    assert pb.to_dense()[0][0, 0] == 1

    # Tanner graph integration with v0.3.
    tg = pb.to_tanner_graph()
    assert isinstance(tg, SparseParityCheck)
    assert np.array_equal(tg.to_dense(), h_dense)

    # Index-support verification (including mod-2 duplicate cancellation).
    assert pb.syndrome([]) == ()
    assert pb.syndrome([0]) == (0,)
    assert pb.syndrome([0, 0, 1]) == (0, 1)
    assert pb.syndrome([0, 1, 2]) == ()
    assert pb.observable_flips([0, 1, 2]) == (0,)
    assert pb.is_undetectable([]) is True
    assert pb.is_logical([]) is False
    assert pb.is_logical([0, 1]) is False
    assert pb.is_logical([0, 1, 2]) is True
    assert pb.is_logical([0, 1, 2, 0, 0]) is True

    # Binary-vector verification.
    syn, obs = pb.eval_error([1, 1, 1])
    assert np.array_equal(syn, [0, 0])
    assert np.array_equal(obs, [1])
    assert pb.verify_correction([1, 0], [1, 0, 0]) is True
    assert pb.verify_correction([1, 0], [1, 0, 0], expected_observable_flips=[0]) is True
    assert pb.verify_correction([1, 0], [1, 0, 0], expected_observable_flips=[1]) is False
    assert pb.verify_correction([1, 0], [0, 1, 1], expected_observable_flips=[1]) is True
    assert pb.verify_support_correction([0], [0], expected_observables=[]) is True
    assert pb.verify_support_correction([0], (j for j in [1, 2]), expected_observables=[0]) is True
    assert pb.verify_support_correction([0], [1, 2], expected_observables=[]) is False

    # N1: malformed expected observable arguments always raise regardless of syndrome match.
    with pytest.raises(ValueError):
        pb.verify_correction([0, 1], [1, 0, 0], expected_observable_flips=[1, 1, 1, 1])
    with pytest.raises(IndexError):
        pb.verify_support_correction([1], [0], expected_observables=[99])

    # LLR weights, equality, unhashability, pickle/deepcopy.
    assert np.allclose(pb.llr_weights(), dem.llr_weights([0.01, 0.02, 0.03]))
    assert pickle.loads(pickle.dumps(pb)) == pb
    assert copy.deepcopy(pb) == pb
    with pytest.raises(TypeError):
        hash(pb)  # type: ignore[arg-type]


def test_dem_problem_empty_and_validation_errors() -> None:
    empty = DEMProblem([], [], 0, 0, probabilities=[])
    assert empty.num_mechanisms == 0
    assert empty.to_dense()[0].shape == (0, 0)
    assert empty.to_dense()[1].shape == (0, 0)
    syn, obs = empty.eval_error([])
    assert syn.shape == (0,) and obs.shape == (0,)
    assert empty.verify_correction([], [], expected_observable_flips=[]) is True

    no_prob = DEMProblem([[0]], [[0]], 1, 1)
    with pytest.raises(ValueError, match="unavailable"):
        no_prob.llr_weights()

    # Duplicate mod-2 cancellation inside constructor columns & sparse COO.
    dup_pb = DEMProblem([[0, 0, 1]], [[0, 0]], 2, 1)
    assert dup_pb.col_dets == ((1,),)
    assert dup_pb.col_obs == ((),)
    h_coo = sp.coo_matrix(([1, 1, 1], ([0, 0, 1], [0, 0, 0])), shape=(2, 1), dtype=np.uint8)
    l_coo = sp.coo_matrix(([1, 1], ([0, 0], [0, 0])), shape=(1, 1), dtype=np.uint8)
    assert DEMProblem.from_matrices(h_coo, l_coo) == dup_pb

    # Error paths.
    with pytest.raises(ValueError):
        DEMProblem([[0]], [[], []], 1, 1)
    with pytest.raises(ValueError):
        DEMProblem([[0]], [[]], -1, 1)
    with pytest.raises(IndexError):
        DEMProblem([[2]], [[]], 2, 1)
    with pytest.raises(IndexError):
        DEMProblem([[-1]], [[]], 2, 1)
    with pytest.raises(TypeError):
        DEMProblem([[True]], [[]], 2, 1)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        DEMProblem([[1.5]], [[]], 2, 1)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        DEMProblem.from_matrices(np.zeros((2, 3), dtype=np.uint8), np.zeros((1, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        no_prob.eval_error([0.5])
    with pytest.raises(IndexError):
        no_prob.syndrome([1])
    with pytest.raises(IndexError):
        no_prob.syndrome([-1])

    # N4: reject unordered containers for probabilities and normalize -0.0 to +0.0.
    with pytest.raises(TypeError):
        DEMProblem([[0], [0]], [[], []], 1, 1, probabilities={0.1, 0.2})
    with pytest.raises(TypeError):
        DEMProblem([[0]], [[]], 1, 1, probabilities={0: 0.1})
    with pytest.raises(TypeError):
        dem.parity_probability({0.1, 0.2})
    with pytest.raises(TypeError):
        dem.llr_weights({0.1, 0.2})
    neg_zero = DEMProblem([[0]], [[]], 1, 1, probabilities=np.array([-0.0], dtype=np.float64))
    assert neg_zero.probabilities is not None
    assert math.copysign(1.0, float(neg_zero.probabilities[0])) == 1.0
    assert math.copysign(1.0, dem.combine_xor_probability(-0.0, -0.0)) == 1.0


def test_merge_duplicates_exact_reduction_and_fold_dem() -> None:
    # Sector A (detectors 0, 1) touches observable 0; Sector B (detectors 2, 3) is unrelated;
    # Mechanism 5 is a composite Y-like column (0, 2) = mech 0 + mech 3;
    # Mechanism 6 duplicates mech 0; Mechanism 7 is empty ((), ()).
    col_dets = [[0], [0, 1], [1], [2], [2, 3], [0, 2], [0], []]
    col_obs = [[], [], [0], [], [], [], [], []]
    probs = [0.01, 0.02, 0.03, 0.04, 0.05, 0.005, 0.015, 0.1]
    pb = DEMProblem(col_dets, col_obs, 4, 1, probabilities=probs, name="two_sector")

    # Pure duplicate merge keeps all 4 detectors, drops empty mech 7, merges mech 0 & 6.
    merged = dem.merge_duplicate_mechanisms(pb, drop_empty=True)
    assert isinstance(merged, DEMReduction)
    assert merged.removed_detectors == ()
    assert merged.problem.num_detectors == 4
    assert merged.problem.num_mechanisms == 6
    assert merged.projected_classes[0] == (0, 6)
    assert merged.problem.probabilities is not None
    assert merged.problem.probabilities[0] == pytest.approx(
        dem.combine_xor_probability(0.01, 0.015), abs=1e-15
    )

    # drop_empty=False retains merged empty column.
    merged_keep = dem.merge_duplicate_mechanisms(pb, drop_empty=False)
    assert merged_keep.problem.num_mechanisms == 7

    # Exact sector reduction drops detectors 2 & 3, merges mech 5 (projected to [0]) into class [0, 5, 6].
    red = dem.reduce_dem(pb, sector=True)
    assert red.removed_detectors == (2, 3)
    assert red.problem.num_detectors == 2
    assert red.problem.num_mechanisms == 3
    assert red.projected_classes[0] == (0, 5, 6)
    assert red.rep[0] == 0

    # Exact marginal distribution on kept detectors (0, 1) and observable 0 matches to 1e-14!
    orig_dist = _exact_marginal_distribution(pb, (0, 1))
    red_dist = _exact_marginal_distribution(red.problem, (0, 1))
    assert set(orig_dist) == set(red_dist)
    for k in orig_dist:
        assert red_dist[k] == pytest.approx(orig_dist[k], abs=1e-14)

    # Lifted logical from reduced problem is valid on original with identical weight.
    assert red.problem.is_logical([0, 1, 2])
    lifted = red.lift([0, 1, 2])
    assert lifted == [0, 1, 2]
    assert pb.is_logical(lifted)
    with pytest.raises(IndexError):
        red.lift([99])

    # Greedy per-group fallback in reduce_dem: removing all candidate groups together fails
    # pure-representative check (group {0} has no pure representative for (1, 2, 3)|(0,)),
    # while greedy per-group removal skips {0} and still removes independent group {4}.
    fb_cols = [
        ((1,), ()),
        ((1, 2, 3), ()),
        ((2,), ()),
        ((0, 2), ()),
        ((1, 3), (0,)),
        ((0,), ()),
        ((0, 1, 2, 3), (0,)),
        ((4,), ()),
    ]
    fb_pb = DEMProblem(
        [d for d, _ in fb_cols],
        [o for _, o in fb_cols],
        5,
        1,
        probabilities=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08],
    )
    groups = dem._candidate_removable(fb_cols, 5)
    all_cand = {d for g in groups for d in g}
    assert all_cand == {0, 4} and not dem._project(fb_cols, all_cand, drop_empty=True)[1]
    fb_red = dem.reduce_dem(fb_pb, sector=True)
    assert fb_red.removed_detectors == (4,)
    assert _brute_force_min_logical_weight(fb_pb) == _brute_force_min_logical_weight(fb_red.problem)
    keep_dets = tuple(d for d in range(5) if d not in set(fb_red.removed_detectors))
    orig_fb = _exact_marginal_distribution(fb_pb, keep_dets)
    red_fb = _exact_marginal_distribution(fb_red.problem, tuple(range(len(keep_dets))))
    for k in set(orig_fb) | set(red_fb):
        assert red_fb.get(k, 0.0) == pytest.approx(orig_fb.get(k, 0.0), abs=1e-13)

    # Time folding: 4 detectors folded to slice width 2 -> detector d maps to d % 2.
    folded = dem.fold_dem(pb, 2)
    assert folded.num_detectors == 2
    assert folded.num_mechanisms == pb.num_mechanisms
    # mech 5 had detectors [0, 2] -> both map to 0 mod 2 -> cancel to ()!
    assert folded.col_dets[5] == ()
    assert folded.is_logical([0, 1, 2])
    with pytest.raises(ValueError):
        dem.fold_dem(pb, 3)
    with pytest.raises(ValueError):
        dem.fold_dem(pb, 0)
    with pytest.raises(TypeError):
        dem.fold_dem(pb, True)  # type: ignore[arg-type]


@settings(max_examples=40, deadline=None)
@given(
    nd=st.integers(min_value=1, max_value=5),
    no=st.integers(min_value=1, max_value=2),
    n=st.integers(min_value=1, max_value=7),
    data=st.data(),
)
def test_reduce_dem_preserves_exact_distance_and_marginals_hypothesis(
    nd: int, no: int, n: int, data: st.DataObject
) -> None:
    col_dets = [data.draw(st.lists(st.integers(0, nd - 1), max_size=3)) for _ in range(n)]
    col_obs = [data.draw(st.lists(st.integers(0, no - 1), max_size=no)) for _ in range(n)]
    probs = [
        data.draw(
            st.one_of(
                st.sampled_from([0.0, 0.5, 1.0]),
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            )
        )
        for _ in range(n)
    ]
    pb = DEMProblem(col_dets, col_obs, nd, no, probabilities=probs)
    red = dem.reduce_dem(pb, sector=True)

    # 1. Exact fault distance preserved.
    d_orig = _brute_force_min_logical_weight(pb)
    d_red = _brute_force_min_logical_weight(red.problem)
    assert d_orig == d_red

    # 2. Every reduced logical lifts to an original logical of at most the same weight.
    for mask in range(1, 1 << red.problem.num_mechanisms):
        sup = [j for j in range(red.problem.num_mechanisms) if (mask >> j) & 1]
        if red.problem.is_logical(sup):
            lifted = red.lift(sup)
            assert pb.is_logical(lifted)
            assert len(lifted) <= len(sup)

    # 3. Exact marginal distribution over retained detectors + observables preserved.
    keep_dets = tuple(d for d in range(nd) if d not in set(red.removed_detectors))
    orig_dist = _exact_marginal_distribution(pb, keep_dets)
    red_dist = _exact_marginal_distribution(red.problem, tuple(range(len(keep_dets))))
    all_keys = set(orig_dist) | set(red_dist)
    for k in all_keys:
        assert red_dist.get(k, 0.0) == pytest.approx(orig_dist.get(k, 0.0), abs=1e-12)


def test_missing_stim_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "stim", None)
    with pytest.raises(ImportError, match="qec-core\\[stim\\]"):
        DEMProblem.from_stim(object())
    with pytest.raises(ImportError, match="qec-core\\[stim\\]"):
        dem.flatten_dem(object())
    with pytest.raises(ImportError, match="qec-core\\[stim\\]"):
        DEMProblem.from_file(tmp_path / "x.dem")


# ------------------------------------------------------------------ Stim integration


def test_stim_circuit_and_dem_roundtrip_and_reduction(tmp_path: Path) -> None:
    stim = pytest.importorskip("stim")

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
        before_round_data_depolarization=0.001,
    )
    pb = DEMProblem.from_stim(circuit, name="surf_d3")
    assert pb.num_detectors == circuit.num_detectors
    assert pb.num_observables == circuit.num_observables
    assert pb.num_mechanisms > 0
    assert pb.probabilities is not None
    assert np.all((pb.probabilities > 0.0) & (pb.probabilities < 0.5))

    # dem_to_matrices sparse and dense agree with DEMProblem.
    h_csc, l_csc, priors = dem.dem_to_matrices(circuit, sparse=True)
    h_dense, l_dense, priors_d = dem.dem_to_matrices(circuit, sparse=False)
    assert np.array_equal(h_csc.toarray(), h_dense)
    assert np.array_equal(l_csc.toarray(), l_dense)
    assert np.array_equal(priors, priors_d)
    assert np.array_equal(h_dense, pb.to_dense()[0])

    # File round-trip for both .stim and .dem (including explicit empty name="" and bit-exact repr export).
    stim_path = tmp_path / "surf.stim"
    stim_path.write_text(str(circuit), encoding="utf-8")
    pb_from_stim_file = DEMProblem.from_file(stim_path)
    assert pb_from_stim_file == pb
    assert DEMProblem.from_file(stim_path, name="").name == ""

    dem_path = pb.write_dem(tmp_path / "surf.dem")
    pb_from_dem_file = DEMProblem.from_file(dem_path)
    assert pb_from_dem_file.fingerprint() == pb.fingerprint()
    assert pb_from_dem_file.num_detectors == pb.num_detectors
    assert pb_from_dem_file.num_observables == pb.num_observables

    exact_dem_path = pb.write_dem(tmp_path / "surf_exact.dem", preserve_dem_text=False)
    assert DEMProblem.from_file(exact_dem_path) == pb

    # Exact sector reduction drops the X-detector sector on a Z-memory surface code!
    red = dem.reduce_dem(pb, sector=True)
    assert red.problem.num_detectors < pb.num_detectors
    assert red.problem.num_mechanisms < pb.num_mechanisms

    # Shortest graphlike error from Stim circuit maps to a valid logical support on pb.
    sig_to_col = {
        (ds, os_): j for j, (ds, os_) in enumerate(zip(pb.col_dets, pb.col_obs, strict=True))
    }
    graphlike = circuit.shortest_graphlike_error()
    support: list[int] = []
    for err in graphlike:
        ds: set[int] = set()
        os_: set[int] = set()
        for t in err.dem_error_terms:
            target = t.dem_target
            if target.is_relative_detector_id():
                ds.symmetric_difference_update((target.val,))
            elif target.is_logical_observable_id():
                os_.symmetric_difference_update((target.val,))
        support.append(sig_to_col[(tuple(sorted(ds)), tuple(sorted(os_)))])
    assert len(support) == 3
    assert pb.is_logical(support)

    # write_dem preserves trailing unused detectors/observables and normalizes -0.0.
    pb_sparse_unused = DEMProblem([[0]], [[]], 5, 3, probabilities=[-0.0])
    out = pb_sparse_unused.write_dem(tmp_path / "unused.dem")
    assert "error(-0.0)" not in out.read_text(encoding="utf-8")
    reloaded = DEMProblem.from_file(out)
    assert reloaded == pb_sparse_unused

    with pytest.raises(ValueError, match=r"\.dem or \.stim"):
        DEMProblem.from_file(tmp_path / "bad.txt")


def test_stim_repeat_shift_coordinates_and_decomposed_handling() -> None:
    stim = pytest.importorskip("stim")

    # DEM with repeat block, shift_detectors, detector coordinates, duplicate errors, and zero prob.
    raw_dem = stim.DetectorErrorModel(
        """
        error(0.01) D0
        error(0.02) D0
        error(0.0) D0 D1
        detector(1, 2, 3) D0
        repeat 2 {
            error(0.05) D0 D1 L0
            shift_detectors(0, 0, 1) 1
        }
        """
    )
    flat_keep = dem.flatten_dem(raw_dem, strip_coordinates=False)
    flat_stripped = dem.flatten_dem(raw_dem, strip_coordinates=True)
    assert flat_keep.num_detectors == raw_dem.num_detectors
    assert flat_stripped.num_detectors == raw_dem.num_detectors
    assert "detector(" not in str(flat_stripped)

    pb_raw = DEMProblem.from_stim(raw_dem)
    assert pb_raw.num_mechanisms == 5
    pb_nonzero = DEMProblem.from_stim(raw_dem, drop_zero_probability=True)
    assert pb_nonzero.num_mechanisms == 4
    pb_merged = DEMProblem.from_stim(raw_dem, merge_duplicates=True)
    assert pb_merged.num_mechanisms == 4
    assert pb_merged.probabilities is not None
    assert pb_merged.probabilities[0] == pytest.approx(
        dem.combine_xor_probability(0.01, 0.02), abs=1e-15
    )

    # Decomposed errors (^ separators) rejected by default, allowed with allow_decomposed=True.
    decomp_dem = stim.DetectorErrorModel("error(0.01) D0 D1 ^ D2 L0\n")
    with pytest.raises(ValueError, match="allow_decomposed"):
        DEMProblem.from_stim(decomp_dem)
    pb_decomp = DEMProblem.from_stim(decomp_dem, allow_decomposed=True)
    assert pb_decomp.col_dets == ((0, 1, 2),)
    assert pb_decomp.col_obs == ((0,),)

    with pytest.raises(TypeError):
        DEMProblem.from_stim("not a dem")
    with pytest.raises(TypeError):
        dem.flatten_dem("not a dem")


def test_eval_error_dense_high_degree_no_uint8_overflow_and_sparse_parity() -> None:
    # 300 mechanisms all triggering detector 0 (> 256 so uint8 accumulation would overflow).
    n_mech = 300
    col_dets = [[0] for _ in range(n_mech)]
    col_obs = [[0] if j % 3 == 0 else [] for j in range(n_mech)]
    pb = DEMProblem(col_dets, col_obs, 2, 1)

    # Dense error triggering all 300 mechanisms (even -> detector 0 parity = 0; 100 obs -> parity = 0).
    e_all = np.ones(n_mech, dtype=np.uint8)
    syn_all, obs_all = pb.eval_error(e_all)
    assert np.array_equal(syn_all, np.array([0, 0], dtype=np.uint8))
    assert np.array_equal(obs_all, np.array([0], dtype=np.uint8))

    # 299 mechanisms (odd -> detector 0 parity = 1; 99 obs -> parity = 1).
    e_299 = np.ones(n_mech, dtype=np.uint8)
    e_299[0] = 0
    syn_299, obs_299 = pb.eval_error(e_299)
    assert np.array_equal(syn_299, np.array([1, 0], dtype=np.uint8))
    assert np.array_equal(obs_299, np.array([1], dtype=np.uint8))

    # Sparse error (weight 5) agrees with support-based syndrome / observable_flips.
    e_sparse = np.zeros(n_mech, dtype=np.uint8)
    sup = [0, 3, 6, 7, 299]
    e_sparse[sup] = 1
    syn_s, obs_s = pb.eval_error(e_sparse)
    assert tuple(np.flatnonzero(syn_s).tolist()) == pb.syndrome(sup)
    assert tuple(np.flatnonzero(obs_s).tolist()) == pb.observable_flips(sup)

    # Mid-weight error (weight 500 on 10_000 mechanisms) matches support-based syndrome.
    rng = np.random.default_rng(321)
    big_dets = [rng.choice(120, size=3, replace=False).tolist() for _ in range(10_000)]
    big_obs = [[0] if j % 7 == 0 else [] for j in range(10_000)]
    pb_big = DEMProblem(big_dets, big_obs, 120, 1)
    mid_sup = rng.choice(10_000, size=500, replace=False).tolist()
    e_mid = np.zeros(10_000, dtype=np.uint8)
    e_mid[mid_sup] = 1
    syn_m, obs_m = pb_big.eval_error(e_mid)
    assert tuple(np.flatnonzero(syn_m).tolist()) == pb_big.syndrome(mid_sup)
    assert tuple(np.flatnonzero(obs_m).tolist()) == pb_big.observable_flips(mid_sup)

    # MOD-1 regression: out-of-bounds CSR passed to DEMProblem.from_matrices raises ValueError.
    bad_h = sp.csr_matrix(
        (np.array([1], dtype=np.uint8), np.array([100], dtype=np.int32), np.array([0, 1, 1])),
        shape=(2, 3),
    )
    bad_h.has_canonical_format = True
    bad_h.has_sorted_indices = True
    with pytest.raises(ValueError):
        DEMProblem.from_matrices(bad_h, sp.csr_matrix((1, 3), dtype=np.uint8))
