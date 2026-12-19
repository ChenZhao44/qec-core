from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from qec_core import CSSCode, CyclicParityCheck, SparseParityCheck, _core


class _SubSparse(SparseParityCheck):
    meta: dict[str, list[int]]

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.tag = "init-ran"


class _TypedSparse(SparseParityCheck):
    def __init__(
        self,
        num_checks: int,
        num_variables: int,
        indptr: object,
        indices: object,
        data_bits: object = None,
    ) -> None:
        super().__init__(num_checks, num_variables, indptr, indices, data_bits)
        self.tag = "typed-init"


class _SubCyclic(CyclicParityCheck):
    meta: dict[str, list[int]]

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.tag = "cyclic-init-ran"


class _TypedCyclic(CyclicParityCheck):
    def __init__(self, blocks: object, lift: int) -> None:
        super().__init__(blocks, lift)
        self.tag = "typed-cyclic"


def _steane_h() -> np.ndarray:
    return np.array(
        [
            [1, 0, 0, 1, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 1],
            [0, 0, 1, 0, 1, 1, 1],
        ],
        dtype=np.uint8,
    )


def test_sparse_parity_check_constructors_and_queries() -> None:
    h = _steane_h()
    g = SparseParityCheck.from_matrix(h)
    assert g.shape == (3, 7)
    assert g.num_checks == 3
    assert g.num_variables == 7
    assert g.num_edges == 12
    assert g.max_check_degree == 4
    assert g.max_variable_degree == 3
    assert g.check_neighbors(0) == [0, 3, 4, 6]
    assert g.variable_neighbors(6) == [0, 1, 2]
    assert g.check_degrees() == [4, 4, 4]
    assert g.variable_degrees() == [1, 1, 1, 2, 2, 2, 3]
    assert g.degree_distribution() == ({4: 3}, {1: 3, 2: 3, 3: 1})
    assert g.connected_components() == [([0, 1, 2], [0, 1, 2, 3, 4, 5, 6])]
    # Pairs of checks each share 2 variables -> 3 pairs * C(2,2) = 3 four-cycles.
    assert g.count_four_cycles() == 3
    assert g.girth() == 4
    assert g.girth(max_girth=4) == 4
    assert g.girth(max_girth=3) is None

    # Matrix exports & offset arrays.
    assert isinstance(g.check_offsets, np.ndarray)
    assert isinstance(g.variable_offsets, np.ndarray)
    assert np.array_equal(g.to_scipy().toarray(), h)
    assert np.array_equal(g.to_scipy_csr().toarray(), h)
    assert np.array_equal(g.to_scipy_csc().toarray(), h)
    assert np.array_equal(g.to_dense(), h)
    assert len(g.edge_list) == 12

    # CSR, CSC, and check_to_vars agree with from_matrix and compare equal.
    csr = sp.csr_matrix(h)
    csc = sp.csc_matrix(h)
    g_csr = SparseParityCheck.from_csr(3, 7, csr.indptr, csr.indices)
    g_csc = SparseParityCheck.from_csc(3, 7, csc.indptr, csc.indices)
    g_rows = SparseParityCheck.from_check_to_vars(7, [[0, 3, 4, 6], [1, 3, 5, 6], [2, 4, 5, 6]])
    assert g_csr == g
    assert g_csc == g
    assert g_rows == g
    assert g != SparseParityCheck.from_check_to_vars(7, [])

    # Exact integral float data_bits accepted (parity with from_matrix).
    g_f = SparseParityCheck.from_csr(1, 2, [0, 2], [0, 1], [1.0, 2.0])
    assert np.array_equal(g_f.to_dense(), np.array([[1, 0]], dtype=np.uint8))

    # Induced subgraph drops variable 6 -> remaining checks share only 1 variable each -> 6-cycle!
    sub = g.induced_subgraph([0, 1, 2], [3, 4, 5])
    assert isinstance(sub, SparseParityCheck)
    assert sub.shape == (3, 3)
    assert sub.count_four_cycles() == 0
    assert sub.girth() == 6
    assert sub.girth(max_girth=4) is None
    assert sub.girth(max_girth=6) == 6

    # Empty shapes export cleanly in CSR, CSC, and dense.
    for shape in [(0, 0), (0, 4), (4, 0)]:
        empty = SparseParityCheck.from_matrix(np.zeros(shape, dtype=np.uint8))
        assert empty.to_scipy_csr().shape == shape
        assert empty.to_scipy_csc().shape == shape
        assert empty.to_dense().shape == shape


def test_cyclic_parity_check_round_trip_and_queries() -> None:
    blocks = [
        [[0, 2], [-1], [3, 3]],
        [[], [1, 4, 4], [2, 5]],
    ]
    cyc = CyclicParityCheck(blocks, 7)
    assert cyc.lift == 7
    assert cyc.shape == (14, 21)
    assert cyc.num_base_edges == 6
    assert cyc.num_edges == 42
    assert cyc.blocks == [[[0, 2], [6], []], [[], [1], [2, 5]]]

    mat = cyc.to_scipy()
    assert mat.shape == (14, 21)
    assert np.array_equal(cyc.to_scipy_csr().toarray(), mat.toarray())
    assert np.array_equal(cyc.to_scipy_csc().toarray(), mat.toarray())
    assert np.array_equal(cyc.to_dense(), mat.toarray())
    rebuilt = CyclicParityCheck.from_matrix(mat, lift=np.int64(7))
    assert rebuilt == cyc
    assert rebuilt.blocks == cyc.blocks
    assert len(cyc.edge_list) == 42

    sp_graph = cyc.to_sparse()
    assert isinstance(sp_graph, SparseParityCheck)
    assert np.array_equal(cyc.check_offsets, sp_graph.check_offsets)
    assert np.array_equal(cyc.variable_offsets, sp_graph.variable_offsets)
    assert cyc.edge_list == sp_graph.edge_list
    assert cyc.check_degrees() == sp_graph.check_degrees()
    assert cyc.variable_degrees() == sp_graph.variable_degrees()
    assert cyc.degree_distribution() == sp_graph.degree_distribution()
    assert cyc.connected_components() == sp_graph.connected_components()
    assert cyc.count_four_cycles() == sp_graph.count_four_cycles()
    assert cyc.girth() == sp_graph.girth()

    for c in range(cyc.num_checks):
        assert cyc.check_neighbors(c) == sp_graph.check_neighbors(c)
    for v in range(cyc.num_variables):
        assert cyc.variable_neighbors(v) == sp_graph.variable_neighbors(v)

    sub = cyc.induced_subgraph([0, 1, 7], [0, 2, 6, 8])
    assert isinstance(sub, SparseParityCheck)
    assert sub.shape == (3, 4)

    # Non-circulant matrix rejected.
    bad = mat.toarray()
    bad[1, 0] ^= 1
    with pytest.raises(ValueError, match="not block circulant"):
        CyclicParityCheck.from_matrix(bad, lift=7)


def test_cyclic_from_css_code() -> None:
    # Simple [[10, 2]] repetition-like circulant CSS pair (orthogonal over GF(2)).
    hx_cyc = CyclicParityCheck([[[0, 1], [0, 1]]], 5)
    hz_cyc = CyclicParityCheck([[[0, 4], [0, 4]]], 5)
    code = CSSCode(hx_cyc.to_scipy(), hz_cyc.to_scipy(), name="toy_qc")
    assert CyclicParityCheck.from_css_code(code, basis="x", lift=5) == hx_cyc
    assert CyclicParityCheck.from_css_code(code, basis="z", lift=5) == hz_cyc


def test_subclass_preservation_equality_pickle_and_deepcopy() -> None:
    h = _steane_h()
    csr = sp.csr_matrix(h)
    csc = sp.csc_matrix(h)

    s1 = _SubSparse.from_matrix(h)
    s2 = _SubSparse.from_csr(3, 7, csr.indptr, csr.indices)
    s3 = _SubSparse.from_csc(3, 7, csc.indptr, csc.indices)
    s4 = _SubSparse.from_check_to_vars(7, [[0, 3, 4, 6], [1, 3, 5, 6], [2, 4, 5, 6]])
    sub = s1.induced_subgraph([0, 1], [0, 3, 4])
    for obj in (s1, s2, s3, s4, sub):
        assert type(obj) is _SubSparse
        assert obj.tag == "init-ran"
    assert s1 == s2 == s3 == s4

    # Subclass with explicit public constructor signature works across all factories.
    t1 = _TypedSparse.from_matrix(h)
    t2 = _TypedSparse.from_csr(3, 7, csr.indptr, csr.indices)
    t3 = _TypedSparse.from_csc(3, 7, csc.indptr, csc.indices)
    t4 = _TypedSparse.from_check_to_vars(7, [[0, 3, 4, 6], [1, 3, 5, 6], [2, 4, 5, 6]])
    tsub = t1.induced_subgraph([0, 1], [0, 3, 4])
    for obj in (t1, t2, t3, t4, tsub):
        assert type(obj) is _TypedSparse
        assert obj.tag == "typed-init"
    assert pickle.loads(pickle.dumps(t1)).tag == "typed-init"

    tc = _TypedCyclic.from_matrix(CyclicParityCheck([[[0, 1]]], 5).to_scipy(), lift=5)
    assert type(tc) is _TypedCyclic
    assert tc.tag == "typed-cyclic"
    assert pickle.loads(pickle.dumps(tc)).tag == "typed-cyclic"

    # Raw _core classes report qec_core._core module and pickle cleanly.
    assert _core.SparseParityCheck.__module__ == "qec_core._core"
    assert _core.CyclicParityCheck.__module__ == "qec_core._core"
    raw_sp = _core.SparseParityCheck(3, 7, csr.indptr, csr.indices)
    assert pickle.loads(pickle.dumps(raw_sp)) == raw_sp
    raw_cyc = _core.CyclicParityCheck([[[0, 1]]], 5)
    assert pickle.loads(pickle.dumps(raw_cyc)) == raw_cyc

    # Pickle and deepcopy preserve type, value, and instance __dict__.
    s1.meta = {"nested": [1, 2]}
    s_unpickled = pickle.loads(pickle.dumps(s1))
    s_copied = copy.deepcopy(s1)
    assert type(s_unpickled) is _SubSparse
    assert s_unpickled == s1
    assert s_unpickled.meta == {"nested": [1, 2]}
    assert type(s_copied) is _SubSparse
    assert s_copied == s1
    assert s_copied.meta == {"nested": [1, 2]}
    s_copied.meta["nested"].append(3)
    assert s1.meta == {"nested": [1, 2]}

    c1 = _SubCyclic.from_matrix(CyclicParityCheck([[[0, 1]]], 5).to_scipy(), lift=5)
    assert type(c1) is _SubCyclic
    assert c1.tag == "cyclic-init-ran"
    c1.meta = {"nested": [10]}
    c_unpickled = pickle.loads(pickle.dumps(c1))
    c_copied = copy.deepcopy(c1)
    assert type(c_unpickled) is _SubCyclic
    assert c_unpickled == c1
    assert c_unpickled.meta == {"nested": [10]}
    assert type(c_copied) is _SubCyclic
    assert c_copied == c1
    assert c_copied.meta == {"nested": [10]}
    c_copied.meta["nested"].append(20)
    assert c1.meta == {"nested": [10]}
    assert c1 != s1

    # Both classes are unhashable when equality is value-based.
    with pytest.raises(TypeError):
        hash(s1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        hash(c1)  # type: ignore[arg-type]


def test_strict_validation_rejects_floats_strings_bools_negatives_and_huge_dims() -> None:
    g = SparseParityCheck.from_matrix(_steane_h())
    cyc = CyclicParityCheck([[[0, 1]]], 5)

    # B1: no silent float truncation or string coercion in indices or data_bits.
    with pytest.raises(TypeError):
        SparseParityCheck.from_csr(1, 2, [0, 1], [1.9])
    with pytest.raises(TypeError):
        SparseParityCheck.from_csr(1, 2, [0, 1], ["1"])
    with pytest.raises(TypeError):
        SparseParityCheck.from_csc(1, 2, [0, 1, 1], [0.5])
    with pytest.raises(ValueError):
        SparseParityCheck.from_csr(1, 2, [0, 2], [0, 1], [0.5, 1])
    with pytest.raises(ValueError):
        SparseParityCheck.from_csc(1, 2, [0, 1, 2], [0, 0], [0.5, 1])
    with pytest.raises(TypeError):
        g.induced_subgraph([1.7], [0])
    with pytest.raises(TypeError):
        cyc.induced_subgraph([0], ["1"])

    # N5: reject bool as index, lift, or circulant shift.
    with pytest.raises(TypeError):
        g.check_neighbors(True)
    with pytest.raises(TypeError):
        CyclicParityCheck([[[True]]], 3)
    with pytest.raises(TypeError):
        CyclicParityCheck.from_matrix(cyc.to_scipy(), lift=True)
    with pytest.raises(TypeError):
        CyclicParityCheck([[[0]]], True)

    # N3: negative indices raise IndexError (not OverflowError); negative shape/lift raises ValueError.
    for fn in (
        lambda: g.check_neighbors(-1),
        lambda: g.variable_neighbors(-1),
        lambda: g.induced_subgraph([-1], [0]),
        lambda: g.induced_subgraph([0], [-1]),
        lambda: SparseParityCheck.from_csr(1, 2, [0, 1], [-1]),
        lambda: SparseParityCheck.from_check_to_vars(3, [[-1]]),
        lambda: cyc.check_neighbors(-1),
        lambda: cyc.variable_neighbors(-1),
    ):
        with pytest.raises(IndexError):
            fn()

    with pytest.raises(ValueError):
        SparseParityCheck.from_csr(-1, 2, [0], [])
    with pytest.raises(ValueError):
        SparseParityCheck.from_csr(1, 2, [-1, 0], [])
    with pytest.raises(ValueError):
        g.girth(max_girth=-1)

    # B1 regression: acyclic forest with max_girth=2**64-1 must return None.
    tree = SparseParityCheck.from_check_to_vars(5, [[0, 1, 2], [2, 3], [3, 4]])
    assert tree.girth() is None
    assert tree.girth(max_girth=2**64 - 1) is None
    assert tree.girth(max_girth=int(np.iinfo(np.uint64).max)) is None
    assert tree.girth(max_girth=2**64 - 2) is None

    # Out-of-range shifts map to ValueError (not OverflowError).
    with pytest.raises(ValueError, match="i64 range"):
        CyclicParityCheck([[[2**63]]], 3)
    with pytest.raises(ValueError, match="i64 range"):
        CyclicParityCheck([[[-(2**64)]]], 3)

    # Out-of-range positive indices & invalid cyclic inputs.
    with pytest.raises(IndexError):
        g.check_neighbors(3)
    with pytest.raises(IndexError):
        g.variable_neighbors(7)
    with pytest.raises(IndexError):
        g.induced_subgraph([0, 0], [0, 1])
    with pytest.raises(ValueError):
        CyclicParityCheck([[[0]]], 0)
    with pytest.raises(ValueError):
        CyclicParityCheck([], 5)
    with pytest.raises(ValueError):
        CyclicParityCheck.from_matrix(_steane_h(), lift=3)

    # N1 + N2: huge dimensions and usize::MAX raise MemoryError/ValueError cleanly (no SIGABRT).
    with pytest.raises(ValueError):
        SparseParityCheck(2**64 - 1, 1, [0], [])
    with pytest.raises(MemoryError):
        SparseParityCheck.from_matrix(sp.csr_matrix((1, 2**44)))
    with pytest.raises(MemoryError):
        SparseParityCheck.from_check_to_vars(2**44, [])
    with pytest.raises(MemoryError):
        SparseParityCheck.from_csc(2**44, 0, [0], [])
    with pytest.raises(MemoryError):
        CyclicParityCheck([[[0]]], 2**44)
