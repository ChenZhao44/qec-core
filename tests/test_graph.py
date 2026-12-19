from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from qec_core import CSSCode, CyclicParityCheck, SparseParityCheck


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
    assert np.array_equal(g.to_scipy().toarray(), h)

    # CSR, CSC, and check_to_vars agree with from_matrix.
    csr = sp.csr_matrix(h)
    csc = sp.csc_matrix(h)
    g_csr = SparseParityCheck.from_csr(3, 7, csr.indptr, csr.indices)
    g_csc = SparseParityCheck.from_csc(3, 7, csc.indptr, csc.indices)
    g_rows = SparseParityCheck.from_check_to_vars(7, [[0, 3, 4, 6], [1, 3, 5, 6], [2, 4, 5, 6]])
    assert np.array_equal(g_csr.to_scipy().toarray(), h)
    assert np.array_equal(g_csc.to_scipy().toarray(), h)
    assert np.array_equal(g_rows.to_scipy().toarray(), h)

    # Induced subgraph drops variable 6 -> remaining checks share only 1 variable each -> 6-cycle!
    sub = g.induced_subgraph([0, 1, 2], [3, 4, 5])
    assert isinstance(sub, SparseParityCheck)
    assert sub.shape == (3, 3)
    assert sub.count_four_cycles() == 0
    assert sub.girth() == 6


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
    rebuilt = CyclicParityCheck.from_matrix(mat, lift=7)
    assert rebuilt.blocks == cyc.blocks
    assert len(cyc.edge_list) == 42

    sp_graph = cyc.to_sparse()
    assert isinstance(sp_graph, SparseParityCheck)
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
    assert CyclicParityCheck.from_css_code(code, basis="x", lift=5).blocks == hx_cyc.blocks
    assert CyclicParityCheck.from_css_code(code, basis="z", lift=5).blocks == hz_cyc.blocks


def test_graph_error_paths() -> None:
    g = SparseParityCheck.from_matrix(_steane_h())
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
