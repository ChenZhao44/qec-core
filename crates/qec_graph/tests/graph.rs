use std::collections::BTreeMap;

use qec_graph::{
    check_degrees, connected_components, count_four_cycles, degree_distribution, girth,
    girth_bounded, induced_subgraph, variable_degrees, CyclicParityCheck, GraphError,
    SparseParityCheck, TannerGraph,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next_u64() % den < num
    }
}

/// Brute-force 4-cycle count over all check/variable pairs.
fn naive_four_cycles(g: &SparseParityCheck) -> u128 {
    let m = g.num_checks();
    let mut total = 0u128;
    for c1 in 0..m {
        let n1 = g.check_neighbors(c1);
        for c2 in (c1 + 1)..m {
            let n2 = g.check_neighbors(c2);
            let shared = n1.iter().filter(|v| n2.binary_search(v).is_ok()).count() as u128;
            total += shared * (shared.saturating_sub(1)) / 2;
        }
    }
    total
}

/// Brute-force girth via DFS from every node on tiny graphs.
fn naive_girth(g: &SparseParityCheck) -> Option<usize> {
    let m = g.num_checks();
    let n = g.num_variables();
    let total = m + n;
    let mut adj = vec![Vec::new(); total];
    for c in 0..m {
        for &v in g.check_neighbors(c) {
            adj[c].push(m + v);
            adj[m + v].push(c);
        }
    }
    let mut best = usize::MAX;
    for start in 0..total {
        // BFS from every single vertex (independent oracle).
        let mut dist = vec![usize::MAX; total];
        let mut par = vec![usize::MAX; total];
        let mut q = std::collections::VecDeque::new();
        dist[start] = 0;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            for &w in &adj[u] {
                if dist[w] == usize::MAX {
                    dist[w] = dist[u] + 1;
                    par[w] = u;
                    q.push_back(w);
                } else if par[u] != w && par[w] != u {
                    best = best.min(dist[u] + dist[w] + 1);
                }
            }
        }
    }
    (best != usize::MAX).then_some(best)
}

#[test]
fn sparse_constructors_agree_and_cancel_duplicates() {
    let dense = vec![vec![1u8, 1, 0, 0], vec![0, 1, 1, 0], vec![0, 0, 1, 1]];
    let from_dense = SparseParityCheck::from_dense_binary(&dense).unwrap();
    let from_csr =
        SparseParityCheck::from_csr_binary(3, 4, &[0, 2, 4, 6], &[0, 1, 1, 2, 2, 3], None).unwrap();
    let from_csc =
        SparseParityCheck::from_csc_binary(3, 4, &[0, 1, 3, 5, 6], &[0, 0, 1, 1, 2, 2], None)
            .unwrap();
    // Duplicate entries in check 0 cancel mod 2 (var 3 appears twice -> cancelled).
    let from_dups =
        SparseParityCheck::from_check_to_vars(4, vec![vec![1, 3, 0, 3], vec![2, 1], vec![3, 2]])
            .unwrap();
    assert_eq!(from_dense, from_csr);
    assert_eq!(from_dense, from_csc);
    assert_eq!(from_dense, from_dups);

    // Bidirectional CSR<->CSC edge mapping consistency.
    for v in 0..from_dense.num_variables() {
        for edge in from_dense.variable_offsets()[v]..from_dense.variable_offsets()[v + 1] {
            let c = from_dense.variable_check(v, edge);
            let ce = from_dense.variable_check_edge(v, edge);
            assert_eq!(from_dense.check_variable(c, ce), v);
        }
    }
    assert_eq!(from_dense.to_binary_matrix().unwrap().to_dense(), dense);
}

#[test]
fn cyclic_parity_check_matches_expanded_sparse_everywhere() {
    // 2x3 base matrix with lift 7, including negative shifts, duplicate cancellation,
    // multi-shift block, and zero block.
    let base = vec![
        vec![vec![0, 2], vec![-1], vec![3, 3]],
        vec![vec![], vec![1, 4, 4], vec![2, 5]],
    ];
    let cyc = CyclicParityCheck::new(base, 7).unwrap();
    assert_eq!(cyc.lift(), 7);
    assert_eq!(cyc.num_checks(), 14);
    assert_eq!(cyc.num_variables(), 21);
    assert_eq!(cyc.num_base_rows(), 2);
    assert_eq!(cyc.num_base_columns(), 3);
    assert_eq!(cyc.num_base_edges(), 6);
    assert!(cyc.monomial_rows().is_none());

    let sparse = cyc.to_sparse().unwrap();
    assert_eq!(cyc.num_edges(), sparse.num_edges());
    assert_eq!(cyc.check_offsets(), sparse.check_offsets());
    assert_eq!(cyc.variable_offsets(), sparse.variable_offsets());
    for c in 0..cyc.num_checks() {
        let cv: Vec<_> = cyc.check_variables(c).collect();
        assert_eq!(cv, sparse.check_neighbors(c));
    }
    let mut scratch = Vec::new();
    for v in 0..cyc.num_variables() {
        let vc: Vec<_> = cyc.variable_checks_iter(v).collect();
        assert_eq!(vc, sparse.variable_neighbors(v));
        assert_eq!(
            cyc.variable_edges(v, &mut scratch),
            sparse.variable_edges(v, &mut Vec::new())
        );
    }

    // Also test monomial fast path in visit_variable_edges.
    let mono =
        CyclicParityCheck::new(vec![vec![vec![0], vec![2]], vec![vec![3], vec![1]]], 5).unwrap();
    assert!(mono.monomial_rows().is_some());
    let mono_sparse = mono.to_sparse().unwrap();
    let mut visited_cyc = Vec::new();
    mono.visit_variable_edges(|v, edges| visited_cyc.push((v, edges.to_vec())));
    let mut visited_sp = Vec::new();
    mono_sparse.visit_variable_edges(|v, edges| visited_sp.push((v, edges.to_vec())));
    assert_eq!(visited_cyc, visited_sp);

    // Queries match identically between CyclicParityCheck and SparseParityCheck.
    assert_eq!(check_degrees(&cyc), check_degrees(&sparse));
    assert_eq!(variable_degrees(&cyc), variable_degrees(&sparse));
    assert_eq!(degree_distribution(&cyc), degree_distribution(&sparse));
    assert_eq!(connected_components(&cyc), connected_components(&sparse));
    assert_eq!(count_four_cycles(&cyc), count_four_cycles(&sparse));
    assert_eq!(girth(&cyc), girth(&sparse));
}

#[test]
fn components_subgraph_degrees_and_cycles() {
    // Component 0: 6-cycle (3 checks, 3 vars, girth 6, 0 four-cycles).
    // Component 1: isolated check 3.
    // Component 2: isolated variable 3.
    let g =
        SparseParityCheck::from_check_to_vars(4, vec![vec![0, 1], vec![1, 2], vec![0, 2], vec![]])
            .unwrap();
    assert_eq!(check_degrees(&g), vec![2, 2, 2, 0]);
    assert_eq!(variable_degrees(&g), vec![2, 2, 2, 0]);
    let (ch, vh) = degree_distribution(&g);
    assert_eq!(ch, BTreeMap::from([(0, 1), (2, 3)]));
    assert_eq!(vh, BTreeMap::from([(0, 1), (2, 3)]));
    assert_eq!(
        connected_components(&g),
        vec![
            (vec![0, 1, 2], vec![0, 1, 2]),
            (vec![3], vec![]),
            (vec![], vec![3]),
        ]
    );
    assert_eq!(count_four_cycles(&g), 0);
    assert_eq!(girth(&g), Some(6));

    // Subgraph dropping check 2 breaks the 6-cycle -> forest (girth None).
    let sub = induced_subgraph(&g, &[0, 1], &[0, 1, 2]).unwrap();
    assert_eq!(sub.num_checks(), 2);
    assert_eq!(sub.num_variables(), 3);
    assert_eq!(girth(&sub), None);

    // K_{2,3} has C(3,2) = 3 four-cycles and girth 4.
    let k23 = SparseParityCheck::from_check_to_vars(3, vec![vec![0, 1, 2], vec![0, 1, 2]]).unwrap();
    assert_eq!(count_four_cycles(&k23), 3);
    assert_eq!(girth(&k23), Some(4));

    // Empty graphs.
    let empty = SparseParityCheck::from_check_to_vars(0, vec![]).unwrap();
    assert!(connected_components(&empty).is_empty());
    assert_eq!(count_four_cycles(&empty), 0);
    assert_eq!(girth(&empty), None);
}

#[test]
fn random_graphs_match_naive_oracles_for_four_cycles_and_girth() {
    let mut rng = Rng::new(2026);
    for &(m, n) in &[(4, 6), (6, 4), (8, 10), (10, 8), (12, 12)] {
        for _ in 0..25 {
            let dense: Vec<Vec<u8>> = (0..m)
                .map(|_| (0..n).map(|_| u8::from(rng.chance(1, 4))).collect())
                .collect();
            let g = SparseParityCheck::from_dense_binary(&dense).unwrap();
            assert_eq!(count_four_cycles(&g), naive_four_cycles(&g));
            assert_eq!(girth(&g), naive_girth(&g));
        }
    }
}

#[test]
fn error_validation() {
    assert!(matches!(
        CyclicParityCheck::new(vec![vec![vec![0]]], 0),
        Err(GraphError::Value(_))
    ));
    assert!(matches!(
        CyclicParityCheck::new(vec![], 3),
        Err(GraphError::Shape(_))
    ));
    let g = SparseParityCheck::from_check_to_vars(3, vec![vec![0, 1]]).unwrap();
    assert!(matches!(
        induced_subgraph(&g, &[0, 0], &[0, 1]),
        Err(GraphError::Index(_))
    ));
    assert!(matches!(
        induced_subgraph(&g, &[1], &[0, 1]),
        Err(GraphError::Index(_))
    ));
    assert!(matches!(
        induced_subgraph(&g, &[0], &[0, 3]),
        Err(GraphError::Index(_))
    ));
    // Overflow checks (usize::MAX + 1 must return Shape, not wrap or panic).
    assert!(matches!(
        SparseParityCheck::from_csr_binary(usize::MAX, 1, &[0], &[], None),
        Err(GraphError::Shape(_))
    ));
    assert!(matches!(
        SparseParityCheck::from_csc_binary(1, usize::MAX, &[0], &[], None),
        Err(GraphError::Shape(_))
    ));
    // Huge allocation fails gracefully with GraphError::Memory instead of aborting.
    let huge = 1usize << 44;
    assert!(matches!(
        SparseParityCheck::from_check_to_vars(huge, Vec::new()),
        Err(GraphError::Memory(_))
    ));
    assert!(matches!(
        SparseParityCheck::from_csc_binary(huge, 0, &[0], &[], None),
        Err(GraphError::Memory(_))
    ));
    assert!(matches!(
        CyclicParityCheck::new(vec![vec![vec![0]]], huge),
        Err(GraphError::Memory(_))
    ));
}

#[test]
fn skewed_four_cycles_uses_linear_side_and_bounded_girth_works() {
    let n = 20_000usize;
    let wide =
        SparseParityCheck::from_check_to_vars(n, vec![(0..n).collect(), (0..n).collect()]).unwrap();
    let tall = SparseParityCheck::from_check_to_vars(2, vec![vec![0, 1]; n]).unwrap();
    let expected = (n as u128) * ((n - 1) as u128) / 2;
    assert_eq!(count_four_cycles(&wide), expected);
    assert_eq!(count_four_cycles(&tall), expected);

    // 8-cycle: girth_bounded returns None for limit < 8, Some(8) for limit >= 8.
    let c8 = CyclicParityCheck::new(vec![vec![vec![0, 1]]], 4).unwrap();
    assert_eq!(girth(&c8), Some(8));
    assert_eq!(girth_bounded(&c8, Some(3)), None);
    assert_eq!(girth_bounded(&c8, Some(4)), None);
    assert_eq!(girth_bounded(&c8, Some(6)), None);
    assert_eq!(girth_bounded(&c8, Some(7)), None);
    assert_eq!(girth_bounded(&c8, Some(8)), Some(8));
    assert_eq!(girth_bounded(&c8, Some(10)), Some(8));
    assert_eq!(girth_bounded(&c8, Some(usize::MAX)), Some(8));

    // Acyclic forest with >= 4 edges: girth_bounded(..., Some(usize::MAX)) must still return None.
    let forest =
        SparseParityCheck::from_check_to_vars(5, vec![vec![0, 1, 2], vec![2, 3], vec![3, 4]])
            .unwrap();
    assert_eq!(girth(&forest), None);
    assert_eq!(girth_bounded(&forest, Some(usize::MAX)), None);
    assert_eq!(girth_bounded(&forest, Some(usize::MAX - 1)), None);
}

#[test]
fn cyclic_symmetry_queries_match_expanded_sparse_across_orientations_and_lifts() {
    let mut rng = Rng::new(4242);
    // Cover lift=1, even/odd lifts, wide/tall/square bases, monomial + multi-shift,
    // and disconnected orbits (e.g. even lift with even-only shifts).
    let cases = [
        (1usize, 1usize, 2usize, true),
        (1, 2, 2, true),
        (2, 1, 2, true),
        (2, 3, 1, true),
        (3, 2, 1, true),
        (2, 4, 5, false),
        (4, 2, 5, false),
        (2, 4, 8, true),
        (4, 2, 8, true),
        (3, 3, 6, true),
        (3, 5, 7, false),
        (5, 3, 7, true),
    ];
    for &(br, bc, lift, multi) in &cases {
        for trial in 0..8 {
            let mut blocks = vec![vec![Vec::new(); bc]; br];
            for row in &mut blocks {
                for cell in row.iter_mut() {
                    let count = if multi {
                        (rng.next_u64() % 3) as usize
                    } else {
                        usize::from(rng.chance(1, 2))
                    };
                    for _ in 0..count {
                        let mut s = (rng.next_u64() as usize) % lift;
                        // Force disconnected components on even trials with even lift.
                        if trial % 2 == 0 && lift % 2 == 0 {
                            s &= !1;
                        }
                        cell.push(s as i64);
                    }
                }
            }
            let cyc = CyclicParityCheck::new(blocks, lift).unwrap();
            let sp = cyc.to_sparse().unwrap();
            assert_eq!(sp.to_sparse().unwrap(), sp);

            // Check iterator overrides match expanded sparse neighbors.
            for c in 0..cyc.num_checks() {
                let got: Vec<usize> = cyc.check_variables(c).collect();
                assert_eq!(got, sp.check_neighbors(c));
            }
            for v in 0..cyc.num_variables() {
                let got: Vec<usize> = cyc.variable_checks_iter(v).collect();
                assert_eq!(got, sp.variable_neighbors(v));
            }

            assert_eq!(degree_distribution(&cyc), degree_distribution(&sp));
            assert_eq!(count_four_cycles(&cyc), count_four_cycles(&sp));
            assert_eq!(girth(&cyc), girth(&sp));
            for lim in [3usize, 4, 5, 6, 7, 8, 10] {
                assert_eq!(
                    girth_bounded(&cyc, Some(lim)),
                    girth_bounded(&sp, Some(lim)),
                    "br={br}, bc={bc}, lift={lift}, lim={lim}"
                );
            }
        }
    }

    // Exercise generic TannerGraph fallback paths (neither as_cyclic nor as_sparse).
    #[derive(Debug, Clone)]
    struct GenericWrapper(SparseParityCheck);
    impl TannerGraph for GenericWrapper {
        fn num_checks(&self) -> usize {
            self.0.num_checks()
        }
        fn num_variables(&self) -> usize {
            self.0.num_variables()
        }
        fn num_edges(&self) -> usize {
            self.0.num_edges()
        }
        fn max_check_degree(&self) -> usize {
            self.0.max_check_degree()
        }
        fn check_offsets(&self) -> &[usize] {
            self.0.check_offsets()
        }
        fn variable_offsets(&self) -> &[usize] {
            self.0.variable_offsets()
        }
        fn check_variable(&self, check: usize, edge: usize) -> usize {
            self.0.check_variable(check, edge)
        }
        fn variable_check(&self, variable: usize, edge: usize) -> usize {
            self.0.variable_check(variable, edge)
        }
        fn variable_check_edge(&self, variable: usize, edge: usize) -> usize {
            self.0.variable_check_edge(variable, edge)
        }
    }

    let base =
        SparseParityCheck::from_check_to_vars(4, vec![vec![0, 1, 2], vec![0, 1, 3], vec![2, 3]])
            .unwrap();
    let wrapped = GenericWrapper(base.clone());
    assert_eq!(wrapped.to_sparse().unwrap(), base);
    assert_eq!(degree_distribution(&wrapped), degree_distribution(&base));
    assert_eq!(count_four_cycles(&wrapped), count_four_cycles(&base));
    assert_eq!(girth(&wrapped), girth(&base));
}
