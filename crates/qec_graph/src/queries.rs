//! Structural queries on any [`TannerGraph`]: degree profiles, connected
//! components, induced subgraphs, 4-cycle counting, and exact bipartite girth.

use std::collections::{BTreeMap, VecDeque};

use crate::{GraphError, SparseParityCheck, TannerGraph};

/// Check node degrees in check order `0..num_checks`.
pub fn check_degrees(graph: &impl TannerGraph) -> Vec<usize> {
    graph
        .check_offsets()
        .windows(2)
        .map(|w| w[1] - w[0])
        .collect()
}

/// Variable node degrees in variable order `0..num_variables`.
pub fn variable_degrees(graph: &impl TannerGraph) -> Vec<usize> {
    graph
        .variable_offsets()
        .windows(2)
        .map(|w| w[1] - w[0])
        .collect()
}

/// Degree histograms `(check_degree_counts, variable_degree_counts)`.
pub fn degree_distribution(
    graph: &impl TannerGraph,
) -> (BTreeMap<usize, usize>, BTreeMap<usize, usize>) {
    let mut check_hist = BTreeMap::new();
    for deg in check_degrees(graph) {
        *check_hist.entry(deg).or_insert(0) += 1;
    }
    let mut var_hist = BTreeMap::new();
    for deg in variable_degrees(graph) {
        *var_hist.entry(deg).or_insert(0) += 1;
    }
    (check_hist, var_hist)
}

/// Bipartite connected components as `(checks, variables)` pairs.
///
/// Within each component, `checks` and `variables` are sorted ascending.
/// Isolated checks (`(vec![c], vec![])`) and isolated variables
/// (`(vec![], vec![v])`) appear as singleton components. Components are
/// ordered deterministically by their smallest check index (with isolated
/// variable components following, sorted by variable index).
pub fn connected_components(graph: &impl TannerGraph) -> Vec<(Vec<usize>, Vec<usize>)> {
    let m = graph.num_checks();
    let n = graph.num_variables();
    let mut seen_c = vec![false; m];
    let mut seen_v = vec![false; n];
    let mut queue: VecDeque<(bool, usize)> = VecDeque::new();
    let mut components = Vec::new();

    for start_c in 0..m {
        if seen_c[start_c] {
            continue;
        }
        seen_c[start_c] = true;
        queue.push_back((true, start_c));
        let mut checks = Vec::new();
        let mut vars = Vec::new();
        while let Some((is_check, node)) = queue.pop_front() {
            if is_check {
                checks.push(node);
                for v in graph.check_variables(node) {
                    if !seen_v[v] {
                        seen_v[v] = true;
                        queue.push_back((false, v));
                    }
                }
            } else {
                vars.push(node);
                for c in graph.variable_checks_iter(node) {
                    if !seen_c[c] {
                        seen_c[c] = true;
                        queue.push_back((true, c));
                    }
                }
            }
        }
        checks.sort_unstable();
        vars.sort_unstable();
        components.push((checks, vars));
    }

    for (v, &seen) in seen_v.iter().enumerate() {
        if !seen {
            components.push((Vec::new(), vec![v]));
        }
    }

    components
}

/// Induced bipartite subgraph on the selected `checks` and `variables`.
///
/// Check `checks[i]` becomes check `i`, and variable `variables[j]` becomes
/// variable `j` in the returned [`SparseParityCheck`]. Rejects out-of-range or
/// duplicate check/variable indices with [`GraphError::Index`].
pub fn induced_subgraph(
    graph: &impl TannerGraph,
    checks: &[usize],
    variables: &[usize],
) -> Result<SparseParityCheck, GraphError> {
    let m = graph.num_checks();
    let n = graph.num_variables();
    let mut check_seen = vec![false; m];
    for &c in checks {
        if c >= m {
            return Err(GraphError::Index(format!(
                "check index {c} out of range for {m} checks"
            )));
        }
        if check_seen[c] {
            return Err(GraphError::Index(format!("duplicate check index {c}")));
        }
        check_seen[c] = true;
    }
    let mut var_map = vec![usize::MAX; n];
    for (new_v, &v) in variables.iter().enumerate() {
        if v >= n {
            return Err(GraphError::Index(format!(
                "variable index {v} out of range for {n} variables"
            )));
        }
        if var_map[v] != usize::MAX {
            return Err(GraphError::Index(format!("duplicate variable index {v}")));
        }
        var_map[v] = new_v;
    }

    let mut check_to_vars = Vec::with_capacity(checks.len());
    for &c in checks {
        let mut row = Vec::new();
        for v in graph.check_variables(c) {
            let mapped = var_map[v];
            if mapped != usize::MAX {
                row.push(mapped);
            }
        }
        check_to_vars.push(row);
    }
    SparseParityCheck::from_check_to_vars(variables.len(), check_to_vars)
}

/// Exact number of 4-cycles (`c1 - v1 - c2 - v2 - c1`) in the Tanner graph.
pub fn count_four_cycles(graph: &impl TannerGraph) -> u64 {
    let m = graph.num_checks();
    let n = graph.num_variables();
    if m < 2 || n < 2 {
        return 0;
    }
    // Choose the side with smaller sum of squared degrees to iterate pairs over.
    let c_work: u128 = graph
        .check_offsets()
        .windows(2)
        .map(|w| {
            let d = (w[1] - w[0]) as u128;
            d * d
        })
        .sum();
    let v_work: u128 = graph
        .variable_offsets()
        .windows(2)
        .map(|w| {
            let d = (w[1] - w[0]) as u128;
            d * d
        })
        .sum();

    let mut total: u64 = 0;
    if c_work <= v_work {
        // For each check c1, accumulate shared variable count with c2 > c1.
        let mut counts = vec![0u32; m];
        let mut touched = Vec::new();
        for c1 in 0..m {
            for v in graph.check_variables(c1) {
                for c2 in graph.variable_checks_iter(v) {
                    if c2 > c1 {
                        if counts[c2] == 0 {
                            touched.push(c2);
                        }
                        counts[c2] += 1;
                    }
                }
            }
            for &c2 in &touched {
                let s = counts[c2] as u64;
                total += s * (s - 1) / 2;
                counts[c2] = 0;
            }
            touched.clear();
        }
    } else {
        // For each variable v1, accumulate shared check count with v2 > v1.
        let mut counts = vec![0u32; n];
        let mut touched = Vec::new();
        for v1 in 0..n {
            for c in graph.variable_checks_iter(v1) {
                for v2 in graph.check_variables(c) {
                    if v2 > v1 {
                        if counts[v2] == 0 {
                            touched.push(v2);
                        }
                        counts[v2] += 1;
                    }
                }
            }
            for &v2 in &touched {
                let s = counts[v2] as u64;
                total += s * (s - 1) / 2;
                counts[v2] = 0;
            }
            touched.clear();
        }
    }
    total
}

/// Exact girth (length of a shortest simple cycle) of the bipartite Tanner graph.
///
/// Always an even integer `>= 4`, or `None` if the graph is acyclic (a forest).
pub fn girth(graph: &impl TannerGraph) -> Option<usize> {
    let m = graph.num_checks();
    let n = graph.num_variables();
    if m < 2 || n < 2 || graph.num_edges() < 4 {
        return None;
    }

    // Every simple cycle in a bipartite graph visits both partitions equally,
    // so running BFS from every vertex in the smaller partition finds the exact girth.
    let start_from_checks = m <= n;
    let total_nodes = m + n;
    let mut dist = vec![usize::MAX; total_nodes];
    let mut parent = vec![usize::MAX; total_nodes];
    let mut visited = Vec::new();
    let mut queue = VecDeque::new();
    let mut best = usize::MAX;

    let starts = if start_from_checks {
        0..m
    } else {
        m..total_nodes
    };
    for src in starts {
        if best == 4 {
            break;
        }
        // Skip degree <= 1 nodes: they cannot lie on any simple cycle.
        let deg = if src < m {
            graph.check_offsets()[src + 1] - graph.check_offsets()[src]
        } else {
            let v = src - m;
            graph.variable_offsets()[v + 1] - graph.variable_offsets()[v]
        };
        if deg < 2 {
            continue;
        }

        dist[src] = 0;
        parent[src] = usize::MAX;
        visited.push(src);
        queue.push_back(src);

        while let Some(u) = queue.pop_front() {
            let du = dist[u];
            // Any cycle closed from level `du` has length >= 2*(du + 1) when
            // discovering a same/next-level collision (and >= 2*du when revisiting du-1,
            // which was already seen from du-1). Stop expanding once no shorter cycle exists.
            if 2 * du + 2 >= best {
                continue;
            }
            if u < m {
                for v in graph.check_variables(u) {
                    let w = m + v;
                    if w == parent[u] {
                        continue;
                    }
                    if dist[w] == usize::MAX {
                        dist[w] = du + 1;
                        parent[w] = u;
                        visited.push(w);
                        queue.push_back(w);
                    } else if parent[w] != u {
                        best = best.min(du + dist[w] + 1);
                    }
                }
            } else {
                let v = u - m;
                for c in graph.variable_checks_iter(v) {
                    let w = c;
                    if w == parent[u] {
                        continue;
                    }
                    if dist[w] == usize::MAX {
                        dist[w] = du + 1;
                        parent[w] = u;
                        visited.push(w);
                        queue.push_back(w);
                    } else if parent[w] != u {
                        best = best.min(du + dist[w] + 1);
                    }
                }
            }
        }

        queue.clear();
        for &node in &visited {
            dist[node] = usize::MAX;
            parent[node] = usize::MAX;
        }
        visited.clear();
    }

    (best != usize::MAX).then_some(best)
}
