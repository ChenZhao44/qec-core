//! Structural queries on any [`TannerGraph`]: degree profiles, connected
//! components, induced subgraphs, 4-cycle counting, and exact bipartite girth.

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;

use crate::error::{try_vec_elem, try_vec_with_capacity};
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
    let mut var_hist = BTreeMap::new();
    if let Some(cyc) = graph.as_cyclic() {
        let lift = cyc.lift();
        for br in 0..cyc.num_base_rows() {
            *check_hist.entry(cyc.base_row_degree(br)).or_insert(0) += lift;
        }
        for bc in 0..cyc.num_base_columns() {
            *var_hist.entry(cyc.base_col_degree(bc)).or_insert(0) += lift;
        }
        return (check_hist, var_hist);
    }
    for w in graph.check_offsets().windows(2) {
        *check_hist.entry(w[1] - w[0]).or_insert(0) += 1;
    }
    for w in graph.variable_offsets().windows(2) {
        *var_hist.entry(w[1] - w[0]).or_insert(0) += 1;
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
    let mut check_seen = try_vec_elem(false, m)?;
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
    let mut var_map = try_vec_elem(usize::MAX, n)?;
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

    let mut check_to_vars = try_vec_with_capacity(checks.len())?;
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

/// Determine whether iterating check pairs (`O(sum_v d_v^2)`) is cheaper than
/// iterating variable pairs (`O(sum_c d_c^2)`).
#[inline]
fn count_four_cycles_uses_check_pairs(graph: &impl TannerGraph) -> bool {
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
    v_work <= c_work
}

/// Exact number of 4-cycles (`c1 - v1 - c2 - v2 - c1`) in the Tanner graph.
pub fn count_four_cycles(graph: &impl TannerGraph) -> u128 {
    let m = graph.num_checks();
    let n = graph.num_variables();
    if m < 2 || n < 2 {
        return 0;
    }

    if let Some(cyc) = graph.as_cyclic() {
        let lift = cyc.lift();
        let c_work: u128 = (0..cyc.num_base_rows())
            .map(|br| {
                let d = cyc.base_row_degree(br) as u128;
                d * d
            })
            .sum();
        let v_work: u128 = (0..cyc.num_base_columns())
            .map(|bc| {
                let d = cyc.base_col_degree(bc) as u128;
                d * d
            })
            .sum();
        let mut incident_sum: u128 = 0;
        if v_work <= c_work {
            let mut counts = vec![0usize; m];
            let mut touched = Vec::new();
            for br in 0..cyc.num_base_rows() {
                let c1 = br * lift;
                for v in cyc.check_variables(c1) {
                    for c2 in cyc.variable_checks_iter(v) {
                        if c2 != c1 {
                            if counts[c2] == 0 {
                                touched.push(c2);
                            }
                            counts[c2] += 1;
                        }
                    }
                }
                for &c2 in &touched {
                    let s = counts[c2] as u128;
                    incident_sum += s * (s - 1) / 2;
                    counts[c2] = 0;
                }
                touched.clear();
            }
        } else {
            let mut counts = vec![0usize; n];
            let mut touched = Vec::new();
            for bc in 0..cyc.num_base_columns() {
                let v1 = bc * lift;
                for c in cyc.variable_checks_iter(v1) {
                    for v2 in cyc.check_variables(c) {
                        if v2 != v1 {
                            if counts[v2] == 0 {
                                touched.push(v2);
                            }
                            counts[v2] += 1;
                        }
                    }
                }
                for &v2 in &touched {
                    let s = counts[v2] as u128;
                    incident_sum += s * (s - 1) / 2;
                    counts[v2] = 0;
                }
                touched.clear();
            }
        }
        let doubled = incident_sum * (lift as u128);
        debug_assert_eq!(doubled % 2, 0);
        return doubled / 2;
    }

    let mut total: u128 = 0;
    if count_four_cycles_uses_check_pairs(graph) {
        // For each check c1, accumulate shared variable count with c2 > c1.
        let mut counts = vec![0usize; m];
        let mut touched = Vec::new();
        if let Some(sp) = graph.as_sparse() {
            for c1 in 0..m {
                for &v in sp.check_neighbors(c1) {
                    for &c2 in sp.variable_neighbors(v).iter().rev() {
                        if c2 <= c1 {
                            break;
                        }
                        if counts[c2] == 0 {
                            touched.push(c2);
                        }
                        counts[c2] += 1;
                    }
                }
                for &c2 in &touched {
                    let s = counts[c2] as u128;
                    total += s * (s - 1) / 2;
                    counts[c2] = 0;
                }
                touched.clear();
            }
        } else {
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
                    let s = counts[c2] as u128;
                    total += s * (s - 1) / 2;
                    counts[c2] = 0;
                }
                touched.clear();
            }
        }
    } else {
        // For each variable v1, accumulate shared check count with v2 > v1.
        let mut counts = vec![0usize; n];
        let mut touched = Vec::new();
        if let Some(sp) = graph.as_sparse() {
            for v1 in 0..n {
                for &c in sp.variable_neighbors(v1) {
                    for &v2 in sp.check_neighbors(c).iter().rev() {
                        if v2 <= v1 {
                            break;
                        }
                        if counts[v2] == 0 {
                            touched.push(v2);
                        }
                        counts[v2] += 1;
                    }
                }
                for &v2 in &touched {
                    let s = counts[v2] as u128;
                    total += s * (s - 1) / 2;
                    counts[v2] = 0;
                }
                touched.clear();
            }
        } else {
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
                    let s = counts[v2] as u128;
                    total += s * (s - 1) / 2;
                    counts[v2] = 0;
                }
                touched.clear();
            }
        }
    }
    total
}

/// Exact girth (length of a shortest simple cycle) of the bipartite Tanner graph.
///
/// Always an even integer `>= 4`, or `None` if the graph is acyclic (a forest).
///
/// Runs BFS from every degree `>= 2` vertex on the smaller bipartition side with
/// depth pruning. Worst-case time complexity is `O(min(num_checks, num_variables) * num_edges)`
/// on large-girth or acyclic graphs. Use [`girth_bounded`] to cap search depth.
pub fn girth(graph: &impl TannerGraph) -> Option<usize> {
    girth_bounded(graph, None)
}

/// Shortest simple cycle length up to `max_girth` (inclusive), or `None` if no
/// cycle of length `<= max_girth` exists (or if `max_girth` is `None` and the
/// graph is acyclic).
///
/// Worst-case time complexity is `O(min(num_checks, num_variables) * num_edges)`,
/// or bounded by the BFS neighborhood of radius `max_girth / 2` around each vertex
/// of the smaller side when `max_girth` is given.
pub fn girth_bounded(graph: &impl TannerGraph, max_girth: Option<usize>) -> Option<usize> {
    match girth_bounded_cancellable(graph, max_girth, || Ok::<(), Infallible>(())) {
        Ok(res) => res,
        Err(never) => match never {},
    }
}

/// Like [`girth_bounded`], periodically invoking `check_cancel` (every 256 source
/// vertices) so callers such as Python bindings can interrupt long searches.
pub fn girth_bounded_cancellable<E>(
    graph: &impl TannerGraph,
    max_girth: Option<usize>,
    mut check_cancel: impl FnMut() -> Result<(), E>,
) -> Result<Option<usize>, E> {
    let m = graph.num_checks();
    let n = graph.num_variables();
    if m < 2 || n < 2 || graph.num_edges() < 4 {
        return Ok(None);
    }
    let limit = match max_girth {
        Some(limit) if limit < 4 => return Ok(None),
        Some(limit) => limit.min(usize::MAX - 1),
        None => usize::MAX - 1,
    };

    // Every simple cycle in a bipartite graph visits both partitions equally,
    // so running BFS from every vertex in the smaller partition finds the exact girth.
    // For quasi-cyclic graphs, shift invariance reduces the sources to one
    // representative (coordinate 0) per base node on the smaller side.
    let start_from_checks = m <= n;
    let total_nodes = m + n;
    let mut dist = vec![usize::MAX; total_nodes];
    let mut visited = Vec::new();
    let mut queue = Vec::new();
    let mut best = limit.saturating_add(1);

    let (start_count, start_base, start_stride) = if let Some(cyc) = graph.as_cyclic() {
        let lift = cyc.lift();
        if start_from_checks {
            (cyc.num_base_rows(), 0usize, lift)
        } else {
            (cyc.num_base_columns(), m, lift)
        }
    } else if start_from_checks {
        (m, 0usize, 1usize)
    } else {
        (n, m, 1usize)
    };

    for step in 0..start_count {
        if step > 0 && (step & 255) == 0 {
            check_cancel()?;
        }
        if best == 4 {
            break;
        }
        let src = start_base + step * start_stride;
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
        visited.push(src);
        queue.push(src);
        let mut head = 0usize;

        'bfs: while head < queue.len() {
            let u = queue[head];
            head += 1;
            let du = dist[u];
            let cand_cycle = du.saturating_mul(2).saturating_add(2);
            // BFS visits vertices in non-decreasing order of `du`: once no cycle
            // closed from level `du` can beat `best`, nothing left in `queue` can either.
            if cand_cycle >= best {
                break;
            }
            let next_d = du + 1;
            let enqueue_next = next_d.saturating_mul(2).saturating_add(2) < best;
            if u < m {
                for v in graph.check_variables(u) {
                    let w = m + v;
                    let dw = dist[w];
                    if dw == usize::MAX {
                        dist[w] = next_d;
                        visited.push(w);
                        if enqueue_next {
                            queue.push(w);
                        }
                    } else if dw > du {
                        // In a simple bipartite graph, dw == du + 1 closes a cycle of
                        // length <= 2*du + 2 < best; no remaining vertex in this BFS can
                        // produce a shorter cycle.
                        best = cand_cycle;
                        break 'bfs;
                    }
                }
            } else {
                let v = u - m;
                for c in graph.variable_checks_iter(v) {
                    let w = c;
                    let dw = dist[w];
                    if dw == usize::MAX {
                        dist[w] = next_d;
                        visited.push(w);
                        if enqueue_next {
                            queue.push(w);
                        }
                    } else if dw > du {
                        best = cand_cycle;
                        break 'bfs;
                    }
                }
            }
        }

        queue.clear();
        for &node in &visited {
            dist[node] = usize::MAX;
        }
        visited.clear();
    }

    Ok((best <= limit).then_some(best))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_cycles_picks_cheaper_side() {
        let n = 1000usize;
        let wide =
            SparseParityCheck::from_check_to_vars(n, vec![(0..n).collect(), (0..n).collect()])
                .unwrap();
        let tall = SparseParityCheck::from_check_to_vars(2, vec![vec![0, 1]; n]).unwrap();
        assert!(count_four_cycles_uses_check_pairs(&wide));
        assert!(!count_four_cycles_uses_check_pairs(&tall));
    }
}
