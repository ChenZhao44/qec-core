use qec_gf2::SparseBinaryMatrix;

use crate::{CyclicParityCheck, GraphError, SparseParityCheck};

/// Addressing contract shared by sparse and structured Tanner-graph topologies.
///
/// Edges are ordered by check, then variable. Variable neighbors are ordered
/// by check. Preserving these orders preserves finite-precision reductions in
/// message-passing decoders.
pub trait TannerGraph: Clone + Send + Sync + std::fmt::Debug {
    /// Optional compact topology for kernels that process whole circulants.
    fn as_cyclic(&self) -> Option<&CyclicParityCheck> {
        None
    }

    /// Optional explicit CSR+CSC topology for direct slice access.
    fn as_sparse(&self) -> Option<&SparseParityCheck> {
        None
    }

    fn num_checks(&self) -> usize;
    fn num_variables(&self) -> usize;
    fn num_edges(&self) -> usize;
    fn max_check_degree(&self) -> usize;

    fn max_variable_degree(&self) -> usize {
        self.variable_offsets()
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0)
    }

    fn check_offsets(&self) -> &[usize];
    fn variable_offsets(&self) -> &[usize];
    fn check_variable(&self, check: usize, edge: usize) -> usize;

    /// The check's variables in ascending CSR edge order.
    fn check_variables(&self, check: usize) -> impl Iterator<Item = usize> + '_ {
        (self.check_offsets()[check]..self.check_offsets()[check + 1])
            .map(move |edge| self.check_variable(check, edge))
    }

    fn variable_check(&self, variable: usize, edge: usize) -> usize;

    /// The variable's incident checks in ascending CSC edge order.
    fn variable_checks_iter(&self, variable: usize) -> impl Iterator<Item = usize> + '_ {
        (self.variable_offsets()[variable]..self.variable_offsets()[variable + 1])
            .map(move |edge| self.variable_check(variable, edge))
    }

    fn variable_check_edge(&self, variable: usize, edge: usize) -> usize;

    /// A reusable row buffer lets vector kernels consume structured addresses
    /// without materializing or caching the expanded edge permutation.
    fn variable_edges<'a>(&'a self, variable: usize, scratch: &'a mut Vec<usize>) -> &'a [usize] {
        scratch.clear();
        scratch.extend(
            (self.variable_offsets()[variable]..self.variable_offsets()[variable + 1])
                .map(|edge| self.variable_check_edge(variable, edge)),
        );
        scratch
    }

    fn visit_variable_edges(&self, mut visit: impl FnMut(usize, &[usize])) {
        let mut scratch = Vec::new();
        for variable in 0..self.num_variables() {
            visit(variable, self.variable_edges(variable, &mut scratch));
        }
    }

    /// Convert to a `qec_gf2::SparseBinaryMatrix`.
    fn to_binary_matrix(&self) -> Result<SparseBinaryMatrix, GraphError> {
        let mut columns = vec![Vec::new(); self.num_variables()];
        for check in 0..self.num_checks() {
            for variable in self.check_variables(check) {
                columns[variable].push(check);
            }
        }
        Ok(SparseBinaryMatrix::from_columns(
            self.num_checks(),
            columns,
        )?)
    }

    /// Materialize an explicit bidirectional CSR+CSC [`SparseParityCheck`].
    fn to_sparse(&self) -> Result<SparseParityCheck, GraphError> {
        if let Some(sparse) = self.as_sparse() {
            return Ok(sparse.clone());
        }
        SparseParityCheck::from_sorted_rows(
            self.num_checks(),
            self.num_variables(),
            self.num_edges(),
            (0..self.num_checks()).map(|check| self.check_variables(check)),
        )
    }
}
