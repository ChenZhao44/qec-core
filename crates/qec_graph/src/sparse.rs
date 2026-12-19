use qec_gf2::SparseBinaryMatrix;

use crate::error::{try_clone_slice, try_vec_elem, try_vec_with_capacity};
use crate::{GraphError, TannerGraph};

/// Bidirectional CSR+CSC binary parity-check Tanner graph.
///
/// Edges are stored check-major (CSR, variables ascending per check) and
/// variable-major (CSC, checks ascending per variable), with a direct
/// `variable_edge_to_check_edge` map between the two orderings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseParityCheck {
    num_checks: usize,
    num_variables: usize,
    check_offsets: Vec<usize>,
    check_vars: Vec<usize>,
    variable_offsets: Vec<usize>,
    variable_checks: Vec<usize>,
    variable_edge_to_check_edge: Vec<usize>,
    max_check_degree: usize,
    max_variable_degree: usize,
}

impl SparseParityCheck {
    /// Build from a dense row-major binary matrix (each entry reduced mod 2 via LSB).
    pub fn from_dense_binary<T>(h: &[Vec<T>]) -> Result<Self, GraphError>
    where
        T: Copy + Into<i128>,
    {
        if h.is_empty() {
            return Self::from_check_to_vars(0, Vec::new());
        }
        let num_variables = h[0].len();
        if h.iter().any(|row| row.len() != num_variables) {
            return Err(GraphError::Shape(
                "parity-check matrix rows must all have the same length".to_string(),
            ));
        }
        let mut check_to_vars = try_vec_elem(Vec::new(), h.len())?;
        for (check, row) in h.iter().enumerate() {
            for (var, value) in row.iter().enumerate() {
                if ((*value).into() & 1) != 0 {
                    check_to_vars[check].push(var);
                }
            }
        }
        Self::from_check_to_vars(num_variables, check_to_vars)
    }

    /// Build from compressed sparse row arrays (duplicates cancel mod 2).
    pub fn from_csr_binary(
        num_checks: usize,
        num_variables: usize,
        indptr: &[usize],
        indices: &[usize],
        data_bits: Option<&[u8]>,
    ) -> Result<Self, GraphError> {
        let expected_indptr = num_checks
            .checked_add(1)
            .ok_or_else(|| GraphError::Shape("CSR num_checks overflow".to_string()))?;
        Self::validate_sparse_indptr(indptr, expected_indptr, indices.len(), "CSR")?;
        Self::validate_sparse_data(data_bits, indices.len(), "CSR")?;

        let mut check_to_vars = try_vec_elem(Vec::new(), num_checks)?;
        for check in 0..num_checks {
            for cursor in indptr[check]..indptr[check + 1] {
                let variable = indices[cursor];
                if variable >= num_variables {
                    return Err(GraphError::Index(format!(
                        "CSR sparse H column index {variable} exceeds number of variables {num_variables}"
                    )));
                }
                if data_bits.map_or(1, |data| data[cursor]) & 1 == 0 {
                    continue;
                }
                check_to_vars[check].push(variable);
            }
        }
        Self::from_check_to_vars(num_variables, check_to_vars)
    }

    /// Build from compressed sparse column arrays (duplicates cancel mod 2).
    pub fn from_csc_binary(
        num_checks: usize,
        num_variables: usize,
        indptr: &[usize],
        indices: &[usize],
        data_bits: Option<&[u8]>,
    ) -> Result<Self, GraphError> {
        let expected_indptr = num_variables
            .checked_add(1)
            .ok_or_else(|| GraphError::Shape("CSC num_variables overflow".to_string()))?;
        Self::validate_sparse_indptr(indptr, expected_indptr, indices.len(), "CSC")?;
        Self::validate_sparse_data(data_bits, indices.len(), "CSC")?;

        let mut check_to_vars = try_vec_elem(Vec::new(), num_checks)?;
        for variable in 0..num_variables {
            for cursor in indptr[variable]..indptr[variable + 1] {
                let check = indices[cursor];
                if check >= num_checks {
                    return Err(GraphError::Index(format!(
                        "CSC sparse H row index {check} exceeds number of checks {num_checks}"
                    )));
                }
                if data_bits.map_or(1, |data| data[cursor]) & 1 == 0 {
                    continue;
                }
                check_to_vars[check].push(variable);
            }
        }
        Self::from_check_to_vars(num_variables, check_to_vars)
    }

    /// Build directly from a [`SparseBinaryMatrix`].
    pub fn from_binary_matrix(mat: &SparseBinaryMatrix) -> Result<Self, GraphError> {
        Self::from_sorted_rows(
            mat.rows(),
            mat.cols(),
            mat.nnz(),
            (0..mat.rows()).map(|r| mat.row(r).iter().map(|&c| c as usize)),
        )
    }

    /// Build from an iterator of checks whose variable indices are already strictly
    /// ascending and `< num_variables` (validated without re-sorting).
    pub(crate) fn from_sorted_rows<R>(
        num_checks: usize,
        num_variables: usize,
        edges_hint: usize,
        rows: impl Iterator<Item = R>,
    ) -> Result<Self, GraphError>
    where
        R: IntoIterator<Item = usize>,
    {
        let check_offsets_len = num_checks
            .checked_add(1)
            .ok_or_else(|| GraphError::Shape("num_checks overflow".to_string()))?;
        let mut check_offsets = try_vec_with_capacity(check_offsets_len)?;
        check_offsets.push(0);
        let mut check_vars = try_vec_with_capacity(edges_hint)?;
        for (check, row) in rows.enumerate() {
            if check >= num_checks {
                return Err(GraphError::Shape(format!(
                    "row count exceeds declared num_checks {num_checks}"
                )));
            }
            let mut prev: Option<usize> = None;
            for var in row {
                if var >= num_variables {
                    return Err(GraphError::Index(format!(
                        "parity-check variable index {var} in check {check} exceeds number of variables {num_variables}"
                    )));
                }
                if let Some(p) = prev {
                    if var <= p {
                        return Err(GraphError::Index(format!(
                            "parity-check variable index {var} in check {check} is not strictly ascending"
                        )));
                    }
                }
                prev = Some(var);
                check_vars.push(var);
            }
            check_offsets.push(check_vars.len());
        }
        if check_offsets.len() != check_offsets_len {
            return Err(GraphError::Shape(format!(
                "row count {} does not match declared num_checks {num_checks}",
                check_offsets.len() - 1
            )));
        }
        Self::finish_from_csr(num_checks, num_variables, check_offsets, check_vars)
    }

    /// Build from per-check variable lists (unsorted allowed; duplicate entries cancel mod 2).
    pub fn from_check_to_vars(
        num_variables: usize,
        mut check_to_vars: Vec<Vec<usize>>,
    ) -> Result<Self, GraphError> {
        let num_checks = check_to_vars.len();
        let check_offsets_len = num_checks
            .checked_add(1)
            .ok_or_else(|| GraphError::Shape("num_checks overflow".to_string()))?;
        let mut check_offsets = try_vec_with_capacity(check_offsets_len)?;
        check_offsets.push(0);
        let mut check_vars = Vec::new();
        for (check, row) in check_to_vars.iter_mut().enumerate() {
            row.sort_unstable();
            let mut i = 0;
            while i < row.len() {
                let var = row[i];
                if var >= num_variables {
                    return Err(GraphError::Index(format!(
                        "parity-check variable index {var} in check {check} exceeds number of variables {num_variables}"
                    )));
                }
                let mut run = 1;
                while i + run < row.len() && row[i + run] == var {
                    run += 1;
                }
                if run & 1 == 1 {
                    check_vars.push(var);
                }
                i += run;
            }
            check_offsets.push(check_vars.len());
        }
        Self::finish_from_csr(num_checks, num_variables, check_offsets, check_vars)
    }

    fn finish_from_csr(
        num_checks: usize,
        num_variables: usize,
        check_offsets: Vec<usize>,
        check_vars: Vec<usize>,
    ) -> Result<Self, GraphError> {
        let var_offsets_len = num_variables
            .checked_add(1)
            .ok_or_else(|| GraphError::Shape("num_variables overflow".to_string()))?;
        // CSC, variable-major, scattered from CSR positions by counting sort:
        // checks stay in strictly ascending order per variable.
        let edges = check_vars.len();
        let mut variable_offsets = try_vec_elem(0usize, var_offsets_len)?;
        for &var in &check_vars {
            variable_offsets[var + 1] += 1;
        }
        for var in 0..num_variables {
            variable_offsets[var + 1] += variable_offsets[var];
        }
        let mut variable_checks = try_vec_elem(0usize, edges)?;
        let mut variable_edge_to_check_edge = try_vec_elem(0usize, edges)?;
        let mut next = try_clone_slice(&variable_offsets)?;
        for check in 0..num_checks {
            let start = check_offsets[check];
            for (slot, &var) in check_vars[start..check_offsets[check + 1]]
                .iter()
                .enumerate()
            {
                let variable_edge = next[var];
                next[var] += 1;
                variable_checks[variable_edge] = check;
                variable_edge_to_check_edge[variable_edge] = start + slot;
            }
        }

        let max_check_degree = check_offsets
            .windows(2)
            .map(|window| window[1] - window[0])
            .max()
            .unwrap_or(0);
        let max_variable_degree = variable_offsets
            .windows(2)
            .map(|window| window[1] - window[0])
            .max()
            .unwrap_or(0);

        Ok(Self {
            num_checks,
            num_variables,
            check_offsets,
            check_vars,
            variable_offsets,
            variable_checks,
            variable_edge_to_check_edge,
            max_check_degree,
            max_variable_degree,
        })
    }

    fn validate_sparse_indptr(
        indptr: &[usize],
        expected_len: usize,
        indices_len: usize,
        format: &str,
    ) -> Result<(), GraphError> {
        if indptr.len() != expected_len {
            return Err(GraphError::Shape(format!(
                "{format} sparse H indptr length {} does not match expected length {expected_len}",
                indptr.len()
            )));
        }
        if indptr.first().copied() != Some(0) {
            return Err(GraphError::Shape(format!(
                "{format} sparse H indptr must start at zero"
            )));
        }
        if indptr.last().copied() != Some(indices_len) {
            return Err(GraphError::Shape(format!(
                "{format} sparse H indptr must end at indices length {indices_len}"
            )));
        }
        if indptr.windows(2).any(|window| window[0] > window[1]) {
            return Err(GraphError::Shape(format!(
                "{format} sparse H indptr must be nondecreasing"
            )));
        }
        Ok(())
    }

    fn validate_sparse_data(
        data_bits: Option<&[u8]>,
        indices_len: usize,
        format: &str,
    ) -> Result<(), GraphError> {
        if let Some(data_bits) = data_bits {
            if data_bits.len() != indices_len {
                return Err(GraphError::Shape(format!(
                    "{format} sparse H data length {} does not match indices length {indices_len}",
                    data_bits.len()
                )));
            }
        }
        Ok(())
    }

    pub fn num_checks(&self) -> usize {
        self.num_checks
    }

    pub fn num_variables(&self) -> usize {
        self.num_variables
    }

    pub fn num_edges(&self) -> usize {
        self.check_vars.len()
    }

    pub fn max_check_degree(&self) -> usize {
        self.max_check_degree
    }

    pub fn max_variable_degree(&self) -> usize {
        self.max_variable_degree
    }

    pub fn check_offsets(&self) -> &[usize] {
        &self.check_offsets
    }

    pub fn check_vars(&self) -> &[usize] {
        &self.check_vars
    }

    pub fn variable_offsets(&self) -> &[usize] {
        &self.variable_offsets
    }

    pub fn variable_checks(&self) -> &[usize] {
        &self.variable_checks
    }

    pub fn variable_edge_to_check_edge(&self) -> &[usize] {
        &self.variable_edge_to_check_edge
    }

    /// Ascending variable neighbors of `check`.
    ///
    /// # Panics
    ///
    /// Panics if `check >= self.num_checks()`.
    #[inline]
    pub fn check_neighbors(&self, check: usize) -> &[usize] {
        &self.check_vars[self.check_offsets[check]..self.check_offsets[check + 1]]
    }

    /// Ascending check neighbors of `variable`.
    ///
    /// # Panics
    ///
    /// Panics if `variable >= self.num_variables()`.
    #[inline]
    pub fn variable_neighbors(&self, variable: usize) -> &[usize] {
        &self.variable_checks[self.variable_offsets[variable]..self.variable_offsets[variable + 1]]
    }
}

impl TannerGraph for SparseParityCheck {
    fn as_sparse(&self) -> Option<&SparseParityCheck> {
        Some(self)
    }

    fn num_checks(&self) -> usize {
        self.num_checks
    }

    fn num_variables(&self) -> usize {
        self.num_variables
    }

    fn num_edges(&self) -> usize {
        self.check_vars.len()
    }

    fn max_check_degree(&self) -> usize {
        self.max_check_degree
    }

    fn max_variable_degree(&self) -> usize {
        self.max_variable_degree
    }

    fn check_offsets(&self) -> &[usize] {
        &self.check_offsets
    }

    fn variable_offsets(&self) -> &[usize] {
        &self.variable_offsets
    }

    #[inline]
    fn check_variable(&self, _check: usize, edge: usize) -> usize {
        self.check_vars[edge]
    }

    #[inline]
    fn check_variables(&self, check: usize) -> impl Iterator<Item = usize> + '_ {
        self.check_neighbors(check).iter().copied()
    }

    #[inline]
    fn variable_check(&self, _variable: usize, edge: usize) -> usize {
        self.variable_checks[edge]
    }

    #[inline]
    fn variable_checks_iter(&self, variable: usize) -> impl Iterator<Item = usize> + '_ {
        self.variable_neighbors(variable).iter().copied()
    }

    #[inline]
    fn variable_check_edge(&self, _variable: usize, edge: usize) -> usize {
        self.variable_edge_to_check_edge[edge]
    }

    #[inline]
    fn variable_edges<'a>(&'a self, variable: usize, _scratch: &'a mut Vec<usize>) -> &'a [usize] {
        &self.variable_edge_to_check_edge
            [self.variable_offsets[variable]..self.variable_offsets[variable + 1]]
    }
}
