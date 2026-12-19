use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

use crate::error::{try_vec_elem, try_vec_with_capacity};
use crate::{CyclicParityCheck, FiniteGroup, GraphError, SparseParityCheck, TannerGraph};

/// Regular-representation multiplication side for a block over `F_2[G]`.
///
/// Using the column-vector action convention (matching `qec-codes`):
/// - [`Side::Left`]: `L(g)` has `M[g * c, c] = 1` (check `r` connects to variable `g^{-1} * r`).
/// - [`Side::Right`]: `R(g)` has `M[c * g, c] = 1` (check `r` connects to variable `r * g^{-1}`).
///
/// Therefore `L(a) L(b) = L(a b)`, `R(a) R(b) = R(b a)`, `L(a) R(b) = R(b) L(a)`,
/// `L(g)^T = L(g^{-1})`, and `R(g)^T = R(g^{-1})`.
///
/// Note on `CyclicParityCheck`: `CyclicParityCheck` shift `s` has `M[r, (r + s) % n] = 1`,
/// so over `FiniteGroup::cyclic(n)`, `L(g)` corresponds to shift `(-g) mod n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Left,
    Right,
}

/// One nonzero block `(row, col)` of a [`GroupAlgebraParityCheck`].
///
/// `elems` is strictly sorted, distinct, and nonempty, with entries in `0..group.order()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupBlock {
    pub row: usize,
    pub col: usize,
    pub side: Side,
    pub elems: Vec<usize>,
}

/// Result of lifting a [`GroupAlgebraParityCheck`] into a block-circulant
/// [`CyclicParityCheck`] by permuting checks and variables into cosets of
/// conjugate cyclic subgroups.
///
/// Permutation convention (gather, matching NumPy):
/// - `H_lifted[r', c'] == H_orig[check_perm[r'], variable_perm[c']]`
/// - `syndrome_lifted[r'] = syndrome_orig[check_perm[r']]`
/// - `e_orig[variable_perm[c']] = e_lifted[c']`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CyclicLift {
    pub check: CyclicParityCheck,
    pub check_perm: Vec<usize>,
    pub variable_perm: Vec<usize>,
    pub check_generators: Vec<usize>,
    pub variable_generators: Vec<usize>,
    pub cosets: Side,
}

/// Algebraic description of a `block_rows x block_cols` block parity-check matrix
/// over the binary group algebra `F_2[G]`.
///
/// Each nonzero block carries a single [`Side`] (`Left` or `Right`) and a sorted set
/// of group elements summed modulo 2. `PartialEq` is structural (over `Abelian` or
/// central elements, a `Left` block and a `Right` block may expand to identical matrices
/// while comparing unequal).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupAlgebraParityCheck {
    group: Arc<FiniteGroup>,
    block_rows: usize,
    block_cols: usize,
    blocks: Vec<GroupBlock>,
}

impl GroupAlgebraParityCheck {
    /// Construct a `block_rows x block_cols` group-algebra parity-check matrix.
    ///
    /// Duplicate elements within a block (or across multiple same-side entries at the
    /// same `(row, col)`) cancel modulo 2, and empty blocks are omitted. Mixing `Left`
    /// and `Right` at the same `(row, col)` is rejected.
    pub fn new(
        group: Arc<FiniteGroup>,
        block_rows: usize,
        block_cols: usize,
        blocks: Vec<GroupBlock>,
    ) -> Result<Self, GraphError> {
        if block_rows == 0 || block_cols == 0 {
            return Err(GraphError::Shape(
                "group-algebra matrix must have positive block dimensions".to_owned(),
            ));
        }
        let order = group.order();
        for dim in [block_rows, block_cols] {
            if dim
                .checked_mul(order)
                .and_then(|n| n.checked_add(1))
                .and_then(|n| n.checked_mul(std::mem::size_of::<usize>()))
                .is_none_or(|bytes| bytes > isize::MAX as usize)
            {
                return Err(GraphError::Shape(
                    "group-algebra expanded dimensions overflow".to_owned(),
                ));
            }
        }

        let mut merged: BTreeMap<(usize, usize), (Side, Vec<usize>)> = BTreeMap::new();
        for mut blk in blocks {
            if blk.row >= block_rows {
                return Err(GraphError::Index(format!(
                    "block row {} out of range 0..{block_rows}",
                    blk.row
                )));
            }
            if blk.col >= block_cols {
                return Err(GraphError::Index(format!(
                    "block col {} out of range 0..{block_cols}",
                    blk.col
                )));
            }
            for &e in &blk.elems {
                if e >= order {
                    return Err(GraphError::Index(format!(
                        "group element {e} out of range 0..{order}"
                    )));
                }
            }
            // Cancel duplicates within each input block first so a zero-cancelling block
            // (e.g. `[g, g]`) behaves identically to an empty block `[]`.
            blk.elems.sort_unstable();
            let mut reduced = Vec::with_capacity(blk.elems.len());
            for e in blk.elems {
                if reduced.last() == Some(&e) {
                    reduced.pop();
                } else {
                    reduced.push(e);
                }
            }
            if reduced.is_empty() {
                continue;
            }
            match merged.entry((blk.row, blk.col)) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert((blk.side, reduced));
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    if slot.get().0 != blk.side {
                        return Err(GraphError::Value(format!(
                            "cannot mix Left and Right actions in block ({}, {})",
                            blk.row, blk.col
                        )));
                    }
                    slot.get_mut().1.extend(reduced);
                }
            }
        }

        let mut normalized = Vec::with_capacity(merged.len());
        for ((row, col), (side, mut raw)) in merged {
            raw.sort_unstable();
            let mut elems = Vec::with_capacity(raw.len());
            for e in raw {
                if elems.last() == Some(&e) {
                    elems.pop();
                } else {
                    elems.push(e);
                }
            }
            if !elems.is_empty() {
                normalized.push(GroupBlock {
                    row,
                    col,
                    side,
                    elems,
                });
            }
        }

        Ok(Self {
            group,
            block_rows,
            block_cols,
            blocks: normalized,
        })
    }

    /// Construct a two-block group-algebra (2BGA) CSS code pair `(Hx, Hz)`:
    /// - `Hx = [L(a) | R(b)]`
    /// - `Hz = [R(b)^T | L(a)^T] = [R(b*) | L(a*)]` where `x* = sum_{g in x} g^{-1}`
    ///
    /// Duplicate elements in `a` or `b` cancel modulo 2.
    pub fn two_block(
        group: Arc<FiniteGroup>,
        a: &[usize],
        b: &[usize],
    ) -> Result<(Self, Self), GraphError> {
        let order = group.order();
        for &e in a.iter().chain(b.iter()) {
            if e >= order {
                return Err(GraphError::Index(format!(
                    "group element {e} out of range 0..{order}"
                )));
            }
        }
        let a_inv: Vec<usize> = a.iter().map(|&g| group.inv(g)).collect();
        let b_inv: Vec<usize> = b.iter().map(|&g| group.inv(g)).collect();

        let hx = Self::new(
            Arc::clone(&group),
            1,
            2,
            vec![
                GroupBlock {
                    row: 0,
                    col: 0,
                    side: Side::Left,
                    elems: a.to_vec(),
                },
                GroupBlock {
                    row: 0,
                    col: 1,
                    side: Side::Right,
                    elems: b.to_vec(),
                },
            ],
        )?;
        let hz = Self::new(
            group,
            1,
            2,
            vec![
                GroupBlock {
                    row: 0,
                    col: 0,
                    side: Side::Right,
                    elems: b_inv,
                },
                GroupBlock {
                    row: 0,
                    col: 1,
                    side: Side::Left,
                    elems: a_inv,
                },
            ],
        )?;
        Ok((hx, hz))
    }

    /// Reconstruct and verify a `GroupAlgebraParityCheck` from an explicit
    /// [`SparseParityCheck`], given the underlying `group` and per-block `sides`
    /// (`block_rows x block_cols`).
    pub fn from_matrix(
        h: &SparseParityCheck,
        group: Arc<FiniteGroup>,
        sides: &[Vec<Side>],
    ) -> Result<Self, GraphError> {
        let order = group.order();
        let m = h.num_checks();
        let n = h.num_variables();
        if m == 0 || n == 0 || !m.is_multiple_of(order) || !n.is_multiple_of(order) {
            return Err(GraphError::Shape(format!(
                "matrix shape ({m}, {n}) must be positive multiples of group order {order}"
            )));
        }
        let block_rows = m / order;
        let block_cols = n / order;
        if sides.len() != block_rows || sides.iter().any(|row| row.len() != block_cols) {
            return Err(GraphError::Shape(format!(
                "sides grid must have shape ({block_rows}, {block_cols})"
            )));
        }

        // For both Left and Right actions, column 0 (the identity) of block column j
        // has a 1 at row (i, g) iff g is in block (i, j).
        let mut by_block: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for j in 0..block_cols {
            let var_zero = j * order;
            for check in h.variable_checks_iter(var_zero) {
                let i = check / order;
                let g = check % order;
                by_block.entry((i, j)).or_default().push(g);
            }
        }

        let blocks: Vec<GroupBlock> = by_block
            .into_iter()
            .map(|((row, col), elems)| GroupBlock {
                row,
                col,
                side: sides[row][col],
                elems,
            })
            .collect();

        let candidate = Self::new(group, block_rows, block_cols, blocks)?;
        let expanded = candidate.to_sparse()?;
        if expanded != *h {
            return Err(GraphError::Value(
                "matrix does not match group-algebra block structure".to_owned(),
            ));
        }
        Ok(candidate)
    }

    pub fn group(&self) -> &Arc<FiniteGroup> {
        &self.group
    }

    pub fn block_rows(&self) -> usize {
        self.block_rows
    }

    pub fn block_cols(&self) -> usize {
        self.block_cols
    }

    pub fn num_checks(&self) -> usize {
        self.block_rows * self.group.order()
    }

    pub fn num_variables(&self) -> usize {
        self.block_cols * self.group.order()
    }

    pub fn num_base_edges(&self) -> usize {
        self.blocks.iter().map(|b| b.elems.len()).sum()
    }

    pub fn blocks(&self) -> &[GroupBlock] {
        &self.blocks
    }

    /// Algebraic transpose: swaps `block_rows`/`block_cols`, preserves each block's
    /// [`Side`], and replaces every element `g` with `g^{-1}`.
    pub fn transpose(&self) -> Self {
        let mut t_blocks = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let mut inv_elems: Vec<usize> = blk.elems.iter().map(|&g| self.group.inv(g)).collect();
            inv_elems.sort_unstable();
            t_blocks.push(GroupBlock {
                row: blk.col,
                col: blk.row,
                side: blk.side,
                elems: inv_elems,
            });
        }
        t_blocks.sort_by_key(|b| (b.row, b.col));
        Self {
            group: Arc::clone(&self.group),
            block_rows: self.block_cols,
            block_cols: self.block_rows,
            blocks: t_blocks,
        }
    }

    /// Materialize the expanded binary Tanner graph as a [`SparseParityCheck`].
    pub fn to_sparse(&self) -> Result<SparseParityCheck, GraphError> {
        let n = self.group.order();
        let num_checks = self.block_rows * n;
        let num_vars = self.block_cols * n;
        let mut check_to_vars = try_vec_elem(Vec::new(), num_checks)?;

        for blk in &self.blocks {
            let row_off = blk.row * n;
            let col_off = blk.col * n;
            for c in 0..n {
                let var = col_off + c;
                for &g in &blk.elems {
                    let r = match blk.side {
                        Side::Left => self.group.mul(g, c),
                        Side::Right => self.group.mul(c, g),
                    };
                    check_to_vars[row_off + r].push(var);
                }
            }
        }
        SparseParityCheck::from_check_to_vars(num_vars, check_to_vars)
    }

    /// Reduce every block modulo a normal subgroup `N <= G`, returning the quotient
    /// parity-check matrix over `G / N` and the canonical projection `proj: G -> G/N`.
    ///
    /// Terms mapping into the same coset cancel modulo 2; blocks that vanish are omitted.
    /// Rejects non-normal subgroups.
    pub fn quotient(&self, normal: &[usize]) -> Result<(Self, Vec<usize>), GraphError> {
        let (q_group, proj) = self.group.quotient(normal)?;
        let q_arc = Arc::new(q_group);
        let mut q_blocks = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let mapped: Vec<usize> = blk.elems.iter().map(|&g| proj[g]).collect();
            q_blocks.push(GroupBlock {
                row: blk.row,
                col: blk.col,
                side: blk.side,
                elems: mapped,
            });
        }
        let q_mat = Self::new(q_arc, self.block_rows, self.block_cols, q_blocks)?;
        Ok((q_mat, proj))
    }

    /// Lift into a block-circulant [`CyclicParityCheck`] using the cyclic subgroup
    /// generated by `generator` and coset family `cosets` (`Side::Left` for left cosets
    /// `t <u_i>`, `Side::Right` for right cosets `<w_i> t`).
    ///
    /// Uses BFS label propagation over the base bipartite graph to find the exact
    /// conjugate generator on every block row and block column. Each connected
    /// component's first block row is seeded with `generator`; for per-component
    /// seeding use [`Self::to_cyclic_with_variable_generators`]. Returns `Err` if
    /// the generator is inadmissible for this block structure.
    ///
    /// Memory note: building the dense base matrix for `CyclicParityCheck` takes
    /// `O((num_checks / z) * (num_variables / z))` space where `z = element_order(generator)`.
    pub fn to_cyclic(&self, generator: usize, cosets: Side) -> Result<CyclicLift, GraphError> {
        let order = self.group.order();
        if generator >= order {
            return Err(GraphError::Index(format!(
                "generator {generator} out of range 0..{order}"
            )));
        }

        // Build base bipartite adjacency lists: row -> block indices, col -> block indices.
        let mut row_adj = try_vec_elem(Vec::<usize>::new(), self.block_rows)?;
        let mut col_adj = try_vec_elem(Vec::<usize>::new(), self.block_cols)?;
        for (bi, blk) in self.blocks.iter().enumerate() {
            row_adj[blk.row].push(bi);
            col_adj[blk.col].push(bi);
        }

        let mut row_gens: Vec<Option<usize>> = try_vec_elem(None, self.block_rows)?;
        let mut col_gens: Vec<Option<usize>> = try_vec_elem(None, self.block_cols)?;
        let mut queue: VecDeque<(bool, usize)> = VecDeque::new(); // (is_row, idx)

        for start_r in 0..self.block_rows {
            if row_gens[start_r].is_some() {
                continue;
            }
            row_gens[start_r] = Some(generator);
            queue.push_back((true, start_r));

            while let Some((is_row, idx)) = queue.pop_front() {
                if is_row {
                    let u = row_gens[idx].unwrap();
                    for &bi in &row_adj[idx] {
                        let blk = &self.blocks[bi];
                        for &e in &blk.elems {
                            let req_v = self.col_gen_from_row(u, blk.side, e, cosets);
                            match col_gens[blk.col] {
                                None => {
                                    col_gens[blk.col] = Some(req_v);
                                    queue.push_back((false, blk.col));
                                }
                                Some(existing) if existing != req_v => {
                                    return Err(GraphError::Value(format!(
                                        "generator {generator} is inadmissible at block ({}, {})",
                                        blk.row, blk.col
                                    )));
                                }
                                Some(_) => {}
                            }
                        }
                    }
                } else {
                    let v = col_gens[idx].unwrap();
                    for &bi in &col_adj[idx] {
                        let blk = &self.blocks[bi];
                        for &e in &blk.elems {
                            let req_u = self.row_gen_from_col(v, blk.side, e, cosets);
                            match row_gens[blk.row] {
                                None => {
                                    row_gens[blk.row] = Some(req_u);
                                    queue.push_back((true, blk.row));
                                }
                                Some(existing) if existing != req_u => {
                                    return Err(GraphError::Value(format!(
                                        "generator {generator} is inadmissible at block ({}, {})",
                                        blk.row, blk.col
                                    )));
                                }
                                Some(_) => {}
                            }
                        }
                    }
                }
            }
        }

        // Any isolated all-zero block columns receive `generator`.
        let check_generators: Vec<usize> = row_gens.into_iter().map(|g| g.unwrap()).collect();
        let variable_generators: Vec<usize> = col_gens
            .into_iter()
            .map(|g| g.unwrap_or(generator))
            .collect();

        self.build_cyclic_lift(check_generators, variable_generators, cosets)
    }

    /// Lift into a [`CyclicParityCheck`] while pinning each block column's cyclic
    /// generator to `variable_generators` (for sharing a single qubit permutation across
    /// CSS `Hx` and `Hz`).
    pub fn to_cyclic_with_variable_generators(
        &self,
        variable_generators: &[usize],
        cosets: Side,
    ) -> Result<CyclicLift, GraphError> {
        let order = self.group.order();
        if variable_generators.len() != self.block_cols {
            return Err(GraphError::Shape(format!(
                "variable_generators has length {}, expected {}",
                variable_generators.len(),
                self.block_cols
            )));
        }
        let mut expected_z: Option<usize> = None;
        for &vg in variable_generators {
            if vg >= order {
                return Err(GraphError::Index(format!(
                    "variable generator {vg} out of range 0..{order}"
                )));
            }
            let z = self.group.element_order(vg);
            match expected_z {
                None => expected_z = Some(z),
                Some(prev) if prev != z => {
                    return Err(GraphError::Value(
                        "all variable generators must have the same multiplicative order"
                            .to_owned(),
                    ));
                }
                Some(_) => {}
            }
        }

        let mut row_gens: Vec<Option<usize>> = try_vec_elem(None, self.block_rows)?;
        for blk in &self.blocks {
            let v = variable_generators[blk.col];
            for &e in &blk.elems {
                let req_u = self.row_gen_from_col(v, blk.side, e, cosets);
                match row_gens[blk.row] {
                    None => row_gens[blk.row] = Some(req_u),
                    Some(existing) if existing != req_u => {
                        return Err(GraphError::Value(format!(
                            "variable generators are incompatible at block ({}, {})",
                            blk.row, blk.col
                        )));
                    }
                    Some(_) => {}
                }
            }
        }

        let fallback = variable_generators[0];
        let check_generators: Vec<usize> = row_gens
            .into_iter()
            .map(|g| g.unwrap_or(fallback))
            .collect();

        self.build_cyclic_lift(check_generators, variable_generators.to_vec(), cosets)
    }

    /// Required column label `v` given row label `u`, block `side`, term `e`, and `cosets`.
    #[inline]
    fn col_gen_from_row(&self, u: usize, side: Side, e: usize, cosets: Side) -> usize {
        match (cosets, side) {
            (Side::Left, Side::Left) | (Side::Right, Side::Right) => u,
            // Left cosets + Right term h: v = h * u * h^{-1}
            (Side::Left, Side::Right) => self.group.mul(self.group.mul(e, u), self.group.inv(e)),
            // Right cosets + Left term g: v = g^{-1} * u * g
            (Side::Right, Side::Left) => self.group.mul(self.group.mul(self.group.inv(e), u), e),
        }
    }

    /// Required row label `u` given column label `v`, block `side`, term `e`, and `cosets`.
    #[inline]
    fn row_gen_from_col(&self, v: usize, side: Side, e: usize, cosets: Side) -> usize {
        match (cosets, side) {
            (Side::Left, Side::Left) | (Side::Right, Side::Right) => v,
            // Left cosets + Right term h: u = h^{-1} * v * h
            (Side::Left, Side::Right) => self.group.mul(self.group.mul(self.group.inv(e), v), e),
            // Right cosets + Left term g: u = g * v * g^{-1}
            (Side::Right, Side::Left) => self.group.mul(self.group.mul(e, v), self.group.inv(e)),
        }
    }

    fn build_cyclic_lift(
        &self,
        check_generators: Vec<usize>,
        variable_generators: Vec<usize>,
        cosets: Side,
    ) -> Result<CyclicLift, GraphError> {
        let order = self.group.order();
        let z = self.group.element_order(variable_generators[0]);
        debug_assert!(order.is_multiple_of(z));
        let q = order / z;

        // Cache canonical coset tables per distinct generator label so identical labels
        // produce identical permutations.
        let mut tables: HashMap<usize, CosetTable> = HashMap::new();
        for &g in check_generators.iter().chain(variable_generators.iter()) {
            if let std::collections::hash_map::Entry::Vacant(slot) = tables.entry(g) {
                slot.insert(build_coset_table(&self.group, g, z, cosets)?);
            }
        }

        let mut check_perm = try_vec_with_capacity(self.block_rows * order)?;
        for (i, &u) in check_generators.iter().enumerate() {
            let off = i * order;
            let tbl = &tables[&u];
            check_perm.extend(tbl.ordered_elems.iter().map(|&e| off + e));
        }

        let mut variable_perm = try_vec_with_capacity(self.block_cols * order)?;
        for (j, &v) in variable_generators.iter().enumerate() {
            let off = j * order;
            let tbl = &tables[&v];
            variable_perm.extend(tbl.ordered_elems.iter().map(|&e| off + e));
        }

        const MAX_CYCLIC_BASE_BYTES: usize = 256 * 1024 * 1024;
        let base_rows = self
            .block_rows
            .checked_mul(q)
            .ok_or_else(|| GraphError::Shape("cyclic lift base rows overflow".to_owned()))?;
        let base_cols = self
            .block_cols
            .checked_mul(q)
            .ok_or_else(|| GraphError::Shape("cyclic lift base cols overflow".to_owned()))?;
        let base_bytes = base_rows
            .checked_mul(base_cols)
            .and_then(|cells| cells.checked_mul(std::mem::size_of::<Vec<i64>>()))
            .ok_or_else(|| {
                GraphError::Memory("cyclic lift base matrix size overflow".to_owned())
            })?;
        if base_bytes > MAX_CYCLIC_BASE_BYTES {
            return Err(GraphError::Memory(format!(
                "cyclic lift base matrix ({base_rows} x {base_cols}) exceeds {MAX_CYCLIC_BASE_BYTES} byte limit"
            )));
        }
        let mut base = try_vec_with_capacity(base_rows)?;
        for _ in 0..base_rows {
            base.push(try_vec_elem(Vec::<i64>::new(), base_cols)?);
        }

        for blk in &self.blocks {
            let row_tbl = &tables[&check_generators[blk.row]];
            let col_tbl = &tables[&variable_generators[blk.col]];
            for (c_col, &t_col) in col_tbl.reps.iter().enumerate() {
                for &e in &blk.elems {
                    let img = match blk.side {
                        Side::Left => self.group.mul(e, t_col),
                        Side::Right => self.group.mul(t_col, e),
                    };
                    let c_row = row_tbl.coset_of[img];
                    let s = row_tbl.phase_of[img];
                    // Column (c_col, k) -> row (c_row, (s + k) % z), so row r' connects to
                    // column (r' - s) % z. CyclicParityCheck uses M[r', (r' + shift) % z] = 1,
                    // hence shift = (-s) mod z.
                    let shift = if s == 0 { 0 } else { z - s };
                    base[blk.row * q + c_row][blk.col * q + c_col].push(shift as i64);
                }
            }
        }

        let check = CyclicParityCheck::new(base, z)?;
        Ok(CyclicLift {
            check,
            check_perm,
            variable_perm,
            check_generators,
            variable_generators,
            cosets,
        })
    }
}

struct CosetTable {
    reps: Vec<usize>,
    coset_of: Vec<usize>,
    phase_of: Vec<usize>,
    ordered_elems: Vec<usize>,
}

/// Canonical coset ordering for a cyclic subgroup `<gen>` of order `z`:
/// cosets are numbered by ascending minimum element `t`, and elements within
/// each coset follow `t * gen^k` (`Side::Left`) or `gen^k * t` (`Side::Right`).
fn build_coset_table(
    group: &FiniteGroup,
    gen: usize,
    z: usize,
    cosets: Side,
) -> Result<CosetTable, GraphError> {
    let order = group.order();
    let q = order / z;
    let mut reps = try_vec_with_capacity(q)?;
    let mut coset_of = try_vec_elem(usize::MAX, order)?;
    let mut phase_of = try_vec_elem(0usize, order)?;
    let mut ordered_elems = try_vec_with_capacity(order)?;

    for t in 0..order {
        if coset_of[t] != usize::MAX {
            continue;
        }
        let cid = reps.len();
        reps.push(t);
        let mut cur = t;
        for k in 0..z {
            debug_assert_eq!(coset_of[cur], usize::MAX);
            coset_of[cur] = cid;
            phase_of[cur] = k;
            ordered_elems.push(cur);
            cur = match cosets {
                Side::Left => group.mul(cur, gen),
                Side::Right => group.mul(gen, cur),
            };
        }
    }
    debug_assert_eq!(reps.len(), q);
    debug_assert_eq!(ordered_elems.len(), order);

    Ok(CosetTable {
        reps,
        coset_of,
        phase_of,
        ordered_elems,
    })
}
