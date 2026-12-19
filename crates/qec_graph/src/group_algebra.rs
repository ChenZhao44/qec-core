use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

use crate::error::{try_clone_slice, try_vec_elem, try_vec_with_capacity};
use crate::{CyclicParityCheck, FiniteGroup, GraphError, SparseParityCheck, TannerGraph};

/// Maximum group order supported for non-trivial coset space tables.
const MAX_COSET_SPACE_ORDER: usize = 65_536;

/// Regular-representation or coset-representation multiplication side for a block over `F_2[G]`.
///
/// Using the column-vector action convention on left cosets `G / H` (with regular
/// representation `H = {0}` as the default):
/// - [`Side::Left`]: `L_H(g)` maps `x H -> (g * x) H` (`M[g * c, c] = 1` when `H = {0}`).
/// - [`Side::Right`]: `R_H(h)` maps `x H -> (x * h) H` (requires `h in N_G(H)`;
///   `M[c * h, c] = 1` when `H = {0}`).
///
/// Therefore `L_H(a) L_H(b) = L_H(a b)`, `R_H(a) R_H(b) = R_H(b a)`,
/// `L_H(a) R_H(b) = R_H(b) L_H(a)`, `L_H(g)^T = L_H(g^{-1})`, and `R_H(h)^T = R_H(h^{-1})`.
///
/// Note on `CyclicParityCheck`: `CyclicParityCheck` shift `s` has `M[r, (r + s) % n] = 1`,
/// so over `FiniteGroup::cyclic(n)` (regular), `L(g)` corresponds to shift `(-g) mod n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Left,
    Right,
}

/// One nonzero block `(row, col)` of a [`GroupAlgebraParityCheck`].
///
/// `elems` is strictly sorted, distinct, and nonempty, with entries in `0..group.order()`.
/// For non-regular coset spaces `G / H`, `Left` elements are canonicalized modulo `Core_G(H)`
/// and `Right` elements are canonicalized modulo `H`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupBlock {
    pub row: usize,
    pub col: usize,
    pub side: Side,
    pub elems: Vec<usize>,
}

/// Result of lifting a [`GroupAlgebraParityCheck`] into a block-circulant
/// [`CyclicParityCheck`] by permuting checks and variables into orbits of
/// conjugate cyclic actions.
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

#[derive(Clone, Debug, PartialEq, Eq)]
enum CosetSpaceRepr {
    Regular {
        order: usize,
    },
    Coset {
        stabilizer: Vec<usize>,
        degree: usize,
        reps: Vec<usize>,
        coset_of: Vec<usize>,
        in_normalizer: Vec<bool>,
        core_canon: Vec<usize>,
    },
}

/// Left-coset G-set `G / H` with canonical minimum-element coset indexing (`H` is point `0`).
///
/// When `H = {0}` (the regular representation), uses zero-allocation arithmetic.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CosetSpace {
    repr: CosetSpaceRepr,
}

const TRIVIAL_STAB: [usize; 1] = [0];

impl CosetSpace {
    fn regular(order: usize) -> Self {
        Self {
            repr: CosetSpaceRepr::Regular { order },
        }
    }

    fn new(group: &FiniteGroup, stabilizer: Option<&[usize]>) -> Result<Self, GraphError> {
        let Some(raw) = stabilizer else {
            return Ok(Self::regular(group.order()));
        };
        let sorted = group.validate_subgroup(raw)?;
        if sorted.len() == 1 {
            return Ok(Self::regular(group.order()));
        }
        let order = group.order();
        if order > MAX_COSET_SPACE_ORDER {
            return Err(GraphError::Memory(format!(
                "group order {order} exceeds maximum order {MAX_COSET_SPACE_ORDER} for non-regular coset space"
            )));
        }
        let degree = order / sorted.len();
        let mut reps = try_vec_with_capacity(degree)?;
        let mut coset_of = try_vec_elem(usize::MAX, order)?;
        for g in 0..order {
            if coset_of[g] != usize::MAX {
                continue;
            }
            let pid = reps.len();
            reps.push(g);
            for &h in &sorted {
                coset_of[group.mul(g, h)] = pid;
            }
        }
        debug_assert_eq!(reps.len(), degree);

        let norm_elems = group.normalizer(&sorted)?;
        let mut in_normalizer = try_vec_elem(false, order)?;
        for g in norm_elems {
            in_normalizer[g] = true;
        }

        let core_elems = group.core(&sorted)?;
        let mut core_canon = try_vec_elem(usize::MAX, order)?;
        for g in 0..order {
            if core_canon[g] != usize::MAX {
                continue;
            }
            for &c in &core_elems {
                core_canon[group.mul(g, c)] = g;
            }
        }

        Ok(Self {
            repr: CosetSpaceRepr::Coset {
                stabilizer: sorted,
                degree,
                reps,
                coset_of,
                in_normalizer,
                core_canon,
            },
        })
    }

    #[inline]
    fn degree(&self) -> usize {
        match &self.repr {
            CosetSpaceRepr::Regular { order } => *order,
            CosetSpaceRepr::Coset { degree, .. } => *degree,
        }
    }

    #[inline]
    fn is_regular(&self) -> bool {
        matches!(self.repr, CosetSpaceRepr::Regular { .. })
    }

    fn stabilizer(&self) -> &[usize] {
        match &self.repr {
            CosetSpaceRepr::Regular { .. } => &TRIVIAL_STAB,
            CosetSpaceRepr::Coset { stabilizer, .. } => stabilizer,
        }
    }

    fn coset_reps(&self) -> Result<Vec<usize>, GraphError> {
        match &self.repr {
            CosetSpaceRepr::Regular { order } => {
                let mut out = try_vec_with_capacity(*order)?;
                out.extend(0..*order);
                Ok(out)
            }
            CosetSpaceRepr::Coset { reps, .. } => try_clone_slice(reps),
        }
    }

    #[inline]
    fn rep_of(&self, point: usize) -> usize {
        match &self.repr {
            CosetSpaceRepr::Regular { .. } => point,
            CosetSpaceRepr::Coset { reps, .. } => reps[point],
        }
    }

    #[inline]
    fn point_of(&self, g: usize) -> usize {
        match &self.repr {
            CosetSpaceRepr::Regular { .. } => g,
            CosetSpaceRepr::Coset { coset_of, .. } => coset_of[g],
        }
    }

    #[inline]
    fn in_normalizer(&self, g: usize) -> bool {
        match &self.repr {
            CosetSpaceRepr::Regular { .. } => true,
            CosetSpaceRepr::Coset { in_normalizer, .. } => in_normalizer[g],
        }
    }

    #[inline]
    fn canon_left(&self, g: usize) -> usize {
        match &self.repr {
            CosetSpaceRepr::Regular { .. } => g,
            CosetSpaceRepr::Coset { core_canon, .. } => core_canon[g],
        }
    }

    #[inline]
    fn canon_right(&self, h: usize) -> usize {
        match &self.repr {
            CosetSpaceRepr::Regular { .. } => h,
            CosetSpaceRepr::Coset { reps, coset_of, .. } => reps[coset_of[h]],
        }
    }

    #[inline]
    fn left_action(&self, group: &FiniteGroup, g: usize, point: usize) -> usize {
        match &self.repr {
            CosetSpaceRepr::Regular { .. } => group.mul(g, point),
            CosetSpaceRepr::Coset { reps, coset_of, .. } => coset_of[group.mul(g, reps[point])],
        }
    }

    #[inline]
    fn right_action(&self, group: &FiniteGroup, point: usize, h: usize) -> usize {
        match &self.repr {
            CosetSpaceRepr::Regular { .. } => group.mul(point, h),
            CosetSpaceRepr::Coset { reps, coset_of, .. } => coset_of[group.mul(reps[point], h)],
        }
    }
}

/// Algebraic description of a `block_rows x block_cols` block parity-check matrix
/// over the binary group algebra `F_2[G]` acting on left cosets `G / H`.
///
/// By default `H = {0}` (the regular representation of degree `|G|`). Supplying a
/// subgroup `H <= G` via [`Self::with_stabilizer`] represents coset actions of degree
/// `[G : H]` (such as Kasai APM codes over `(S_3 x Z_32) / C_2`).
///
/// Each nonzero block carries a single [`Side`] (`Left` or `Right`) and a sorted set
/// of canonicalized group elements summed modulo 2 (`Right` elements must lie in
/// `N_G(H)`). `PartialEq` is structural; use `to_sparse()` for matrix equality.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupAlgebraParityCheck {
    group: Arc<FiniteGroup>,
    space: Arc<CosetSpace>,
    block_rows: usize,
    block_cols: usize,
    blocks: Vec<GroupBlock>,
}

impl GroupAlgebraParityCheck {
    /// Construct a `block_rows x block_cols` group-algebra parity-check matrix in the
    /// regular representation (`H = {0}`).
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
        Self::with_stabilizer(group, None, block_rows, block_cols, blocks)
    }

    /// Construct a `block_rows x block_cols` parity-check matrix over `F_2[G]` acting on
    /// left cosets `G / H` (`stabilizer = None` or `Some(&[0])` is the regular representation).
    ///
    /// `Left` elements are canonicalized modulo `Core_G(H)` and `Right` elements must lie
    /// in `N_G(H)` and are canonicalized modulo `H` before mod-2 duplicate cancellation.
    pub fn with_stabilizer(
        group: Arc<FiniteGroup>,
        stabilizer: Option<&[usize]>,
        block_rows: usize,
        block_cols: usize,
        blocks: Vec<GroupBlock>,
    ) -> Result<Self, GraphError> {
        let space = Arc::new(CosetSpace::new(&group, stabilizer)?);
        Self::from_parts(group, space, block_rows, block_cols, blocks)
    }

    fn from_parts(
        group: Arc<FiniteGroup>,
        space: Arc<CosetSpace>,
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
        let degree = space.degree();
        for dim in [block_rows, block_cols] {
            if dim
                .checked_mul(degree)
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
        for blk in blocks {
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
            let mut canon = Vec::with_capacity(blk.elems.len());
            for e in blk.elems {
                if e >= order {
                    return Err(GraphError::Index(format!(
                        "group element {e} out of range 0..{order}"
                    )));
                }
                match blk.side {
                    Side::Left => canon.push(space.canon_left(e)),
                    Side::Right => {
                        if !space.in_normalizer(e) {
                            return Err(GraphError::Value(format!(
                                "Right element {e} is not in the normalizer N_G(H)"
                            )));
                        }
                        canon.push(space.canon_right(e));
                    }
                }
            }
            // Cancel duplicates within each input block first so a zero-cancelling block
            // (e.g. `[g, g]`) behaves identically to an empty block `[]`.
            canon.sort_unstable();
            let mut reduced = Vec::with_capacity(canon.len());
            for e in canon {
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
            space,
            block_rows,
            block_cols,
            blocks: normalized,
        })
    }

    /// Construct a two-block group-algebra (2BGA) CSS code pair `(Hx, Hz)` in the
    /// regular representation (`H = {0}`):
    /// - `Hx = [L(a) | R(b)]`
    /// - `Hz = [R(b)^T | L(a)^T] = [R(b*) | L(a*)]` where `x* = sum_{g in x} g^{-1}`
    pub fn two_block(
        group: Arc<FiniteGroup>,
        a: &[usize],
        b: &[usize],
    ) -> Result<(Self, Self), GraphError> {
        Self::two_block_with_stabilizer(group, None, a, b)
    }

    /// Construct a two-block CSS code pair `(Hx, Hz)` over `G / H`.
    ///
    /// Every element of `b` must lie in `N_G(H)` so `R_H(b)` is well-defined and
    /// commutes with `L_H(a)`.
    pub fn two_block_with_stabilizer(
        group: Arc<FiniteGroup>,
        stabilizer: Option<&[usize]>,
        a: &[usize],
        b: &[usize],
    ) -> Result<(Self, Self), GraphError> {
        let space = Arc::new(CosetSpace::new(&group, stabilizer)?);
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

        let hx = Self::from_parts(
            Arc::clone(&group),
            Arc::clone(&space),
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
        let hz = Self::from_parts(
            group,
            space,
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

    /// Reconstruct and verify a `GroupAlgebraParityCheck` in the regular representation
    /// (`H = {0}`) from an explicit [`SparseParityCheck`].
    pub fn from_matrix(
        h: &SparseParityCheck,
        group: Arc<FiniteGroup>,
        sides: &[Vec<Side>],
    ) -> Result<Self, GraphError> {
        Self::from_matrix_with_stabilizer(h, group, None, sides)
    }

    /// Reconstruct and verify a `GroupAlgebraParityCheck` over `G / H` from an explicit
    /// [`SparseParityCheck`].
    ///
    /// For regular spaces (`H = {0}`), supports arbitrary polynomial Left and Right blocks.
    /// For non-regular spaces (`H != {0}`), supports arbitrary Right blocks (entries in
    /// `N_G(H)`) and monomial or zero Left blocks; polynomial Left blocks are rejected
    /// because their decomposition in `F_2[G]` is not unique in general.
    pub fn from_matrix_with_stabilizer(
        h: &SparseParityCheck,
        group: Arc<FiniteGroup>,
        stabilizer: Option<&[usize]>,
        sides: &[Vec<Side>],
    ) -> Result<Self, GraphError> {
        let space = Arc::new(CosetSpace::new(&group, stabilizer)?);
        let degree = space.degree();
        let m = h.num_checks();
        let n = h.num_variables();
        if m == 0 || n == 0 || !m.is_multiple_of(degree) || !n.is_multiple_of(degree) {
            return Err(GraphError::Shape(format!(
                "matrix shape ({m}, {n}) must be positive multiples of coset degree {degree}"
            )));
        }
        let block_rows = m / degree;
        let block_cols = n / degree;
        if sides.len() != block_rows || sides.iter().any(|row| row.len() != block_cols) {
            return Err(GraphError::Shape(format!(
                "sides grid must have shape ({block_rows}, {block_cols})"
            )));
        }

        // Read column 0 (coset H, point 0) of each block column j.
        let mut col0_by_block: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for j in 0..block_cols {
            let var_zero = j * degree;
            for check in h.variable_checks_iter(var_zero) {
                let i = check / degree;
                let p = check % degree;
                col0_by_block.entry((i, j)).or_default().push(p);
            }
        }

        let mut blocks = Vec::with_capacity(col0_by_block.len());
        if space.is_regular() {
            for ((row, col), elems) in col0_by_block {
                blocks.push(GroupBlock {
                    row,
                    col,
                    side: sides[row][col],
                    elems,
                });
            }
        } else {
            let stab = space.stabilizer();
            for ((row, col), pts) in col0_by_block {
                let side = sides[row][col];
                match side {
                    Side::Right => {
                        let mut elems = Vec::with_capacity(pts.len());
                        for p in pts {
                            let rep = space.rep_of(p);
                            if !space.in_normalizer(rep) {
                                return Err(GraphError::Value(format!(
                                    "Right block ({row}, {col}) entry at coset {p} (rep {rep}) is outside N_G(H)"
                                )));
                            }
                            elems.push(rep);
                        }
                        blocks.push(GroupBlock {
                            row,
                            col,
                            side,
                            elems,
                        });
                    }
                    Side::Left => {
                        if pts.len() != 1 {
                            return Err(GraphError::Value(format!(
                                "from_matrix does not support polynomial Left block ({row}, {col}) on a non-regular coset space"
                            )));
                        }
                        // Extract the block's column->row map on all points of this block.
                        let row_lo = row * degree;
                        let row_hi = row_lo + degree;
                        let mut target = try_vec_elem(usize::MAX, degree)?;
                        for (c_pt, slot) in target.iter_mut().enumerate() {
                            let var = col * degree + c_pt;
                            let mut found = None;
                            for check in h.variable_checks_iter(var) {
                                if check >= row_lo && check < row_hi {
                                    if found.is_some() {
                                        return Err(GraphError::Value(format!(
                                            "Left block ({row}, {col}) is not monomial at column {c_pt}"
                                        )));
                                    }
                                    found = Some(check - row_lo);
                                }
                            }
                            let Some(r_pt) = found else {
                                return Err(GraphError::Value(format!(
                                    "Left block ({row}, {col}) is not a permutation matrix at column {c_pt}"
                                )));
                            };
                            *slot = r_pt;
                        }
                        // Try the |H| candidates in rep(p0) * H; match is unique mod Core_G(H).
                        let rep0 = space.rep_of(pts[0]);
                        let mut matched: Option<usize> = None;
                        for &h_elem in stab {
                            let cand = group.mul(rep0, h_elem);
                            if (0..degree).all(|p| space.left_action(&group, cand, p) == target[p])
                            {
                                matched = Some(space.canon_left(cand));
                                break;
                            }
                        }
                        let Some(elem) = matched else {
                            return Err(GraphError::Value(format!(
                                "Left block ({row}, {col}) does not match any L_H(g) permutation"
                            )));
                        };
                        blocks.push(GroupBlock {
                            row,
                            col,
                            side,
                            elems: vec![elem],
                        });
                    }
                }
            }
        }

        let candidate = Self::from_parts(group, space, block_rows, block_cols, blocks)?;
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

    /// Stabilizer subgroup `H <= G` (sorted ascending; `&[0]` for the regular representation).
    pub fn stabilizer(&self) -> &[usize] {
        self.space.stabilizer()
    }

    /// Degree `[G : H]` of the coset action (number of points per block).
    pub fn degree(&self) -> usize {
        self.space.degree()
    }

    /// Canonical minimum-element left-coset representatives of `G / H` (`reps[0] == 0`).
    pub fn coset_reps(&self) -> Result<Vec<usize>, GraphError> {
        self.space.coset_reps()
    }

    /// Whether this matrix uses the regular representation (`H = {0}`).
    pub fn is_regular(&self) -> bool {
        self.space.is_regular()
    }

    pub fn block_rows(&self) -> usize {
        self.block_rows
    }

    pub fn block_cols(&self) -> usize {
        self.block_cols
    }

    pub fn num_checks(&self) -> usize {
        self.block_rows * self.space.degree()
    }

    pub fn num_variables(&self) -> usize {
        self.block_cols * self.space.degree()
    }

    /// Sum of canonicalized term counts across all nonzero blocks.
    ///
    /// Note: on non-regular coset spaces, distinct Left terms can collide at individual
    /// points and cancel modulo 2, so `num_base_edges` may exceed `nnz / degree`.
    pub fn num_base_edges(&self) -> usize {
        self.blocks.iter().map(|b| b.elems.len()).sum()
    }

    pub fn blocks(&self) -> &[GroupBlock] {
        &self.blocks
    }

    /// Algebraic transpose: swaps `block_rows`/`block_cols`, preserves each block's
    /// [`Side`], and replaces every element `g` with `g^{-1}` (re-canonicalized).
    pub fn transpose(&self) -> Self {
        let mut t_blocks = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let mut inv_elems: Vec<usize> = blk
                .elems
                .iter()
                .map(|&g| {
                    let gi = self.group.inv(g);
                    match blk.side {
                        Side::Left => self.space.canon_left(gi),
                        Side::Right => self.space.canon_right(gi),
                    }
                })
                .collect();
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
            space: Arc::clone(&self.space),
            block_rows: self.block_cols,
            block_cols: self.block_rows,
            blocks: t_blocks,
        }
    }

    /// Materialize the expanded binary Tanner graph as a [`SparseParityCheck`].
    pub fn to_sparse(&self) -> Result<SparseParityCheck, GraphError> {
        let deg = self.space.degree();
        let num_checks = self.block_rows * deg;
        let num_vars = self.block_cols * deg;
        let mut check_to_vars = try_vec_elem(Vec::new(), num_checks)?;

        for blk in &self.blocks {
            let row_off = blk.row * deg;
            let col_off = blk.col * deg;
            for c_pt in 0..deg {
                let var = col_off + c_pt;
                for &g in &blk.elems {
                    let r_pt = match blk.side {
                        Side::Left => self.space.left_action(&self.group, g, c_pt),
                        Side::Right => self.space.right_action(&self.group, c_pt, g),
                    };
                    check_to_vars[row_off + r_pt].push(var);
                }
            }
        }
        SparseParityCheck::from_check_to_vars(num_vars, check_to_vars)
    }

    /// Reduce every block modulo a normal subgroup `N <= G`, returning the quotient
    /// parity-check matrix over `(G / N) / (N H / N)` and the canonical point projection
    /// `proj: G/H -> G/(NH)` (length `self.degree()`, values in `0..quotient.degree()`).
    ///
    /// Terms mapping into the same coset cancel modulo 2; blocks that vanish are omitted.
    /// Weight multiplier of constant-on-fiber lifts is `[N H : H] = |N| / |N ∩ H|`.
    /// Rejects non-normal subgroups.
    pub fn quotient(&self, normal: &[usize]) -> Result<(Self, Vec<usize>), GraphError> {
        let (q_group, proj_g) = self.group.quotient(normal)?;
        let q_arc = Arc::new(q_group);
        let mut q_stab: Vec<usize> = self.space.stabilizer().iter().map(|&h| proj_g[h]).collect();
        q_stab.sort_unstable();
        q_stab.dedup();
        let q_space = Arc::new(CosetSpace::new(&q_arc, Some(&q_stab))?);

        let mut q_blocks = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let mapped: Vec<usize> = blk.elems.iter().map(|&g| proj_g[g]).collect();
            q_blocks.push(GroupBlock {
                row: blk.row,
                col: blk.col,
                side: blk.side,
                elems: mapped,
            });
        }
        let q_mat = Self::from_parts(q_arc, q_space, self.block_rows, self.block_cols, q_blocks)?;

        let point_proj = if self.space.is_regular() && q_mat.space.is_regular() {
            proj_g
        } else {
            let deg = self.space.degree();
            let mut out = try_vec_with_capacity(deg)?;
            for p in 0..deg {
                out.push(q_mat.space.point_of(proj_g[self.space.rep_of(p)]));
            }
            out
        };
        Ok((q_mat, point_proj))
    }

    /// Lift into a block-circulant [`CyclicParityCheck`] using the cyclic action
    /// generated by `generator` and coset family `cosets` (`Side::Left` for right-action
    /// orbits `x H -> x u H` requiring `u in N_G(H)`, `Side::Right` for left-action
    /// orbits `x H -> w x H` requiring uniform orbit lengths on `G / H`).
    ///
    /// Uses BFS label propagation over the base bipartite graph to find the exact
    /// conjugate generator on every block row and block column. Each connected
    /// component's first block row is seeded with `generator`; for per-component
    /// seeding use [`Self::to_cyclic_with_variable_generators`]. Returns `Err` if
    /// the generator is inadmissible for this block structure.
    ///
    /// Memory note: building the dense base matrix for `CyclicParityCheck` takes
    /// `O((num_checks / z) * (num_variables / z))` space (capped at 256 MiB) where
    /// `z` is the uniform orbit length on `G / H`.
    pub fn to_cyclic(&self, generator: usize, cosets: Side) -> Result<CyclicLift, GraphError> {
        let order = self.group.order();
        if generator >= order {
            return Err(GraphError::Index(format!(
                "generator {generator} out of range 0..{order}"
            )));
        }
        let seed_gen = self.canon_label(generator, cosets)?;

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
            row_gens[start_r] = Some(seed_gen);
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

        // Any isolated all-zero block columns receive `seed_gen`.
        let check_generators: Vec<usize> = row_gens.into_iter().map(|g| g.unwrap()).collect();
        let variable_generators: Vec<usize> = col_gens
            .into_iter()
            .map(|g| g.unwrap_or(seed_gen))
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
        let mut canon_vgens = try_vec_with_capacity(self.block_cols)?;
        for &vg in variable_generators {
            if vg >= order {
                return Err(GraphError::Index(format!(
                    "variable generator {vg} out of range 0..{order}"
                )));
            }
            canon_vgens.push(self.canon_label(vg, cosets)?);
        }

        let mut row_gens: Vec<Option<usize>> = try_vec_elem(None, self.block_rows)?;
        for blk in &self.blocks {
            let v = canon_vgens[blk.col];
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

        let fallback = canon_vgens[0];
        let check_generators: Vec<usize> = row_gens
            .into_iter()
            .map(|g| g.unwrap_or(fallback))
            .collect();

        self.build_cyclic_lift(check_generators, canon_vgens, cosets)
    }

    #[inline]
    fn canon_label(&self, gen: usize, cosets: Side) -> Result<usize, GraphError> {
        match cosets {
            Side::Left => {
                if !self.space.in_normalizer(gen) {
                    return Err(GraphError::Value(format!(
                        "left-coset generator {gen} is not in N_G(H)"
                    )));
                }
                Ok(self.space.canon_right(gen))
            }
            Side::Right => Ok(self.space.canon_left(gen)),
        }
    }

    /// Required canonical column label `v` given row label `u`, block `side`, term `e`, and `cosets`.
    #[inline]
    fn col_gen_from_row(&self, u: usize, side: Side, e: usize, cosets: Side) -> usize {
        match (cosets, side) {
            (Side::Left, Side::Left) | (Side::Right, Side::Right) => u,
            // Left cosets + Right term h: v = h * u * h^{-1} (mod H)
            (Side::Left, Side::Right) => self
                .space
                .canon_right(self.group.mul(self.group.mul(e, u), self.group.inv(e))),
            // Right cosets + Left term g: v = g^{-1} * u * g (mod Core_G(H))
            (Side::Right, Side::Left) => self
                .space
                .canon_left(self.group.mul(self.group.mul(self.group.inv(e), u), e)),
        }
    }

    /// Required canonical row label `u` given column label `v`, block `side`, term `e`, and `cosets`.
    #[inline]
    fn row_gen_from_col(&self, v: usize, side: Side, e: usize, cosets: Side) -> usize {
        match (cosets, side) {
            (Side::Left, Side::Left) | (Side::Right, Side::Right) => v,
            // Left cosets + Right term h: u = h^{-1} * v * h (mod H)
            (Side::Left, Side::Right) => self
                .space
                .canon_right(self.group.mul(self.group.mul(self.group.inv(e), v), e)),
            // Right cosets + Left term g: u = g * v * g^{-1} (mod Core_G(H))
            (Side::Right, Side::Left) => self
                .space
                .canon_left(self.group.mul(self.group.mul(e, v), self.group.inv(e))),
        }
    }

    fn build_cyclic_lift(
        &self,
        check_generators: Vec<usize>,
        variable_generators: Vec<usize>,
        cosets: Side,
    ) -> Result<CyclicLift, GraphError> {
        let deg = self.space.degree();

        // Cache canonical orbit tables per distinct label; verify uniform orbit length `z`
        // across every label (rejecting non-free actions and mismatched orders).
        let mut tables: HashMap<usize, OrbitTable> = HashMap::new();
        let mut expected_z: Option<usize> = None;
        for &g in check_generators.iter().chain(variable_generators.iter()) {
            if let std::collections::hash_map::Entry::Vacant(slot) = tables.entry(g) {
                let tbl = build_orbit_table(&self.group, &self.space, g, cosets)?;
                match expected_z {
                    None => expected_z = Some(tbl.z),
                    Some(prev) if prev != tbl.z => {
                        return Err(GraphError::Value(
                            "all generators must induce the same orbit length on G/H".to_owned(),
                        ));
                    }
                    Some(_) => {}
                }
                slot.insert(tbl);
            }
        }
        let z = expected_z.unwrap();
        let q = deg / z;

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

        let mut check_perm = try_vec_with_capacity(self.block_rows * deg)?;
        for (i, &u) in check_generators.iter().enumerate() {
            let off = i * deg;
            let tbl = &tables[&u];
            check_perm.extend(tbl.ordered_points.iter().map(|&p| off + p));
        }

        let mut variable_perm = try_vec_with_capacity(self.block_cols * deg)?;
        for (j, &v) in variable_generators.iter().enumerate() {
            let off = j * deg;
            let tbl = &tables[&v];
            variable_perm.extend(tbl.ordered_points.iter().map(|&p| off + p));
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
                        Side::Left => self.space.left_action(&self.group, e, t_col),
                        Side::Right => self.space.right_action(&self.group, t_col, e),
                    };
                    let c_row = row_tbl.orbit_of[img];
                    let s = row_tbl.phase_of[img];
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

struct OrbitTable {
    z: usize,
    reps: Vec<usize>,
    orbit_of: Vec<usize>,
    phase_of: Vec<usize>,
    ordered_points: Vec<usize>,
}

/// Canonical orbit ordering for `gen` acting on `G / H`:
/// orbits are numbered by ascending minimum point `t`, and points within each orbit
/// follow `p -> R_H(gen)(p)` (`Side::Left`) or `p -> L_H(gen)(p)` (`Side::Right`).
/// Rejects actions whose orbits do not all have the same length.
fn build_orbit_table(
    group: &FiniteGroup,
    space: &CosetSpace,
    gen: usize,
    cosets: Side,
) -> Result<OrbitTable, GraphError> {
    let deg = space.degree();
    let mut reps = Vec::new();
    let mut orbit_of = try_vec_elem(usize::MAX, deg)?;
    let mut phase_of = try_vec_elem(0usize, deg)?;
    let mut ordered_points = try_vec_with_capacity(deg)?;
    let mut expected_z: Option<usize> = None;

    for t in 0..deg {
        if orbit_of[t] != usize::MAX {
            continue;
        }
        let oid = reps.len();
        reps.push(t);
        let mut cur = t;
        let mut len = 0usize;
        while orbit_of[cur] == usize::MAX {
            orbit_of[cur] = oid;
            phase_of[cur] = len;
            ordered_points.push(cur);
            len += 1;
            cur = match cosets {
                Side::Left => space.right_action(group, cur, gen),
                Side::Right => space.left_action(group, gen, cur),
            };
        }
        if cur != t {
            return Err(GraphError::Value(
                "generator action on coset space is not a bijection".to_owned(),
            ));
        }
        match expected_z {
            None => expected_z = Some(len),
            Some(z) if z != len => {
                return Err(GraphError::Value(format!(
                    "generator {gen} does not act with uniform orbit length on G/H ({z} vs {len})"
                )));
            }
            Some(_) => {}
        }
    }

    Ok(OrbitTable {
        z: expected_z.unwrap(),
        reps,
        orbit_of,
        phase_of,
        ordered_points,
    })
}
