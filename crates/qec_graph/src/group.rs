use std::collections::HashSet;

use crate::error::{try_clone_slice, try_vec_elem, try_vec_with_capacity};
use crate::GraphError;

/// Maximum order supported for explicit Cayley multiplication tables (`4096^2 * 4 = 64 MiB`).
pub const MAX_TABLE_ORDER: usize = 4096;

/// Maximum group order supported for bitset-based normal subgroup enumeration.
const MAX_NORMAL_SUBGROUP_ORDER: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Repr {
    Abelian {
        moduli: Vec<usize>,
        strides: Vec<usize>,
        order: usize,
    },
    Table {
        order: usize,
        mul: Vec<u32>,
        inv: Vec<u32>,
    },
}

/// A finite group of order `n >= 1` with elements `0..n` and identity at `0`.
///
/// Supports compact arithmetic for finite abelian groups (`Z_{m_0} x ... x Z_{m_{r-1}}`
/// in row-major order, matching `np.kron`) and validated Cayley multiplication tables
/// for arbitrary finite (including non-abelian) groups.
///
/// `PartialEq` is structural: an `Abelian` representation and a `Table` representation
/// compare unequal even when isomorphic, and `abelian(&[1, n]) != abelian(&[n])`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FiniteGroup {
    repr: Repr,
}

impl FiniteGroup {
    /// Cyclic group `Z_order` of positive order `order`.
    ///
    /// Structurally equal to [`FiniteGroup::abelian(&[order])`](Self::abelian).
    pub fn cyclic(order: usize) -> Result<Self, GraphError> {
        Self::abelian(&[order])
    }

    /// Finite abelian group `Z_{m_0} x ... x Z_{m_{r-1}}` with row-major indexing.
    ///
    /// Element `(c_0, ..., c_{r-1})` has index `sum_k c_k * stride_k` where
    /// `stride_{r-1} = 1` and `stride_k = prod_{j > k} m_j`, matching `np.kron`.
    /// The identity is always index `0`.
    pub fn abelian(moduli: &[usize]) -> Result<Self, GraphError> {
        if moduli.is_empty() {
            return Err(GraphError::Value(
                "abelian group moduli must be nonempty".to_owned(),
            ));
        }
        let mut order: usize = 1;
        for &m in moduli {
            if m == 0 {
                return Err(GraphError::Value(
                    "abelian group moduli must be positive".to_owned(),
                ));
            }
            order = order.checked_mul(m).ok_or_else(|| {
                GraphError::Shape("abelian group order overflows usize".to_owned())
            })?;
        }
        let mut strides = try_vec_elem(1usize, moduli.len())?;
        let mut stride: usize = 1;
        for i in (0..moduli.len()).rev() {
            strides[i] = stride;
            stride = stride.saturating_mul(moduli[i]);
        }
        Ok(Self {
            repr: Repr::Abelian {
                moduli: try_clone_slice(moduli)?,
                strides,
                order,
            },
        })
    }

    /// Construct a finite group from a row-major Cayley multiplication table
    /// `mul[a * order + b] = a * b` with identity at index `0`.
    ///
    /// Validates bounds, identity, Latin-square property, and associativity via
    /// Light's generator test in `O(order^2 log(order))` time.
    pub fn from_mul_table(order: usize, mul: Vec<u32>) -> Result<Self, GraphError> {
        if order == 0 {
            return Err(GraphError::Value("group order must be positive".to_owned()));
        }
        if order > MAX_TABLE_ORDER {
            return Err(GraphError::Memory(format!(
                "group table order {order} exceeds maximum {MAX_TABLE_ORDER}"
            )));
        }
        let expected_len = order
            .checked_mul(order)
            .ok_or_else(|| GraphError::Shape("multiplication table size overflow".to_owned()))?;
        if mul.len() != expected_len {
            return Err(GraphError::Shape(format!(
                "multiplication table has length {}, expected {}",
                mul.len(),
                expected_len
            )));
        }

        let order_u32 = order as u32;
        for (idx, &val) in mul.iter().enumerate() {
            if val >= order_u32 {
                return Err(GraphError::Index(format!(
                    "multiplication table entry {val} at flat index {idx} out of range 0..{order}"
                )));
            }
        }

        // Identity at 0: 0 * b == b and a * 0 == a.
        for x in 0..order {
            if mul[x] as usize != x || mul[x * order] as usize != x {
                return Err(GraphError::Value(
                    "multiplication table must have the group identity at index 0".to_owned(),
                ));
            }
        }

        // Latin-square check (rows and columns are permutations) + left/right inverses.
        let mut seen = try_vec_elem(false, order)?;
        let mut right_inv = try_vec_elem(u32::MAX, order)?;
        for a in 0..order {
            seen.fill(false);
            let row = &mul[a * order..(a + 1) * order];
            for (b, &val) in row.iter().enumerate() {
                let v = val as usize;
                if seen[v] {
                    return Err(GraphError::Value(format!(
                        "multiplication table violates Latin-square property in row {a}"
                    )));
                }
                seen[v] = true;
                if v == 0 {
                    right_inv[a] = b as u32;
                }
            }
        }
        let mut left_inv = try_vec_elem(u32::MAX, order)?;
        for b in 0..order {
            seen.fill(false);
            for a in 0..order {
                let v = mul[a * order + b] as usize;
                if seen[v] {
                    return Err(GraphError::Value(format!(
                        "multiplication table violates Latin-square property in column {b}"
                    )));
                }
                seen[v] = true;
                if v == 0 {
                    left_inv[b] = a as u32;
                }
            }
        }
        if left_inv != right_inv {
            return Err(GraphError::Value(
                "multiplication table is not associative (left and right inverses disagree)"
                    .to_owned(),
            ));
        }

        // Light's associativity test in O(n^2 log n):
        // The middle nucleus N_m = {g : (x*g)*y == x*(g*y) for all x, y} is closed
        // under multiplication in any loop. Testing each newly chosen generator g
        // for membership in N_m before expanding the closure guarantees the closure
        // is a genuine associative subgroup of N_m, so Lagrange's theorem bounds
        // the number of generators by floor(log2(order)).
        let mut in_closure = try_vec_elem(false, order)?;
        let mut closure = try_vec_with_capacity(order)?;
        in_closure[0] = true;
        closure.push(0usize);
        let mut gens = Vec::new();
        let mut next_candidate = 1usize;

        while closure.len() < order {
            while next_candidate < order && in_closure[next_candidate] {
                next_candidate += 1;
            }
            if next_candidate >= order {
                break;
            }
            let g = next_candidate;
            for x in 0..order {
                let xg = mul[x * order + g] as usize;
                let x_row = &mul[x * order..(x + 1) * order];
                let xg_row = &mul[xg * order..(xg + 1) * order];
                let g_row = &mul[g * order..(g + 1) * order];
                for y in 0..order {
                    if xg_row[y] != x_row[g_row[y] as usize] {
                        return Err(GraphError::Value(format!(
                            "multiplication table is not associative (failed at ({x}, {g}, {y}))"
                        )));
                    }
                }
            }
            gens.push(g);

            // Close the current subgroup under multiplication by all accepted generators.
            let mut cursor = 0usize;
            while cursor < closure.len() {
                let u = closure[cursor];
                cursor += 1;
                let u_row = &mul[u * order..(u + 1) * order];
                for &gen in &gens {
                    let v = u_row[gen] as usize;
                    if !in_closure[v] {
                        in_closure[v] = true;
                        closure.push(v);
                    }
                }
            }
        }

        Ok(Self {
            repr: Repr::Table {
                order,
                mul,
                inv: right_inv,
            },
        })
    }

    /// Number of elements `|G|`.
    #[inline]
    pub fn order(&self) -> usize {
        match &self.repr {
            Repr::Abelian { order, .. } | Repr::Table { order, .. } => *order,
        }
    }

    /// Moduli slice if this group uses the compact abelian representation.
    pub fn moduli(&self) -> Option<&[usize]> {
        match &self.repr {
            Repr::Abelian { moduli, .. } => Some(moduli),
            Repr::Table { .. } => None,
        }
    }

    /// Whether the group is commutative (`a * b == b * a` for all `a, b`).
    pub fn is_abelian(&self) -> bool {
        match &self.repr {
            Repr::Abelian { .. } => true,
            Repr::Table { order, mul, .. } => {
                let n = *order;
                for a in 0..n {
                    for b in (a + 1)..n {
                        if mul[a * n + b] != mul[b * n + a] {
                            return false;
                        }
                    }
                }
                true
            }
        }
    }

    /// Group product `a * b`.
    ///
    /// Panics if `a >= self.order()` or `b >= self.order()`.
    #[inline]
    pub fn mul(&self, a: usize, b: usize) -> usize {
        let n = self.order();
        assert!(a < n, "group element {a} out of range 0..{n}");
        assert!(b < n, "group element {b} out of range 0..{n}");
        match &self.repr {
            Repr::Abelian {
                moduli, strides, ..
            } => {
                let mut rem_a = a;
                let mut rem_b = b;
                let mut res = 0usize;
                for (&m, &s) in moduli.iter().zip(strides) {
                    let qa = rem_a / s;
                    rem_a %= s;
                    let qb = rem_b / s;
                    rem_b %= s;
                    let c = if qa >= m - qb { qa - (m - qb) } else { qa + qb };
                    res += c * s;
                }
                res
            }
            Repr::Table { order, mul, .. } => mul[a * *order + b] as usize,
        }
    }

    /// Group inverse `a^{-1}`.
    ///
    /// Panics if `a >= self.order()`.
    #[inline]
    pub fn inv(&self, a: usize) -> usize {
        let n = self.order();
        assert!(a < n, "group element {a} out of range 0..{n}");
        match &self.repr {
            Repr::Abelian {
                moduli, strides, ..
            } => {
                let mut rem = a;
                let mut res = 0usize;
                for (&m, &s) in moduli.iter().zip(strides) {
                    let q = rem / s;
                    rem %= s;
                    let c = if q == 0 { 0 } else { m - q };
                    res += c * s;
                }
                res
            }
            Repr::Table { inv, .. } => inv[a] as usize,
        }
    }

    /// Group power `a^{exp}` (supports negative exponents and `i64::MIN`).
    ///
    /// Panics if `a >= self.order()`.
    pub fn pow(&self, a: usize, exp: i64) -> usize {
        let n = self.order();
        assert!(a < n, "group element {a} out of range 0..{n}");
        let mut e: u64 = exp.unsigned_abs();
        let mut base = if exp < 0 { self.inv(a) } else { a };
        let mut acc = 0usize;
        while e > 0 {
            if (e & 1) != 0 {
                acc = self.mul(acc, base);
            }
            e >>= 1;
            if e > 0 {
                base = self.mul(base, base);
            }
        }
        acc
    }

    /// Multiplicative order of element `a` (smallest `k >= 1` with `a^k == 0`).
    ///
    /// Panics if `a >= self.order()`.
    pub fn element_order(&self, a: usize) -> usize {
        let n = self.order();
        assert!(a < n, "group element {a} out of range 0..{n}");
        match &self.repr {
            Repr::Abelian {
                moduli, strides, ..
            } => {
                let mut rem = a;
                let mut ord = 1usize;
                for (&m, &s) in moduli.iter().zip(strides) {
                    let q = rem / s;
                    rem %= s;
                    if q != 0 {
                        let coord_ord = m / gcd_usize(m, q);
                        ord = lcm_usize(ord, coord_ord);
                    }
                }
                ord
            }
            Repr::Table { .. } => {
                let mut cur = a;
                let mut k = 1usize;
                while cur != 0 {
                    cur = self.mul(cur, a);
                    k += 1;
                }
                k
            }
        }
    }

    /// Export the full row-major Cayley table `mul[a * order + b] = a * b`.
    pub fn to_mul_table(&self) -> Result<Vec<u32>, GraphError> {
        let n = self.order();
        if n > MAX_TABLE_ORDER {
            return Err(GraphError::Memory(format!(
                "group order {n} exceeds maximum table export order {MAX_TABLE_ORDER}"
            )));
        }
        match &self.repr {
            Repr::Table { mul, .. } => try_clone_slice(mul),
            Repr::Abelian { .. } => {
                let mut table = try_vec_with_capacity(n * n)?;
                for a in 0..n {
                    for b in 0..n {
                        table.push(self.mul(a, b) as u32);
                    }
                }
                Ok(table)
            }
        }
    }

    /// Partition of `0..order` into conjugacy classes `{ g * x * g^{-1} : g in G }`.
    ///
    /// Each class is sorted ascending, and classes are ordered by their smallest element.
    pub fn conjugacy_classes(&self) -> Vec<Vec<usize>> {
        let n = self.order();
        if self.is_abelian() {
            return (0..n).map(|x| vec![x]).collect();
        }
        let mut visited = vec![false; n];
        let mut classes = Vec::new();
        for x in 0..n {
            if visited[x] {
                continue;
            }
            let mut class = Vec::new();
            for g in 0..n {
                let conj = self.mul(self.mul(g, x), self.inv(g));
                if !visited[conj] {
                    visited[conj] = true;
                    class.push(conj);
                }
            }
            class.sort_unstable();
            classes.push(class);
        }
        classes
    }

    /// Return `true` iff `elems` (as a set of distinct elements in `0..order`)
    /// is a subgroup of `self`.
    pub fn is_subgroup(&self, elems: &[usize]) -> bool {
        self.validate_subgroup(elems).is_ok()
    }

    /// Return `true` iff `elems` (as a set of distinct elements in `0..order`)
    /// is a normal subgroup of `self`.
    pub fn is_normal_subgroup(&self, elems: &[usize]) -> bool {
        self.validate_normal_subgroup(elems).is_ok()
    }

    /// Validate that `elems` is a subgroup of `self`, returning its sorted elements.
    pub(crate) fn validate_subgroup(&self, elems: &[usize]) -> Result<Vec<usize>, GraphError> {
        let n = self.order();
        if elems.is_empty() {
            return Err(GraphError::Value("subgroup must be nonempty".to_owned()));
        }
        let mut sorted = try_clone_slice(elems)?;
        for &e in &sorted {
            if e >= n {
                return Err(GraphError::Index(format!(
                    "subgroup element {e} out of range 0..{n}"
                )));
            }
        }
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(GraphError::Index(
                "duplicate element in subgroup".to_owned(),
            ));
        }
        if sorted[0] != 0 {
            return Err(GraphError::Value(
                "subgroup must contain the identity element 0".to_owned(),
            ));
        }
        if !n.is_multiple_of(sorted.len()) {
            return Err(GraphError::Value(format!(
                "subset size {} does not divide group order {n}",
                sorted.len()
            )));
        }

        // Check closure under multiplication in O(|H| log^2 |H|) by greedily building
        // the subgroup generated by elements of `sorted` and verifying every product stays
        // inside `sorted`. If the finite right-closed set equals `sorted`, `sorted` is a subgroup.
        let k = sorted.len();
        let mut in_closed = try_vec_elem(false, k)?;
        let mut closed = try_vec_with_capacity(k)?;
        in_closed[0] = true; // sorted[0] == 0
        closed.push(0usize);
        let mut gens = Vec::new();
        let mut next_idx = 1usize;

        while closed.len() < k {
            while next_idx < k && in_closed[next_idx] {
                next_idx += 1;
            }
            if next_idx >= k {
                break;
            }
            let g = sorted[next_idx];
            gens.push(g);
            let mut cursor = 0usize;
            while cursor < closed.len() {
                let u = closed[cursor];
                cursor += 1;
                for &gen in &gens {
                    let v = self.mul(u, gen);
                    let Ok(pos) = sorted.binary_search(&v) else {
                        return Err(GraphError::Value(
                            "subset is not closed under group multiplication".to_owned(),
                        ));
                    };
                    if !in_closed[pos] {
                        in_closed[pos] = true;
                        closed.push(v);
                    }
                }
            }
        }

        Ok(sorted)
    }

    fn validate_normal_subgroup(&self, elems: &[usize]) -> Result<Vec<usize>, GraphError> {
        let sorted = self.validate_subgroup(elems)?;
        let n = self.order();

        // Check conjugation invariance for non-abelian groups.
        if !self.is_abelian() {
            for g in 0..n {
                let g_inv = self.inv(g);
                for &a in &sorted {
                    let conj = self.mul(self.mul(g, a), g_inv);
                    if sorted.binary_search(&conj).is_err() {
                        return Err(GraphError::Value(
                            "subgroup is not normal (not invariant under conjugation)".to_owned(),
                        ));
                    }
                }
            }
        }

        Ok(sorted)
    }

    /// Normalizer `N_G(H) = { g in G : g H g^{-1} = H }` (sorted ascending).
    ///
    /// Rejects subsets that are not subgroups of `self`.
    pub fn normalizer(&self, subgroup: &[usize]) -> Result<Vec<usize>, GraphError> {
        let sorted = self.validate_subgroup(subgroup)?;
        let n = self.order();
        if n > MAX_NORMAL_SUBGROUP_ORDER {
            return Err(GraphError::Memory(format!(
                "group order {n} exceeds maximum order {MAX_NORMAL_SUBGROUP_ORDER} for normalizer"
            )));
        }
        if self.is_abelian() || sorted.len() == 1 || sorted.len() == n {
            let mut all = try_vec_with_capacity(n)?;
            all.extend(0..n);
            return Ok(all);
        }
        let mut out = Vec::new();
        for g in 0..n {
            let g_inv = self.inv(g);
            if sorted.iter().all(|&h| {
                sorted
                    .binary_search(&self.mul(self.mul(g, h), g_inv))
                    .is_ok()
            }) {
                out.push(g);
            }
        }
        Ok(out)
    }

    /// Normal core `Core_G(H) = intersection_{g in G} g H g^{-1}` (sorted ascending).
    ///
    /// Rejects subsets that are not subgroups of `self`.
    pub fn core(&self, subgroup: &[usize]) -> Result<Vec<usize>, GraphError> {
        let sorted = self.validate_subgroup(subgroup)?;
        let n = self.order();
        if self.is_abelian() || sorted.len() == 1 || sorted.len() == n {
            return Ok(sorted);
        }
        let mut out = Vec::new();
        for &h in &sorted {
            let mut in_core = true;
            for g in 0..n {
                let conj = self.mul(self.mul(g, h), self.inv(g));
                if sorted.binary_search(&conj).is_err() {
                    in_core = false;
                    break;
                }
            }
            if in_core {
                out.push(h);
            }
        }
        Ok(out)
    }

    /// Enumerate all normal subgroups of `self`, sorted by `(order, elems)`.
    ///
    /// Returns `Err` if the total count exceeds `limit` (never truncates silently).
    pub fn normal_subgroups(&self, limit: usize) -> Result<Vec<Vec<usize>>, GraphError> {
        if limit == 0 {
            return Err(GraphError::Value(
                "normal subgroup count exceeds limit 0".to_owned(),
            ));
        }
        let n = self.order();
        if n > MAX_NORMAL_SUBGROUP_ORDER {
            return Err(GraphError::Memory(format!(
                "group order {n} exceeds maximum order {MAX_NORMAL_SUBGROUP_ORDER} for normal subgroup enumeration"
            )));
        }
        let words = n.div_ceil(64);
        let abelian = self.is_abelian();

        // Step 1: normal closures of single conjugacy classes (the join-irreducibles),
        // keeping their small generating sets so Step 2 computes C * A by BFS in
        // O(|C*A| * |gens(A)|) instead of O(|C| * |A|).
        let mut atom_seen: HashSet<Vec<u64>> = HashSet::new();
        let mut atoms: Vec<(Vec<u64>, Vec<usize>)> = Vec::new(); // (bits, generators)

        if abelian {
            let mut covered = try_vec_elem(false, n)?;
            covered[0] = true;
            for g in 1..n {
                if covered[g] {
                    continue;
                }
                let ord = self.element_order(g);
                let mut bits = try_vec_elem(0u64, words)?;
                let mut cur = 0usize;
                for step in 0..ord {
                    let w = cur >> 6;
                    let mask = 1u64 << (cur & 63);
                    bits[w] |= mask;
                    if step > 0 && gcd_usize(step, ord) == 1 {
                        covered[cur] = true;
                    }
                    cur = self.mul(cur, g);
                }
                if atom_seen.insert(bits.clone()) {
                    if atoms.len() >= limit {
                        return Err(GraphError::Value(format!(
                            "normal subgroup count exceeds limit {limit}"
                        )));
                    }
                    atoms.push((bits, vec![g]));
                }
            }
        } else {
            for class in self.conjugacy_classes() {
                if class.len() == 1 && class[0] == 0 {
                    continue;
                }
                let mut bits = try_vec_elem(0u64, words)?;
                let mut elems = Vec::new();
                bits[0] |= 1;
                elems.push(0usize);
                for &c in &class {
                    let w = c >> 6;
                    let mask = 1u64 << (c & 63);
                    if (bits[w] & mask) == 0 {
                        bits[w] |= mask;
                        elems.push(c);
                    }
                }
                let mut cursor = 0usize;
                while cursor < elems.len() {
                    let u = elems[cursor];
                    cursor += 1;
                    for &c in &class {
                        let v = self.mul(u, c);
                        let w = v >> 6;
                        let mask = 1u64 << (v & 63);
                        if (bits[w] & mask) == 0 {
                            bits[w] |= mask;
                            elems.push(v);
                        }
                    }
                }
                if atom_seen.insert(bits.clone()) {
                    if atoms.len() >= limit {
                        return Err(GraphError::Value(format!(
                            "normal subgroup count exceeds limit {limit}"
                        )));
                    }
                    atoms.push((bits, class));
                }
            }
        }

        // Step 2: close under pairwise joins C * A = <C, gens(A)>.
        let mut trivial_bits = try_vec_elem(0u64, words)?;
        trivial_bits[0] = 1;
        let mut seen: HashSet<Vec<u64>> = HashSet::new();
        seen.insert(trivial_bits.clone());
        let mut subgroups: Vec<(Vec<u64>, Vec<usize>)> = vec![(trivial_bits, vec![0usize])];

        // Seed with all atoms first (every atom is already a valid normal subgroup).
        for (atom_bits, _) in &atoms {
            if seen.insert(atom_bits.clone()) {
                if subgroups.len() >= limit {
                    return Err(GraphError::Value(format!(
                        "normal subgroup count exceeds limit {limit}"
                    )));
                }
                let mut elems = Vec::new();
                for (wi, &word) in atom_bits.iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        elems.push((wi << 6) + tz);
                        w &= w - 1;
                    }
                }
                subgroups.push((atom_bits.clone(), elems));
            }
        }

        let mut cursor = 1usize; // skip {0}; all {0} * atom are already seeded above
        while cursor < subgroups.len() {
            let (cur_bits, cur_elems) = (subgroups[cursor].0.clone(), subgroups[cursor].1.clone());
            cursor += 1;
            for (atom_bits, atom_gens) in &atoms {
                // Skip if atom <= cur or cur <= atom (both joins are already known).
                if atom_bits
                    .iter()
                    .zip(&cur_bits)
                    .all(|(&a, &c)| (a & !c) == 0)
                    || cur_bits.iter().zip(atom_bits).all(|(&c, &a)| (c & !a) == 0)
                {
                    continue;
                }
                let mut prod_bits = cur_bits.clone();
                let mut prod_elems = cur_elems.clone();
                let mut q = 0usize;
                while q < prod_elems.len() {
                    let u = prod_elems[q];
                    q += 1;
                    for &gen in atom_gens {
                        let v = self.mul(u, gen);
                        let w = v >> 6;
                        let mask = 1u64 << (v & 63);
                        if (prod_bits[w] & mask) == 0 {
                            prod_bits[w] |= mask;
                            prod_elems.push(v);
                        }
                    }
                }
                if seen.insert(prod_bits.clone()) {
                    if subgroups.len() >= limit {
                        return Err(GraphError::Value(format!(
                            "normal subgroup count exceeds limit {limit}"
                        )));
                    }
                    subgroups.push((prod_bits, prod_elems));
                }
            }
        }

        let mut result: Vec<Vec<usize>> = subgroups
            .into_iter()
            .map(|(_, mut elems)| {
                elems.sort_unstable();
                elems
            })
            .collect();
        result.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
        Ok(result)
    }

    /// Form the quotient group `G / N` and canonical projection `proj: G -> G/N`.
    ///
    /// Cosets are indexed by ascending minimum element so `N` (containing `0`)
    /// is always the identity `0` in `G / N`. Rejects non-normal subgroups.
    pub fn quotient(&self, normal: &[usize]) -> Result<(FiniteGroup, Vec<usize>), GraphError> {
        let sorted = self.validate_normal_subgroup(normal)?;
        let n = self.order();
        let q_order = n / sorted.len();
        if q_order > MAX_TABLE_ORDER {
            return Err(GraphError::Memory(format!(
                "quotient group order {q_order} exceeds maximum table order {MAX_TABLE_ORDER}"
            )));
        }

        let mut proj = try_vec_elem(usize::MAX, n)?;
        let mut reps = try_vec_with_capacity(q_order)?;
        for x in 0..n {
            if proj[x] != usize::MAX {
                continue;
            }
            let cid = reps.len();
            reps.push(x);
            for &h in &sorted {
                proj[self.mul(x, h)] = cid;
            }
        }
        debug_assert_eq!(reps.len(), q_order);

        let mut q_mul = try_vec_with_capacity(q_order * q_order)?;
        for &ra in &reps {
            for &rb in &reps {
                q_mul.push(proj[self.mul(ra, rb)] as u32);
            }
        }
        let mut q_inv = try_vec_with_capacity(q_order)?;
        for &ra in &reps {
            q_inv.push(proj[self.inv(ra)] as u32);
        }

        Ok((
            FiniteGroup {
                repr: Repr::Table {
                    order: q_order,
                    mul: q_mul,
                    inv: q_inv,
                },
            },
            proj,
        ))
    }
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn lcm_usize(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd_usize(a, b)).saturating_mul(b)
    }
}
