//! Column-at-a-time Gaussian elimination.
//!
//! Columns arrive one by one; each is reduced by the row operations recorded
//! so far and either becomes the next pivot or is found dependent on the
//! pivots before it. The pivots are therefore the greedy independent columns
//! of the push order, which is what ordered statistics decoding needs, and
//! elimination can stop as soon as a target vector enters their span.
//!
//! Rows are addressed by *position*: pivot `i` sits at position `i` and the
//! rows without pivots fill the positions from `rank` on. Pivot `i`'s row
//! operation adds position `i` to the positions in its mask, which under
//! forward reduction lie above `i`, so a column is reduced by visiting its
//! set positions below `rank` in ascending order. Choosing a pivot exchanges
//! two positions at or above `rank`, which every recorded mask and the
//! target follow.

use crate::bits::{self, Word};
use crate::BitVec;

/// How far pivots eliminate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// Below the pivot only (an LU factorization); solving back-substitutes.
    Forward,
    /// Above and below the pivot (Gauss-Jordan); a reduced dependent column
    /// is its coefficient vector over the pivots.
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pushed {
    /// The column is the pivot with this index.
    Pivot(usize),
    /// The column lies in the span of the earlier pivots.
    Dependent,
}

#[derive(Debug, Clone)]
pub struct ColumnEliminator {
    reduction: Reduction,
    rows: usize,
    /// Words per stored vector; at least `words_for(rows)`.
    stride: usize,
    rank: usize,
    position: Vec<usize>,
    row_at: Vec<usize>,
    /// Pivot `i`'s row operation mask, `stride` words each.
    /// Invariant: for `masks`, `upper`, `column`, `target`, and `scratch`, every bit at
    /// position `>= rows` (including words `words_for(rows)..stride`) is always zero.
    masks: Vec<Word>,
    /// Forward reduction: pivot `i`'s reduced column, set at `i` and below.
    upper: Vec<Word>,
    /// The last pushed column, reduced.
    column: Vec<Word>,
    /// Whether the most recently pushed column was dependent.
    last_pushed_dependent: bool,
    target: Vec<Word>,
    scratch: Vec<Word>,
}

impl ColumnEliminator {
    pub fn new(rows: usize, reduction: Reduction) -> Self {
        let mut eliminator = Self {
            reduction,
            rows: 0,
            stride: 0,
            rank: 0,
            position: Vec::new(),
            row_at: Vec::new(),
            masks: Vec::new(),
            upper: Vec::new(),
            column: Vec::new(),
            last_pushed_dependent: false,
            target: Vec::new(),
            scratch: Vec::new(),
        };
        eliminator.reset(rows);
        eliminator
    }

    /// Forgets every pivot and the target, keeping allocations.
    pub fn reset(&mut self, rows: usize) {
        self.rows = rows;
        self.stride = bits::words_for(rows);
        self.rank = 0;
        self.last_pushed_dependent = false;
        self.position.clear();
        self.position.extend(0..rows);
        self.row_at.clear();
        self.row_at.extend(0..rows);
        self.masks.clear();
        self.upper.clear();
        for vector in [&mut self.column, &mut self.target, &mut self.scratch] {
            vector.clear();
            vector.resize(self.stride, 0);
        }
    }

    /// Adds zero rows; earlier columns have no entries in them.
    ///
    /// # Panics
    ///
    /// Panics if `rows < self.rows()`.
    pub fn grow_rows(&mut self, rows: usize) {
        assert!(
            rows >= self.rows,
            "cannot shrink from {} to {rows} rows",
            self.rows
        );
        self.position.extend(self.rows..rows);
        self.row_at.extend(self.rows..rows);
        self.rows = rows;
        let needed = bits::words_for(rows);
        if needed > self.stride {
            let stride = needed.max(2 * self.stride);
            for stored in [&mut self.masks, &mut self.upper] {
                *stored = restride(stored, self.stride, stride);
            }
            self.stride = stride;
            for vector in [&mut self.column, &mut self.target, &mut self.scratch] {
                vector.resize(stride, 0);
            }
        }
    }

    pub fn reduction(&self) -> Reduction {
        self.reduction
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The row holding pivot `pivot`.
    ///
    /// # Panics
    ///
    /// Panics if `pivot >= self.rank()`.
    pub fn pivot_row(&self, pivot: usize) -> usize {
        assert!(
            pivot < self.rank,
            "pivot {pivot} out of range for rank {}",
            self.rank
        );
        self.row_at[pivot]
    }

    /// The last pushed column after reduction, by position. A dependent
    /// column is set only below `rank`.
    pub fn reduced(&self) -> &[Word] {
        &self.column[..bits::words_for(self.rows)]
    }

    /// Reduces the column with ones at `rows` (repeats cancel mod 2) and records it
    /// as the next pivot when it is independent of the earlier ones.
    ///
    /// # Panics
    ///
    /// Panics if any index in `rows` is `>= self.rows()`.
    pub fn push_column(&mut self, rows: &[u32]) -> Pushed {
        let used = bits::words_for(self.rows);
        let mut column = std::mem::take(&mut self.column);
        column[..used].fill(0);
        for &row in rows {
            let r = row as usize;
            assert!(
                r < self.rows,
                "row index {r} out of range for {} rows",
                self.rows
            );
            bits::flip(&mut column, self.position[r]);
        }
        self.apply(&mut column);
        let pushed = match bits::next_one(&column, self.rank, self.rows) {
            None => {
                self.last_pushed_dependent = true;
                Pushed::Dependent
            }
            Some(at) => {
                self.exchange(&mut column, self.rank, at);
                self.record(&column);
                self.last_pushed_dependent = false;
                Pushed::Pivot(self.rank - 1)
            }
        };
        self.column = column;
        pushed
    }

    /// Coefficients over the pivots of the last pushed column, which must
    /// have been [`Pushed::Dependent`].
    ///
    /// # Panics
    ///
    /// Panics if the most recent [`push_column`](Self::push_column) call did not
    /// return [`Pushed::Dependent`].
    pub fn last_coefficients(&mut self, coefficients: &mut BitVec) {
        assert!(
            self.last_pushed_dependent,
            "last_coefficients called when the last pushed column was not dependent"
        );
        let column = std::mem::take(&mut self.column);
        self.coefficients_of(&column, coefficients);
        self.column = column;
    }

    /// Sets the target to the vector with ones at `rows` (repeats cancel mod 2).
    ///
    /// # Panics
    ///
    /// Panics if any index in `rows` is `>= self.rows()`.
    pub fn set_target(&mut self, rows: &[u32]) {
        let used = bits::words_for(self.rows);
        let mut target = std::mem::take(&mut self.target);
        target[..used].fill(0);
        for &row in rows {
            let r = row as usize;
            assert!(
                r < self.rows,
                "target row index {r} out of range for {} rows",
                self.rows
            );
            bits::flip(&mut target, self.position[r]);
        }
        self.apply(&mut target);
        self.target = target;
    }

    /// Flips one row of the target.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.rows()`.
    pub fn flip_target_row(&mut self, row: usize) {
        assert!(
            row < self.rows,
            "target row index {row} out of range for {} rows",
            self.rows
        );
        let used = bits::words_for(self.rows);
        let mut unit = std::mem::take(&mut self.scratch);
        unit[..used].fill(0);
        bits::set(&mut unit, self.position[row]);
        self.apply(&mut unit);
        bits::xor_assign(&mut self.target[..used], &unit[..used]);
        self.scratch = unit;
    }

    /// Whether the target lies in the span of the pivots.
    pub fn target_in_span(&self) -> bool {
        debug_assert!(
            self.target[bits::words_for(self.rows)..]
                .iter()
                .all(|&w| w == 0),
            "target has nonzero words past active rows"
        );
        !bits::any_in(&self.target, self.rank, self.rows)
    }

    /// Coefficients over the pivots solving for the target's pivot rows.
    ///
    /// When [`target_in_span`](Self::target_in_span) is `true`, this is the
    /// unique solution over the pivots; when `false`, it solves only the
    /// pivot-row projection of the target.
    pub fn solve_target(&mut self, coefficients: &mut BitVec) {
        let target = std::mem::take(&mut self.target);
        self.coefficients_of(&target, coefficients);
        self.target = target;
    }

    /// Applies every recorded row operation to `vector`, by position.
    fn apply(&self, vector: &mut [Word]) {
        let used = bits::words_for(self.rows);
        let mut from = 0;
        while let Some(i) = bits::next_one(vector, from, self.rank) {
            let mask = &self.masks[i * self.stride..i * self.stride + used];
            match self.reduction {
                // Forward masks lie above `i`.
                Reduction::Forward => {
                    let first = (i + 1) / bits::WORD_BITS;
                    bits::xor_assign(&mut vector[first..used], &mask[first..]);
                }
                Reduction::Full => bits::xor_assign(&mut vector[..used], mask),
            }
            from = i + 1;
        }
    }

    /// Exchanges positions `a` and `b`, both at or above `rank`, everywhere.
    fn exchange(&mut self, column: &mut [Word], a: usize, b: usize) {
        if a == b {
            return;
        }
        let (row_a, row_b) = (self.row_at[a], self.row_at[b]);
        self.row_at.swap(a, b);
        self.position[row_a] = b;
        self.position[row_b] = a;
        let wa = a / bits::WORD_BITS;
        let ba = a % bits::WORD_BITS;
        let wb = b / bits::WORD_BITS;
        let bb = b % bits::WORD_BITS;
        if wa == wb {
            let xor_mask = (1u64 << ba) | (1u64 << bb);
            let swap_word = |w: &mut Word| {
                if ((*w >> ba) ^ (*w >> bb)) & 1 != 0 {
                    *w ^= xor_mask;
                }
            };
            swap_word(&mut column[wa]);
            swap_word(&mut self.target[wa]);
            for mask in self.masks.chunks_exact_mut(self.stride) {
                swap_word(&mut mask[wa]);
            }
        } else {
            let ma = 1u64 << ba;
            let mb = 1u64 << bb;
            let swap_pair = |words: &mut [Word]| {
                if ((words[wa] >> ba) ^ (words[wb] >> bb)) & 1 != 0 {
                    words[wa] ^= ma;
                    words[wb] ^= mb;
                }
            };
            swap_pair(column);
            swap_pair(&mut self.target);
            for mask in self.masks.chunks_exact_mut(self.stride) {
                swap_pair(mask);
            }
        }
    }

    /// Records the reduced `column`, set at position `rank`, as the next pivot.
    fn record(&mut self, column: &[Word]) {
        let r = self.rank;
        let used = bits::words_for(self.rows);
        let start = self.masks.len();
        self.masks.extend_from_slice(&column[..self.stride]);
        let mask = &mut self.masks[start..];
        bits::unset(mask, r);
        if self.reduction == Reduction::Forward {
            clear_below(mask, r);
            let upper_start = self.upper.len();
            self.upper.extend_from_slice(&column[..self.stride]);
            clear_from(&mut self.upper[upper_start..], r + 1);
        }
        if bits::get(&self.target, r) {
            let first = match self.reduction {
                Reduction::Forward => (r + 1) / bits::WORD_BITS,
                Reduction::Full => 0,
            };
            bits::xor_assign(
                &mut self.target[first..used],
                &self.masks[start + first..start + used],
            );
        }
        self.rank += 1;
    }

    /// Coefficients over the pivots for a reduced vector's pivot positions.
    fn coefficients_of(&mut self, reduced: &[Word], coefficients: &mut BitVec) {
        coefficients.resize(self.rank);
        coefficients.clear();
        let words = bits::words_for(self.rank);
        match self.reduction {
            Reduction::Full => {
                let out = coefficients.words_mut();
                out.copy_from_slice(&reduced[..words]);
                if let Some(last) = out.last_mut() {
                    let tail = self.rank % bits::WORD_BITS;
                    if tail != 0 {
                        *last &= (1 << tail) - 1;
                    }
                }
            }
            Reduction::Forward => {
                let mut y = std::mem::take(&mut self.scratch);
                y[..words].copy_from_slice(&reduced[..words]);
                let mut to = self.rank;
                while let Some(i) = last_one(&y, to) {
                    coefficients.set(i, true);
                    let upper = &self.upper[i * self.stride..];
                    bits::xor_assign(&mut y[..i / bits::WORD_BITS + 1], upper);
                    to = i;
                }
                self.scratch = y;
            }
        }
    }
}

/// The highest set bit below `to`.
fn last_one(words: &[Word], to: usize) -> Option<usize> {
    if to == 0 {
        return None;
    }
    let mut index = (to - 1) / bits::WORD_BITS;
    let tail = to % bits::WORD_BITS;
    let mut word = if tail == 0 {
        words[index]
    } else {
        words[index] & ((1 << tail) - 1)
    };
    loop {
        if word != 0 {
            return Some(index * bits::WORD_BITS + 63 - word.leading_zeros() as usize);
        }
        if index == 0 {
            return None;
        }
        index -= 1;
        word = words[index];
    }
}

/// Clears the bits below `bit`.
fn clear_below(words: &mut [Word], bit: usize) {
    let full = bit / bits::WORD_BITS;
    words[..full].fill(0);
    if !bit.is_multiple_of(bits::WORD_BITS) {
        words[full] &= Word::MAX << (bit % bits::WORD_BITS);
    }
}

/// Clears the bits at and above `bit`.
fn clear_from(words: &mut [Word], bit: usize) {
    let full = bits::words_for(bit);
    words[full..].fill(0);
    if !bit.is_multiple_of(bits::WORD_BITS) {
        words[bit / bits::WORD_BITS] &= (1 << (bit % bits::WORD_BITS)) - 1;
    }
}

fn restride(stored: &[Word], old: usize, new: usize) -> Vec<Word> {
    let count = stored.len().checked_div(old).unwrap_or(0);
    let mut out = vec![0; count * new];
    for (i, chunk) in stored.chunks_exact(old.max(1)).take(count).enumerate() {
        out[i * new..i * new + old].copy_from_slice(chunk);
    }
    out
}
