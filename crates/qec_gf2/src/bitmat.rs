//! Bit-packed dense GF(2) matrices (row-major, 64 columns per word).
//!
//! Provides reduced row echelon form, rank, right kernel, coset reduction,
//! batch syndrome checks, square linear solves, logical quotient bases, and
//! canonical dual CSS logical operator bases. All operations are exact over GF(2).
//!
//! Trailing padding bits past `ncols` in each row's last word are always zero.

use crate::bits::{self, Word, WORD_BITS};
use crate::{Gf2Error, SparseBinaryMatrix};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitMat {
    nrows: usize,
    ncols: usize,
    /// Number of `u64` words per row.
    words: usize,
    data: Vec<Word>,
}

/// Mask covering the unused trailing bits (`>= ncols % 64`) of the final word
/// in a row of length `ncols`. Zero when `ncols` is a multiple of 64.
#[inline]
const fn trailing_mask(ncols: usize) -> Word {
    let tail = ncols % WORD_BITS;
    if tail == 0 {
        0
    } else {
        !((1u64 << tail) - 1)
    }
}

impl BitMat {
    /// Allocate an `nrows x ncols` zero matrix.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * words_for(ncols)` overflows `usize`.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        let words = bits::words_for(ncols);
        let len = nrows
            .checked_mul(words)
            .expect("BitMat dimensions overflow");
        BitMat {
            nrows,
            ncols,
            words,
            data: vec![0; len],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i);
        }
        m
    }

    /// Construct a `BitMat` from raw row-major packed words, validating length
    /// and that all trailing padding bits past `ncols` are zero.
    pub fn try_from_raw(nrows: usize, ncols: usize, data: Vec<Word>) -> Result<Self, Gf2Error> {
        let words = bits::words_for(ncols);
        let expected = nrows
            .checked_mul(words)
            .ok_or_else(|| Gf2Error::Shape(format!("dimensions {nrows} x {ncols} overflow")))?;
        if data.len() != expected {
            return Err(Gf2Error::Shape(format!(
                "raw word length {} does not match {nrows} x {ncols} ({expected} words)",
                data.len()
            )));
        }
        let mask = trailing_mask(ncols);
        if mask != 0 && words > 0 {
            for r in 0..nrows {
                if data[r * words + (words - 1)] & mask != 0 {
                    return Err(Gf2Error::Value(format!(
                        "row {r} has nonzero trailing padding bits past column {ncols}"
                    )));
                }
            }
        }
        Ok(BitMat {
            nrows,
            ncols,
            words,
            data,
        })
    }

    /// Build from a dense row-major byte buffer (each byte reduced mod 2 via `b & 1`).
    ///
    /// # Panics
    ///
    /// Panics if `buf.len() != nrows * ncols` or dimensions overflow.
    pub fn from_dense(nrows: usize, ncols: usize, buf: &[u8]) -> Self {
        Self::try_from_dense(nrows, ncols, buf).expect("invalid dense buffer length")
    }

    /// Checked dense constructor; validates `buf.len() == nrows * ncols` and
    /// reduces each byte modulo 2 (`b & 1`).
    pub fn try_from_dense(nrows: usize, ncols: usize, buf: &[u8]) -> Result<Self, Gf2Error> {
        let expected = nrows
            .checked_mul(ncols)
            .ok_or_else(|| Gf2Error::Shape(format!("dimensions {nrows} x {ncols} overflow")))?;
        if buf.len() != expected {
            return Err(Gf2Error::Shape(format!(
                "buffer length {} does not match {nrows} x {ncols}",
                buf.len()
            )));
        }
        let mut m = BitMat::zeros(nrows, ncols);
        if ncols == 0 {
            return Ok(m);
        }
        for r in 0..nrows {
            let row = &buf[r * ncols..(r + 1) * ncols];
            let base = r * m.words;
            for (c, &b) in row.iter().enumerate() {
                if b & 1 != 0 {
                    m.data[base + (c >> 6)] |= 1u64 << (c & 63);
                }
            }
        }
        Ok(m)
    }

    /// Build from rows given as lists of column indices (duplicates cancel mod 2).
    ///
    /// # Panics
    ///
    /// Panics if any column index is `>= ncols`.
    pub fn from_supports(ncols: usize, rows: &[Vec<usize>]) -> Self {
        Self::try_from_supports(ncols, rows).expect("column index out of range")
    }

    /// Checked sparse-row constructor (duplicates cancel mod 2).
    pub fn try_from_supports(ncols: usize, rows: &[Vec<usize>]) -> Result<Self, Gf2Error> {
        let mut m = BitMat::zeros(rows.len(), ncols);
        for (r, cols) in rows.iter().enumerate() {
            for &c in cols {
                if c >= ncols {
                    return Err(Gf2Error::Index(format!(
                        "column index {c} in row {r} out of range for {ncols} columns"
                    )));
                }
                m.flip(r, c);
            }
        }
        Ok(m)
    }

    /// Checked CSR constructor (duplicates within a row cancel mod 2).
    pub fn try_from_csr(
        nrows: usize,
        ncols: usize,
        indptr: &[usize],
        indices: &[usize],
    ) -> Result<Self, Gf2Error> {
        let words = bits::words_for(ncols);
        nrows
            .checked_mul(words)
            .ok_or_else(|| Gf2Error::Shape(format!("dimensions {nrows} x {ncols} overflow")))?;
        if indptr.len() != nrows + 1 {
            return Err(Gf2Error::Shape(format!(
                "index pointer has length {}, expected {}",
                indptr.len(),
                nrows + 1
            )));
        }
        if indptr[0] != 0
            || indptr[nrows] != indices.len()
            || indptr.windows(2).any(|w| w[0] > w[1])
        {
            return Err(Gf2Error::Shape(
                "index pointer must rise monotonically from 0 to the number of indices".to_string(),
            ));
        }
        let mut m = BitMat::zeros(nrows, ncols);
        for r in 0..nrows {
            for &c in &indices[indptr[r]..indptr[r + 1]] {
                if c >= ncols {
                    return Err(Gf2Error::Index(format!(
                        "column index {c} in row {r} out of range for {ncols} columns"
                    )));
                }
                m.flip(r, c);
            }
        }
        Ok(m)
    }

    /// Export as canonical sorted CSR arrays `(indptr, indices)` with explicit 1s only.
    pub fn to_csr_parts(&self) -> (Vec<usize>, Vec<usize>) {
        let mut indptr = Vec::with_capacity(self.nrows + 1);
        let mut total_nnz = 0usize;
        indptr.push(0);
        for r in 0..self.nrows {
            total_nnz += self.row_weight(r) as usize;
            indptr.push(total_nnz);
        }
        let mut indices = Vec::with_capacity(total_nnz);
        for r in 0..self.nrows {
            indices.extend(bits::iter_ones(self.row(r)));
        }
        (indptr, indices)
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn words(&self) -> usize {
        self.words
    }

    /// Underlying row-major packed word buffer (length `nrows * words`).
    #[inline]
    pub fn data(&self) -> &[Word] {
        &self.data
    }

    pub fn to_dense(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.nrows * self.ncols];
        for r in 0..self.nrows {
            let row = self.row(r);
            let dst = &mut out[r * self.ncols..(r + 1) * self.ncols];
            for c in bits::iter_ones(row) {
                debug_assert!(c < self.ncols, "trailing padding bit set in BitMat row {r}");
                dst[c] = 1;
            }
        }
        out
    }

    /// Convert to a dual CSC/CSR [`SparseBinaryMatrix`].
    pub fn to_sparse(&self) -> Result<SparseBinaryMatrix, Gf2Error> {
        let mut columns = vec![Vec::new(); self.ncols];
        for r in 0..self.nrows {
            for c in bits::iter_ones(self.row(r)) {
                columns[c].push(r);
            }
        }
        SparseBinaryMatrix::from_columns(self.nrows, columns)
    }

    /// Packed words of row `r`.
    ///
    /// # Panics
    ///
    /// Panics if `r >= self.nrows()`.
    #[inline]
    pub fn row(&self, r: usize) -> &[Word] {
        assert!(
            r < self.nrows,
            "row {r} out of range for {} rows",
            self.nrows
        );
        &self.data[r * self.words..(r + 1) * self.words]
    }

    /// Mutable packed words of row `r`. Callers must keep trailing padding
    /// bits past `self.ncols()` zero.
    ///
    /// # Panics
    ///
    /// Panics if `r >= self.nrows()`.
    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [Word] {
        assert!(
            r < self.nrows,
            "row {r} out of range for {} rows",
            self.nrows
        );
        let w = self.words;
        &mut self.data[r * w..(r + 1) * w]
    }

    /// Entry `(r, c)`.
    ///
    /// # Panics
    ///
    /// Panics if `r >= self.nrows()` or `c >= self.ncols()`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> bool {
        assert!(
            r < self.nrows && c < self.ncols,
            "index ({r}, {c}) out of range for {} x {}",
            self.nrows,
            self.ncols
        );
        (self.data[r * self.words + (c >> 6)] >> (c & 63)) & 1 == 1
    }

    /// Toggle entry `(r, c)`.
    ///
    /// # Panics
    ///
    /// Panics if `r >= self.nrows()` or `c >= self.ncols()`.
    #[inline]
    pub fn flip(&mut self, r: usize, c: usize) {
        assert!(
            r < self.nrows && c < self.ncols,
            "index ({r}, {c}) out of range for {} x {}",
            self.nrows,
            self.ncols
        );
        self.data[r * self.words + (c >> 6)] ^= 1u64 << (c & 63);
    }

    /// Set entry `(r, c)` to 1.
    ///
    /// # Panics
    ///
    /// Panics if `r >= self.nrows()` or `c >= self.ncols()`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize) {
        assert!(
            r < self.nrows && c < self.ncols,
            "index ({r}, {c}) out of range for {} x {}",
            self.nrows,
            self.ncols
        );
        self.data[r * self.words + (c >> 6)] |= 1u64 << (c & 63);
    }

    /// Set entry `(r, c)` to 0.
    ///
    /// # Panics
    ///
    /// Panics if `r >= self.nrows()` or `c >= self.ncols()`.
    #[inline]
    pub fn unset(&mut self, r: usize, c: usize) {
        assert!(
            r < self.nrows && c < self.ncols,
            "index ({r}, {c}) out of range for {} x {}",
            self.nrows,
            self.ncols
        );
        self.data[r * self.words + (c >> 6)] &= !(1u64 << (c & 63));
    }

    /// Swap rows `a` and `b`.
    ///
    /// # Panics
    ///
    /// Panics if `a >= self.nrows()` or `b >= self.nrows()`.
    pub fn swap_rows(&mut self, a: usize, b: usize) {
        assert!(
            a < self.nrows && b < self.nrows,
            "row swap ({a}, {b}) out of range for {} rows",
            self.nrows
        );
        if a == b || self.words == 0 {
            return;
        }
        let w = self.words;
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let (first, second) = self.data.split_at_mut(hi * w);
        first[lo * w..(lo + 1) * w].swap_with_slice(&mut second[..w]);
    }

    /// `row[dst] ^= row[src]`, restricted to words `>= from_word`.
    ///
    /// # Panics
    ///
    /// Panics if `src >= self.nrows()` or `dst >= self.nrows()`.
    #[inline]
    pub fn xor_rows(&mut self, src: usize, dst: usize, from_word: usize) {
        assert!(
            src < self.nrows && dst < self.nrows,
            "xor_rows ({src}, {dst}) out of range for {} rows",
            self.nrows
        );
        let w = self.words;
        if src == dst || from_word >= w {
            return;
        }
        if src < dst {
            let (a, b) = self.data.split_at_mut(dst * w);
            let s = &a[src * w..(src + 1) * w];
            let d = &mut b[..w];
            for k in from_word..w {
                d[k] ^= s[k];
            }
        } else {
            let (a, b) = self.data.split_at_mut(src * w);
            let d = &mut a[dst * w..(dst + 1) * w];
            let s = &b[..w];
            for k in from_word..w {
                d[k] ^= s[k];
            }
        }
    }

    /// Hamming weight of row `r`.
    ///
    /// # Panics
    ///
    /// Panics if `r >= self.nrows()`.
    pub fn row_weight(&self, r: usize) -> u32 {
        self.row(r).iter().map(|x| x.count_ones()).sum()
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> Self {
        let mut out = BitMat::zeros(self.ncols, self.nrows);
        for r in 0..self.nrows {
            for c in bits::iter_ones(self.row(r)) {
                out.set(c, r);
            }
        }
        out
    }

    /// Compute `self @ other^T (mod 2)` where `self` is `(m, k)` and `other` is `(n, k)`.
    pub fn matmul_transpose(&self, other: &BitMat) -> Result<BitMat, Gf2Error> {
        if self.ncols != other.ncols {
            return Err(Gf2Error::Shape(format!(
                "column count mismatch: {} != {}",
                self.ncols, other.ncols
            )));
        }
        let mut out = BitMat::zeros(self.nrows, other.nrows);
        for i in 0..self.nrows {
            let a = self.row(i);
            for j in 0..other.nrows {
                let b = other.row(j);
                let parity: u32 = a.iter().zip(b).map(|(x, y)| (x & y).count_ones()).sum();
                if parity & 1 == 1 {
                    out.set(i, j);
                }
            }
        }
        Ok(out)
    }

    /// Compute `self @ other (mod 2)` where `self` is `(m, k)` and `other` is `(k, n)`.
    pub fn matmul(&self, other: &BitMat) -> Result<BitMat, Gf2Error> {
        if self.ncols != other.nrows {
            return Err(Gf2Error::Shape(format!(
                "incompatible shapes for matmul: ({}, {}) and ({}, {})",
                self.nrows, self.ncols, other.nrows, other.ncols
            )));
        }
        let mut out = BitMat::zeros(self.nrows, other.ncols);
        for i in 0..self.nrows {
            let a = self.row(i);
            let dst = out.row_mut(i);
            for k in bits::iter_ones(a) {
                bits::xor_assign(dst, other.row(k));
            }
        }
        Ok(out)
    }

    /// Whether `self @ other^T == 0 (mod 2)`.
    pub fn is_orthogonal(&self, other: &BitMat) -> Result<bool, Gf2Error> {
        if self.ncols != other.ncols {
            return Err(Gf2Error::Shape(format!(
                "column count mismatch: {} != {}",
                self.ncols, other.ncols
            )));
        }
        if self.nrows == 0 || other.nrows == 0 || self.ncols == 0 {
            return Ok(true);
        }
        let mut nz: Vec<(usize, Word)> = Vec::new();
        for i in 0..self.nrows {
            nz.clear();
            for (wi, &w) in self.row(i).iter().enumerate() {
                if w != 0 {
                    nz.push((wi, w));
                }
            }
            if nz.is_empty() {
                continue;
            }
            for j in 0..other.nrows {
                let b = other.row(j);
                let mut parity_word: Word = 0;
                for &(wi, w) in &nz {
                    parity_word ^= w & b[wi];
                }
                if parity_word.count_ones() & 1 != 0 {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Batch syndrome check: for each row `v` of `vecs`, whether `self @ v == 0 (mod 2)`.
    pub fn zero_syndrome(&self, vecs: &BitMat) -> Result<Vec<bool>, Gf2Error> {
        if self.ncols != vecs.ncols {
            return Err(Gf2Error::Shape(format!(
                "column count mismatch: {} != {}",
                self.ncols, vecs.ncols
            )));
        }
        Ok((0..vecs.nrows)
            .map(|i| {
                let x = vecs.row(i);
                (0..self.nrows).all(|j| {
                    let parity: u32 = self
                        .row(j)
                        .iter()
                        .zip(x)
                        .map(|(a, b)| (a & b).count_ones())
                        .sum();
                    parity & 1 == 0
                })
            })
            .collect())
    }

    /// In-place full reduced row echelon form. Returns pivot columns; rows
    /// `[0, rank)` are the nonzero RREF rows, the rest are zero.
    pub fn rref_in_place(&mut self) -> Vec<usize> {
        let mut pivots = Vec::new();
        let mut r = 0usize;
        for c in 0..self.ncols {
            if r == self.nrows {
                break;
            }
            let wi = c >> 6;
            let bit = 1u64 << (c & 63);
            let mut p = None;
            for i in r..self.nrows {
                if self.data[i * self.words + wi] & bit != 0 {
                    p = Some(i);
                    break;
                }
            }
            let Some(p) = p else {
                continue;
            };
            self.swap_rows(r, p);
            for i in 0..self.nrows {
                if i != r && self.data[i * self.words + wi] & bit != 0 {
                    self.xor_rows(r, i, wi);
                }
            }
            pivots.push(c);
            r += 1;
        }
        pivots
    }

    /// Nonzero RREF rows and pivot columns of a copy of `self`.
    pub fn rref(&self) -> (BitMat, Vec<usize>) {
        let mut m = self.clone();
        let piv = m.rref_in_place();
        m.nrows = piv.len();
        m.data.truncate(piv.len() * m.words);
        (m, piv)
    }

    pub fn rank(&self) -> usize {
        self.clone().rref_in_place().len()
    }

    /// Basis of the right kernel `{v : self @ v = 0 (mod 2)}`, one basis vector per row.
    pub fn kernel(&self) -> BitMat {
        let (r, piv) = self.rref();
        let n = self.ncols;
        let mut is_piv = vec![false; n];
        for &p in &piv {
            is_piv[p] = true;
        }
        let free: Vec<usize> = (0..n).filter(|&c| !is_piv[c]).collect();
        let mut free_idx = vec![usize::MAX; n];
        for (i, &f) in free.iter().enumerate() {
            free_idx[f] = i;
        }
        let mut k = BitMat::zeros(free.len(), n);
        for (i, &f) in free.iter().enumerate() {
            k.set(i, f);
        }
        for (ri, &p) in piv.iter().enumerate() {
            for c in bits::iter_ones(r.row(ri)) {
                if c < n && free_idx[c] != usize::MAX {
                    k.flip(free_idx[c], p);
                }
            }
        }
        k
    }

    /// Solve `self @ X = rhs (mod 2)` for a square invertible binary matrix `self`.
    pub fn solve_square(&self, rhs: &BitMat) -> Result<BitMat, Gf2Error> {
        let n = self.nrows;
        if self.ncols != n || rhs.nrows != n {
            return Err(Gf2Error::Shape(format!(
                "incompatible shapes for solve_square: A=({}, {}), B=({}, {})",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            )));
        }
        let m = rhs.ncols;
        if n == 0 {
            return Ok(BitMat::zeros(0, m));
        }
        let mut aug = BitMat::zeros(n, n + m);
        for r in 0..n {
            for c in bits::iter_ones(self.row(r)) {
                aug.set(r, c);
            }
            for c in bits::iter_ones(rhs.row(r)) {
                aug.set(r, n + c);
            }
        }
        let pivots = aug.rref_in_place();
        if pivots.len() < n || pivots[n - 1] != n - 1 {
            return Err(Gf2Error::Singular(
                "matrix is singular over GF(2)".to_string(),
            ));
        }
        let mut sol = BitMat::zeros(n, m);
        for r in 0..n {
            for c in bits::iter_ones(aug.row(r)) {
                if c >= n {
                    sol.set(r, c - n);
                }
            }
        }
        Ok(sol)
    }

    /// Return rows of `self` that extend `rowspace(subspace)` to `rowspace(self) + rowspace(subspace)`.
    pub fn complement_basis(&self, subspace: &BitMat) -> Result<BitMat, Gf2Error> {
        if self.ncols != subspace.ncols {
            return Err(Gf2Error::Shape(format!(
                "column count mismatch: {} != {}",
                self.ncols, subspace.ncols
            )));
        }
        let n = self.ncols;
        if self.nrows == 0 {
            return Ok(BitMat::zeros(0, n));
        }
        let (r_sub, piv_sub) = subspace.rref();
        let mut work = self.clone();
        if !piv_sub.is_empty() {
            for r in 0..work.nrows {
                let row = work.row_mut(r);
                reduce_in_place(row, &r_sub, &piv_sub);
            }
        }
        let mut orig_idx: Vec<usize> = (0..work.nrows).collect();
        let mut chosen = Vec::new();
        let mut row = 0usize;
        for c in 0..n {
            if row == work.nrows {
                break;
            }
            let wi = c >> 6;
            let bit = 1u64 << (c & 63);
            let Some(piv) = (row..work.nrows).find(|&i| work.data[i * work.words + wi] & bit != 0)
            else {
                continue;
            };
            if piv != row {
                work.swap_rows(row, piv);
                orig_idx.swap(row, piv);
            }
            chosen.push(orig_idx[row]);
            for i in (row + 1)..work.nrows {
                if work.data[i * work.words + wi] & bit != 0 {
                    work.xor_rows(row, i, wi);
                }
            }
            row += 1;
        }
        let mut out = BitMat::zeros(chosen.len(), n);
        for (dst_r, &src_r) in chosen.iter().enumerate() {
            out.row_mut(dst_r).copy_from_slice(self.row(src_r));
        }
        Ok(out)
    }

    /// Reduced basis of the quotient `ker(h_check) / rowspace(h_stab)`.
    ///
    /// Validates the CSS orthogonality precondition `h_check @ h_stab^T == 0 (mod 2)`
    /// (equivalently `rowspace(h_stab) ⊆ ker(h_check)`), returning [`Gf2Error::Value`]
    /// if violated.
    pub fn logical_basis(h_check: &BitMat, h_stab: &BitMat) -> Result<BitMat, Gf2Error> {
        if h_check.ncols != h_stab.ncols {
            return Err(Gf2Error::Shape(format!(
                "column count mismatch: {} != {}",
                h_check.ncols, h_stab.ncols
            )));
        }
        if !h_check.is_orthogonal(h_stab)? {
            return Err(Gf2Error::Value(
                "H_check and H_stab are not orthogonal over GF(2): H_check @ H_stab^T != 0"
                    .to_string(),
            ));
        }
        let n = h_check.ncols;
        let (stab_rref, stab_pivots) = h_stab.rref();
        let mut ker = h_check.kernel();
        if ker.nrows == 0 {
            return Ok(BitMat::zeros(0, n));
        }
        if !stab_pivots.is_empty() {
            for r in 0..ker.nrows {
                reduce_in_place(ker.row_mut(r), &stab_rref, &stab_pivots);
            }
        }
        let (basis, _) = ker.rref();
        Ok(basis)
    }

    /// Canonical symplectic dual logical operator bases `(Lx, Lz)` for a CSS code `(Hx, Hz)`.
    ///
    /// Validates `Hx @ Hz^T == 0 (mod 2)` and returns `(Lx, Lz)` such that:
    /// - `Lx @ Hz^T == 0 (mod 2)`
    /// - `Lz @ Hx^T == 0 (mod 2)`
    /// - `Lx @ Lz^T == I_k (mod 2)`
    ///
    /// Uses the dual-complement RREF algorithm (two RREFs, zero dense kernel
    /// materialization, and no `k x k` Gram matrix inversion).
    pub fn css_logicals(hx: &BitMat, hz: &BitMat) -> Result<(BitMat, BitMat), Gf2Error> {
        if hx.ncols != hz.ncols {
            return Err(Gf2Error::Shape(format!(
                "Hx and Hz column counts differ: {} != {}",
                hx.ncols, hz.ncols
            )));
        }
        if !hx.is_orthogonal(hz)? {
            return Err(Gf2Error::Value(
                "Hx and Hz are not orthogonal over GF(2): Hx @ Hz^T != 0".to_string(),
            ));
        }
        let n = hx.ncols;
        if n == 0 {
            return Ok((BitMat::zeros(0, 0), BitMat::zeros(0, 0)));
        }

        // 1. RREF(Hz) -> pivot columns P_Z and free columns F_Z = [0, n) \ P_Z.
        let (rz, pz) = hz.rref();
        let mut is_pz = vec![false; n];
        for &p in &pz {
            is_pz[p] = true;
        }
        let mut fz = Vec::with_capacity(n - pz.len());
        let mut fz_pos = vec![usize::MAX; n];
        for (c, &piv) in is_pz.iter().enumerate() {
            if !piv {
                fz_pos[c] = fz.len();
                fz.push(c);
            }
        }
        let n_fz = fz.len();
        if n_fz == 0 {
            return Ok((BitMat::zeros(0, n), BitMat::zeros(0, n)));
        }

        // 2. Restrict Hx to F_Z (injective on rowspace(Hx) since rowspace(Hx) <= ker(Hz))
        //    and compute RREF -> pivots Q_X (relative to F_Z) and logical columns L = F_Z \ Q_X.
        let mut hx_fz = BitMat::zeros(hx.nrows, n_fz);
        for r in 0..hx.nrows {
            for c in bits::iter_ones(hx.row(r)) {
                let rel = fz_pos[c];
                if rel != usize::MAX {
                    hx_fz.set(r, rel);
                }
            }
        }
        let (rx, qx_rel) = hx_fz.rref();
        let mut is_qx_rel = vec![false; n_fz];
        for &q in &qx_rel {
            is_qx_rel[q] = true;
        }
        let mut l_cols = Vec::with_capacity(n_fz - qx_rel.len());
        let mut l_pos_in_n = vec![usize::MAX; n];
        let mut l_pos_in_fz = vec![usize::MAX; n_fz];
        for (rel, &is_q) in is_qx_rel.iter().enumerate() {
            if !is_q {
                let j = l_cols.len();
                let col = fz[rel];
                l_pos_in_n[col] = j;
                l_pos_in_fz[rel] = j;
                l_cols.push(col);
            }
        }
        let k = l_cols.len();
        if k == 0 {
            return Ok((BitMat::zeros(0, n), BitMat::zeros(0, n)));
        }

        // 3. Read off canonical dual logical pairs directly:
        //    - Lx[j] has 1 at L[j], Rz[:, L[j]] on P_Z, and 0 elsewhere in F_Z.
        //    - Lz[j] has 1 at L[j], Rx[:, L_rel[j]] on Q_X, and 0 on P_Z.
        let mut lx = BitMat::zeros(k, n);
        let mut lz = BitMat::zeros(k, n);
        for (j, &col) in l_cols.iter().enumerate() {
            lx.set(j, col);
            lz.set(j, col);
        }
        for (ri, &p) in pz.iter().enumerate() {
            for c in bits::iter_ones(rz.row(ri)) {
                let j = l_pos_in_n[c];
                if j != usize::MAX {
                    lx.set(j, p);
                }
            }
        }
        for (ri, &q_rel) in qx_rel.iter().enumerate() {
            let q = fz[q_rel];
            for c_rel in bits::iter_ones(rx.row(ri)) {
                let j = l_pos_in_fz[c_rel];
                if j != usize::MAX {
                    lz.set(j, q);
                }
            }
        }
        Ok((lx, lz))
    }
}

/// Reduce `v` (bit-packed, length `== rref.words()`) modulo the rowspace given by
/// RREF rows and their pivot columns. Returns `true` iff the residual is zero.
///
/// # Panics
///
/// Panics if `v.len() != rref.words()`, if `v` has nonzero trailing padding bits
/// past `rref.ncols()`, if `pivots.len() > rref.nrows()`, or if any pivot column
/// is `>= rref.ncols()`.
pub fn reduce_in_place(v: &mut [Word], rref: &BitMat, pivots: &[usize]) -> bool {
    assert_eq!(
        v.len(),
        rref.words,
        "packed vector word length {} does not match matrix words {}",
        v.len(),
        rref.words
    );
    let mask = trailing_mask(rref.ncols);
    if mask != 0 && !v.is_empty() {
        assert_eq!(
            v[v.len() - 1] & mask,
            0,
            "packed vector has nonzero trailing padding bits past column {}",
            rref.ncols
        );
    }
    assert!(
        pivots.len() <= rref.nrows,
        "more pivots ({}) than RREF rows ({})",
        pivots.len(),
        rref.nrows
    );
    for (i, &p) in pivots.iter().enumerate() {
        assert!(
            p < rref.ncols,
            "pivot column {p} out of range for {} columns",
            rref.ncols
        );
        if (v[p >> 6] >> (p & 63)) & 1 == 1 {
            let row = rref.row(i);
            bits::xor_assign(v, row);
        }
    }
    v.iter().all(|&x| x == 0)
}

/// Pack a dense byte slice (LSB per byte) into `bits::words_for(ncols)` `u64` words.
pub fn pack(buf: &[u8], ncols: usize) -> Vec<Word> {
    let mut out = vec![0u64; bits::words_for(ncols)];
    for (c, &b) in buf.iter().take(ncols).enumerate() {
        if b & 1 != 0 {
            out[c / WORD_BITS] |= 1u64 << (c % WORD_BITS);
        }
    }
    out
}
