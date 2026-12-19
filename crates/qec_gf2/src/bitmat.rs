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

fn try_vec_with_capacity<T>(cap: usize, label: &str) -> Result<Vec<T>, Gf2Error> {
    let mut out = Vec::new();
    out.try_reserve_exact(cap)
        .map_err(|_| Gf2Error::Memory(format!("failed to allocate {cap} elements for {label}")))?;
    Ok(out)
}

fn try_vec_filled<T: Clone>(len: usize, value: T, label: &str) -> Result<Vec<T>, Gf2Error> {
    let mut out = try_vec_with_capacity(len, label)?;
    out.resize(len, value);
    Ok(out)
}

fn validate_csr_indptr(nrows: usize, indptr: &[usize], indices_len: usize) -> Result<(), Gf2Error> {
    let expected_indptr = nrows.checked_add(1).ok_or_else(|| {
        Gf2Error::Shape(format!("row count {nrows} overflows index pointer length"))
    })?;
    if indptr.len() != expected_indptr {
        return Err(Gf2Error::Shape(format!(
            "index pointer has length {}, expected {expected_indptr}",
            indptr.len(),
        )));
    }
    if indptr[0] != 0 || indptr[nrows] != indices_len || indptr.windows(2).any(|w| w[0] > w[1]) {
        return Err(Gf2Error::Shape(
            "index pointer must rise monotonically from 0 to the number of indices".to_string(),
        ));
    }
    Ok(())
}

/// Maximum single-matrix byte size accepted by fallible [`BitMat::try_zeros`]
/// (4 GiB). Prevents virtual-memory overcommitting platforms (such as macOS) from
/// accepting multi-TiB allocations and triggering SIGKILL during zero-fill.
const MAX_TRY_ZEROS_BYTES: u64 = 4u64 << 30;

/// Maximum combined dense peak byte budget enforced by
/// [`BitMat::css_logicals`] and [`BitMat::css_logicals_from_csr`] (8 GiB),
/// checked up front and re-checked once `n_fz` and the actual `k` are known.
const MAX_CSS_LOGICALS_BYTES: u64 = 8u64 << 30;

fn check_css_logicals_budget(
    nrows_x: usize,
    nrows_z: usize,
    ncols: usize,
    hx_fz_cols: usize,
    k_est: usize,
) -> Result<(), Gf2Error> {
    let word_bytes = std::mem::size_of::<Word>() as u64;
    let checked_mat_bytes = |rows: usize, cols: usize, label: &str| -> Result<u64, Gf2Error> {
        let row_bytes = (bits::words_for(cols) as u64)
            .checked_mul(word_bytes)
            .ok_or_else(|| {
                Gf2Error::Memory(format!("row width {cols} exceeds addressable memory"))
            })?;
        let bytes = (rows as u64).checked_mul(row_bytes).ok_or_else(|| {
            Gf2Error::Memory(format!(
                "{label} dimensions ({rows} x {cols}) exceed addressable memory"
            ))
        })?;
        if bytes > MAX_TRY_ZEROS_BYTES {
            return Err(Gf2Error::Memory(format!(
                "{label} ({rows} x {cols}, {bytes} bytes) exceeds {MAX_TRY_ZEROS_BYTES}-byte limit"
            )));
        }
        Ok(bytes)
    };

    let hx_bytes = checked_mat_bytes(nrows_x, ncols, "css_logicals Hx")?;
    let hz_bytes = checked_mat_bytes(nrows_z, ncols, "css_logicals Hz")?;
    let hx_fz_bytes = checked_mat_bytes(nrows_x, hx_fz_cols, "css_logicals Hx_FZ")?;
    let out_one_bytes = checked_mat_bytes(k_est, ncols, "css_logicals output")?;
    let out_both_bytes = out_one_bytes
        .checked_mul(2)
        .ok_or_else(|| Gf2Error::Memory("css_logicals output exceeds memory budget".to_string()))?;
    let scratch_per_col = (4 * std::mem::size_of::<usize>() + 2) as u64;
    let scratch_bytes = (ncols as u64).checked_mul(scratch_per_col).ok_or_else(|| {
        Gf2Error::Memory("css_logicals scratch exceeds memory budget".to_string())
    })?;

    // Cover Hx, Hz, working RREF copy Rz, restricted Hx_FZ, (Lx, Lz), and index scratch.
    let total_bytes = hx_bytes
        .checked_add(hz_bytes)
        .and_then(|b| b.checked_add(hz_bytes))
        .and_then(|b| b.checked_add(hx_fz_bytes))
        .and_then(|b| b.checked_add(out_both_bytes))
        .and_then(|b| b.checked_add(scratch_bytes))
        .ok_or_else(|| Gf2Error::Memory("css_logicals total memory exceeds budget".to_string()))?;
    if total_bytes > MAX_CSS_LOGICALS_BYTES {
        return Err(Gf2Error::Memory(format!(
            "css_logicals dense peak footprint ({total_bytes} bytes) exceeds {MAX_CSS_LOGICALS_BYTES}-byte limit"
        )));
    }
    Ok(())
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

    /// Fallibly allocate an `nrows x ncols` zero matrix, returning
    /// [`Gf2Error::Shape`] on `usize` dimension overflow or [`Gf2Error::Memory`]
    /// if the packed buffer exceeds the 4 GiB fallible single-matrix cap or the
    /// allocator rejects the reservation (best-effort below the cap on
    /// overcommitting operating systems).
    pub fn try_zeros(nrows: usize, ncols: usize) -> Result<Self, Gf2Error> {
        let words = bits::words_for(ncols);
        let len = nrows
            .checked_mul(words)
            .ok_or_else(|| Gf2Error::Shape(format!("dimensions {nrows} x {ncols} overflow")))?;
        let bytes = (len as u64)
            .checked_mul(std::mem::size_of::<Word>() as u64)
            .ok_or_else(|| {
                Gf2Error::Memory(format!(
                    "BitMat ({nrows} x {ncols}) exceeds addressable memory"
                ))
            })?;
        if bytes > MAX_TRY_ZEROS_BYTES {
            return Err(Gf2Error::Memory(format!(
                "BitMat ({nrows} x {ncols}, {bytes} bytes) exceeds {MAX_TRY_ZEROS_BYTES}-byte limit"
            )));
        }
        let data = try_vec_filled(len, 0u64, "BitMat")?;
        Ok(BitMat {
            nrows,
            ncols,
            words,
            data,
        })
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
        let words = m.words;
        for (row, dst) in buf.chunks_exact(ncols).zip(m.data.chunks_exact_mut(words)) {
            bits::pack_row_lsb(row, dst);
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
        validate_csr_indptr(nrows, indptr, indices.len())?;
        let mut m = BitMat::try_zeros(nrows, ncols)?;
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

    /// Fallibly export as canonical sorted CSR arrays `(indptr, indices)` with explicit 1s only.
    pub fn try_to_csr_parts(&self) -> Result<(Vec<usize>, Vec<usize>), Gf2Error> {
        let indptr_len = self.nrows.checked_add(1).ok_or_else(|| {
            Gf2Error::Shape(format!(
                "row count {} overflows index pointer length",
                self.nrows
            ))
        })?;
        let mut indptr = try_vec_with_capacity(indptr_len, "CSR indptr")?;
        let mut total_nnz = 0usize;
        indptr.push(0);
        for r in 0..self.nrows {
            total_nnz = total_nnz
                .checked_add(self.row_weight(r) as usize)
                .ok_or_else(|| Gf2Error::Shape("CSR nnz count overflows usize".to_string()))?;
            indptr.push(total_nnz);
        }
        let mut indices = try_vec_with_capacity(total_nnz, "CSR indices")?;
        for r in 0..self.nrows {
            indices.extend(bits::iter_ones(self.row(r)));
        }
        Ok((indptr, indices))
    }

    /// Export as canonical sorted CSR arrays `(indptr, indices)` with explicit 1s only.
    pub fn to_csr_parts(&self) -> (Vec<usize>, Vec<usize>) {
        self.try_to_csr_parts()
            .expect("BitMat CSR export allocation failed")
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
        SparseBinaryMatrix::from_sorted_columns(self.nrows, columns)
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
    ///
    /// Returns [`Gf2Error::Shape`] on mismatched column counts or [`Gf2Error::Memory`]
    /// if the packed output exceeds the fallible allocation cap.
    pub fn matmul_transpose(&self, other: &BitMat) -> Result<BitMat, Gf2Error> {
        if self.ncols != other.ncols {
            return Err(Gf2Error::Shape(format!(
                "column count mismatch: {} != {}",
                self.ncols, other.ncols
            )));
        }
        let mut out = BitMat::try_zeros(self.nrows, other.nrows)?;
        for i in 0..self.nrows {
            let a = self.row(i);
            for j in 0..other.nrows {
                if bits::dot_parity(a, other.row(j)) {
                    out.set(i, j);
                }
            }
        }
        Ok(out)
    }

    /// Compute `self @ other (mod 2)` where `self` is `(m, k)` and `other` is `(k, n)`.
    ///
    /// Returns [`Gf2Error::Shape`] on incompatible dimensions or [`Gf2Error::Memory`]
    /// if the packed output exceeds the fallible allocation cap.
    pub fn matmul(&self, other: &BitMat) -> Result<BitMat, Gf2Error> {
        if self.ncols != other.nrows {
            return Err(Gf2Error::Shape(format!(
                "incompatible shapes for matmul: ({}, {}) and ({}, {})",
                self.nrows, self.ncols, other.nrows, other.ncols
            )));
        }
        let mut out = BitMat::try_zeros(self.nrows, other.ncols)?;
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
        if self.nrows == 0 || self.ncols == 0 {
            return Ok(vec![true; vecs.nrows]);
        }
        Ok((0..vecs.nrows)
            .map(|i| {
                let x = vecs.row(i);
                (0..self.nrows).all(|j| !bits::dot_parity(self.row(j), x))
            })
            .collect())
    }

    /// Split a `(r, 2n)` symplectic matrix `[X | Z]` into `(X, Z)` each of shape `(r, n)`.
    fn split_symplectic_halves(&self) -> Result<(BitMat, BitMat), Gf2Error> {
        if !self.ncols.is_multiple_of(2) {
            return Err(Gf2Error::Shape(format!(
                "symplectic matrix must have even column count 2n, got {}",
                self.ncols
            )));
        }
        let n = self.ncols / 2;
        let mut x = BitMat::try_zeros(self.nrows, n)?;
        let mut z = BitMat::try_zeros(self.nrows, n)?;
        if self.nrows == 0 || n == 0 {
            return Ok((x, z));
        }
        let hw = x.words;
        let left_keep = !trailing_mask(n);
        let shift_w = n / WORD_BITS;
        let shift_b = n % WORD_BITS;
        for r in 0..self.nrows {
            let src = self.row(r);
            let dst_x = x.row_mut(r);
            dst_x.copy_from_slice(&src[..hw]);
            dst_x[hw - 1] &= left_keep;

            let dst_z = z.row_mut(r);
            if shift_b == 0 {
                dst_z.copy_from_slice(&src[shift_w..shift_w + hw]);
            } else {
                let inv = WORD_BITS - shift_b;
                for (k, slot) in dst_z.iter_mut().enumerate() {
                    let lo = src[shift_w + k] >> shift_b;
                    let hi = src.get(shift_w + k + 1).copied().unwrap_or(0) << inv;
                    *slot = lo | hi;
                }
            }
        }
        Ok((x, z))
    }

    /// Concatenate `(X, Z)` each of shape `(r, n)` horizontally into `[X | Z]` of shape `(r, 2n)`.
    fn merge_symplectic_halves(x: &BitMat, z: &BitMat) -> Result<BitMat, Gf2Error> {
        debug_assert_eq!(x.nrows, z.nrows);
        debug_assert_eq!(x.ncols, z.ncols);
        let nrows = x.nrows;
        let n = x.ncols;
        let mut out = BitMat::try_zeros(nrows, n * 2)?;
        if nrows == 0 || n == 0 {
            return Ok(out);
        }
        let hw = x.words;
        let shift_w = n / WORD_BITS;
        let shift_b = n % WORD_BITS;
        for r in 0..nrows {
            let src_x = x.row(r);
            let src_z = z.row(r);
            let dst = out.row_mut(r);
            dst[..hw].copy_from_slice(src_x);
            if shift_b == 0 {
                dst[shift_w..shift_w + hw].copy_from_slice(src_z);
            } else {
                let inv = WORD_BITS - shift_b;
                for (k, &w) in src_z.iter().enumerate() {
                    dst[shift_w + k] |= w << shift_b;
                    let carry = w >> inv;
                    if carry != 0 {
                        dst[shift_w + k + 1] |= carry;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Binary symplectic inner product matrix between rows of `self` `(r_u, 2n)` and `other` `(r_v, 2n)`:
    /// `out[i, j] = (u_x[i] . v_z[j] + u_z[i] . v_x[j]) mod 2`.
    pub fn symplectic_product(&self, other: &BitMat) -> Result<BitMat, Gf2Error> {
        if self.ncols != other.ncols {
            return Err(Gf2Error::Shape(format!(
                "symplectic width mismatch: {} != {}",
                self.ncols, other.ncols
            )));
        }
        let (ux, uz) = self.split_symplectic_halves()?;
        let (vx, vz) = other.split_symplectic_halves()?;
        let mut out = BitMat::try_zeros(self.nrows, other.nrows)?;
        if self.nrows == 0 || other.nrows == 0 || ux.ncols == 0 {
            return Ok(out);
        }
        for i in 0..self.nrows {
            let xa = ux.row(i);
            let xb = uz.row(i);
            for j in 0..other.nrows {
                if bits::dot_parity(xa, vz.row(j)) ^ bits::dot_parity(xb, vx.row(j)) {
                    out.set(i, j);
                }
            }
        }
        Ok(out)
    }

    /// Greedy symplectic Gram-Schmidt over GF(2) on a non-degenerate `2k x 2n` basis,
    /// returning canonical dual pairs `(Lx, Lz)` each of shape `(k, 2n)` satisfying
    /// `Lx @ Lambda @ Lx^T == 0`, `Lz @ Lambda @ Lz^T == 0`, and `Lx @ Lambda @ Lz^T == I_k`.
    pub fn symplectic_gram_schmidt(&self) -> Result<(BitMat, BitMat), Gf2Error> {
        let (mut qa, mut qb) = self.split_symplectic_halves()?;
        let m = self.nrows;
        let n = qa.ncols;
        if !m.is_multiple_of(2) {
            return Err(Gf2Error::Value(
                "Logical quotient symplectic form is degenerate".to_string(),
            ));
        }
        let k = m / 2;
        if k == 0 {
            return Ok((
                BitMat::try_zeros(0, self.ncols)?,
                BitMat::try_zeros(0, self.ncols)?,
            ));
        }
        let mut lx_a = BitMat::try_zeros(k, n)?;
        let mut lx_b = BitMat::try_zeros(k, n)?;
        let mut lz_a = BitMat::try_zeros(k, n)?;
        let mut lz_b = BitMat::try_zeros(k, n)?;
        let mut pool: Vec<usize> = (0..m).collect();
        for pair in 0..k {
            let x = pool.remove(0);
            let partner_pos = pool.iter().position(|&c| {
                bits::dot_parity(qa.row(x), qb.row(c)) ^ bits::dot_parity(qb.row(x), qa.row(c))
            });
            let Some(pos) = partner_pos else {
                return Err(Gf2Error::Value(
                    "Logical quotient symplectic form is degenerate".to_string(),
                ));
            };
            let z = pool.remove(pos);
            lx_a.row_mut(pair).copy_from_slice(qa.row(x));
            lx_b.row_mut(pair).copy_from_slice(qb.row(x));
            lz_a.row_mut(pair).copy_from_slice(qa.row(z));
            lz_b.row_mut(pair).copy_from_slice(qb.row(z));
            for &c in &pool {
                let ip_z =
                    bits::dot_parity(qa.row(c), qb.row(z)) ^ bits::dot_parity(qb.row(c), qa.row(z));
                let ip_x =
                    bits::dot_parity(qa.row(c), qb.row(x)) ^ bits::dot_parity(qb.row(c), qa.row(x));
                if ip_z {
                    qa.xor_rows(x, c, 0);
                    qb.xor_rows(x, c, 0);
                }
                if ip_x {
                    qa.xor_rows(z, c, 0);
                    qb.xor_rows(z, c, 0);
                }
            }
        }
        Ok((
            Self::merge_symplectic_halves(&lx_a, &lx_b)?,
            Self::merge_symplectic_halves(&lz_a, &lz_b)?,
        ))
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

    /// In-place forward row echelon elimination, returning the rank.
    fn rank_in_place(&mut self) -> usize {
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
            for i in (r + 1)..self.nrows {
                if self.data[i * self.words + wi] & bit != 0 {
                    self.xor_rows(r, i, wi);
                }
            }
            r += 1;
        }
        r
    }

    pub fn rank(&self) -> usize {
        if self.nrows == 0 || self.ncols == 0 {
            return 0;
        }
        self.clone().rank_in_place()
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
        let mut a = self.clone();
        let mut b = rhs.clone();
        let aw = a.words;
        let bw = b.words;
        // Forward elimination into upper triangular form with 1s on the diagonal.
        for c in 0..n {
            let wi = c >> 6;
            let bit = 1u64 << (c & 63);
            let Some(p) = (c..n).find(|&i| a.data[i * aw + wi] & bit != 0) else {
                return Err(Gf2Error::Singular(
                    "matrix is singular over GF(2)".to_string(),
                ));
            };
            if p != c {
                a.swap_rows(c, p);
                b.swap_rows(c, p);
            }
            if c + 1 < n {
                let (a_top, a_bot) = a.data.split_at_mut((c + 1) * aw);
                let a_piv = &a_top[c * aw..(c + 1) * aw];
                let (b_top, b_bot) = b.data.split_at_mut((c + 1) * bw);
                let b_piv = &b_top[c * bw..(c + 1) * bw];
                for k in 0..(n - c - 1) {
                    let a_dst = &mut a_bot[k * aw..(k + 1) * aw];
                    if a_dst[wi] & bit != 0 {
                        bits::xor_assign(&mut a_dst[wi..], &a_piv[wi..]);
                        if bw > 0 {
                            let b_dst = &mut b_bot[k * bw..(k + 1) * bw];
                            bits::xor_assign(b_dst, b_piv);
                        }
                    }
                }
            }
        }
        // Row-oriented backward substitution directly onto `b`: scan contiguous
        // set bits `j > i` of `a.row(i)` and XOR finalized `b.row(j)` into `b.row(i)`.
        if bw > 0 {
            for i in (0..n.saturating_sub(1)).rev() {
                let start = i + 1;
                let first_word = start >> 6;
                let first_mask = Word::MAX << (start & 63);
                let a_row = &a.data[i * aw..(i + 1) * aw];
                let (b_top, b_solved) = b.data.split_at_mut(start * bw);
                let b_dst = &mut b_top[i * bw..start * bw];
                for (wi, &raw_word) in a_row.iter().enumerate().skip(first_word) {
                    let mut w = if wi == first_word {
                        raw_word & first_mask
                    } else {
                        raw_word
                    };
                    while w != 0 {
                        let j = wi * WORD_BITS + w.trailing_zeros() as usize;
                        w &= w - 1;
                        let rel = j - start;
                        bits::xor_assign(b_dst, &b_solved[rel * bw..(rel + 1) * bw]);
                    }
                }
            }
        }
        Ok(b)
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
    /// materialization, and no `k x k` Gram matrix inversion). In addition to the
    /// pairing identities above, the returned bases depend only on
    /// `(rowspace(Hx), rowspace(Hz))` and satisfy `Lx|_{F_Z} = e_L` and
    /// `Lz|_{P_Z} = 0`, where `P_Z` and `F_Z = [0, n) \ P_Z` are the pivot and
    /// free columns of `rref(Hz)`.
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
        let k_lower = n.saturating_sub(hx.nrows).saturating_sub(hz.nrows);
        check_css_logicals_budget(hx.nrows, hz.nrows, n, 0, k_lower)?;

        // 1. RREF(Hz) -> pivot columns P_Z and free columns F_Z = [0, n) \ P_Z.
        let mut rz = BitMat::try_zeros(hz.nrows, n)?;
        rz.data.copy_from_slice(&hz.data);
        let pz = rz.rref_in_place();
        let mut fz_pos = try_vec_filled(n, usize::MAX, "css_logicals free index map")?;
        let mut is_pz = try_vec_filled(n, false, "css_logicals pivot mask")?;
        for &p in &pz {
            is_pz[p] = true;
        }
        let mut fz = try_vec_with_capacity(n - pz.len(), "css_logicals free columns")?;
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
        //    and compute RREF in place -> pivots Q_X (relative to F_Z) and L = F_Z \ Q_X.
        let k_lower_fz = n_fz.saturating_sub(hx.nrows);
        check_css_logicals_budget(hx.nrows, hz.nrows, n, n_fz, k_lower_fz)?;
        let mut hx_fz = BitMat::try_zeros(hx.nrows, n_fz)?;
        for r in 0..hx.nrows {
            for c in bits::iter_ones(hx.row(r)) {
                let rel = fz_pos[c];
                if rel != usize::MAX {
                    hx_fz.set(r, rel);
                }
            }
        }
        let qx_rel = hx_fz.rref_in_place();
        let mut is_qx_rel = try_vec_filled(n_fz, false, "css_logicals x-pivot mask")?;
        for &q in &qx_rel {
            is_qx_rel[q] = true;
        }
        let mut l_cols =
            try_vec_with_capacity(n_fz - qx_rel.len(), "css_logicals logical columns")?;
        let mut l_pos_in_n = try_vec_filled(n, usize::MAX, "css_logicals logical index map")?;
        let mut l_pos_in_fz = try_vec_filled(n_fz, usize::MAX, "css_logicals restricted map")?;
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
        check_css_logicals_budget(hx.nrows, hz.nrows, n, n_fz, k)?;
        let mut lx = BitMat::try_zeros(k, n)?;
        let mut lz = BitMat::try_zeros(k, n)?;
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
            for c_rel in bits::iter_ones(hx_fz.row(ri)) {
                let j = l_pos_in_fz[c_rel];
                if j != usize::MAX {
                    lz.set(j, q);
                }
            }
        }
        Ok((lx, lz))
    }

    /// Compute canonical dual CSS logical bases directly from CSR inputs, validating
    /// CSR structure and output memory budget before allocating dense bit-packed matrices.
    pub fn css_logicals_from_csr(
        nrows_x: usize,
        ncols: usize,
        indptr_x: &[usize],
        indices_x: &[usize],
        nrows_z: usize,
        indptr_z: &[usize],
        indices_z: &[usize],
    ) -> Result<(BitMat, BitMat), Gf2Error> {
        validate_csr_indptr(nrows_x, indptr_x, indices_x.len())?;
        validate_csr_indptr(nrows_z, indptr_z, indices_z.len())?;
        let k_lower = ncols.saturating_sub(nrows_x).saturating_sub(nrows_z);
        check_css_logicals_budget(nrows_x, nrows_z, ncols, 0, k_lower)?;
        let hxm = BitMat::try_from_csr(nrows_x, ncols, indptr_x, indices_x)?;
        let hzm = BitMat::try_from_csr(nrows_z, ncols, indptr_z, indices_z)?;
        BitMat::css_logicals(&hxm, &hzm)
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
    let len = buf.len().min(ncols);
    bits::pack_row_lsb(&buf[..len], &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn css_logicals_budget_enforces_peak_with_hx_fz_and_actual_k() {
        // Rank-deficient case: Hx=180k x 180k (3.77 GiB), Hz=90k x 180k (1.89 GiB).
        // Up-front lower bound (hx + 2*hz = 7.55 GiB) passes, but stage 2 adding hx_fz
        // (n_fz = 180k -> +3.77 GiB = 11.32 GiB) is rejected before allocation.
        assert!(check_css_logicals_budget(180_000, 90_000, 180_000, 0, 0).is_ok());
        assert!(matches!(
            check_css_logicals_budget(180_000, 90_000, 180_000, 180_000, 0),
            Err(Gf2Error::Memory(_))
        ));

        // Stage 2 passes (hx + 2*hz + hx_fz ~ 5.96 GiB), but stage 3 with actual
        // k = 160k (+5.96 GiB for Lx/Lz) is rejected before allocating Lx/Lz.
        assert!(check_css_logicals_budget(100_000, 60_000, 160_000, 160_000, 0).is_ok());
        assert!(matches!(
            check_css_logicals_budget(100_000, 60_000, 160_000, 160_000, 160_000),
            Err(Gf2Error::Memory(_))
        ));
    }
}
