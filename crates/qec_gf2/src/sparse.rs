use crate::bits;
use crate::{BitMat, BitVec, ColumnEliminator, Gf2Error, Reduction};

/// A sparse binary matrix kept in both compressed column and compressed row
/// form; every column's rows and every row's columns are ascending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseBinaryMatrix {
    rows: usize,
    cols: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<u32>,
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
}

impl SparseBinaryMatrix {
    /// Each column's row indices, in any order.
    pub fn from_columns(rows: usize, columns: Vec<Vec<usize>>) -> Result<Self, Gf2Error> {
        if rows > u32::MAX as usize || columns.len() > u32::MAX as usize {
            return Err(Gf2Error::Shape(format!(
                "a {rows} x {} matrix exceeds 32-bit indices",
                columns.len()
            )));
        }
        let cols = columns.len();
        let mut col_ptr = Vec::with_capacity(cols + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for (col, mut entries) in columns.into_iter().enumerate() {
            entries.sort_unstable();
            for (i, &row) in entries.iter().enumerate() {
                if row >= rows {
                    return Err(Gf2Error::Index(format!(
                        "row index {row} in column {col} is out of range for {rows} rows"
                    )));
                }
                if i > 0 && entries[i - 1] == row {
                    return Err(Gf2Error::Index(format!(
                        "row index {row} repeats in column {col}"
                    )));
                }
                row_idx.push(row as u32);
            }
            col_ptr.push(row_idx.len());
        }
        Self::finish_from_csc(rows, cols, col_ptr, row_idx)
    }

    /// Build from columns whose row indices are expected to be strictly ascending
    /// and `< rows` (validated in release builds without re-sorting).
    pub(crate) fn from_sorted_columns(
        rows: usize,
        columns: Vec<Vec<usize>>,
    ) -> Result<Self, Gf2Error> {
        if rows > u32::MAX as usize || columns.len() > u32::MAX as usize {
            return Err(Gf2Error::Shape(format!(
                "a {rows} x {} matrix exceeds 32-bit indices",
                columns.len()
            )));
        }
        let cols = columns.len();
        let total_nnz: usize = columns.iter().map(Vec::len).sum();
        let mut col_ptr = Vec::with_capacity(cols + 1);
        let mut row_idx = Vec::with_capacity(total_nnz);
        col_ptr.push(0);
        for (col, entries) in columns.into_iter().enumerate() {
            let mut prev: Option<usize> = None;
            for row in entries {
                if row >= rows {
                    return Err(Gf2Error::Index(format!(
                        "row index {row} in column {col} is out of range for {rows} rows"
                    )));
                }
                if let Some(p) = prev {
                    if row <= p {
                        return Err(Gf2Error::Index(format!(
                            "row index {row} in column {col} is not strictly ascending"
                        )));
                    }
                }
                prev = Some(row);
                row_idx.push(row as u32);
            }
            col_ptr.push(row_idx.len());
        }
        Self::finish_from_csc(rows, cols, col_ptr, row_idx)
    }

    fn finish_from_csc(
        rows: usize,
        cols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<u32>,
    ) -> Result<Self, Gf2Error> {
        let mut row_count = vec![0usize; rows + 1];
        for &row in &row_idx {
            row_count[row as usize + 1] += 1;
        }
        for r in 0..rows {
            row_count[r + 1] += row_count[r];
        }
        let row_ptr = row_count.clone();
        let mut col_idx = vec![0u32; row_idx.len()];
        let mut next = row_count;
        for col in 0..cols {
            for &row in &row_idx[col_ptr[col]..col_ptr[col + 1]] {
                col_idx[next[row as usize]] = col as u32;
                next[row as usize] += 1;
            }
        }
        Ok(Self {
            rows,
            cols,
            col_ptr,
            row_idx,
            row_ptr,
            col_idx,
        })
    }

    /// Rows of zeros and ones.
    pub fn from_dense<R: AsRef<[u8]>>(dense: &[R]) -> Result<Self, Gf2Error> {
        let cols = dense.first().map_or(0, |row| row.as_ref().len());
        let mut columns = vec![Vec::new(); cols];
        for (r, row) in dense.iter().enumerate() {
            let row = row.as_ref();
            if row.len() != cols {
                return Err(Gf2Error::Shape(format!(
                    "row {r} has length {}, expected {cols}",
                    row.len()
                )));
            }
            for (c, &value) in row.iter().enumerate() {
                match value {
                    0 => {}
                    1 => columns[c].push(r),
                    other => {
                        return Err(Gf2Error::Value(format!(
                            "entry ({r}, {c}) is {other}, expected 0 or 1"
                        )))
                    }
                }
            }
        }
        Self::from_sorted_columns(dense.len(), columns)
    }

    /// Compressed rows: row `r` holds `indices[indptr[r]..indptr[r + 1]]`.
    pub fn from_csr(
        rows: usize,
        cols: usize,
        indptr: &[usize],
        indices: &[usize],
    ) -> Result<Self, Gf2Error> {
        let mut columns = vec![Vec::new(); cols];
        for (row, entries) in compressed(rows, indptr, indices)?.into_iter().enumerate() {
            for &col in entries {
                if col >= cols {
                    return Err(Gf2Error::Index(format!(
                        "column index {col} in row {row} is out of range for {cols} columns"
                    )));
                }
                columns[col].push(row);
            }
        }
        Self::from_columns(rows, columns)
    }

    /// Compressed columns: column `c` holds `indices[indptr[c]..indptr[c + 1]]`.
    pub fn from_csc(
        rows: usize,
        cols: usize,
        indptr: &[usize],
        indices: &[usize],
    ) -> Result<Self, Gf2Error> {
        let columns = compressed(cols, indptr, indices)?
            .into_iter()
            .map(<[usize]>::to_vec)
            .collect();
        Self::from_columns(rows, columns)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// The ascending rows of column `col`.
    ///
    /// # Panics
    ///
    /// Panics if `col >= self.cols()`.
    #[inline]
    pub fn column(&self, col: usize) -> &[u32] {
        &self.row_idx[self.col_ptr[col]..self.col_ptr[col + 1]]
    }

    /// The ascending columns of row `row`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.rows()`.
    #[inline]
    pub fn row(&self, row: usize) -> &[u32] {
        &self.col_idx[self.row_ptr[row]..self.row_ptr[row + 1]]
    }

    /// `H e` for one byte per column, any nonzero byte treated as `1`.
    ///
    /// # Panics
    ///
    /// Panics if `error.len() != self.cols()`.
    pub fn syndrome(&self, error: &[u8]) -> Vec<u8> {
        assert_eq!(
            error.len(),
            self.cols,
            "error length does not match columns"
        );
        (0..self.rows)
            .map(|r| {
                self.row(r)
                    .iter()
                    .fold(0u8, |acc, &c| acc ^ u8::from(error[c as usize] != 0))
            })
            .collect()
    }

    /// Compute `H x` over GF(2).
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.cols()`.
    pub fn mul_bitvec(&self, x: &BitVec) -> BitVec {
        assert_eq!(x.len(), self.cols, "vector length does not match columns");
        let mut y = BitVec::zeros(self.rows);
        for c in x.iter_ones() {
            for &r in self.column(c) {
                bits::flip(y.words_mut(), r as usize);
            }
        }
        y
    }

    pub fn to_dense(&self) -> Vec<Vec<u8>> {
        let mut dense = vec![vec![0; self.cols]; self.rows];
        for (c, column) in (0..self.cols).map(|c| self.column(c)).enumerate() {
            for &r in column {
                dense[r as usize][c] = 1;
            }
        }
        dense
    }

    /// Convert to a bit-packed dense [`BitMat`].
    pub fn to_bitmat(&self) -> BitMat {
        let mut m = BitMat::zeros(self.rows, self.cols);
        for c in 0..self.cols {
            for &r in self.column(c) {
                m.set(r as usize, c);
            }
        }
        m
    }

    pub fn rank(&self) -> usize {
        if self.rows == 0 || self.cols == 0 {
            return 0;
        }
        let mut eliminator = ColumnEliminator::new(self.rows, Reduction::Forward);
        for c in 0..self.cols {
            if eliminator.rank() == self.rows {
                break;
            }
            eliminator.push_column(self.column(c));
        }
        eliminator.rank()
    }
}

fn compressed<'a>(
    major: usize,
    indptr: &[usize],
    indices: &'a [usize],
) -> Result<Vec<&'a [usize]>, Gf2Error> {
    if indptr.len() != major + 1 {
        return Err(Gf2Error::Shape(format!(
            "index pointer has length {}, expected {}",
            indptr.len(),
            major + 1
        )));
    }
    if indptr[0] != 0 || indptr[major] != indices.len() || indptr.windows(2).any(|w| w[0] > w[1]) {
        return Err(Gf2Error::Shape(
            "index pointer must rise from 0 to the number of indices".to_string(),
        ));
    }
    Ok(indptr.windows(2).map(|w| &indices[w[0]..w[1]]).collect())
}
