//! Bit-packed GF(2) linear algebra for quantum error correction:
//!
//! - [`bits`]: word-level (`u64`) bit helpers (`bits::words_for`, XOR, scans).
//! - [`BitVec`]: owned bit-packed vector.
//! - [`BitMat`]: dense row-major bit-packed binary matrix with RREF, rank,
//!   right kernel, coset reduction, syndrome checking, square solving,
//!   logical quotient basis, and canonical CSS logical bases.
//! - [`SparseBinaryMatrix`]: dual CSC/CSR sparse binary matrix.
//! - [`ColumnEliminator`]: column-at-a-time incremental Gaussian elimination
//!   (Forward LU or Full Gauss-Jordan) for ordered statistics decoding,
//!   cluster exact solves, and span tracking.
//!
//! # Byte & duplicate-index conventions
//!
//! Constructors intentionally preserve the conventions of their QEC callers:
//! - [`BitMat::from_dense`], [`BitMat::try_from_dense`], and [`pack`] reduce
//!   each byte modulo 2 (LSB: `b & 1`).
//! - [`BitVec::from_bytes`] and [`SparseBinaryMatrix::syndrome`] treat any
//!   nonzero byte as `1`.
//! - [`SparseBinaryMatrix::from_dense`] strictly requires every entry to be
//!   `0` or `1`, returning [`Gf2Error::Value`] otherwise.
//! - [`BitMat::from_supports`], [`BitMat::try_from_supports`],
//!   [`BitMat::try_from_csr`], [`ColumnEliminator::push_column`], and
//!   [`ColumnEliminator::set_target`] cancel duplicate indices modulo 2 (XOR).
//! - [`BitVec::from_ones`] is idempotent on duplicate indices (sets the bit).
//! - [`SparseBinaryMatrix::from_columns`], [`SparseBinaryMatrix::from_csr`],
//!   and [`SparseBinaryMatrix::from_csc`] reject duplicate entries with
//!   [`Gf2Error::Index`].

#![forbid(unsafe_code)]

pub mod bitmat;
pub mod bits;
mod bitvec;
mod eliminator;
mod error;
mod sparse;

pub use bitmat::{pack, reduce_in_place, BitMat};
pub use bitvec::BitVec;
pub use eliminator::{ColumnEliminator, Pushed, Reduction};
pub use error::Gf2Error;
pub use sparse::SparseBinaryMatrix;
