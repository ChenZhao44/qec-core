//! Bit-packed GF(2) linear algebra for quantum error correction:
//!
//! - [`bits`]: word-level (`u64`) bit operations.
//! - [`BitVec`]: owned bit-packed vector.
//! - [`BitMat`]: dense row-major bit-packed binary matrix with RREF, rank,
//!   right kernel, coset reduction, syndrome checking, square solving,
//!   logical quotient basis, and canonical CSS logical bases.
//! - [`SparseBinaryMatrix`]: dual CSC/CSR sparse binary matrix.
//! - [`ColumnEliminator`]: column-at-a-time incremental Gaussian elimination
//!   (Forward LU or Full Gauss-Jordan) for ordered statistics decoding,
//!   cluster exact solves, and span tracking.

pub mod bitmat;
pub mod bits;
mod bitvec;
mod eliminator;
mod error;
mod sparse;

pub use bitmat::{pack, reduce_in_place, words_for, BitMat};
pub use bitvec::BitVec;
pub use eliminator::{ColumnEliminator, Pushed, Reduction};
pub use error::Gf2Error;
pub use sparse::SparseBinaryMatrix;
