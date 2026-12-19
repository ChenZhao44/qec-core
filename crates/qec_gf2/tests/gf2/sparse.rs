use qec_gf2::{BitVec, Gf2Error, SparseBinaryMatrix};

use crate::common::{multiply, naive_rank, random_column_weight, Rng};

fn small() -> Vec<Vec<u8>> {
    vec![vec![1, 1, 0, 0], vec![0, 1, 1, 0], vec![0, 0, 1, 1]]
}

#[test]
fn dense_constructor_indexes_rows_and_columns() {
    let h = SparseBinaryMatrix::from_dense(&small()).unwrap();
    assert_eq!((h.rows(), h.cols(), h.nnz()), (3, 4, 6));
    assert_eq!(h.column(1), &[0, 1]);
    assert_eq!(h.column(3), &[2]);
    assert_eq!(h.row(1), &[1, 2]);
    assert_eq!(h.to_dense(), small());
    assert_eq!(h.rank(), 3);
}

#[test]
fn csr_and_csc_constructors_agree_with_dense() {
    let dense = SparseBinaryMatrix::from_dense(&small()).unwrap();
    let csr = SparseBinaryMatrix::from_csr(3, 4, &[0, 2, 4, 6], &[0, 1, 1, 2, 2, 3]).unwrap();
    let csc = SparseBinaryMatrix::from_csc(3, 4, &[0, 1, 3, 5, 6], &[0, 0, 1, 1, 2, 2]).unwrap();
    let columns =
        SparseBinaryMatrix::from_columns(3, vec![vec![0], vec![1, 0], vec![2, 1], vec![2]])
            .unwrap();
    assert_eq!(csr, dense);
    assert_eq!(csc, dense);
    assert_eq!(columns, dense);
}

#[test]
fn constructors_reject_bad_shapes() {
    assert!(matches!(
        SparseBinaryMatrix::from_dense(&[vec![1u8, 0], vec![1]]),
        Err(Gf2Error::Shape(_))
    ));
    assert!(matches!(
        SparseBinaryMatrix::from_csr(2, 2, &[0, 1, 2], &[0, 2]),
        Err(Gf2Error::Index(_))
    ));
    assert!(matches!(
        SparseBinaryMatrix::from_csr(2, 2, &[0, 1], &[0]),
        Err(Gf2Error::Shape(_))
    ));
    assert!(matches!(
        SparseBinaryMatrix::from_columns(2, vec![vec![0, 0]]),
        Err(Gf2Error::Index(_))
    ));
    assert!(matches!(
        SparseBinaryMatrix::from_dense(&[vec![2u8]]),
        Err(Gf2Error::Value(_))
    ));
}

#[test]
fn syndrome_matches_dense_product() {
    let mut rng = Rng::new(21);
    let h = random_column_weight(&mut rng, 30, 80, 3);
    let sparse = SparseBinaryMatrix::from_dense(&h).unwrap();
    for _ in 0..10 {
        let e: Vec<u8> = (0..80).map(|_| u8::from(rng.chance(1, 8))).collect();
        assert_eq!(sparse.syndrome(&e), multiply(&h, &e));
        assert_eq!(
            sparse.mul_bitvec(&BitVec::from_bytes(&e)).to_bytes(),
            multiply(&h, &e)
        );
    }
    assert_eq!(sparse.rank(), naive_rank(&h));
}

#[test]
fn sparse_rank_matches_bitmat_for_tall_wide_and_empty_shapes() {
    let mut rng = Rng::new(99);
    // Explicitly test both 0x0 and 0x10 empty-row shapes via from_columns.
    for (rows, cols) in [(0usize, 0usize), (0, 10), (10, 0)] {
        let sparse = SparseBinaryMatrix::from_columns(rows, vec![Vec::new(); cols]).unwrap();
        assert_eq!((sparse.rows(), sparse.cols()), (rows, cols));
        let bm = sparse.to_bitmat();
        assert_eq!(sparse.rank(), 0);
        assert_eq!(sparse.rank(), bm.rank(), "shape=({rows}, {cols})");
        assert_eq!(bm.to_sparse().unwrap(), sparse);
    }
    for (rows, cols, wt) in [(150, 20, 4), (20, 150, 4), (70, 70, 5), (128, 64, 3)] {
        let h = random_column_weight(&mut rng, rows, cols, wt);
        let sparse = SparseBinaryMatrix::from_dense(&h).unwrap();
        assert_eq!((sparse.rows(), sparse.cols()), (rows, cols));
        let bm = sparse.to_bitmat();
        assert_eq!(sparse.rank(), bm.rank(), "shape=({rows}, {cols})");
        assert_eq!(bm.to_sparse().unwrap(), sparse);
    }
}
