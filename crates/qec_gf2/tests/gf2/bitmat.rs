use qec_gf2::{pack, reduce_in_place, BitMat, Gf2Error};

use crate::common::{naive_rank, random_dense, Rng};

fn steane() -> BitMat {
    let h = [
        [1, 0, 0, 1, 1, 0, 1],
        [0, 1, 0, 1, 0, 1, 1],
        [0, 0, 1, 0, 1, 1, 1u8],
    ];
    let flat: Vec<u8> = h.iter().flatten().copied().collect();
    BitMat::from_dense(3, 7, &flat)
}

#[test]
fn steane_rank_kernel_and_logicals() {
    let h = steane();
    assert_eq!(h.rank(), 3);
    let k = h.kernel();
    assert_eq!(k.nrows, 4);
    assert!(h.is_orthogonal(&k).unwrap());
    assert_eq!(h.zero_syndrome(&k).unwrap(), vec![true; 4]);

    let (lx, lz) = BitMat::css_logicals(&h, &h).unwrap();
    assert_eq!((lx.nrows, lx.ncols), (1, 7));
    assert_eq!((lz.nrows, lz.ncols), (1, 7));
    assert!(lx.is_orthogonal(&h).unwrap());
    assert!(lz.is_orthogonal(&h).unwrap());
    assert_eq!(lx.matmul_transpose(&lz).unwrap(), BitMat::identity(1));

    let basis = BitMat::logical_basis(&h, &h).unwrap();
    assert_eq!(basis.nrows, 1);
    assert!(basis.is_orthogonal(&h).unwrap());
}

#[test]
fn rowspace_membership_and_pack() {
    let h = steane();
    let (r, p) = h.rref();
    let mut v = h.row(0).to_vec();
    for (dst, &src) in v.iter_mut().zip(h.row(2)) {
        *dst ^= src;
    }
    assert!(reduce_in_place(&mut v, &r, &p));

    let mut e = pack(&[1, 0, 0, 0, 0, 0, 0], 7);
    assert!(!reduce_in_place(&mut e, &r, &p));
}

#[test]
fn wide_matrix_crosses_word_boundaries() {
    let n = 200;
    let mut m = BitMat::zeros(3, n);
    m.set(0, 5);
    m.set(0, 130);
    m.set(1, 130);
    m.set(1, 199);
    m.set(2, 5);
    m.set(2, 199);
    assert_eq!(m.rank(), 2);
    let k = m.kernel();
    assert_eq!(k.nrows, n - 2);
    assert!(m.is_orthogonal(&k).unwrap());
    assert_eq!(k.rank(), n - 2);
}

#[test]
fn empty_and_degenerate_shapes() {
    for (r, c) in [(0, 0), (0, 5), (5, 0), (0, 130), (130, 0)] {
        let m = BitMat::zeros(r, c);
        assert_eq!(m.rank(), 0);
        let (rr, piv) = m.rref();
        assert_eq!((rr.nrows, rr.ncols), (0, c));
        assert!(piv.is_empty());
        let k = m.kernel();
        assert_eq!((k.nrows, k.ncols), (c, c));
        assert_eq!(k, BitMat::identity(c));
    }
    let empty_sq = BitMat::zeros(0, 0);
    let rhs = BitMat::zeros(0, 3);
    assert_eq!(empty_sq.solve_square(&rhs).unwrap(), BitMat::zeros(0, 3));
}

#[test]
fn random_rref_kernel_and_solve_square() {
    let mut rng = Rng::new(42);
    for &(rows, cols) in &[(1, 1), (7, 13), (30, 64), (65, 129), (40, 195)] {
        let dense = random_dense(&mut rng, rows, cols, 1, 3);
        let flat: Vec<u8> = dense.iter().flatten().copied().collect();
        let m = BitMat::from_dense(rows, cols, &flat);
        assert_eq!(m.rank(), naive_rank(&dense));
        let (r, piv) = m.rref();
        assert_eq!(r.nrows, piv.len());
        // Pivot columns form identity block in RREF.
        for (i, &p) in piv.iter().enumerate() {
            for j in 0..r.nrows {
                assert_eq!(r.get(j, p), i == j);
            }
        }
        // Every original row lies in RREF rowspace.
        for i in 0..m.nrows {
            let mut row = m.row(i).to_vec();
            assert!(reduce_in_place(&mut row, &r, &piv));
        }
        let k = m.kernel();
        assert_eq!(k.nrows, cols - piv.len());
        assert_eq!(k.rank(), k.nrows);
        assert!(m.is_orthogonal(&k).unwrap());
    }

    // Random invertible square matrices (lower * upper with ones on diagonal).
    for &n in &[1usize, 5, 64, 65, 130] {
        let mut l = BitMat::identity(n);
        let mut u = BitMat::identity(n);
        for i in 0..n {
            for j in 0..i {
                if rng.chance(1, 3) {
                    l.set(i, j);
                }
            }
            for j in (i + 1)..n {
                if rng.chance(1, 3) {
                    u.set(i, j);
                }
            }
        }
        let a = l.matmul(&u).unwrap();
        let b_dense = random_dense(&mut rng, n, 7, 1, 2);
        let b_flat: Vec<u8> = b_dense.iter().flatten().copied().collect();
        let b = BitMat::from_dense(n, 7, &b_flat);
        let x = a.solve_square(&b).unwrap();
        assert_eq!(a.matmul(&x).unwrap(), b);
    }
}

#[test]
fn css_logicals_for_toric_code() {
    // [[8, 2, 2]] L=2 toric code (4 X checks, 4 Z checks, 8 qubits, rank 3 each, k=2).
    let hx = BitMat::from_supports(
        8,
        &[
            vec![0, 1, 4, 6],
            vec![0, 1, 5, 7],
            vec![2, 3, 4, 6],
            vec![2, 3, 5, 7],
        ],
    );
    let hz = BitMat::from_supports(
        8,
        &[
            vec![0, 2, 4, 5],
            vec![1, 3, 4, 5],
            vec![0, 2, 6, 7],
            vec![1, 3, 6, 7],
        ],
    );
    assert!(hx.is_orthogonal(&hz).unwrap());
    let (lx, lz) = BitMat::css_logicals(&hx, &hz).unwrap();
    assert_eq!((lx.nrows, lz.nrows), (2, 2));
    assert!(lx.is_orthogonal(&hz).unwrap());
    assert!(lz.is_orthogonal(&hx).unwrap());
    assert_eq!(lx.matmul_transpose(&lz).unwrap(), BitMat::identity(2));
}

#[test]
fn error_paths_are_reported() {
    assert!(matches!(
        BitMat::try_from_dense(2, 3, &[0, 1, 0]),
        Err(Gf2Error::Shape(_))
    ));
    assert!(matches!(
        BitMat::try_from_supports(3, &[vec![0, 3]]),
        Err(Gf2Error::Index(_))
    ));
    // Singular matrix.
    let sing = BitMat::from_dense(2, 2, &[1, 1, 1, 1]);
    let rhs = BitMat::identity(2);
    assert!(matches!(
        sing.solve_square(&rhs),
        Err(Gf2Error::Singular(_))
    ));
    // Non-orthogonal CSS pair.
    let hx = BitMat::from_dense(1, 3, &[1, 0, 0]);
    let hz = BitMat::from_dense(1, 3, &[1, 0, 0]);
    assert!(matches!(
        BitMat::css_logicals(&hx, &hz),
        Err(Gf2Error::Value(_))
    ));
}
