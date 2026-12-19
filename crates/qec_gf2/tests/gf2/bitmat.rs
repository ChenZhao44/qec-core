use qec_gf2::{pack, reduce_in_place, BitMat, Gf2Error, SparseBinaryMatrix};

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
    assert_eq!(k.nrows(), 4);
    assert!(h.is_orthogonal(&k).unwrap());
    assert_eq!(h.zero_syndrome(&k).unwrap(), vec![true; 4]);

    let (lx, lz) = BitMat::css_logicals(&h, &h).unwrap();
    assert_eq!((lx.nrows(), lx.ncols()), (1, 7));
    assert_eq!((lz.nrows(), lz.ncols()), (1, 7));
    assert!(lx.is_orthogonal(&h).unwrap());
    assert!(lz.is_orthogonal(&h).unwrap());
    assert_eq!(lx.matmul_transpose(&lz).unwrap(), BitMat::identity(1));

    let basis = BitMat::logical_basis(&h, &h).unwrap();
    assert_eq!(basis.nrows(), 1);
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
fn swap_rows_xor_rows_and_zero_syndrome() {
    let mut m = BitMat::zeros(3, 130);
    m.set(0, 1);
    m.set(0, 70);
    m.set(1, 70);
    m.set(1, 129);
    m.swap_rows(0, 1);
    assert!(m.get(0, 129) && !m.get(0, 1));
    assert!(m.get(1, 1) && !m.get(1, 129));
    // XOR row 0 into row 2 starting at word 1 (only bits >= 64 change).
    m.xor_rows(0, 2, 1);
    assert!(m.get(2, 70) && m.get(2, 129));
    assert_eq!(m.row_weight(2), 2);
    // XOR row 1 into row 2 from word 0.
    m.xor_rows(1, 2, 0);
    assert!(m.get(2, 1) && !m.get(2, 70) && m.get(2, 129));

    let h = steane();
    let mut vecs = BitMat::zeros(3, 7);
    // Row 0: zero vector -> zero syndrome.
    // Row 1: Steane codeword (all ones) -> zero syndrome.
    for c in 0..7 {
        vecs.set(1, c);
    }
    // Row 2: single error at qubit 0 -> nonzero syndrome.
    vecs.set(2, 0);
    assert_eq!(h.zero_syndrome(&vecs).unwrap(), vec![true, true, false]);
}

#[test]
fn sparse_and_bitmat_round_trip() {
    let mut rng = Rng::new(77);
    for &(rows, cols) in &[(0, 0), (0, 10), (5, 0), (12, 65), (30, 130)] {
        let dense = random_dense(&mut rng, rows, cols, 1, 4);
        let flat: Vec<u8> = dense.iter().flatten().copied().collect();
        let bm = BitMat::from_dense(rows, cols, &flat);
        let sp: SparseBinaryMatrix = bm.to_sparse().unwrap();
        assert_eq!(sp.rows(), rows);
        assert_eq!(sp.cols(), cols);
        assert_eq!(sp.to_bitmat(), bm);
        assert_eq!(sp.rank(), bm.rank());
    }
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
    assert_eq!(k.nrows(), n - 2);
    assert!(m.is_orthogonal(&k).unwrap());
    assert_eq!(k.rank(), n - 2);
}

#[test]
fn empty_and_degenerate_shapes() {
    for (r, c) in [(0, 0), (0, 5), (5, 0), (0, 130), (130, 0)] {
        let m = BitMat::zeros(r, c);
        assert_eq!(m.rank(), 0);
        let (rr, piv) = m.rref();
        assert_eq!((rr.nrows(), rr.ncols()), (0, c));
        assert!(piv.is_empty());
        let k = m.kernel();
        assert_eq!((k.nrows(), k.ncols()), (c, c));
        assert_eq!(k, BitMat::identity(c));
    }
    let empty_sq = BitMat::zeros(0, 0);
    let rhs = BitMat::zeros(0, 3);
    assert_eq!(empty_sq.solve_square(&rhs).unwrap(), BitMat::zeros(0, 3));

    // k = n CSS code (no stabilizers).
    let (lx, lz) = BitMat::css_logicals(&BitMat::zeros(0, 5), &BitMat::zeros(0, 5)).unwrap();
    assert_eq!((lx.nrows(), lz.nrows()), (5, 5));
    assert_eq!(lx.matmul_transpose(&lz).unwrap(), BitMat::identity(5));
}

#[test]
fn complement_basis_extends_subspace() {
    let mut rng = Rng::new(91);
    for &n in &[0usize, 1, 7, 64, 65, 129] {
        let sub_d = random_dense(&mut rng, n / 3, n, 1, 3);
        let spc_d = random_dense(&mut rng, (n / 2).max(1), n, 1, 3);
        let sub = BitMat::from_dense(
            sub_d.len(),
            n,
            &sub_d.iter().flatten().copied().collect::<Vec<_>>(),
        );
        let spc = BitMat::from_dense(
            spc_d.len(),
            n,
            &spc_d.iter().flatten().copied().collect::<Vec<_>>(),
        );
        let ext = spc.complement_basis(&sub).unwrap();
        // Build stacked [sub; spc] and [sub; ext] and verify identical rowspace rank and ext independence.
        let mut combined_rows = Vec::new();
        combined_rows.extend(sub_d.iter().flatten().copied());
        combined_rows.extend(spc_d.iter().flatten().copied());
        let combined = BitMat::from_dense(sub.nrows() + spc.nrows(), n, &combined_rows);
        let mut stacked_ext = sub.to_dense();
        stacked_ext.extend(ext.to_dense());
        let check = BitMat::from_dense(sub.nrows() + ext.nrows(), n, &stacked_ext);
        assert_eq!(sub.rank() + ext.nrows(), combined.rank());
        assert_eq!(check.rank(), combined.rank());
    }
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
        assert_eq!(r.nrows(), piv.len());
        for (i, &p) in piv.iter().enumerate() {
            for j in 0..r.nrows() {
                assert_eq!(r.get(j, p), i == j);
            }
        }
        for i in 0..m.nrows() {
            let mut row = m.row(i).to_vec();
            assert!(reduce_in_place(&mut row, &r, &piv));
        }
        let k = m.kernel();
        assert_eq!(k.nrows(), cols - piv.len());
        assert_eq!(k.rank(), k.nrows());
        assert!(m.is_orthogonal(&k).unwrap());
    }

    for &n in &[1usize, 5, 64, 65, 128, 129] {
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
fn random_css_logicals_and_logical_basis_across_word_boundaries() {
    let mut rng = Rng::new(105);
    for &n in &[0usize, 1, 8, 63, 64, 65, 127, 128, 129] {
        for _ in 0..4 {
            let rx = n / 4;
            let hx_d = random_dense(&mut rng, rx, n, 1, 4);
            let hx = BitMat::from_dense(rx, n, &hx_d.iter().flatten().copied().collect::<Vec<_>>());
            let ker_x = hx.kernel();
            let rz = ker_x.nrows() / 2;
            let coeffs_d = random_dense(&mut rng, rz, ker_x.nrows(), 1, 3);
            let coeffs = BitMat::from_dense(
                rz,
                ker_x.nrows(),
                &coeffs_d.iter().flatten().copied().collect::<Vec<_>>(),
            );
            let hz = coeffs.matmul(&ker_x).unwrap();

            let k_expected = n - hx.rank() - hz.rank();
            let (lx, lz) = BitMat::css_logicals(&hx, &hz).unwrap();
            assert_eq!((lx.nrows(), lx.ncols()), (k_expected, n));
            assert_eq!((lz.nrows(), lz.ncols()), (k_expected, n));
            assert!(lx.is_orthogonal(&hz).unwrap());
            assert!(lz.is_orthogonal(&hx).unwrap());
            assert_eq!(
                lx.matmul_transpose(&lz).unwrap(),
                BitMat::identity(k_expected)
            );

            // Verify independence modulo stabilizers in both sectors.
            let mut hx_lx_bytes = hx.to_dense();
            hx_lx_bytes.extend(lx.to_dense());
            let hx_lx = BitMat::from_dense(hx.nrows() + lx.nrows(), n, &hx_lx_bytes);
            assert_eq!(hx_lx.rank(), hx.rank() + k_expected);
            let mut hz_lz_bytes = hz.to_dense();
            hz_lz_bytes.extend(lz.to_dense());
            let hz_lz = BitMat::from_dense(hz.nrows() + lz.nrows(), n, &hz_lz_bytes);
            assert_eq!(hz_lz.rank(), hz.rank() + k_expected);

            // Dual-complement invariant: Lz has zero support on the pivot columns of Hz.
            let (_, pz) = hz.rref();
            for r in 0..k_expected {
                for &p in &pz {
                    assert!(!lz.get(r, p));
                }
            }

            // Also verify logical_basis on both sectors.
            let lb_x = BitMat::logical_basis(&hz, &hx).unwrap();
            assert_eq!(lb_x.nrows(), k_expected);
            assert!(lb_x.is_orthogonal(&hz).unwrap());
            let lb_z = BitMat::logical_basis(&hx, &hz).unwrap();
            assert_eq!(lb_z.nrows(), k_expected);
            assert!(lb_z.is_orthogonal(&hx).unwrap());
        }
    }
}

#[test]
fn css_logicals_for_toric_code() {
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
    assert_eq!((lx.nrows(), lz.nrows()), (2, 2));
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
    // Trailing padding bits in try_from_raw.
    assert!(matches!(
        BitMat::try_from_raw(1, 3, vec![1u64 << 3]),
        Err(Gf2Error::Value(_))
    ));
    assert!(matches!(
        BitMat::try_from_raw(2, 3, vec![0u64]),
        Err(Gf2Error::Shape(_))
    ));
    // Valid try_from_raw.
    let raw = BitMat::try_from_raw(1, 3, vec![0b101]).unwrap();
    assert_eq!(raw.to_dense(), vec![1, 0, 1]);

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

    // Non-orthogonal logical_basis (B1 regression).
    let hc = BitMat::from_dense(1, 4, &[1, 1, 0, 0]);
    let hs = BitMat::from_dense(1, 4, &[1, 0, 0, 0]);
    assert!(matches!(
        BitMat::logical_basis(&hc, &hs),
        Err(Gf2Error::Value(_))
    ));
}

#[test]
#[should_panic(expected = "trailing padding bits")]
fn reduce_in_place_rejects_trailing_bits() {
    let h = steane();
    let (r, p) = h.rref();
    let mut bad = vec![1u64 << 7];
    reduce_in_place(&mut bad, &r, &p);
}

#[test]
fn bitmat_csr_round_trip_and_errors() {
    let mut rng = Rng::new(314);
    for &(rows, cols) in &[(0, 0), (0, 7), (5, 0), (1, 1), (10, 64), (17, 130)] {
        let dense = random_dense(&mut rng, rows, cols, 1, 4);
        let flat: Vec<u8> = dense.iter().flatten().copied().collect();
        let bm = BitMat::from_dense(rows, cols, &flat);
        let (indptr, indices) = bm.to_csr_parts();
        assert_eq!(indptr.len(), rows + 1);
        assert_eq!(indptr[0], 0);
        assert_eq!(indptr[rows], indices.len());
        for r in 0..rows {
            assert!(indices[indptr[r]..indptr[r + 1]]
                .windows(2)
                .all(|w| w[0] < w[1]));
        }
        let rebuilt = BitMat::try_from_csr(rows, cols, &indptr, &indices).unwrap();
        assert_eq!(rebuilt, bm);
    }

    // Duplicate column entries cancel mod 2 and unsorted entries are accepted.
    let dup = BitMat::try_from_csr(2, 5, &[0, 4, 6], &[3, 1, 3, 0, 4, 4]).unwrap();
    assert_eq!(dup.to_dense(), vec![1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);

    // Validation errors.
    assert!(matches!(
        BitMat::try_from_csr(2, 3, &[0, 1], &[0]),
        Err(Gf2Error::Shape(_))
    ));
    assert!(matches!(
        BitMat::try_from_csr(2, 3, &[1, 1, 1], &[0]),
        Err(Gf2Error::Shape(_))
    ));
    assert!(matches!(
        BitMat::try_from_csr(2, 3, &[0, 2, 1], &[0]),
        Err(Gf2Error::Shape(_))
    ));
    assert!(matches!(
        BitMat::try_from_csr(1, 3, &[0, 1], &[3]),
        Err(Gf2Error::Index(_))
    ));
    for &ncols in &[0usize, 1, 64, 65, 128] {
        assert!(matches!(
            BitMat::try_from_csr(usize::MAX, ncols, &[], &[]),
            Err(Gf2Error::Shape(_))
        ));
    }

    // Unreasonably huge ncols/inputs return Gf2Error::Memory cleanly instead of aborting/SIGKILL.
    let huge_n = usize::MAX / 4;
    let hx_huge = BitMat::try_from_csr(0, huge_n, &[0], &[]).unwrap();
    let hz_huge = BitMat::try_from_csr(0, huge_n, &[0], &[]).unwrap();
    assert!(matches!(
        BitMat::css_logicals(&hx_huge, &hz_huge),
        Err(Gf2Error::Memory(_))
    ));
    let hx_max = BitMat::try_from_csr(0, usize::MAX, &[0], &[]).unwrap();
    let hz_max = BitMat::try_from_csr(0, usize::MAX, &[0], &[]).unwrap();
    assert!(matches!(
        BitMat::css_logicals(&hx_max, &hz_max),
        Err(Gf2Error::Memory(_))
    ));
    // TiB-scale inputs inside macOS overcommit band (e.g. 1 x 2^45 or 2^21 x 2^22).
    #[cfg(target_pointer_width = "64")]
    {
        assert!(matches!(
            BitMat::try_zeros(1, 1usize << 45),
            Err(Gf2Error::Memory(_))
        ));
        assert!(matches!(
            BitMat::try_zeros(1 << 21, 1 << 22),
            Err(Gf2Error::Memory(_))
        ));
    }
    let zero_indptr = vec![0usize; (1 << 21) + 1];
    assert!(matches!(
        BitMat::css_logicals_from_csr(
            1 << 21,
            1 << 22,
            &zero_indptr,
            &[],
            1 << 21,
            &zero_indptr,
            &[],
        ),
        Err(Gf2Error::Memory(_))
    ));
}

#[test]
fn css_logicals_one_sided_and_orthogonality_word_parity() {
    // mx = 0, full-rank and partial-rank Hz.
    let hz_full = BitMat::identity(4);
    let (lx0, lz0) = BitMat::css_logicals(&BitMat::zeros(0, 4), &hz_full).unwrap();
    assert_eq!((lx0.nrows(), lz0.nrows()), (0, 0));

    let hz_part = steane();
    let (lx1, lz1) = BitMat::css_logicals(&BitMat::zeros(0, 7), &hz_part).unwrap();
    assert_eq!((lx1.nrows(), lz1.nrows()), (4, 4));
    assert!(lx1.is_orthogonal(&hz_part).unwrap());
    assert_eq!(lx1.matmul_transpose(&lz1).unwrap(), BitMat::identity(4));

    // mz = 0, partial-rank Hx.
    let (lx2, lz2) = BitMat::css_logicals(&hz_part, &BitMat::zeros(0, 7)).unwrap();
    assert_eq!((lx2.nrows(), lz2.nrows()), (4, 4));
    assert!(lz2.is_orthogonal(&hz_part).unwrap());
    assert_eq!(lx2.matmul_transpose(&lz2).unwrap(), BitMat::identity(4));

    // Multi-word overlap parity (2 bits across 2 words -> orthogonal; 3 bits -> not).
    let mut a = BitMat::zeros(2, 130);
    let mut b = BitMat::zeros(2, 130);
    a.set(1, 5);
    a.set(1, 70);
    b.set(1, 5);
    b.set(1, 70);
    assert!(a.is_orthogonal(&b).unwrap());
    a.set(1, 129);
    b.set(1, 129);
    assert!(!a.is_orthogonal(&b).unwrap());
}

#[test]
fn swar_pack_handles_all_byte_values_and_lengths() {
    // Exhaustively check all 256 byte values across every lane 0..8 and word boundaries.
    for len in [
        0usize, 1, 7, 8, 9, 15, 16, 63, 64, 65, 71, 72, 127, 128, 129,
    ] {
        let mut buf = vec![0u8; len];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i * 37 + len * 13) & 0xff) as u8;
        }
        let m = BitMat::from_dense(1, len, &buf);
        for (c, &b) in buf.iter().enumerate() {
            assert_eq!(m.get(0, c), (b & 1) == 1, "len={len}, c={c}, b={b}");
        }
        // Trailing padding bits past len must be zero.
        let packed = pack(&buf, len);
        assert_eq!(packed.as_slice(), m.row(0));
        if len > 0 && len % 64 != 0 {
            let mask = !((1u64 << (len % 64)) - 1);
            assert_eq!(packed[packed.len() - 1] & mask, 0);
        }
    }
    // Single-lane sweep of all 256 byte values in every position 0..8.
    for lane in 0..8 {
        for val in 0u8..=255u8 {
            let mut buf = [0u8; 8];
            buf[lane] = val;
            let words = pack(&buf, 8);
            let expected = u64::from(val & 1) << lane;
            assert_eq!(words, vec![expected], "lane={lane}, val={val}");
        }
    }
}

#[test]
fn forward_rank_and_lockstep_solve_square_edge_cases() {
    let mut rng = Rng::new(2026);
    for (nrows, ncols) in [
        (0, 0),
        (0, 70),
        (70, 0),
        (1, 1),
        (12, 70),
        (70, 12),
        (64, 64),
        (65, 130),
        (130, 65),
    ] {
        let mut buf = vec![0u8; nrows * ncols];
        for b in &mut buf {
            *b = (rng.next_u64() & 1) as u8;
        }
        let m = BitMat::from_dense(nrows, ncols, &buf);
        let (_, piv) = m.rref();
        assert_eq!(m.rank(), piv.len(), "shape=({nrows}, {ncols})");
    }

    // solve_square with m=0 must still reject singular matrices and accept invertible ones.
    let eye65 = BitMat::identity(65);
    assert_eq!(
        eye65.solve_square(&BitMat::zeros(65, 0)).unwrap(),
        BitMat::zeros(65, 0)
    );
    let mut sing65 = eye65.clone();
    sing65.unset(64, 64);
    assert!(matches!(
        sing65.solve_square(&BitMat::zeros(65, 0)),
        Err(Gf2Error::Singular(_))
    ));

    // Multi-word invertible solves with m crossing 64-bit boundaries.
    for (n, rhs_cols) in [(1, 1), (63, 65), (64, 64), (65, 130), (129, 64)] {
        let mut a = BitMat::identity(n);
        for _ in 0..(n * 3) {
            let src = (rng.next_u64() as usize) % n;
            let dst = (rng.next_u64() as usize) % n;
            if src != dst {
                a.xor_rows(src, dst, 0);
            }
        }
        let mut rhs_buf = vec![0u8; n * rhs_cols];
        for b in &mut rhs_buf {
            *b = (rng.next_u64() & 1) as u8;
        }
        let rhs = BitMat::from_dense(n, rhs_cols, &rhs_buf);
        let sol = a.solve_square(&rhs).unwrap();
        assert_eq!(a.matmul(&sol).unwrap(), rhs);
    }
}

#[test]
fn symplectic_product_and_gram_schmidt_cross_word_boundaries() {
    let mut rng = Rng::new(31415);
    // Reject odd width.
    assert!(matches!(
        BitMat::zeros(2, 3).symplectic_product(&BitMat::zeros(2, 3)),
        Err(Gf2Error::Shape(_))
    ));
    assert!(matches!(
        BitMat::zeros(2, 3).symplectic_gram_schmidt(),
        Err(Gf2Error::Shape(_))
    ));
    // Reject odd row count or degenerate symplectic form.
    assert!(matches!(
        BitMat::zeros(3, 4).symplectic_gram_schmidt(),
        Err(Gf2Error::Value(_))
    ));
    assert!(matches!(
        BitMat::zeros(2, 4).symplectic_gram_schmidt(),
        Err(Gf2Error::Value(_))
    ));

    // Empty cases (including n = 0).
    for cols in [0usize, 128] {
        let (lx0, lz0) = BitMat::zeros(0, cols).symplectic_gram_schmidt().unwrap();
        assert_eq!((lx0.nrows(), lx0.ncols()), (0, cols));
        assert_eq!((lz0.nrows(), lz0.ncols()), (0, cols));
        assert_eq!(
            BitMat::zeros(2, cols)
                .symplectic_product(&BitMat::zeros(3, cols))
                .unwrap(),
            BitMat::zeros(2, 3)
        );
    }

    // Cross 64-bit boundaries: n = 1, 63, 64, 65, 128, 129.
    for n in [1usize, 63, 64, 65, 128, 129] {
        let k = n.min(8);
        let mut q = BitMat::zeros(2 * k, 2 * n);
        // Build canonical basis on the first k qubits (including bits near word boundaries)
        // and scramble with invertible row operations so GS must actively orthogonalize.
        let mut qubits: Vec<usize> = (0..k).collect();
        if n > 65 && k >= 3 {
            qubits[k - 1] = n - 1;
            qubits[k - 2] = 64;
            qubits[k - 3] = 63;
        } else if n == 65 && k >= 2 {
            qubits[k - 1] = 64;
            qubits[k - 2] = 63;
        }
        for (i, &qb) in qubits.iter().enumerate() {
            q.set(2 * i, qb);
            q.set(2 * i + 1, n + qb);
        }
        for _ in 0..(4 * k) {
            let src = (rng.next_u64() as usize) % (2 * k);
            let dst = (rng.next_u64() as usize) % (2 * k);
            if src != dst {
                q.xor_rows(src, dst, 0);
            }
        }
        let (lx, lz) = q.symplectic_gram_schmidt().unwrap();
        assert_eq!((lx.nrows(), lx.ncols()), (k, 2 * n));
        assert_eq!((lz.nrows(), lz.ncols()), (k, 2 * n));
        assert_eq!(lx.symplectic_product(&lx).unwrap(), BitMat::zeros(k, k));
        assert_eq!(lz.symplectic_product(&lz).unwrap(), BitMat::zeros(k, k));
        assert_eq!(lx.symplectic_product(&lz).unwrap(), BitMat::identity(k));
    }
}
