use std::sync::Arc;

use qec_graph::{
    CyclicLift, FiniteGroup, GraphError, GroupAlgebraParityCheck, GroupBlock, Side,
    SparseParityCheck, TannerGraph,
};

fn dihedral_group(n: usize) -> Arc<FiniteGroup> {
    let order = 2 * n;
    let mut mul = vec![0u32; order * order];
    for i in 0..order {
        let (si, ai) = (i >= n, i % n);
        for j in 0..order {
            let (sj, aj) = (j >= n, j % n);
            let s = si ^ sj;
            let a = if sj { (aj + n - ai) % n } else { (ai + aj) % n };
            mul[i * order + j] = (if s { n + a } else { a }) as u32;
        }
    }
    Arc::new(FiniteGroup::from_mul_table(order, mul).unwrap())
}

fn quaternion_q8() -> Arc<FiniteGroup> {
    let raw: [[u32; 8]; 8] = [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 0, 3, 2, 5, 4, 7, 6],
        [2, 3, 1, 0, 6, 7, 5, 4],
        [3, 2, 0, 1, 7, 6, 4, 5],
        [4, 5, 7, 6, 1, 0, 2, 3],
        [5, 4, 6, 7, 0, 1, 3, 2],
        [6, 7, 4, 5, 3, 2, 1, 0],
        [7, 6, 5, 4, 2, 3, 0, 1],
    ];
    Arc::new(FiniteGroup::from_mul_table(8, raw.into_iter().flatten().collect()).unwrap())
}

fn dense_from_sparse(s: &SparseParityCheck) -> Vec<Vec<u8>> {
    let mut mat = vec![vec![0u8; s.num_variables()]; s.num_checks()];
    for (c, row) in mat.iter_mut().enumerate() {
        for v in s.check_variables(c) {
            row[v] = 1;
        }
    }
    mat
}

fn dense_transpose(a: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let m = a.len();
    let n = a[0].len();
    let mut t = vec![vec![0u8; m]; n];
    for i in 0..m {
        for j in 0..n {
            t[j][i] = a[i][j];
        }
    }
    t
}

fn dense_matmul_mod2(a: &[Vec<u8>], b: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let m = a.len();
    let k = a[0].len();
    let n = b[0].len();
    assert_eq!(b.len(), k);
    let mut out = vec![vec![0u8; n]; m];
    for i in 0..m {
        for p in 0..k {
            if a[i][p] != 0 {
                for j in 0..n {
                    out[i][j] ^= b[p][j];
                }
            }
        }
    }
    out
}

fn dense_permute(a: &[Vec<u8>], row_perm: &[usize], col_perm: &[usize]) -> Vec<Vec<u8>> {
    let mut out = vec![vec![0u8; col_perm.len()]; row_perm.len()];
    for (r_new, &r_old) in row_perm.iter().enumerate() {
        for (c_new, &c_old) in col_perm.iter().enumerate() {
            out[r_new][c_new] = a[r_old][c_old];
        }
    }
    out
}

fn verify_lift_exact(ga: &GroupAlgebraParityCheck, lift: &CyclicLift) {
    let orig = dense_from_sparse(&ga.to_sparse().unwrap());
    let lifted = dense_from_sparse(&lift.check.to_sparse().unwrap());
    let expected = dense_permute(&orig, &lift.check_perm, &lift.variable_perm);
    assert_eq!(lifted, expected);
}

#[test]
fn dense_oracle_and_duplicate_cancellation_and_errors() {
    let d4 = dihedral_group(4);
    let n = d4.order();
    let blocks = vec![
        GroupBlock {
            row: 0,
            col: 0,
            side: Side::Left,
            elems: vec![0, 1, 5, 1], // 1 cancels mod 2 -> {0, 5}
        },
        GroupBlock {
            row: 0,
            col: 1,
            side: Side::Right,
            elems: vec![2, 6],
        },
        // Duplicate same-side entry at (0, 1): merges and cancels 6
        GroupBlock {
            row: 0,
            col: 1,
            side: Side::Right,
            elems: vec![6, 7],
        },
        // Cancels completely -> omitted
        GroupBlock {
            row: 1,
            col: 0,
            side: Side::Right,
            elems: vec![3, 3],
        },
        GroupBlock {
            row: 1,
            col: 2,
            side: Side::Left,
            elems: vec![4],
        },
    ];
    let ga = GroupAlgebraParityCheck::new(Arc::clone(&d4), 2, 3, blocks).unwrap();
    assert_eq!(ga.blocks().len(), 3);
    assert_eq!(ga.num_base_edges(), 2 + 2 + 1);

    // Dense oracle using qec-codes definitions: L(g): M[g*c, c]=1, R(g): M[c*g, c]=1
    let mut oracle = vec![vec![0u8; 3 * n]; 2 * n];
    for c in 0..n {
        for g in [0, 5] {
            oracle[d4.mul(g, c)][c] ^= 1;
        }
        for g in [2, 7] {
            oracle[d4.mul(c, g)][n + c] ^= 1;
        }
        oracle[n + d4.mul(4, c)][2 * n + c] ^= 1;
    }
    assert_eq!(dense_from_sparse(&ga.to_sparse().unwrap()), oracle);

    // Transpose check
    let gat = ga.transpose();
    assert_eq!(gat.block_rows(), 3);
    assert_eq!(gat.block_cols(), 2);
    assert_eq!(
        dense_from_sparse(&gat.to_sparse().unwrap()),
        dense_transpose(&oracle)
    );

    // Error paths
    assert!(matches!(
        GroupAlgebraParityCheck::new(Arc::clone(&d4), 0, 1, vec![]),
        Err(GraphError::Shape(_))
    ));
    assert!(matches!(
        GroupAlgebraParityCheck::new(
            Arc::clone(&d4),
            1,
            1,
            vec![
                GroupBlock {
                    row: 0,
                    col: 0,
                    side: Side::Left,
                    elems: vec![1],
                },
                GroupBlock {
                    row: 0,
                    col: 0,
                    side: Side::Right,
                    elems: vec![2],
                },
            ]
        ),
        Err(GraphError::Value(_))
    ));
    assert!(matches!(
        GroupAlgebraParityCheck::new(
            Arc::clone(&d4),
            1,
            1,
            vec![GroupBlock {
                row: 1,
                col: 0,
                side: Side::Left,
                elems: vec![0],
            }]
        ),
        Err(GraphError::Index(_))
    ));
    assert!(matches!(
        GroupAlgebraParityCheck::new(
            Arc::clone(&d4),
            1,
            1,
            vec![GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![n],
            }]
        ),
        Err(GraphError::Index(_))
    ));
}

#[test]
fn two_block_orthogonality_and_from_matrix_roundtrip() {
    for (g, a, b) in [
        (dihedral_group(6), vec![0, 1, 6, 7], vec![0, 2, 8]),
        (dihedral_group(12), vec![0, 1, 12], vec![0, 3, 15, 19]),
        (quaternion_q8(), vec![0, 2, 4], vec![0, 4, 6]),
    ] {
        let (hx, hz) = GroupAlgebraParityCheck::two_block(Arc::clone(&g), &a, &b).unwrap();
        let dx = dense_from_sparse(&hx.to_sparse().unwrap());
        let dz = dense_from_sparse(&hz.to_sparse().unwrap());
        let prod = dense_matmul_mod2(&dx, &dense_transpose(&dz));
        assert!(prod.iter().all(|row| row.iter().all(|&x| x == 0)));

        // Reconstruct via from_matrix
        let hx_re = GroupAlgebraParityCheck::from_matrix(
            &hx.to_sparse().unwrap(),
            Arc::clone(&g),
            &[vec![Side::Left, Side::Right]],
        )
        .unwrap();
        assert_eq!(hx_re, hx);
        let hz_re = GroupAlgebraParityCheck::from_matrix(
            &hz.to_sparse().unwrap(),
            Arc::clone(&g),
            &[vec![Side::Right, Side::Left]],
        )
        .unwrap();
        assert_eq!(hz_re, hz);

        // Perturb one bit -> from_matrix must reject
        let mut perturbed = dx.clone();
        perturbed[0][0] ^= 1;
        let sp_bad = SparseParityCheck::from_dense_binary(&perturbed).unwrap();
        assert!(matches!(
            GroupAlgebraParityCheck::from_matrix(
                &sp_bad,
                Arc::clone(&g),
                &[vec![Side::Left, Side::Right,]]
            ),
            Err(GraphError::Value(_))
        ));
    }
}

#[test]
fn sign_pins_cyclic_and_gross_bivariate_bicycle() {
    // Sign pin 1: cyclic(n) with generator 1, Left cosets -> identity perms and shift (-g) mod n
    let n = 15usize;
    let cn = Arc::new(FiniteGroup::cyclic(n).unwrap());
    let ga = GroupAlgebraParityCheck::new(
        Arc::clone(&cn),
        1,
        2,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![0, 1, 3],
            },
            GroupBlock {
                row: 0,
                col: 1,
                side: Side::Left,
                elems: vec![2, 14],
            },
        ],
    )
    .unwrap();
    let lift = ga.to_cyclic(1, Side::Left).unwrap();
    assert_eq!(lift.check_perm, (0..n).collect::<Vec<_>>());
    assert_eq!(lift.variable_perm, (0..(2 * n)).collect::<Vec<_>>());
    assert_eq!(lift.check.lift(), n);
    // (-0, -1, -3) mod 15 = {0, 12, 14}; (-2, -14) mod 15 = {1, 13}
    assert_eq!(
        lift.check.base_blocks(),
        vec![vec![vec![0, 12, 14], vec![1, 13]]]
    );
    verify_lift_exact(&ga, &lift);

    // Sign pin 2: Gross code [[144, 12, 12]], l=12, m=6
    // A = x^3 + y + y^2, B = y^3 + x + x^2
    // In qec-codes, x^p y^q uses S_l^p (x) S_m^q with S[i, i+1] = 1, which equals L((-p, -q)).
    let (l, m) = (12usize, 6usize);
    let ab = Arc::new(FiniteGroup::abelian(&[l, m]).unwrap());
    let idx = |px: usize, py: usize| (px % l) * m + (py % m);
    let a_neg = vec![ab.inv(idx(3, 0)), ab.inv(idx(0, 1)), ab.inv(idx(0, 2))];
    let b_neg = vec![ab.inv(idx(0, 3)), ab.inv(idx(1, 0)), ab.inv(idx(2, 0))];
    let (hx, hz) = GroupAlgebraParityCheck::two_block(Arc::clone(&ab), &a_neg, &b_neg).unwrap();

    // Build qec-codes bivariate_bicycle oracle directly: M[i, (i + shift)] = 1
    let big_n = l * m;
    let mut bb_hx = vec![vec![0u8; 2 * big_n]; big_n];
    for (r, row) in bb_hx.iter_mut().enumerate() {
        let (rx, ry) = (r / m, r % m);
        for (px, py) in [(3, 0), (0, 1), (0, 2)] {
            let c = ((rx + px) % l) * m + ((ry + py) % m);
            row[c] ^= 1;
        }
        for (px, py) in [(0, 3), (1, 0), (2, 0)] {
            let c = ((rx + px) % l) * m + ((ry + py) % m);
            row[big_n + c] ^= 1;
        }
    }
    assert_eq!(dense_from_sparse(&hx.to_sparse().unwrap()), bb_hx);

    // Gross code cyclic lifts: u = x gives non-monomial (x and x^2 collide in B),
    // u = x*y (order 12) gives monomial!
    let lift_x = hx.to_cyclic(idx(1, 0), Side::Left).unwrap();
    verify_lift_exact(&hx, &lift_x);
    assert!(lift_x.check.monomial_rows().is_none());

    let lift_xy = hx.to_cyclic(idx(1, 1), Side::Left).unwrap();
    verify_lift_exact(&hx, &lift_xy);
    assert_eq!(lift_xy.check.lift(), 12);
    assert!(lift_xy.check.monomial_rows().is_some());

    let lift_hz = hz
        .to_cyclic_with_variable_generators(&lift_xy.variable_generators, Side::Left)
        .unwrap();
    assert_eq!(lift_hz.variable_perm, lift_xy.variable_perm);
    verify_lift_exact(&hz, &lift_hz);
}

#[test]
fn to_cyclic_d6_non_central_and_css_sharing_and_rejection() {
    // D6 (order 12): 0..6 are r^k, 6..12 are s*r^k (s = 6, r = 1, r^3 = 3 central, rs = s*r^5 = 11)
    let d6 = dihedral_group(6);
    let r = 1usize;
    let r3 = 3usize;
    let s = 6usize;
    let sr = 7usize; // s * r
    let rs = d6.mul(r, s); // r * s = s * r^5 = 11

    // Case 1 (non-central u=r, order 6): a = 1 + s + rs, b = s + sr (b's diff s^{-1}*sr = r in C(r))
    let (hx1, hz1) =
        GroupAlgebraParityCheck::two_block(Arc::clone(&d6), &[0, s, rs], &[s, sr]).unwrap();
    let lx1 = hx1.to_cyclic(r, Side::Left).unwrap();
    assert_eq!(lx1.check.lift(), 6);
    verify_lift_exact(&hx1, &lx1);
    let lz1 = hz1
        .to_cyclic_with_variable_generators(&lx1.variable_generators, Side::Left)
        .unwrap();
    assert_eq!(lz1.variable_perm, lx1.variable_perm);
    verify_lift_exact(&hz1, &lz1);

    // Case 2 (inadmissible): a = 1 + s + rs, b = 1 + s, u = r (s not in C(r)) -> Err
    let (hx2, hz2) =
        GroupAlgebraParityCheck::two_block(Arc::clone(&d6), &[0, s, rs], &[0, s]).unwrap();
    assert!(matches!(
        hx2.to_cyclic(r, Side::Left),
        Err(GraphError::Value(_))
    ));

    // Case 3 (non-central u=s, order 2): same hx2, b = 1 + s (diff s in C(s)) -> Ok!
    let lx2_s = hx2.to_cyclic(s, Side::Left).unwrap();
    assert_eq!(lx2_s.check.lift(), 2);
    verify_lift_exact(&hx2, &lx2_s);
    let lz2_s = hz2
        .to_cyclic_with_variable_generators(&lx2_s.variable_generators, Side::Left)
        .unwrap();
    assert_eq!(lz2_s.variable_perm, lx2_s.variable_perm);
    verify_lift_exact(&hz2, &lz2_s);

    // Case 4 (central u=r^3, order 2): always Ok
    let lx2_c = hx2.to_cyclic(r3, Side::Left).unwrap();
    verify_lift_exact(&hx2, &lx2_c);
    let lz2_c = hz2
        .to_cyclic_with_variable_generators(&lx2_c.variable_generators, Side::Left)
        .unwrap();
    assert_eq!(lz2_c.variable_perm, lx2_c.variable_perm);
    verify_lift_exact(&hz2, &lz2_c);

    // Case 5: all-Left with non-central u=r and u=s (Left cosets)
    let all_left = GroupAlgebraParityCheck::new(
        Arc::clone(&d6),
        2,
        2,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![0, r, s],
            },
            GroupBlock {
                row: 1,
                col: 1,
                side: Side::Left,
                elems: vec![sr, rs],
            },
        ],
    )
    .unwrap();
    for u in [0, r, s, r3, sr] {
        let lift = all_left.to_cyclic(u, Side::Left).unwrap();
        verify_lift_exact(&all_left, &lift);
    }

    // Case 6: all-Right with Right cosets and non-central u=r and u=s
    let all_right = GroupAlgebraParityCheck::new(
        Arc::clone(&d6),
        2,
        2,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Right,
                elems: vec![0, r, s],
            },
            GroupBlock {
                row: 0,
                col: 1,
                side: Side::Right,
                elems: vec![sr, rs],
            },
        ],
    )
    .unwrap();
    for u in [0, r, s, r3, sr] {
        let lift = all_right.to_cyclic(u, Side::Right).unwrap();
        verify_lift_exact(&all_right, &lift);
    }

    // Error cases on to_cyclic_with_variable_generators
    assert!(matches!(
        hz1.to_cyclic_with_variable_generators(&[r], Side::Left),
        Err(GraphError::Shape(_))
    ));
    // Mixed orders: r (order 6) and s (order 2)
    assert!(matches!(
        hz1.to_cyclic_with_variable_generators(&[r, s], Side::Left),
        Err(GraphError::Value(_))
    ));
    // Incompatible variable generators for hx2
    assert!(matches!(
        hx2.to_cyclic_with_variable_generators(&[r, r], Side::Left),
        Err(GraphError::Value(_))
    ));
}

#[test]
fn quotient_intertwining_and_cancellation_and_non_normal_rejection() {
    // Test D6 and D12 (including non-central normal subgroup <r^3> in D12, order 4)
    for g in [dihedral_group(6), dihedral_group(12), quaternion_q8()] {
        let n = g.order();
        let (hx, hz) =
            GroupAlgebraParityCheck::two_block(Arc::clone(&g), &[0, 1, n / 2], &[0, 2, n / 2 + 1])
                .unwrap();

        for mat in [&hx, &hz] {
            let h_dense = dense_from_sparse(&mat.to_sparse().unwrap());
            for normal in g.normal_subgroups(64).unwrap() {
                let (qmat, proj) = mat.quotient(&normal).unwrap();
                let qn = qmat.group().order();
                assert_eq!(qn * normal.len(), n);
                let hbar_dense = dense_from_sparse(&qmat.to_sparse().unwrap());

                // Build column lift Phi_cols: (bc * n) x (bc * qn) and row lift Phi_rows
                let br = mat.block_rows();
                let bc = mat.block_cols();
                let mut phi_cols = vec![vec![0u8; bc * qn]; bc * n];
                for j in 0..bc {
                    for c in 0..n {
                        phi_cols[j * n + c][j * qn + proj[c]] = 1;
                    }
                }
                let mut phi_rows = vec![vec![0u8; br * qn]; br * n];
                for i in 0..br {
                    for r in 0..n {
                        phi_rows[i * n + r][i * qn + proj[r]] = 1;
                    }
                }

                // Exact intertwining: H * Phi_cols == Phi_rows * H_bar (mod 2)
                let lhs = dense_matmul_mod2(&h_dense, &phi_cols);
                let rhs = dense_matmul_mod2(&phi_rows, &hbar_dense);
                assert_eq!(lhs, rhs);
            }
        }
    }

    // Block cancelling completely to zero under quotient
    let d6 = dihedral_group(6);
    let z_d6 = vec![0, 3]; // center {1, r^3}
    let ga_cancel = GroupAlgebraParityCheck::new(
        Arc::clone(&d6),
        1,
        2,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![0, 3], // same coset mod Z(D6) -> cancels to 0!
            },
            GroupBlock {
                row: 0,
                col: 1,
                side: Side::Right,
                elems: vec![1, 6],
            },
        ],
    )
    .unwrap();
    let (q_cancel, _) = ga_cancel.quotient(&z_d6).unwrap();
    assert_eq!(q_cancel.block_rows(), 1);
    assert_eq!(q_cancel.block_cols(), 2);
    assert_eq!(q_cancel.blocks().len(), 1);
    assert_eq!(q_cancel.blocks()[0].col, 1);

    // Non-normal subgroup <s=6> in D6 must be rejected
    assert!(matches!(
        ga_cancel.quotient(&[0, 6]),
        Err(GraphError::Value(_))
    ));
}

#[test]
fn adversarial_to_cyclic_edges_right_cosets_holonomy_and_oom_guard() {
    let d6 = dihedral_group(6);
    let r = 1usize;
    let s = 6usize;
    let sr = 7usize;
    let rs = d6.mul(r, s);

    // 1. Mixed [L(a) | R(b)] under cosets = Side::Right:
    // Admissible when w in C_G(<g * g0^{-1} : g in a>).
    // Take a = {s, rs}: rs * s^{-1} = r in C(r), b = {0, s, sr} (arbitrary!) -> u = r Ok!
    let (hx_r_ok, hz_r_ok) =
        GroupAlgebraParityCheck::two_block(Arc::clone(&d6), &[s, rs], &[0, s, sr]).unwrap();
    let lift_r = hx_r_ok.to_cyclic(r, Side::Right).unwrap();
    assert_eq!(lift_r.cosets, Side::Right);
    assert_eq!(lift_r.check.lift(), 6);
    verify_lift_exact(&hx_r_ok, &lift_r);
    let lift_hz_r = hz_r_ok
        .to_cyclic_with_variable_generators(&lift_r.variable_generators, lift_r.cosets)
        .unwrap();
    assert_eq!(lift_hz_r.variable_perm, lift_r.variable_perm);
    verify_lift_exact(&hz_r_ok, &lift_hz_r);

    // Inadmissible under Side::Right: a = {0, s} (diff s not in C(r)), u = r -> Err
    let (hx_r_bad, _) =
        GroupAlgebraParityCheck::two_block(Arc::clone(&d6), &[0, s], &[0, r]).unwrap();
    assert!(matches!(
        hx_r_bad.to_cyclic(r, Side::Right),
        Err(GraphError::Value(_))
    ));

    // 2. Base 4-cycle holonomy conflict:
    // Every individual edge is a single monomial (locally consistent),
    // yet going around (row0 -col0- row1 -col1- row0) conjugates u by s:
    //   (0,0): Left(0)  => v0 = u0
    //   (0,1): Right(s) => v1 = s*u0*s^{-1} = r^{-1}
    //   (1,0): Left(0)  => u1 = v0 = u0 = r
    //   (1,1): Left(0)  => v1 = u1 = r != r^{-1} -> holonomy conflict!
    let holonomy = GroupAlgebraParityCheck::new(
        Arc::clone(&d6),
        2,
        2,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![0],
            },
            GroupBlock {
                row: 0,
                col: 1,
                side: Side::Right,
                elems: vec![s],
            },
            GroupBlock {
                row: 1,
                col: 0,
                side: Side::Left,
                elems: vec![0],
            },
            GroupBlock {
                row: 1,
                col: 1,
                side: Side::Left,
                elems: vec![0],
            },
        ],
    )
    .unwrap();
    assert!(matches!(
        holonomy.to_cyclic(r, Side::Left),
        Err(GraphError::Value(_))
    ));
    // Central r^3 commutes with s, so holonomy vanishes and lift succeeds:
    let holo_ok = holonomy.to_cyclic(3, Side::Left).unwrap();
    verify_lift_exact(&holonomy, &holo_ok);

    // 3. All-zero matrix through to_cyclic, to_cyclic_with_variable_generators, and from_matrix
    let zero_ga = GroupAlgebraParityCheck::new(Arc::clone(&d6), 2, 3, vec![]).unwrap();
    let zero_sp = zero_ga.to_sparse().unwrap();
    let zero_re = GroupAlgebraParityCheck::from_matrix(
        &zero_sp,
        Arc::clone(&d6),
        &vec![vec![Side::Left; 3]; 2],
    )
    .unwrap();
    assert_eq!(zero_re, zero_ga);
    let zero_lift = zero_ga.to_cyclic(r, Side::Left).unwrap();
    verify_lift_exact(&zero_ga, &zero_lift);
    let zero_lift_vg = zero_ga
        .to_cyclic_with_variable_generators(&[r, r, r], Side::Left)
        .unwrap();
    verify_lift_exact(&zero_ga, &zero_lift_vg);

    // 4. Disconnected components + all-zero block row/column + non-conjugate same-order generators:
    // In D6, r^3 = 3 (central order 2) and s = 6 (non-central order 2) are NOT conjugate.
    let disconn = GroupAlgebraParityCheck::new(
        Arc::clone(&d6),
        3,
        3,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![0, r],
            },
            GroupBlock {
                row: 1,
                col: 1,
                side: Side::Right,
                elems: vec![0, s],
            },
            // row 2 and col 2 are all-zero
        ],
    )
    .unwrap();
    // Non-conjugate same-order generators [3, 6, 3] succeed on disconnected components:
    let dis_lift = disconn
        .to_cyclic_with_variable_generators(&[3, s, 3], Side::Left)
        .unwrap();
    verify_lift_exact(&disconn, &dis_lift);
    // Sharing a component with non-conjugate [3, s] fails:
    let conn = GroupAlgebraParityCheck::new(
        Arc::clone(&d6),
        1,
        2,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![0],
            },
            GroupBlock {
                row: 0,
                col: 1,
                side: Side::Right,
                elems: vec![s],
            },
        ],
    )
    .unwrap();
    assert!(matches!(
        conn.to_cyclic_with_variable_generators(&[3, s], Side::Left),
        Err(GraphError::Value(_))
    ));

    // 5. Trivial lift z = 1 (generator = 0)
    let lift_z1 = hx_r_ok.to_cyclic(0, Side::Left).unwrap();
    assert_eq!(lift_z1.check.lift(), 1);
    verify_lift_exact(&hx_r_ok, &lift_z1);

    // 6. Zero-cancelling block [g, g] behaves identically to empty block [] wrt side check
    let cancel_mixed = GroupAlgebraParityCheck::new(
        Arc::clone(&d6),
        1,
        1,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![2, 2],
            },
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Right,
                elems: vec![1],
            },
        ],
    )
    .unwrap();
    assert_eq!(cancel_mixed.blocks().len(), 1);
    assert_eq!(cancel_mixed.blocks()[0].side, Side::Right);

    // 7. B1 regression: huge block_rows with cyclic(1) must return Err(Memory), never abort!
    let c1 = Arc::new(FiniteGroup::cyclic(1).unwrap());
    let huge = GroupAlgebraParityCheck::new(c1, 1usize << 50, 1, vec![]).unwrap();
    assert!(matches!(huge.to_sparse(), Err(GraphError::Memory(_))));
    assert!(matches!(
        huge.to_cyclic(0, Side::Left),
        Err(GraphError::Memory(_))
    ));
    assert!(matches!(
        huge.to_cyclic_with_variable_generators(&[0], Side::Left),
        Err(GraphError::Memory(_))
    ));
}

#[test]
fn deterministic_randomized_universal_lift_property_test() {
    // Simple deterministic LCG so the property test is reproducible and zero-dep.
    let mut state: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };

    let d4 = dihedral_group(4);
    let d6 = dihedral_group(6);
    let mut ok_count = 0usize;

    for g in [&d4, &d6] {
        let n = g.order();
        for _ in 0..80 {
            let br = 1 + (next_u64() as usize % 2);
            let bc = 1 + (next_u64() as usize % 3);
            let mut blocks = Vec::new();
            for i in 0..br {
                for j in 0..bc {
                    let w = next_u64() as usize % 3;
                    if w == 0 {
                        continue;
                    }
                    let side = if (next_u64() & 1) == 0 {
                        Side::Left
                    } else {
                        Side::Right
                    };
                    let elems: Vec<usize> = (0..w).map(|_| next_u64() as usize % n).collect();
                    blocks.push(GroupBlock {
                        row: i,
                        col: j,
                        side,
                        elems,
                    });
                }
            }
            let ga = GroupAlgebraParityCheck::new(Arc::clone(g), br, bc, blocks).unwrap();
            for cosets in [Side::Left, Side::Right] {
                for u in 0..n {
                    if let Ok(lift) = ga.to_cyclic(u, cosets) {
                        ok_count += 1;
                        verify_lift_exact(&ga, &lift);
                        let relift = ga
                            .to_cyclic_with_variable_generators(
                                &lift.variable_generators,
                                lift.cosets,
                            )
                            .unwrap();
                        assert_eq!(relift.variable_perm, lift.variable_perm);
                        verify_lift_exact(&ga, &relift);
                    }
                }
            }
        }
    }
    assert!(
        ok_count > 100,
        "expected plenty of Ok lifts, got {ok_count}"
    );
}

fn direct_product_group(g: &FiniteGroup, h: &FiniteGroup) -> Arc<FiniteGroup> {
    let ng = g.order();
    let nh = h.order();
    let n = ng * nh;
    let mut mul = vec![0u32; n * n];
    for a1 in 0..ng {
        for b1 in 0..nh {
            let i = a1 * nh + b1;
            for a2 in 0..ng {
                for b2 in 0..nh {
                    let j = a2 * nh + b2;
                    mul[i * n + j] = (g.mul(a1, a2) * nh + h.mul(b1, b2)) as u32;
                }
            }
        }
    }
    Arc::new(FiniteGroup::from_mul_table(n, mul).unwrap())
}

#[test]
fn coset_representation_kasai_analog_quotient_cyclic_and_from_matrix() {
    // Kasai P=96 analog: G = S3 x Z8 (order 48), H = C2 x {0} (order 2) -> degree 24!
    // S3 = D3: 0..3 rotations, 3..6 reflections; C2 = {0, 3}.
    let s3 = dihedral_group(3);
    let z8 = FiniteGroup::cyclic(8).unwrap();
    let g = direct_product_group(&s3, &z8);
    let idx = |s_elem: usize, z_elem: usize| s_elem * 8 + z_elem;
    let h = vec![idx(0, 0), idx(3, 0)]; // C2 x {0}

    assert!(g.is_subgroup(&h));
    assert!(!g.is_normal_subgroup(&h));
    assert_eq!(g.core(&h).unwrap(), vec![0]); // core-free!
                                              // Normalizer N_G(H) = C2 x Z8 (order 16)
    let norm = g.normalizer(&h).unwrap();
    assert_eq!(norm.len(), 16);

    // Build 2-block CSS code over G/H: Left block uses arbitrary G, Right block uses N_G(H)
    let a = vec![idx(0, 0), idx(1, 1), idx(4, 3)]; // includes non-normalizer S3 elems!
    let b = vec![idx(0, 0), idx(0, 2), idx(3, 5)]; // all in N_G(H) = C2 x Z8
    let (hx, hz) =
        GroupAlgebraParityCheck::two_block_with_stabilizer(Arc::clone(&g), Some(&h), &a, &b)
            .unwrap();
    assert!(!hx.is_regular());
    assert_eq!(hx.degree(), 24);
    assert_eq!(hx.stabilizer(), &h[..]);
    assert_eq!(hx.num_checks(), 24);
    assert_eq!(hx.num_variables(), 48);

    // CSS orthogonality Hx * Hz^T == 0 (mod 2)
    let dx = dense_from_sparse(&hx.to_sparse().unwrap());
    let dz = dense_from_sparse(&hz.to_sparse().unwrap());
    let prod = dense_matmul_mod2(&dx, &dense_transpose(&dz));
    assert!(prod.iter().all(|row| row.iter().all(|&x| x == 0)));

    // Transpose round-trip
    assert_eq!(
        dense_from_sparse(&hx.transpose().to_sparse().unwrap()),
        dense_transpose(&dx)
    );
    assert_eq!(hx.transpose().transpose(), hx);

    // Right element outside N_G(H) must be rejected
    assert!(matches!(
        GroupAlgebraParityCheck::two_block_with_stabilizer(
            Arc::clone(&g),
            Some(&h),
            &a,
            &[idx(1, 0)]
        ),
        Err(GraphError::Value(_))
    ));

    // Quotient by N = S3 x {0} (order 6) -> regular Z8 (degree 8, multiplier [NH:H] = 3)!
    let n_s3: Vec<usize> = (0..6).map(|s| idx(s, 0)).collect();
    let (q_s3, proj_s3) = hx.quotient(&n_s3).unwrap();
    assert_eq!(q_s3.group().order(), 8);
    assert!(q_s3.is_regular());
    assert_eq!(q_s3.degree(), 8);
    assert_eq!(proj_s3.len(), 24);
    // Verify H * Phi_cols == Phi_rows * H_bar (exact lifting!)
    let mut phi_c = vec![vec![0u8; 16]; 48];
    for j in 0..2 {
        for p in 0..24 {
            phi_c[j * 24 + p][j * 8 + proj_s3[p]] = 1;
        }
    }
    let mut phi_r = vec![vec![0u8; 8]; 24];
    for p in 0..24 {
        phi_r[p][proj_s3[p]] = 1;
    }
    assert_eq!(
        dense_matmul_mod2(&dx, &phi_c),
        dense_matmul_mod2(&phi_r, &dense_from_sparse(&q_s3.to_sparse().unwrap()))
    );

    // Quotient by N = {0} x <4> (order 2) -> S3 x Z4 over C2 (degree 12, multiplier 2)!
    let n_z2 = vec![idx(0, 0), idx(0, 4)];
    let (q_z2, proj_z2) = hx.quotient(&n_z2).unwrap();
    assert_eq!(q_z2.group().order(), 24);
    assert!(!q_z2.is_regular());
    assert_eq!(q_z2.degree(), 12);
    assert_eq!(proj_z2.len(), 24);
    let mut phi_c2 = vec![vec![0u8; 24]; 48];
    for j in 0..2 {
        for p in 0..24 {
            phi_c2[j * 24 + p][j * 12 + proj_z2[p]] = 1;
        }
    }
    let mut phi_r2 = vec![vec![0u8; 12]; 24];
    for p in 0..24 {
        phi_r2[p][proj_z2[p]] = 1;
    }
    assert_eq!(
        dense_matmul_mod2(&dx, &phi_c2),
        dense_matmul_mod2(&phi_r2, &dense_from_sparse(&q_z2.to_sparse().unwrap()))
    );

    // to_cyclic (Left cosets): u = (3, 2) in N_G(H) has element_order 4, orbit length 4 on G/H;
    // u_h = (3, 0) in H has element_order 2 in G, orbit length 1 on G/H!
    let lx = hx.to_cyclic(idx(3, 2), Side::Left).unwrap();
    assert_eq!(lx.check.lift(), 4);
    verify_lift_exact(&hx, &lx);
    let lz = hz
        .to_cyclic_with_variable_generators(&lx.variable_generators, lx.cosets)
        .unwrap();
    assert_eq!(lz.variable_perm, lx.variable_perm);
    verify_lift_exact(&hz, &lz);

    // u = (3, 0) in H has orbit length z = 1 < element_order(u) = 2!
    let lx_z1 = hx.to_cyclic(idx(3, 0), Side::Left).unwrap();
    assert_eq!(lx_z1.check.lift(), 1);
    verify_lift_exact(&hx, &lx_z1);

    // Left-coset generator outside N_G(H) rejected
    assert!(matches!(
        hx.to_cyclic(idx(1, 0), Side::Left),
        Err(GraphError::Value(_))
    ));

    // Right-coset family on all-Left monomial matrix (Kasai style):
    // w = (1, 1) has order 24 and acts freely on all 24 points of (S3 x Z8) / C2!
    let mono_left = GroupAlgebraParityCheck::with_stabilizer(
        Arc::clone(&g),
        Some(&h),
        1,
        2,
        vec![
            GroupBlock {
                row: 0,
                col: 0,
                side: Side::Left,
                elems: vec![idx(4, 3)],
            },
            GroupBlock {
                row: 0,
                col: 1,
                side: Side::Right,
                elems: vec![idx(0, 2), idx(3, 5)],
            },
        ],
    )
    .unwrap();
    let lift_r24 = mono_left.to_cyclic(idx(1, 1), Side::Right).unwrap();
    assert_eq!(lift_r24.check.lift(), 24);
    verify_lift_exact(&mono_left, &lift_r24);

    // Non-free Right-coset generator w = (3, 0) (reflection fixing coset H) -> Err!
    assert!(matches!(
        mono_left.to_cyclic(idx(3, 0), Side::Right),
        Err(GraphError::Value(_))
    ));

    // from_matrix_with_stabilizer recovers monomial Left + polynomial Right blocks!
    let re = GroupAlgebraParityCheck::from_matrix_with_stabilizer(
        &mono_left.to_sparse().unwrap(),
        Arc::clone(&g),
        Some(&h),
        &[vec![Side::Left, Side::Right]],
    )
    .unwrap();
    assert_eq!(re, mono_left);

    // Polynomial Left block on non-regular space rejected by from_matrix_with_stabilizer
    assert!(matches!(
        GroupAlgebraParityCheck::from_matrix_with_stabilizer(
            &hx.to_sparse().unwrap(),
            Arc::clone(&g),
            Some(&h),
            &[vec![Side::Left, Side::Right]],
        ),
        Err(GraphError::Value(_))
    ));
}
