use std::time::Instant;

use qec_graph::{FiniteGroup, GraphError, MAX_TABLE_ORDER};

fn dihedral_group(n: usize) -> FiniteGroup {
    // D_n of order 2n: elements 0..n are rotations r^k, n..2n are reflections s*r^k.
    // Relation: r^a * s = s * r^{-a}, so:
    //   r^a * r^b       = r^{(a+b) % n}
    //   r^a * (s r^b)   = s r^{(b - a) % n}
    //   (s r^a) * r^b   = s r^{(a + b) % n}
    //   (s r^a) * (s r^b) = r^{(b - a) % n}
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
    FiniteGroup::from_mul_table(order, mul).unwrap()
}

fn quaternion_q8() -> FiniteGroup {
    // 0: 1, 1: -1, 2: i, 3: -i, 4: j, 5: -j, 6: k, 7: -k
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
    let mul: Vec<u32> = raw.into_iter().flatten().collect();
    FiniteGroup::from_mul_table(8, mul).unwrap()
}

fn symmetric_group(n: usize) -> FiniteGroup {
    // Generate all permutations of 0..n in lexicographic order (identity is index 0).
    let mut perms: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = (0..n).collect();
    loop {
        perms.push(cur.clone());
        // Next lexicographic permutation
        let mut i = n.saturating_sub(1);
        while i > 0 && cur[i - 1] >= cur[i] {
            i -= 1;
        }
        if i == 0 {
            break;
        }
        let mut j = n - 1;
        while cur[j] <= cur[i - 1] {
            j -= 1;
        }
        cur.swap(i - 1, j);
        cur[i..].reverse();
    }
    let order = perms.len();
    let mut mul = vec![0u32; order * order];
    for (ia, pa) in perms.iter().enumerate() {
        for (ib, pb) in perms.iter().enumerate() {
            // (pa o pb)(x) = pa[pb[x]]
            let prod: Vec<usize> = (0..n).map(|x| pa[pb[x]]).collect();
            let ip = perms.binary_search(&prod).unwrap();
            mul[ia * order + ib] = ip as u32;
        }
    }
    FiniteGroup::from_mul_table(order, mul).unwrap()
}

fn alternating_a4() -> FiniteGroup {
    let s4 = symmetric_group(4);
    // Filter even permutations from S4 using parity of inversions on lexicographic order.
    let mut perms: Vec<Vec<usize>> = Vec::new();
    let mut cur = vec![0, 1, 2, 3];
    loop {
        let mut inv = 0;
        for i in 0..4 {
            for j in (i + 1)..4 {
                if cur[i] > cur[j] {
                    inv += 1;
                }
            }
        }
        if inv % 2 == 0 {
            perms.push(cur.clone());
        }
        let mut i = 3;
        while i > 0 && cur[i - 1] >= cur[i] {
            i -= 1;
        }
        if i == 0 {
            break;
        }
        let mut j = 3;
        while cur[j] <= cur[i - 1] {
            j -= 1;
        }
        cur.swap(i - 1, j);
        cur[i..].reverse();
    }
    assert_eq!(s4.order(), 24);
    assert_eq!(perms.len(), 12);
    let mut mul = vec![0u32; 144];
    for (ia, pa) in perms.iter().enumerate() {
        for (ib, pb) in perms.iter().enumerate() {
            let prod: Vec<usize> = (0..4).map(|x| pa[pb[x]]).collect();
            let ip = perms.binary_search(&prod).unwrap();
            mul[ia * 12 + ib] = ip as u32;
        }
    }
    FiniteGroup::from_mul_table(12, mul).unwrap()
}

fn direct_product(g: &FiniteGroup, h: &FiniteGroup) -> FiniteGroup {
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
    FiniteGroup::from_mul_table(n, mul).unwrap()
}

#[test]
fn abelian_and_cyclic_indexing_and_equality() {
    let c6 = FiniteGroup::cyclic(6).unwrap();
    let a6 = FiniteGroup::abelian(&[6]).unwrap();
    assert_eq!(c6, a6);
    assert_eq!(c6.order(), 6);
    assert_eq!(c6.moduli(), Some(&[6][..]));
    assert!(c6.is_abelian());

    let l = 4;
    let m = 6;
    let g = FiniteGroup::abelian(&[l, m]).unwrap();
    assert_eq!(g.order(), 24);
    assert_eq!(g.moduli(), Some(&[4, 6][..]));
    for p1 in 0..l {
        for q1 in 0..m {
            let i1 = p1 * m + q1;
            assert_eq!(g.mul(0, i1), i1);
            assert_eq!(g.mul(i1, 0), i1);
            let inv_i1 = ((l - p1) % l) * m + ((m - q1) % m);
            assert_eq!(g.inv(i1), inv_i1);
            for p2 in 0..l {
                for q2 in 0..m {
                    let i2 = p2 * m + q2;
                    let prod = ((p1 + p2) % l) * m + ((q1 + q2) % m);
                    assert_eq!(g.mul(i1, i2), prod);
                }
            }
        }
    }
}

#[test]
fn table_roundtrip_agrees_on_all_ops_including_i64_min() {
    for moduli in [&[1][..], &[7][..], &[3, 4][..], &[2, 2, 3][..]] {
        let g = FiniteGroup::abelian(moduli).unwrap();
        let tbl = g.to_mul_table().unwrap();
        let gt = FiniteGroup::from_mul_table(g.order(), tbl).unwrap();
        assert!(gt.is_abelian());
        assert_eq!(gt.moduli(), None);
        for a in 0..g.order() {
            assert_eq!(gt.inv(a), g.inv(a));
            assert_eq!(gt.element_order(a), g.element_order(a));
            for exp in [0i64, 1, -1, 2, -3, 17, -25, i64::MAX, i64::MIN] {
                assert_eq!(gt.pow(a, exp), g.pow(a, exp));
            }
            for b in 0..g.order() {
                assert_eq!(gt.mul(a, b), g.mul(a, b));
            }
        }
    }
}

#[test]
fn rejects_invalid_inputs_and_order5_non_associative_loop() {
    assert!(matches!(FiniteGroup::cyclic(0), Err(GraphError::Value(_))));
    assert!(matches!(
        FiniteGroup::abelian(&[]),
        Err(GraphError::Value(_))
    ));
    assert!(matches!(
        FiniteGroup::abelian(&[3, 0]),
        Err(GraphError::Value(_))
    ));
    assert!(matches!(
        FiniteGroup::abelian(&[usize::MAX, 2]),
        Err(GraphError::Shape(_))
    ));
    assert!(matches!(
        FiniteGroup::from_mul_table(0, vec![]),
        Err(GraphError::Value(_))
    ));
    // Over size cap (no allocation abort)
    assert!(matches!(
        FiniteGroup::from_mul_table(MAX_TABLE_ORDER + 1, vec![]),
        Err(GraphError::Memory(_))
    ));
    // Wrong length
    assert!(matches!(
        FiniteGroup::from_mul_table(2, vec![0, 1, 1]),
        Err(GraphError::Shape(_))
    ));
    // Out of range entry
    assert!(matches!(
        FiniteGroup::from_mul_table(2, vec![0, 1, 1, 2]),
        Err(GraphError::Index(_))
    ));
    // Non-identity at 0 (row 0 wrong)
    assert!(matches!(
        FiniteGroup::from_mul_table(2, vec![1, 0, 0, 1]),
        Err(GraphError::Value(_))
    ));
    // Non-Latin square (row 1 has duplicate 0)
    assert!(matches!(
        FiniteGroup::from_mul_table(3, vec![0, 1, 2, 1, 0, 0, 2, 2, 1]),
        Err(GraphError::Value(_))
    ));

    // Order-5 non-associative loop: identity at 0, Latin square, left_inv == right_inv
    // (every element is its own inverse, impossible for an odd-order group),
    // NOT associative: (1 * 2) * 4 = 3 * 4 = 1, while 1 * (2 * 4) = 1 * 3 = 4.
    let loop5: [[u32; 5]; 5] = [
        [0, 1, 2, 3, 4],
        [1, 0, 3, 4, 2],
        [2, 4, 0, 1, 3],
        [3, 2, 4, 0, 1],
        [4, 3, 1, 2, 0],
    ];
    let err = FiniteGroup::from_mul_table(5, loop5.into_iter().flatten().collect());
    assert!(matches!(err, Err(GraphError::Value(_))));

    // Also test a non-associative order-5 loop where left and right inverses disagree:
    // Row 1: 1*2 = 0, Row 2: 2*3 = 0 -> left_inv[0] != right_inv mismatch.
    let loop5_inv_mismatch: [[u32; 5]; 5] = [
        [0, 1, 2, 3, 4],
        [1, 3, 0, 4, 2],
        [2, 4, 3, 0, 1],
        [3, 2, 4, 1, 0],
        [4, 0, 1, 2, 3],
    ];
    let err2 = FiniteGroup::from_mul_table(5, loop5_inv_mismatch.into_iter().flatten().collect());
    assert!(matches!(err2, Err(GraphError::Value(_))));
}

#[test]
fn lights_associativity_test_1024_under_one_second() {
    let g = FiniteGroup::abelian(&[32, 32]).unwrap();
    let table = g.to_mul_table().unwrap();
    let start = Instant::now();
    let gt = FiniteGroup::from_mul_table(1024, table).unwrap();
    let elapsed = start.elapsed();
    assert_eq!(gt.order(), 1024);
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "1024-element Light's test took {:.3}s",
        elapsed.as_secs_f64()
    );
}

#[test]
fn conjugacy_classes_and_normal_subgroups_known_groups() {
    let s3 = symmetric_group(3);
    let d4 = dihedral_group(4);
    let q8 = quaternion_q8();
    let a4 = alternating_a4();
    let s4 = symmetric_group(4);
    let z2_3 = FiniteGroup::abelian(&[2, 2, 2]).unwrap();

    assert!(!s3.is_abelian());
    assert!(!d4.is_abelian());
    assert!(!q8.is_abelian());
    assert!(!a4.is_abelian());
    assert!(!s4.is_abelian());
    assert!(z2_3.is_abelian());

    assert_eq!(s3.conjugacy_classes().len(), 3);
    assert_eq!(d4.conjugacy_classes().len(), 5);
    assert_eq!(q8.conjugacy_classes().len(), 5);
    assert_eq!(a4.conjugacy_classes().len(), 4);
    assert_eq!(s4.conjugacy_classes().len(), 5);

    assert_eq!(s3.normal_subgroups(64).unwrap().len(), 3);
    assert_eq!(d4.normal_subgroups(64).unwrap().len(), 6);
    assert_eq!(q8.normal_subgroups(64).unwrap().len(), 6);
    assert_eq!(a4.normal_subgroups(64).unwrap().len(), 3);
    assert_eq!(s4.normal_subgroups(64).unwrap().len(), 4);
    assert_eq!(z2_3.normal_subgroups(64).unwrap().len(), 16);

    // Exact limit boundary: succeeds at exact count, fails at count - 1, never truncates.
    assert!(s3.normal_subgroups(3).is_ok());
    assert!(matches!(s3.normal_subgroups(2), Err(GraphError::Value(_))));
    assert!(matches!(s3.normal_subgroups(0), Err(GraphError::Value(_))));
    assert!(z2_3.normal_subgroups(16).is_ok());
    assert!(matches!(
        z2_3.normal_subgroups(15),
        Err(GraphError::Value(_))
    ));
}

#[test]
fn normal_subgroups_match_brute_force_on_small_groups() {
    let s3 = symmetric_group(3);
    let d4 = dihedral_group(4);
    let q8 = quaternion_q8();
    let c2 = FiniteGroup::cyclic(2).unwrap();
    let c3 = FiniteGroup::cyclic(3).unwrap();
    let groups = vec![
        FiniteGroup::cyclic(1).unwrap(),
        FiniteGroup::cyclic(6).unwrap(),
        FiniteGroup::abelian(&[2, 2]).unwrap(),
        FiniteGroup::abelian(&[2, 4]).unwrap(),
        FiniteGroup::abelian(&[2, 2, 2]).unwrap(),
        s3.clone(),
        d4.clone(),
        q8,
        direct_product(&s3, &c2),
        direct_product(&c2, &c3),
        direct_product(&d4, &c2),
        dihedral_group(8),
    ];

    for g in &groups {
        let n = g.order();
        assert!(n <= 16);
        let mut expected = Vec::new();
        // Enumerate all subsets containing 0 whose size divides n.
        for mask in (1u32..(1u32 << n)).step_by(2) {
            let sz = mask.count_ones() as usize;
            if n % sz != 0 {
                continue;
            }
            let subset: Vec<usize> = (0..n).filter(|&i| (mask & (1u32 << i)) != 0).collect();
            if g.is_normal_subgroup(&subset) {
                expected.push(subset);
            }
        }
        expected.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
        let got = g.normal_subgroups(1024).unwrap();
        assert_eq!(got, expected);
    }

    // Fast regression check: cyclic(65536) has only 17 normal subgroups and finishes quickly.
    let c65536 = FiniteGroup::cyclic(65536).unwrap();
    let t0 = Instant::now();
    let subs = c65536.normal_subgroups(64).unwrap();
    assert_eq!(subs.len(), 17);
    assert!(
        t0.elapsed().as_secs_f64() < 0.5,
        "cyclic(65536) normal_subgroups took {:.3}s",
        t0.elapsed().as_secs_f64()
    );
}

#[test]
fn quotient_homomorphism_and_non_normal_rejection() {
    let s3 = symmetric_group(3);
    let d6 = dihedral_group(6);
    let s4 = symmetric_group(4);

    for g in [&s3, &d6, &s4] {
        for normal in g.normal_subgroups(128).unwrap() {
            let (q, proj) = g.quotient(&normal).unwrap();
            assert_eq!(q.order() * normal.len(), g.order());
            assert_eq!(proj.len(), g.order());
            assert_eq!(proj[0], 0);
            for a in 0..g.order() {
                assert_eq!(q.inv(proj[a]), proj[g.inv(a)]);
                for b in 0..g.order() {
                    assert_eq!(proj[g.mul(a, b)], q.mul(proj[a], proj[b]));
                }
            }
        }
    }

    // Non-normal subgroup in S3: <(12)> = {e, (12)} (a transposition of order 2).
    let trans = (1..s3.order()).find(|&x| s3.element_order(x) == 2).unwrap();
    let non_normal = vec![0, trans];
    assert!(!s3.is_normal_subgroup(&non_normal));
    assert!(matches!(
        s3.quotient(&non_normal),
        Err(GraphError::Value(_))
    ));
    // Duplicate / out-of-range / empty checks
    assert!(!s3.is_normal_subgroup(&[]));
    assert!(!s3.is_normal_subgroup(&[0, 0]));
    assert!(!s3.is_normal_subgroup(&[0, 99]));
    assert!(matches!(s3.quotient(&[0, 0]), Err(GraphError::Index(_))));
    assert!(matches!(s3.quotient(&[0, 99]), Err(GraphError::Index(_))));
}

#[test]
fn cyclic_and_tanner_untouched_and_large_abelian_arithmetic() {
    let big = FiniteGroup::abelian(&[100_000, 100_000]).unwrap();
    assert_eq!(big.order(), 10_000_000_000);
    assert_eq!(big.element_order(1), 100_000);
    assert_eq!(big.element_order(100_000), 100_000);
    assert_eq!(big.pow(1, -1), 99_999);
    assert!(matches!(big.to_mul_table(), Err(GraphError::Memory(_))));
    assert!(matches!(
        big.normal_subgroups(10),
        Err(GraphError::Memory(_))
    ));
}
