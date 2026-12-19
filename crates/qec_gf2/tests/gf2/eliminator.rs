use qec_gf2::{bits, BitVec, ColumnEliminator, Pushed, Reduction};

use crate::common::{
    column_rows, columns, multiply, naive_greedy_pivots, naive_rank, random_column_weight,
    random_dense, Rng,
};

const REDUCTIONS: [Reduction; 2] = [Reduction::Forward, Reduction::Full];

fn cases(seed: u64) -> Vec<Vec<Vec<u8>>> {
    let mut rng = Rng::new(seed);
    vec![
        random_dense(&mut rng, 6, 10, 1, 2),
        random_column_weight(&mut rng, 20, 50, 3),
        random_column_weight(&mut rng, 70, 140, 4),
        random_dense(&mut rng, 65, 40, 1, 5),
        random_column_weight(&mut rng, 130, 260, 3),
    ]
}

fn push_all(
    h: &[Vec<u8>],
    order: &[usize],
    reduction: Reduction,
) -> (Vec<usize>, ColumnEliminator) {
    let mut eliminator = ColumnEliminator::new(h.len(), reduction);
    let mut pivots = Vec::new();
    for &col in order {
        match eliminator.push_column(&column_rows(h, col)) {
            Pushed::Pivot(index) => {
                assert_eq!(index, pivots.len());
                pivots.push(col);
            }
            Pushed::Dependent => {}
        }
    }
    (pivots, eliminator)
}

fn expand(coefficients: &BitVec, pivots: &[usize], cols: usize) -> Vec<u8> {
    let mut x = vec![0u8; cols];
    for i in coefficients.iter_ones() {
        x[pivots[i]] = 1;
    }
    x
}

#[test]
fn pivots_are_the_greedy_independent_columns_in_push_order() {
    let mut rng = Rng::new(31);
    for h in cases(30) {
        let order = rng.permutation(h[0].len());
        let expected = naive_greedy_pivots(&h, &order);
        for reduction in REDUCTIONS {
            let (pivots, eliminator) = push_all(&h, &order, reduction);
            assert_eq!(pivots, expected, "{reduction:?}");
            assert_eq!(eliminator.rank(), naive_rank(&h));
            let rows: Vec<Vec<u8>> = (0..pivots.len())
                .map(|i| h[eliminator.pivot_row(i)].clone())
                .collect();
            assert_eq!(naive_rank(&columns(&rows, &pivots)), pivots.len());
        }
    }
}

#[test]
fn dependent_columns_expand_over_earlier_pivots() {
    let mut rng = Rng::new(32);
    for h in cases(33) {
        let cols = h[0].len();
        let order = rng.permutation(cols);
        for reduction in REDUCTIONS {
            let mut eliminator = ColumnEliminator::new(h.len(), reduction);
            let mut pivots = Vec::new();
            let mut coefficients = BitVec::zeros(0);
            for &col in &order {
                let column = column_rows(&h, col);
                match eliminator.push_column(&column) {
                    Pushed::Pivot(_) => pivots.push(col),
                    Pushed::Dependent => {
                        eliminator.last_coefficients(&mut coefficients);
                        assert_eq!(coefficients.len(), pivots.len());
                        let x = expand(&coefficients, &pivots, cols);
                        let mut unit = vec![0u8; cols];
                        unit[col] = 1;
                        assert_eq!(multiply(&h, &x), multiply(&h, &unit), "{reduction:?}");
                        if matches!(reduction, Reduction::Full) {
                            let reduced = eliminator.reduced();
                            for i in 0..pivots.len() {
                                assert_eq!(bits::get(reduced, i), coefficients.get(i));
                            }
                            assert!(!bits::any_in(reduced, pivots.len(), h.len()));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn target_enters_the_span_exactly_when_the_pivots_reach_it() {
    let mut rng = Rng::new(34);
    for h in cases(35) {
        let cols = h[0].len();
        let order = rng.permutation(cols);
        let error: Vec<u8> = (0..cols).map(|_| u8::from(rng.chance(1, 6))).collect();
        let y = multiply(&h, &error);
        let y_rows: Vec<u32> = (0..h.len())
            .filter(|&r| y[r] == 1)
            .map(|r| r as u32)
            .collect();
        for reduction in REDUCTIONS {
            let mut eliminator = ColumnEliminator::new(h.len(), reduction);
            eliminator.set_target(&y_rows);
            let mut pivots = Vec::new();
            for &col in &order {
                if let Pushed::Pivot(_) = eliminator.push_column(&column_rows(&h, col)) {
                    pivots.push(col);
                }
                let mut with_y = columns(&h, &pivots);
                for (row, &bit) in with_y.iter_mut().zip(&y) {
                    row.push(bit);
                }
                let expected = naive_rank(&with_y) == pivots.len();
                assert_eq!(eliminator.target_in_span(), expected, "{reduction:?}");
            }
            let mut coefficients = BitVec::zeros(0);
            eliminator.solve_target(&mut coefficients);
            let x = expand(&coefficients, &pivots, cols);
            assert_eq!(multiply(&h, &x), y, "{reduction:?}");
            assert!(eliminator.target_in_span());
            eliminator.solve_target(&mut coefficients);
            assert_eq!(expand(&coefficients, &pivots, cols), x);
        }
    }
}

#[test]
fn target_outside_the_span_is_reported() {
    let h = vec![vec![1u8, 0, 1], vec![0, 1, 1], vec![1, 1, 0]];
    for reduction in REDUCTIONS {
        let mut eliminator = ColumnEliminator::new(3, reduction);
        eliminator.set_target(&[0]);
        for col in 0..3 {
            eliminator.push_column(&column_rows(&h, col));
        }
        assert_eq!(eliminator.rank(), 2);
        assert!(!eliminator.target_in_span());
    }
}

#[test]
fn flipping_target_rows_matches_setting_the_target() {
    let mut rng = Rng::new(36);
    let h = random_column_weight(&mut rng, 40, 90, 3);
    let order = rng.permutation(90);
    for reduction in REDUCTIONS {
        let mut flipped = ColumnEliminator::new(40, reduction);
        let mut set = ColumnEliminator::new(40, reduction);
        let mut ones = Vec::new();
        for (step, &col) in order.iter().enumerate() {
            flipped.push_column(&column_rows(&h, col));
            set.push_column(&column_rows(&h, col));
            if step % 7 == 0 {
                let row = rng.below(40);
                flipped.flip_target_row(row);
                if let Some(at) = ones.iter().position(|&r| r == row as u32) {
                    ones.remove(at);
                } else {
                    ones.push(row as u32);
                }
                set.set_target(&ones);
                assert_eq!(flipped.target_in_span(), set.target_in_span());
            }
        }
        let (mut a, mut b) = (BitVec::zeros(0), BitVec::zeros(0));
        flipped.solve_target(&mut a);
        set.solve_target(&mut b);
        assert_eq!(a, b);
    }
}

#[test]
fn growing_rows_matches_eliminating_with_every_row() {
    let mut rng = Rng::new(37);
    let h = random_column_weight(&mut rng, 150, 300, 3);
    let mut order: Vec<usize> = (0..300).collect();
    order.sort_by_key(|&c| column_rows(&h, c).last().copied().unwrap_or(0));
    let error: Vec<u8> = (0..300).map(|_| u8::from(rng.chance(1, 10))).collect();
    let y = multiply(&h, &error);
    let y_rows: Vec<u32> = (0..150).filter(|&r| y[r] == 1).map(|r| r as u32).collect();
    for reduction in REDUCTIONS {
        let (expected_pivots, mut full) = push_all(&h, &order, reduction);
        full.set_target(&y_rows);
        let mut grown = ColumnEliminator::new(1, reduction);
        let mut pivots = Vec::new();
        for &col in &order {
            let rows = column_rows(&h, col);
            let needed = rows.last().map_or(0, |&r| r as usize + 1);
            if needed > grown.rows() {
                grown.grow_rows(needed);
            }
            if let Pushed::Pivot(_) = grown.push_column(&rows) {
                pivots.push(col);
            }
        }
        assert_eq!(pivots, expected_pivots);
        grown.grow_rows(150);
        grown.set_target(&y_rows);
        assert!(grown.target_in_span());
        let (mut a, mut b) = (BitVec::zeros(0), BitVec::zeros(0));
        grown.solve_target(&mut a);
        full.solve_target(&mut b);
        assert_eq!(a, b);
    }
}

#[test]
fn reset_reuses_the_eliminator() {
    let mut rng = Rng::new(38);
    let h = random_column_weight(&mut rng, 30, 60, 3);
    let order = rng.permutation(60);
    let (expected, _) = push_all(&h, &order, Reduction::Full);
    let mut eliminator = ColumnEliminator::new(5, Reduction::Full);
    eliminator.push_column(&[0, 1]);
    eliminator.reset(30);
    assert_eq!((eliminator.rows(), eliminator.rank()), (30, 0));
    let mut pivots = Vec::new();
    for &col in &order {
        if let Pushed::Pivot(_) = eliminator.push_column(&column_rows(&h, col)) {
            pivots.push(col);
        }
    }
    assert_eq!(pivots, expected);
}

#[test]
#[should_panic(expected = "not dependent")]
fn last_coefficients_after_pivot_panics() {
    let mut elim = ColumnEliminator::new(3, Reduction::Full);
    assert_eq!(elim.push_column(&[0]), Pushed::Pivot(0));
    let mut coeff = BitVec::zeros(0);
    elim.last_coefficients(&mut coeff);
}

#[test]
#[should_panic(expected = "out of range")]
fn push_column_out_of_range_panics() {
    let mut elim = ColumnEliminator::new(3, Reduction::Forward);
    elim.push_column(&[3]);
}

#[test]
fn eliminator_exact_word_boundary_rows_and_target_flips() {
    let mut rng = Rng::new(777);
    for rows in [64usize, 128] {
        let cols = rows + 20;
        let h = random_column_weight(&mut rng, rows, cols, 4);
        let order = rng.permutation(cols);
        let truth: Vec<u8> = (0..cols).map(|_| u8::from(rng.chance(1, 5))).collect();
        let y = multiply(&h, &truth);
        let y_rows: Vec<u32> = y
            .iter()
            .enumerate()
            .filter_map(|(r, &v)| (v == 1).then_some(r as u32))
            .collect();
        for reduction in [Reduction::Forward, Reduction::Full] {
            let mut elim = ColumnEliminator::new(rows, reduction);
            elim.set_target(&y_rows);
            let mut pivots = Vec::new();
            for &c in &order {
                if let Pushed::Pivot(_) = elim.push_column(&column_rows(&h, c)) {
                    pivots.push(c);
                }
            }
            assert!(elim.target_in_span());
            let mut coeff = BitVec::zeros(0);
            elim.solve_target(&mut coeff);
            let mut x = vec![0u8; cols];
            for p in coeff.iter_ones() {
                x[pivots[p]] = 1;
            }
            assert_eq!(multiply(&h, &x), y);

            // Also verify incremental target row flipping after full rank / growth.
            elim.set_target(&[]);
            for &r in &y_rows {
                elim.flip_target_row(r as usize);
            }
            assert!(elim.target_in_span());
            let mut coeff2 = BitVec::zeros(0);
            elim.solve_target(&mut coeff2);
            assert_eq!(coeff2, coeff);
        }
    }
}

#[test]
fn set_target_and_flip_before_same_stride_grow_rows_keep_new_rows_zero() {
    for reduction in [Reduction::Forward, Reduction::Full] {
        // Start with 65 rows (stride = 2), grow to 120 (stride stays 2, same-stride growth),
        // also test reset() from a larger stride back to smaller rows followed by growth.
        let mut elim = ColumnEliminator::new(130, reduction);
        elim.push_column(&[0, 129]);
        elim.set_target(&[0, 129]);
        elim.reset(65);
        assert_eq!(elim.rows(), 65);
        elim.set_target(&[0, 64]);
        elim.flip_target_row(1);
        assert_eq!(elim.push_column(&[0, 1]), Pushed::Pivot(0));
        assert_eq!(elim.push_column(&[64]), Pushed::Pivot(1));
        assert!(elim.target_in_span());

        // Same-stride growth (65 -> 80, stride still >= 2): new rows must remain zero.
        elim.grow_rows(80);
        assert!(elim.target_in_span());
        let mut coeff = BitVec::zeros(0);
        elim.solve_target(&mut coeff);
        assert_eq!(coeff.iter_ones().collect::<Vec<_>>(), vec![0, 1]);

        // Flipping a newly grown row moves the target out of span until a column covers it.
        elim.flip_target_row(79);
        assert!(!elim.target_in_span());
        assert_eq!(elim.push_column(&[79]), Pushed::Pivot(2));
        assert!(elim.target_in_span());
        elim.solve_target(&mut coeff);
        assert_eq!(coeff.iter_ones().collect::<Vec<_>>(), vec![0, 1, 2]);
    }
}
