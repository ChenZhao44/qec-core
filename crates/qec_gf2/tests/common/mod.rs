#![allow(dead_code)]

/// SplitMix64: a small deterministic generator for test matrices.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn chance(&mut self, numerator: u64, denominator: u64) -> bool {
        self.next_u64() % denominator < numerator
    }

    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, self.below(i + 1));
        }
        order
    }
}

/// A dense random 0/1 matrix with each entry set with probability `numerator / denominator`.
pub fn random_dense(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
    numerator: u64,
    denominator: u64,
) -> Vec<Vec<u8>> {
    (0..rows)
        .map(|_| {
            (0..cols)
                .map(|_| u8::from(rng.chance(numerator, denominator)))
                .collect()
        })
        .collect()
}

/// A sparse random matrix with `column_weight` distinct rows in every column.
pub fn random_column_weight(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
    column_weight: usize,
) -> Vec<Vec<u8>> {
    let mut h = vec![vec![0u8; cols]; rows];
    #[allow(clippy::needless_range_loop)]
    for col in 0..cols {
        let mut placed = 0;
        while placed < column_weight.min(rows) {
            let row = rng.below(rows);
            if h[row][col] == 0 {
                h[row][col] = 1;
                placed += 1;
            }
        }
    }
    h
}

/// Rank by textbook Gaussian elimination on bytes.
pub fn naive_rank(h: &[Vec<u8>]) -> usize {
    let mut m: Vec<Vec<u8>> = h.to_vec();
    let rows = m.len();
    let cols = m.first().map_or(0, Vec::len);
    let mut rank = 0;
    for col in 0..cols {
        let Some(pivot) = (rank..rows).find(|&r| m[r][col] == 1) else {
            continue;
        };
        m.swap(rank, pivot);
        let pivot_row = m[rank].clone();
        for (r, row) in m.iter_mut().enumerate() {
            if r != rank && row[col] == 1 {
                for (value, &p) in row.iter_mut().zip(&pivot_row) {
                    *value ^= p;
                }
            }
        }
        rank += 1;
    }
    rank
}

pub fn columns(h: &[Vec<u8>], selected: &[usize]) -> Vec<Vec<u8>> {
    h.iter()
        .map(|row| selected.iter().map(|&c| row[c]).collect())
        .collect()
}

/// The greedy pivot columns: each column in `order` that raises the rank of
/// the columns kept before it.
pub fn naive_greedy_pivots(h: &[Vec<u8>], order: &[usize]) -> Vec<usize> {
    let mut kept = Vec::new();
    for &col in order {
        kept.push(col);
        if naive_rank(&columns(h, &kept)) < kept.len() {
            kept.pop();
        }
    }
    kept
}

pub fn multiply(h: &[Vec<u8>], x: &[u8]) -> Vec<u8> {
    h.iter()
        .map(|row| row.iter().zip(x).fold(0u8, |acc, (&a, &b)| acc ^ (a & b)))
        .collect()
}

pub fn column_rows(h: &[Vec<u8>], col: usize) -> Vec<u32> {
    (0..h.len())
        .filter(|&r| h[r][col] == 1)
        .map(|r| r as u32)
        .collect()
}
