//! Word-level helpers on bit-packed slices: bit `i` lives in word `i / 64`
//! at bit `i % 64`.

pub type Word = u64;
pub const WORD_BITS: usize = Word::BITS as usize;

#[inline]
pub const fn words_for(bits: usize) -> usize {
    bits.div_ceil(WORD_BITS)
}

#[inline]
pub fn get(words: &[Word], i: usize) -> bool {
    (words[i / WORD_BITS] >> (i % WORD_BITS)) & 1 == 1
}

#[inline]
pub fn set(words: &mut [Word], i: usize) {
    words[i / WORD_BITS] |= 1 << (i % WORD_BITS);
}

#[inline]
pub fn unset(words: &mut [Word], i: usize) {
    words[i / WORD_BITS] &= !(1 << (i % WORD_BITS));
}

#[inline]
pub fn assign(words: &mut [Word], i: usize, value: bool) {
    if value {
        set(words, i);
    } else {
        unset(words, i);
    }
}

#[inline]
pub fn flip(words: &mut [Word], i: usize) {
    words[i / WORD_BITS] ^= 1 << (i % WORD_BITS);
}

/// Exchanges bits `a` and `b`.
#[inline]
pub fn swap(words: &mut [Word], a: usize, b: usize) {
    if get(words, a) != get(words, b) {
        flip(words, a);
        flip(words, b);
    }
}

/// `dst ^= src` over the shorter of the two.
#[inline]
pub fn xor_assign(dst: &mut [Word], src: &[Word]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d ^= *s;
    }
}

#[inline]
pub fn count_ones(words: &[Word]) -> usize {
    words.iter().map(|w| w.count_ones() as usize).sum()
}

/// GF(2) inner product parity (`popcount(a & b) mod 2`), computed by folding
/// wordwise `a & b` via XOR before a single `count_ones`.
#[inline]
pub(crate) fn dot_parity(a: &[Word], b: &[Word]) -> bool {
    let acc = a.iter().zip(b).fold(0u64, |acc, (&x, &y)| acc ^ (x & y));
    acc.count_ones() & 1 == 1
}

/// Pack 8 bytes (by LSB) into the lowest 8 bits of a `u64` without branches.
#[inline]
fn pack_8_lsb(bytes: [u8; 8]) -> u64 {
    let x = u64::from_le_bytes(bytes) & 0x0101_0101_0101_0101;
    x.wrapping_mul(0x0102_0408_1020_4080) >> 56
}

/// Pack 8 bytes (`b != 0`) into the lowest 8 bits of a `u64` without branches.
#[inline]
fn pack_8_nonzero(bytes: [u8; 8]) -> u64 {
    let x = u64::from_le_bytes(bytes);
    let lo = x & 0x7f7f_7f7f_7f7f_7f7f;
    let nz = ((x | lo.wrapping_add(0x7f7f_7f7f_7f7f_7f7f)) & 0x8080_8080_8080_8080) >> 7;
    nz.wrapping_mul(0x0102_0408_1020_4080) >> 56
}

/// Pack a byte slice into `dst` (length `>= words_for(src.len())`), using each
/// byte's LSB (`b & 1`). Trailing padding bits in the final written word are zero.
#[inline]
pub(crate) fn pack_row_lsb(src: &[u8], dst: &mut [Word]) {
    let mut chunks = src.chunks_exact(WORD_BITS);
    let mut word_idx = 0;
    for chunk in &mut chunks {
        let mut w = 0u64;
        for (k, sub) in chunk.chunks_exact(8).enumerate() {
            let arr: [u8; 8] = sub.try_into().unwrap();
            w |= pack_8_lsb(arr) << (k * 8);
        }
        dst[word_idx] = w;
        word_idx += 1;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut w = 0u64;
        let mut sub_chunks = rem.chunks_exact(8);
        let mut bit = 0;
        for sub in &mut sub_chunks {
            let arr: [u8; 8] = sub.try_into().unwrap();
            w |= pack_8_lsb(arr) << bit;
            bit += 8;
        }
        for &b in sub_chunks.remainder() {
            w |= u64::from(b & 1) << bit;
            bit += 1;
        }
        dst[word_idx] = w;
    }
}

/// Pack a byte slice into `dst` (length `>= words_for(src.len())`), treating any
/// nonzero byte as `1`. Trailing padding bits in the final written word are zero.
#[inline]
pub(crate) fn pack_row_nonzero(src: &[u8], dst: &mut [Word]) {
    let mut chunks = src.chunks_exact(WORD_BITS);
    let mut word_idx = 0;
    for chunk in &mut chunks {
        let mut w = 0u64;
        for (k, sub) in chunk.chunks_exact(8).enumerate() {
            let arr: [u8; 8] = sub.try_into().unwrap();
            w |= pack_8_nonzero(arr) << (k * 8);
        }
        dst[word_idx] = w;
        word_idx += 1;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut w = 0u64;
        let mut sub_chunks = rem.chunks_exact(8);
        let mut bit = 0;
        for sub in &mut sub_chunks {
            let arr: [u8; 8] = sub.try_into().unwrap();
            w |= pack_8_nonzero(arr) << bit;
            bit += 8;
        }
        for &b in sub_chunks.remainder() {
            w |= u64::from(b != 0) << bit;
            bit += 1;
        }
        dst[word_idx] = w;
    }
}

/// Mask of the bits at or above `bit % 64` within its word.
#[inline]
fn from_bit(bit: usize) -> Word {
    Word::MAX << (bit % WORD_BITS)
}

/// The lowest set bit in `[from, to)`.
#[inline]
pub fn next_one(words: &[Word], from: usize, to: usize) -> Option<usize> {
    if from >= to {
        return None;
    }
    let last = (to - 1) / WORD_BITS;
    let mut index = from / WORD_BITS;
    let mut word = words[index] & from_bit(from);
    loop {
        if word != 0 {
            let bit = index * WORD_BITS + word.trailing_zeros() as usize;
            return (bit < to).then_some(bit);
        }
        if index == last {
            return None;
        }
        index += 1;
        word = words[index];
    }
}

/// Whether any bit in `[from, to)` is set.
#[inline]
pub fn any_in(words: &[Word], from: usize, to: usize) -> bool {
    next_one(words, from, to).is_some()
}

/// Ascending indices of the set bits.
pub fn iter_ones(words: &[Word]) -> Ones<'_> {
    Ones {
        words,
        index: 0,
        current: words.first().copied().unwrap_or(0),
    }
}

pub struct Ones<'a> {
    words: &'a [Word],
    index: usize,
    current: Word,
}

impl Iterator for Ones<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            self.index += 1;
            self.current = *self.words.get(self.index)?;
        }
        let bit = self.current.trailing_zeros() as usize;
        self.current &= self.current - 1;
        Some(self.index * WORD_BITS + bit)
    }
}
