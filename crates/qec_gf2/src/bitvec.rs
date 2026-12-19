use crate::bits::{self, Word};

/// An owned bit vector; bits past `len` are always zero.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct BitVec {
    words: Vec<Word>,
    len: usize,
}

impl BitVec {
    pub fn zeros(len: usize) -> Self {
        Self {
            words: vec![0; bits::words_for(len)],
            len,
        }
    }

    /// One bit per byte; any nonzero byte is a one.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut v = Self::zeros(bytes.len());
        for (i, &b) in bytes.iter().enumerate() {
            if b != 0 {
                bits::set(&mut v.words, i);
            }
        }
        v
    }

    /// Build a vector of length `len` with ones at `ones` (idempotent on duplicates).
    ///
    /// # Panics
    ///
    /// Panics if any index in `ones` is `>= len`.
    pub fn from_ones(len: usize, ones: &[usize]) -> Self {
        let mut v = Self::zeros(len);
        for &i in ones {
            v.set(i, true);
        }
        v
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Value of bit `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.len()`.
    #[inline]
    pub fn get(&self, i: usize) -> bool {
        assert!(i < self.len, "bit {i} out of range for length {}", self.len);
        bits::get(&self.words, i)
    }

    /// Set bit `i` to `value`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.len()`.
    #[inline]
    pub fn set(&mut self, i: usize, value: bool) {
        assert!(i < self.len, "bit {i} out of range for length {}", self.len);
        bits::assign(&mut self.words, i, value);
    }

    /// Flip bit `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.len()`.
    #[inline]
    pub fn flip(&mut self, i: usize) {
        assert!(i < self.len, "bit {i} out of range for length {}", self.len);
        bits::flip(&mut self.words, i);
    }

    /// Clears every bit, keeping the length.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Changes the length; new bits are zero.
    pub fn resize(&mut self, len: usize) {
        self.words.resize(bits::words_for(len), 0);
        self.len = len;
        let tail = len % bits::WORD_BITS;
        if tail != 0 {
            if let Some(last) = self.words.last_mut() {
                *last &= (1 << tail) - 1;
            }
        }
    }

    pub fn count_ones(&self) -> usize {
        bits::count_ones(&self.words)
    }

    pub fn is_zero(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    pub fn iter_ones(&self) -> bits::Ones<'_> {
        bits::iter_ones(&self.words)
    }

    /// In-place XOR with `other`.
    ///
    /// # Panics
    ///
    /// Panics if `self.len() != other.len()`.
    pub fn xor_assign(&mut self, other: &BitVec) {
        assert_eq!(self.len, other.len, "bit vector lengths differ");
        bits::xor_assign(&mut self.words, &other.words);
    }

    pub fn words(&self) -> &[Word] {
        &self.words
    }

    /// The packed words; callers keep bits past `len` zero.
    pub fn words_mut(&mut self) -> &mut [Word] {
        &mut self.words
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        (0..self.len)
            .map(|i| u8::from(bits::get(&self.words, i)))
            .collect()
    }
}
