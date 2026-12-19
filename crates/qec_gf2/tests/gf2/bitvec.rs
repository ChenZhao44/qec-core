use qec_gf2::{bits, BitVec};

use crate::common::Rng;

#[test]
fn zeros_has_length_and_no_ones() {
    let v = BitVec::zeros(130);
    assert_eq!(v.len(), 130);
    assert!(!v.is_empty());
    assert!(v.is_zero());
    assert_eq!(v.count_ones(), 0);
    assert_eq!(v.words().len(), 3);
    assert!(BitVec::zeros(0).is_empty());
}

#[test]
fn set_get_flip_round_trip() {
    let mut v = BitVec::zeros(200);
    v.set(0, true);
    v.set(63, true);
    v.set(64, true);
    v.flip(199);
    v.flip(5);
    v.flip(5);
    assert!(v.get(0) && v.get(63) && v.get(64) && v.get(199));
    assert!(!v.get(5) && !v.get(1));
    v.set(63, false);
    assert!(!v.get(63));
    assert_eq!(v.iter_ones().collect::<Vec<_>>(), vec![0, 64, 199]);
    assert_eq!(v.count_ones(), 3);
}

#[test]
fn bytes_and_ones_constructors_agree() {
    let bytes = [0u8, 1, 0, 3, 0, 0, 1];
    let from_bytes = BitVec::from_bytes(&bytes);
    let from_ones = BitVec::from_ones(7, &[1, 3, 6]);
    assert_eq!(from_bytes, from_ones);
    assert_eq!(from_bytes.to_bytes(), vec![0, 1, 0, 1, 0, 0, 1]);
}

#[test]
fn xor_assign_matches_bytewise_xor() {
    let mut rng = Rng::new(7);
    for len in [1usize, 63, 64, 65, 300] {
        let a: Vec<u8> = (0..len).map(|_| (rng.next_u64() & 1) as u8).collect();
        let b: Vec<u8> = (0..len).map(|_| (rng.next_u64() & 1) as u8).collect();
        let mut v = BitVec::from_bytes(&a);
        v.xor_assign(&BitVec::from_bytes(&b));
        let expected: Vec<u8> = a.iter().zip(&b).map(|(x, y)| x ^ y).collect();
        assert_eq!(v.to_bytes(), expected);
    }
}

#[test]
fn clear_and_resize_keep_padding_zero() {
    let mut v = BitVec::from_ones(70, &[1, 69]);
    v.resize(66);
    assert_eq!(v.len(), 66);
    assert_eq!(v.iter_ones().collect::<Vec<_>>(), vec![1]);
    v.resize(140);
    assert_eq!(v.iter_ones().collect::<Vec<_>>(), vec![1]);
    v.clear();
    assert!(v.is_zero());
    assert_eq!(v.len(), 140);
}

#[test]
fn word_helpers_find_next_one_in_range() {
    let mut words = vec![0u64; 3];
    for i in [3usize, 64, 130] {
        bits::set(&mut words, i);
    }
    assert_eq!(bits::next_one(&words, 0, 192), Some(3));
    assert_eq!(bits::next_one(&words, 4, 192), Some(64));
    assert_eq!(bits::next_one(&words, 65, 192), Some(130));
    assert_eq!(bits::next_one(&words, 65, 130), None);
    assert_eq!(bits::next_one(&words, 131, 192), None);
    assert!(bits::get(&words, 64));
    bits::flip(&mut words, 64);
    assert!(!bits::get(&words, 64));
    bits::swap(&mut words, 3, 100);
    assert!(!bits::get(&words, 3) && bits::get(&words, 100));
    assert_eq!(bits::count_ones(&words), 2);
    assert!(!bits::any_in(&words, 0, 100));
    assert!(bits::any_in(&words, 0, 101));
    assert_eq!(bits::words_for(0), 0);
    assert_eq!(bits::words_for(64), 1);
    assert_eq!(bits::words_for(65), 2);
}

#[test]
fn from_bytes_handles_all_byte_values_without_lane_carry() {
    // Verify every byte 0..=255 in every lane 0..8 never carries into neighbor lanes.
    for lane in 0..8 {
        for val in 0u8..=255u8 {
            let mut bytes = [0u8; 8];
            bytes[lane] = val;
            let v = BitVec::from_bytes(&bytes);
            for i in 0..8 {
                let expected = i == lane && val != 0;
                assert_eq!(v.get(i), expected, "lane={lane}, val={val}, i={i}");
            }
        }
    }
    // Mix high-bit and low-bit nonzero values across word boundaries.
    for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 128, 131] {
        let bytes: Vec<u8> = (0..len)
            .map(|i| match i % 5 {
                0 => 0,
                1 => 1,
                2 => 0x7f,
                3 => 0x80,
                _ => 0xff,
            })
            .collect();
        let v = BitVec::from_bytes(&bytes);
        let expected: Vec<u8> = bytes.iter().map(|&b| u8::from(b != 0)).collect();
        assert_eq!(v.to_bytes(), expected, "len={len}");
    }
}
