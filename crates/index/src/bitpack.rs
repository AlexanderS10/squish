//! LSB-first unsigned integer packing without an in-band width byte.

/// Appends a byte-aligned section of values that fit in `width` bits (0..=32).
pub fn pack<T: Copy + Into<u32>>(values: &[T], width: u32, out: &mut Vec<u8>) {
    assert!(width <= 32);
    if width == 0 {
        debug_assert!(values.iter().all(|&value| value.into() == 0));
        return;
    }
    let mut bucket = 0u64;
    let mut pending = 0;
    for &value in values {
        let value = u64::from(value.into());
        debug_assert!(value < 1u64 << width);
        bucket |= value << pending;
        pending += width;
        let bytes = pending / 8;
        out.extend_from_slice(&bucket.to_le_bytes()[..bytes as usize]);
        bucket >>= bytes * 8;
        pending %= 8;
    }
    if pending != 0 {
        out.push(bucket as u8);
    }
}

#[inline]
fn word(src: &[u8]) -> u64 {
    if let Some(bytes) = src.first_chunk::<8>() {
        u64::from_le_bytes(*bytes)
    } else {
        let mut bytes = [0; 8];
        bytes[..src.len()].copy_from_slice(src);
        u64::from_le_bytes(bytes)
    }
}

/// Gets one packed value in O(1). The section must contain the requested value.
#[inline]
pub fn get(src: &[u8], i: usize, width: u32) -> u32 {
    debug_assert!(width <= 32);
    if width == 0 {
        return 0;
    }
    let bit = i * width as usize;
    ((word(&src[bit / 8..]) >> (bit % 8)) & ((1u64 << width) - 1)) as u32
}

/// Gets one packed code of width 0..=8. The section must contain the requested code.
#[inline]
pub fn get_u8(src: &[u8], i: usize, width: u32) -> u8 {
    debug_assert!(width <= 8);
    match width {
        0 => 0,
        8 => src[i],
        4 => (src[i / 2] >> (4 * (i % 2))) & 0xf,
        _ => {
            let bit = i * width as usize;
            let tail = &src[bit / 8..];
            let word = if let Some(bytes) = tail.first_chunk::<2>() {
                u16::from_le_bytes(*bytes)
            } else {
                u16::from(tail[0])
            };
            ((word >> (bit % 8)) & ((1u16 << width) - 1)) as u8
        }
    }
}

#[inline(always)]
fn group<const W: usize>(src: &[u8]) -> [u32; 8] {
    // Eight W-bit values start and end on byte boundaries and use exactly W bytes.
    let mut words = [0u64; 4];
    for (dst, bytes) in words.iter_mut().zip(src.chunks(8)) {
        *dst = word(bytes);
    }
    #[inline(always)]
    fn lane<const W: usize, const I: usize>(words: &[u64; 4]) -> u32 {
        let bit = I * W;
        let shift = bit % 64;
        let mut value = words[bit / 64] >> shift;
        if shift + W > 64 {
            value |= words[bit / 64 + 1] << (64 - shift);
        }
        (value & ((1u64 << W) - 1)) as u32
    }
    [
        lane::<W, 0>(&words),
        lane::<W, 1>(&words),
        lane::<W, 2>(&words),
        lane::<W, 3>(&words),
        lane::<W, 4>(&words),
        lane::<W, 5>(&words),
        lane::<W, 6>(&words),
        lane::<W, 7>(&words),
    ]
}

#[inline(always)]
fn decode<const W: usize>(src: &[u8], out: &mut [u32], mut transform: impl FnMut(u32) -> u32) {
    assert!(W <= 32 && src.len() >= (out.len() * W).div_ceil(8));
    if W == 0 {
        for dst in out {
            *dst = transform(0);
        }
        return;
    }
    let (groups, tail) = out.as_chunks_mut::<8>();
    let (prefix, rest) = src.split_at(groups.len() * W);
    let (packed_groups, _) = prefix.as_chunks::<W>();
    for (dst, bytes) in groups.iter_mut().zip(packed_groups) {
        let [a, b, c, d, e, f, g, h] = group::<W>(bytes);
        *dst = [
            transform(a),
            transform(b),
            transform(c),
            transform(d),
            transform(e),
            transform(f),
            transform(g),
            transform(h),
        ];
    }
    for (i, dst) in tail.iter_mut().enumerate() {
        *dst = transform(get(rest, i, W as u32));
    }
}

/// Unpacks `n` values at constant width `W` into the first `n` outputs.
pub fn unpack<const W: usize>(src: &[u8], n: usize, out: &mut [u32]) {
    decode::<W>(src, &mut out[..n], |value| value);
}

/// Fuses unpacking and gap-plus-one prefix sums. Use `u32::MAX` for the first block's
/// base of −1. The caller must check for non-increasing docids on unverified input.
pub fn unpack_gaps<const W: usize>(src: &[u8], n: usize, mut base: u32, out: &mut [u32]) {
    decode::<W>(src, &mut out[..n], |gap| {
        base = base.wrapping_add(gap).wrapping_add(1);
        base
    });
}

macro_rules! dispatch {
    ($width:expr, $unpack:ident, $args:tt; $($w:literal),+) => {
        match $width {
            $($w => $unpack::<$w> $args,)+
            _ => panic!("packing width exceeds 32"),
        }
    };
}

macro_rules! all_widths {
    ($width:expr, $unpack:ident, $($arg:expr),+) => {
        dispatch!($width, $unpack, ($($arg),+);
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
    };
}

/// Dispatches whole-section unpacking for a width read from the file.
pub fn unpack_width(src: &[u8], width: u32, out: &mut [u32]) {
    all_widths!(width, unpack, src, out.len(), out);
}

/// Dispatches fused gap decoding for a width read from the file.
pub fn unpack_gaps_width(src: &[u8], width: u32, base: u32, out: &mut [u32]) {
    all_widths!(width, unpack_gaps, src, out.len(), base, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_get_matches_general_get_for_every_code() {
        for width in 0..=8 {
            let mask = (1u32 << width) - 1;
            for n in 1..=130 {
                let values: Vec<_> = (0..n).map(|i| ((i ^ n) * 157 + 37) & mask).collect();
                let mut packed = Vec::new();
                pack(&values, width, &mut packed);
                for (i, expected) in values.into_iter().enumerate() {
                    assert_eq!(get(&packed, i, width), expected);
                    assert_eq!(u32::from(get_u8(&packed, i, width)), expected);
                }
            }
        }
    }

    #[test]
    fn round_trip_all_widths_and_lengths() {
        let mut rng = 0x1234_5678u32;
        for w in 0..=32 {
            for n in [0, 1, 7, 8, 127, 128, 256] {
                let mask = ((1u64 << w) - 1) as u32;
                let values: Vec<u32> = (0..n)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 17;
                        rng ^= rng << 5;
                        rng & mask
                    })
                    .collect();
                let mut packed = Vec::new();
                pack(&values, w, &mut packed);
                assert_eq!(packed.len(), (n * w as usize).div_ceil(8));
                let used_bits = n * w as usize % 8;
                if used_bits != 0 {
                    assert_eq!(packed.last().unwrap() >> used_bits, 0);
                }
                let mut decoded = vec![0; n];
                unpack_width(&packed, w, &mut decoded);
                assert_eq!(decoded, values);
                for (i, &expected) in values.iter().enumerate() {
                    assert_eq!(get(&packed, i, w), expected);
                }
                for base in [u32::MAX, 42] {
                    unpack_gaps_width(&packed, w, base, &mut decoded);
                    let naive: Vec<_> = values
                        .iter()
                        .scan(base, |previous, &gap| {
                            *previous = previous.wrapping_add(gap).wrapping_add(1);
                            Some(*previous)
                        })
                        .collect();
                    assert_eq!(decoded, naive);
                }
            }
        }
    }
}
