//! Layout arithmetic shared by the byte writer and the quantization sweep's space model.

use common::DocId;

/// Default posting-block length.
pub const DEFAULT_BLOCK: usize = 128;
/// Block lengths reported for docIDs / directory.
pub const BLOCK_SIZES: [usize; 3] = [64, 128, 256];
/// Bytes of the file header.
pub const HEADER_BYTES: u64 = 64;
/// Alignment of the sections that precede the postings section.
pub const SECTION_ALIGN: u64 = 8;
/// Directory entry of the fixed-width variant (`last_docid u32`, `offset u32`, `w_d u8`).
pub const DIR_ENTRY_FIXED: u64 = 9;
/// Directory entry of the adaptive variant (adds `w_c u8`).
pub const DIR_ENTRY_ADAPTIVE: u64 = 10;
/// Lexicon entry (`offset u64`, `df u32`, `max f32`).
pub const LEXICON_ENTRY_BYTES: u64 = 16;
/// One `u32` rank sample per this many terms in the local-codebook map.
pub const CB_MAP_SAMPLE_EVERY: u64 = 512;

/// Number of bits needed to represent `x` (`bits(0) = 0`, `bits(1) = 1`, `bits(255) = 8`).
pub fn bits(x: u32) -> u32 {
    32 - x.leading_zeros()
}

/// `ceil(n * width / 8)`: bytes of `n` packed values of `width` bits.
pub fn payload_bytes(n: usize, width: u32) -> u64 {
    (n as u64 * width as u64).div_ceil(8)
}

/// Number of blocks of a list of `df` postings (`ceil(df / block)`).
pub fn num_blocks(df: u64, block: usize) -> u64 {
    df.div_ceil(block as u64)
}

/// Bit width of the docID gap payload of one block: `bits(max gap)`, where the first gap is
/// measured from `prev_last` (the previous block's last docID) or from `-1` when `None`.
/// `docs` must be strictly ascending and, if `prev_last` is given, greater than it.
pub fn block_docid_width(prev_last: Option<DocId>, docs: &[DocId]) -> u32 {
    let mut prev = prev_last.map_or(-1i64, |p| p as i64);
    let mut max_gap = 0u64;
    for &d in docs {
        let gap = d as i64 - prev - 1;
        debug_assert!(gap >= 0, "docids not strictly ascending");
        max_gap = max_gap.max(gap as u64);
        prev = d as i64;
    }
    bits(max_gap as u32)
}

/// Payload bytes of one block of `n` postings: docID gaps at `w_d` bits plus impacts at `w_c`
/// bits (the directory entry is priced separately).
pub fn block_bytes(n: usize, w_d: u32, w_c: u32) -> u64 {
    payload_bytes(n, w_d) + payload_bytes(n, w_c)
}

/// Directory bytes of `blocks` blocks (9 bytes each, 10 for the adaptive variant).
pub fn directory_bytes(blocks: u64, adaptive: bool) -> u64 {
    blocks
        * if adaptive {
            DIR_ENTRY_ADAPTIVE
        } else {
            DIR_ENTRY_FIXED
        }
}

/// Lexicon bytes for `num_terms` terms.
pub fn lexicon_bytes(num_terms: u64) -> u64 {
    num_terms * LEXICON_ENTRY_BYTES
}

/// Local-codebook map bytes: bitmap plus one `u32` rank sample per 512 terms.
pub fn cb_map_bytes(num_terms: u64) -> u64 {
    num_terms.div_ceil(8) + 4 * num_terms.div_ceil(CB_MAP_SAMPLE_EVERY)
}

/// Header bytes: [`HEADER_BYTES`] plus the padding after each preceding section (given by its
/// size) so that the next section is 8-byte aligned.
pub fn header_bytes(section_sizes: &[u64]) -> u64 {
    HEADER_BYTES
        + section_sizes
            .iter()
            .map(|&s| (SECTION_ALIGN - s % SECTION_ALIGN) % SECTION_ALIGN)
            .sum::<u64>()
}

/// The `2^b` points of the implied linear codebook of range `r` (used by setting B), written into `out`
/// (cleared first): `r_i = round_to_nearest_f32((i + 1) * r / 2^b)` for `i < 2^b - 1`, computed in
/// `f64` (the product of a 24-bit `f32` and an integer `<= 256`, and the division by a power of
/// two, are exact, so there is exactly one rounding), and `r_{2^b - 1} := r`.
///
/// This is the one definition shared by the sidecar writer (which encodes residuals with it), the
/// sidecar verifier (which rejects ranges whose points collapse) and the query planner (which
/// builds the high LUT from it): no codebook bytes are stored. Errors if `r` is not finite and
/// positive, or if the points collapse (not strictly increasing) or reach zero, which happens only
/// for `r` near the `f32` underflow range.
pub fn implied_linear_points(r: f32, b: u32, out: &mut Vec<f32>) -> anyhow::Result<()> {
    anyhow::ensure!(
        (1..=8).contains(&b),
        "implied-linear width {b} outside 1..=8"
    );
    anyhow::ensure!(
        r.is_finite() && r > 0.0,
        "implied-linear range {r} is not finite and positive"
    );
    let n = 1usize << b;
    out.clear();
    out.extend((0..n - 1).map(|i| ((i + 1) as f64 * r as f64 / n as f64) as f32));
    out.push(r);
    anyhow::ensure!(
        out[0] > 0.0 && out.windows(2).all(|w| w[0] < w[1]),
        "implied-linear points collapse for range {r} at {b} bits"
    );
    Ok(())
}
