//! Exact space accounting from block statistics (spec section 8).
//!
//! The layout being priced (Phase 3's writer must emit exactly these bytes):
//!
//! * Each posting list is cut into blocks of `B` postings (the last one partial) and stored
//!   contiguously as `[directory entries][block payloads]`.
//! * Block payload = docID gap payload followed by the impact payload. Gaps are
//!   `g_i = d_i - d_{i-1} - 1` with `d_{-1}` the previous block's last docID (`-1` for the first
//!   block of a list), packed at width `w_d = bits(max g)` (`bits(0) = 0`):
//!   `ceil(n * w_d / 8)` bytes.
//! * Impact payload: *fixed* `ceil(n * b / 8)` bytes, or *adaptive* `ceil(n * w_c / 8)` with
//!   `w_c = bits(max code in the block)`.
//! * Directory entry (packed, no padding): last docID `u32`, payload offset `u32`, `w_d` `u8` =
//!   9 bytes; the adaptive variant adds `w_c` `u8` = 10 bytes.
//! * Lexicon: 16 bytes per term (list offset `u64`, df `u32`, max reconstructed value `f32`).
//! * Local-codebook map (per-term scopes only): a bitmap of `ceil(V/8)` bytes plus a `u32` rank
//!   sample every 512 terms.
//! * Codebooks: `(1 + pt_codebooks) * 2^b * 4` bytes (fixed stride, padded; thresholds are not
//!   stored). Native identity rows instead pay the global value dictionary.
//! * A 64-byte header; the sections lexicon, cb_map, codebooks are each padded so that the next
//!   section starts 8-byte aligned (the postings section is last and needs no tail padding).
//!   The padding is counted in `header`.
//! * Vocabulary strings: the `.vocab` file size, passed in and added to the totals.
//!
//! The per-block arithmetic is exposed as free functions ([`block_docid_width`], [`bits`],
//! [`payload_bytes`], [`block_bytes`]) so that Phase 3's writer can assert it emits the same
//! numbers.

use crate::config::TermCodebooks;
use crate::hist::Hist;
use anyhow::{Result, ensure};
use common::{DocId, TermId};
use index::{GridIndex, term_groups};
use rayon::prelude::*;
use serde::Serialize;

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

/// Fixed width of native-grid codes: `ceil(log2(distinct))` (0 for a single value).
pub fn native_width(global_distinct: usize) -> u32 {
    bits(global_distinct.saturating_sub(1) as u32)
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

/// DocID payload and block counts of a grid for one block length (config independent).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DocidSpace {
    /// Block length.
    pub block: usize,
    /// Total postings.
    pub postings: u64,
    /// Total number of blocks over all lists.
    pub blocks: u64,
    /// Total docID payload bytes.
    pub docid_bytes: u64,
}

impl DocidSpace {
    /// Directory bytes of the fixed variant.
    pub fn directory_fixed(&self) -> u64 {
        directory_bytes(self.blocks, false)
    }

    /// Directory bytes of the adaptive variant.
    pub fn directory_adaptive(&self) -> u64 {
        directory_bytes(self.blocks, true)
    }
}

/// Computes [`DocidSpace`] for `block`-posting blocks (call once per model and block length).
pub fn docid_space(grid: &GridIndex, block: usize) -> DocidSpace {
    assert!(block > 0, "block length must be positive");
    let groups = term_groups(&grid.offsets, 1 << 20, 1 << 16);
    let parts: Vec<(u64, u64)> = groups
        .par_iter()
        .map(|g| {
            let (mut blocks, mut bytes) = (0u64, 0u64);
            for t in g.clone() {
                let (docs, _) = grid.list(t as TermId);
                let mut prev = None;
                for chunk in docs.chunks(block) {
                    blocks += 1;
                    bytes += payload_bytes(chunk.len(), block_docid_width(prev, chunk));
                    prev = chunk.last().copied();
                }
            }
            (blocks, bytes)
        })
        .collect();
    DocidSpace {
        block,
        postings: grid.num_postings(),
        blocks: parts.iter().map(|p| p.0).sum(),
        docid_bytes: parts.iter().map(|p| p.1).sum(),
    }
}

/// Cheap (`O(V)`) fingerprint of a grid's shape: `FxHasher` over `offsets` and `value_offsets`.
pub fn grid_fingerprint(grid: &GridIndex) -> u64 {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    h.write_usize(grid.offsets.len());
    for &o in &grid.offsets {
        h.write_u64(o);
    }
    h.write_usize(grid.value_offsets.len());
    for &o in &grid.value_offsets {
        h.write_u64(o);
    }
    h.finish()
}

/// Per-block maximum **local level** (the largest value-table index among the block's
/// postings), computed once per model and block length.
///
/// Encoding is monotone, so the largest code of a block is `code(max_level)`; this lets
/// [`impact_space`] price every config from `O(sum |V_t| + blocks)` instead of re-scanning all
/// postings (about 23 MB for SPLADE at block 128 instead of 3 GB of levels per config).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockMaxLevels {
    /// Block length.
    pub block: usize,
    /// Number of terms of the source grid.
    pub num_terms: u32,
    /// Number of postings of the source grid.
    pub num_postings: u64,
    /// [`grid_fingerprint`] of the source grid (its `offsets` and `value_offsets`).
    pub fingerprint: u64,
    /// Length `V + 1`; term `t` owns blocks `block_offsets[t]..block_offsets[t + 1]`.
    pub block_offsets: Vec<u64>,
    /// Max local level of every block, term by term.
    pub max_levels: Vec<u16>,
}

impl BlockMaxLevels {
    /// Scans the posting levels once (parallel over fixed term groups).
    pub fn build(grid: &GridIndex, block: usize) -> Self {
        assert!(block > 0, "block length must be positive");
        let v = grid.num_terms() as usize;
        let mut block_offsets = Vec::with_capacity(v + 1);
        block_offsets.push(0u64);
        for t in 0..v {
            block_offsets.push(block_offsets[t] + num_blocks(grid.df(t as TermId), block));
        }
        let mut max_levels = vec![0u16; block_offsets[v] as usize];
        let groups = term_groups(&grid.offsets, 1 << 20, 1 << 16);
        let mut slices: Vec<&mut [u16]> = Vec::with_capacity(groups.len());
        let mut rest: &mut [u16] = &mut max_levels;
        for g in &groups {
            let len = (block_offsets[g.end] - block_offsets[g.start]) as usize;
            let (head, tail) = rest.split_at_mut(len);
            slices.push(head);
            rest = tail;
        }
        groups
            .par_iter()
            .zip(slices.into_par_iter())
            .for_each(|(g, out)| {
                let mut k = 0;
                for t in g.clone() {
                    let (_, levels) = grid.list(t as TermId);
                    for chunk in levels.chunks(block) {
                        out[k] = chunk.iter().copied().max().unwrap_or(0);
                        k += 1;
                    }
                }
            });
        Self {
            block,
            num_terms: grid.num_terms(),
            num_postings: grid.num_postings(),
            fingerprint: grid_fingerprint(grid),
            block_offsets,
            max_levels,
        }
    }

    /// `true` iff this cache was built from a grid with the same shape as `grid` (term and
    /// posting counts and the fingerprint of both offset arrays). It cannot see changes to
    /// docids or levels that keep every list length and table size.
    pub fn matches(&self, grid: &GridIndex) -> bool {
        self.num_terms == grid.num_terms()
            && self.num_postings == grid.num_postings()
            && self.fingerprint == grid_fingerprint(grid)
    }

    /// Total number of blocks.
    pub fn num_blocks(&self) -> u64 {
        self.max_levels.len() as u64
    }
}

/// How impacts are coded.
#[derive(Clone, Copy)]
pub enum ImpactCoding<'a> {
    /// `b`-bit codes through `cbs` (`b` is the fixed width; codes are `< 2^b`).
    Codebooks {
        /// The per-term codebook assignment.
        cbs: &'a TermCodebooks,
        /// Fixed code width in bits.
        b: u32,
    },
    /// Native identity: a posting's code is the index of its value among the global distinct
    /// values; the fixed width is `width` (normally [`native_width`]).
    Native {
        /// The global histogram (its `values` are the native dictionary).
        global: &'a Hist,
        /// Fixed code width in bits.
        width: u32,
    },
}

/// Impact payload bytes of a grid under one coding and block length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ImpactSpace {
    /// Block length.
    pub block: usize,
    /// Fixed code width (`b`, or the native width).
    pub fixed_width: u32,
    /// Payload bytes with every block at the fixed width.
    pub fixed_bytes: u64,
    /// Payload bytes with every block at `bits(max code in block)`.
    pub adaptive_bytes: u64,
}

/// Computes [`ImpactSpace`]. The fixed payload needs only the list lengths. The adaptive payload
/// encodes each term's distinct values once (monotone walk) into a level -> code table and looks
/// up `table[max_level]` per block in `bml`.
///
/// Errors if a codebook has more points than `2^b` (or, for native coding, the global distinct
/// count exceeds `2^width`): the fixed width would not hold the codes.
pub fn impact_space(
    grid: &GridIndex,
    bml: &BlockMaxLevels,
    coding: ImpactCoding<'_>,
) -> Result<ImpactSpace> {
    let block = bml.block;
    ensure!(
        bml.block > 0 && bml.block_offsets.len() == grid.offsets.len() && bml.matches(grid),
        "BlockMaxLevels was built for a different grid"
    );
    let fixed_width = match coding {
        ImpactCoding::Codebooks { cbs, b } => {
            ensure!((1..=8).contains(&b), "bit-width {b} outside 1..=8");
            let cap = 1usize << b;
            ensure!(
                cbs.global.num_points() <= cap,
                "global codebook has {} points > 2^{b}",
                cbs.global.num_points()
            );
            if let Some((t, cb)) = cbs
                .local_sorted()
                .into_iter()
                .find(|(_, c)| c.num_points() > cap)
            {
                anyhow::bail!(
                    "codebook of term {t} has {} points > 2^{b}",
                    cb.num_points()
                );
            }
            b
        }
        ImpactCoding::Native { global, width } => {
            ensure!(width <= 32, "native width {width} too large");
            ensure!(
                global.len() as u64 <= 1u64 << width,
                "{} native values do not fit in {width} bits",
                global.len()
            );
            width
        }
    };
    let groups = term_groups(&grid.offsets, 1 << 20, 1 << 16);
    let parts: Vec<Result<(u64, u64)>> = groups
        .par_iter()
        .map(|g| {
            let (mut fixed, mut adaptive) = (0u64, 0u64);
            let mut table: Vec<u32> = Vec::new();
            let mut codes8: Vec<u8> = Vec::new();
            for t in g.clone() {
                let df = grid.df(t as TermId) as usize;
                if df == 0 {
                    continue;
                }
                let t = t as TermId;
                let (full, rem) = (df / block, df % block);
                fixed += full as u64 * payload_bytes(block, fixed_width)
                    + payload_bytes(rem, fixed_width);
                let vals = grid.term_values(t);
                match coding {
                    ImpactCoding::Codebooks { cbs, .. } => {
                        cbs.get(t).encode_sorted(vals, &mut codes8);
                        table.clear();
                        table.extend(codes8.iter().map(|&c| c as u32));
                    }
                    ImpactCoding::Native { global, .. } => {
                        global.global_level_map(vals, &mut table)?;
                    }
                }
                let (lo, hi) = (
                    bml.block_offsets[t as usize] as usize,
                    bml.block_offsets[t as usize + 1] as usize,
                );
                for (bi, &ml) in bml.max_levels[lo..hi].iter().enumerate() {
                    let n = (df - bi * block).min(block);
                    adaptive += payload_bytes(n, bits(table[ml as usize]));
                }
            }
            Ok((fixed, adaptive))
        })
        .collect();
    let (mut fixed_bytes, mut adaptive_bytes) = (0u64, 0u64);
    for p in parts {
        let (f, a) = p?;
        fixed_bytes += f;
        adaptive_bytes += a;
    }
    Ok(ImpactSpace {
        block,
        fixed_width,
        fixed_bytes,
        adaptive_bytes,
    })
}

/// Everything besides docIDs, directories and impact payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Overheads {
    /// Vocabulary size `V`.
    pub num_terms: u64,
    /// Charge the local-codebook map (per-term scopes).
    pub per_term_scope: bool,
    /// Bytes of the codebook (or dictionary) section.
    pub codebook_bytes: u64,
    /// Size of the `.vocab` file.
    pub vocab_bytes: u64,
}

impl Overheads {
    /// Quantized rows: `(1 + pt_codebooks) * 2^b * 4` codebook bytes, plus the cb_map when the
    /// scope is per-term.
    pub fn for_codebooks(
        num_terms: u64,
        b: u32,
        pt_codebooks: u64,
        per_term_scope: bool,
        vocab_bytes: u64,
    ) -> Self {
        Self {
            num_terms,
            per_term_scope,
            codebook_bytes: (1 + pt_codebooks) * (1u64 << b) * 4,
            vocab_bytes,
        }
    }

    /// Native identity rows: the global dictionary (`global_distinct * 4` bytes, or 0 when it is
    /// implied as for DeepImpact's integers `code + 1`).
    pub fn for_native(
        num_terms: u64,
        global_distinct: u64,
        dictionary_implied: bool,
        vocab_bytes: u64,
    ) -> Self {
        Self {
            num_terms,
            per_term_scope: false,
            codebook_bytes: if dictionary_implied {
                0
            } else {
                global_distinct * 4
            },
            vocab_bytes,
        }
    }
}

/// Every component of an index size (bytes or bits per posting, see [`SpaceReport`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Components<T> {
    /// DocID gap payloads.
    pub docids: T,
    /// Impact payloads at the fixed width.
    pub impacts_fixed: T,
    /// Impact payloads at the per-block adaptive width.
    pub impacts_adaptive: T,
    /// Directory of the fixed variant (9 bytes / block).
    pub directory_fixed: T,
    /// Directory of the adaptive variant (10 bytes / block).
    pub directory_adaptive: T,
    /// Lexicon.
    pub lexicon: T,
    /// Local-codebook map.
    pub cb_map: T,
    /// Codebooks (or dictionary).
    pub codebooks: T,
    /// Header plus section padding.
    pub header: T,
    /// Vocabulary strings.
    pub vocab: T,
    /// Exact sum of the fixed variant's components.
    pub total_fixed: T,
    /// Exact sum of the adaptive variant's components.
    pub total_adaptive: T,
}

/// Space of one config: bytes per component and bits per posting.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SpaceReport {
    /// Postings the figures are normalised by.
    pub postings: u64,
    /// Block length.
    pub block: usize,
    /// Exact byte counts.
    pub bytes: Components<u64>,
    /// `8 * bytes / postings` for each component.
    pub bits_per_posting: Components<f64>,
}

/// Assembles the report from the config-independent docID part, the impact part and the
/// overheads. `d` and `i` must use the same block length.
pub fn space_report(d: &DocidSpace, i: &ImpactSpace, ov: &Overheads) -> Result<SpaceReport> {
    ensure!(
        d.block == i.block,
        "docid space (block {}) and impact space (block {}) disagree",
        d.block,
        i.block
    );
    let lexicon = lexicon_bytes(ov.num_terms);
    let cb_map = if ov.per_term_scope {
        cb_map_bytes(ov.num_terms)
    } else {
        0
    };
    let codebooks = ov.codebook_bytes;
    let header = header_bytes(&[lexicon, cb_map, codebooks]);
    let common = lexicon + cb_map + codebooks + header + ov.vocab_bytes + d.docid_bytes;
    let bytes = Components {
        docids: d.docid_bytes,
        impacts_fixed: i.fixed_bytes,
        impacts_adaptive: i.adaptive_bytes,
        directory_fixed: d.directory_fixed(),
        directory_adaptive: d.directory_adaptive(),
        lexicon,
        cb_map,
        codebooks,
        header,
        vocab: ov.vocab_bytes,
        total_fixed: common + i.fixed_bytes + d.directory_fixed(),
        total_adaptive: common + i.adaptive_bytes + d.directory_adaptive(),
    };
    let norm = 8.0 / d.postings.max(1) as f64;
    let f = |x: u64| x as f64 * norm;
    let bits_per_posting = Components {
        docids: f(bytes.docids),
        impacts_fixed: f(bytes.impacts_fixed),
        impacts_adaptive: f(bytes.impacts_adaptive),
        directory_fixed: f(bytes.directory_fixed),
        directory_adaptive: f(bytes.directory_adaptive),
        lexicon: f(bytes.lexicon),
        cb_map: f(bytes.cb_map),
        codebooks: f(bytes.codebooks),
        header: f(bytes.header),
        vocab: f(bytes.vocab),
        total_fixed: f(bytes.total_fixed),
        total_adaptive: f(bytes.total_adaptive),
    };
    Ok(SpaceReport {
        postings: d.postings,
        block: d.block,
        bytes,
        bits_per_posting,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook::{Codebook, Midpoint};
    use crate::config::{FamilyKind, QuantConfig, Scope, fit_config};
    use crate::hist::{TermCounts, global_hist};
    use crate::testutil::*;
    use index::{ForwardCsr, invert};

    #[test]
    fn small_arithmetic() {
        assert_eq!(bits(0), 0);
        assert_eq!((bits(1), bits(2), bits(3), bits(4)), (1, 2, 2, 3));
        assert_eq!((bits(255), bits(256), bits(u32::MAX)), (8, 9, 32));
        assert_eq!(payload_bytes(128, 0), 0);
        assert_eq!(payload_bytes(1, 1), 1);
        assert_eq!(payload_bytes(5, 3), 2);
        assert_eq!(payload_bytes(128, 4), 64);
        assert_eq!(num_blocks(0, 128), 0);
        assert_eq!(
            (
                num_blocks(1, 128),
                num_blocks(128, 128),
                num_blocks(129, 128)
            ),
            (1, 1, 2)
        );
        assert_eq!(native_width(1), 0);
        assert_eq!(
            (native_width(2), native_width(256), native_width(257)),
            (1, 8, 9)
        );
        assert_eq!(native_width(20_700), 15);
        assert_eq!(block_bytes(4, 2, 3), 1 + 2);
        assert_eq!(
            (directory_bytes(3, false), directory_bytes(3, true)),
            (27, 30)
        );
        assert_eq!(header_bytes(&[48, 5, 64]), 64 + 3);
        assert_eq!(header_bytes(&[]), 64);
        assert_eq!(cb_map_bytes(3), 1 + 4);
        assert_eq!(cb_map_bytes(513), 65 + 8);
    }

    #[test]
    fn docid_widths_use_the_previous_block_and_minus_one() {
        // first block of a list: d_{-1} = -1, so docid 0 has gap 0
        assert_eq!(block_docid_width(None, &[0, 1, 2, 3]), 0);
        assert_eq!(block_docid_width(None, &[0, 1, 5, 6]), 2); // gap 3
        assert_eq!(block_docid_width(None, &[7]), 3);
        // later blocks measure the first gap from the previous block's last docid
        assert_eq!(block_docid_width(Some(6), &[100, 101]), 7); // gap 93
        assert_eq!(block_docid_width(Some(6), &[7, 8]), 0);
        assert_eq!(block_docid_width(Some(0), &[300]), 9); // gap 299
    }

    /// The hand-computed example (block = 4, V = 3, b = 3, per-term scope, one local codebook).
    #[test]
    fn hand_computed_toy_example() {
        // term 0: docs {0,1,5,6,100,101}, weights {1,1,2,3,3,1}; term 1: doc 7, weight 4; term 2 empty.
        let t0: [(usize, f32); 6] = [
            (0, 1.0),
            (1, 1.0),
            (5, 2.0),
            (6, 3.0),
            (100, 3.0),
            (101, 1.0),
        ];
        let rows: Vec<Vec<(u32, f32)>> = (0..102)
            .map(|d| {
                let mut r = Vec::new();
                if let Some(&(_, w)) = t0.iter().find(|&&(x, _)| x == d) {
                    r.push((0, w));
                }
                if d == 7 {
                    r.push((1, 4.0));
                }
                r
            })
            .collect();
        let grid = GridIndex::from_inverted(invert(&ForwardCsr::from_docs(&rows, 3))).unwrap();
        assert_eq!(grid.num_postings(), 7);
        let cb = Codebook::new(vec![1.0, 2.0, 3.0, 4.0], vec![1.5, 2.5, 3.5]).unwrap();
        let mut cbs = TermCodebooks::global_only(cb);
        // term 1 gets its own single-point codebook [4.0]: its posting encodes to code 0.
        cbs.local
            .insert(1, Codebook::new(vec![4.0], vec![]).unwrap());
        // docids: term 0 block 0 gaps {0,0,3,0} -> w_d = 2 -> 1 byte; block 1 (prev last 6)
        // gaps {93, 0} -> w_d = 7 -> ceil(14/8) = 2; term 1: gap 7 -> w_d = 3 -> 1 byte. Total 4.
        let d = docid_space(&grid, 4);
        assert_eq!(
            d,
            DocidSpace {
                block: 4,
                postings: 7,
                blocks: 3,
                docid_bytes: 4
            }
        );
        // codes: term 0 {0,0,1,2,2,0}, term 1 {3}.
        // fixed b=3: ceil(12/8) + ceil(6/8) + ceil(3/8) = 2 + 1 + 1 = 4.
        // adaptive: block0 max 2 -> w 2 -> 1 byte; block1 max 2 -> w 2 -> ceil(4/8) = 1;
        //           term 1 (local codebook [4.0]) code 0 -> w 0 -> 0 bytes. Total 2.
        let bml = BlockMaxLevels::build(&grid, 4);
        assert_eq!(bml.num_blocks(), 3);
        assert_eq!(bml.block_offsets, vec![0, 2, 3, 3]);
        // max local levels: term 0 values {1,2,3} -> levels block0 {0,0,1,2} = 2, block1 {2,0} = 2
        assert_eq!(bml.max_levels, vec![2, 2, 0]);
        let i = impact_space(&grid, &bml, ImpactCoding::Codebooks { cbs: &cbs, b: 3 }).unwrap();
        assert_eq!((i.fixed_bytes, i.adaptive_bytes, i.fixed_width), (4, 2, 3));
        let ov = Overheads::for_codebooks(3, 3, 1, true, 100);
        assert_eq!(ov.codebook_bytes, 2 * 8 * 4);
        let r = space_report(&d, &i, &ov).unwrap();
        let b = &r.bytes;
        assert_eq!((b.docids, b.impacts_fixed, b.impacts_adaptive), (4, 4, 2));
        assert_eq!((b.directory_fixed, b.directory_adaptive), (27, 30));
        assert_eq!((b.lexicon, b.cb_map, b.codebooks), (48, 5, 64));
        assert_eq!((b.header, b.vocab), (64 + 3, 100)); // cb_map 5 bytes -> 3 bytes padding
        assert_eq!(b.total_fixed, 4 + 4 + 27 + 48 + 5 + 64 + 67 + 100);
        assert_eq!(b.total_fixed, 319);
        assert_eq!(b.total_adaptive, 4 + 2 + 30 + 48 + 5 + 64 + 67 + 100);
        assert_eq!(b.total_adaptive, 320);
        assert_eq!(r.bits_per_posting.total_fixed, 319.0 * 8.0 / 7.0);
        assert!(r.bits_per_posting.impacts_adaptive <= r.bits_per_posting.impacts_fixed);
        // global-scope overheads: no cb_map, one codebook.
        let ovg = Overheads::for_codebooks(3, 3, 0, false, 100);
        let rg = space_report(&d, &i, &ovg).unwrap();
        assert_eq!(
            (rg.bytes.cb_map, rg.bytes.codebooks, rg.bytes.header),
            (0, 32, 64)
        );
        // native identity (dictionary charged / implied)
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts); // {1,2,3,4}
        assert_eq!(global.values, vec![1.0, 2.0, 3.0, 4.0]);
        let ni = impact_space(
            &grid,
            &bml,
            ImpactCoding::Native {
                global: &global,
                width: native_width(4),
            },
        )
        .unwrap();
        assert_eq!(ni.fixed_width, 2);
        assert_eq!(ni.fixed_bytes, 1 + 1 + 1); // width 2: ceil(8/8) + ceil(4/8) + ceil(2/8)
        let nov = Overheads::for_native(3, 4, false, 100);
        assert_eq!(nov.codebook_bytes, 16);
        assert_eq!(Overheads::for_native(3, 256, true, 0).codebook_bytes, 0);
        assert!(space_report(&d, &ImpactSpace { block: 8, ..ni }, &nov).is_err());
    }

    /// Straightforward per-term implementation of the docID layout.
    fn naive_docid(grid: &GridIndex, block: usize) -> (u64, u64) {
        let (mut blocks, mut bytes) = (0u64, 0u64);
        for t in 0..grid.num_terms() {
            let (docs, _) = grid.list(t);
            let mut i = 0;
            while i < docs.len() {
                let end = (i + block).min(docs.len());
                let mut max_gap = 0i64;
                for k in i..end {
                    let prev = if k == 0 { -1 } else { docs[k - 1] as i64 };
                    max_gap = max_gap.max(docs[k] as i64 - prev - 1);
                }
                let w = if max_gap == 0 {
                    0
                } else {
                    64 - (max_gap as u64).leading_zeros() as u64
                };
                bytes += ((end - i) as u64 * w).div_ceil(8);
                blocks += 1;
                i = end;
            }
        }
        (blocks, bytes)
    }

    #[test]
    fn docid_space_matches_naive() {
        let (grid, _) = toy_grid(61, 5000, 20);
        for block in [1usize, 3, 5, 64, 128, 256, 100_000] {
            let d = docid_space(&grid, block);
            let (blocks, bytes) = naive_docid(&grid, block);
            assert_eq!((d.blocks, d.docid_bytes), (blocks, bytes), "block {block}");
            assert_eq!(d.postings, grid.num_postings());
        }
        assert_eq!(docid_space(&grid, 1).blocks, grid.num_postings());
    }

    #[test]
    fn impact_space_matches_naive_and_adaptive_never_exceeds_fixed() {
        let (grid, inv) = toy_grid(62, 5000, 20);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let mk = |id: &str, family, b, q, p, scope, min_df| QuantConfig {
            id: id.into(),
            family,
            b,
            q,
            p,
            scope,
            pt_min_df: min_df,
        };
        let cfgs = [
            mk("a", FamilyKind::LinRaw, 4, None, None, Scope::Global, None),
            mk(
                "b",
                FamilyKind::Log,
                3,
                Some(5.0),
                None,
                Scope::Global,
                None,
            ),
            mk(
                "c",
                FamilyKind::KMeans,
                5,
                None,
                Some(1),
                Scope::PerTerm,
                Some(100),
            ),
            mk(
                "d",
                FamilyKind::Quantile,
                8,
                None,
                None,
                Scope::Global,
                None,
            ),
        ];
        for cfg in &cfgs {
            let (cbs, _) = fit_config(&grid, &counts, &global, cfg).unwrap();
            for block in [3usize, 64, 128] {
                let bml = BlockMaxLevels::build(&grid, block);
                let got = impact_space(
                    &grid,
                    &bml,
                    ImpactCoding::Codebooks {
                        cbs: &cbs,
                        b: cfg.b,
                    },
                )
                .unwrap();
                let (mut fixed, mut adaptive) = (0u64, 0u64);
                for t in 0..grid.num_terms() {
                    let (_, ws) = inv.list(t);
                    for chunk in ws.chunks(block) {
                        let max = chunk
                            .iter()
                            .map(|&w| cbs.get(t).encode(w) as u32)
                            .max()
                            .unwrap();
                        fixed += payload_bytes(chunk.len(), cfg.b);
                        adaptive += payload_bytes(chunk.len(), bits(max));
                    }
                }
                assert_eq!(
                    (got.fixed_bytes, got.adaptive_bytes),
                    (fixed, adaptive),
                    "{} block {block}",
                    cfg.id
                );
                assert!(got.adaptive_bytes <= got.fixed_bytes, "payload only");
            }
        }
        // native: code = global value index
        for block in [4usize, 128] {
            let width = native_width(global.len());
            let bml = BlockMaxLevels::build(&grid, block);
            let got = impact_space(
                &grid,
                &bml,
                ImpactCoding::Native {
                    global: &global,
                    width,
                },
            )
            .unwrap();
            let (mut fixed, mut adaptive) = (0u64, 0u64);
            for t in 0..grid.num_terms() {
                let (_, ws) = inv.list(t);
                for chunk in ws.chunks(block) {
                    let max = chunk
                        .iter()
                        .map(|&w| global.index_of(w).unwrap() as u32)
                        .max()
                        .unwrap();
                    fixed += payload_bytes(chunk.len(), width);
                    adaptive += payload_bytes(chunk.len(), bits(max));
                }
            }
            assert_eq!((got.fixed_bytes, got.adaptive_bytes), (fixed, adaptive));
            assert!(got.adaptive_bytes <= got.fixed_bytes);
        }
    }

    #[test]
    fn totals_are_exact_sums_and_native_rows_pay_the_dictionary() {
        let (grid, _) = toy_grid(63, 2000, 16);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let d = docid_space(&grid, DEFAULT_BLOCK);
        let width = native_width(global.len());
        let bml = BlockMaxLevels::build(&grid, DEFAULT_BLOCK);
        let i = impact_space(
            &grid,
            &bml,
            ImpactCoding::Native {
                global: &global,
                width,
            },
        )
        .unwrap();
        let ov = Overheads::for_native(16, global.len() as u64, false, 77);
        let r = space_report(&d, &i, &ov).unwrap();
        let b = r.bytes;
        assert_eq!(b.codebooks, global.len() as u64 * 4);
        assert_eq!(
            b.total_fixed,
            b.docids
                + b.impacts_fixed
                + b.directory_fixed
                + b.lexicon
                + b.cb_map
                + b.codebooks
                + b.header
                + b.vocab
        );
        assert_eq!(
            b.total_adaptive,
            b.docids
                + b.impacts_adaptive
                + b.directory_adaptive
                + b.lexicon
                + b.cb_map
                + b.codebooks
                + b.header
                + b.vocab
        );
        let bpp = r.bits_per_posting;
        assert_eq!(
            bpp.total_fixed,
            b.total_fixed as f64 * 8.0 / grid.num_postings() as f64
        );
        // a 4-bit global codebook (16 f32 points) is far smaller than the native dictionary
        let q4 = Overheads::for_codebooks(16, 4, 0, false, 77);
        assert_eq!(q4.codebook_bytes, 16 * 4);
        assert!(q4.codebook_bytes < ov.codebook_bytes);
        let rq = space_report(&d, &i, &q4).unwrap();
        assert!(rq.bytes.total_fixed < r.bytes.total_fixed);
    }

    #[test]
    fn block_cache_is_bound_to_its_grid() {
        let one = |ws: &[f32]| {
            let rows: Vec<Vec<(u32, f32)>> = ws.iter().map(|&w| vec![(0, w)]).collect();
            GridIndex::from_inverted(invert(&ForwardCsr::from_docs(&rows, 1))).unwrap()
        };
        let (g1, g2) = (one(&[1.0]), one(&[1.0, 2.0]));
        let bml1 = BlockMaxLevels::build(&g1, 4);
        assert!(bml1.matches(&g1) && !bml1.matches(&g2));
        let global2 = Hist::new(vec![1.0, 2.0], vec![1, 1]).unwrap();
        let native = ImpactCoding::Native {
            global: &global2,
            width: 1,
        };
        // pricing the 2-posting grid with the 1-posting cache used to under-count to 0 bytes
        let err = impact_space(&g2, &bml1, native).unwrap_err();
        assert!(format!("{err:#}").contains("different grid"), "{err:#}");
        let bml2 = BlockMaxLevels::build(&g2, 4);
        assert!(impact_space(&g2, &bml2, native).is_ok());
        assert!(impact_space(&g1, &bml2, native).is_err());
        // same shape but different table layout is also caught (value_offsets differ)
        let (g3, g4) = (one(&[1.0, 1.0]), one(&[1.0, 2.0]));
        let bml3 = BlockMaxLevels::build(&g3, 4);
        assert!(!bml3.matches(&g4));
        // different block length is the cache's own (bml.block), never mixed up
        let (docs, other) = (docid_space(&g2, 4), BlockMaxLevels::build(&g2, 8));
        let i = impact_space(&g2, &other, native).unwrap();
        assert!(space_report(&docs, &i, &Overheads::for_native(1, 2, false, 0)).is_err());
    }

    #[test]
    fn codes_must_fit_the_fixed_width() {
        let (grid, _) = toy_grid(64, 1500, 10);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let bml = BlockMaxLevels::build(&grid, 128);
        // a 16-point codebook claimed to be 3-bit
        let cb16 =
            Codebook::from_points((1..=16).map(|i| i as f32).collect(), Midpoint::Arithmetic)
                .unwrap();
        let cbs = TermCodebooks::global_only(cb16.clone());
        let err =
            impact_space(&grid, &bml, ImpactCoding::Codebooks { cbs: &cbs, b: 3 }).unwrap_err();
        assert!(format!("{err:#}").contains("points"), "{err:#}");
        assert!(impact_space(&grid, &bml, ImpactCoding::Codebooks { cbs: &cbs, b: 4 }).is_ok());
        // an oversized *local* codebook is caught too
        let mut local = TermCodebooks::global_only(Codebook::new(vec![1.0], vec![]).unwrap());
        local.local.insert(2, cb16);
        assert!(impact_space(&grid, &bml, ImpactCoding::Codebooks { cbs: &local, b: 3 }).is_err());
        // native dictionary larger than 2^width
        assert!(global.len() > 8);
        assert!(
            impact_space(
                &grid,
                &bml,
                ImpactCoding::Native {
                    global: &global,
                    width: 3
                }
            )
            .is_err()
        );
        assert!(
            impact_space(
                &grid,
                &bml,
                ImpactCoding::Native {
                    global: &global,
                    width: native_width(global.len())
                }
            )
            .is_ok()
        );
    }
}
