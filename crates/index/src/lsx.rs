//! The little-endian LSX block-compressed index and its mmap reader and streaming writer.
//!
//! The file contains header, flat lexicon, optional local-codebook map, fixed-stride
//! codebook rows, then the lists. Each list has a packed directory followed by its payload.

mod cursor;
mod hi;
mod reader;
mod sizing;
mod writer;

pub use cursor::{CursorCounts, ListCursor};
pub use hi::{
    ClipMode, HI_HEADER_BYTES, HI_LEXICON_ENTRY_BYTES, HI_MAGIC, HI_VERSION, HiIndex, HiList,
    HiParams, HiPricer, HiWriter, RederiveA, hi_is_verified, hi_verify, hi_verify_with,
};
pub use reader::{DecodedBlock, List, LsxIndex, is_verified, verify, verify_with};
pub use sizing::*;
pub use writer::{CountingSink, FileSink, LsxWriter, Sink};

use anyhow::{Result, ensure};
use rustc_hash::FxHasher;
use serde::{Deserialize, Serialize};
use std::hash::Hasher;

#[cfg(not(target_endian = "little"))]
compile_error!("LSX requires a little-endian target for mapped codebook rows");

/// File magic.
pub const MAGIC: &[u8; 8] = b"LSRLSX01";
/// Current format version.
pub const VERSION: u16 = 1;
const FLAG_ADAPTIVE: u16 = 1;
const FLAG_LOCAL: u16 = 2;

/// What a clipping sidecar binds to: the base file's length and the FxHash64 of its header and
/// flat lexicon (which fix the geometry, every list's offset, `df` and maximum).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity {
    /// Base file length in bytes.
    pub len: u64,
    /// FxHash64 of the base's header and lexicon bytes, hashed as one slice.
    pub header_lexicon_hash: u64,
}

/// FxHash64 of one contiguous byte slice (the identity hash; also the verify stamps' hash).
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(bytes);
    hasher.finish()
}

/// The impact-width policy of a materialized index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Packing {
    /// Every block uses the index's configured width.
    #[serde(rename = "fx")]
    Fixed,
    /// Each block uses the minimum width for its largest code.
    #[serde(rename = "ad")]
    Adaptive,
}

impl Packing {
    /// The artifact-id suffix.
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Fixed => "fx",
            Self::Adaptive => "ad",
        }
    }
}

/// Geometry and flags common to all lists in an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Layout {
    /// Exclusive upper bound on document ids (also reserves `u32::MAX` as a cursor sentinel).
    pub num_docs: u32,
    /// Vocabulary size.
    pub num_terms: u32,
    /// Number of postings in each full block.
    pub block: u16,
    /// Fixed or maximum adaptive impact width, in 1..=8.
    pub bits: u8,
    /// Impact-width layout.
    pub packing: Packing,
    /// Whether the codebook-map section is present, even if it has no set bits.
    pub per_term_scope: bool,
}

impl Layout {
    fn validate(self) -> Result<()> {
        ensure!(self.block != 0, "LSX block size must be positive");
        ensure!((1..=8).contains(&self.bits), "LSX code width must be 1..=8");
        Ok(())
    }

    fn stride(self) -> usize {
        1 << self.bits
    }
}

/// Exact bytes in the serialized sections and the separate vocabulary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentBytes {
    /// Packed docid gaps, including section tail bits.
    pub docids: u64,
    /// Packed codes, including section tail bits.
    pub impacts: u64,
    /// Packed block directories.
    pub directory: u64,
    /// Flat lexicon.
    pub lexicon: u64,
    /// Bitmap and rank samples.
    pub cb_map: u64,
    /// Codebook points and their unused slots.
    pub codebooks: u64,
    /// Header and section alignment padding.
    pub header: u64,
    /// Separate vocabulary.
    pub vocab: u64,
    /// Index and vocabulary combined.
    pub total: u64,
}

impl ComponentBytes {
    /// The actual LSX file length, exclusive of the vocabulary.
    pub fn file_len(self) -> u64 {
        self.docids
            + self.impacts
            + self.directory
            + self.lexicon
            + self.cb_map
            + self.codebooks
            + self.header
    }

    fn finish(&mut self) {
        self.total = self.file_len() + self.vocab;
    }
}

#[derive(Debug)]
struct Sections {
    lexicon_end: usize,
    map: usize,
    map_end: usize,
    codebooks: usize,
    codebooks_end: usize,
    postings: usize,
}

fn align(n: usize) -> usize {
    n.next_multiple_of(SECTION_ALIGN as usize)
}

impl Sections {
    fn new(layout: Layout, locals: u32) -> Self {
        let lexicon_end = HEADER_BYTES as usize + lexicon_bytes(layout.num_terms.into()) as usize;
        let map = align(lexicon_end);
        let map_end = map
            + if layout.per_term_scope {
                cb_map_bytes(layout.num_terms.into()) as usize
            } else {
                0
            };
        let codebooks = align(map_end);
        let codebooks_end = codebooks + (1 + locals as usize) * layout.stride() * 4;
        Self {
            lexicon_end,
            map,
            map_end,
            codebooks,
            codebooks_end,
            postings: align(codebooks_end),
        }
    }
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn bitmap_bytes(terms: u32) -> usize {
    (terms as usize).div_ceil(8)
}

fn bit_set(bitmap: &[u8], term: usize) -> bool {
    bitmap[term / 8] & (1 << (term % 8)) != 0
}

fn popcount(bitmap: &[u8]) -> u32 {
    let (words, tail) = bitmap.as_chunks::<8>();
    words
        .iter()
        .map(|&word| u64::from_le_bytes(word).count_ones())
        .sum::<u32>()
        + tail.iter().map(|byte| byte.count_ones()).sum::<u32>()
}

fn validate_bitmap(bitmap: &[u8], terms: u32) -> Result<()> {
    ensure!(
        bitmap.len() == bitmap_bytes(terms),
        "wrong LSX bitmap length"
    );
    let used = terms % 8;
    ensure!(
        used == 0 || bitmap[bitmap.len() - 1] >> used == 0,
        "nonzero LSX bitmap tail bits"
    );
    Ok(())
}

fn validate_row(row: &[f32]) -> Result<usize> {
    let used = row
        .iter()
        .position(|&x| x.to_bits() == 0)
        .unwrap_or(row.len());
    ensure!(
        used > 0
            && row[..used].iter().all(|&x| x.is_finite() && x > 0.0)
            && row[..used].windows(2).all(|pair| pair[0] < pair[1])
            && row[used..].iter().all(|&x| x.to_bits() == 0),
        "invalid LSX codebook: expected increasing positive finite points then +0.0 padding"
    );
    Ok(used)
}
