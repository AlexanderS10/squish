//! The `.hi` postings-clipping sidecar.
//!
//! A sidecar holds the *high* list `H(t)` of every clipped term `t` of one base `.lsx` file, in
//! the same list layout as the base `.lsx` file (block directory plus bit-packed gaps and codes). The base file is never
//! modified: it keeps every posting, and the *low* cursor reads it with the cap applied in the
//! query's LUT (setting A) or already baked into the base's values (setting B).
//!
//! ```text
//! 0      Header (64 B): magic b"LSRHIX01", u16 version, u8 mode (0 = A, 1 = B), u8 b_high,
//!        u16 block, u8 packing (0 fixed, 1 adaptive), u8 reserved = 0, u32 clip p, u32 L_min,
//!        u32 V, u32 C (clipped terms), u64 off_lexicon, u64 off_postings,
//!        base identity: u64 file length, u64 FxHash64(header + lexicon)
//! 64     term map, V bits (LSB first) + a u32 rank sample per 512 terms (same layout and cost
//!        as the base's codebook map), zero padded to 8
//! off_lexicon   C x 20 B { u64 list_offset (rel. to postings), u32 df, f32 max_value, f32 cap_value },
//!        zero padded to 8
//! off_postings  the C lists back to back, in term order, in the base's list layout
//! ```
//!
//! The verification stamp (`<sidecar>.verified.json`) is bound to the exact base file it was issued
//! for (length, mtime, device, inode and a whole-file content hash taken at verify time), so a
//! second base with the same header, lexicon and length cannot reuse it. A stamp is only issued
//! after the full decode, which in setting B includes the priming invariant (every high docid is in
//! the base list at the list's top code) and the implied-codebook validity of every list, and, in
//! setting A, after the caller's re-derivation of the sidecar from the base ([`RederiveA`]).
//!
//! There is no codebook section: in setting A the codes are the base's codes (`max_value` and
//! `cap_value` are base codebook points, bit-exact); in setting B the residual codebook is implied
//! by `max_value` (`quantize::codebook::implied_linear`).

use super::reader::{Stamp, read_stamp, write_verification_stamp, zero_tail};
use super::writer::{ListEncoder, Sink, zeros};
use super::*;
use crate::bitpack;
use anyhow::Context;
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

/// File magic.
pub const HI_MAGIC: &[u8; 8] = b"LSRHIX01";
/// Current format version.
pub const HI_VERSION: u16 = 1;
/// Bytes of the header.
pub const HI_HEADER_BYTES: u64 = 64;
/// Bytes of one sparse lexicon entry (`offset u64`, `df u32`, `max f32`, `cap f32`).
pub const HI_LEXICON_ENTRY_BYTES: u64 = 20;
const HI_STAMP_VERSION: u32 = 1;

/// Which clipping setting wrote the sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClipMode {
    /// Setting A: quantize, then clip. Codes are the base's; the cap lives in the LUT.
    A,
    /// Setting B: clip, then quantize. The base holds the capped values; codes are residuals.
    B,
}

/// Everything the header records, and what the writer needs to range-check lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HiParams {
    /// Setting.
    pub mode: ClipMode,
    /// Code width of the high lists (`1..=8`).
    pub b_high: u8,
    /// Postings per block (the base's).
    pub block: u16,
    /// Impact packing (the base's).
    pub packing: Packing,
    /// Clipping fraction denominator `p` (at most `df / p` postings are high).
    pub p: u32,
    /// Only lists with more than this many postings are clipped.
    pub l_min: u32,
    /// Exclusive docid bound (the base's `num_docs`; not stored).
    pub num_docs: u32,
    /// Vocabulary size (the base's).
    pub num_terms: u32,
    /// The base file this sidecar is bound to.
    pub base: Identity,
}

impl HiParams {
    fn validate(self) -> Result<()> {
        ensure!(self.block != 0, "sidecar block size must be positive");
        ensure!(
            (1..=8).contains(&self.b_high),
            "sidecar code width must be 1..=8"
        );
        ensure!(self.p >= 2, "clip fraction p must be at least 2");
        Ok(())
    }

    fn layout(self) -> Layout {
        Layout {
            num_docs: self.num_docs,
            num_terms: self.num_terms,
            block: self.block,
            bits: self.b_high,
            packing: self.packing,
            per_term_scope: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HiSections {
    map_end: usize,
    lexicon: usize,
    lexicon_end: usize,
    postings: usize,
}

impl HiSections {
    fn new(num_terms: u32, clipped: u32) -> Self {
        let map_end = HI_HEADER_BYTES as usize + cb_map_bytes(num_terms.into()) as usize;
        let lexicon = align(map_end);
        let lexicon_end = lexicon + HI_LEXICON_ENTRY_BYTES as usize * clipped as usize;
        Self {
            map_end,
            lexicon,
            lexicon_end,
            postings: align(lexicon_end),
        }
    }
}

fn encode_header(params: &HiParams, clipped: u32, sections: &HiSections) -> Vec<u8> {
    let mut h = Vec::with_capacity(HI_HEADER_BYTES as usize);
    h.extend_from_slice(HI_MAGIC);
    h.extend_from_slice(&HI_VERSION.to_le_bytes());
    h.push(match params.mode {
        ClipMode::A => 0,
        ClipMode::B => 1,
    });
    h.push(params.b_high);
    h.extend_from_slice(&params.block.to_le_bytes());
    h.push(match params.packing {
        Packing::Fixed => 0,
        Packing::Adaptive => 1,
    });
    h.push(0);
    h.extend_from_slice(&params.p.to_le_bytes());
    h.extend_from_slice(&params.l_min.to_le_bytes());
    h.extend_from_slice(&params.num_terms.to_le_bytes());
    h.extend_from_slice(&clipped.to_le_bytes());
    h.extend_from_slice(&(sections.lexicon as u64).to_le_bytes());
    h.extend_from_slice(&(sections.postings as u64).to_le_bytes());
    h.extend_from_slice(&params.base.len.to_le_bytes());
    h.extend_from_slice(&params.base.header_lexicon_hash.to_le_bytes());
    debug_assert_eq!(h.len() as u64, HI_HEADER_BYTES);
    h
}

/// Streams the clipped terms' high lists, in ascending term order, into a file or counting sink.
pub struct HiWriter<S> {
    sink: S,
    params: HiParams,
    sections: HiSections,
    terms: Vec<u32>,
    written: usize,
    lexicon: Vec<u8>,
    bytes: ComponentBytes,
    encoder: ListEncoder,
    implied: Vec<f32>,
}

impl<S: Sink> HiWriter<S> {
    /// Starts a sidecar for `clipped_terms` (strictly ascending, each `< num_terms`).
    pub fn new(mut sink: S, params: HiParams, clipped_terms: &[u32]) -> Result<Self> {
        params.validate()?;
        ensure!(
            clipped_terms.windows(2).all(|w| w[0] < w[1])
                && clipped_terms.last().is_none_or(|&t| t < params.num_terms),
            "clipped terms must be strictly ascending and inside the vocabulary"
        );
        let clipped = u32::try_from(clipped_terms.len())?;
        let sections = HiSections::new(params.num_terms, clipped);
        let mut bitmap = vec![0u8; bitmap_bytes(params.num_terms)];
        for &t in clipped_terms {
            bitmap[t as usize / 8] |= 1 << (t % 8);
        }
        sink.write(&encode_header(&params, clipped, &sections))?;
        sink.write(&bitmap)?;
        let mut rank = 0u32;
        for sample in bitmap.chunks(CB_MAP_SAMPLE_EVERY as usize / 8) {
            sink.write(&rank.to_le_bytes())?;
            rank += popcount(sample);
        }
        // Padding, then the lexicon's placeholder (backpatched by `finish`), then padding.
        zeros(&mut sink, sections.postings - sections.map_end)?;
        let lexicon = HI_LEXICON_ENTRY_BYTES * u64::from(clipped);
        let map = cb_map_bytes(params.num_terms.into());
        let bytes = ComponentBytes {
            lexicon,
            cb_map: map,
            header: header_bytes(&[map, lexicon]),
            ..ComponentBytes::default()
        };
        Ok(Self {
            sink,
            params,
            sections,
            terms: clipped_terms.to_vec(),
            written: 0,
            lexicon: Vec::with_capacity(lexicon as usize),
            bytes,
            encoder: ListEncoder::new(params.block),
            implied: Vec::new(),
        })
    }

    /// Appends the next clipped term's high list: strictly increasing docids and their codes,
    /// with the lexicon's `max_value` and `cap_value` (finite and positive; in setting A the cap
    /// is strictly below the maximum; in setting B `max_value` must have a valid implied linear
    /// codebook, see [`implied_linear_points`]).
    pub fn write_term(
        &mut self,
        docs: &[u32],
        codes: &[u8],
        max_value: f32,
        cap_value: f32,
    ) -> Result<()> {
        ensure!(self.written < self.terms.len(), "too many sidecar lists");
        let term = self.terms[self.written] as usize;
        ensure!(!docs.is_empty(), "term {term}: empty high list");
        ensure!(
            max_value.is_finite() && max_value > 0.0 && cap_value.is_finite() && cap_value > 0.0,
            "term {term}: non-positive or non-finite maximum / cap"
        );
        ensure!(
            self.params.mode == ClipMode::B || cap_value < max_value,
            "term {term}: setting A needs cap < maximum"
        );
        if self.params.mode == ClipMode::B {
            implied_linear_points(max_value, self.params.b_high.into(), &mut self.implied)
                .with_context(|| format!("term {term}: residual codebook"))?;
        }
        let start = self.bytes.docids + self.bytes.impacts + self.bytes.directory;
        let coded = self.encoder.encode(
            term,
            docs,
            codes,
            self.params.layout(),
            1usize << self.params.b_high,
        )?;
        self.sink.write(&self.encoder.directory)?;
        self.sink.write(&self.encoder.payload)?;
        self.lexicon.extend_from_slice(&start.to_le_bytes());
        self.lexicon
            .extend_from_slice(&u32::try_from(docs.len())?.to_le_bytes());
        self.lexicon.extend_from_slice(&max_value.to_le_bytes());
        self.lexicon.extend_from_slice(&cap_value.to_le_bytes());
        self.bytes.directory += self.encoder.directory.len() as u64;
        self.bytes.docids += coded.docid_bytes;
        self.bytes.impacts += coded.impact_bytes;
        self.written += 1;
        Ok(())
    }

    /// Backpatches the lexicon, flushes, and returns the sink and exact component bytes.
    pub fn finish(mut self) -> Result<(S, ComponentBytes)> {
        ensure!(self.written == self.terms.len(), "missing sidecar lists");
        self.sink.seek(self.sections.lexicon as u64)?;
        self.sink.write(&self.lexicon)?;
        self.sink.flush()?;
        self.bytes.finish();
        Ok((self.sink, self.bytes))
    }
}

/// The independent pricing oracle: sidecar bytes from nothing but the geometry and the lists'
/// docids and codes, using the sizing free functions and none of the writer's encoder.
///
/// `total = 64 + cb_map_bytes(V) + 20 C + padding + Σ lists (directory + gap payload + code
/// payload)`. Feed every clipped list in term order, then call [`HiPricer::finish`].
#[derive(Debug, Clone)]
pub struct HiPricer {
    block: usize,
    adaptive: bool,
    b_high: u32,
    bytes: ComponentBytes,
}

impl HiPricer {
    /// A pricer for one geometry.
    pub fn new(block: u16, packing: Packing, b_high: u8) -> Self {
        Self {
            block: block as usize,
            adaptive: packing == Packing::Adaptive,
            b_high: b_high.into(),
            bytes: ComponentBytes::default(),
        }
    }

    /// Prices one block: `prev_last` is the previous block's last docid (`None` for the first),
    /// `max_code` the block's largest code (it fixes the adaptive code width).
    pub fn add_block(&mut self, prev_last: Option<u32>, docs: &[u32], max_code: u32) {
        let wd = block_docid_width(prev_last, docs);
        let wc = if self.adaptive {
            bits(max_code)
        } else {
            self.b_high
        };
        self.bytes.docids += payload_bytes(docs.len(), wd);
        self.bytes.impacts += payload_bytes(docs.len(), wc);
        self.bytes.directory += directory_bytes(1, self.adaptive);
    }

    /// Prices a whole list (splitting it into blocks).
    pub fn add_list(&mut self, docs: &[u32], codes: &[u8]) {
        let mut prev = None;
        for (d, c) in docs.chunks(self.block).zip(codes.chunks(self.block)) {
            let max = c.iter().copied().max().map_or(0, u32::from);
            self.add_block(prev, d, max);
            prev = d.last().copied();
        }
    }

    /// Adds the term map, lexicon and padding of a `num_terms` vocabulary with `clipped` lists.
    pub fn finish(mut self, num_terms: u32, clipped: u32) -> ComponentBytes {
        self.bytes.lexicon = HI_LEXICON_ENTRY_BYTES * u64::from(clipped);
        self.bytes.cb_map = cb_map_bytes(num_terms.into());
        self.bytes.header = header_bytes(&[self.bytes.cb_map, self.bytes.lexicon]);
        self.bytes.finish();
        self.bytes
    }
}

/// A clipped term's high list with its lexicon fields.
#[derive(Clone, Copy)]
pub struct HiList<'a> {
    /// The high posting list, readable by [`super::ListCursor`] like any base list.
    pub list: List<'a>,
    /// Number of high postings.
    pub df: u32,
    /// Largest value of the high list: setting A, a base codebook point (the term's original
    /// maximum); setting B, the largest residual `R_t`.
    pub max_value: f32,
    /// The cap `c_t`: setting A, the base codebook point of the cap code; setting B, the native
    /// cap value.
    pub cap_value: f32,
}

/// A memory-mapped, structurally validated sidecar bound to one base [`LsxIndex`].
pub struct HiIndex {
    mmap: Mmap,
    file: File,
    params: HiParams,
    clipped: u32,
    sections: HiSections,
    bytes: ComponentBytes,
}

fn read_header(bytes: &[u8]) -> Result<(HiParams, u32, u64, u64)> {
    ensure!(&bytes[..8] == HI_MAGIC, "bad sidecar magic");
    ensure!(u16_at(bytes, 8) == HI_VERSION, "unknown sidecar version");
    let mode = match bytes[10] {
        0 => ClipMode::A,
        1 => ClipMode::B,
        m => anyhow::bail!("unknown sidecar mode {m}"),
    };
    let packing = match bytes[14] {
        0 => Packing::Fixed,
        1 => Packing::Adaptive,
        p => anyhow::bail!("unknown sidecar packing {p}"),
    };
    ensure!(bytes[15] == 0, "nonzero sidecar reserved field");
    let params = HiParams {
        mode,
        b_high: bytes[11],
        block: u16_at(bytes, 12),
        packing,
        p: u32_at(bytes, 16),
        l_min: u32_at(bytes, 20),
        num_docs: 0,
        num_terms: u32_at(bytes, 24),
        base: Identity {
            len: u64_at(bytes, 48),
            header_lexicon_hash: u64_at(bytes, 56),
        },
    };
    params.validate()?;
    Ok((
        params,
        u32_at(bytes, 28),
        u64_at(bytes, 32),
        u64_at(bytes, 40),
    ))
}

impl HiIndex {
    /// Opens a sidecar for `base`. A matching stamp bypasses the full decode; an unstamped file
    /// is decoded once so wrong docids, bounds or codes cannot escape validation. This is **not**
    /// the exact-search entry point (it cannot re-derive a setting A sidecar); search uses
    /// [`HiIndex::open_verified`].
    pub fn open(path: &Path, base: &LsxIndex) -> Result<Self> {
        let index = Self::open_structural(path, base)?;
        if index.stamp_state(path, base)? != StampState::Current {
            index
                .verify_blocks(base)
                .with_context(|| format!("decode {path:?}"))?;
        }
        Ok(index)
    }

    /// Opens a sidecar for exact search, requiring a matching full-verification stamp that was
    /// issued for exactly this base file (same length, mtime, device and inode as at verify time).
    pub fn open_verified(path: &Path, base: &LsxIndex) -> Result<Self> {
        let index = Self::open_structural(path, base)?;
        match index.stamp_state(path, base)? {
            StampState::Current => Ok(index),
            StampState::OtherBase => anyhow::bail!(
                "{path:?}: the verification stamp was issued for a different base file; run lsr lsx verify --hi"
            ),
            StampState::Missing | StampState::Stale => anyhow::bail!(
                "{path:?}: missing or stale sidecar verification stamp; run lsr lsx verify --hi"
            ),
        }
    }

    fn open_structural(path: &Path, base: &LsxIndex) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {path:?}"))?;
        ensure!(
            file.metadata()?.len() >= HI_HEADER_BYTES,
            "{path:?}: short sidecar header"
        );
        // SAFETY: sidecars are immutable once published (publishers stage a new file and rename
        // it into place), exactly like the base `.lsx` mapping.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {path:?}"))?;
        ensure!(
            mmap.len() >= HI_HEADER_BYTES as usize,
            "{path:?}: short mapped sidecar header"
        );
        let (mut params, clipped, off_lexicon, off_postings) =
            read_header(&mmap).with_context(|| format!("header of {path:?}"))?;
        let layout = base.layout();
        params.num_docs = layout.num_docs;
        ensure!(
            params.num_terms == layout.num_terms
                && params.block == layout.block
                && params.packing == layout.packing,
            "{path:?}: sidecar geometry differs from its base"
        );
        ensure!(
            params.mode == ClipMode::B || params.b_high == layout.bits,
            "{path:?}: setting A sidecar width differs from the base's"
        );
        ensure!(
            params.base == base.identity(),
            "{path:?}: sidecar is bound to a different base (length/hash mismatch)"
        );
        ensure!(
            clipped <= params.num_terms,
            "{path:?}: too many clipped terms"
        );
        let sections = HiSections::new(params.num_terms, clipped);
        ensure!(
            off_lexicon == sections.lexicon as u64
                && off_postings == sections.postings as u64
                && sections.postings <= mmap.len(),
            "{path:?}: invalid sidecar section offsets"
        );
        for (start, end) in [
            (sections.map_end, sections.lexicon),
            (sections.lexicon_end, sections.postings),
        ] {
            ensure!(
                mmap[start..end].iter().all(|&b| b == 0),
                "{path:?}: nonzero sidecar section padding"
            );
        }
        let mut index = Self {
            mmap,
            file,
            params,
            clipped,
            sections,
            bytes: ComponentBytes::default(),
        };
        index.validate_map()?;
        index.bytes = index
            .inspect_lists(base)
            .with_context(|| format!("layout of {path:?}"))?;
        Ok(index)
    }

    /// Setting (A or B).
    pub fn mode(&self) -> ClipMode {
        self.params.mode
    }

    /// Code width of the high lists.
    pub fn b_high(&self) -> u8 {
        self.params.b_high
    }

    /// The clipping fraction denominator `p` the sidecar was built with.
    pub fn clip_p(&self) -> u32 {
        self.params.p
    }

    /// Only lists longer than this were eligible.
    pub fn l_min(&self) -> u32 {
        self.params.l_min
    }

    /// Number of clipped terms.
    pub fn num_clipped(&self) -> u32 {
        self.clipped
    }

    /// The base this sidecar is bound to.
    pub fn base_identity(&self) -> Identity {
        self.params.base
    }

    /// Exact serialized component lengths (no codebooks, no vocabulary).
    pub fn component_bytes(&self) -> ComponentBytes {
        self.bytes
    }

    /// Raw mapped bytes, for page-touch prefaulting before timed queries.
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Clipped term ids, ascending.
    pub fn terms(&self) -> impl Iterator<Item = u32> + '_ {
        let bitmap = self.bitmap();
        (0..self.params.num_terms).filter(move |&t| bit_set(bitmap, t as usize))
    }

    /// The high list of `term`, or `None` if the term is out of range or not clipped.
    pub fn list(&self, term: u32) -> Option<HiList<'_>> {
        if term >= self.params.num_terms || !bit_set(self.bitmap(), term as usize) {
            return None;
        }
        Some(
            self.list_at(self.rank(term))
                .expect("validated sidecar list"),
        )
    }

    fn bitmap(&self) -> &[u8] {
        let start = HI_HEADER_BYTES as usize;
        &self.mmap[start..start + bitmap_bytes(self.params.num_terms)]
    }

    fn rank_sample(&self, i: usize) -> u32 {
        u32_at(
            &self.mmap,
            HI_HEADER_BYTES as usize + bitmap_bytes(self.params.num_terms) + 4 * i,
        )
    }

    /// Number of clipped terms before `term` (its lexicon row).
    fn rank(&self, term: u32) -> usize {
        let term = term as usize;
        let bitmap = self.bitmap();
        let sample_width = CB_MAP_SAMPLE_EVERY as usize;
        let sample = term / sample_width;
        let byte = term / 8;
        let in_byte = bitmap[byte] & ((1 << (term % 8)) - 1);
        (self.rank_sample(sample)
            + popcount(&bitmap[sample * (sample_width / 8)..byte])
            + in_byte.count_ones()) as usize
    }

    fn validate_map(&self) -> Result<()> {
        let bitmap = self.bitmap();
        validate_bitmap(bitmap, self.params.num_terms)?;
        let mut rank = 0;
        for (i, group) in bitmap.chunks(CB_MAP_SAMPLE_EVERY as usize / 8).enumerate() {
            ensure!(
                self.rank_sample(i) == rank,
                "bad sidecar term-map rank sample {i}"
            );
            rank += popcount(group);
        }
        ensure!(
            rank == self.clipped,
            "sidecar clipped-term count disagrees with its term map"
        );
        Ok(())
    }

    fn lexicon_row(&self, j: usize) -> (u64, u32, f32, f32) {
        let at = self.sections.lexicon + j * HI_LEXICON_ENTRY_BYTES as usize;
        (
            u64_at(&self.mmap, at),
            u32_at(&self.mmap, at + 8),
            f32::from_bits(u32_at(&self.mmap, at + 12)),
            f32::from_bits(u32_at(&self.mmap, at + 16)),
        )
    }

    fn list_at(&self, j: usize) -> Result<HiList<'_>> {
        let (start, df, max_value, cap_value) = self.lexicon_row(j);
        let postings = &self.mmap[self.sections.postings..];
        let end = if j + 1 == self.clipped as usize {
            postings.len() as u64
        } else {
            self.lexicon_row(j + 1).0
        };
        ensure!(
            start <= end && end <= postings.len() as u64,
            "sidecar list {j}: invalid list offset"
        );
        let blocks = num_blocks(df.into(), self.params.block as usize);
        let dir_bytes = blocks * directory_bytes(1, self.params.packing == Packing::Adaptive);
        ensure!(
            dir_bytes <= end - start,
            "sidecar list {j}: truncated directory"
        );
        let (directory, payload) =
            postings[start as usize..end as usize].split_at(dir_bytes as usize);
        Ok(HiList {
            list: List::from_parts(
                df,
                max_value,
                self.params.block,
                self.params.packing == Packing::Adaptive,
                self.params.b_high,
                directory,
                payload,
            ),
            df,
            max_value,
            cap_value,
        })
    }

    fn inspect_lists(&self, base: &LsxIndex) -> Result<ComponentBytes> {
        let p = &self.params;
        let mut bytes = ComponentBytes {
            lexicon: HI_LEXICON_ENTRY_BYTES * u64::from(self.clipped),
            cb_map: cb_map_bytes(p.num_terms.into()),
            ..ComponentBytes::default()
        };
        bytes.header = header_bytes(&[bytes.cb_map, bytes.lexicon]);
        if self.clipped != 0 {
            ensure!(
                self.lexicon_row(0).0 == 0,
                "first sidecar list must start at offset zero"
            );
        }
        let adaptive = p.packing == Packing::Adaptive;
        let mut implied = Vec::new();
        for (j, term) in self.terms().enumerate() {
            let list = self.list_at(j)?;
            ensure!(
                list.df >= 1 && list.df <= p.num_docs,
                "term {term}: invalid high df"
            );
            ensure!(
                list.max_value.is_finite()
                    && list.max_value > 0.0
                    && list.cap_value.is_finite()
                    && list.cap_value > 0.0,
                "term {term}: non-positive or non-finite maximum / cap"
            );
            let base_list = base
                .list(term)
                .with_context(|| format!("term {term} outside the base"))?;
            ensure!(
                u64::from(base_list.df) > u64::from(p.l_min)
                    && u64::from(list.df) <= u64::from(base_list.df) / u64::from(p.p),
                "term {term}: high df {} violates the clip rule for base df {}",
                list.df,
                base_list.df
            );
            if p.mode == ClipMode::B {
                implied_linear_points(list.max_value, p.b_high.into(), &mut implied)
                    .with_context(|| format!("term {term}: residual codebook"))?;
            }
            if p.mode == ClipMode::A {
                let points = base.points(term).context("base codebook")?;
                ensure!(
                    base_list.max_value.to_bits() == list.max_value.to_bits(),
                    "term {term}: sidecar maximum differs from the base's"
                );
                ensure!(
                    list.cap_value < list.max_value
                        && points
                            .binary_search_by(|x| x.total_cmp(&list.cap_value))
                            .is_ok(),
                    "term {term}: cap is not a base codebook point below the maximum"
                );
            }
            let mut offset = 0;
            let mut last = None;
            for block in 0..list.list.num_blocks() {
                let entry = list.list.entry(block);
                ensure!(
                    entry.wd <= 32 && entry.wc <= p.b_high.into(),
                    "term {term}, block {block}: invalid width"
                );
                ensure!(
                    entry.offset as u64 == offset,
                    "term {term}, block {block}: invalid payload offset"
                );
                ensure!(
                    entry.last < p.num_docs && last.is_none_or(|last| last < entry.last),
                    "term {term}, block {block}: invalid last_docid"
                );
                let n = list.list.len_at(block);
                let docids = payload_bytes(n, entry.wd);
                let impacts = payload_bytes(n, entry.wc);
                bytes.docids += docids;
                bytes.impacts += impacts;
                offset += docids + impacts;
                last = Some(entry.last);
            }
            ensure!(
                offset == list.list.payload_len() as u64,
                "term {term}: list byte length does not match its directory"
            );
            bytes.directory +=
                directory_bytes(num_blocks(list.df.into(), p.block as usize), adaptive);
        }
        ensure!(
            bytes.file_len() == self.mmap.len() as u64,
            "sidecar file length disagrees with list bytes"
        );
        bytes.finish();
        Ok(bytes)
    }

    fn verify_blocks(&self, base: &LsxIndex) -> Result<()> {
        self.verify_blocks_with(base, |_| Ok(()))
    }

    /// Checks every block and passes its decoded values to the visitor.
    ///
    /// Besides the base's block checks it verifies, per list: setting A: every code is below the
    /// base codebook's used prefix, above the cap code, and the largest code's point is the
    /// lexicon maximum; setting B: the largest code is the top code (the maximum residual `R`),
    /// and the **priming invariant** holds: every high docid is in the base's low list and carries
    /// that list's largest code (`≤ 1/p` of the list is probed, with a forward-only cursor). The
    /// planner's threshold priming relies on exactly this (a high posting's low score is the
    /// term's top low bound).
    pub fn verify_blocks_with(
        &self,
        base: &LsxIndex,
        mut visit: impl FnMut(DecodedBlock<'_>) -> Result<()>,
    ) -> Result<()> {
        let p = &self.params;
        let mut docs = vec![0; p.block as usize];
        let mut codes = vec![0; p.block as usize];
        for (j, term) in self.terms().enumerate() {
            let list = self.list_at(j)?;
            let points = match p.mode {
                ClipMode::A => Some(base.points(term).context("base codebook")?),
                ClipMode::B => None,
            };
            let limit = points.map_or(1usize << p.b_high, <[f32]>::len);
            let cap_code = points.map(|pts| {
                pts.binary_search_by(|x| x.total_cmp(&list.cap_value))
                    .expect("cap checked at open")
            });
            let mut prime_probe = match p.mode {
                ClipMode::A => None,
                ClipMode::B => Some(base_top_probe(base, term)?),
            };
            let mut prev = None;
            let mut max_code = 0;
            let mut min_code = u32::MAX;
            for block in 0..list.list.num_blocks() {
                let n = list.list.len_at(block);
                let entry = list.list.entry(block);
                let (doc_section, code_section) = list.list.sections(n, entry);
                let block_docs = &mut docs[..n];
                let block_codes = &mut codes[..n];
                bitpack::unpack_gaps_width(
                    doc_section,
                    entry.wd,
                    prev.unwrap_or(u32::MAX),
                    block_docs,
                );
                ensure!(
                    prev.is_none_or(|last| last < block_docs[0])
                        && block_docs.windows(2).all(|w| w[0] < w[1])
                        && block_docs[n - 1] < p.num_docs,
                    "term {term}, block {block}: decoded docids out of order or range"
                );
                ensure!(
                    block_docs[n - 1] == entry.last,
                    "term {term}, block {block}: decoded last_docid disagrees with directory"
                );
                ensure!(
                    block_docid_width(prev, block_docs) == entry.wd,
                    "term {term}, block {block}: nonminimal docid width"
                );
                bitpack::unpack_width(code_section, entry.wc, block_codes);
                let block_max = *block_codes.iter().max().unwrap();
                ensure!(
                    (block_max as usize) < limit,
                    "term {term}, block {block}: code outside the codebook"
                );
                if p.packing == Packing::Adaptive {
                    ensure!(
                        bits(block_max) == entry.wc,
                        "term {term}, block {block}: nonminimal adaptive width"
                    );
                }
                ensure!(
                    zero_tail(doc_section, n, entry.wd) && zero_tail(code_section, n, entry.wc),
                    "term {term}, block {block}: nonzero payload padding bits"
                );
                if let Some((cursor, top)) = prime_probe.as_mut() {
                    for &d in block_docs.iter() {
                        ensure!(
                            cursor.next_geq(d) == d && cursor.code() == Some(*top),
                            "term {term}: high document {d} is not in the base list at the list's top code (priming invariant)"
                        );
                    }
                }
                visit(DecodedBlock {
                    term,
                    start: block * p.block as usize,
                    docids: block_docs,
                    codes: block_codes,
                })?;
                prev = Some(entry.last);
                max_code = max_code.max(block_max);
                min_code = min_code.min(*block_codes.iter().min().unwrap());
            }
            match points {
                Some(pts) => {
                    ensure!(
                        pts[max_code as usize].to_bits() == list.max_value.to_bits(),
                        "term {term}: max_value disagrees with largest code"
                    );
                    ensure!(
                        min_code as usize > cap_code.unwrap(),
                        "term {term}: a high code is not above the cap code"
                    );
                }
                None => ensure!(
                    max_code as usize == limit - 1,
                    "term {term}: the largest residual code is not the top code"
                ),
            }
        }
        Ok(())
    }

    fn pre_postings_hash(&self) -> u64 {
        hash_bytes(&self.mmap[..self.sections.postings])
    }

    fn stamp_state(&self, path: &Path, base: &LsxIndex) -> Result<StampState> {
        let Some(stamp) = read_stamp(path)? else {
            return Ok(StampState::Missing);
        };
        if !stamp.is_current(
            HI_STAMP_VERSION,
            &self.file,
            self.mmap.len() as u64,
            self.pre_postings_hash(),
        )? {
            return Ok(StampState::Stale);
        }
        Ok(if stamp.bound_to(&base.file_binding()?) {
            StampState::Current
        } else {
            StampState::OtherBase
        })
    }
}

/// How a sidecar's stamp relates to the sidecar and the base it is being opened with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StampState {
    Missing,
    /// Present but for another file or content of the sidecar.
    Stale,
    /// Current for the sidecar, but issued for a different base file.
    OtherBase,
    Current,
}

/// The base list of `term` as a cursor, with its top code (the code of the list's largest value).
fn base_top_probe(base: &LsxIndex, term: u32) -> Result<(ListCursor<'_>, u8)> {
    let list = base.list(term).context("term outside the base")?;
    let points = base.points(term).context("base codebook")?;
    let top = points
        .binary_search_by(|x| x.total_cmp(&list.max_value))
        .ok()
        .and_then(|c| u8::try_from(c).ok())
        .with_context(|| format!("term {term}: base maximum is not a codebook point"))?;
    Ok((ListCursor::new(list), top))
}

/// Reports whether the sidecar has a matching full-verification stamp issued for `base`.
pub fn hi_is_verified(path: &Path, base: &LsxIndex) -> Result<bool> {
    Ok(HiIndex::open_structural(path, base)?.stamp_state(path, base)? == StampState::Current)
}

/// Re-derives a setting A sidecar from its base and fails on any difference (the exact rule is
/// the caller's, e.g. `quantize::clip::check_a`, since the index crate does not own the rule).
/// Stamp-issuing verification **requires** one: no setting A sidecar is stamped for exact search
/// without it.
pub type RederiveA<'a> = &'a dyn Fn(&LsxIndex, &HiIndex) -> Result<()>;

/// Decodes and checks every block, re-derives a setting A sidecar with `rederive_a`, then
/// atomically replaces the verification stamp, bound to this exact `base` file.
pub fn hi_verify(path: &Path, base: &LsxIndex, rederive_a: RederiveA<'_>) -> Result<HiIndex> {
    hi_verify_with(
        path,
        base,
        Some(rederive_a),
        |_| Ok((|_: DecodedBlock<'_>| Ok(()), ())),
        |_, ()| Ok(()),
    )
    .map(|(i, ())| i)
}

/// Fully verifies a sidecar and checks caller-supplied expectations in the same decode pass
/// (see [`super::verify_with`]). `prepare` sees the structurally validated index and returns the
/// block visitor and a caller-defined state; `finish` sees the state after the decode and may
/// reject the file.
///
/// `stamp = Some(rederive_a)` issues the exact-search stamp: after the decode (which includes the
/// setting B priming invariant and implied-codebook checks) and `finish`, a setting A sidecar must
/// also pass `rederive_a`; only then is the stamp written, bound to `base`'s file (length, mtime,
/// device, inode and a whole-file content hash). `None` decodes without stamping.
pub fn hi_verify_with<F, T, R>(
    path: &Path,
    base: &LsxIndex,
    stamp: Option<RederiveA<'_>>,
    prepare: impl FnOnce(&HiIndex) -> Result<(F, T)>,
    finish: impl FnOnce(&HiIndex, T) -> Result<R>,
) -> Result<(HiIndex, R)>
where
    F: FnMut(DecodedBlock<'_>) -> Result<()>,
{
    let index = HiIndex::open_structural(path, base)?;
    let pending = stamp
        .map(|_| -> Result<Stamp> {
            Ok(Stamp::new(
                HI_STAMP_VERSION,
                &index.file,
                index.mmap.len() as u64,
                index.pre_postings_hash(),
            )?
            .with_base(base.binding()?))
        })
        .transpose()?;
    let (visit, state) = prepare(&index)?;
    index
        .verify_blocks_with(base, visit)
        .with_context(|| format!("decode {path:?}"))?;
    let result = finish(&index, state)?;
    if let (Some(rederive_a), Some(stamp)) = (stamp, pending) {
        if index.mode() == ClipMode::A {
            rederive_a(base, &index)
                .with_context(|| format!("setting A re-derivation of {path:?}"))?;
        }
        write_verification_stamp(path, &index.file, &stamp)?;
    }
    Ok((index, result))
}

#[cfg(test)]
mod tests;
