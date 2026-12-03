//! Structural validation, full block verification, and verification stamps.

use super::*;
use crate::{bitpack, rinv};
use anyhow::Context;
use memmap2::Mmap;
use std::fs::{self, File};
use std::io::{BufReader, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

/// A memory-mapped, structurally validated compressed index. Keep the underlying file immutable
/// while it is open. A producer must publish a new inode instead of changing bytes in place.
pub struct LsxIndex {
    mmap: Mmap,
    file: File,
    layout: Layout,
    sections: Sections,
    postings: u64,
    bytes: ComponentBytes,
}

#[derive(Clone, Copy)]
pub(super) struct DirectoryEntry {
    pub last: u32,
    pub offset: usize,
    pub wd: u32,
    pub wc: u32,
}

/// Borrowed list metadata and compressed bytes. Cheap to copy into reusable cursor state.
#[derive(Clone, Copy)]
pub struct List<'a> {
    /// Number of postings in this list.
    pub df: u32,
    /// Maximum reconstructed impact (zero for an empty list).
    pub max_value: f32,
    blocks: u32,
    block_size: u16,
    entry_bytes: u8,
    fixed_width: u8,
    directory: &'a [u8],
    payload: &'a [u8],
}

/// Posting data passed to a verifier's visitor after decoding and checking a block.
pub struct DecodedBlock<'a> {
    /// Term whose postings are in the block.
    pub term: u32,
    /// Offset of its first posting within the term's list.
    pub start: usize,
    /// Decoded docids.
    pub docids: &'a [u32],
    /// Decoded impact codes.
    pub codes: &'a [u32],
}

impl<'a> List<'a> {
    /// A list view over a directory and payload that the caller has structurally validated.
    pub(super) fn from_parts(
        df: u32,
        max_value: f32,
        block_size: u16,
        adaptive: bool,
        fixed_width: u8,
        directory: &'a [u8],
        payload: &'a [u8],
    ) -> Self {
        Self {
            df,
            max_value,
            blocks: num_blocks(df.into(), block_size as usize) as u32,
            block_size,
            entry_bytes: directory_bytes(1, adaptive) as u8,
            fixed_width,
            directory,
            payload,
        }
    }

    /// Bytes of the payload that follows the directory.
    pub(super) fn payload_len(self) -> usize {
        self.payload.len()
    }

    /// Number of encoded blocks.
    pub fn num_blocks(self) -> usize {
        self.blocks as usize
    }

    pub(super) fn len_at(self, block: usize) -> usize {
        let full = self.block_size as usize;
        (self.df as usize - block * full).min(full)
    }

    #[inline]
    pub(super) fn last_docid(self, block: usize) -> u32 {
        u32_at(self.directory, block * self.entry_bytes as usize)
    }

    #[inline]
    pub(super) fn entry(self, block: usize) -> DirectoryEntry {
        let at = block * self.entry_bytes as usize;
        DirectoryEntry {
            last: u32_at(self.directory, at),
            offset: u32_at(self.directory, at + 4) as usize,
            wd: self.directory[at + 8].into(),
            wc: if self.entry_bytes == DIR_ENTRY_ADAPTIVE as u8 {
                self.directory[at + 9].into()
            } else {
                self.fixed_width.into()
            },
        }
    }

    pub(super) fn sections(self, n: usize, entry: DirectoryEntry) -> (&'a [u8], &'a [u8]) {
        let end_docs = entry.offset + payload_bytes(n, entry.wd) as usize;
        let end_codes = end_docs + payload_bytes(n, entry.wc) as usize;
        (
            &self.payload[entry.offset..end_docs],
            &self.payload[end_docs..end_codes],
        )
    }

    pub(super) fn base(self, block: usize) -> u32 {
        if block == 0 {
            u32::MAX
        } else {
            self.last_docid(block - 1)
        }
    }
}

impl LsxIndex {
    /// Opens an immutable index. A matching stamp bypasses the full decode. Unstamped files
    /// are decoded once on open so incorrect last docids and maxima cannot escape validation.
    pub fn open(path: &Path) -> Result<Self> {
        let index = Self::open_structural(path)?;
        if !index.has_matching_stamp(path)? {
            index
                .verify_blocks()
                .with_context(|| format!("decode {path:?}"))?;
        }
        Ok(index)
    }

    /// Opens an index for exact search, requiring a matching full-verification stamp.
    pub fn open_verified(path: &Path) -> Result<Self> {
        let index = Self::open_structural(path)?;
        ensure!(
            index.has_matching_stamp(path)?,
            "{path:?}: missing or stale verification stamp; run lsr lsx verify --decode"
        );
        Ok(index)
    }

    fn open_structural(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {path:?}"))?;
        ensure!(
            file.metadata()?.len() >= HEADER_BYTES,
            "{path:?}: short LSX header"
        );
        // SAFETY: LSX files are immutable once published. Publishers stage a new file and
        // rename it into place rather than modifying the inode held by existing readers.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {path:?}"))?;
        ensure!(
            mmap.len() >= HEADER_BYTES as usize,
            "{path:?}: short mapped LSX header"
        );
        let (layout, locals, postings) =
            read_header(&mmap).with_context(|| format!("header of {path:?}"))?;
        let sections = Sections::new(layout, locals);
        ensure!(
            u64_at(&mmap, 36) == sections.map as u64
                && u64_at(&mmap, 44) == sections.codebooks as u64
                && u64_at(&mmap, 52) == sections.postings as u64
                && sections.postings <= mmap.len(),
            "{path:?}: invalid LSX section offsets"
        );
        for (start, end) in [
            (sections.lexicon_end, sections.map),
            (sections.map_end, sections.codebooks),
            (sections.codebooks_end, sections.postings),
        ] {
            ensure!(
                mmap[start..end].iter().all(|&b| b == 0),
                "{path:?}: nonzero LSX section padding"
            );
        }
        let mut index = Self {
            mmap,
            file,
            layout,
            sections,
            postings,
            bytes: ComponentBytes::default(),
        };
        index.validate_codebooks(locals)?;
        index.bytes = index
            .inspect_lists()
            .with_context(|| format!("layout of {path:?}"))?;
        Ok(index)
    }

    /// Index dimensions, packing and codebook scope.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Total number of postings in the index.
    pub fn num_postings(&self) -> u64 {
        self.postings
    }

    /// Actual serialized component lengths, with an optional separately measured vocab size.
    pub fn component_bytes(&self, vocab_bytes: u64) -> ComponentBytes {
        let mut bytes = self.bytes;
        bytes.vocab = vocab_bytes;
        bytes.finish();
        bytes
    }

    /// Raw mapped bytes, for example for page-touch prefaulting before timed queries.
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// FxHash64 of the header and flat lexicon, used as part of the immutable base identity.
    pub fn header_lexicon_hash(&self) -> u64 {
        hash_bytes(&self.mmap[..self.sections.lexicon_end])
    }

    /// The identity a clipping sidecar binds to (file length and header + lexicon hash).
    pub fn identity(&self) -> Identity {
        Identity {
            len: self.mmap.len() as u64,
            header_lexicon_hash: self.header_lexicon_hash(),
        }
    }

    fn pre_postings_hash(&self) -> u64 {
        hash_bytes(&self.mmap[..self.sections.postings])
    }

    /// The exact file this mapping reads, for binding a sidecar's verification stamp to it:
    /// length, mtime, device and inode of the open file, plus an FxHash64 of the *whole* mapped
    /// file (postings included), which costs one pass over the file and so is taken only when a
    /// stamp is written. Opening a stamped sidecar re-checks the metadata fields only (the same
    /// trust as the base's own stamp); two different base files can therefore never share a
    /// sidecar stamp, even when their header, lexicon and codebooks are identical.
    pub(super) fn binding(&self) -> Result<BaseBinding> {
        let mut binding = self.file_binding()?;
        binding.content_hash = hash_bytes(&self.mmap);
        Ok(binding)
    }

    /// [`LsxIndex::binding`] without the content hash (metadata fields only; hash 0).
    pub(super) fn file_binding(&self) -> Result<BaseBinding> {
        let metadata = self.file.metadata()?;
        Ok(BaseBinding {
            length: self.mmap.len() as u64,
            mtime: metadata.modified()?,
            dev: metadata.dev(),
            ino: metadata.ino(),
            content_hash: 0,
        })
    }

    /// Returns a borrowed list, or `None` for a term outside the vocabulary.
    pub fn list(&self, term: u32) -> Option<List<'_>> {
        (term < self.layout.num_terms).then(|| self.list_checked(term).expect("validated LSX list"))
    }

    /// Returns the strictly positive points of the selected codebook, omitting padding.
    pub fn points(&self, term: u32) -> Option<&[f32]> {
        if term >= self.layout.num_terms {
            return None;
        }
        let row = self.row(self.row_for_term(term as usize));
        Some(&row[..row.partition_point(|&x| x > 0.0)])
    }

    fn bitmap(&self) -> &[u8] {
        &self.mmap[self.sections.map..self.sections.map + bitmap_bytes(self.layout.num_terms)]
    }

    fn rank_sample(&self, i: usize) -> u32 {
        u32_at(
            &self.mmap,
            self.sections.map + bitmap_bytes(self.layout.num_terms) + 4 * i,
        )
    }

    fn row_for_term(&self, term: usize) -> usize {
        if !self.layout.per_term_scope || !bit_set(self.bitmap(), term) {
            return 0;
        }
        let bitmap = self.bitmap();
        let sample_width = CB_MAP_SAMPLE_EVERY as usize;
        let sample = term / sample_width;
        let byte = term / 8;
        let in_byte = bitmap[byte] & ((1 << (term % 8)) - 1);
        let rank = self.rank_sample(sample)
            + popcount(&bitmap[sample * (sample_width / 8)..byte])
            + in_byte.count_ones();
        1 + rank as usize
    }

    fn row(&self, row: usize) -> &[f32] {
        let bytes_per_row = self.layout.stride() * 4;
        let start = self.sections.codebooks + row * bytes_per_row;
        // The mmap base and codebook offset are aligned. The workspace targets LE only.
        bytemuck::cast_slice(&self.mmap[start..start + bytes_per_row])
    }

    fn validate_codebooks(&self, locals: u32) -> Result<()> {
        if self.layout.per_term_scope {
            let bitmap = self.bitmap();
            validate_bitmap(bitmap, self.layout.num_terms)?;
            let mut rank = 0;
            for (i, group) in bitmap.chunks(CB_MAP_SAMPLE_EVERY as usize / 8).enumerate() {
                ensure!(
                    self.rank_sample(i) == rank,
                    "bad LSX codebook rank sample {i}"
                );
                rank += popcount(group);
            }
            ensure!(
                rank == locals,
                "LSX local codebook count disagrees with bitmap"
            );
        }
        for row in 0..=locals as usize {
            validate_row(self.row(row)).with_context(|| format!("LSX codebook row {row}"))?;
        }
        Ok(())
    }

    fn list_offset(&self, term: u32) -> u64 {
        let entry = HEADER_BYTES as usize + term as usize * LEXICON_ENTRY_BYTES as usize;
        u64_at(&self.mmap, entry)
    }

    fn list_checked(&self, term: u32) -> Result<List<'_>> {
        let at = HEADER_BYTES as usize + term as usize * LEXICON_ENTRY_BYTES as usize;
        let df = u32_at(&self.mmap, at + 8);
        ensure!(
            df <= self.layout.num_docs,
            "term {term}: df exceeds num_docs"
        );
        let postings = &self.mmap[self.sections.postings..];
        let start = self.list_offset(term);
        let end = if term + 1 == self.layout.num_terms {
            postings.len() as u64
        } else {
            self.list_offset(term + 1)
        };
        ensure!(
            start <= end && end <= postings.len() as u64,
            "term {term}: invalid list offset"
        );
        let blocks = num_blocks(df.into(), self.layout.block as usize);
        let entry_bytes = directory_bytes(1, self.layout.packing == Packing::Adaptive);
        let dir_bytes = blocks * entry_bytes;
        ensure!(dir_bytes <= end - start, "term {term}: truncated directory");
        let (directory, payload) =
            postings[start as usize..end as usize].split_at(dir_bytes as usize);
        Ok(List {
            df,
            max_value: f32::from_bits(u32_at(&self.mmap, at + 12)),
            blocks: blocks as u32,
            block_size: self.layout.block,
            entry_bytes: entry_bytes as u8,
            fixed_width: self.layout.bits,
            directory,
            payload,
        })
    }

    fn inspect_lists(&self) -> Result<ComponentBytes> {
        let mut bytes = ComponentBytes {
            lexicon: lexicon_bytes(self.layout.num_terms.into()),
            cb_map: (self.sections.map_end - self.sections.map) as u64,
            codebooks: (self.sections.codebooks_end - self.sections.codebooks) as u64,
            ..ComponentBytes::default()
        };
        bytes.header = header_bytes(&[bytes.lexicon, bytes.cb_map, bytes.codebooks]);
        if self.layout.num_terms != 0 {
            ensure!(
                self.list_offset(0) == 0,
                "first LSX list must start at offset zero"
            );
        }
        let mut postings = 0u64;
        for term in 0..self.layout.num_terms {
            let list = self.list_checked(term)?;
            if list.df == 0 {
                ensure!(
                    list.max_value.to_bits() == 0,
                    "term {term}: empty list has a nonzero maximum"
                );
            } else {
                let points = self.points(term).unwrap();
                ensure!(
                    points
                        .binary_search_by(|p| p.total_cmp(&list.max_value))
                        .is_ok(),
                    "term {term}: max_value is not a codebook point"
                );
            }
            let mut offset = 0;
            let mut last = None;
            for block in 0..list.num_blocks() {
                let entry = list.entry(block);
                ensure!(
                    entry.wd <= 32 && entry.wc <= self.layout.bits.into(),
                    "term {term}, block {block}: invalid width"
                );
                ensure!(
                    entry.offset as u64 == offset,
                    "term {term}, block {block}: invalid payload offset"
                );
                ensure!(
                    entry.last < self.layout.num_docs && last.is_none_or(|last| last < entry.last),
                    "term {term}, block {block}: invalid last_docid"
                );
                let n = list.len_at(block);
                let docids = payload_bytes(n, entry.wd);
                let impacts = payload_bytes(n, entry.wc);
                bytes.docids += docids;
                bytes.impacts += impacts;
                offset += docids + impacts;
                last = Some(entry.last);
            }
            ensure!(
                offset == list.payload.len() as u64,
                "term {term}: list byte length does not match its directory"
            );
            postings += u64::from(list.df);
            bytes.directory += list.directory.len() as u64;
        }
        ensure!(
            postings == self.postings,
            "LSX posting count disagrees with lexicon"
        );
        ensure!(
            bytes.file_len() == self.mmap.len() as u64,
            "LSX file length disagrees with list bytes"
        );
        Ok(bytes)
    }

    fn verify_blocks(&self) -> Result<()> {
        self.verify_blocks_with(|_| Ok(()))
    }

    /// Checks every block and passes its decoded values to the visitor.
    pub fn verify_blocks_with(
        &self,
        mut visit: impl FnMut(DecodedBlock<'_>) -> Result<()>,
    ) -> Result<()> {
        let mut docs = vec![0; self.layout.block as usize];
        let mut codes = vec![0; self.layout.block as usize];
        for term in 0..self.layout.num_terms {
            let list = self.list(term).unwrap();
            if list.df == 0 {
                continue;
            }
            let points = self.points(term).unwrap();
            let mut prev = None;
            let mut max_code = 0;
            for block in 0..list.num_blocks() {
                let n = list.len_at(block);
                let entry = list.entry(block);
                let (doc_section, code_section) = list.sections(n, entry);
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
                        && block_docs[n - 1] < self.layout.num_docs,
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
                    (block_max as usize) < points.len(),
                    "term {term}, block {block}: code outside used codebook"
                );
                if self.layout.packing == Packing::Adaptive {
                    ensure!(
                        bits(block_max) == entry.wc,
                        "term {term}, block {block}: nonminimal adaptive width"
                    );
                }
                ensure!(
                    zero_tail(doc_section, n, entry.wd) && zero_tail(code_section, n, entry.wc),
                    "term {term}, block {block}: nonzero payload padding bits"
                );
                visit(DecodedBlock {
                    term,
                    start: block * self.layout.block as usize,
                    docids: block_docs,
                    codes: block_codes,
                })?;
                prev = Some(entry.last);
                max_code = max_code.max(block_max);
            }
            ensure!(
                points[max_code as usize].to_bits() == list.max_value.to_bits(),
                "term {term}: max_value disagrees with largest code"
            );
        }
        Ok(())
    }

    /// Checks the stamp against this mapping. Missing and malformed stamps are cache misses.
    fn has_matching_stamp(&self, path: &Path) -> Result<bool> {
        let Some(stamp) = read_stamp(path)? else {
            return Ok(false);
        };
        stamp.is_current(
            STAMP_VERSION,
            &self.file,
            self.mmap.len() as u64,
            self.pre_postings_hash(),
        )
    }
}

fn read_header(bytes: &[u8]) -> Result<(Layout, u32, u64)> {
    ensure!(&bytes[..8] == MAGIC, "bad LSX magic");
    ensure!(u16_at(bytes, 8) == VERSION, "unknown LSX version");
    let flags = u16_at(bytes, 10);
    ensure!(
        flags & !(FLAG_ADAPTIVE | FLAG_LOCAL) == 0,
        "unknown LSX flags"
    );
    ensure!(
        bytes[15] == 0 && u32_at(bytes, 60) == 0,
        "nonzero LSX reserved field"
    );
    let layout = Layout {
        num_docs: u32_at(bytes, 16),
        num_terms: u32_at(bytes, 20),
        block: u16_at(bytes, 12),
        bits: bytes[14],
        packing: if flags & FLAG_ADAPTIVE == 0 {
            Packing::Fixed
        } else {
            Packing::Adaptive
        },
        per_term_scope: flags & FLAG_LOCAL != 0,
    };
    layout.validate()?;
    let locals = u32_at(bytes, 32);
    ensure!(
        locals <= layout.num_terms && (layout.per_term_scope || locals == 0),
        "invalid LSX local codebook count"
    );
    Ok((layout, locals, u64_at(bytes, 24)))
}

pub(super) fn zero_tail(src: &[u8], n: usize, width: u32) -> bool {
    let used = n * width as usize % 8;
    used == 0 || src[src.len() - 1] >> used == 0
}

const STAMP_VERSION: u32 = 1;

/// A verification stamp: written next to an artifact after its full decode, and trusted only while
/// the file's identity (length, mtime, device, inode) and its pre-postings hash still match.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stamp {
    version: u32,
    length: u64,
    mtime: SystemTime,
    dev: u64,
    ino: u64,
    pre_postings_hash: u64,
    /// Sidecar stamps only: the exact base file the sidecar was verified against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    base: Option<BaseBinding>,
}

/// The identity of one base `.lsx` file as a sidecar stamp records it (see
/// [`LsxIndex::binding`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BaseBinding {
    length: u64,
    mtime: SystemTime,
    dev: u64,
    ino: u64,
    /// FxHash64 of the whole base file at stamp time (not re-read when a sidecar is opened).
    content_hash: u64,
}

impl BaseBinding {
    /// Same file on the same device, with the same length and mtime (the content hash is audit
    /// data, taken once at verify time).
    fn same_file(&self, other: &BaseBinding) -> bool {
        self.length == other.length
            && self.mtime == other.mtime
            && self.dev == other.dev
            && self.ino == other.ino
    }
}

impl Stamp {
    pub(super) fn new(version: u32, file: &File, len: u64, hash: u64) -> Result<Self> {
        let metadata = file.metadata()?;
        Ok(Self {
            version,
            length: len,
            mtime: metadata.modified()?,
            dev: metadata.dev(),
            ino: metadata.ino(),
            pre_postings_hash: hash,
            base: None,
        })
    }

    /// Binds this (sidecar) stamp to the exact base file it was verified against.
    pub(super) fn with_base(mut self, base: BaseBinding) -> Self {
        self.base = Some(base);
        self
    }

    /// `true` iff this stamp is bound to `base`'s file (a stamp without a binding never is).
    pub(super) fn bound_to(&self, base: &BaseBinding) -> bool {
        self.base.as_ref().is_some_and(|b| b.same_file(base))
    }

    fn matches_metadata(&self, metadata: &fs::Metadata) -> Result<bool> {
        Ok(self.length == metadata.len()
            && self.mtime == metadata.modified()?
            && self.dev == metadata.dev()
            && self.ino == metadata.ino())
    }

    /// `true` iff this stamp is of `version` and describes `file` as currently mapped.
    pub(super) fn is_current(
        &self,
        version: u32,
        file: &File,
        len: u64,
        hash: u64,
    ) -> Result<bool> {
        Ok(self.version == version
            && self.length == len
            && self.matches_metadata(&file.metadata()?)?
            && self.pre_postings_hash == hash)
    }
}

/// Reads `<path>.verified.json`; a missing or malformed stamp is `None`.
pub(super) fn read_stamp(path: &Path) -> Result<Option<Stamp>> {
    let stamp_path = rinv::sidecar(path, ".verified.json");
    match File::open(&stamp_path) {
        Ok(file) => Ok(serde_json::from_reader::<_, Stamp>(BufReader::new(file)).ok()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read {stamp_path:?}")),
    }
}

/// Checks the artifact and reports whether it has a matching full-verification stamp.
pub fn is_verified(path: &Path) -> Result<bool> {
    LsxIndex::open_structural(path)?.has_matching_stamp(path)
}

/// Decodes and checks every block, then atomically replaces the verification stamp.
pub fn verify(path: &Path) -> Result<LsxIndex> {
    verify_with(path, true, |_| Ok((|_: DecodedBlock<'_>| Ok(()), ()))).map(|(index, ())| index)
}

/// Fully verifies an index and checks caller-supplied expectations in the same decode pass.
/// The preparation callback sees the structurally validated index and returns a block visitor
/// and a caller-defined result. A requested stamp is written only after all checks succeed.
pub fn verify_with<F, T>(
    path: &Path,
    write_stamp: bool,
    prepare: impl FnOnce(&LsxIndex) -> Result<(F, T)>,
) -> Result<(LsxIndex, T)>
where
    F: FnMut(DecodedBlock<'_>) -> Result<()>,
{
    let index = LsxIndex::open_structural(path)?;
    let stamp = write_stamp
        .then(|| {
            Stamp::new(
                STAMP_VERSION,
                &index.file,
                index.mmap.len() as u64,
                index.pre_postings_hash(),
            )
        })
        .transpose()?;
    let (visit, result) = prepare(&index)?;
    index
        .verify_blocks_with(visit)
        .with_context(|| format!("decode {path:?}"))?;
    if let Some(stamp) = stamp {
        write_verification_stamp(path, &index.file, &stamp)?;
    }
    Ok((index, result))
}

pub(super) fn write_verification_stamp(
    path: &Path,
    index_file: &File,
    stamp: &Stamp,
) -> Result<()> {
    let check_path = || -> Result<()> {
        let named = fs::metadata(path).with_context(|| format!("stat verified index {path:?}"))?;
        ensure!(
            stamp.matches_metadata(&index_file.metadata()?)? && stamp.matches_metadata(&named)?,
            "{path:?}: file changed during verification"
        );
        Ok(())
    };
    check_path()?;
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let out = rinv::sidecar(path, ".verified.json");
    let tmp = rinv::sidecar(
        &out,
        &format!(
            ".tmp-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ),
    );
    let mut file = File::create_new(&tmp)?;
    let result = (|| -> Result<()> {
        serde_json::to_writer_pretty(&mut file, stamp)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        check_path()?;
        fs::rename(&tmp, &out)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}
