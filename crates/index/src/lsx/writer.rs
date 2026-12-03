//! Streaming LSX output, with a lexicon backpatch and scratch for at most one list.

use super::*;
use crate::bitpack;
use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// The sequential bytes and one backpatch required by the writer.
pub trait Sink {
    /// Writes or counts the supplied bytes at the current position.
    fn write(&mut self, bytes: &[u8]) -> io::Result<()>;
    /// Moves to an absolute output position.
    fn seek(&mut self, position: u64) -> io::Result<()>;
    /// Flushes buffered output.
    fn flush(&mut self) -> io::Result<()>;
}

/// Buffered output into a new file. The caller publishes the file after a successful finish.
pub struct FileSink(BufWriter<File>);

impl FileSink {
    /// Creates a new file and rejects an existing path.
    pub fn create(path: &Path) -> io::Result<Self> {
        Ok(Self(BufWriter::with_capacity(
            1 << 20,
            File::create_new(path)?,
        )))
    }
}

impl Sink for FileSink {
    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.0.write_all(bytes)
    }

    fn seek(&mut self, position: u64) -> io::Result<()> {
        self.0.seek(SeekFrom::Start(position)).map(drop)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

/// Null sink tracking the same high-water mark as a seekable file.
#[derive(Debug, Default)]
pub struct CountingSink {
    position: u64,
    len: u64,
}

impl CountingSink {
    /// Logical file length after writes and backpatches.
    pub fn file_len(&self) -> u64 {
        self.len
    }
}

impl Sink for CountingSink {
    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.position += bytes.len() as u64;
        self.len = self.len.max(self.position);
        Ok(())
    }

    fn seek(&mut self, position: u64) -> io::Result<()> {
        self.position = position;
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Serializes lists in term-id order into a file or a counting sink.
pub struct LsxWriter<S> {
    sink: S,
    layout: Layout,
    lexicon: Vec<u8>,
    bitmap: Vec<u8>,
    points_used: Vec<usize>,
    rows: Vec<Vec<f32>>,
    local_row: usize,
    sections: Sections,
    num_postings: u64,
    bytes: ComponentBytes,
    encoder: ListEncoder,
}

pub(super) fn zeros(sink: &mut impl Sink, mut n: usize) -> io::Result<()> {
    let zero = [0; 8192];
    while n != 0 {
        let len = n.min(zero.len());
        sink.write(&zero[..len])?;
        n -= len;
    }
    Ok(())
}

/// Bytes and the largest code of one encoded list.
pub(super) struct Encoded {
    pub docid_bytes: u64,
    pub impact_bytes: u64,
    pub max_code: u8,
}

/// Encodes one posting list into its directory and payload bytes, reusing scratch. Shared by the
/// base writer and the clipping sidecar writer so both emit the same §2 list layout.
pub(super) struct ListEncoder {
    pub directory: Vec<u8>,
    pub payload: Vec<u8>,
    gaps: Vec<u32>,
}

impl ListEncoder {
    pub fn new(block: u16) -> Self {
        Self {
            directory: Vec::new(),
            payload: Vec::new(),
            gaps: Vec::with_capacity(block as usize),
        }
    }

    /// Encodes a non-empty or empty list. Every code must be `< code_limit` (and `< 2^layout.bits`).
    pub fn encode(
        &mut self,
        term: usize,
        docs: &[u32],
        codes: &[u8],
        layout: Layout,
        code_limit: usize,
    ) -> Result<Encoded> {
        ensure!(
            docs.len() == codes.len(),
            "term {term}: docid/code lengths differ"
        );
        let block = layout.block as usize;
        let mut prev = None;
        let mut list_max_code = 0;
        let mut docid_bytes = 0;
        let mut impact_bytes = 0;
        self.directory.clear();
        self.payload.clear();
        for (docs, codes) in docs.chunks(block).zip(codes.chunks(block)) {
            let last = docs[docs.len() - 1];
            ensure!(last < layout.num_docs, "term {term}: docid out of range");
            let max_code = *codes.iter().max().unwrap();
            ensure!(
                (max_code as usize) < code_limit,
                "term {term}: code out of range"
            );
            list_max_code = list_max_code.max(max_code);

            let mut base = prev.map_or(0, |last| last + 1);
            self.gaps.clear();
            for &doc in docs {
                ensure!(
                    doc >= base && doc <= last,
                    "term {term}: docids not strictly increasing"
                );
                self.gaps.push(doc - base);
                base = doc + 1;
            }
            let wd = bits(*self.gaps.iter().max().unwrap());
            let offset = u32::try_from(self.payload.len())?;
            self.directory.extend_from_slice(&last.to_le_bytes());
            self.directory.extend_from_slice(&offset.to_le_bytes());
            self.directory.push(wd as u8);
            let wc = if layout.packing == Packing::Adaptive {
                let width = bits(max_code.into());
                self.directory.push(width as u8);
                width
            } else {
                layout.bits.into()
            };

            bitpack::pack(&self.gaps, wd, &mut self.payload);
            let end_docs = self.payload.len();
            bitpack::pack(codes, wc, &mut self.payload);
            docid_bytes += end_docs as u64 - u64::from(offset);
            impact_bytes += (self.payload.len() - end_docs) as u64;
            prev = Some(last);
        }
        Ok(Encoded {
            docid_bytes,
            impact_bytes,
            max_code: list_max_code,
        })
    }
}

impl<S: Sink> LsxWriter<S> {
    /// Starts a file. Rows must have stride `2^bits`, global first and locals in set-bit
    /// order. The bitmap must be empty for global scope. `vocab_bytes` prices the sidecar.
    pub fn new(
        mut sink: S,
        layout: Layout,
        rows: Vec<Vec<f32>>,
        bitmap: Vec<u8>,
        vocab_bytes: u64,
    ) -> Result<Self> {
        layout.validate()?;
        let locals = if layout.per_term_scope {
            validate_bitmap(&bitmap, layout.num_terms)?;
            popcount(&bitmap)
        } else {
            ensure!(bitmap.is_empty(), "global LSX index cannot have a bitmap");
            0
        };
        ensure!(
            rows.len() == 1 + locals as usize,
            "wrong number of LSX codebook rows"
        );
        let points_used = rows
            .iter()
            .map(|row| {
                ensure!(row.len() == layout.stride(), "wrong LSX codebook stride");
                validate_row(row)
            })
            .collect::<Result<Vec<_>>>()?;
        let sections = Sections::new(layout, locals);
        zeros(&mut sink, sections.map)?;
        sink.write(&bitmap)?;
        let mut rank = 0u32;
        for sample in bitmap.chunks(CB_MAP_SAMPLE_EVERY as usize / 8) {
            sink.write(&rank.to_le_bytes())?;
            rank += popcount(sample);
        }
        zeros(&mut sink, sections.codebooks - sections.map_end)?;
        let mut row_bytes = Vec::with_capacity(layout.stride() * 4);
        for row in &rows {
            row_bytes.clear();
            for &point in row {
                row_bytes.extend_from_slice(&point.to_le_bytes());
            }
            sink.write(&row_bytes)?;
        }
        zeros(&mut sink, sections.postings - sections.codebooks_end)?;

        let bytes = ComponentBytes {
            lexicon: lexicon_bytes(layout.num_terms.into()),
            cb_map: (sections.map_end - sections.map) as u64,
            codebooks: (sections.codebooks_end - sections.codebooks) as u64,
            header: HEADER_BYTES
                + ((sections.map - sections.lexicon_end)
                    + (sections.codebooks - sections.map_end)
                    + (sections.postings - sections.codebooks_end)) as u64,
            vocab: vocab_bytes,
            ..ComponentBytes::default()
        };
        Ok(Self {
            sink,
            layout,
            lexicon: Vec::with_capacity(bytes.lexicon as usize),
            bitmap,
            points_used,
            rows,
            local_row: 1,
            sections,
            num_postings: 0,
            bytes,
            encoder: ListEncoder::new(layout.block),
        })
    }

    /// Appends the next term's strictly increasing docids and parallel impact codes.
    /// Supply an empty pair for an empty list. Discard the writer after a sink error.
    pub fn write_term(&mut self, docs: &[u32], codes: &[u8]) -> Result<()> {
        let term = self.lexicon.len() / LEXICON_ENTRY_BYTES as usize;
        ensure!(term < self.layout.num_terms as usize, "too many LSX lists");
        let df = u32::try_from(docs.len())?;
        let local = self.layout.per_term_scope && bit_set(&self.bitmap, term);
        let row = if local { self.local_row } else { 0 };
        let start = self.bytes.docids + self.bytes.impacts + self.bytes.directory;

        let coded = self
            .encoder
            .encode(term, docs, codes, self.layout, self.points_used[row])?;
        self.sink.write(&self.encoder.directory)?;
        self.sink.write(&self.encoder.payload)?;

        let max_value = if df == 0 {
            0.0
        } else {
            self.rows[row][coded.max_code as usize]
        };
        self.lexicon.extend_from_slice(&start.to_le_bytes());
        self.lexicon.extend_from_slice(&df.to_le_bytes());
        self.lexicon.extend_from_slice(&max_value.to_le_bytes());
        self.local_row += usize::from(local);
        self.bytes.directory += self.encoder.directory.len() as u64;
        self.bytes.docids += coded.docid_bytes;
        self.bytes.impacts += coded.impact_bytes;
        self.num_postings += u64::from(df);
        Ok(())
    }

    /// Backpatches the header and lexicon, flushes output, then returns the sink and byte counts.
    pub fn finish(self) -> Result<(S, ComponentBytes)> {
        self.finish_identified()
            .map(|(sink, bytes, _)| (sink, bytes))
    }

    /// As [`LsxWriter::finish`], also returning the file's [`Identity`] (what a clipping sidecar
    /// binds to), computed without reading the file back.
    pub fn finish_identified(mut self) -> Result<(S, ComponentBytes, Identity)> {
        ensure!(
            self.lexicon.len() as u64 == self.bytes.lexicon,
            "missing LSX lists"
        );
        let mut header = Vec::with_capacity(HEADER_BYTES as usize);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&VERSION.to_le_bytes());
        let mut flags = 0;
        if self.layout.packing == Packing::Adaptive {
            flags |= FLAG_ADAPTIVE;
        }
        if self.layout.per_term_scope {
            flags |= FLAG_LOCAL;
        }
        header.extend_from_slice(&flags.to_le_bytes());
        header.extend_from_slice(&self.layout.block.to_le_bytes());
        header.extend_from_slice(&[self.layout.bits, 0]);
        header.extend_from_slice(&self.layout.num_docs.to_le_bytes());
        header.extend_from_slice(&self.layout.num_terms.to_le_bytes());
        header.extend_from_slice(&self.num_postings.to_le_bytes());
        header.extend_from_slice(&((self.rows.len() - 1) as u32).to_le_bytes());
        for offset in [
            self.sections.map,
            self.sections.codebooks,
            self.sections.postings,
        ] {
            header.extend_from_slice(&(offset as u64).to_le_bytes());
        }
        header.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(header.len() as u64, HEADER_BYTES);
        self.sink.seek(0)?;
        self.sink.write(&header)?;
        self.sink.write(&self.lexicon)?;
        self.sink.flush()?;
        self.bytes.finish();
        header.extend_from_slice(&self.lexicon);
        let identity = Identity {
            len: self.bytes.file_len(),
            header_lexicon_hash: hash_bytes(&header),
        };
        Ok((self.sink, self.bytes, identity))
    }
}
