//! Reusable cold cursor state. Code sections are accessed only on demand.

use super::List;
use crate::bitpack;

/// Per-list work counters, populated only when `COUNT` is true.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CursorCounts {
    /// Calls to the forward seek operation.
    pub next_geq_calls: u64,
    /// Docid blocks decoded.
    pub docid_blocks: u64,
    /// Postings in decoded docid blocks.
    pub docids_decoded: u64,
    /// Individual code lookups.
    pub single_codes: u64,
    /// Calls to whole-block code decoding.
    pub code_blocks: u64,
}

/// Cold state for one list, positioned before its first posting on construction.
pub struct ListCursor<'a, const COUNT: bool = false> {
    list: List<'a>,
    block: Option<usize>,
    docs: Vec<u32>,
    len: usize,
    codes: &'a [u8],
    code_width: u32,
    pos: usize,
    counts: CursorCounts,
}

impl<'a, const COUNT: bool> ListCursor<'a, COUNT> {
    /// Initializes an unpositioned cursor. Its docid buffer is allocated on first use.
    pub fn new(list: List<'a>) -> Self {
        Self {
            list,
            block: None,
            docs: Vec::new(),
            len: 0,
            codes: &[],
            code_width: 0,
            pos: 0,
            counts: CursorCounts::default(),
        }
    }

    /// Resets the position and counters for another list, reusing the docid buffer.
    pub fn reset(&mut self, list: List<'a>) {
        self.list = list;
        self.block = None;
        self.len = 0;
        self.codes = &[];
        self.code_width = 0;
        self.pos = 0;
        self.counts = CursorCounts::default();
    }

    /// Current docid, or `u32::MAX` before the first posting and after exhaustion.
    #[inline]
    pub fn current_doc(&self) -> u32 {
        self.block_docids()
            .get(self.pos)
            .copied()
            .unwrap_or(u32::MAX)
    }

    /// Counter snapshot. All fields stay zero with `COUNT = false`.
    pub fn counts(&self) -> CursorCounts {
        self.counts
    }

    /// Gets the current posting's code without decoding the rest of the block.
    #[inline]
    pub fn code(&mut self) -> Option<u8> {
        if self.pos >= self.len {
            return None;
        }
        if COUNT {
            self.counts.single_codes += 1;
        }
        Some(bitpack::get_u8(self.codes, self.pos, self.code_width))
    }

    /// Docids of the entire loaded block, empty when unpositioned or exhausted.
    pub fn block_docids(&self) -> &[u32] {
        &self.docs[..self.len]
    }

    /// Decodes the entire loaded block's codes into reused storage.
    pub fn decode_codes(&mut self, out: &mut Vec<u32>) {
        out.resize(self.len, 0);
        if self.len != 0 {
            bitpack::unpack_width(self.codes, self.code_width, out);
            if COUNT {
                self.counts.code_blocks += 1;
            }
        }
    }

    /// Advances a posting and returns its docid, or `u32::MAX` at exhaustion.
    #[inline]
    #[allow(
        clippy::should_implement_trait,
        reason = "seekable cursor uses a docid sentinel"
    )]
    pub fn next(&mut self) -> u32 {
        if self.pos + 1 < self.len {
            self.pos += 1;
            self.docs[self.pos]
        } else {
            self.advance_block()
        }
    }

    /// Positions on the first posting of the next block, or returns `u32::MAX` at exhaustion.
    pub fn advance_block(&mut self) -> u32 {
        let next = self.block.map_or(0, |i| i + 1);
        self.load_block(next);
        self.current_doc()
    }

    /// Forward-only seek to the first docid at least `target`. Returns the current docid for
    /// targets at or below it, and `u32::MAX` once exhausted.
    pub fn next_geq(&mut self, target: u32) -> u32 {
        if COUNT {
            self.counts.next_geq_calls += 1;
        }
        if self.block == Some(self.list.num_blocks()) {
            return u32::MAX;
        }
        let docs = self.block_docids();
        if let Some(&last) = docs.last()
            && target <= last
        {
            self.pos += docs[self.pos..]
                .iter()
                .position(|&doc| doc >= target)
                .expect("target is at most the last docid");
            return self.current_doc();
        }
        let start = self.block.map_or(0, |i| i + 1);
        let block = self.find_block(start, target);
        self.load_block(block);
        self.pos = self.block_docids().partition_point(|&doc| doc < target);
        self.current_doc()
    }

    fn find_block(&self, start: usize, target: u32) -> usize {
        let end = self.list.num_blocks();
        let mut lo = start.min(end);
        let mut step = 1;
        let mut hi = end;
        while lo < hi {
            let probe = (start + step - 1).min(end - 1);
            if self.list.last_docid(probe) >= target {
                hi = probe;
                break;
            }
            lo = probe + 1;
            step *= 2;
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.list.last_docid(mid) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn load_block(&mut self, block: usize) {
        let end = self.list.num_blocks();
        self.block = Some(block.min(end));
        self.pos = 0;
        if block >= end {
            self.len = 0;
            self.codes = &[];
            return;
        }
        let entry = self.list.entry(block);
        let n = self.list.len_at(block);
        let (docs, codes) = self.list.sections(n, entry);
        if self.docs.len() < n {
            self.docs.resize(n, 0);
        }
        self.len = n;
        bitpack::unpack_gaps_width(docs, entry.wd, self.list.base(block), &mut self.docs[..n]);
        self.codes = codes;
        self.code_width = entry.wc;
        if COUNT {
            self.counts.docid_blocks += 1;
            self.counts.docids_decoded += n as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsx::{FileSink, Layout, LsxIndex, LsxWriter, Packing};
    use common::tmp::TempDir;

    #[test]
    fn seekers_match_the_forward_only_naive_scan() {
        let dir = TempDir::new("lsx-seek");
        let mut rng = 0x1234_5678u32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng
        };
        for (block, packing) in [
            (64, Packing::Fixed),
            (128, Packing::Adaptive),
            (256, Packing::Fixed),
        ] {
            let list: Vec<_> = (0..5000)
                .scan(5, |prev, _| {
                    *prev += 1 + next() % 250;
                    Some(*prev)
                })
                .collect();
            let codes: Vec<_> = list.iter().map(|_| (next() % 7) as u8).collect();
            let path = dir.path().join(block.to_string());
            let layout = Layout {
                num_docs: 1_500_000,
                num_terms: 2,
                block,
                bits: 3,
                packing,
                per_term_scope: false,
            };
            let rows = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0]];
            let mut writer =
                LsxWriter::new(FileSink::create(&path).unwrap(), layout, rows, vec![], 0).unwrap();
            writer.write_term(&list, &codes).unwrap();
            writer.write_term(&[], &[]).unwrap();
            writer.finish().unwrap();
            let index = LsxIndex::open(&path).unwrap();
            let mut cur = ListCursor::<true>::new(index.list(0).unwrap());
            let mut quiet = ListCursor::<false>::new(index.list(0).unwrap());
            let mut expected = 0;
            let boundary = block as usize;
            let targets = [
                0,
                list[0] - 1,
                list[boundary - 1],
                list[boundary - 1] + 1,
                list[boundary],
                list[boundary],
                list[boundary] - 10,
                list[boundary + 1] + 1,
            ]
            .into_iter()
            .chain((0..180).flat_map(|i| {
                let j = boundary + 2 + i * 23 + (next() % 80) as usize;
                [list[j].saturating_sub(1), list[j], list[j - 20]]
            }))
            .chain([list[4999], list[4999] + 1, 0, u32::MAX]);
            for target in targets {
                while expected < list.len() && list[expected] < target {
                    expected += 1;
                }
                let wanted = list.get(expected).copied().unwrap_or(u32::MAX);
                assert_eq!(
                    cur.next_geq(target),
                    wanted,
                    "target {target} at position {expected}"
                );
                assert_eq!(quiet.next_geq(target), wanted);
                assert_eq!(cur.code(), codes.get(expected).copied());
                assert_eq!(quiet.code(), codes.get(expected).copied());
            }
            assert!(cur.counts().docid_blocks < list.len().div_ceil(block as usize) as u64);
            assert!(cur.counts().single_codes > 0);
            assert_eq!(quiet.counts(), CursorCounts::default());
            cur.reset(index.list(0).unwrap());
            for (&doc, &code) in list.iter().zip(&codes) {
                assert_eq!(cur.next(), doc);
                assert_eq!(cur.code(), Some(code));
            }
            let tail = list.len() % boundary;
            assert_eq!(cur.block_docids(), &list[list.len() - tail..]);
            let mut decoded = Vec::new();
            cur.decode_codes(&mut decoded);
            assert!(
                decoded
                    .into_iter()
                    .eq(codes[codes.len() - tail..].iter().copied().map(u32::from))
            );
            assert_eq!(cur.next(), u32::MAX);
            assert!(cur.block_docids().is_empty());
            assert_eq!(cur.next_geq(0), u32::MAX);
            assert_eq!(cur.counts().docids_decoded, list.len() as u64);
            assert_eq!(
                cur.counts().docid_blocks,
                list.len().div_ceil(block as usize) as u64
            );
            cur.reset(index.list(1).unwrap());
            assert_eq!(cur.next_geq(0), u32::MAX);
            assert_eq!(cur.next(), u32::MAX);
        }
    }
}
