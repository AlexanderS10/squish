//! Query execution over a compressed `.lsx` index (Phase 3 spec §4–5, §8).
//!
//! * [`LsxCursor`] adapts `index::lsx::ListCursor` to [`PostingCursor`] (positioned on its first
//!   posting; exhaustive scans decode whole code blocks).
//! * [`Searcher`] is the reusable per-thread state: a cursor pool, the query [`Plan`] (flat LUT
//!   storage) and the TAAT scratch, so the steady state allocates nothing per query except the
//!   result list.
//! * [`plan_query`] builds the fixed-point plan: per query term, its list, codebook points and
//!   bound `max_value`; the scale comes from the **original** term bounds only (`crate::fixed`).
//! * [`search_all`] runs a query set in parallel (quality / equivalence runs); [`Searcher::run`]
//!   is the single-query entry point the single-thread benchmark times.

use crate::fixed::{BoundItem, choose_scale, push_lut};
use crate::lsx_clip::{ClipOpts, ClipScratch, PlanInfo, plan_query_clipped};
use crate::lsx_search::{
    CodecCounters, END, Order, Plan, PostingCursor, QueryStats, TaatScratch, exhaustive, maxscore,
};
use crate::topk::IntScored;
use anyhow::{Context, Result, ensure};
use common::{DocId, QuerySet, TermId};
use index::lsx::{ListCursor, LsxIndex};
use rayon::prelude::*;
use std::time::Instant;

/// Query algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    /// Exhaustive TAAT (the oracle).
    Exhaustive,
    /// MaxScore DAAT with the given cursor order.
    MaxScore(Order),
}

/// A compressed-list cursor. It starts **unpositioned** (no block decoded) and is positioned on
/// its first posting by [`PostingCursor::position`], `next` or `next_geq`, so lists that a
/// primed MaxScore never probes cost nothing.
pub struct LsxCursor<'a, const COUNT: bool> {
    inner: ListCursor<'a, COUNT>,
    df: u64,
    started: bool,
    codes: Vec<u32>,
}

impl<'a, const COUNT: bool> LsxCursor<'a, COUNT> {
    /// Opens `list` (unpositioned).
    pub fn new(list: index::lsx::List<'a>) -> Self {
        Self {
            inner: ListCursor::new(list),
            df: list.df as u64,
            started: false,
            codes: Vec::new(),
        }
    }

    /// Re-targets this cursor (reusing its buffers), unpositioned.
    pub fn reset(&mut self, list: index::lsx::List<'a>) {
        self.inner.reset(list);
        self.df = list.df as u64;
        self.started = false;
    }
}

impl<const COUNT: bool> PostingCursor for LsxCursor<'_, COUNT> {
    #[inline]
    fn doc(&self) -> DocId {
        self.inner.current_doc()
    }
    #[inline]
    fn position(&mut self) -> DocId {
        if !self.started {
            self.started = true;
            self.inner.advance_block();
        }
        self.inner.current_doc()
    }
    #[inline]
    fn next(&mut self) -> DocId {
        // From an unpositioned cursor, ListCursor::next moves to the first posting; at the end
        // of the list it stays exhausted.
        self.started = true;
        self.inner.next()
    }
    #[inline]
    fn next_geq(&mut self, target: DocId) -> DocId {
        // ListCursor::next_geq from an unpositioned cursor searches from block 0.
        self.started = true;
        self.inner.next_geq(target)
    }
    #[inline]
    fn code(&mut self) -> u8 {
        self.inner.code().expect("code() on an exhausted cursor")
    }
    fn len(&self) -> u64 {
        self.df
    }
    fn codec_counters(&self) -> CodecCounters {
        let c = self.inner.counts();
        CodecCounters {
            docid_blocks: c.docid_blocks,
            postings_decoded: c.docids_decoded,
            code_blocks: c.code_blocks,
            code_lookups: c.single_codes,
        }
    }
    fn for_each_posting<F: FnMut(DocId, u8)>(&mut self, mut f: F) {
        // The loaded block may already be partly consumed (after next()/next_geq()): start at
        // the current posting, i.e. the first block docid >= current_doc (strictly ascending).
        self.position();
        let mut skip = {
            let cur = self.inner.current_doc();
            self.inner.block_docids().partition_point(|&d| d < cur)
        };
        while self.inner.current_doc() != END {
            self.inner.decode_codes(&mut self.codes);
            let docs = self.inner.block_docids();
            for (&d, &c) in docs[skip..].iter().zip(&self.codes[skip..]) {
                f(d, c as u8);
            }
            skip = 0;
            self.inner.advance_block();
        }
    }
}

/// Per-query output.
#[derive(Clone, Debug, Default)]
pub struct QueryOutput {
    /// Ranked results (exact integer scores).
    pub top: Vec<IntScored>,
    /// Work counters (algorithm counters only when run with `COUNT = true`).
    pub stats: QueryStats,
    /// Fixed-point scale exponent `s`.
    pub scale_exp: i32,
    /// LUT entries clamped from 0 to 1.
    pub lut_clamped: u32,
    /// Query terms outside the vocabulary or with empty lists (skipped).
    pub skipped_terms: u32,
    /// Query terms that were clipped (a clipped layout only).
    pub clipped_terms: u32,
    /// High-list postings (`Σ df` of the high cursors) the plan holds.
    pub high_postings: u64,
    /// Wall time of the query on its worker, in microseconds.
    pub micros: u64,
}

/// Code of the list maximum: the index of `max_value` (bit-exact) in the strictly increasing
/// codebook `points`.
pub(crate) fn max_code(points: &[f32], max_value: f32) -> Option<usize> {
    let i = points.partition_point(|p| p.total_cmp(&max_value).is_lt());
    (i < points.len() && points[i].to_bits() == max_value.to_bits()).then_some(i)
}

/// A query term that has a non-empty list: its weight, list, codebook and max code.
type Planned<'a> = (TermId, f32, index::lsx::List<'a>, &'a [f32], usize);

/// Reusable planner scratch (bound items and the resolved terms).
#[derive(Default)]
pub struct PlanScratch<'a> {
    items: Vec<BoundItem>,
    terms: Vec<Planned<'a>>,
}

/// Builds the fixed-point plan of one query into `plan` (cleared first; cursors come from and
/// return to `pool`; LUTs are appended in place). Terms outside the vocabulary or with empty
/// lists are skipped and counted. Returns `(scale exponent, clamped LUT entries, skipped terms)`.
pub fn plan_query<'a, const COUNT: bool>(
    index: &'a LsxIndex,
    terms: &[(TermId, f32)],
    plan: &mut Plan<LsxCursor<'a, COUNT>>,
    pool: &mut Vec<LsxCursor<'a, COUNT>>,
    scratch: &mut PlanScratch<'a>,
) -> Result<(i32, u32, u32)> {
    plan.clear_into(pool);
    scratch.items.clear();
    scratch.terms.clear();
    let mut skipped = 0u32;
    for &(t, w) in terms {
        match index.list(t) {
            Some(list) if list.df > 0 => {
                let points = index
                    .points(t)
                    .with_context(|| format!("no codebook for term {t}"))?;
                let mc = max_code(points, list.max_value).with_context(|| {
                    format!(
                        "term {t}: max_value {} is not a codebook point",
                        list.max_value
                    )
                })?;
                scratch.items.push(BoundItem {
                    w,
                    u: list.max_value,
                });
                scratch.terms.push((t, w, list, points, mc));
            }
            _ => skipped += 1,
        }
    }
    let s = choose_scale(&scratch.items)?;
    let mut clamped = 0u32;
    for &(t, w, list, points, mc) in &scratch.terms {
        let cursor = match pool.pop() {
            Some(mut c) => {
                c.reset(list);
                c
            }
            None => LsxCursor::new(list),
        };
        plan.add_orig_cost(list.df as u64);
        plan.push_built(cursor, t as u64, mc, |luts| {
            clamped += push_lut(w, points, mc, s, luts)?;
            Ok(())
        })?;
    }
    Ok((s, clamped, skipped))
}

/// Reusable per-thread query state.
pub struct Searcher<'a, const COUNT: bool> {
    index: &'a LsxIndex,
    plan: Plan<LsxCursor<'a, COUNT>>,
    pool: Vec<LsxCursor<'a, COUNT>>,
    plan_scratch: PlanScratch<'a>,
    clip: Option<ClipOpts<'a>>,
    clip_scratch: ClipScratch<'a>,
    scratch: Option<TaatScratch>,
}

impl<'a, const COUNT: bool> Searcher<'a, COUNT> {
    /// State for queries against `index`.
    pub fn new(index: &'a LsxIndex) -> Self {
        Self::with_clip(index, None)
    }

    /// State for queries against `index`, optionally over its clipped layout (the base plus a
    /// sidecar, with or without threshold priming).
    pub fn with_clip(index: &'a LsxIndex, clip: Option<ClipOpts<'a>>) -> Self {
        Self {
            index,
            plan: Plan::new(),
            pool: Vec::new(),
            plan_scratch: PlanScratch::default(),
            clip,
            clip_scratch: ClipScratch::default(),
            scratch: None,
        }
    }

    /// Runs one query (plan + search), timing the whole of it.
    pub fn run(&mut self, terms: &[(TermId, f32)], algo: Algo, k: usize) -> Result<QueryOutput> {
        if algo == Algo::Exhaustive && self.scratch.is_none() {
            // One-time 4 B × num_docs allocation, kept outside the timed region.
            self.scratch = Some(TaatScratch::new(self.index.layout().num_docs));
        }
        let t0 = Instant::now();
        let info = match self.clip {
            Some(c) => plan_query_clipped(
                self.index,
                c.hi,
                // Priming only prunes MaxScore; exhaustive search never reads it.
                (c.prime && matches!(algo, Algo::MaxScore(_)) && k > 0).then_some(k),
                terms,
                &mut self.plan,
                &mut self.pool,
                &mut self.clip_scratch,
            )?,
            None => {
                let (scale_exp, lut_clamped, skipped) = plan_query(
                    self.index,
                    terms,
                    &mut self.plan,
                    &mut self.pool,
                    &mut self.plan_scratch,
                )?;
                PlanInfo {
                    scale_exp,
                    lut_clamped,
                    skipped,
                    ..PlanInfo::default()
                }
            }
        };
        let mut stats = QueryStats::default();
        let top = match algo {
            Algo::Exhaustive => {
                let scratch = self.scratch.as_mut().expect("allocated above");
                exhaustive::<_, COUNT>(&mut self.plan, k, scratch, &mut stats)
            }
            Algo::MaxScore(order) => maxscore::<_, COUNT>(&mut self.plan, order, k, &mut stats),
        };
        Ok(QueryOutput {
            top,
            stats,
            scale_exp: info.scale_exp,
            lut_clamped: info.lut_clamped,
            skipped_terms: info.skipped,
            clipped_terms: info.clipped_terms,
            high_postings: info.high_postings,
            micros: t0.elapsed().as_micros() as u64,
        })
    }
}

/// Runs every query of `queries` in parallel (rayon's current pool), in query order, over the
/// plain base or, with `clip`, its clipped layout.
pub fn search_all<const COUNT: bool>(
    index: &LsxIndex,
    queries: &QuerySet,
    algo: Algo,
    k: usize,
    clip: Option<ClipOpts<'_>>,
) -> Result<Vec<QueryOutput>> {
    ensure!(index.layout().num_docs > 0, "index has no documents");
    queries
        .terms
        .par_iter()
        .map_init(
            || Searcher::<COUNT>::with_clip(index, clip),
            |s, terms| s.run(terms, algo, k),
        )
        .collect()
}

/// Touches one byte per 4 KiB page of `bytes` so the mapping is resident before timing (spec §8;
/// `madvise(WILLNEED)` is only advisory on macOS). Returns a checksum to defeat elision.
pub fn prefault(bytes: &[u8]) -> u64 {
    let mut sum = 0u64;
    for chunk in bytes.chunks(4096) {
        sum = sum.wrapping_add(std::hint::black_box(chunk[0]) as u64);
    }
    sum
}

/// First difference between a result list and an expected one (exact docs, order and integer
/// scores), comparing against the expected list's first `got.len()`-or-`k` entries: a run at
/// depth `k` must equal the first `k` entries of a deeper run (strict total order).
pub fn check_prefix(got: &[IntScored], expected: &[IntScored], k: usize) -> Option<String> {
    let want = &expected[..expected.len().min(k)];
    if got.len() != want.len() {
        return Some(format!("length {} vs expected {}", got.len(), want.len()));
    }
    got.iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .map(|i| format!("rank {}: got {:?}, expected {:?}", i + 1, got[i], want[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsx_search::VecCursor;
    use crate::lsx_search::{Plan, QueryStats, TaatScratch, exhaustive};
    use common::tmp::TempDir;
    use index::lsx::{FileSink, Layout, LsxWriter, Packing};

    fn xorshift(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    /// Compressed exhaustive and MaxScore (every order, k, block size and packing) equal the
    /// codec-free in-memory reference with the same fixed-point LUTs (spec §5, §9.7).
    #[test]
    fn compressed_search_equals_in_memory_reference() {
        let dir = TempDir::new("lsx-engine");
        let mut x = 0x0BAD_5EED_1234_0007u64;
        let (num_docs, v, bits) = (3000u32, 9u32, 4u8);
        let stride = 1usize << bits;
        // Term lists: strictly ascending docs, codes < 16; terms 1, 4, 7 get local codebooks.
        let mut lists: Vec<(Vec<u32>, Vec<u8>)> = Vec::new();
        for t in 0..v {
            let dens = if t == 5 { 0 } else { 1 + xorshift(&mut x) % 50 };
            let mut docs = Vec::new();
            let mut codes = Vec::new();
            for d in 0..num_docs {
                if xorshift(&mut x) % 100 < dens {
                    docs.push(d);
                    codes.push((xorshift(&mut x) % stride as u64) as u8);
                }
            }
            lists.push((docs, codes));
        }
        let local_terms = [1u32, 4, 7];
        let row = |seed: u64| -> Vec<f32> {
            let mut y = seed;
            let mut acc = 0.0f32;
            (0..stride)
                .map(|_| {
                    acc += 0.01 + (xorshift(&mut y) % 1000) as f32 / 211.0;
                    acc
                })
                .collect()
        };
        let mut rows = vec![row(1)];
        for &t in &local_terms {
            rows.push(row(100 + t as u64));
        }
        let mut bitmap = vec![0u8; (v as usize).div_ceil(8)];
        for &t in &local_terms {
            bitmap[t as usize / 8] |= 1 << (t % 8);
        }
        let book = |t: u32| -> &Vec<f32> {
            match local_terms.iter().position(|&l| l == t) {
                Some(i) => &rows[1 + i],
                None => &rows[0],
            }
        };
        for (block, packing) in [
            (64u16, Packing::Fixed),
            (128, Packing::Adaptive),
            (256, Packing::Fixed),
        ] {
            let path = dir.path().join(format!("i{block}.lsx"));
            let layout = Layout {
                num_docs,
                num_terms: v,
                block,
                bits,
                packing,
                per_term_scope: true,
            };
            let mut w = LsxWriter::new(
                FileSink::create(&path).unwrap(),
                layout,
                rows.clone(),
                bitmap.clone(),
                0,
            )
            .unwrap();
            for (docs, codes) in &lists {
                w.write_term(docs, codes).unwrap();
            }
            w.finish().unwrap();
            let index = LsxIndex::open(&path).unwrap();
            let mut searcher = Searcher::<true>::new(&index);
            let mut quiet = Searcher::<false>::new(&index);
            let mut scratch = TaatScratch::new(num_docs);
            for _ in 0..80 {
                let n = (xorshift(&mut x) % (v as u64 + 2)) as usize;
                let mut terms: Vec<(TermId, f32)> = (0..n)
                    .map(|_| {
                        let t = (xorshift(&mut x) % (v as u64 + 1)) as u32; // may be OOV (= v)
                        (t, 0.05 + (xorshift(&mut x) % 500) as f32 / 97.0)
                    })
                    .collect();
                terms.sort_by_key(|t| t.0);
                terms.dedup_by_key(|t| t.0);
                // Reference plan over in-memory lists.
                let present: Vec<(u32, f32)> = terms
                    .iter()
                    .copied()
                    .filter(|&(t, _)| t < v && !lists[t as usize].0.is_empty())
                    .collect();
                let items: Vec<BoundItem> = present
                    .iter()
                    .map(|&(t, w)| {
                        let m = *lists[t as usize].1.iter().max().unwrap();
                        BoundItem {
                            w,
                            u: book(t)[m as usize],
                        }
                    })
                    .collect();
                let s = choose_scale(&items).unwrap();
                let mut reference = Plan::new();
                for &(t, w) in &present {
                    let (docs, codes) = &lists[t as usize];
                    let m = *codes.iter().max().unwrap() as usize;
                    let mut lut = Vec::new();
                    push_lut(w, book(t), m, s, &mut lut).unwrap();
                    reference
                        .push(VecCursor::new(docs, codes), &lut, lut[m], t as u64)
                        .unwrap();
                }
                for k in [0usize, 1, 10, 1000] {
                    let mut r = Plan::new();
                    std::mem::swap(&mut r, &mut reference);
                    let want =
                        exhaustive::<_, false>(&mut r, k, &mut scratch, &mut QueryStats::default());
                    // Rebuild the reference plan for the next k (cursors were consumed).
                    for &(t, w) in &present {
                        let (docs, codes) = &lists[t as usize];
                        let m = *codes.iter().max().unwrap() as usize;
                        let mut lut = Vec::new();
                        push_lut(w, book(t), m, s, &mut lut).unwrap();
                        reference
                            .push(VecCursor::new(docs, codes), &lut, lut[m], t as u64)
                            .unwrap();
                    }
                    // Independent dense oracle (no Plan, no cursor): scores straight from the
                    // lists with the same fixed-point LUT entries.
                    let mut dense = vec![0u64; num_docs as usize];
                    for &(t, w) in &present {
                        let (docs, codes) = &lists[t as usize];
                        for (&d, &c) in docs.iter().zip(codes) {
                            let v = crate::fixed::scaled(w, book(t)[c as usize], s).unwrap();
                            dense[d as usize] += v.max(1);
                        }
                    }
                    let mut oracle: Vec<IntScored> = dense
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| **v > 0)
                        .map(|(d, &v)| IntScored {
                            doc: d as u32,
                            score: u32::try_from(v).unwrap(),
                        })
                        .collect();
                    oracle.sort_by(crate::topk::rank_cmp_u32);
                    oracle.truncate(k);
                    assert_eq!(want, oracle, "reference vs dense oracle k={k}");
                    let got = searcher.run(&terms, Algo::Exhaustive, k).unwrap();
                    assert_eq!(got.top, want, "exhaustive block={block} k={k} q={terms:?}");
                    assert_eq!(
                        got.scale_exp,
                        if items.is_empty() {
                            crate::fixed::MAX_EXP
                        } else {
                            s
                        }
                    );
                    for order in [Order::Ub, Order::Df, Order::UbDf] {
                        let a = searcher.run(&terms, Algo::MaxScore(order), k).unwrap();
                        let b = quiet.run(&terms, Algo::MaxScore(order), k).unwrap();
                        assert_eq!(a.top, want, "maxscore {order:?} block={block} k={k}");
                        assert_eq!(b.top, want);
                        assert_eq!(b.stats.codec, CodecCounters::default());
                    }
                }
            }
        }
    }

    /// `for_each_posting` after a seek into a (partial, adaptive) block emits exactly the
    /// remaining postings and exhausts the cursor.
    #[test]
    fn for_each_posting_resumes_at_the_current_posting() {
        let dir = TempDir::new("lsx-resume");
        let docs: Vec<u32> = (0..300).map(|i| 3 * i + 1).collect();
        let codes: Vec<u8> = (0..300).map(|i| (i % 5) as u8).collect();
        for (block, packing) in [(128u16, Packing::Adaptive), (64, Packing::Fixed)] {
            let path = dir.path().join(format!("r{block}.lsx"));
            let layout = Layout {
                num_docs: 1000,
                num_terms: 1,
                block,
                bits: 3,
                packing,
                per_term_scope: false,
            };
            let rows = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0]];
            let mut w =
                LsxWriter::new(FileSink::create(&path).unwrap(), layout, rows, vec![], 0).unwrap();
            w.write_term(&docs, &codes).unwrap();
            w.finish().unwrap();
            let index = LsxIndex::open(&path).unwrap();
            for target in [0u32, 4, 5, 130, 383, 385, 700, 897, 898, 2000] {
                let mut c = LsxCursor::<false>::new(index.list(0).unwrap());
                c.next();
                c.next_geq(target);
                let start = docs.partition_point(|&d| d < target.max(docs[0]));
                let mut got = Vec::new();
                c.for_each_posting(|d, code| got.push((d, code)));
                let want: Vec<(u32, u8)> = docs[start..]
                    .iter()
                    .copied()
                    .zip(codes[start..].iter().copied())
                    .collect();
                assert_eq!(got, want, "block={block} target={target}");
                assert_eq!(c.doc(), END);
            }
        }
    }

    /// 700-term vocabulary with local codebooks on both sides of the 512-term rank sample:
    /// a query over every term gives identical exhaustive and MaxScore results, and the LUT
    /// of each term is built from its own codebook row.
    #[test]
    fn many_terms_across_the_cb_map_rank_boundary() {
        let dir = TempDir::new("lsx-700");
        let mut x = 0x0DDB_A117_0000_0001u64;
        let (num_docs, v, bits) = (800u32, 700u32, 3u8);
        let stride = 1usize << bits;
        let mut lists: Vec<(Vec<u32>, Vec<u8>)> = Vec::new();
        for _ in 0..v {
            let mut docs = Vec::new();
            let mut codes = Vec::new();
            for d in 0..num_docs {
                if xorshift(&mut x) % 100 < 3 {
                    docs.push(d);
                    codes.push((xorshift(&mut x) % stride as u64) as u8);
                }
            }
            lists.push((docs, codes));
        }
        let locals = [3u32, 511, 512, 513, 600, 699];
        let mut bitmap = vec![0u8; (v as usize).div_ceil(8)];
        let mut rows = vec![(1..=stride).map(|i| i as f32).collect::<Vec<f32>>()];
        for &t in &locals {
            bitmap[t as usize / 8] |= 1 << (t % 8);
            rows.push(
                (1..=stride)
                    .map(|i| (i as f32) * (2.0 + t as f32))
                    .collect(),
            );
        }
        let path = dir.path().join("v700.lsx");
        let layout = Layout {
            num_docs,
            num_terms: v,
            block: 128,
            bits,
            packing: Packing::Fixed,
            per_term_scope: true,
        };
        let mut w = LsxWriter::new(
            FileSink::create(&path).unwrap(),
            layout,
            rows.clone(),
            bitmap,
            0,
        )
        .unwrap();
        for (docs, codes) in &lists {
            w.write_term(docs, codes).unwrap();
        }
        w.finish().unwrap();
        let index = LsxIndex::open(&path).unwrap();
        for (i, &t) in locals.iter().enumerate() {
            assert_eq!(
                index.points(t).unwrap(),
                &rows[1 + i][..],
                "row of term {t}"
            );
        }
        assert_eq!(index.points(514).unwrap(), &rows[0][..]);
        let terms: Vec<(TermId, f32)> = (0..v).map(|t| (t, 0.5 + (t % 3) as f32)).collect();
        let mut s = Searcher::<true>::new(&index);
        for k in [1usize, 10, 1000] {
            let want = s.run(&terms, Algo::Exhaustive, k).unwrap();
            for order in [Order::Ub, Order::Df, Order::UbDf] {
                let got = s.run(&terms, Algo::MaxScore(order), k).unwrap();
                assert_eq!(got.top, want.top, "{order:?} k={k}");
                assert_eq!(got.stats.candidates, got.stats.rejected + got.stats.offered);
            }
        }
    }

    #[test]
    fn max_code_is_bit_exact() {
        let p = [0.5f32, 1.0, 2.0];
        assert_eq!(max_code(&p, 1.0), Some(1));
        assert_eq!(max_code(&p, 2.0), Some(2));
        assert_eq!(max_code(&p, 1.5), None);
        assert_eq!(max_code(&p, 3.0), None);
    }

    #[test]
    fn check_prefix_reports_differences() {
        let a = [
            IntScored { doc: 1, score: 5 },
            IntScored { doc: 2, score: 4 },
        ];
        assert_eq!(check_prefix(&a[..1], &a, 1), None);
        assert!(check_prefix(&a[..1], &a, 2).is_some());
        let b = [
            IntScored { doc: 1, score: 5 },
            IntScored { doc: 3, score: 4 },
        ];
        assert!(check_prefix(&b, &a, 2).unwrap().contains("rank 2"));
    }
}
