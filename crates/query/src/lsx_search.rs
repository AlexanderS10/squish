//! Fixed-point exhaustive search and MaxScore over posting cursors (Phase 3 spec §5).
//!
//! Both algorithms run over a [`Plan`]: a set of physical cursors (one per query term, or a low
//! and a high cursor per clipped term), each with a flat-LUT slice of `u32` contributions indexed
//! by code and an upper bound `ub` (the LUT maximum). Because every contribution is an integer and
//! the bounds' sum fits a `u32` (`crate::fixed`), a document's score is the same integer in every
//! traversal, so MaxScore's top-k is **identical** to exhaustive search's (docs, order, scores).
//!
//! The cursor abstraction ([`PostingCursor`]) is implemented by the compressed `.lsx` list cursor
//! and by the in-memory [`VecCursor`] used as the codec-free reference.

use crate::topk::{IntScored, TopKU32};
use anyhow::{Result, ensure};
use common::DocId;
use std::cmp::Ordering;

/// Sentinel document id of an exhausted cursor.
pub const END: DocId = DocId::MAX;

/// A forward-only cursor over one posting list (docids strictly ascending, one code each).
pub trait PostingCursor {
    /// Positions a fresh cursor on its first posting (no-op if already positioned) and returns
    /// the current document. A fresh cursor may be **unpositioned** (lazy: no block decoded
    /// yet); `doc()` and `code()` are only meaningful after `position`, `next` or `next_geq`.
    fn position(&mut self) -> DocId {
        self.doc()
    }
    /// Current document, or [`END`] once exhausted (see [`PostingCursor::position`]).
    fn doc(&self) -> DocId;
    /// Advances by one posting (no-op once exhausted); returns the new current document.
    fn next(&mut self) -> DocId;
    /// Advances to the first posting with docid `>= target` and returns it. Forward-only: a
    /// target at or below the current document leaves the cursor where it is.
    fn next_geq(&mut self, target: DocId) -> DocId;
    /// Code of the current posting. Only called while `doc() != END`.
    fn code(&mut self) -> u8;
    /// List length (`df`).
    fn len(&self) -> u64;
    /// `true` iff the list is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Codec-level counters (blocks decoded, ...), merged into [`QueryStats`]. Zero by default.
    fn codec_counters(&self) -> CodecCounters {
        CodecCounters::default()
    }
    /// Calls `f(doc, code)` for every remaining posting and exhausts the cursor (exhaustive
    /// TAAT). Implementations may decode whole blocks at once.
    fn for_each_posting<F: FnMut(DocId, u8)>(&mut self, mut f: F)
    where
        Self: Sized,
    {
        self.position();
        while self.doc() != END {
            let d = self.doc();
            let c = self.code();
            f(d, c);
            let _ = self.next();
        }
    }
}

/// Codec-level work of one cursor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodecCounters {
    /// DocID blocks decoded.
    pub docid_blocks: u64,
    /// Postings in decoded docID blocks.
    pub postings_decoded: u64,
    /// Whole code blocks decoded.
    pub code_blocks: u64,
    /// Single-code (O(1)) lookups.
    pub code_lookups: u64,
}

impl CodecCounters {
    fn add(&mut self, o: &CodecCounters) {
        self.docid_blocks += o.docid_blocks;
        self.postings_decoded += o.postings_decoded;
        self.code_blocks += o.code_blocks;
        self.code_lookups += o.code_lookups;
    }
}

/// MaxScore cursor order (spec §5); all orders are exact, only the work differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// `(ub asc, df desc, tiebreak asc)`: the classic order.
    Ub,
    /// `(df desc, ub asc, tiebreak asc)`: decreasing list length (clipping paper).
    Df,
    /// `ub/df` ascending (exact `u128` cross-multiplication), then `tiebreak`.
    UbDf,
}

impl std::str::FromStr for Order {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "ub" => Order::Ub,
            "df" => Order::Df,
            "ubdf" => Order::UbDf,
            _ => anyhow::bail!("unknown order {s:?} (ub|df|ubdf)"),
        })
    }
}

/// Per-query work counters (spec §5). Algorithm counters are collected only when the search
/// runs with `COUNT = true`; `cursors`, `analytical_cost` and `orig_cost` are always set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryStats {
    /// Physical cursors in the plan (after dropping `ub == 0` cursors).
    pub cursors: u32,
    /// Cursors dropped because their bound is 0.
    pub dropped_zero_ub: u32,
    /// `Σ df` over physical cursors.
    pub analytical_cost: u64,
    /// `Σ df` over the original query terms (set by the planner; equals `analytical_cost` for
    /// unclipped plans).
    pub orig_cost: u64,
    /// Postings consumed from essential lists (MaxScore) or all lists (exhaustive).
    pub ess_postings: u64,
    /// `next_geq` calls on non-essential lists.
    pub next_geq_calls: u64,
    /// Candidate documents (distinct docs drawn from the essential lists).
    pub candidates: u64,
    /// Candidates rejected by a partial bound before being fully scored.
    pub rejected: u64,
    /// Candidates offered to the collector.
    pub offered: u64,
    /// Non-essential cursors at the end of the query.
    pub final_ne: u32,
    /// Codec counters summed over cursors.
    pub codec: CodecCounters,
}

/// One query's scoring plan, plus the per-query scratch MaxScore and TAAT reuse (no allocation
/// in the steady state except the returned result list).
///
/// Cursor `j` scores a posting with code `c` as `luts[lut_off[j] + c]`; its bound `ub[j]` is
/// `>=` every LUT entry of the cursor, and `Σ ub <= u32::MAX`, so no document score can overflow.
/// Both invariants are **checked** when a cursor is added ([`Plan::push`], [`Plan::push_built`]);
/// the fields are crate-private so they cannot be bypassed. `tiebreak[j]` makes orders
/// deterministic (e.g. `2·term + part`).
pub struct Plan<C> {
    pub(crate) cursors: Vec<C>,
    pub(crate) lut_off: Vec<usize>,
    pub(crate) luts: Vec<u32>,
    pub(crate) ub: Vec<u32>,
    pub(crate) tiebreak: Vec<u64>,
    /// `Σ ub` (checked `<= u32::MAX`).
    ub_total: u64,
    /// Priming bound (spec §5; 0 = no priming), set through [`Plan::set_thr0`].
    pub(crate) thr0: u32,
    /// `Σ df` of the original query terms (for [`QueryStats::orig_cost`]).
    pub(crate) orig_cost: u64,
    /// Cursors dropped by `drop_useless`, returned to the caller's pool on the next clear.
    recycled: Vec<C>,
    /// Zero-bound cursors a planner never built (setting A high lists with `ub == 0`); added to
    /// `QueryStats::dropped_zero_ub` so the counter equals what `drop_useless` would have counted.
    skipped_zero_ub: u32,
    // Reused scratch.
    idx: Vec<usize>,
    prefix: Vec<u64>,
    docs: Vec<DocId>,
    lazy: Vec<bool>,
    top: TopKU32,
}

impl<C: PostingCursor> Plan<C> {
    /// An empty plan.
    pub fn new() -> Self {
        Self {
            cursors: Vec::new(),
            lut_off: Vec::new(),
            luts: Vec::new(),
            ub: Vec::new(),
            tiebreak: Vec::new(),
            ub_total: 0,
            thr0: 0,
            orig_cost: 0,
            recycled: Vec::new(),
            skipped_zero_ub: 0,
            idx: Vec::new(),
            prefix: Vec::new(),
            docs: Vec::new(),
            lazy: Vec::new(),
            top: TopKU32::new(0),
        }
    }

    /// Empties the plan, keeping its allocations; the cursors are moved into `pool` for reuse.
    pub fn clear_into(&mut self, pool: &mut Vec<C>) {
        pool.append(&mut self.cursors);
        pool.append(&mut self.recycled);
        self.lut_off.clear();
        self.luts.clear();
        self.ub.clear();
        self.tiebreak.clear();
        self.ub_total = 0;
        self.thr0 = 0;
        self.orig_cost = 0;
        self.skipped_zero_ub = 0;
    }

    /// Records one cursor with a zero bound that the planner chose not to build at all.
    pub(crate) fn note_skipped_zero_ub(&mut self) {
        self.skipped_zero_ub += 1;
    }

    /// Adds a cursor whose LUT is `lut` and bound `ub`. Errors (leaving the plan unchanged) if a
    /// LUT entry exceeds `ub` or the bounds' sum would exceed `u32::MAX`.
    pub fn push(&mut self, cursor: C, lut: &[u32], ub: u32, tiebreak: u64) -> Result<()> {
        ensure!(
            lut.iter().all(|&v| v <= ub),
            "LUT entry above the cursor bound {ub}"
        );
        let total = self.ub_total + ub as u64;
        ensure!(
            total <= u32::MAX as u64,
            "sum of cursor bounds {total} exceeds u32::MAX"
        );
        self.lut_off.push(self.luts.len());
        self.luts.extend_from_slice(lut);
        self.finish_push(cursor, ub, tiebreak, total);
        Ok(())
    }

    /// Adds a cursor whose LUT `build` appends in place to the flat storage (no temporary);
    /// the bound is the appended entry at `ub_code`. Same checks as [`Plan::push`]; on error
    /// the appended entries are removed.
    pub fn push_built(
        &mut self,
        cursor: C,
        tiebreak: u64,
        ub_code: usize,
        build: impl FnOnce(&mut Vec<u32>) -> Result<()>,
    ) -> Result<()> {
        let off = self.luts.len();
        let res = build(&mut self.luts).and_then(|()| {
            let lut = &self.luts[off..];
            let ub = *lut
                .get(ub_code)
                .ok_or_else(|| anyhow::anyhow!("bound code {ub_code} outside the LUT"))?;
            ensure!(
                lut.iter().all(|&v| v <= ub),
                "LUT entry above the cursor bound {ub}"
            );
            let total = self.ub_total + ub as u64;
            ensure!(
                total <= u32::MAX as u64,
                "sum of cursor bounds {total} exceeds u32::MAX"
            );
            Ok((ub, total))
        });
        match res {
            Ok((ub, total)) => {
                self.lut_off.push(off);
                self.finish_push(cursor, ub, tiebreak, total);
                Ok(())
            }
            Err(e) => {
                self.luts.truncate(off);
                Err(e)
            }
        }
    }

    fn finish_push(&mut self, cursor: C, ub: u32, tiebreak: u64, total: u64) {
        self.cursors.push(cursor);
        self.ub.push(ub);
        self.tiebreak.push(tiebreak);
        self.ub_total = total;
    }

    /// Sets the priming bound. The caller guarantees that at least `k` documents score `>=` it
    /// (spec §5, priming); it must not exceed the bounds' sum.
    pub fn set_thr0(&mut self, thr0: u32) -> Result<()> {
        ensure!(
            thr0 as u64 <= self.ub_total,
            "priming bound {thr0} above the sum of bounds {}",
            self.ub_total
        );
        self.thr0 = thr0;
        Ok(())
    }

    /// Adds `df` to the original-terms cost (for [`QueryStats::orig_cost`]).
    pub fn add_orig_cost(&mut self, df: u64) {
        self.orig_cost += df;
    }

    /// Number of cursors.
    pub fn len(&self) -> usize {
        self.cursors.len()
    }

    /// `true` iff the plan has no cursors.
    pub fn is_empty(&self) -> bool {
        self.cursors.is_empty()
    }

    /// Drops cursors that can never contribute (`ub == 0` or an empty list), in place,
    /// counting them. Their bounds are 0, so `ub_total` is unchanged.
    fn drop_useless(&mut self, st: &mut QueryStats) {
        let n = self.len();
        let mut w = 0;
        for r in 0..n {
            if self.ub[r] > 0 && !self.cursors[r].is_empty() {
                if w != r {
                    self.cursors.swap(w, r);
                    self.lut_off.swap(w, r);
                    self.ub.swap(w, r);
                    self.tiebreak.swap(w, r);
                }
                w += 1;
            }
        }
        st.dropped_zero_ub = (n - w) as u32 + self.skipped_zero_ub;
        // Keep the dropped cursors (and their buffers) for reuse instead of freeing them.
        self.recycled.extend(self.cursors.drain(w..));
        self.lut_off.truncate(w);
        self.ub.truncate(w);
        self.tiebreak.truncate(w);
    }

    /// Reorders the cursors by `order`, in place (sorted index permutation applied by cycle
    /// following; no allocation once the scratch has grown).
    fn sort(&mut self, order: Order) {
        let n = self.len();
        let mut idx = std::mem::take(&mut self.idx);
        idx.clear();
        idx.extend(0..n);
        {
            let (ub, tb, cur) = (&self.ub, &self.tiebreak, &self.cursors);
            idx.sort_unstable_by(|&a, &b| {
                let (da, db) = (cur[a].len(), cur[b].len());
                let primary = match order {
                    Order::Ub => ub[a].cmp(&ub[b]).then_with(|| db.cmp(&da)),
                    Order::Df => db.cmp(&da).then_with(|| ub[a].cmp(&ub[b])),
                    Order::UbDf => (ub[a] as u128 * db as u128).cmp(&(ub[b] as u128 * da as u128)),
                };
                primary
                    .then_with(|| tb[a].cmp(&tb[b]))
                    .then_with(|| a.cmp(&b))
            });
        }
        // new[j] = old[idx[j]]: follow each cycle, swapping along it.
        for i in 0..n {
            if idx[i] == i {
                continue;
            }
            let mut j = i;
            loop {
                let k = idx[j];
                idx[j] = j;
                if k == i {
                    break;
                }
                self.cursors.swap(j, k);
                self.lut_off.swap(j, k);
                self.ub.swap(j, k);
                self.tiebreak.swap(j, k);
                j = k;
            }
        }
        self.idx = idx;
    }

    fn base_stats(&self, st: &mut QueryStats) {
        st.cursors = self.len() as u32;
        st.analytical_cost = self.cursors.iter().map(|c| c.len()).sum();
        st.orig_cost = if self.orig_cost == 0 {
            st.analytical_cost
        } else {
            self.orig_cost
        };
    }

    fn collect_codec(&self, st: &mut QueryStats) {
        for c in &self.cursors {
            st.codec.add(&c.codec_counters());
        }
    }
}

impl<C: PostingCursor> Default for Plan<C> {
    fn default() -> Self {
        Self::new()
    }
}

/// Reusable per-worker state of the exhaustive scorer: a dense `u32` accumulator over all
/// documents and the touched list.
pub struct TaatScratch {
    acc: Vec<u32>,
    touched: Vec<DocId>,
}

impl TaatScratch {
    /// Scratch for `num_docs` documents.
    pub fn new(num_docs: u32) -> Self {
        Self {
            acc: vec![0; num_docs as usize],
            touched: Vec::new(),
        }
    }
}

/// Exhaustive TAAT (the oracle): every posting of every cursor is added into the `u32`
/// accumulator; a document is pushed to the touched list when a contribution `> 0` meets a zero
/// accumulator (zero-valued setting-A high contributions never push). Then the touched documents
/// compete in a [`TopKU32`]. Scratch is left zeroed.
pub fn exhaustive<C: PostingCursor, const COUNT: bool>(
    plan: &mut Plan<C>,
    k: usize,
    scratch: &mut TaatScratch,
    st: &mut QueryStats,
) -> Vec<IntScored> {
    plan.drop_useless(st);
    plan.base_stats(st);
    if k == 0 || plan.is_empty() {
        return Vec::new();
    }
    let (acc, touched) = (&mut scratch.acc, &mut scratch.touched);
    let mut visited = 0u64;
    for j in 0..plan.len() {
        let lut = &plan.luts[plan.lut_off[j]..];
        plan.cursors[j].for_each_posting(|d, c| {
            let v = lut[c as usize];
            if v > 0 {
                let a = &mut acc[d as usize];
                if *a == 0 {
                    touched.push(d);
                }
                *a += v;
            }
            visited += 1;
        });
    }
    if COUNT {
        st.ess_postings = visited;
    }
    let top = &mut plan.top;
    top.reset(k);
    for &d in touched.iter() {
        top.offer(d, acc[d as usize]);
        acc[d as usize] = 0;
    }
    if COUNT {
        st.candidates = touched.len() as u64;
        st.offered = touched.len() as u64;
        plan.collect_codec(st);
    }
    touched.clear();
    plan.top.take_sorted()
}

/// MaxScore DAAT (spec §5) with exact, strict-`<` pruning. Returns exactly the exhaustive top-k.
///
/// Contracts relied on: cursors are forward-only; exhausted cursors (`END`) take no part in
/// candidate selection; each document is offered at most once; the threshold is `thr0` until the
/// collector is full and only ever rises; every prune compares a bound **strictly below** the
/// threshold, because a document whose bound equals it may still enter by the docno tie rule.
pub fn maxscore<C: PostingCursor, const COUNT: bool>(
    plan: &mut Plan<C>,
    order: Order,
    k: usize,
    st: &mut QueryStats,
) -> Vec<IntScored> {
    plan.drop_useless(st);
    plan.base_stats(st);
    if k == 0 || plan.is_empty() {
        return Vec::new();
    }
    plan.sort(order);
    let n = plan.len();
    let mut prefix_buf = std::mem::take(&mut plan.prefix);
    let mut docs_buf = std::mem::take(&mut plan.docs);
    let mut top = std::mem::replace(&mut plan.top, TopKU32::new(0));
    prefix_buf.clear();
    let mut run = 0u64;
    for &u in &plan.ub {
        run += u as u64;
        prefix_buf.push(run);
    }
    top.reset(k);
    let mut thr = plan.thr0 as u64;
    let mut ne = prefix_buf.iter().take_while(|&&p| p < thr).count();
    // Essential cursors are positioned now; cursors that start non-essential (priming) stay
    // lazy until their first probe, so no block is decoded for lists that are never touched.
    // A non-essential cursor never becomes essential again (`ne` only grows).
    docs_buf.clear();
    docs_buf.resize(n, 0);
    let mut lazy = std::mem::take(&mut plan.lazy);
    lazy.clear();
    lazy.resize(n, false);
    for j in 0..n {
        if j < ne {
            lazy[j] = true;
        } else {
            docs_buf[j] = plan.cursors[j].position();
        }
    }
    let (docs, prefix) = (&mut docs_buf, &prefix_buf);
    let (cursors, lut_off, luts) = (&mut plan.cursors[..n], &plan.lut_off[..n], &plan.luts);
    let (docs, prefix) = (&mut docs[..n], &prefix[..n]);
    // Candidate: the smallest current doc among the essential cursors. It is maintained by the
    // fused scoring pass below and recomputed from scratch only when `ne` grows.
    let mut d = docs[ne..].iter().copied().min().unwrap_or(END);
    while d != END {
        if COUNT {
            st.candidates += 1;
        }
        // Score and advance the essential cursors at `d`, computing the next candidate.
        let mut s = 0u64;
        let mut next_d = END;
        for j in ne..n {
            let mut dj = docs[j];
            if dj == d {
                let c = &mut cursors[j];
                s += luts[lut_off[j] + c.code() as usize] as u64;
                dj = c.next();
                docs[j] = dj;
                if COUNT {
                    st.ess_postings += 1;
                }
            }
            next_d = next_d.min(dj);
        }
        let mut rejected = false;
        for i in (0..ne).rev() {
            if s + prefix[i] < thr {
                rejected = true;
                break;
            }
            let mut di = docs[i];
            if di < d || lazy[i] {
                lazy[i] = false;
                di = cursors[i].next_geq(d);
                docs[i] = di;
                if COUNT {
                    st.next_geq_calls += 1;
                }
            }
            if di == d {
                s += luts[lut_off[i] + cursors[i].code() as usize] as u64;
            }
        }
        if rejected {
            if COUNT {
                st.rejected += 1;
            }
        } else {
            debug_assert!(
                s <= u32::MAX as u64,
                "score overflow: bounds were not checked"
            );
            if COUNT {
                st.offered += 1;
            }
            // A score below `thr` cannot make the final top-k (heap threshold or priming).
            if s >= thr {
                top.offer(d, s as u32);
            }
            if let Some(t) = top.full_threshold() {
                let t = (t as u64).max(plan.thr0 as u64);
                if t > thr {
                    thr = t;
                    let old = ne;
                    while ne < n && prefix[ne] < thr {
                        ne += 1;
                    }
                    if ne != old {
                        next_d = docs[ne..].iter().copied().min().unwrap_or(END);
                    }
                }
            }
        }
        d = next_d;
    }
    st.final_ne = ne as u32;
    if COUNT {
        plan.collect_codec(st);
    }
    let out = top.take_sorted();
    plan.prefix = prefix_buf;
    plan.docs = docs_buf;
    plan.lazy = lazy;
    plan.top = top;
    out
}

/// In-memory cursor over `(docid, code)` slices: the codec-free reference (spec §5) and the
/// test double for the compressed cursor.
#[derive(Clone, Debug)]
pub struct VecCursor<'a> {
    docs: &'a [DocId],
    codes: &'a [u8],
    pos: usize,
}

impl<'a> VecCursor<'a> {
    /// A cursor over a list (`docs` strictly ascending, `codes` parallel).
    pub fn new(docs: &'a [DocId], codes: &'a [u8]) -> Self {
        assert_eq!(docs.len(), codes.len());
        Self {
            docs,
            codes,
            pos: 0,
        }
    }
}

impl PostingCursor for VecCursor<'_> {
    #[inline]
    fn doc(&self) -> DocId {
        self.docs.get(self.pos).copied().unwrap_or(END)
    }
    #[inline]
    fn next(&mut self) -> DocId {
        if self.pos < self.docs.len() {
            self.pos += 1;
        }
        self.doc()
    }
    fn next_geq(&mut self, target: DocId) -> DocId {
        if self.doc() < target {
            let rest = &self.docs[self.pos..];
            self.pos += rest.partition_point(|&d| d < target);
        }
        self.doc()
    }
    #[inline]
    fn code(&mut self) -> u8 {
        self.codes[self.pos]
    }
    fn len(&self) -> u64 {
        self.docs.len() as u64
    }
}

/// Compares two result lists exactly (docs, order, integer scores); returns the first differing
/// rank, if any.
pub fn first_mismatch(a: &[IntScored], b: &[IntScored]) -> Option<usize> {
    let n = a.len().min(b.len());
    (0..n)
        .find(|&i| a[i] != b[i])
        .or((a.len() != b.len()).then_some(n))
}

/// `Ordering` helper for tests and callers: compares results by the canonical rank order.
pub fn cmp_results(a: &IntScored, b: &IntScored) -> Ordering {
    crate::topk::rank_cmp_u32(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::{BoundItem, choose_scale, clip_a_luts, push_lut};
    use crate::topk::rank_cmp_u32;

    fn xorshift(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    /// A random index: per term a strictly ascending doc list, codes, and a codebook.
    struct Toy {
        num_docs: u32,
        lists: Vec<(Vec<DocId>, Vec<u8>)>,
        books: Vec<Vec<f32>>,
    }

    fn toy(seed: u64, num_terms: usize, num_docs: u32, levels: u8, tie_heavy: bool) -> Toy {
        let mut x = seed;
        let mut lists = Vec::new();
        let mut books = Vec::new();
        for _ in 0..num_terms {
            let dens = 1 + xorshift(&mut x) % 60; // percent
            let mut docs = Vec::new();
            let mut codes = Vec::new();
            for d in 0..num_docs {
                if xorshift(&mut x) % 100 < dens {
                    docs.push(d);
                    codes.push((xorshift(&mut x) % levels as u64) as u8);
                }
            }
            lists.push((docs, codes));
            let book: Vec<f32> = if tie_heavy {
                (1..=levels).map(|i| i as f32).collect()
            } else {
                let mut v = 0.0f32;
                (0..levels)
                    .map(|_| {
                        v += 0.01 + (xorshift(&mut x) % 1000) as f32 / 997.0;
                        v
                    })
                    .collect()
            };
            books.push(book);
        }
        Toy {
            num_docs,
            lists,
            books,
        }
    }

    /// Builds the plan for `query` (term, weight). Returns the plan and, per term, its LUT.
    fn plan<'a>(t: &'a Toy, query: &[(usize, f32)]) -> (Plan<VecCursor<'a>>, Vec<Vec<u32>>) {
        let items: Vec<BoundItem> = query
            .iter()
            .map(|&(term, w)| {
                let (_, codes) = &t.lists[term];
                let u = codes
                    .iter()
                    .max()
                    .map_or(0.0, |&m| t.books[term][m as usize]);
                BoundItem { w, u }
            })
            .collect();
        let s = choose_scale(&items).unwrap();
        let mut p = Plan::new();
        let mut luts = Vec::new();
        for &(term, w) in query {
            let (docs, codes) = &t.lists[term];
            let mut lut = Vec::new();
            if let Some(&m) = codes.iter().max() {
                push_lut(w, &t.books[term], m as usize, s, &mut lut).unwrap();
            }
            let ub = lut.last().copied().unwrap_or(0);
            p.push(VecCursor::new(docs, codes), &lut, ub, term as u64)
                .unwrap();
            luts.push(lut);
        }
        (p, luts)
    }

    /// Brute force: dense scores from the LUTs, sorted by rank_cmp_u32.
    fn brute(t: &Toy, query: &[(usize, f32)], luts: &[Vec<u32>], k: usize) -> Vec<IntScored> {
        let mut acc = vec![0u64; t.num_docs as usize];
        for (qi, &(term, _)) in query.iter().enumerate() {
            let (docs, codes) = &t.lists[term];
            for (&d, &c) in docs.iter().zip(codes) {
                acc[d as usize] += luts[qi][c as usize] as u64;
            }
        }
        let mut v: Vec<IntScored> = acc
            .iter()
            .enumerate()
            .filter(|(_, s)| **s > 0)
            .map(|(d, &s)| IntScored {
                doc: d as DocId,
                score: u32::try_from(s).unwrap(),
            })
            .collect();
        v.sort_by(rank_cmp_u32);
        v.truncate(k);
        v
    }

    fn random_query(x: &mut u64, num_terms: usize, tie_heavy: bool) -> Vec<(usize, f32)> {
        let n = (xorshift(x) % (num_terms as u64 + 1)) as usize;
        let mut terms: Vec<usize> = (0..num_terms).collect();
        for i in (1..terms.len()).rev() {
            let j = (xorshift(x) % (i as u64 + 1)) as usize;
            terms.swap(i, j);
        }
        terms.truncate(n);
        terms.sort();
        terms
            .into_iter()
            .map(|t| {
                let w = if tie_heavy {
                    1.0
                } else {
                    0.05 + (xorshift(x) % 1000) as f32 / 300.0
                };
                (t, w)
            })
            .collect()
    }

    #[test]
    fn maxscore_equals_exhaustive_equals_brute_force() {
        let mut x = 0x5151_AB12_77EE_0001u64;
        for (seed, tie_heavy, levels) in [
            (1u64, false, 16u8),
            (2, true, 4),
            (3, true, 2),
            (4, false, 255),
        ] {
            let t = toy(seed, 12, 700, levels, tie_heavy);
            let mut scratch = TaatScratch::new(t.num_docs);
            for _ in 0..60 {
                let q = random_query(&mut x, 12, tie_heavy);
                for k in [0usize, 1, 10, 1000] {
                    let (mut p, luts) = plan(&t, &q);
                    let want = brute(&t, &q, &luts, k);
                    let mut st = QueryStats::default();
                    let ex = exhaustive::<_, true>(&mut p, k, &mut scratch, &mut st);
                    assert_eq!(ex, want, "exhaustive seed={seed} k={k} q={q:?}");
                    for order in [Order::Ub, Order::Df, Order::UbDf] {
                        for count in [false, true] {
                            let (mut p, _) = plan(&t, &q);
                            let mut st = QueryStats::default();
                            let ms = if count {
                                maxscore::<_, true>(&mut p, order, k, &mut st)
                            } else {
                                maxscore::<_, false>(&mut p, order, k, &mut st)
                            };
                            if count {
                                assert_eq!(st.candidates, st.rejected + st.offered);
                                assert!(st.final_ne as usize <= p.len());
                            } else {
                                assert_eq!(
                                    (
                                        st.candidates,
                                        st.offered,
                                        st.ess_postings,
                                        st.next_geq_calls
                                    ),
                                    (0, 0, 0, 0),
                                    "COUNT = false leaves algorithm counters at zero"
                                );
                            }
                            assert_eq!(
                                first_mismatch(&ms, &want),
                                None,
                                "maxscore {order:?} seed={seed} k={k} q={q:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn scratch_is_reusable_and_zeroed() {
        let t = toy(9, 5, 300, 8, false);
        let mut scratch = TaatScratch::new(t.num_docs);
        let q = vec![(0usize, 1.0f32), (3, 2.0)];
        let (mut p, luts) = plan(&t, &q);
        let a = exhaustive::<_, false>(&mut p, 50, &mut scratch, &mut QueryStats::default());
        assert!(scratch.acc.iter().all(|&v| v == 0) && scratch.touched.is_empty());
        let (mut p, _) = plan(&t, &q);
        let b = exhaustive::<_, false>(&mut p, 50, &mut scratch, &mut QueryStats::default());
        assert_eq!(a, b);
        assert_eq!(a, brute(&t, &q, &luts, 50));
        // Empty query.
        let (mut p, _) = plan(&t, &[]);
        assert!(
            exhaustive::<_, false>(&mut p, 10, &mut scratch, &mut QueryStats::default()).is_empty()
        );
        let (mut p, _) = plan(&t, &[]);
        assert!(maxscore::<_, true>(&mut p, Order::Ub, 10, &mut QueryStats::default()).is_empty());
    }

    /// A later candidate at exactly the threshold must win by docno; pruning must not drop it.
    #[test]
    fn candidate_equal_to_threshold_wins_by_docno() {
        // Term 0: docs 1..=3 at value 2; term 1 (bound 1): doc 9 and doc 10 at value 1;
        // term 2: doc 9 and doc 10 at value 1. With k = 3, docs 1,2,3 score 2 (heap full, thr 2);
        // doc 9 scores 1+1 = 2 = thr and beats "1","2","3"? No: "9" > "3" > "2" > "1", so doc 9
        // must replace doc 1, and doc 10 ("10" < "2") must not enter.
        let docs0 = [1u32, 2, 3];
        let codes0 = [1u8, 1, 1];
        let docs1 = [9u32, 10];
        let codes1 = [0u8, 0];
        let book0 = [1.0f32, 2.0];
        let book1 = [1.0f32];
        let items = [
            BoundItem { w: 1.0, u: 2.0 },
            BoundItem { w: 1.0, u: 1.0 },
            BoundItem { w: 1.0, u: 1.0 },
        ];
        let s = choose_scale(&items).unwrap();
        let mut l0 = Vec::new();
        push_lut(1.0, &book0, 1, s, &mut l0).unwrap();
        let mut l1 = Vec::new();
        push_lut(1.0, &book1, 0, s, &mut l1).unwrap();
        let build = || {
            let mut p = Plan::new();
            p.push(VecCursor::new(&docs0, &codes0), &l0, l0[1], 0)
                .unwrap();
            p.push(VecCursor::new(&docs1, &codes1), &l1, l1[0], 1)
                .unwrap();
            p.push(VecCursor::new(&docs1, &codes1), &l1, l1[0], 2)
                .unwrap();
            p
        };
        let mut scratch = TaatScratch::new(16);
        let want =
            exhaustive::<_, false>(&mut build(), 3, &mut scratch, &mut QueryStats::default());
        assert_eq!(
            want.iter().map(|r| r.doc).collect::<Vec<_>>(),
            vec![9, 3, 2],
            "{want:?}"
        );
        for order in [Order::Ub, Order::Df, Order::UbDf] {
            let got = maxscore::<_, true>(&mut build(), order, 3, &mut QueryStats::default());
            assert_eq!(got, want, "{order:?}");
        }
        // Heap never fills (k > number of docs).
        let want =
            exhaustive::<_, false>(&mut build(), 100, &mut scratch, &mut QueryStats::default());
        let got = maxscore::<_, true>(&mut build(), Order::Ub, 100, &mut QueryStats::default());
        assert_eq!(got, want);
        assert_eq!(got.len(), 5);
    }

    /// Scores above 2^24 that differ by 1 stay distinct and ordered.
    #[test]
    fn large_scores_differing_by_one_stay_distinct() {
        let docs = [5u32, 6];
        let codes = [0u8, 1];
        let lut = [(1u32 << 24) + 1, (1u32 << 24) + 2];
        let mut p = Plan::new();
        p.push(VecCursor::new(&docs, &codes), &lut, lut[1], 0)
            .unwrap();
        let got = maxscore::<_, false>(&mut p, Order::Ub, 2, &mut QueryStats::default());
        assert_eq!(
            got,
            vec![
                IntScored {
                    doc: 6,
                    score: (1 << 24) + 2
                },
                IntScored {
                    doc: 5,
                    score: (1 << 24) + 1
                }
            ]
        );
    }

    /// Setting A (quantize -> clip): the clipped plan (low + high cursors, any order, primed or
    /// not) returns exactly the unclipped exhaustive result.
    #[test]
    fn clip_a_plans_equal_unclipped_exhaustive() {
        let mut x = 0xA11C_E5ED_0042_0001u64;
        for (seed, tie_heavy, levels) in [(11u64, false, 16u8), (12, true, 4)] {
            let t = toy(seed, 8, 900, levels, tie_heavy);
            let mut scratch = TaatScratch::new(t.num_docs);
            for _ in 0..40 {
                let q = random_query(&mut x, 8, tie_heavy);
                for k in [1usize, 10, 100] {
                    let (mut base, luts) = plan(&t, &q);
                    let want = exhaustive::<_, false>(
                        &mut base,
                        k,
                        &mut scratch,
                        &mut QueryStats::default(),
                    );
                    // Clip every list with >= 8 postings at its (m+1)-th largest code, m = df/8.
                    let mut highs: Vec<(Vec<DocId>, Vec<u8>)> = Vec::new();
                    let mut caps: Vec<Option<usize>> = Vec::new();
                    for &(term, _) in &q {
                        let (docs, codes) = &t.lists[term];
                        let df = docs.len();
                        let mut cap = None;
                        if df >= 8 {
                            let mut sorted = codes.clone();
                            sorted.sort_unstable_by(|a, b| b.cmp(a));
                            let m = df / 8;
                            let cc = sorted[m] as usize;
                            if sorted[0] as usize > cc {
                                cap = Some(cc);
                            }
                        }
                        let (hd, hc): (Vec<DocId>, Vec<u8>) = match cap {
                            Some(cc) => docs
                                .iter()
                                .zip(codes)
                                .filter(|(_, c)| **c as usize > cc)
                                .map(|(&d, &c)| (d, c))
                                .unzip(),
                            None => (Vec::new(), Vec::new()),
                        };
                        highs.push((hd, hc));
                        caps.push(cap);
                    }
                    for prime in [false, true] {
                        for order in [Order::Ub, Order::Df, Order::UbDf] {
                            let mut p = Plan::new();
                            let mut thr0 = 0u32;
                            for (qi, &(term, _)) in q.iter().enumerate() {
                                let (docs, codes) = &t.lists[term];
                                let lut = &luts[qi];
                                match caps[qi] {
                                    None => p
                                        .push(
                                            VecCursor::new(docs, codes),
                                            lut,
                                            lut.last().copied().unwrap_or(0),
                                            2 * term as u64,
                                        )
                                        .unwrap(),
                                    Some(cc) => {
                                        let (low, high) = clip_a_luts(lut, cc);
                                        p.push(
                                            VecCursor::new(docs, codes),
                                            &low,
                                            lut[cc],
                                            2 * term as u64,
                                        )
                                        .unwrap();
                                        let (hd, hc) = &highs[qi];
                                        p.push(
                                            VecCursor::new(hd, hc),
                                            &high,
                                            lut[lut.len() - 1] - lut[cc],
                                            2 * term as u64 + 1,
                                        )
                                        .unwrap();
                                        if prime && hd.len() >= k {
                                            thr0 = thr0.max(lut[cc]);
                                        }
                                    }
                                }
                            }
                            p.set_thr0(thr0).unwrap();
                            let got =
                                maxscore::<_, true>(&mut p, order, k, &mut QueryStats::default());
                            assert_eq!(
                                first_mismatch(&got, &want),
                                None,
                                "seed={seed} k={k} prime={prime} {order:?} q={q:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A 300-cursor query is scored (not just scaled) identically by all algorithms.
    #[test]
    fn three_hundred_term_query_is_exact() {
        let t = toy(77, 300, 400, 16, false);
        let q: Vec<(usize, f32)> = (0..300).map(|i| (i, 0.1 + (i % 7) as f32)).collect();
        let mut scratch = TaatScratch::new(t.num_docs);
        for k in [1usize, 10, 1000] {
            let (mut p, luts) = plan(&t, &q);
            let want = brute(&t, &q, &luts, k);
            assert_eq!(
                exhaustive::<_, false>(&mut p, k, &mut scratch, &mut QueryStats::default()),
                want
            );
            for order in [Order::Ub, Order::Df, Order::UbDf] {
                let (mut p, _) = plan(&t, &q);
                let got = maxscore::<_, true>(&mut p, order, k, &mut QueryStats::default());
                assert_eq!(got, want, "{order:?} k={k}");
            }
        }
    }

    /// 2^24+3 and 2^24+4 are equal as f32, so an f32 collector would keep doc 9 ("9" > "10")
    /// at k = 1; the integer collector must keep the strictly higher score (doc 10).
    #[test]
    fn integer_scores_that_collide_in_f32_rank_by_value() {
        let (a, b) = ((1u32 << 24) + 3, (1u32 << 24) + 4);
        assert_eq!(a as f32, b as f32);
        let docs = [9u32, 10];
        let codes = [0u8, 1];
        let lut = [a, b];
        let mut scratch = TaatScratch::new(16);
        let mut p = Plan::new();
        p.push(VecCursor::new(&docs, &codes), &lut, b, 0).unwrap();
        let ex = exhaustive::<_, false>(&mut p, 1, &mut scratch, &mut QueryStats::default());
        assert_eq!(ex, vec![IntScored { doc: 10, score: b }]);
        let mut p = Plan::new();
        p.push(VecCursor::new(&docs, &codes), &lut, b, 0).unwrap();
        let ms = maxscore::<_, false>(&mut p, Order::Ub, 1, &mut QueryStats::default());
        assert_eq!(ms, ex);
    }

    /// Setting A with a base LUT [1, 1]: the high LUT is all zero, its cursor is dropped, and
    /// the results are unchanged.
    #[test]
    fn all_zero_high_cursor_is_dropped_without_changing_results() {
        let docs = [2u32, 5, 7];
        let codes = [0u8, 1, 1];
        let lut = [1u32, 1];
        let (low, high) = clip_a_luts(&lut, 0);
        assert_eq!(high, vec![0, 0]);
        let hd = [5u32, 7];
        let hc = [1u8, 1];
        let mut scratch = TaatScratch::new(16);
        let mut base = Plan::new();
        base.push(VecCursor::new(&docs, &codes), &lut, 1, 0)
            .unwrap();
        let want = exhaustive::<_, false>(&mut base, 10, &mut scratch, &mut QueryStats::default());
        for order in [Order::Ub, Order::Df] {
            let mut p = Plan::new();
            p.push(VecCursor::new(&docs, &codes), &low, lut[0], 0)
                .unwrap();
            p.push(VecCursor::new(&hd, &hc), &high, 0, 1).unwrap();
            let mut st = QueryStats::default();
            assert_eq!(maxscore::<_, true>(&mut p, order, 10, &mut st), want);
            assert_eq!(st.dropped_zero_ub, 1);
            let mut p = Plan::new();
            p.push(VecCursor::new(&docs, &codes), &low, lut[0], 0)
                .unwrap();
            p.push(VecCursor::new(&hd, &hc), &high, 0, 1).unwrap();
            assert_eq!(
                exhaustive::<_, false>(&mut p, 10, &mut scratch, &mut QueryStats::default()),
                want
            );
        }
    }

    /// Plan invariants are checked: LUT above bound, bound sum overflow, priming above the sum.
    #[test]
    fn plan_rejects_invalid_bounds() {
        let docs = [1u32];
        let codes = [0u8];
        let mut p = Plan::new();
        assert!(p.push(VecCursor::new(&docs, &codes), &[5], 4, 0).is_err());
        assert!(p.is_empty());
        p.push(VecCursor::new(&docs, &codes), &[u32::MAX], u32::MAX, 0)
            .unwrap();
        assert!(p.push(VecCursor::new(&docs, &codes), &[1], 1, 1).is_err());
        assert_eq!(p.len(), 1);
        assert!(p.set_thr0(u32::MAX).is_ok());
        let mut q: Plan<VecCursor<'_>> = Plan::new();
        assert!(q.set_thr0(1).is_err());
        assert!(
            q.push_built(VecCursor::new(&docs, &codes), 0, 3, |l| {
                l.extend([1, 2]);
                Ok(())
            })
            .is_err()
        );
        assert!(q.luts.is_empty(), "failed push_built leaves no entries");
    }

    /// Reusing one plan across many queries gives the same results as fresh plans.
    #[test]
    fn plan_reuse_across_queries() {
        let t = toy(31, 10, 500, 16, false);
        let mut x = 0x7777_1234_ABCD_0001u64;
        let mut reused: Plan<VecCursor<'_>> = Plan::new();
        let mut pool = Vec::new();
        let mut scratch = TaatScratch::new(t.num_docs);
        for i in 0..50 {
            let q = random_query(&mut x, 10, false);
            let (fresh, luts) = plan(&t, &q);
            let want = brute(&t, &q, &luts, 20);
            drop(fresh);
            reused.clear_into(&mut pool);
            pool.clear();
            for (qi, &(term, _)) in q.iter().enumerate() {
                let (docs, codes) = &t.lists[term];
                let ub = luts[qi].last().copied().unwrap_or(0);
                reused
                    .push(VecCursor::new(docs, codes), &luts[qi], ub, term as u64)
                    .unwrap();
            }
            let got = if i % 2 == 0 {
                maxscore::<_, false>(&mut reused, Order::UbDf, 20, &mut QueryStats::default())
            } else {
                exhaustive::<_, false>(&mut reused, 20, &mut scratch, &mut QueryStats::default())
            };
            assert_eq!(got, want, "query {i}");
        }
    }
}
