//! Quantized-impact scorers (Phase 2 spec section 5).
//!
//! * [`score_codes`] - the **reference** scorer: materialized `u8` codes, a per-query-term
//!   `LUT[code] = w_q * point[code]`, dense TAAT accumulation. Used by tests and spot checks.
//! * [`grid_batch_search`] / [`grid_batch_search_dyn`] - the **batched native-grid** scorer used
//!   by the sweep: one pass over the posting lists scores the exact native weights (slot 0,
//!   [`Slot::Identity`]) and up to `K - 1` quantized codebook sets at once. The per-term LUT is
//!   indexed by the posting's *level* (its index into the term's sorted distinct values), so a
//!   codebook only costs `O(|V_t| + 2^b)` per query term, never a per-posting encode.
//!
//! Both reproduce [`crate::exhaustive_search`] on the dequantized index **bit for bit**: query
//! terms are visited in stored (ascending `TermId`) order, every contribution is the separately
//! rounded `f32` product `w_q * r` added to an `f32` accumulator, and only documents whose final
//! score is `> 0` compete in the shared [`crate::topk`] collector.

use crate::search::SearchResult;
use crate::topk::{TopK, top_k_dense};
use anyhow::{Result, bail, ensure};
use common::{DocId, QuerySet, TermId, docno_lex_key};
use index::GridIndex;
use quantize::TermCodebooks;
use rayon::prelude::*;
use std::sync::Mutex;
use std::time::Instant;

/// What a slot of the batched scorer computes.
#[derive(Clone, Copy)]
pub enum Slot<'a> {
    /// The exact native weights (the oracle). Required in slot 0.
    Identity,
    /// Weights reconstructed through these codebooks: `decode(encode(w))` per posting.
    Quant(&'a TermCodebooks),
    /// Padding: always scores `0` and returns an empty list.
    Inert,
}

/// Slot counts the batched scorer is compiled for.
pub const SUPPORTED_K: [usize; 4] = [2, 4, 8, 16];

/// Per-worker scratch of the batched scorer.
struct Worker<const K: usize> {
    /// Dense accumulator, one row of `K` slot scores per document; all zero between queries.
    acc: Vec<[f32; K]>,
    /// Documents whose row was touched by the current query (first-touch order); capacity is
    /// `num_docs`, reserved up front.
    touched: Vec<DocId>,
    /// `lut[level][slot]` of the current query term.
    lut: Vec<[f32; K]>,
    /// Scratch codes of one term's value table.
    codes: Vec<u8>,
    /// Scratch `wq * point[c]` of one codebook (at most 256 entries).
    products: Vec<f32>,
}

impl<const K: usize> Worker<K> {
    fn new(num_docs: usize) -> Self {
        Self {
            acc: vec![[0.0; K]; num_docs],
            // Reserved once at the worst case (a query can touch every document), so the list
            // never reallocates or doubles: 4 bytes per document per worker (35 MB for 8.84M
            // documents), well inside the spec's memory budget. Untouched capacity costs only
            // virtual memory until it is written.
            touched: Vec::with_capacity(num_docs),
            lut: Vec::new(),
            codes: Vec::new(),
            products: Vec::new(),
        }
    }
}

/// Fills `w.lut` for query term `t` with weight `wq`: `lut[l][j] = wq * point_j(t, l)`.
///
/// Errors if an identity entry is not strictly positive (the first-touch detection relies on
/// every identity contribution being `> 0`).
fn build_lut<const K: usize>(
    slots: &[Slot<'_>; K],
    t: TermId,
    wq: f32,
    vals: &[f32],
    w: &mut Worker<K>,
) -> Result<()> {
    w.lut.clear();
    w.lut.resize(vals.len(), [0.0; K]);
    for (j, slot) in slots.iter().enumerate() {
        match slot {
            Slot::Inert => {}
            Slot::Identity => {
                for (row, &x) in w.lut.iter_mut().zip(vals) {
                    let c = wq * x;
                    if !c.is_finite() || c <= 0.0 {
                        bail!(
                            "identity LUT entry for term {t} is {c} (query weight {wq} * value \
                             {x}); it must be finite and > 0"
                        );
                    }
                    row[j] = c;
                }
            }
            Slot::Quant(cbs) => {
                let cb = cbs.get(t);
                // Monotone walk: O(|V_t| + thresholds), identical to `encode` per value. The
                // product `wq * point` is rounded once per code, exactly as per posting.
                cb.encode_sorted(vals, &mut w.codes);
                w.products.clear();
                w.products.extend(cb.points.iter().map(|&r| wq * r));
                for (row, &code) in w.lut.iter_mut().zip(&w.codes) {
                    row[j] = w.products[code as usize];
                }
            }
        }
    }
    Ok(())
}

/// Scores one query into `w`, offers the touched documents to the per-slot top-k and restores
/// `w` to its all-zero state. On error `w` is left dirty and must be discarded.
fn run_query<const K: usize>(
    grid: &GridIndex,
    slots: &[Slot<'_>; K],
    w: &mut Worker<K>,
    qterms: &[(TermId, f32)],
    k: usize,
) -> Result<[SearchResult; K]> {
    let t0 = Instant::now();
    let v = grid.num_terms();
    let mut visited = 0u64;
    for &(t, wq) in qterms {
        if t >= v {
            continue;
        }
        let (docs, levels) = grid.list(t);
        if docs.is_empty() {
            continue;
        }
        visited += docs.len() as u64;
        build_lut(slots, t, wq, grid.term_values(t), w)?;
        let Worker {
            acc, touched, lut, ..
        } = w;
        for (&d, &l) in docs.iter().zip(levels) {
            let row = &mut acc[d as usize];
            // Exact first-touch test: identity contributions are > 0, so a touched row's slot 0
            // is > 0 forever after.
            if row[0] == 0.0 {
                touched.push(d);
            }
            let l = &lut[l as usize];
            for j in 0..K {
                row[j] += l[j];
            }
        }
    }
    let active: [bool; K] = std::array::from_fn(|j| !matches!(slots[j], Slot::Inert));
    // Inert slots and queries that touched nothing keep nothing: zero-capacity collectors.
    let mut tops: [TopK; K] = std::array::from_fn(|j| {
        TopK::new(if active[j] && !w.touched.is_empty() {
            k
        } else {
            0
        })
    });
    for &d in &w.touched {
        let row = w.acc[d as usize];
        // The docno key costs a decimal conversion: compute it lazily, once per document, and
        // only if some slot's collector can still take this score (inert slots never can).
        let mut key: Option<u64> = None;
        for j in 0..K {
            if tops[j].would_consider(row[j]) {
                let k = *key.get_or_insert_with(|| docno_lex_key(d));
                tops[j].offer_keyed(d, row[j], k);
            }
        }
        w.acc[d as usize] = [0.0; K];
    }
    w.touched.clear();
    let sorted = tops.map(TopK::into_sorted);
    let micros = t0.elapsed().as_micros() as u64;
    Ok(sorted.map(|top| SearchResult {
        top,
        postings_visited: visited,
        micros,
    }))
}

/// Batched native-grid search for `K` slots (`K` in [`SUPPORTED_K`]); returns, per query, one
/// [`SearchResult`] per slot. `postings_visited` and `micros` are those of the shared pass and
/// repeated in every slot.
///
/// Slot 0 must be [`Slot::Identity`]. Query terms with ids `>= grid.num_terms()` are skipped.
/// Slot `j`'s top-k is bit-identical to [`crate::exhaustive_search`] over an index whose weights
/// are `cb.decode(cb.encode(w))` (identity: over the raw index).
///
/// Memory: each concurrently running query owns one accumulator of `num_docs * K * 4` bytes;
/// scratch states are pooled, so at most one per rayon worker exists at a time.
pub fn grid_batch_search<const K: usize>(
    grid: &GridIndex,
    slots: &[Slot<'_>; K],
    queries: &QuerySet,
    k: usize,
) -> Result<Vec<[SearchResult; K]>> {
    ensure!(
        SUPPORTED_K.contains(&K),
        "unsupported slot count K = {K} (supported: {SUPPORTED_K:?})"
    );
    ensure!(
        matches!(slots[0], Slot::Identity),
        "slot 0 must be Slot::Identity"
    );
    let n = grid.num_docs as usize;
    let pool: Mutex<Vec<Worker<K>>> = Mutex::new(Vec::new());
    queries
        .terms
        .par_iter()
        .map(|qterms| {
            let mut w = pool
                .lock()
                .expect("worker pool poisoned")
                .pop()
                .unwrap_or_else(|| Worker::new(n));
            let r = run_query(grid, slots, &mut w, qterms, k);
            if r.is_ok() {
                pool.lock().expect("worker pool poisoned").push(w);
            }
            r
        })
        .collect()
}

/// Dispatches [`grid_batch_search`] on the smallest supported `K >= slots.len()` (padding with
/// [`Slot::Inert`]) and returns the results as `out[slot][query]` for the `slots.len()` real
/// slots (1 to 16 of them).
pub fn grid_batch_search_dyn(
    grid: &GridIndex,
    slots: &[Slot<'_>],
    queries: &QuerySet,
    k: usize,
) -> Result<Vec<Vec<SearchResult>>> {
    fn run<const K: usize>(
        grid: &GridIndex,
        slots: &[Slot<'_>],
        queries: &QuerySet,
        k: usize,
    ) -> Result<Vec<Vec<SearchResult>>> {
        let padded: [Slot<'_>; K] =
            std::array::from_fn(|j| slots.get(j).copied().unwrap_or(Slot::Inert));
        let per_query = grid_batch_search::<K>(grid, &padded, queries, k)?;
        let mut out: Vec<Vec<SearchResult>> = (0..slots.len())
            .map(|_| Vec::with_capacity(per_query.len()))
            .collect();
        for row in per_query {
            for (dst, r) in out.iter_mut().zip(row) {
                dst.push(r);
            }
        }
        Ok(out)
    }
    match slots.len() {
        0 => bail!("grid_batch_search_dyn needs at least one slot"),
        1..=2 => run::<2>(grid, slots, queries, k),
        3..=4 => run::<4>(grid, slots, queries, k),
        5..=8 => run::<8>(grid, slots, queries, k),
        9..=16 => run::<16>(grid, slots, queries, k),
        n => bail!("{n} slots exceed the supported maximum of 16"),
    }
}

/// Materializes one `u8` code per posting: `cbs.get(t).encode(w)` for every posting of term `t`
/// (sequential; reference / test helper for [`score_codes`]).
pub fn materialize_codes(grid: &GridIndex, cbs: &TermCodebooks) -> Vec<u8> {
    let mut codes = vec![0u8; grid.docids.len()];
    let mut table: Vec<u8> = Vec::new();
    for t in 0..grid.num_terms() {
        let (lo, hi) = (
            grid.offsets[t as usize] as usize,
            grid.offsets[t as usize + 1] as usize,
        );
        if lo == hi {
            continue;
        }
        cbs.get(t).encode_sorted(grid.term_values(t), &mut table);
        for (c, &l) in codes[lo..hi].iter_mut().zip(&grid.levels[lo..hi]) {
            *c = table[l as usize];
        }
    }
    codes
}

/// Reference scorer over materialized codes (`codes[i]` is the code of posting `i`, lists laid
/// out by `offsets` like [`index::InvertedIndex`]): per query term
/// `LUT[c] = w_q * cbs.get(t).points[c]`, dense TAAT accumulation, top-k via [`crate::topk`].
///
/// Errors if `docids` / `codes` / `offsets` disagree or a code exceeds its codebook.
pub fn score_codes(
    num_docs: u32,
    docids: &[DocId],
    codes: &[u8],
    offsets: &[u64],
    cbs: &TermCodebooks,
    queries: &QuerySet,
    k: usize,
) -> Result<Vec<SearchResult>> {
    ensure!(
        docids.len() == codes.len(),
        "docids ({}) and codes ({}) lengths differ",
        docids.len(),
        codes.len()
    );
    ensure!(
        offsets.first() == Some(&0) && offsets.last().copied() == Some(docids.len() as u64),
        "offsets must start at 0 and end at the number of postings ({})",
        docids.len()
    );
    ensure!(
        offsets.windows(2).all(|p| p[0] <= p[1]),
        "offsets must be non-decreasing"
    );
    if let Some(&d) = docids.iter().find(|&&d| d >= num_docs) {
        bail!("doc id {d} >= num_docs {num_docs}");
    }
    let v = (offsets.len() - 1) as u32;
    queries
        .terms
        .par_iter()
        .map_init(
            || vec![0f32; num_docs as usize],
            |acc, qterms| -> Result<SearchResult> {
                let t0 = Instant::now();
                let mut visited = 0u64;
                for &(t, wq) in qterms {
                    if t >= v {
                        continue;
                    }
                    let cb = cbs.get(t);
                    let lut: Vec<f32> = cb.points.iter().map(|&r| wq * r).collect();
                    let (lo, hi) = (
                        offsets[t as usize] as usize,
                        offsets[t as usize + 1] as usize,
                    );
                    visited += (hi - lo) as u64;
                    for (&d, &c) in docids[lo..hi].iter().zip(&codes[lo..hi]) {
                        let Some(&x) = lut.get(c as usize) else {
                            bail!(
                                "term {t}: code {c} exceeds its {}-point codebook",
                                lut.len()
                            );
                        };
                        acc[d as usize] += x;
                    }
                }
                let top = if visited == 0 {
                    Vec::new()
                } else {
                    let top = top_k_dense(acc, k);
                    acc.fill(0.0);
                    top
                };
                Ok(SearchResult {
                    top,
                    postings_visited: visited,
                    micros: t0.elapsed().as_micros() as u64,
                })
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::exhaustive_search;
    use common::ScoredDoc;
    use index::{ForwardCsr, InvertedIndex, invert};
    use quantize::global_hist;
    use quantize::{QuantConfig, TermCounts, config::FamilyKind, config::Scope, fit_config};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// 12 docs over 4 terms; weights chosen so that many scores tie exactly.
    fn toy() -> InvertedIndex {
        let docs: Vec<Vec<(u32, f32)>> = vec![
            vec![(0, 1.0), (1, 1.0)],
            vec![(0, 2.0)],
            vec![(1, 2.0)],
            vec![(0, 1.0), (1, 1.0)],
            vec![(2, 0.5)],
            vec![(0, 2.0), (3, 4.0)],
            vec![],
            vec![(3, 1.0)],
            vec![(0, 1.0), (1, 1.0)],
            vec![(1, 2.0), (2, 1.0)],
            vec![(0, 2.0)],
            vec![(0, 1.0), (1, 1.0)],
        ];
        invert(&ForwardCsr::from_docs(&docs, 5)) // term 4 exists but has no postings
    }

    /// Random index with few distinct weights per term (many ties) and skewed list lengths.
    fn random_index(seed: u64, docs: usize, terms: u32) -> InvertedIndex {
        let mut rng = Rng(seed | 1);
        let rows: Vec<Vec<(u32, f32)>> = (0..docs)
            .map(|_| {
                let n = (rng.next() % 12) as usize;
                let mut row: Vec<(u32, f32)> = Vec::new();
                for _ in 0..n {
                    let a = rng.next() % terms as u64;
                    let b = rng.next() % terms as u64;
                    let t = a.min(b) as u32;
                    if row.iter().all(|&(x, _)| x != t) {
                        let w = (1 + rng.next() % 17) as f32 * 0.37 * (1 + t % 4) as f32;
                        row.push((t, w));
                    }
                }
                row
            })
            .collect();
        invert(&ForwardCsr::from_docs(&rows, terms))
    }

    fn random_queries(seed: u64, n: usize, terms: u32) -> QuerySet {
        let mut rng = Rng(seed | 1);
        let mut qs = QuerySet::new();
        for i in 0..n {
            let len = (rng.next() % 6) as usize;
            let raw: Vec<(u32, f32)> = (0..len)
                .map(|_| {
                    let t = (rng.next() % (terms as u64 + 3)) as u32; // some OOV ids
                    let w = [0.25f32, 0.5, 1.0, 1.0, 2.0, 3.5][(rng.next() % 6) as usize];
                    (t, w)
                })
                .collect();
            qs.push(format!("q{i}"), raw);
        }
        qs.push("empty", []);
        qs.push("oov", [(terms + 50, 1.0)]);
        qs.push("emptylist", [(terms - 1, 1.0)]);
        qs.push("again", [(0, 1.0), (1, 2.0)]);
        qs
    }

    fn cfg(
        id: &str,
        family: FamilyKind,
        b: u32,
        q: Option<f64>,
        p: Option<u32>,
        scope: Scope,
        pt_min_df: Option<u64>,
    ) -> QuantConfig {
        QuantConfig {
            id: id.into(),
            family,
            b,
            q,
            p,
            scope,
            pt_min_df,
        }
    }

    /// A varied set of codebook assignments for `grid`.
    fn codebooks(grid: &GridIndex) -> Vec<TermCodebooks> {
        let counts = TermCounts::build(grid);
        let hist = global_hist(grid, &counts);
        let cfgs = [
            cfg(
                "lin",
                FamilyKind::LinRaw,
                3,
                None,
                None,
                Scope::Global,
                None,
            ),
            cfg(
                "log",
                FamilyKind::Log,
                4,
                Some(5.0),
                None,
                Scope::Global,
                None,
            ),
            cfg(
                "km",
                FamilyKind::KMeans,
                2,
                None,
                Some(1),
                Scope::Global,
                None,
            ),
            cfg(
                "qt",
                FamilyKind::Quantile,
                2,
                None,
                None,
                Scope::Global,
                None,
            ),
            cfg(
                "lin-floor",
                FamilyKind::LinFloor,
                3,
                Some(10.0),
                None,
                Scope::Global,
                None,
            ),
            cfg(
                "km-pt",
                FamilyKind::KMeans,
                3,
                None,
                Some(1),
                Scope::PerTerm,
                Some(15),
            ),
            cfg(
                "lin-pt",
                FamilyKind::LinRaw,
                2,
                None,
                None,
                Scope::PerTerm,
                Some(15),
            ),
            cfg(
                "qt-pt",
                FamilyKind::Quantile,
                3,
                None,
                None,
                Scope::PerTerm,
                Some(15),
            ),
        ];
        cfgs.iter()
            .map(|c| fit_config(grid, &counts, &hist, c).unwrap().0)
            .collect()
    }

    /// The raw index with every weight replaced by `decode(encode(w))`.
    fn dequantize(inv: &InvertedIndex, cbs: &TermCodebooks) -> InvertedIndex {
        let mut out = inv.clone();
        for t in 0..inv.num_terms() {
            let cb = cbs.get(t);
            let (lo, hi) = (
                inv.offsets[t as usize] as usize,
                inv.offsets[t as usize + 1] as usize,
            );
            for w in &mut out.weights[lo..hi] {
                *w = cb.decode(cb.encode(*w));
            }
        }
        out
    }

    fn same(a: &[ScoredDoc], b: &[ScoredDoc], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.doc, y.doc, "{what}: doc at rank {i}");
            assert_eq!(
                x.score.to_bits(),
                y.score.to_bits(),
                "{what}: score at rank {i}"
            );
        }
    }

    /// Checks `slots` against `exhaustive_search` on the matching dequantized / raw indexes.
    fn check(inv: &InvertedIndex, grid: &GridIndex, slots: &[Slot<'_>], qs: &QuerySet) {
        for k in [0usize, 1, 10, 1000] {
            let got = grid_batch_search_dyn(grid, slots, qs, k).unwrap();
            assert_eq!(got.len(), slots.len());
            for (j, slot) in slots.iter().enumerate() {
                let want = match slot {
                    Slot::Identity => Some(exhaustive_search(inv, qs, k)),
                    Slot::Quant(cbs) => Some(exhaustive_search(&dequantize(inv, cbs), qs, k)),
                    Slot::Inert => None,
                };
                assert_eq!(got[j].len(), qs.len());
                for (qi, r) in got[j].iter().enumerate() {
                    let what = format!("slot {j} query {qi} k={k}");
                    match &want {
                        Some(w) => {
                            same(&r.top, &w[qi].top, &what);
                            assert_eq!(r.postings_visited, w[qi].postings_visited, "{what}");
                        }
                        None => assert!(r.top.is_empty(), "{what}: inert slot returned results"),
                    }
                }
            }
        }
    }

    fn one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(f)
    }

    #[test]
    fn k2_identity_and_global_on_toy_with_many_ties() {
        let inv = toy();
        let grid = GridIndex::from_inverted(inv.clone()).unwrap();
        let cbs = codebooks(&grid);
        let mut qs = QuerySet::new();
        qs.push("a", [(0, 1.0), (1, 1.0)]);
        qs.push("b", [(0, 1.0)]);
        qs.push("c", [(3, 2.0), (2, 1.0), (0, 0.5)]);
        qs.push("empty", []);
        qs.push("oov", [(99, 1.0)]);
        qs.push("emptylist", [(4, 1.0)]);
        qs.push("a2", [(0, 1.0), (1, 1.0)]);
        for cb in &cbs {
            check(&inv, &grid, &[Slot::Identity, Slot::Quant(cb)], &qs);
        }
        // Identity alone (padded to K = 2).
        check(&inv, &grid, &[Slot::Identity], &qs);
    }

    #[test]
    fn k3_padded_to_4_mixes_identity_global_per_term_and_inert() {
        let inv = random_index(7, 400, 12);
        let grid = GridIndex::from_inverted(inv.clone()).unwrap();
        let cbs = codebooks(&grid);
        assert!(
            cbs.iter().any(|c| !c.local.is_empty()),
            "fixture should exercise per-term codebooks"
        );
        let qs = random_queries(11, 40, 12);
        let slots = [Slot::Identity, Slot::Quant(&cbs[5]), Slot::Quant(&cbs[1])];
        check(&inv, &grid, &slots, &qs);
        let with_inert = [Slot::Identity, Slot::Inert, Slot::Quant(&cbs[6])];
        check(&inv, &grid, &with_inert, &qs);
    }

    #[test]
    fn k16_every_codebook_random_indexes_default_and_single_thread_pools() {
        for seed in [3u64, 99] {
            let inv = random_index(seed, 300, 10);
            let grid = GridIndex::from_inverted(inv.clone()).unwrap();
            let cbs = codebooks(&grid);
            let qs = random_queries(seed + 1, 25, 10);
            let mut slots: Vec<Slot<'_>> = vec![Slot::Identity];
            for i in 0..14 {
                slots.push(if i % 5 == 4 {
                    Slot::Inert
                } else {
                    Slot::Quant(&cbs[i % cbs.len()])
                });
            }
            slots.push(Slot::Quant(&cbs[0])); // 16 slots
            assert_eq!(slots.len(), 16);
            check(&inv, &grid, &slots, &qs);
            // One worker handles every query in turn: the accumulator / touched list are reused
            // across consecutive queries (including empty and OOV ones).
            one_thread(|| check(&inv, &grid, &slots, &qs));
        }
    }

    #[test]
    fn k8_and_slot_count_dispatch() {
        let inv = random_index(5, 200, 8);
        let grid = GridIndex::from_inverted(inv.clone()).unwrap();
        let cbs = codebooks(&grid);
        let qs = random_queries(8, 15, 8);
        for n in 1..=16usize {
            let mut slots = vec![Slot::Identity];
            slots.extend((1..n).map(|i| Slot::Quant(&cbs[i % cbs.len()])));
            let got = grid_batch_search_dyn(&grid, &slots, &qs, 10).unwrap();
            assert_eq!(got.len(), n);
        }
        let too_many: Vec<Slot<'_>> = (0..17).map(|_| Slot::Identity).collect();
        assert!(grid_batch_search_dyn(&grid, &too_many, &qs, 10).is_err());
        assert!(grid_batch_search_dyn(&grid, &[], &qs, 10).is_err());
        // Direct const-generic entry point; K = 8 with trailing inert slots.
        let slots: [Slot<'_>; 8] = std::array::from_fn(|j| match j {
            0 => Slot::Identity,
            1 => Slot::Quant(&cbs[2]),
            _ => Slot::Inert,
        });
        let direct = grid_batch_search::<8>(&grid, &slots, &qs, 10).unwrap();
        let via_dyn = grid_batch_search_dyn(&grid, &slots[..2], &qs, 10).unwrap();
        for (qi, row) in direct.iter().enumerate() {
            same(&row[0].top, &via_dyn[0][qi].top, "identity");
            same(&row[1].top, &via_dyn[1][qi].top, "quant");
        }
        assert!(grid_batch_search::<3>(&grid, &[Slot::Identity; 3], &qs, 10).is_err());
    }

    #[test]
    fn slot_zero_must_be_identity_and_identity_lut_must_be_positive() {
        let inv = toy();
        let grid = GridIndex::from_inverted(inv).unwrap();
        let cbs = codebooks(&grid);
        let mut qs = QuerySet::new();
        qs.push("a", [(0, 1.0)]);
        let err = grid_batch_search_dyn(&grid, &[Slot::Quant(&cbs[0]), Slot::Identity], &qs, 5)
            .unwrap_err();
        assert!(err.to_string().contains("slot 0"), "{err}");
        assert!(grid_batch_search_dyn(&grid, &[Slot::Inert, Slot::Identity], &qs, 5).is_err());

        // wq * value underflows to 0 -> error rather than silently losing the touched list.
        let tiny = GridIndex::from_inverted(invert(&ForwardCsr::from_docs(
            &[vec![(0, 1e-20f32)], vec![(0, 2e-20)]],
            1,
        )))
        .unwrap();
        let mut q = QuerySet::new();
        q.push("u", [(0, 1e-30f32)]);
        let err = grid_batch_search_dyn(&tiny, &[Slot::Identity, Slot::Inert], &q, 5).unwrap_err();
        assert!(err.to_string().contains("must be finite and > 0"), "{err}");
    }

    #[test]
    fn identity_slot_matches_exhaustive_on_raw_index() {
        let inv = random_index(21, 500, 14);
        let grid = GridIndex::from_inverted(inv.clone()).unwrap();
        let qs = random_queries(22, 60, 14);
        for k in [0, 1, 10, 1000] {
            let want = exhaustive_search(&inv, &qs, k);
            let got = grid_batch_search_dyn(&grid, &[Slot::Identity, Slot::Inert], &qs, k).unwrap();
            for (qi, w) in want.iter().enumerate() {
                same(&got[0][qi].top, &w.top, &format!("q{qi} k={k}"));
            }
        }
    }

    #[test]
    fn score_codes_is_bit_identical_to_dequantized_exhaustive() {
        for (inv, nterms) in [(toy(), 5u32), (random_index(31, 300, 10), 10)] {
            let grid = GridIndex::from_inverted(inv.clone()).unwrap();
            let cbs = codebooks(&grid);
            let qs = random_queries(32, 30, nterms);
            for cb in &cbs {
                let codes = materialize_codes(&grid, cb);
                let deq = dequantize(&inv, cb);
                // The codes decode to exactly the dequantized weights.
                for t in 0..grid.num_terms() {
                    let (lo, hi) = (
                        grid.offsets[t as usize] as usize,
                        grid.offsets[t as usize + 1] as usize,
                    );
                    for (&c, w) in codes[lo..hi].iter().zip(&deq.weights[lo..hi]) {
                        assert_eq!(cb.get(t).decode(c).to_bits(), w.to_bits());
                    }
                }
                for k in [0, 1, 10, 1000] {
                    let want = exhaustive_search(&deq, &qs, k);
                    let got = score_codes(
                        grid.num_docs,
                        &grid.docids,
                        &codes,
                        &grid.offsets,
                        cb,
                        &qs,
                        k,
                    )
                    .unwrap();
                    for (qi, w) in want.iter().enumerate() {
                        same(&got[qi].top, &w.top, &format!("q{qi} k={k}"));
                        assert_eq!(got[qi].postings_visited, w.postings_visited);
                    }
                    // ... and to the batched scorer.
                    let batched =
                        grid_batch_search_dyn(&grid, &[Slot::Identity, Slot::Quant(cb)], &qs, k)
                            .unwrap();
                    for (qi, w) in want.iter().enumerate() {
                        same(&batched[1][qi].top, &w.top, &format!("batched q{qi} k={k}"));
                    }
                }
            }
        }
    }

    #[test]
    fn score_codes_rejects_inconsistent_input() {
        let inv = toy();
        let grid = GridIndex::from_inverted(inv).unwrap();
        let cb = &codebooks(&grid)[2]; // 2-bit k-means: at most 4 points
        let mut codes = materialize_codes(&grid, cb);
        let mut qs = QuerySet::new();
        qs.push("a", [(0, 1.0)]);
        assert!(
            score_codes(
                grid.num_docs,
                &grid.docids,
                &codes[1..],
                &grid.offsets,
                cb,
                &qs,
                3
            )
            .is_err()
        );
        let lo = grid.offsets[0] as usize;
        codes[lo] = 200;
        assert!(
            score_codes(
                grid.num_docs,
                &grid.docids,
                &codes,
                &grid.offsets,
                cb,
                &qs,
                3
            )
            .is_err()
        );
    }

    #[test]
    fn score_codes_validates_offsets_and_docids_without_panicking() {
        let cb =
            TermCodebooks::global_only(quantize::Codebook::new(vec![1.0, 2.0], vec![1.5]).unwrap());
        let mut qs = QuerySet::new();
        qs.push("a", [(0, 1.0), (1, 1.0)]);
        let run = |num_docs: u32, docs: &[u32], codes: &[u8], offs: &[u64]| {
            score_codes(num_docs, docs, codes, offs, &cb, &qs, 5)
        };
        // Well-formed: two terms over three postings.
        assert!(run(4, &[0, 1, 2], &[0, 1, 1], &[0, 2, 3]).is_ok());
        // Decreasing offsets (used to panic on the slice), a leading non-zero offset (used to
        // drop postings silently), a short or long tail, empty offsets, bad doc ids.
        assert!(run(4, &[0, 1, 2], &[0, 1, 1], &[0, 2, 1, 3]).is_err());
        assert!(run(4, &[0, 1, 2], &[0, 1, 1], &[0, 2, 1]).is_err());
        assert!(run(4, &[0, 1], &[0, 1], &[1, 1, 2]).is_err());
        assert!(run(4, &[0, 1, 2], &[0, 1, 1], &[0, 2, 2]).is_err());
        assert!(run(4, &[0, 1, 2], &[0, 1, 1], &[0, 2, 4]).is_err());
        assert!(run(4, &[0, 1, 2], &[0, 1, 1], &[]).is_err());
        assert!(run(2, &[0, 1, 2], &[0, 1, 1], &[0, 2, 3]).is_err()); // doc 2 >= num_docs 2
        assert!(run(4, &[0, 1, 2], &[0, 1], &[0, 2, 3]).is_err());
    }

    #[test]
    fn inert_slots_and_untouched_queries_retain_no_capacity() {
        let inv = random_index(41, 300, 10);
        let grid = GridIndex::from_inverted(inv).unwrap();
        let cbs = codebooks(&grid);
        let mut qs = random_queries(42, 10, 10);
        qs.push("oov2", [(77, 1.0)]);
        let slots = [
            Slot::Identity,
            Slot::Inert,
            Slot::Quant(&cbs[0]),
            Slot::Inert,
        ];
        let got = grid_batch_search_dyn(&grid, &slots, &qs, 1000).unwrap();
        for (qi, _) in qs.terms.iter().enumerate() {
            assert_eq!(got[1][qi].top.capacity(), 0, "inert slot, query {qi}");
            assert_eq!(got[3][qi].top.capacity(), 0, "inert slot, query {qi}");
            for slot in [0, 2] {
                let r = &got[slot][qi];
                assert_eq!(r.top.capacity(), r.top.len(), "slot {slot} query {qi}");
            }
        }
        assert_eq!(got[0].last().unwrap().top.capacity(), 0);
    }

    #[test]
    fn identity_lut_rejects_overflow_to_infinity() {
        let g = GridIndex::from_inverted(invert(&ForwardCsr::from_docs(
            &[vec![(0, 1e30f32)], vec![(0, 2e30)]],
            1,
        )))
        .unwrap();
        let mut q = QuerySet::new();
        q.push("big", [(0, 1e30f32)]); // 1e60 overflows f32 -> +inf
        let err = grid_batch_search_dyn(&g, &[Slot::Identity, Slot::Inert], &q, 5).unwrap_err();
        assert!(err.to_string().contains("finite"), "{err}");
    }
}
