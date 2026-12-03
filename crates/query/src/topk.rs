//! Bounded top-k selection shared by every scorer.
//!
//! [`TopKOf`] keeps the `k` best candidates under [`common::rank_cmp`]'s rule (score descending,
//! exact ties by decimal docno string descending, i.e. `trec_eval`'s order). That order is a
//! strict total order on distinct documents, so the kept set and the sorted output do **not**
//! depend on the order in which candidates are offered: the exhaustive scan, the batched scorer's
//! touched-document pass, the reference scorer and MaxScore all produce identical lists. Ties are
//! decided by [`common::docno_lex_key`], an integer whose order equals the docno string order.
//!
//! The collector is generic over the score type ([`RankScore`]): `f32` for the float scorers
//! ([`TopK`], Phases 0-2) and `u32` for the fixed-point scorers of Phase 3 ([`TopKU32`]), whose
//! integer scores must never pass through `f32` (it merges integers above `2^24`).

use common::{DocId, ScoredDoc, docno_lex_key, rank_cmp};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt::Debug;

/// A score type the collector can rank: a total order, a zero, and "competes" (`> 0`).
pub trait RankScore: Copy + Debug + PartialEq {
    /// The "untouched document" score; the threshold of a collector that is not yet full.
    const ZERO: Self;
    /// Total order on scores (`f32::total_cmp` for floats).
    fn cmp_score(&self, other: &Self) -> Ordering;
    /// `true` iff the score may compete: `> 0` and not NaN.
    fn competes(&self) -> bool;
}

impl RankScore for f32 {
    const ZERO: Self = 0.0;
    #[inline]
    fn cmp_score(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }
    #[inline]
    fn competes(&self) -> bool {
        *self > 0.0
    }
}

impl RankScore for u32 {
    const ZERO: Self = 0;
    #[inline]
    fn cmp_score(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }
    #[inline]
    fn competes(&self) -> bool {
        *self > 0
    }
}

/// A document with an exact fixed-point (integer) score (see `query::fixed`).
pub type IntScored = ScoredDoc<u32>;

/// [`rank_cmp`] for integer scores: score descending, then docno string descending.
pub fn rank_cmp_u32(a: &IntScored, b: &IntScored) -> Ordering {
    b.score
        .cmp(&a.score)
        .then_with(|| docno_lex_key(b.doc).cmp(&docno_lex_key(a.doc)))
}

/// Heap entry in rank order (`Less` ranks earlier), so the max-heap root is the *worst* kept
/// document. `key` is [`docno_lex_key`] of `doc`: score ties compare as one integer.
#[derive(Clone, Copy)]
struct Ranked<S> {
    score: S,
    key: u64,
    doc: DocId,
}

impl<S: RankScore> PartialEq for Ranked<S> {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl<S: RankScore> Eq for Ranked<S> {}
impl<S: RankScore> PartialOrd for Ranked<S> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl<S: RankScore> Ord for Ranked<S> {
    /// Equal to [`rank_cmp`] on the corresponding documents.
    fn cmp(&self, o: &Self) -> Ordering {
        o.score
            .cmp_score(&self.score)
            .then_with(|| o.key.cmp(&self.key))
    }
}

/// Upper bound on the heap's initial capacity (a huge `k` must not preallocate gigabytes).
const MAX_PREALLOC: usize = 1 << 16;

/// Push-based bounded top-`k` collector, generic over the score type.
pub struct TopKOf<S: RankScore> {
    k: usize,
    heap: BinaryHeap<Ranked<S>>,
    /// Once the heap is full: the score of its worst entry. Candidates with a smaller score can
    /// never enter (equal scores still can, by the docno tie rule).
    thr: S,
}

/// The `f32` collector of Phases 0-2.
pub type TopK = TopKOf<f32>;
/// The fixed-point collector of Phase 3.
pub type TopKU32 = TopKOf<u32>;

impl<S: RankScore> TopKOf<S> {
    /// An empty collector for the `k` best candidates. `k = 0` keeps nothing and allocates
    /// nothing; the heap grows on demand up to `k` entries.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k.min(MAX_PREALLOC)),
            thr: S::ZERO,
        }
    }

    /// Offers one candidate. Only competing scores (`> 0`, not NaN) enter. Cheap score
    /// comparisons come before the heap operations.
    #[inline]
    pub fn offer(&mut self, doc: DocId, score: S) {
        if !self.would_consider(score) {
            return;
        }
        self.offer_keyed(doc, score, docno_lex_key(doc));
    }

    /// `true` if a candidate with this score could enter ([`TopKOf::offer`]'s cheap first test):
    /// `k > 0`, the score competes and is `>=` the current threshold. Callers that want to compute
    /// the docno key lazily ask this first; it never changes which candidates are kept.
    #[inline]
    pub fn would_consider(&self, score: S) -> bool {
        self.k != 0 && score.competes() && score.cmp_score(&self.thr) != Ordering::Less
    }

    /// [`TopKOf::offer`] with the caller-computed `key == docno_lex_key(doc)` (callers that offer
    /// the same document to several collectors compute the key once).
    ///
    /// Contract: `key` MUST equal `docno_lex_key(doc)`. Debug builds assert it; release builds
    /// trust the caller, and a wrong key silently corrupts tie order (never memory safety).
    #[inline]
    pub fn offer_keyed(&mut self, doc: DocId, score: S, key: u64) {
        debug_assert_eq!(key, docno_lex_key(doc));
        if !self.would_consider(score) {
            return;
        }
        let cand = Ranked { score, key, doc };
        if self.heap.len() < self.k {
            self.heap.push(cand);
            if self.heap.len() == self.k {
                self.thr = self.worst_score();
            }
        } else if cand.cmp(self.heap.peek().expect("heap is full")) == Ordering::Less {
            // Replace the root in place (one sift-down); the temporary guard sifts on drop.
            *self.heap.peek_mut().expect("heap is full") = cand;
            self.thr = self.worst_score();
        }
    }

    /// Score of the worst kept candidate (the heap root).
    fn worst_score(&self) -> S {
        self.heap.peek().expect("heap is non-empty").score
    }

    /// The admission threshold once the collector is full (`Some(worst kept score)`), else
    /// `None`: a candidate scoring strictly below it can never enter, one scoring equal to it
    /// still can (docno tie rule). MaxScore prunes only bounds strictly below this value.
    #[inline]
    pub fn full_threshold(&self) -> Option<S> {
        (self.k != 0 && self.heap.len() == self.k).then_some(self.thr)
    }

    /// Empties the collector and sets a new `k`, keeping the heap's allocation (per-query reuse).
    pub fn reset(&mut self, k: usize) {
        self.k = k;
        self.heap.clear();
        self.thr = S::ZERO;
    }

    /// Number of candidates currently kept.
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// `true` if nothing is kept.
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// The kept `(doc, score)` pairs sorted best first, in an exactly sized vector.
    pub fn into_sorted_pairs(self) -> Vec<(DocId, S)> {
        let mut v: Vec<Ranked<S>> = self.heap.into_vec();
        v.sort_unstable();
        v.into_iter().map(|r| (r.doc, r.score)).collect()
    }
}

impl TopKOf<f32> {
    /// The kept candidates sorted by `rank_cmp` (best first), in an exactly sized vector.
    pub fn into_sorted(self) -> Vec<ScoredDoc> {
        let mut v: Vec<ScoredDoc> = Vec::with_capacity(self.heap.len());
        v.extend(self.heap.into_iter().map(|r| ScoredDoc {
            doc: r.doc,
            score: r.score,
        }));
        v.sort_by(rank_cmp);
        v
    }
}

impl TopKOf<u32> {
    /// Like [`TopKOf::into_sorted`] but keeps the collector (and its heap allocation) for reuse;
    /// the collector is left empty.
    pub fn take_sorted(&mut self) -> Vec<IntScored> {
        let mut v: Vec<Ranked<u32>> = Vec::with_capacity(self.heap.len());
        v.extend(self.heap.drain());
        // Ranked's order is the rank order (score desc, docno key desc), keys already cached.
        v.sort_unstable();
        self.thr = 0;
        v.into_iter()
            .map(|r| IntScored {
                doc: r.doc,
                score: r.score,
            })
            .collect()
    }

    /// The kept candidates sorted by [`rank_cmp_u32`] (best first), in an exactly sized vector.
    pub fn into_sorted(self) -> Vec<IntScored> {
        let mut v: Vec<IntScored> = Vec::with_capacity(self.heap.len());
        v.extend(self.heap.into_iter().map(|r| IntScored {
            doc: r.doc,
            score: r.score,
        }));
        v.sort_by(rank_cmp_u32);
        v
    }
}

/// Top-`k` of the positive entries of a dense accumulator (`acc[d]` is the score of doc `d`),
/// sorted by `rank_cmp`.
pub fn top_k_dense(acc: &[f32], k: usize) -> Vec<ScoredDoc> {
    if k == 0 {
        return Vec::new();
    }
    let mut top = TopK::new(k);
    for (d, &s) in acc.iter().enumerate() {
        top.offer(d as DocId, s);
    }
    top.into_sorted()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    fn reference(cands: &[(u32, f32)], k: usize) -> Vec<ScoredDoc> {
        let mut v: Vec<ScoredDoc> = cands
            .iter()
            .filter(|c| c.1 > 0.0)
            .map(|&(doc, score)| ScoredDoc { doc, score })
            .collect();
        v.sort_by(rank_cmp);
        v.truncate(k);
        v
    }

    #[test]
    fn matches_sort_for_any_offer_order_with_many_ties() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        // Distinct docs, scores from a tiny set so that ties dominate.
        let cands: Vec<(u32, f32)> = (0..300u32)
            .map(|d| (d * 7 + 1, (xorshift(&mut x) % 6) as f32 * 0.5))
            .collect();
        for k in [0usize, 1, 2, 7, 50, 299, 300, 1000] {
            let want = reference(&cands, k);
            // Forward, reversed and shuffled offer orders must agree.
            let mut orders: Vec<Vec<(u32, f32)>> = vec![cands.clone()];
            let mut rev = cands.clone();
            rev.reverse();
            orders.push(rev);
            let mut sh = cands.clone();
            for i in (1..sh.len()).rev() {
                let j = (xorshift(&mut x) % (i as u64 + 1)) as usize;
                sh.swap(i, j);
            }
            orders.push(sh);
            for ord in orders {
                let mut t = TopK::new(k);
                for &(d, s) in &ord {
                    t.offer(d, s);
                }
                assert_eq!(t.len(), want.len(), "k={k}");
                assert_eq!(t.is_empty(), want.is_empty());
                assert_eq!(t.into_sorted(), want, "k={k}");
            }
        }
    }

    #[test]
    fn ignores_non_positive_and_nan_and_dense_matches() {
        let mut t = TopK::new(3);
        t.offer(1, 0.0);
        t.offer(2, -1.0);
        t.offer(3, f32::NAN);
        assert!(t.is_empty());
        t.offer(4, 1.0);
        assert_eq!(t.into_sorted(), vec![ScoredDoc { doc: 4, score: 1.0 }]);

        let acc = [0.0, 2.0, 0.0, 2.0, 1.0, 0.0, 2.0];
        let got = top_k_dense(&acc, 2);
        // docno order among the tied 2.0 scores: "6" > "3" > "1".
        assert_eq!(
            got,
            vec![
                ScoredDoc { doc: 6, score: 2.0 },
                ScoredDoc { doc: 3, score: 2.0 }
            ]
        );
        assert!(top_k_dense(&acc, 0).is_empty());
        assert!(top_k_dense(&[0.0; 5], 3).is_empty());
    }

    #[test]
    fn heap_order_is_rank_cmp_across_digit_lengths_and_zero_capacity() {
        // Docs of every decimal length with all-equal scores: the kept set must be the docno
        // string-order maximum, exactly as `rank_cmp` sorts them.
        let docs: Vec<u32> = vec![
            0,
            1,
            9,
            10,
            11,
            19,
            99,
            100,
            101,
            909,
            910,
            1000,
            98765,
            100_000,
            8_841_822,
            4_294_967_295,
            1_000_000_000,
        ];
        for k in 1..=docs.len() {
            let cands: Vec<(u32, f32)> = docs.iter().map(|&d| (d, 1.0)).collect();
            let want = reference(&cands, k);
            let mut t = TopK::new(k);
            for &(d, s) in cands.iter().rev() {
                t.offer(d, s);
            }
            assert_eq!(t.into_sorted(), want, "k={k}");
        }
        // k = 0 never allocates and keeps nothing.
        let mut z = TopK::new(0);
        z.offer(1, 1.0);
        assert!(z.is_empty());
        assert_eq!(z.heap.capacity(), 0);
        assert!(z.into_sorted().is_empty());
        // The sorted output is exactly sized (no retained k-sized capacity).
        let mut t = TopK::new(1000);
        t.offer(3, 1.0);
        assert_eq!(t.into_sorted().capacity(), 1);
    }

    #[test]
    fn would_consider_is_exactly_the_cheap_prefilter_of_offer() {
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        for k in [0usize, 1, 3, 20] {
            let mut t = TopK::new(k);
            for d in 0..400u32 {
                let score = (xorshift(&mut x) % 7) as f32 * 0.5 - 0.5; // includes <= 0
                let before = (t.len(), t.thr);
                let consider = t.would_consider(score);
                t.offer(d, score);
                if !consider {
                    assert_eq!((t.len(), t.thr), before, "k={k} d={d} score={score}");
                }
            }
        }
    }

    #[test]
    fn u32_collector_matches_sort_including_scores_above_2_pow_24() {
        let mut x = 0xDEAD_BEEF_1234_5678u64;
        let base = 1u32 << 24;
        // Scores straddle 2^24 with many exact ties and many +1 neighbours that f32 would merge.
        let cands: Vec<(u32, u32)> = (0..500u32)
            .map(|d| (d * 13 + 3, base + (xorshift(&mut x) % 4) as u32))
            .chain([(7, 0u32), (8, 0)])
            .collect();
        assert_eq!(
            (base as f32),
            ((base + 1) as f32),
            "the f32 merge this guards against"
        );
        for k in [0usize, 1, 5, 64, 499, 1000] {
            let mut want: Vec<IntScored> = cands
                .iter()
                .filter(|c| c.1 > 0)
                .map(|&(doc, score)| IntScored { doc, score })
                .collect();
            want.sort_by(rank_cmp_u32);
            want.truncate(k);
            let mut t = TopKU32::new(k);
            for &(d, s) in cands.iter().rev() {
                t.offer(d, s);
            }
            if k > 0 && want.len() == k {
                assert_eq!(t.full_threshold(), Some(want[k - 1].score));
            } else {
                assert_eq!(t.full_threshold(), None);
            }
            assert_eq!(t.into_sorted(), want, "k={k}");
        }
        // rank_cmp_u32 agrees with rank_cmp where f32 is exact.
        let a = IntScored { doc: 9, score: 5 };
        let b = IntScored { doc: 10, score: 5 };
        let fa = ScoredDoc { doc: 9, score: 5.0 };
        let fb = ScoredDoc {
            doc: 10,
            score: 5.0,
        };
        assert_eq!(rank_cmp_u32(&a, &b), rank_cmp(&fa, &fb));
    }
}
