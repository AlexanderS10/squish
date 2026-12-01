//! Bounded top-k selection shared by every scorer.
//!
//! [`TopK`] keeps the `k` best candidates under [`common::rank_cmp`] (score descending, exact
//! ties by decimal docno string descending, i.e. `trec_eval`'s order). That order is a strict
//! total order on distinct documents, so the kept set and the sorted output do **not** depend on
//! the order in which candidates are offered: the exhaustive scan, the batched scorer's
//! touched-document pass and the reference scorer all produce identical lists. Ties are decided
//! by [`common::docno_lex_key`], an integer whose order equals the docno string order.

use common::{DocId, ScoredDoc, docno_lex_key, rank_cmp};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Heap entry in `rank_cmp` order (`Less` ranks earlier), so the max-heap root is the *worst*
/// kept document. `key` is [`docno_lex_key`] of `doc`: score ties compare as one integer.
#[derive(Clone, Copy)]
struct Ranked {
    score: f32,
    key: u64,
    doc: DocId,
}

impl PartialEq for Ranked {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Ranked {
    /// Equal to [`rank_cmp`] on the corresponding [`ScoredDoc`]s.
    fn cmp(&self, o: &Self) -> Ordering {
        debug_assert!(
            !self.score.is_nan() && !o.score.is_nan(),
            "NaN score in ranking"
        );
        o.score
            .total_cmp(&self.score)
            .then_with(|| o.key.cmp(&self.key))
    }
}

/// Upper bound on the heap's initial capacity (a huge `k` must not preallocate gigabytes).
const MAX_PREALLOC: usize = 1 << 16;

/// Push-based bounded top-`k` collector.
pub struct TopK {
    k: usize,
    heap: BinaryHeap<Ranked>,
    /// Once the heap is full: the score of its worst entry. Candidates with a smaller score can
    /// never enter (equal scores still can, by the docno tie rule).
    thr: f32,
}

impl TopK {
    /// An empty collector for the `k` best candidates. `k = 0` keeps nothing and allocates
    /// nothing; the heap grows on demand up to `k` entries.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k.min(MAX_PREALLOC)),
            thr: 0.0,
        }
    }

    /// Offers one candidate. Only scores `> 0` compete (zero means "document not touched");
    /// NaN never enters. Cheap float comparisons come before the heap operations.
    #[inline]
    pub fn offer(&mut self, doc: DocId, score: f32) {
        if self.k == 0 || !(score > 0.0 && score >= self.thr) {
            return;
        }
        self.offer_keyed(doc, score, docno_lex_key(doc));
    }

    /// `true` if a candidate with this score could enter ([`TopK::offer`]'s cheap first test):
    /// `k > 0`, `score > 0` and `score >=` the current threshold. Callers that want to compute
    /// the docno key lazily ask this first; it never changes which candidates are kept.
    #[inline]
    pub fn would_consider(&self, score: f32) -> bool {
        self.k != 0 && score > 0.0 && score >= self.thr
    }

    /// [`TopK::offer`] with the caller-computed `key == docno_lex_key(doc)` (callers that offer
    /// the same document to several collectors compute the key once).
    ///
    /// Contract: `key` MUST equal `docno_lex_key(doc)`. Debug builds assert it; release builds
    /// trust the caller, and a wrong key silently corrupts tie order (never memory safety).
    #[inline]
    pub fn offer_keyed(&mut self, doc: DocId, score: f32, key: u64) {
        debug_assert_eq!(key, docno_lex_key(doc));
        if self.k == 0 || !(score > 0.0 && score >= self.thr) {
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
    fn worst_score(&self) -> f32 {
        self.heap.peek().expect("heap is non-empty").score
    }

    /// Number of candidates currently kept.
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// `true` if nothing is kept.
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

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
}
