//! Canonical ranking order.
//!
//! `trec_eval` ignores the rank column of a run file: it re-sorts each query's documents by
//! score descending and breaks *exact* score ties by docno string, **descending**, in
//! `strcmp` order. Because our docnos are decimal passage ids, "10" < "9" in that order.
//! Every component (top-k heaps, run writers, oracles) uses [`rank_cmp`] so that our notion of
//! "rank r" equals `trec_eval`'s.

use crate::DocId;
use std::cmp::Ordering;

/// A document with its retrieval score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoredDoc {
    pub doc: DocId,
    pub score: f32,
}

/// Writes the decimal digits of `n` right-aligned into `buf`, returning the used suffix.
fn decimal_digits(mut n: u32, buf: &mut [u8; 10]) -> &[u8] {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    &buf[i..]
}

/// Compares the *decimal string representations* of two doc ids in `strcmp` order
/// (byte-wise lexicographic; a proper prefix sorts first), without allocating.
///
/// `docno_lex_cmp(9, 10) == Greater` because `"9" > "10"`.
pub fn docno_lex_cmp(a: DocId, b: DocId) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    let (mut ba, mut bb) = ([0u8; 10], [0u8; 10]);
    decimal_digits(a, &mut ba).cmp(decimal_digits(b, &mut bb))
}

/// Strict total order on results: `Less` means "ranks earlier".
///
/// Score descending (`f32::total_cmp`), then docno string descending (`trec_eval` tie rule).
pub fn rank_cmp(a: &ScoredDoc, b: &ScoredDoc) -> Ordering {
    debug_assert!(
        !a.score.is_nan() && !b.score.is_nan(),
        "NaN score in ranking"
    );
    b.score
        .total_cmp(&a.score)
        .then_with(|| docno_lex_cmp(b.doc, a.doc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lex_order_is_string_order() {
        assert_eq!(docno_lex_cmp(9, 10), Ordering::Greater);
        assert_eq!(docno_lex_cmp(10, 9), Ordering::Less);
        assert_eq!(docno_lex_cmp(5, 5), Ordering::Equal);
        assert_eq!(docno_lex_cmp(1, 10), Ordering::Less); // proper prefix first
        assert_eq!(docno_lex_cmp(u32::MAX, 0), Ordering::Greater);
        assert_eq!(docno_lex_cmp(0, 0), Ordering::Equal);
    }

    #[test]
    fn lex_matches_reference_on_many_pairs() {
        let vals = [
            0u32,
            1,
            2,
            9,
            10,
            11,
            19,
            20,
            99,
            100,
            101,
            999,
            1000,
            12345,
            123456,
            5157705,
            8841822,
            99999999,
            1_000_000_000,
            u32::MAX,
        ];
        for &a in &vals {
            for &b in &vals {
                assert_eq!(
                    docno_lex_cmp(a, b),
                    a.to_string().cmp(&b.to_string()),
                    "{a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn rank_cmp_orders_by_score_then_docno_desc() {
        let hi = ScoredDoc { doc: 1, score: 2.0 };
        let lo = ScoredDoc { doc: 1, score: 1.0 };
        assert_eq!(rank_cmp(&hi, &lo), Ordering::Less);
        assert_eq!(rank_cmp(&lo, &hi), Ordering::Greater);
        // Equal scores: docno "9" outranks "10" (descending string order).
        let a = ScoredDoc { doc: 9, score: 1.0 };
        let b = ScoredDoc {
            doc: 10,
            score: 1.0,
        };
        assert_eq!(rank_cmp(&a, &b), Ordering::Less);
        assert_eq!(rank_cmp(&a, &a), Ordering::Equal);
    }

    #[test]
    fn rank_cmp_sort_matches_reference() {
        // Deterministic pseudo-random data with many exact ties.
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut docs: Vec<ScoredDoc> = (0..500)
            .map(|_| ScoredDoc {
                doc: (next() % 2000) as u32, // duplicate docs allowed
                score: (next() % 5) as f32 * 0.5,
            })
            .collect();
        let mut reference = docs.clone();
        reference.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap()
                .then_with(|| b.doc.to_string().cmp(&a.doc.to_string()))
        });
        docs.sort_by(rank_cmp);
        assert_eq!(docs, reference);
        for w in docs.windows(2) {
            assert!(rank_cmp(&w[0], &w[1]) != Ordering::Greater);
            assert!(!w[0].score.is_nan());
        }
    }
}
