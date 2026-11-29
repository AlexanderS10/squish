//! Exhaustive term-at-a-time (TAAT) search.
//!
//! For each query, in **TermId order**, every posting of every query term is added to a dense
//! per-worker `f32` accumulator (`acc[d] += w_q * w_d`), so the floating-point summation order is
//! identical on every run and thread count. Then `acc` is scanned once; documents with
//! `acc[d] > 0` compete for the top-k in a bounded heap ordered by [`common::rank_cmp`], so
//! the output order is exactly `trec_eval`'s (score descending, ties by decimal docno descending).

use common::{QuerySet, ScoredDoc, rank_cmp};
use index::InvertedIndex;
use rayon::prelude::*;
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

/// Result for one query.
#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    /// At most `k` documents sorted by `rank_cmp`.
    pub top: Vec<ScoredDoc>,
    /// Total length of the posting lists processed.
    pub postings_visited: u64,
    /// Wall time of this query on its worker, in microseconds.
    pub micros: u64,
}

/// Heap entry ordered by `rank_cmp`, so the max-heap root is the *worst* kept document.
struct Ranked(ScoredDoc);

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
    fn cmp(&self, o: &Self) -> Ordering {
        rank_cmp(&self.0, &o.0)
    }
}

/// Top-k of the positive entries of `acc`, sorted by `rank_cmp`.
fn top_k(acc: &[f32], k: usize) -> Vec<ScoredDoc> {
    if k == 0 {
        return Vec::new();
    }
    let mut heap: BinaryHeap<Ranked> = BinaryHeap::with_capacity(k + 1);
    // Scores below `thr` can never enter once the heap is full (equal scores still can, by tie
    // rule), so test the cheap float comparison first.
    let mut thr = 0.0f32;
    for (d, &s) in acc.iter().enumerate() {
        if s > 0.0 && s >= thr {
            let cand = ScoredDoc {
                doc: d as u32,
                score: s,
            };
            if heap.len() < k {
                heap.push(Ranked(cand));
                if heap.len() == k {
                    thr = heap.peek().unwrap().0.score;
                }
            } else if rank_cmp(&cand, &heap.peek().unwrap().0) == Ordering::Less {
                heap.pop();
                heap.push(Ranked(cand));
                thr = heap.peek().unwrap().0.score;
            }
        }
    }
    let mut v: Vec<ScoredDoc> = heap.into_iter().map(|r| r.0).collect();
    v.sort_by(rank_cmp);
    v
}

/// Exact top-`k` retrieval for every query (parallel over queries). Query terms with ids
/// `>= index.num_terms()` are ignored (callers validate ids beforehand).
pub fn exhaustive_search(index: &InvertedIndex, queries: &QuerySet, k: usize) -> Vec<SearchResult> {
    let n = index.num_docs as usize;
    let v = index.num_terms();
    queries
        .terms
        .par_iter()
        .map_init(
            || vec![0f32; n],
            |acc, qterms| {
                let t0 = Instant::now();
                let mut visited = 0u64;
                for &(t, wq) in qterms {
                    if t >= v {
                        continue;
                    }
                    let (docs, ws) = index.list(t);
                    visited += docs.len() as u64;
                    for (&d, &w) in docs.iter().zip(ws) {
                        acc[d as usize] += wq * w;
                    }
                }
                // Nothing was accumulated: skip the full scan and re-zero.
                let top = if visited == 0 {
                    Vec::new()
                } else {
                    let top = top_k(acc, k);
                    acc.fill(0.0);
                    top
                };
                SearchResult {
                    top,
                    postings_visited: visited,
                    micros: t0.elapsed().as_micros() as u64,
                }
            },
        )
        .collect()
}

/// Aggregate statistics of a search run (serialized into `results/*.search.json`).
#[derive(Clone, Debug, Default, Serialize)]
pub struct SearchStats {
    pub num_queries: usize,
    pub empty_queries: usize,
    pub total_postings_visited: u64,
    pub mean_postings_visited: f64,
    pub wall_seconds: f64,
    pub mean_query_micros: f64,
    pub median_query_micros: f64,
    pub p99_query_micros: f64,
}

/// Summarizes per-query results (`empty` = number of queries without terms).
pub fn summarize(results: &[SearchResult], empty: usize, wall_seconds: f64) -> SearchStats {
    let n = results.len();
    let total: u64 = results.iter().map(|r| r.postings_visited).sum();
    let mut us: Vec<u64> = results.iter().map(|r| r.micros).collect();
    us.sort_unstable();
    let pct = |p: f64| -> f64 {
        if us.is_empty() {
            return 0.0;
        }
        let i = ((us.len() as f64 * p).ceil() as usize).clamp(1, us.len()) - 1;
        us[i] as f64
    };
    SearchStats {
        num_queries: n,
        empty_queries: empty,
        total_postings_visited: total,
        mean_postings_visited: total as f64 / n.max(1) as f64,
        wall_seconds,
        mean_query_micros: us.iter().sum::<u64>() as f64 / n.max(1) as f64,
        median_query_micros: pct(0.5),
        p99_query_micros: pct(0.99),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use index::{ForwardCsr, invert};

    fn toy() -> (InvertedIndex, ForwardCsr) {
        // 12 docs over 4 terms; weights chosen so that many scores tie exactly.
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
        let f = ForwardCsr::from_docs(&docs, 4);
        (invert(&f), f)
    }

    fn brute(f: &ForwardCsr, q: &[(u32, f32)], k: usize) -> Vec<ScoredDoc> {
        let mut out = Vec::new();
        for d in 0..f.doc_offsets.len() - 1 {
            let mut s = 0f32;
            // same accumulation order as the engine: query terms ascending, then postings
            for &(t, wq) in q {
                for i in f.doc_offsets[d] as usize..f.doc_offsets[d + 1] as usize {
                    if f.terms[i] == t {
                        s += wq * f.weights[i];
                    }
                }
            }
            if s > 0.0 {
                out.push(ScoredDoc {
                    doc: d as u32,
                    score: s,
                });
            }
        }
        out.sort_by(rank_cmp);
        out.truncate(k);
        out
    }

    #[test]
    fn matches_bruteforce_including_ties() {
        let (idx, f) = toy();
        let mut qs = QuerySet::new();
        qs.push("a", [(0, 1.0), (1, 1.0)]);
        qs.push("b", [(0, 1.0)]);
        qs.push("c", [(3, 2.0), (2, 1.0), (0, 0.5)]);
        qs.push("empty", []);
        qs.push("oov", [(99, 1.0)]);
        for k in [0, 1, 3, 5, 100] {
            let res = exhaustive_search(&idx, &qs, k);
            for (i, r) in res.iter().enumerate() {
                assert_eq!(r.top, brute(&f, &qs.terms[i], k), "query {i} k={k}");
            }
        }
        // Spot-check the tie rule: query "a" gives score 2.0 to docs 0,3,8,11,... ranked by
        // docno string descending: "9" > "8" > "5" > "3" > "2" > "11" > "10" > "1" > "0".
        let res = exhaustive_search(&idx, &qs, 100);
        let tied: Vec<u32> = res[0]
            .top
            .iter()
            .take_while(|s| s.score == 2.0)
            .map(|s| s.doc)
            .collect();
        assert_eq!(tied, [9, 8, 5, 3, 2, 11, 10, 1, 0]);
        assert_eq!(res[0].postings_visited, 7 + 6); // df(t0)=7, df(t1)=6
        assert_eq!(res[3].top.len(), 0);
        assert_eq!(res[4].postings_visited, 0);
    }

    #[test]
    fn deterministic_across_runs_and_summary() {
        let (idx, _) = toy();
        let mut qs = QuerySet::new();
        for i in 0..50 {
            qs.push(
                format!("q{i}"),
                [(i % 4, 1.0 + (i % 3) as f32), ((i + 1) % 4, 0.7)],
            );
        }
        let a = exhaustive_search(&idx, &qs, 4);
        let b = exhaustive_search(&idx, &qs, 4);
        assert!(a.iter().zip(&b).all(|(x, y)| x.top == y.top));
        let s = summarize(&a, 0, 0.5);
        assert_eq!(s.num_queries, 50);
        assert!(s.p99_query_micros >= s.median_query_micros);
        assert_eq!(summarize(&[], 0, 0.0).num_queries, 0);
    }
}
