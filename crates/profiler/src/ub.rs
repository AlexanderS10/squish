//! Query-side diagnostics: upper-bound (MaxScore) tightness against an oracle run, and the
//! analytical query cost `Cost(q) = sum_{t in q} |I_t|`.
//!
//! For query `q` each term `t` has the score upper bound `UB_t = w_q(t) * max_t`. Given the
//! oracle's k-th score `s_k` (the threshold a pruning algorithm would converge to) two counts
//! are reported:
//!
//! * **terms below** `s_k`: terms with `UB_t < s_k` individually (the measure in the spec);
//! * **non-essential** terms: the MaxScore definition, the longest prefix of terms in ascending
//!   `UB_t` order whose upper bounds *sum* to less than `s_k`. A document that appears only in
//!   these lists cannot reach the threshold, so they need never drive candidate generation.
//!   This is the stricter (and actually skippable) set.

use crate::stats::{self, Percentile, Summary, percentiles};
use common::{DocId, ScoredDoc, TermId, rank_cmp};
use index::InvertedIndex;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Serialize;

/// Percentiles reported for per-query quantities.
pub const QUERY_PERCENTILES: [f64; 10] =
    [1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 100.0];
/// "Share of total cost from the longest x of the touched lists".
pub const TOP_LIST_FRACTIONS: [f64; 2] = [0.01, 0.1];

/// Relative tolerance between a run score and the score recomputed from the index.
const SCORE_TOLERANCE: f32 = 1e-4;
/// Result ranks whose scores the diagnostics use (and therefore verify).
const USED_RANKS: [usize; 3] = [1, 10, 1000];

/// One posting list of a query.
#[derive(Clone, Copy, Debug)]
pub struct ListBound {
    /// Query weight.
    pub wq: f32,
    /// Largest document weight in the list.
    pub max: f32,
    pub df: u64,
}

impl ListBound {
    /// `UB_t`, rounded exactly like the scorer's per-term contribution (`f32` product), so a
    /// document at the list maximum contributes exactly this value.
    fn ub(&self) -> f64 {
        (self.wq * self.max) as f64
    }
}

/// Relative slack for comparing upper bounds with `f32`-accumulated scores: a sum of `f32`
/// contributions can round above the exact sum of the same contributions by about `n * 2^-24`
/// relative. A bound counts as below a threshold only if `bound * (1 + UB_SLACK) < threshold`,
/// so rounding can never make a list that holds a top-k document look skippable.
const UB_SLACK: f64 = 1e-5;

fn below(bound: f64, theta: f64) -> bool {
    bound * (1.0 + UB_SLACK) < theta
}

/// Non-essential lists at one threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Skippable {
    pub terms: u32,
    pub postings: u64,
}

/// MaxScore non-essential set for threshold `theta`. Lists are taken in ascending upper-bound
/// order (ties: longer list first) while the cumulative bound stays strictly below `theta`
/// (with the rounding slack [`UB_SLACK`]).
pub fn non_essential(lists: &[ListBound], theta: f64) -> Skippable {
    let mut order: Vec<(f64, u64)> = lists.iter().map(|l| (l.ub(), l.df)).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut sum = 0.0;
    let mut out = Skippable {
        terms: 0,
        postings: 0,
    };
    for (ub, df) in order {
        sum += ub;
        if !below(sum, theta) {
            break;
        }
        out.terms += 1;
        out.postings += df;
    }
    out
}

/// One row of `ub_tightness.csv`.
#[derive(Clone, Debug)]
pub struct UbRow {
    pub qid: String,
    /// Query terms with a non-empty posting list.
    pub num_terms: u32,
    pub sum_ub: f64,
    /// k-th largest oracle score; `None` if the query has fewer than k results.
    pub s1: Option<f32>,
    pub s10: Option<f32>,
    pub s1000: Option<f32>,
    pub terms_below_s10: Option<u32>,
    pub nonessential_s10: Option<Skippable>,
    pub nonessential_s1000: Option<Skippable>,
    pub total_postings: u64,
}

impl UbRow {
    fn ratio(&self, s: Option<f32>) -> Option<f64> {
        s.filter(|_| self.sum_ub > 0.0)
            .map(|s| s as f64 / self.sum_ub)
    }

    pub fn s10_over_sum_ub(&self) -> Option<f64> {
        self.ratio(self.s10)
    }

    pub fn s1000_over_sum_ub(&self) -> Option<f64> {
        self.ratio(self.s1000)
    }
}

/// Builds one row; `scores_desc` are the oracle scores of the query, largest first.
pub fn ub_row(qid: &str, lists: &[ListBound], scores_desc: &[f32]) -> UbRow {
    let s = |k: usize| scores_desc.get(k - 1).copied();
    let (s1, s10, s1000) = (s(1), s(10), s(1000));
    UbRow {
        qid: qid.to_owned(),
        num_terms: lists.len() as u32,
        sum_ub: stats::sum_f64(lists.iter().map(ListBound::ub)),
        s1,
        s10,
        s1000,
        terms_below_s10: s10
            .map(|t| lists.iter().filter(|l| below(l.ub(), t as f64)).count() as u32),
        nonessential_s10: s10.map(|t| non_essential(lists, t as f64)),
        nonessential_s1000: s1000.map(|t| non_essential(lists, t as f64)),
        total_postings: lists.iter().map(|l| l.df).sum(),
    }
}

/// Result scores of one query, largest first.
pub fn scores_desc(run: &FxHashMap<String, Vec<ScoredDoc>>, qid: &str) -> Vec<f32> {
    let mut s: Vec<f32> = run
        .get(qid)
        .map_or_else(Vec::new, |r| r.iter().map(|d| d.score).collect());
    s.sort_unstable_by(|a, b| b.total_cmp(a));
    s
}

/// Score of `doc` for a query, accumulated like the exhaustive oracle (`f32`, term-id order).
/// Every term id must be inside the index vocabulary.
pub fn score_doc(idx: &InvertedIndex, terms: &[(TermId, f32)], doc: DocId) -> f32 {
    terms.iter().fold(0.0, |acc, &(t, wq)| {
        let (docs, ws) = idx.list(t);
        match docs.binary_search(&doc) {
            Ok(i) => acc + wq * ws[i],
            Err(_) => acc,
        }
    })
}

/// Guards against a run made from another index or query set: recomputes the scores of the
/// results at the ranks used here. Returns the first `(result, recomputed score)` that differs.
pub fn score_mismatch(
    idx: &InvertedIndex,
    terms: &[(TermId, f32)],
    results: &[ScoredDoc],
) -> Option<(ScoredDoc, f32)> {
    let mut ranked = results.to_vec();
    ranked.sort_unstable_by(rank_cmp);
    USED_RANKS
        .iter()
        .filter_map(|&k| ranked.get(k - 1))
        .map(|&r| (r, score_doc(idx, terms, r.doc)))
        .find(|&(r, s)| (r.score - s).abs() > SCORE_TOLERANCE * s.abs().max(1.0))
}

/// Result of re-running exhaustive top-k search on a sample of queries and comparing it with the
/// supplied run. Score consistency alone (see [`score_mismatch`]) cannot detect a run whose
/// documents are correctly scored but not the true top-k (e.g. an approximate or pruned run), which
/// would understate the thresholds `s10` / `s1000`; this check can.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OracleCheck {
    pub sampled_queries: usize,
    pub k: usize,
    /// Sampled queries whose run top-k (doc ids, in rank order) equals the exhaustive top-k.
    pub identical: usize,
    /// Largest |run score - exhaustive score| over matched positions.
    pub max_abs_score_diff: f64,
}

/// Number of queries re-searched exhaustively by [`oracle_check`].
pub const ORACLE_SAMPLE: usize = 64;

/// Re-runs exhaustive search for every `n/ORACLE_SAMPLE`-th query (deterministic) with the run's
/// depth `k` and requires identical ranked doc lists. Errors on the first mismatch.
pub fn oracle_check(
    idx: &InvertedIndex,
    queries: &common::QuerySet,
    run: &FxHashMap<String, Vec<ScoredDoc>>,
    k: usize,
) -> anyhow::Result<OracleCheck> {
    let n = queries.qids.len();
    let step = n.div_ceil(ORACLE_SAMPLE).max(1);
    let mut sample = common::QuerySet::new();
    for i in (0..n).step_by(step) {
        sample.push(queries.qids[i].clone(), queries.terms[i].iter().copied());
    }
    let exact = query::exhaustive_search(idx, &sample, k);
    let mut out = OracleCheck {
        sampled_queries: sample.qids.len(),
        k,
        ..Default::default()
    };
    for (qid, res) in sample.qids.iter().zip(&exact) {
        let mut ours = run.get(qid).cloned().unwrap_or_default();
        ours.sort_unstable_by(rank_cmp);
        ours.truncate(k);
        let same_docs =
            ours.len() == res.top.len() && ours.iter().zip(&res.top).all(|(a, b)| a.doc == b.doc);
        anyhow::ensure!(
            same_docs,
            "query {qid}: the run's top-{k} differs from exhaustive search over this index \
             (run is not the exact oracle; thresholds s10/s1000 would be wrong)"
        );
        for (a, b) in ours.iter().zip(&res.top) {
            out.max_abs_score_diff = out.max_abs_score_diff.max((a.score - b.score).abs() as f64);
        }
        out.identical += 1;
    }
    Ok(out)
}

/// Distribution of the per-query quantities. Every [`Summary`] covers the queries for which the
/// quantity is defined (see its `count`).
#[derive(Clone, Debug, Serialize)]
pub struct UbSummary {
    pub run_path: String,
    /// Exhaustive re-search of a deterministic query sample; the run must match it exactly.
    pub oracle_check: OracleCheck,
    pub num_queries: usize,
    /// Queries without any line in the run (no results).
    pub queries_missing_from_run: usize,
    pub queries_with_fewer_than_10_results: usize,
    pub queries_with_fewer_than_1000_results: usize,
    pub num_terms: Option<Summary>,
    pub sum_ub: Option<Summary>,
    pub s10_over_sum_ub: Option<Summary>,
    pub s1000_over_sum_ub: Option<Summary>,
    pub terms_below_s10: Option<Summary>,
    pub frac_terms_below_s10: Option<Summary>,
    pub nonessential_terms_s10: Option<Summary>,
    pub frac_nonessential_terms_s10: Option<Summary>,
    pub frac_nonessential_postings_s10: Option<Summary>,
    pub nonessential_terms_s1000: Option<Summary>,
    pub frac_nonessential_terms_s1000: Option<Summary>,
    pub frac_nonessential_postings_s1000: Option<Summary>,
}

pub fn summarize_ub(
    rows: &[UbRow],
    run_path: &str,
    missing: usize,
    oracle_check: OracleCheck,
) -> UbSummary {
    let over = |f: &dyn Fn(&UbRow) -> Option<f64>| -> Option<Summary> {
        stats::summarize(rows.iter().filter_map(f).collect(), &QUERY_PERCENTILES)
    };
    let frac = |num: u64, den: u64| (den > 0).then(|| num as f64 / den as f64);
    UbSummary {
        run_path: run_path.to_owned(),
        oracle_check,
        num_queries: rows.len(),
        queries_missing_from_run: missing,
        queries_with_fewer_than_10_results: rows.iter().filter(|r| r.s10.is_none()).count(),
        queries_with_fewer_than_1000_results: rows.iter().filter(|r| r.s1000.is_none()).count(),
        num_terms: over(&|r| Some(r.num_terms as f64)),
        sum_ub: over(&|r| Some(r.sum_ub)),
        s10_over_sum_ub: over(&UbRow::s10_over_sum_ub),
        s1000_over_sum_ub: over(&UbRow::s1000_over_sum_ub),
        terms_below_s10: over(&|r| r.terms_below_s10.map(f64::from)),
        frac_terms_below_s10: over(&|r| frac(r.terms_below_s10?.into(), r.num_terms.into())),
        nonessential_terms_s10: over(&|r| r.nonessential_s10.map(|s| s.terms as f64)),
        frac_nonessential_terms_s10: over(&|r| {
            frac(r.nonessential_s10?.terms.into(), r.num_terms.into())
        }),
        frac_nonessential_postings_s10: over(&|r| {
            frac(r.nonessential_s10?.postings, r.total_postings)
        }),
        nonessential_terms_s1000: over(&|r| r.nonessential_s1000.map(|s| s.terms as f64)),
        frac_nonessential_terms_s1000: over(&|r| {
            frac(r.nonessential_s1000?.terms.into(), r.num_terms.into())
        }),
        frac_nonessential_postings_s1000: over(&|r| {
            frac(r.nonessential_s1000?.postings, r.total_postings)
        }),
    }
}

/// Cost contributed by the longest lists.
#[derive(Clone, Debug, Serialize)]
pub struct TopLists {
    /// Fraction of the distinct touched lists.
    pub frac_lists: f64,
    pub lists: u64,
    pub shortest_df_among_them: u64,
    pub cost: u64,
    pub share_of_cost: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct QueryCost {
    pub num_queries: usize,
    /// `sum_q sum_{t in q} df_t`.
    pub total: u64,
    pub mean: f64,
    pub min: u64,
    pub percentiles: Vec<Percentile>,
    /// Distinct non-empty lists used by at least one query.
    pub distinct_lists_touched: u64,
    pub top_lists: Vec<TopLists>,
    /// How lists of equal length straddling a top-x% cut-off are chosen.
    pub top_lists_tie_policy: &'static str,
}

/// `per_query[i]` = cost of query `i`; `touched` = `(df, qf)` of every distinct list used by a
/// query.
pub fn query_cost(per_query: &[u64], mut touched: Vec<(u64, u64)>) -> QueryCost {
    let mut sorted: Vec<f64> = per_query.iter().map(|&c| c as f64).collect();
    sorted.sort_unstable_by(f64::total_cmp);
    let total: u64 = per_query.iter().sum();
    // Longest first; lists of equal length are interchangeable for every reported number
    // except through qf, so order those by qf for determinism.
    touched.par_sort_unstable_by(|a, b| b.cmp(a));
    let top_lists = if touched.is_empty() {
        Vec::new()
    } else {
        TOP_LIST_FRACTIONS
            .iter()
            .map(|&f| {
                let k = stats::nearest_rank(f * 100.0, touched.len() as u64) as usize;
                let cost: u64 = touched[..k].iter().map(|&(df, qf)| df * qf).sum();
                TopLists {
                    frac_lists: f,
                    lists: k as u64,
                    shortest_df_among_them: touched[k - 1].0,
                    cost,
                    share_of_cost: cost as f64 / total.max(1) as f64,
                }
            })
            .collect()
    };
    QueryCost {
        num_queries: per_query.len(),
        total,
        mean: total as f64 / per_query.len().max(1) as f64,
        min: per_query.iter().copied().min().unwrap_or(0),
        percentiles: percentiles(&sorted, &QUERY_PERCENTILES),
        distinct_lists_touched: touched.len() as u64,
        top_lists,
        top_lists_tie_policy: "lists sorted by (df desc, qf desc); equal-df lists at the cut-off \
            are taken in descending qf order, an upper bound on their cost share",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lb(wq: f32, max: f32, df: u64) -> ListBound {
        ListBound { wq, max, df }
    }

    #[test]
    fn tightness_math() {
        // Upper bounds 1, 2, 3 (as 0.5*2, 1*2, 2*1.5).
        let lists = [lb(2.0, 1.5, 10), lb(0.5, 2.0, 1000), lb(1.0, 2.0, 100)];
        let scores: Vec<f32> = [5.0, 4.0]
            .into_iter()
            .chain(std::iter::repeat_n(3.5, 8))
            .collect();
        let r = ub_row("7", &lists, &scores);
        assert_eq!(r.num_terms, 3);
        assert_eq!(r.sum_ub, 6.0);
        assert_eq!((r.s1, r.s10, r.s1000), (Some(5.0), Some(3.5), None));
        assert_eq!(r.s10_over_sum_ub(), Some(3.5 / 6.0));
        assert_eq!(r.s1000_over_sum_ub(), None);
        assert_eq!(r.total_postings, 1110);
        // Individually all three bounds are below 3.5 ...
        assert_eq!(r.terms_below_s10, Some(3));
        // ... but only UB 1 and 2 (sum 3 < 3.5) are non-essential together.
        assert_eq!(
            r.nonessential_s10,
            Some(Skippable {
                terms: 2,
                postings: 1100
            })
        );
        assert_eq!(r.nonessential_s1000, None);
    }

    #[test]
    fn non_essential_boundaries() {
        let lists = [lb(1.0, 1.0, 5), lb(1.0, 2.0, 7)];
        // Strictly below the threshold: a cumulative bound equal to theta stays essential.
        assert_eq!(non_essential(&lists, 1.0).terms, 0);
        assert_eq!(non_essential(&lists, 1.5).terms, 1);
        assert_eq!(non_essential(&lists, 3.0).terms, 1);
        assert_eq!(non_essential(&lists, 3.5).terms, 2);
        assert_eq!(non_essential(&[], 1.0).terms, 0);
        // Equal bounds: the longer list is skipped first.
        let tied = [lb(1.0, 1.0, 5), lb(1.0, 1.0, 50)];
        assert_eq!(non_essential(&tied, 1.5).postings, 50);
    }

    #[test]
    fn f32_rounded_scores_never_make_a_top_list_skippable() {
        // Ten documents at the list maximum score `0.3f32 * 0.7f32`, which is above the f64
        // product of the same operands. The list holds the top-10, so it must stay essential.
        let l = [lb(0.3, 0.7, 1000)];
        let s10 = 0.3f32 * 0.7f32;
        assert!(s10 as f64 > 0.3f32 as f64 * 0.7f32 as f64);
        let r = ub_row("q", &l, &[s10; 10]);
        assert_eq!(r.terms_below_s10, Some(0));
        assert_eq!(r.nonessential_s10.unwrap().terms, 0);
        assert!(r.s10_over_sum_ub().unwrap() <= 1.0);
        // f32 accumulation over several terms may also round above the f64 sum: the slack
        // keeps a threshold within rounding of the bound essential.
        let two = [lb(1.0, 0.1, 5), lb(1.0, 0.2, 7)];
        let sum = 0.1f32 as f64 + 0.2f32 as f64;
        assert_eq!(non_essential(&two, sum * (1.0 + 1e-7)).terms, 1);
    }

    #[test]
    fn missing_results() {
        let r = ub_row("q", &[lb(1.0, 1.0, 3)], &[]);
        assert_eq!((r.s1, r.s10, r.terms_below_s10), (None, None, None));
        let empty = ub_row("e", &[], &[]);
        assert_eq!((empty.sum_ub, empty.total_postings), (0.0, 0));
        assert!(empty.sum_ub.is_sign_positive());
        assert_eq!(empty.s10_over_sum_ub(), None);

        let s = summarize_ub(&[r, empty], "run", 2, OracleCheck::default());
        assert_eq!(s.queries_with_fewer_than_10_results, 2);
        assert!(s.s10_over_sum_ub.is_none());
        assert_eq!(s.num_terms.unwrap().mean, 0.5);
    }

    #[test]
    fn run_scores_are_verified_against_the_index() {
        // Term 0 in docs 1 and 4, term 1 in docs 4 and 7.
        let idx = InvertedIndex {
            num_docs: 8,
            offsets: vec![0, 2, 4],
            docids: vec![1, 4, 4, 7],
            weights: vec![1.0, 2.0, 3.0, 0.5],
        };
        let q = [(0, 2.0), (1, 1.0)];
        assert_eq!(score_doc(&idx, &q, 4), 7.0);
        assert_eq!(score_doc(&idx, &q, 7), 0.5);
        assert_eq!(score_doc(&idx, &q, 0), 0.0);
        let res = |doc, score| ScoredDoc { doc, score };
        let good = [res(4, 7.0), res(1, 2.0), res(7, 0.5)];
        assert_eq!(score_mismatch(&idx, &q, &good), None);
        assert_eq!(score_mismatch(&idx, &q, &[]), None);
        // Scores that are too low are caught as well as scores that are too high.
        for wrong in [3.5, 70.0] {
            let found = score_mismatch(&idx, &q, &[res(4, wrong)]);
            assert_eq!(found, Some((res(4, wrong), 7.0)));
        }
    }

    #[test]
    fn oracle_check_rejects_correctly_scored_non_top_runs() {
        // Same toy index: scores are doc4 = 7.0, doc1 = 2.0, doc7 = 0.5.
        let idx = InvertedIndex {
            num_docs: 8,
            offsets: vec![0, 2, 4],
            docids: vec![1, 4, 4, 7],
            weights: vec![1.0, 2.0, 3.0, 0.5],
        };
        let mut qs = common::QuerySet::new();
        qs.push("q", [(0, 2.0), (1, 1.0)]);
        let res = |doc, score| ScoredDoc { doc, score };
        let mut run = FxHashMap::default();
        run.insert("q".to_owned(), vec![res(4, 7.0), res(1, 2.0)]);
        let ok = oracle_check(&idx, &qs, &run, 2).unwrap();
        assert_eq!((ok.sampled_queries, ok.identical, ok.k), (1, 1, 2));
        assert_eq!(ok.max_abs_score_diff, 0.0);
        // Every score is correct, so `score_mismatch` passes, but doc 1 (the true rank 2) is
        // missing: an approximate run. The oracle check must reject it.
        let approx = vec![res(4, 7.0), res(7, 0.5)];
        assert_eq!(score_mismatch(&idx, &[(0, 2.0), (1, 1.0)], &approx), None);
        run.insert("q".to_owned(), approx);
        assert!(oracle_check(&idx, &qs, &run, 2).is_err());
    }

    #[test]
    fn scores_are_sorted_descending() {
        let mut run = FxHashMap::default();
        run.insert(
            "q".to_owned(),
            [1.0, 3.0, 2.0]
                .iter()
                .map(|&score| ScoredDoc { doc: 0, score })
                .collect(),
        );
        assert_eq!(scores_desc(&run, "q"), [3.0, 2.0, 1.0]);
        assert!(scores_desc(&run, "other").is_empty());
    }

    #[test]
    fn cost_and_top_list_shares() {
        // 20 touched lists: one of df 1000 used twice, 19 of df 10 used once.
        let mut touched = vec![(10u64, 1u64); 19];
        touched.insert(7, (1000, 2));
        let per_query = [1000, 1010, 180];
        let c = query_cost(&per_query, touched);
        assert_eq!((c.total, c.min, c.distinct_lists_touched), (2190, 180, 20));
        assert_eq!(c.mean, 730.0);
        let p50 = c.percentiles.iter().find(|p| p.p == 50.0).unwrap();
        assert_eq!(p50.value, 1000.0);
        // ceil(1% of 20) = 1 list, ceil(10% of 20) = 2 lists.
        assert_eq!((c.top_lists[0].lists, c.top_lists[0].cost), (1, 2000));
        assert_eq!((c.top_lists[1].lists, c.top_lists[1].cost), (2, 2010));
        assert_eq!(c.top_lists[1].shortest_df_among_them, 10);
        assert!((c.top_lists[0].share_of_cost - 2000.0 / 2190.0).abs() < 1e-12);
        let empty = query_cost(&[], Vec::new());
        assert!(empty.top_lists.is_empty() && empty.percentiles.is_empty());
    }
}
