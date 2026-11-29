//! `lsr profile terms`: the shape of every posting list, aggregated by document-frequency
//! stratum, the distribution of term upper bounds (MaxScores), and (with queries and an oracle
//! run) the query-side diagnostics of [`crate::ub`].

use crate::output::{self, Provenance, csv_field, opt};
use crate::stats::{self, Percentile, percentiles, rank_index};
use crate::ub::{self, ListBound, QueryCost, UbRow, UbSummary};
use anyhow::{Context, Result, bail, ensure};
use common::{QuerySet, ScoredDoc, TermId, Vocab};
use index::InvertedIndex;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// Document-frequency strata `[lo, hi)`.
pub const STRATA: [(u64, Option<u64>, &str); 7] = [
    (1, Some(10), "[1,10)"),
    (10, Some(100), "[10,100)"),
    (100, Some(1_000), "[1e2,1e3)"),
    (1_000, Some(10_000), "[1e3,1e4)"),
    (10_000, Some(100_000), "[1e4,1e5)"),
    (100_000, Some(1_000_000), "[1e5,1e6)"),
    (1_000_000, None, "[1e6,inf)"),
];

/// Lists shorter than this are left out of the unweighted MaxScore view.
pub const MAXSCORE_MIN_DF: u64 = 100;

/// Stratum index of a list of length `df >= 1`.
pub fn stratum_of(df: u64) -> usize {
    assert!(df >= 1, "empty lists belong to no stratum");
    STRATA.iter().rposition(|&(lo, _, _)| df >= lo).unwrap()
}

/// Shape of one non-empty posting list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TermRow {
    pub term_id: TermId,
    pub df: u64,
    pub min: f32,
    pub p10: f32,
    pub p50: f32,
    pub p90: f32,
    pub p99: f32,
    pub max: f32,
    pub mean: f64,
    pub sum: f64,
}

impl TermRow {
    pub fn max_over_p99(&self) -> f64 {
        self.max as f64 / self.p99 as f64
    }

    pub fn max_over_median(&self) -> f64 {
        self.max as f64 / self.p50 as f64
    }

    pub fn max_over_mean(&self) -> f64 {
        self.max as f64 / self.mean
    }
}

/// Statistics of one list; `scratch` is a reusable buffer. `weights` must be non-empty.
pub fn term_row(term_id: TermId, weights: &[f32], scratch: &mut Vec<f32>) -> TermRow {
    scratch.clear();
    scratch.extend_from_slice(weights);
    if scratch.len() > (1 << 20) {
        scratch.par_sort_unstable_by(f32::total_cmp);
    } else {
        scratch.sort_unstable_by(f32::total_cmp);
    }
    let n = scratch.len();
    let at = |p: f64| scratch[rank_index(p, n)];
    let sum: f64 = scratch.iter().map(|&w| w as f64).sum();
    TermRow {
        term_id,
        df: n as u64,
        min: scratch[0],
        p10: at(10.0),
        p50: at(50.0),
        p90: at(90.0),
        p99: at(99.0),
        max: scratch[n - 1],
        mean: sum / n as f64,
        sum,
    }
}

/// One row per term with `df >= 1`, in term-id order.
pub fn term_rows(idx: &InvertedIndex) -> Vec<TermRow> {
    (0..idx.num_terms())
        .into_par_iter()
        .filter(|&t| !idx.list(t).0.is_empty())
        .map_init(Vec::new, |scratch, t| term_row(t, idx.list(t).1, scratch))
        .collect()
}

/// How often each term occurs in the query set, indexed by term id.
#[derive(Clone, Debug, Default)]
pub struct QueryTermStats {
    /// Number of queries containing the term.
    pub qf: Vec<u64>,
    /// Sum of its query weights over those queries.
    pub wq_sum: Vec<f64>,
}

impl QueryTermStats {
    /// All query term ids must be `< num_terms`.
    pub fn new(queries: &QuerySet, num_terms: u32) -> Result<Self> {
        let mut s = Self {
            qf: vec![0; num_terms as usize],
            wq_sum: vec![0.0; num_terms as usize],
        };
        for terms in &queries.terms {
            for &(t, w) in terms {
                ensure!(
                    t < num_terms,
                    "query term id {t} >= index vocabulary size {num_terms}"
                );
                s.qf[t as usize] += 1;
                s.wq_sum[t as usize] += w as f64;
            }
        }
        Ok(s)
    }

    pub fn qf(&self, t: TermId) -> u64 {
        self.qf.get(t as usize).copied().unwrap_or(0)
    }

    /// Mean query weight over the queries containing `t`.
    pub fn mean_wq(&self, t: TermId) -> Option<f64> {
        let n = self.qf(t);
        (n > 0).then(|| self.wq_sum[t as usize] / n as f64)
    }
}

/// One row of `df_strata.csv`.
#[derive(Clone, Debug, PartialEq)]
pub struct StratumRow {
    pub stratum: usize,
    pub num_terms: u64,
    pub num_postings: u64,
    pub share_postings: f64,
    pub qf_sum: u64,
    /// `None` without queries.
    pub share_query_occurrences: Option<f64>,
    pub median_max_over_p99: Option<f64>,
    pub median_max_over_median: Option<f64>,
    pub median_max: Option<f64>,
}

pub fn df_strata(rows: &[TermRow], q: &QueryTermStats) -> Vec<StratumRow> {
    let total_postings: u64 = rows.iter().map(|r| r.df).sum();
    let total_qf: u64 = rows.iter().map(|r| q.qf(r.term_id)).sum();
    let mut groups: Vec<Vec<&TermRow>> = vec![Vec::new(); STRATA.len()];
    for r in rows {
        groups[stratum_of(r.df)].push(r);
    }
    groups
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let num_postings: u64 = g.iter().map(|r| r.df).sum();
            let qf_sum: u64 = g.iter().map(|r| q.qf(r.term_id)).sum();
            let med = |f: &dyn Fn(&TermRow) -> f64| stats::median(g.iter().map(|r| f(r)).collect());
            StratumRow {
                stratum: i,
                num_terms: g.len() as u64,
                num_postings,
                share_postings: num_postings as f64 / total_postings.max(1) as f64,
                qf_sum,
                share_query_occurrences: (total_qf > 0).then(|| qf_sum as f64 / total_qf as f64),
                median_max_over_p99: med(&TermRow::max_over_p99),
                median_max_over_median: med(&TermRow::max_over_median),
                median_max: med(&|r| r.max as f64),
            }
        })
        .collect()
}

/// The percentile grid of `maxscore.csv`, fine enough to draw CDFs from.
pub fn maxscore_grid() -> Vec<f64> {
    let mut g = vec![0.0, 0.1];
    g.extend((1..=99).map(f64::from));
    g.extend([99.9, 99.99, 100.0]);
    g
}

/// Percentiles over terms of one upper-bound metric in one view.
#[derive(Clone, Debug)]
pub struct MaxScoreSeries {
    pub view: &'static str,
    pub metric: &'static str,
    pub num_terms: u64,
    /// Number of terms (unweighted) or sum of qf (query-weighted).
    pub total_weight: u64,
    pub percentiles: Vec<Percentile>,
}

/// Distributions of `max`, `max/p99` and `max/median` over terms: unweighted over lists with
/// `df >= 100`, and weighted by query frequency over every list a query uses.
pub fn maxscore(rows: &[TermRow], q: &QueryTermStats) -> Vec<MaxScoreSeries> {
    type Metric = fn(&TermRow) -> f64;
    let metrics: [(&str, Metric); 3] = [
        ("max", |r| r.max as f64),
        ("max_over_p99", TermRow::max_over_p99),
        ("max_over_median", TermRow::max_over_median),
    ];
    let grid = maxscore_grid();
    let long: Vec<&TermRow> = rows.iter().filter(|r| r.df >= MAXSCORE_MIN_DF).collect();
    let queried: Vec<(&TermRow, u64)> = rows
        .iter()
        .map(|r| (r, q.qf(r.term_id)))
        .filter(|&(_, n)| n > 0)
        .collect();
    let mut out = Vec::new();
    for (metric, f) in metrics {
        let mut v: Vec<f64> = long.iter().map(|r| f(r)).collect();
        v.par_sort_unstable_by(f64::total_cmp);
        out.push(MaxScoreSeries {
            view: "unweighted_df_ge_100",
            metric,
            num_terms: v.len() as u64,
            total_weight: v.len() as u64,
            percentiles: percentiles(&v, &grid),
        });
    }
    for (metric, f) in metrics {
        let mut v: Vec<(f64, u64)> = queried.iter().map(|&(r, n)| (f(r), n)).collect();
        v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        out.push(MaxScoreSeries {
            view: "query_weighted",
            metric,
            num_terms: v.len() as u64,
            total_weight: v.iter().map(|x| x.1).sum(),
            percentiles: stats::weighted_percentiles(&v, &grid),
        });
    }
    out
}

/// A query set and, optionally, the oracle run for it.
pub struct QueryInput {
    pub queries: QuerySet,
    pub format: String,
    pub path: String,
    pub total_terms: u64,
    pub unknown_terms: u64,
    /// `(run path, qid -> results)`.
    pub run: Option<(String, FxHashMap<String, Vec<ScoredDoc>>)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct QueryInfo {
    pub path: String,
    pub format: String,
    pub num_queries: usize,
    pub empty_queries: usize,
    pub total_terms: u64,
    pub unknown_terms: u64,
    /// (query, term) pairs after per-query deduplication whose list is empty.
    pub term_occurrences_without_postings: u64,
    pub distinct_terms_with_postings: u64,
}

/// Everything `profile terms` computes.
pub struct Analysis {
    pub num_docs: u32,
    pub num_terms: u32,
    pub num_postings: u64,
    pub rows: Vec<TermRow>,
    pub query_stats: QueryTermStats,
    pub strata: Vec<StratumRow>,
    pub maxscore: Vec<MaxScoreSeries>,
    pub query_info: Option<QueryInfo>,
    pub query_cost: Option<QueryCost>,
    pub ub: Option<(Vec<UbRow>, UbSummary)>,
}

fn ub_analysis(
    idx: &InvertedIndex,
    rows_by_term: &[Option<&TermRow>],
    queries: &QuerySet,
    run_path: &str,
    run: &FxHashMap<String, Vec<ScoredDoc>>,
) -> Result<(Vec<UbRow>, UbSummary)> {
    let rows: Vec<UbRow> = queries
        .qids
        .par_iter()
        .zip(&queries.terms)
        .map(|(qid, terms)| {
            let lists: Vec<ListBound> = terms
                .iter()
                .filter_map(|&(t, wq)| {
                    rows_by_term[t as usize].map(|r| ListBound {
                        wq,
                        max: r.max,
                        df: r.df,
                    })
                })
                .collect();
            ub::ub_row(qid, &lists, &ub::scores_desc(run, qid))
        })
        .collect();
    let missing = queries
        .qids
        .iter()
        .filter(|q| !run.contains_key(*q))
        .count();
    let with_results = rows.iter().filter(|r| r.total_postings > 0).count();
    ensure!(
        with_results == 0 || rows.iter().any(|r| r.s1.is_some()),
        "{run_path}: no query of the query set appears in the run (wrong --run?)"
    );
    let mismatch = queries
        .qids
        .par_iter()
        .zip(&queries.terms)
        .find_map_first(|(qid, terms)| {
            let found = ub::score_mismatch(idx, terms, run.get(qid)?)?;
            Some((qid, found))
        });
    if let Some((qid, (result, score))) = mismatch {
        bail!(
            "{run_path}: query {qid}, document {}: the run says {} but this index and these \
             queries give {score}; was the run produced from them?",
            result.doc,
            result.score
        );
    }
    let depth = run.values().map(Vec::len).max().unwrap_or(0);
    let oracle = ub::oracle_check(idx, queries, run, depth)
        .with_context(|| format!("{run_path}: oracle check"))?;
    eprintln!(
        "[profile] oracle check: {}/{} sampled queries identical to exhaustive top-{} (max |score diff| {:.2e})",
        oracle.identical, oracle.sampled_queries, oracle.k, oracle.max_abs_score_diff
    );
    let summary = ub::summarize_ub(&rows, run_path, missing, oracle);
    Ok((rows, summary))
}

/// Computes all term-level statistics.
pub fn analyze(idx: &InvertedIndex, input: Option<&QueryInput>) -> Result<Analysis> {
    let t0 = Instant::now();
    let query_stats = match input {
        Some(i) => QueryTermStats::new(&i.queries, idx.num_terms())?,
        None => QueryTermStats::default(),
    };
    let rows = term_rows(idx);
    eprintln!(
        "[terms] {} lists profiled at {:.1}s",
        rows.len(),
        t0.elapsed().as_secs_f64()
    );
    let strata = df_strata(&rows, &query_stats);
    let maxscore = maxscore(&rows, &query_stats);

    let mut query_info = None;
    let mut query_cost = None;
    let mut ub = None;
    if let Some(i) = input {
        let mut by_term: Vec<Option<&TermRow>> = vec![None; idx.num_terms() as usize];
        for r in &rows {
            by_term[r.term_id as usize] = Some(r);
        }
        let per_query: Vec<u64> = i
            .queries
            .terms
            .iter()
            .map(|q| {
                q.iter()
                    .map(|&(t, _)| by_term[t as usize].map_or(0, |r| r.df))
                    .sum()
            })
            .collect();
        let touched: Vec<(u64, u64)> = rows
            .iter()
            .map(|r| (r.df, query_stats.qf(r.term_id)))
            .filter(|&(_, n)| n > 0)
            .collect();
        let without = i
            .queries
            .terms
            .iter()
            .flatten()
            .filter(|&&(t, _)| by_term[t as usize].is_none())
            .count() as u64;
        query_info = Some(QueryInfo {
            path: i.path.clone(),
            format: i.format.clone(),
            num_queries: i.queries.len(),
            empty_queries: i.queries.num_empty(),
            total_terms: i.total_terms,
            unknown_terms: i.unknown_terms,
            term_occurrences_without_postings: without,
            distinct_terms_with_postings: touched.len() as u64,
        });
        query_cost = Some(ub::query_cost(&per_query, touched));
        if let Some((path, run)) = &i.run {
            ub = Some(ub_analysis(idx, &by_term, &i.queries, path, run)?);
        }
    }
    eprintln!("[terms] done at {:.1}s", t0.elapsed().as_secs_f64());
    Ok(Analysis {
        num_docs: idx.num_docs,
        num_terms: idx.num_terms(),
        num_postings: idx.num_postings(),
        rows,
        query_stats,
        strata,
        maxscore,
        query_info,
        query_cost,
        ub,
    })
}

fn write_terms_csv(path: &Path, a: &Analysis, vocab: &Vocab) -> Result<()> {
    let mut w = output::create(path)?;
    writeln!(
        w,
        "term_id,term,df,min,p10,p50,p90,p99,max,mean,sum,max_over_p99,max_over_median,\
         max_over_mean,qf,mean_wq"
    )?;
    for r in &a.rows {
        let term = vocab
            .term(r.term_id)
            .context("term id outside vocabulary")?;
        writeln!(
            w,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            r.term_id,
            csv_field(term),
            r.df,
            r.min,
            r.p10,
            r.p50,
            r.p90,
            r.p99,
            r.max,
            r.mean,
            r.sum,
            r.max_over_p99(),
            r.max_over_median(),
            r.max_over_mean(),
            a.query_stats.qf(r.term_id),
            opt(a.query_stats.mean_wq(r.term_id)),
        )?;
    }
    w.flush().with_context(|| format!("write {path:?}"))
}

fn write_strata_csv(path: &Path, strata: &[StratumRow]) -> Result<()> {
    let mut w = output::create(path)?;
    writeln!(
        w,
        "stratum,df_lo,df_hi,num_terms,num_postings,share_postings,qf_sum,\
         share_query_occurrences,median_max_over_p99,median_max_over_median,median_max"
    )?;
    for s in strata {
        let (lo, hi, label) = STRATA[s.stratum];
        writeln!(
            w,
            "{},{lo},{},{},{},{},{},{},{},{},{}",
            csv_field(label),
            opt(hi),
            s.num_terms,
            s.num_postings,
            s.share_postings,
            s.qf_sum,
            opt(s.share_query_occurrences),
            opt(s.median_max_over_p99),
            opt(s.median_max_over_median),
            opt(s.median_max),
        )?;
    }
    w.flush().with_context(|| format!("write {path:?}"))
}

fn write_maxscore_csv(path: &Path, series: &[MaxScoreSeries]) -> Result<()> {
    let mut w = output::create(path)?;
    writeln!(w, "view,metric,percentile,value,num_terms,total_weight")?;
    for s in series {
        for p in &s.percentiles {
            writeln!(
                w,
                "{},{},{},{},{},{}",
                s.view, s.metric, p.p, p.value, s.num_terms, s.total_weight
            )?;
        }
    }
    w.flush().with_context(|| format!("write {path:?}"))
}

fn write_ub_csv(path: &Path, rows: &[UbRow]) -> Result<()> {
    // Six decimals keep the file near the 1 MB budget for the 6,980 Dev Small queries.
    let ratio = |x: Option<f64>| x.map_or_else(String::new, |x| format!("{x:.6}"));
    let mut w = output::create(path)?;
    writeln!(
        w,
        "qid,num_terms,sum_ub,s1,s10,s1000,s10_over_sum_ub,s1000_over_sum_ub,terms_below_s10,\
         nonessential_terms_s10,nonessential_postings_s10,nonessential_terms_s1000,\
         nonessential_postings_s1000,total_postings"
    )?;
    for r in rows {
        writeln!(
            w,
            "{},{},{:.6},{},{},{},{},{},{},{},{},{},{},{}",
            csv_field(&r.qid),
            r.num_terms,
            r.sum_ub,
            opt(r.s1),
            opt(r.s10),
            opt(r.s1000),
            ratio(r.s10_over_sum_ub()),
            ratio(r.s1000_over_sum_ub()),
            opt(r.terms_below_s10),
            opt(r.nonessential_s10.map(|s| s.terms)),
            opt(r.nonessential_s10.map(|s| s.postings)),
            opt(r.nonessential_s1000.map(|s| s.terms)),
            opt(r.nonessential_s1000.map(|s| s.postings)),
            r.total_postings,
        )?;
    }
    w.flush().with_context(|| format!("write {path:?}"))
}

#[derive(Serialize)]
struct Report<'a> {
    provenance: &'a Provenance,
    model: &'a str,
    percentile_method: &'static str,
    num_docs: u32,
    num_terms: u32,
    nonempty_terms: usize,
    num_postings: u64,
    terms_csv: String,
    df_strata_csv: &'static str,
    maxscore_csv: &'static str,
    ub_tightness_csv: Option<&'static str>,
    queries: &'a Option<QueryInfo>,
    query_cost: &'a Option<QueryCost>,
    ub_tightness: Option<&'a UbSummary>,
}

/// Writes `<artifacts>/<model>/terms.csv` and, under `<results>/<model>/`, `terms.json`,
/// `df_strata.csv`, `maxscore.csv` and (with a run) `ub_tightness.csv`.
pub fn write(
    a: &Analysis,
    vocab: &Vocab,
    results: &Path,
    artifacts: &Path,
    model: &str,
    prov: &Provenance,
) -> Result<()> {
    ensure!(
        vocab.len() == a.num_terms as usize,
        "vocab has {} terms but the index has {}",
        vocab.len(),
        a.num_terms
    );
    let dir = output::model_dir(results, model)?;
    let terms_csv = output::model_dir(artifacts, model)?.join("terms.csv");
    write_terms_csv(&terms_csv, a, vocab)?;
    write_strata_csv(&dir.join("df_strata.csv"), &a.strata)?;
    write_maxscore_csv(&dir.join("maxscore.csv"), &a.maxscore)?;
    if let Some((rows, _)) = &a.ub {
        write_ub_csv(&dir.join("ub_tightness.csv"), rows)?;
    }
    output::write_json(
        &dir.join("terms.json"),
        &Report {
            provenance: prov,
            model,
            percentile_method: "nearest-rank",
            num_docs: a.num_docs,
            num_terms: a.num_terms,
            nonempty_terms: a.rows.len(),
            num_postings: a.num_postings,
            terms_csv: terms_csv.display().to_string(),
            df_strata_csv: "df_strata.csv",
            maxscore_csv: "maxscore.csv",
            ub_tightness_csv: a.ub.as_ref().map(|_| "ub_tightness.csv"),
            queries: &a.query_info,
            query_cost: &a.query_cost,
            ub_tightness: a.ub.as_ref().map(|(_, s)| s),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::tmp::TempDir;
    use index::{ForwardCsr, invert};

    /// 250 docs; term `t` occurs in docs divisible by `t + 1`; term 6 never occurs.
    fn toy() -> InvertedIndex {
        let docs: Vec<Vec<(u32, f32)>> = (0..250u32)
            .map(|d| {
                (0..6u32)
                    .filter(|t| d % (t + 1) == 0)
                    .map(|t| (t, 0.1 + ((d * 31 + t * 7) % 53) as f32 / 10.0))
                    .collect()
            })
            .collect();
        invert(&ForwardCsr::from_docs(&docs, 7))
    }

    fn queries() -> QuerySet {
        let mut q = QuerySet::new();
        q.push("a", [(0, 1.0), (1, 2.0)]);
        q.push("b", [(0, 0.5), (5, 1.0), (6, 3.0)]);
        q.push("c", [(5, 1.5)]);
        q.push("empty", []);
        q
    }

    #[test]
    fn list_percentiles_match_brute_force() {
        let idx = toy();
        let rows = term_rows(&idx);
        assert_eq!(rows.len(), 6); // term 6 is empty
        for r in &rows {
            let mut w = idx.list(r.term_id).1.to_vec();
            w.sort_by(f32::total_cmp);
            let n = w.len();
            let nr = |p: f64| w[((p / 100.0 * n as f64 - 1e-9).ceil() as usize).max(1) - 1];
            assert_eq!(r.df, n as u64);
            assert_eq!((r.min, r.max), (w[0], w[n - 1]));
            let got = [r.p10, r.p50, r.p90, r.p99];
            assert_eq!(got, [10.0, 50.0, 90.0, 99.0].map(nr), "term {}", r.term_id);
            let sum: f64 = w.iter().map(|&x| x as f64).sum();
            assert!((r.sum - sum).abs() < 1e-9);
            assert!((r.max_over_mean() - r.max as f64 / (sum / n as f64)).abs() < 1e-12);
            assert_eq!(r.max_over_median(), r.max as f64 / r.p50 as f64);
        }
    }

    #[test]
    fn strata_assignment() {
        for (df, want) in [
            (1, 0),
            (9, 0),
            (10, 1),
            (99, 1),
            (100, 2),
            (999, 2),
            (1_000, 3),
            (9_999, 3),
            (10_000, 4),
            (99_999, 4),
            (100_000, 5),
            (999_999, 5),
            (1_000_000, 6),
            (8_841_823, 6),
        ] {
            assert_eq!(stratum_of(df), want, "df={df}");
        }
        for w in STRATA.windows(2) {
            assert_eq!(w[0].1, Some(w[1].0), "strata must be contiguous");
        }
    }

    #[test]
    fn strata_summary_and_query_stats() {
        let idx = toy();
        let rows = term_rows(&idx);
        let q = QueryTermStats::new(&queries(), 7).unwrap();
        assert_eq!(q.qf, [2, 1, 0, 0, 0, 2, 1]);
        assert_eq!(q.mean_wq(0), Some(0.75));
        assert_eq!(q.mean_wq(2), None);
        assert!(QueryTermStats::new(&queries(), 6).is_err());

        let s = df_strata(&rows, &q);
        // df: 250, 125, 84, 63, 50, 42 -> two terms in [100,1000), four in [10,100).
        assert_eq!(s[1].num_terms, 4);
        assert_eq!(s[2].num_terms, 2);
        assert_eq!(s[2].num_postings, 375);
        assert_eq!(s[1].num_postings + s[2].num_postings, idx.num_postings());
        // Term 6 has no postings, so its query occurrence is in no stratum.
        assert_eq!((s[1].qf_sum, s[2].qf_sum), (2, 3));
        assert_eq!(s[2].share_query_occurrences, Some(0.6));
        assert_eq!(s[0].median_max, None);
        let m = [rows[0].max as f64, rows[1].max as f64];
        assert_eq!(s[2].median_max, Some(m[0].min(m[1])));
        let none = df_strata(&rows, &QueryTermStats::default());
        assert_eq!(none[2].share_query_occurrences, None);
    }

    #[test]
    fn maxscore_views() {
        let idx = toy();
        let rows = term_rows(&idx);
        let q = QueryTermStats::new(&queries(), 7).unwrap();
        let m = maxscore(&rows, &q);
        assert_eq!(m.len(), 6);
        let unweighted = &m[0];
        assert_eq!(
            (unweighted.view, unweighted.metric),
            ("unweighted_df_ge_100", "max")
        );
        assert_eq!(unweighted.num_terms, 2); // only df 250 and 125
        let weighted = &m[3];
        assert_eq!((weighted.num_terms, weighted.total_weight), (3, 5));
        // Brute force: repeat every queried term's max qf times.
        let mut expanded: Vec<f64> = rows
            .iter()
            .flat_map(|r| std::iter::repeat_n(r.max as f64, q.qf(r.term_id) as usize))
            .collect();
        expanded.sort_by(f64::total_cmp);
        assert_eq!(
            weighted.percentiles,
            percentiles(&expanded, &maxscore_grid())
        );
        let none = maxscore(&rows, &QueryTermStats::default());
        assert!(none[3].percentiles.is_empty());
    }

    #[test]
    fn end_to_end_with_oracle_run() {
        let idx = toy();
        let qs = queries();
        let run: FxHashMap<String, Vec<ScoredDoc>> = qs
            .qids
            .iter()
            .cloned()
            .zip(query::exhaustive_search(&idx, &qs, 1000))
            .filter(|(_, r)| !r.top.is_empty())
            .map(|(q, r)| (q, r.top))
            .collect();
        let input = QueryInput {
            queries: qs.clone(),
            format: "test".into(),
            path: "queries".into(),
            total_terms: 6,
            unknown_terms: 0,
            run: Some(("run".into(), run.clone())),
        };
        let a = analyze(&idx, Some(&input)).unwrap();
        let (ub_rows, summary) = a.ub.as_ref().unwrap();
        assert_eq!(ub_rows.len(), 4);
        assert_eq!(summary.queries_missing_from_run, 1); // the empty query
        // Query "a": brute-force UB sum and k-th scores.
        let max = |t: u32| *idx.list(t).1.iter().max_by(|a, b| a.total_cmp(b)).unwrap();
        let want = max(0) as f64 + 2.0 * max(1) as f64;
        assert!((ub_rows[0].sum_ub - want).abs() < 1e-12);
        assert_eq!(ub_rows[0].s1, Some(run["a"][0].score));
        assert_eq!(ub_rows[0].s10, Some(run["a"][9].score));
        assert_eq!(ub_rows[0].s1000, None); // only 250 documents
        assert!(
            ub_rows
                .iter()
                .all(|r| r.s1.is_none_or(|s| s as f64 <= r.sum_ub * 1.0001))
        );
        // The term without postings does not count towards the query's lists.
        assert_eq!(ub_rows[1].num_terms, 2);

        let cost = a.query_cost.as_ref().unwrap();
        assert_eq!(cost.total, (250 + 125) + (250 + 42) + 42);
        assert_eq!(cost.distinct_lists_touched, 3);
        let info = a.query_info.as_ref().unwrap();
        assert_eq!(info.term_occurrences_without_postings, 1);
        assert_eq!(info.empty_queries, 1);

        // Writing: CSV shapes and JSON provenance.
        let dir = TempDir::new("terms");
        let vocab = Vocab::new(
            ["a", ",", "\"q\"", "d", "e", "f", "g"]
                .map(String::from)
                .to_vec(),
        );
        let (res, art) = (dir.path().join("r"), dir.path().join("a"));
        write(&a, &vocab, &res, &art, "toy", &Provenance::default()).unwrap();
        let read = |p: std::path::PathBuf| std::fs::read_to_string(p).unwrap();
        let csv = read(art.join("toy/terms.csv"));
        assert_eq!(csv.lines().count(), 7);
        let header = csv.lines().next().unwrap().split(',').count();
        assert_eq!(header, 16);
        assert!(csv.lines().nth(2).unwrap().starts_with("1,\",\",125,"));
        assert!(
            csv.lines()
                .nth(3)
                .unwrap()
                .starts_with("2,\"\"\"q\"\"\",84,")
        );
        assert!(csv.lines().nth(3).unwrap().ends_with(",0,")); // qf 0, blank mean_wq
        assert_eq!(read(res.join("toy/df_strata.csv")).lines().count(), 8);
        let ubcsv = read(res.join("toy/ub_tightness.csv"));
        assert_eq!(ubcsv.lines().count(), 5);
        assert!(ubcsv.lines().all(|l| l.split(',').count() == 14), "{ubcsv}");
        let json: serde_json::Value =
            serde_json::from_str(&read(res.join("toy/terms.json"))).unwrap();
        assert_eq!(json["ub_tightness_csv"], "ub_tightness.csv");
        assert_eq!(json["query_cost"]["total"], 709);

        // A run from a different index (all scores of a query off) is rejected, whether its
        // scores are higher or lower.
        let mut input = input;
        for factor in [1000.0, 0.5] {
            let mut wrong = run.clone();
            wrong
                .get_mut("c")
                .unwrap()
                .iter_mut()
                .for_each(|r| r.score *= factor);
            input.run = Some(("run".into(), wrong));
            assert!(analyze(&idx, Some(&input)).is_err(), "factor {factor}");
        }
        input.run = Some(("run".into(), FxHashMap::default()));
        assert!(analyze(&idx, Some(&input)).is_err());
    }

    #[test]
    fn without_queries() {
        let a = analyze(&toy(), None).unwrap();
        assert!(a.query_info.is_none() && a.query_cost.is_none() && a.ub.is_none());
        assert_eq!(a.rows.len(), 6);
    }
}
