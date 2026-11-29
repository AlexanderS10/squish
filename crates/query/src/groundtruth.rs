//! Checker for the bundled SPLADE `groundtruth.tsv`.
//!
//! `groundtruth.tsv` lines are `query_pos <TAB> doc_row <TAB> rank <TAB> score` where both
//! positions are **0-based rows** of `queries.bin` / `documents.bin` and `rank` is 1-based (exact
//! top-10 by inner product). `doc_row` is mapped to a passage id via `doc_ids.npy` and
//! `query_pos` to a qid via `queries_ids.npy`. Our top-10 for each query (read from our run file,
//! so `k >= 10` is required) is compared with theirs:
//!
//! * `exact`: identical sets of pids;
//! * `tie_aware`: every pid in the symmetric difference has a score within
//!   `1e-4 * max(1, |s10|)` of the 10th score of the *other* list (our own scores come from our
//!   list, theirs from the file), i.e. it could legitimately have swapped places in a tie at the
//!   cut-off;
//! * `max_abs_score_diff` over pids present in both lists.

use anyhow::{Context, Result, bail, ensure};
use common::ScoredDoc;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use std::io::BufRead;

const TOP: usize = 10;
const REL_TOL: f64 = 1e-4;

/// One line of `groundtruth.tsv`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GtEntry {
    pub query_pos: usize,
    pub doc_row: usize,
    pub rank: usize,
    pub score: f32,
}

pub fn parse_groundtruth(r: impl BufRead) -> Result<Vec<GtEntry>> {
    let mut out = Vec::new();
    common::io::for_each_line(r, |line| {
        if line.trim().is_empty() {
            return Ok(());
        }
        let f: Vec<&str> = line.split('\t').collect();
        ensure!(f.len() == 4, "expected 4 tab-separated fields: {line:?}");
        out.push(GtEntry {
            query_pos: f[0].parse()?,
            doc_row: f[1].parse()?,
            rank: f[2].parse()?,
            score: f[3].parse()?,
        });
        Ok(())
    })?;
    Ok(out)
}

#[derive(Clone, Debug, Serialize)]
pub struct GtFailure {
    pub qid: String,
    pub reason: String,
    pub ours_only: Vec<u32>,
    pub theirs_only: Vec<u32>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct GtReport {
    pub num_queries: usize,
    /// Queries absent from our run (counted as failures of both criteria).
    pub missing_from_run: usize,
    pub exact: usize,
    pub tie_aware: usize,
    pub max_abs_score_diff: f64,
    pub exact_rate: f64,
    pub tie_aware_rate: f64,
    /// Up to 20 queries that are not tie-aware matches.
    pub failures: Vec<GtFailure>,
}

fn tol(s10: f32) -> f64 {
    REL_TOL * f64::max(1.0, (s10 as f64).abs())
}

/// Compares `run` (qid -> our results in rank order) to the ground truth.
pub fn check_groundtruth(
    run: &FxHashMap<String, Vec<ScoredDoc>>,
    gt: &[GtEntry],
    doc_ids: &[u32],
    qids: &[String],
) -> Result<GtReport> {
    // Group by query position, ordered by rank.
    let mut by_q: std::collections::BTreeMap<usize, Vec<GtEntry>> = Default::default();
    for e in gt {
        by_q.entry(e.query_pos).or_default().push(*e);
    }
    let mut rep = GtReport {
        num_queries: by_q.len(),
        ..Default::default()
    };
    for (qpos, mut theirs) in by_q {
        theirs.sort_by_key(|e| e.rank);
        theirs.truncate(TOP);
        let qid = qids
            .get(qpos)
            .with_context(|| format!("query_pos {qpos} out of range of queries_ids"))?;
        let mut their: Vec<(u32, f32)> = Vec::with_capacity(theirs.len());
        for e in &theirs {
            let pid = *doc_ids
                .get(e.doc_row)
                .with_context(|| format!("doc_row {} out of range of doc_ids", e.doc_row))?;
            their.push((pid, e.score));
        }
        let Some(ours_full) = run.get(qid) else {
            rep.missing_from_run += 1;
            if rep.failures.len() < 20 {
                rep.failures.push(GtFailure {
                    qid: qid.clone(),
                    reason: "query missing from run".into(),
                    ours_only: vec![],
                    theirs_only: their.iter().map(|x| x.0).collect(),
                });
            }
            continue;
        };
        let ours: Vec<(u32, f32)> = ours_full
            .iter()
            .take(TOP)
            .map(|s| (s.doc, s.score))
            .collect();
        let o_map: FxHashMap<u32, f32> = ours.iter().copied().collect();
        let t_map: FxHashMap<u32, f32> = their.iter().copied().collect();
        for (p, s) in &ours {
            if let Some(ts) = t_map.get(p) {
                rep.max_abs_score_diff = rep.max_abs_score_diff.max((*s as f64 - *ts as f64).abs());
            }
        }
        let o_set: FxHashSet<u32> = o_map.keys().copied().collect();
        let t_set: FxHashSet<u32> = t_map.keys().copied().collect();
        let mut ours_only: Vec<u32> = o_set.difference(&t_set).copied().collect();
        let mut theirs_only: Vec<u32> = t_set.difference(&o_set).copied().collect();
        ours_only.sort_unstable();
        theirs_only.sort_unstable();
        let exact = ours_only.is_empty() && theirs_only.is_empty();
        // 10th scores (0 if the list is shorter).
        let o10 = ours.get(TOP - 1).map_or(0.0, |x| x.1);
        let t10 = their.get(TOP - 1).map_or(0.0, |x| x.1);
        let tie_ok = ours_only
            .iter()
            .all(|p| (o_map[p] as f64 - t10 as f64).abs() <= tol(t10))
            && theirs_only
                .iter()
                .all(|p| (t_map[p] as f64 - o10 as f64).abs() <= tol(o10));
        rep.exact += usize::from(exact);
        rep.tie_aware += usize::from(tie_ok);
        if !tie_ok && rep.failures.len() < 20 {
            rep.failures.push(GtFailure {
                qid: qid.clone(),
                reason: format!("score outside tie tolerance (our s10={o10}, their s10={t10})"),
                ours_only,
                theirs_only,
            });
        }
    }
    if rep.num_queries == 0 {
        bail!("ground truth is empty");
    }
    rep.exact_rate = rep.exact as f64 / rep.num_queries as f64;
    rep.tie_aware_rate = rep.tie_aware as f64 / rep.num_queries as f64;
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sd(doc: u32, score: f32) -> ScoredDoc {
        ScoredDoc { doc, score }
    }

    /// doc_ids: row i -> pid 100 + i ; qids: ["qa", "qb", "qc", "qd"].
    fn setup() -> (Vec<u32>, Vec<String>) {
        (
            (0..40).map(|i| 100 + i).collect(),
            ["qa", "qb", "qc", "qd"].map(String::from).to_vec(),
        )
    }

    fn gt_list(qpos: usize, rows_scores: &[(usize, f32)]) -> Vec<GtEntry> {
        rows_scores
            .iter()
            .enumerate()
            .map(|(i, &(row, score))| GtEntry {
                query_pos: qpos,
                doc_row: row,
                rank: i + 1,
                score,
            })
            .collect()
    }

    #[test]
    fn exact_tie_swap_and_real_mismatch() {
        let (doc_ids, qids) = setup();
        let mut gt = Vec::new();
        // q0: ten docs rows 0..10 with distinct scores 10..1.
        let q0: Vec<(usize, f32)> = (0..10).map(|i| (i, 10.0 - i as f32)).collect();
        gt.extend(gt_list(0, &q0));
        // q1: tie at rank 10 between row 9 and row 20 (both score 1.0); we picked row 20.
        let q1: Vec<(usize, f32)> = (0..10).map(|i| (i, 10.0 - i as f32)).collect();
        gt.extend(gt_list(1, &q1));
        // q2: we returned a clearly different doc (score 5.0) instead of their rank-10 (1.0).
        gt.extend(gt_list(2, &q0));
        // q3: missing from run.
        gt.extend(gt_list(3, &q0));

        let mut run: FxHashMap<String, Vec<ScoredDoc>> = FxHashMap::default();
        let ours0: Vec<ScoredDoc> = (0..10)
            .map(|i| sd(100 + i, 10.0 - i as f32 + 1e-6))
            .collect();
        run.insert("qa".into(), ours0);
        let mut ours1: Vec<ScoredDoc> = (0..9).map(|i| sd(100 + i, 10.0 - i as f32)).collect();
        ours1.push(sd(120, 1.0)); // tie at the cut-off
        ours1.push(sd(109, 1.0)); // beyond top-10, ignored
        run.insert("qb".into(), ours1);
        let mut ours2: Vec<ScoredDoc> = (0..9).map(|i| sd(100 + i, 10.0 - i as f32)).collect();
        ours2.push(sd(130, 1.5)); // 1.5 vs their 1.0 -> not a tie
        run.insert("qc".into(), ours2);

        let rep = check_groundtruth(&run, &gt, &doc_ids, &qids).unwrap();
        assert_eq!(rep.num_queries, 4);
        assert_eq!(rep.missing_from_run, 1);
        assert_eq!(rep.exact, 1); // only qa
        assert_eq!(rep.tie_aware, 2); // qa, qb
        assert!(rep.max_abs_score_diff > 0.0 && rep.max_abs_score_diff < 1e-4);
        assert_eq!(rep.failures.len(), 2);
        assert!(
            rep.failures
                .iter()
                .any(|f| f.qid == "qc" && f.ours_only == [130] && f.theirs_only == [109])
        );
        assert!((rep.tie_aware_rate - 0.5).abs() < 1e-12);
    }

    #[test]
    fn truncated_run_is_not_a_tie_match() {
        // Regression: the 10th score of a list shorter than 10 must be 0, not its last score.
        // Theirs: ranks 5..10 all tie at 1.0. Ours: only 5 docs, the last at 1.0.
        let (doc_ids, qids) = setup();
        let q: Vec<(usize, f32)> = (0..10)
            .map(|i| (i, if i < 4 { 10.0 - i as f32 } else { 1.0 }))
            .collect();
        let gt = gt_list(0, &q);
        let ours: Vec<ScoredDoc> = (0..5)
            .map(|i| sd(100 + i, if i < 4 { 10.0 - i as f32 } else { 1.0 }))
            .collect();
        let mut run = FxHashMap::default();
        run.insert("qa".to_string(), ours);
        let rep = check_groundtruth(&run, &gt, &doc_ids, &qids).unwrap();
        assert_eq!(rep.tie_aware, 0);
        assert_eq!(rep.exact, 0);
    }

    #[test]
    fn tie_requires_both_directions_and_parse() {
        let (doc_ids, qids) = setup();
        // Their rank-10 doc scores 1.0, ours is 1.0 + 1e-5 (within tolerance): swap accepted.
        let q: Vec<(usize, f32)> = (0..10).map(|i| (i, 10.0 - i as f32)).collect();
        let gt = gt_list(0, &q);
        let mut ours: Vec<ScoredDoc> = (0..9).map(|i| sd(100 + i, 10.0 - i as f32)).collect();
        ours.push(sd(125, 1.00001));
        let mut run = FxHashMap::default();
        run.insert("qa".to_string(), ours);
        let rep = check_groundtruth(&run, &gt, &doc_ids, &qids).unwrap();
        assert_eq!(rep.tie_aware, 1);
        assert_eq!(rep.exact, 0);

        let parsed = parse_groundtruth(&b"0\t5124116\t1\t29.003283\r\n1\t7\t2\t1.5\n"[..]).unwrap();
        assert_eq!(
            parsed[0],
            GtEntry {
                query_pos: 0,
                doc_row: 5124116,
                rank: 1,
                score: 29.003283
            }
        );
        assert_eq!(parsed.len(), 2);
        assert!(parse_groundtruth(&b"1\t2\t3\n"[..]).is_err());
        assert!(check_groundtruth(&run, &[], &doc_ids, &qids).is_err());
        let bad = [GtEntry {
            query_pos: 9,
            doc_row: 0,
            rank: 1,
            score: 1.0,
        }];
        assert!(check_groundtruth(&run, &bad, &doc_ids, &qids).is_err());
    }
}
