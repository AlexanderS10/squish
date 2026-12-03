//! TREC run files: `qid Q0 docno rank score run_name` (rank is 1-based).
//!
//! Scores are printed with Rust's `Display` for `f32`, i.e. the shortest string that round-trips
//! to the same `f32` (never scientific notation). Two distinct `f32` scores therefore never print
//! equal, so `trec_eval` (which re-sorts by score and breaks ties by docno) sees exactly the
//! order in which we ranked.

use crate::ranking::ScoredDoc;
use anyhow::{Context, Result, bail};
use rustc_hash::FxHashMap;
use std::io::{BufRead, Write};

/// Writes one query's ranked results. `results` must already be sorted by `rank_cmp`.
pub fn write_trec_run(
    w: &mut impl Write,
    qid: &str,
    results: &[ScoredDoc],
    run_name: &str,
) -> std::io::Result<()> {
    for (i, r) in results.iter().enumerate() {
        writeln!(w, "{qid} Q0 {} {} {} {run_name}", r.doc, i + 1, r.score)?;
    }
    Ok(())
}

/// Parses a run file written by [`write_trec_run`] (docnos must be `u32` passage ids).
///
/// Results per query keep file order. Returns `qid -> results`.
pub fn read_trec_run(r: impl BufRead) -> Result<FxHashMap<String, Vec<ScoredDoc>>> {
    let mut out: FxHashMap<String, Vec<ScoredDoc>> = FxHashMap::default();
    crate::io::for_each_line(r, |line| {
        if line.trim().is_empty() {
            return Ok(());
        }
        let mut it = line.split_whitespace();
        let (Some(qid), Some(_q0), Some(doc), Some(_rank), Some(score)) =
            (it.next(), it.next(), it.next(), it.next(), it.next())
        else {
            bail!("malformed run line: {line:?}");
        };
        let doc: u32 = doc.parse().with_context(|| format!("docno in {line:?}"))?;
        let score: f32 = score
            .parse()
            .with_context(|| format!("score in {line:?}"))?;
        if !score.is_finite() {
            bail!("non-finite score in run line: {line:?}");
        }
        out.entry(qid.to_owned())
            .or_default()
            .push(ScoredDoc { doc, score });
        Ok(())
    })?;
    Ok(out)
}

/// Strict variant of [`read_trec_run`] for stored oracle runs: every non-blank line must have
/// **exactly six** whitespace-separated columns, `Q0` in column 2, an integer rank equal to the
/// line's 1-based position within its qid's results (so `1, 2, 3, ...` per qid), a `u32` docno
/// and a finite score. The run-name column is accepted but ignored, so two runs
/// that differ only in their name compare equal. [`read_trec_run`] is unchanged.
pub fn read_trec_run_strict(r: impl BufRead) -> Result<FxHashMap<String, Vec<ScoredDoc>>> {
    let mut out: FxHashMap<String, Vec<ScoredDoc>> = FxHashMap::default();
    crate::io::for_each_line(r, |line| {
        if line.trim().is_empty() {
            return Ok(());
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() != 6 {
            bail!("expected 6 columns, got {}: {line:?}", cols.len());
        }
        if cols[1] != "Q0" {
            bail!("column 2 must be `Q0`: {line:?}");
        }
        let rank: u32 = cols[3]
            .parse()
            .with_context(|| format!("integer rank in {line:?}"))?;
        let seen = out.get(cols[0]).map_or(0, Vec::len);
        if rank as usize != seen + 1 {
            bail!(
                "rank {rank} but this is result {} of qid {}: {line:?}",
                seen + 1,
                cols[0]
            );
        }
        let doc: u32 = cols[2]
            .parse()
            .with_context(|| format!("docno in {line:?}"))?;
        let score: f32 = cols[4]
            .parse()
            .with_context(|| format!("score in {line:?}"))?;
        if !score.is_finite() {
            bail!("non-finite score in run line: {line:?}");
        }
        out.entry(cols[0].to_owned())
            .or_default()
            .push(ScoredDoc { doc, score });
        Ok(())
    })?;
    Ok(out)
}

/// Writes one query's already ranked results with exact decimal integer scores.
pub fn write_trec_run_u32(
    w: &mut impl Write,
    qid: &str,
    results: &[ScoredDoc<u32>],
    run_name: &str,
) -> std::io::Result<()> {
    for (i, r) in results.iter().enumerate() {
        writeln!(w, "{qid} Q0 {} {} {} {run_name}", r.doc, i + 1, r.score)?;
    }
    Ok(())
}

/// Reads a six-column integer run in file order. Requires `Q0`, consecutive ranks per
/// query, and decimal `u32` document ids and scores. The run name is ignored.
pub fn read_trec_run_u32_strict(r: impl BufRead) -> Result<FxHashMap<String, Vec<ScoredDoc<u32>>>> {
    let mut out: FxHashMap<String, Vec<ScoredDoc<u32>>> = FxHashMap::default();
    crate::io::for_each_line(r, |line| {
        if line.trim().is_empty() {
            return Ok(());
        }
        let mut cols = line.split_whitespace();
        let (Some(qid), Some("Q0"), Some(doc), Some(rank), Some(score), Some(_), None) = (
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
        ) else {
            bail!("expected six run columns with Q0 in column 2: {line:?}");
        };
        let decimal = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
        anyhow::ensure!(decimal(rank), "non-decimal rank in {line:?}");
        anyhow::ensure!(decimal(doc), "non-decimal docno in {line:?}");
        anyhow::ensure!(decimal(score), "non-decimal score in {line:?}");
        let rank: u32 = rank
            .parse()
            .with_context(|| format!("integer rank in {line:?}"))?;
        let doc: u32 = doc.parse().with_context(|| format!("docno in {line:?}"))?;
        let score: u32 = score
            .parse()
            .with_context(|| format!("u32 score in {line:?}"))?;
        let results = out.entry(qid.to_owned()).or_default();
        anyhow::ensure!(
            rank as usize == results.len() + 1,
            "out-of-order rank in {line:?}"
        );
        results.push(ScoredDoc { doc, score });
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u32_run_round_trips_above_f32_precision() {
        let results = [
            ScoredDoc {
                doc: 42,
                score: u32::MAX,
            },
            ScoredDoc {
                doc: 10,
                score: (1 << 24) + 1,
            },
            ScoredDoc {
                doc: 9,
                score: 1 << 24,
            },
            ScoredDoc { doc: 3, score: 0 },
        ];
        let mut bytes = Vec::new();
        write_trec_run_u32(&mut bytes, "q", &results, "run").unwrap();
        assert_eq!(read_trec_run_u32_strict(&bytes[..]).unwrap()["q"], results);
        for score in ["16777217.0", "1e1", "-1", "+1", "4294967296", "NaN"] {
            let line = format!("q Q0 42 1 {score} run\n");
            assert!(read_trec_run_u32_strict(line.as_bytes()).is_err(), "{line}");
        }
        for bad in [
            "q Q0 42 2 1 run\n",
            "q Q0 +42 1 1 run\n",
            "q Q0 42 +1 1 run\n",
            "q Q9 42 1 1 run\n",
            "q Q0 42 1 1 run extra\n",
        ] {
            assert!(read_trec_run_u32_strict(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn writer_format() {
        let res = [
            ScoredDoc {
                doc: 42,
                score: 29.003283,
            },
            ScoredDoc { doc: 7, score: 1.0 },
            ScoredDoc {
                doc: 100,
                score: 0.0000001,
            },
        ];
        let mut buf = Vec::new();
        write_trec_run(&mut buf, "1048585", &res, "run1").unwrap();
        let s = String::from_utf8(buf).unwrap();
        assert_eq!(
            s,
            "1048585 Q0 42 1 29.003283 run1\n1048585 Q0 7 2 1 run1\n1048585 Q0 100 3 0.0000001 run1\n"
        );
    }

    #[test]
    fn writer_reader_roundtrip_exact_scores() {
        let res = [
            ScoredDoc {
                doc: 5,
                score: 1.234_567_9,
            },
            ScoredDoc {
                doc: 3,
                score: f32::from_bits(0x3f80_0001),
            },
        ];
        let mut buf = Vec::new();
        write_trec_run(&mut buf, "q", &res, "r").unwrap();
        let run = read_trec_run(&buf[..]).unwrap();
        assert_eq!(run["q"], res.to_vec());
    }

    #[test]
    fn reader_rejects_garbage() {
        assert!(read_trec_run(&b"q Q0 notanumber 1 2.0 r\n"[..]).is_err());
        assert!(read_trec_run(&b"q Q0\n"[..]).is_err());
        for bad in ["NaN", "inf", "-inf"] {
            let line = format!("q Q0 1 1 {bad} r\n");
            assert!(read_trec_run(line.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn strict_reader_requires_six_columns_q0_and_integer_rank() {
        let ok = read_trec_run_strict(&b"q Q0 5 1 2.5 name\nq Q0 7 2 1.5 other\n\n"[..]).unwrap();
        assert_eq!(ok["q"].len(), 2);
        // Ranks restart per qid (also when the qids are interleaved).
        let ok =
            read_trec_run_strict(&b"a Q0 5 1 2.5 n\nb Q0 7 1 1.5 n\na Q0 8 2 1.0 n\n"[..]).unwrap();
        assert_eq!((ok["a"].len(), ok["b"].len()), (2, 1));
        for bad in [
            "q Q0 5 1 2.5\n",         // 5 columns
            "q Q0 5 1 2.5 n extra\n", // 7 columns
            "q Q1 5 1 2.5 n\n",       // not Q0
            "q Q0 5 x 2.5 n\n",       // rank not an integer
            "q Q0 5 1.0 2.5 n\n",     // rank not an integer
            "q Q0 5 0 2.5 n\n",       // rank 0
            "q Q0 5 1 inf n\n",       // non-finite
            "q Q0 x 1 2.5 n\n",       // docno
        ] {
            assert!(read_trec_run_strict(bad.as_bytes()).is_err(), "{bad:?}");
        }
        // The lenient reader keeps accepting what it always accepted.
        assert!(read_trec_run(&b"q Q9 5 x 2.5\n"[..]).is_ok());
    }
}
