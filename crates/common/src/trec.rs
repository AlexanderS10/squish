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

#[cfg(test)]
mod tests {
    use super::*;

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
}
