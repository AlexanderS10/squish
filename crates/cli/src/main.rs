//! `lsr` - the command line: build raw `f32` inverted indexes, run exhaustive search, write
//! TREC runs, check SPLADE results against the bundled ground truth (Phase 0) and profile the
//! indexes (Phase 1).
//!
//! ```text
//! lsr build splade|deepimpact|bm25 ...   # ingest + invert + save .rinv (+ .vocab, .meta.json)
//! lsr search --index X.rinv --format splade-bin|pretokenized|text --queries Q --run-name N --out R
//!            [--qid-list FILE]
//! lsr check-gt --run R --groundtruth G --doc-ids D --qids Q
//! lsr stats --index X.rinv
//! lsr profile global  --index X.rinv --model M
//! lsr profile terms   --index X.rinv --model M [--format F --queries Q [--qids I] [--run R]]
//! lsr profile compare --bm25 A.rinv --deepimpact B.rinv --splade C.rinv [--terms a,b]
//! lsr quant sweep --index X.rinv --model M --configs C.json --set name=..,format=..,queries=.. ...
//! ```
//!
//! Always run with `cargo run --release -p cli -- ...` (or `target/release/lsr`).

#![forbid(unsafe_code)]

mod lsx;
mod lsx_clip;
mod lsx_query;
mod profile;
mod prune;
mod prune_meta;
mod prune_verify;
mod quant;
mod sha256;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use common::{QuerySet, Vocab, npy, peak_rss_bytes, trec};
use index::{DropCounts, IndexMeta, IndexStats, InvertedIndex, rinv};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "lsr",
    version,
    about = "Learned sparse retrieval: exact oracle and index diagnostics"
)]
struct Cli {
    /// Number of worker threads (default: all logical cores).
    #[arg(long, global = true)]
    threads: Option<usize>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Build a raw f32 inverted index.
    #[command(subcommand)]
    Build(BuildCmd),
    /// Exhaustive search; writes a TREC run file.
    Search(SearchArgs),
    /// Compare a SPLADE run with the bundled groundtruth.tsv.
    CheckGt(CheckGtArgs),
    /// Print index statistics as JSON.
    Stats {
        #[arg(long)]
        index: PathBuf,
    },
    /// Phase 1 diagnostics (impact distributions, list shapes, term case studies).
    #[command(subcommand)]
    Profile(profile::ProfileCmd),
    /// Phase 2 impact quantization sweep.
    #[command(subcommand)]
    Quant(quant::QuantCmd),
    /// Build and verify compressed posting-block indexes.
    #[command(subcommand)]
    Lsx(lsx::LsxCmd),
    /// Phase 4 static pruning: train-pt counts, pruned artifact chains, verification.
    #[command(subcommand)]
    Prune(prune::PruneCmd),
}

#[derive(Subcommand)]
enum BuildCmd {
    /// SPLADE-v3 Seismic binary (documents.bin is memory-mapped).
    Splade {
        #[arg(long)]
        docs: PathBuf,
        #[arg(long)]
        doc_ids: PathBuf,
        #[arg(long)]
        vocab: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// DeepImpact JSONL shards (docs*.json.gz).
    Deepimpact {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// BM25 over collection.tsv.
    Bm25 {
        #[arg(long)]
        collection: PathBuf,
        #[arg(long, default_value_t = ingest::bm25::DEFAULT_K1)]
        k1: f64,
        #[arg(long, default_value_t = ingest::bm25::DEFAULT_B)]
        b: f64,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Clone, Copy, ValueEnum, Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
#[value(rename_all = "kebab-case")]
enum QFormat {
    /// Seismic `queries.bin` (needs --qids).
    SpladeBin,
    /// `qid \t space separated terms` (DeepImpact topics).
    Pretokenized,
    /// `qid \t raw text` analyzed with the BM25 analyzer.
    Text,
}

#[derive(Args)]
struct SearchArgs {
    #[arg(long)]
    index: PathBuf,
    #[arg(long, value_enum)]
    format: QFormat,
    #[arg(long)]
    queries: PathBuf,
    /// queries_ids.npy (required for --format splade-bin).
    #[arg(long)]
    qids: Option<PathBuf>,
    /// Restrict the query set to the qids listed in this file (one per line). The query set's
    /// own order is kept; a listed qid that is not in the set is an error.
    #[arg(long)]
    qid_list: Option<PathBuf>,
    #[arg(long, default_value_t = 1000)]
    k: usize,
    #[arg(long)]
    run_name: String,
    #[arg(long)]
    out: PathBuf,
    /// Write a JSON report here.
    #[arg(long)]
    report: Option<PathBuf>,
}

#[derive(Args)]
struct CheckGtArgs {
    #[arg(long)]
    run: PathBuf,
    #[arg(long)]
    groundtruth: PathBuf,
    #[arg(long)]
    doc_ids: PathBuf,
    #[arg(long)]
    qids: PathBuf,
    #[arg(long)]
    report: Option<PathBuf>,
}

fn ensure_parent(p: &Path) -> Result<()> {
    if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).with_context(|| format!("mkdir {d:?}"))?;
    }
    Ok(())
}

fn display(p: &Path) -> String {
    p.display().to_string()
}

/// Provenance recorded in `<index>.meta.json`.
struct BuildInfo {
    model: &'static str,
    sources: Vec<String>,
    params: BTreeMap<String, serde_json::Value>,
    dropped: DropCounts,
    t0: Instant,
}

/// Computes stats, then writes `<out>`, `<out>.vocab` and `<out>.meta.json`.
fn finish_build(idx: &InvertedIndex, vocab: &Vocab, out: &Path, info: BuildInfo) -> Result<()> {
    let stats = IndexStats::compute(idx, info.dropped);
    eprintln!("[build] {}", serde_json::to_string(&stats)?);
    ensure!(
        vocab.len() as u32 == idx.num_terms(),
        "vocab size {} != index terms {}",
        vocab.len(),
        idx.num_terms()
    );
    vocab.save(&rinv::vocab_path(out))?;
    let meta = IndexMeta {
        model: info.model.to_owned(),
        sources: info.sources,
        params: info.params,
        build_seconds: info.t0.elapsed().as_secs_f64(),
        peak_rss_bytes: peak_rss_bytes(),
        stats,
    };
    rinv::save_meta(&meta, out)?;
    // Last, atomically: a present .rinv implies its sidecars are complete.
    rinv::save(idx, out)?;
    eprintln!(
        "[build] wrote {} in {:.1}s (peak RSS {:.2} GB)",
        out.display(),
        meta.build_seconds,
        meta.peak_rss_bytes as f64 / 1e9
    );
    Ok(())
}

fn build(cmd: BuildCmd) -> Result<()> {
    let t0 = Instant::now();
    match cmd {
        BuildCmd::Splade {
            docs,
            doc_ids,
            vocab,
            out,
        } => {
            let vocab = ingest::seismic::read_splade_vocab(&vocab)?;
            eprintln!("[splade] vocab: {} terms", vocab.len());
            let src = ingest::seismic::SpladeDocs::open(&docs, &doc_ids, vocab.len() as u32)?;
            eprintln!(
                "[splade] mapped {} rows at {:.0}s",
                src.num_rows(),
                t0.elapsed().as_secs_f64()
            );
            let idx = index::invert(&src);
            src.check_error()?;
            let drops = DropCounts {
                // visit_range ran once per inversion pass; count each dropped posting once.
                zero_or_negative: src.dropped_nonpositive() / index::INVERT_PASSES,
                ..Default::default()
            };
            eprintln!(
                "[splade] dropped non-positive weights: {}",
                drops.zero_or_negative
            );
            let sources = vec![display(&docs), display(&doc_ids)];
            finish_build(
                &idx,
                &vocab,
                &out,
                BuildInfo {
                    model: "splade-v3",
                    sources,
                    params: BTreeMap::new(),
                    dropped: drops,
                    t0,
                },
            )
        }
        BuildCmd::Deepimpact { dir, out } => {
            let (idx, vocab, drops) = {
                let fwd = ingest::deepimpact::load_deepimpact_dir(&dir)?;
                let idx = index::invert(&fwd.csr);
                (idx, fwd.vocab, fwd.drops) // forward CSR is freed here
            };
            finish_build(
                &idx,
                &vocab,
                &out,
                BuildInfo {
                    model: "deepimpact",
                    sources: vec![display(&dir)],
                    params: BTreeMap::new(),
                    dropped: drops,
                    t0,
                },
            )
        }
        BuildCmd::Bm25 {
            collection,
            k1,
            b,
            out,
        } => {
            ensure!(
                k1.is_finite() && k1 > 0.0 && (0.0..=1.0).contains(&b),
                "need k1 > 0 and 0 <= b <= 1"
            );
            let (idx, vocab, avgdl) = {
                let raw = ingest::bm25::parse_collection(&collection)?;
                let fwd = raw.into_forward(k1, b);
                eprintln!("[bm25] avgdl = {:.4}", fwd.avgdl);
                (index::invert(&fwd.csr), fwd.vocab, fwd.avgdl)
            };
            let mut params = BTreeMap::new();
            params.insert("k1".to_owned(), serde_json::json!(k1));
            params.insert("b".to_owned(), serde_json::json!(b));
            params.insert("avgdl".to_owned(), serde_json::json!(avgdl));
            params.insert(
                "analyzer".to_owned(),
                serde_json::json!("lowercase+alnum+possessive+lucene-stopwords+snowball-english"),
            );
            finish_build(
                &idx,
                &vocab,
                &out,
                BuildInfo {
                    model: "bm25",
                    sources: vec![display(&collection)],
                    params,
                    dropped: DropCounts::default(),
                    t0,
                },
            )
        }
    }
}

#[derive(Serialize)]
struct SearchReport<'a> {
    run_name: &'a str,
    index: String,
    queries: String,
    format: QFormat,
    k: usize,
    threads: usize,
    peak_rss_bytes: u64,
    query_terms_total: u64,
    query_terms_unknown: u64,
    #[serde(flatten)]
    stats: query::SearchStats,
}

fn load_vocab_sidecar(index_path: &Path) -> Result<Vocab> {
    Vocab::load(&rinv::vocab_path(index_path))
}

/// Reads the qids of a `--qid-list` file: one per line, surrounding whitespace trimmed, blank
/// lines ignored.
fn read_qid_list(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read qid list {path:?}"))?;
    let list: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();
    ensure!(!list.is_empty(), "qid list {path:?} is empty");
    Ok(list)
}

/// Errors on a repeated qid (a query set must identify its queries uniquely).
fn ensure_unique_qids(qs: &QuerySet, what: &Path) -> Result<()> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(qs.qids.len());
    for q in &qs.qids {
        ensure!(seen.insert(q.as_str()), "duplicate qid {q:?} in {what:?}");
    }
    Ok(())
}

/// Restricts `qs` to the qids in `wanted`, **keeping the query set's order**. Errors (naming a
/// few offenders) if any wanted qid is not in the set.
fn restrict_to_qids(qs: QuerySet, wanted: &[String]) -> Result<QuerySet> {
    let want: HashSet<&str> = wanted.iter().map(String::as_str).collect();
    let have: HashSet<&str> = qs.qids.iter().map(String::as_str).collect();
    let mut missing: Vec<&str> = want.difference(&have).copied().collect();
    if !missing.is_empty() {
        missing.sort_unstable();
        let shown: Vec<&str> = missing.iter().copied().take(5).collect();
        bail!(
            "{} qid(s) of the qid list are not in the query set (first: {shown:?})",
            missing.len()
        );
    }
    let mut out = QuerySet::new();
    out.qids.reserve(want.len());
    out.terms.reserve(want.len());
    for (qid, terms) in qs.qids.into_iter().zip(qs.terms) {
        if want.contains(qid.as_str()) {
            out.qids.push(qid);
            out.terms.push(terms);
        }
    }
    ensure!(!out.is_empty(), "the qid list selects no queries");
    Ok(out)
}

/// Reads a query file in `format` and maps it to the term ids of the index at `index_path`
/// (which has `num_terms` terms). Duplicate qids are an error. With `qid_list`, the set is then
/// restricted to those qids (in the set's own order; the returned load statistics still describe
/// the whole file); an empty list or an empty result is an error.
fn load_queries(
    format: QFormat,
    queries_path: &Path,
    qids: Option<&Path>,
    qid_list: Option<&Path>,
    index_path: &Path,
    num_terms: u32,
) -> Result<(QuerySet, ingest::queries::QueryLoadStats)> {
    let (queries, stats) = match format {
        QFormat::SpladeBin => {
            let qids = qids.context("--format splade-bin requires --qids <queries_ids.npy>")?;
            let qs = ingest::seismic::read_seismic_queries(queries_path, qids)?;
            // Component ids are used directly (no vocabulary lookup), so nothing is unknown.
            let stats = ingest::queries::QueryLoadStats {
                total_terms: qs.terms.iter().map(|t| t.len() as u64).sum(),
                unknown_terms: 0,
            };
            (qs, stats)
        }
        QFormat::Pretokenized => {
            let vocab = load_vocab_sidecar(index_path)?;
            ingest::queries::read_pretokenized_queries(queries_path, &vocab)?
        }
        QFormat::Text => {
            let vocab = load_vocab_sidecar(index_path)?;
            ingest::queries::read_text_queries(
                queries_path,
                &vocab,
                &ingest::bm25::Analyzer::new(),
            )?
        }
    };
    ensure_unique_qids(&queries, queries_path)?;
    let queries = match qid_list {
        Some(p) => restrict_to_qids(queries, &read_qid_list(p)?)
            .with_context(|| format!("qid list {p:?} vs queries {queries_path:?}"))?,
        None => queries,
    };
    if let Some(m) = queries.max_term() {
        ensure!(
            m < num_terms,
            "query term id {m} >= index vocabulary size {num_terms} (wrong index for these \
             queries?)"
        );
    }
    Ok((queries, stats))
}

fn search(a: SearchArgs) -> Result<()> {
    let t_load = Instant::now();
    let idx = rinv::load(&a.index)?;
    eprintln!(
        "[search] loaded {} ({} docs, {} terms, {} postings) in {:.1}s",
        a.index.display(),
        idx.num_docs,
        idx.num_terms(),
        idx.num_postings(),
        t_load.elapsed().as_secs_f64()
    );
    let (queries, qstats) = load_queries(
        a.format,
        &a.queries,
        a.qids.as_deref(),
        a.qid_list.as_deref(),
        &a.index,
        idx.num_terms(),
    )?;
    let empty = queries.num_empty();
    eprintln!(
        "[search] {} queries ({} empty); unknown query terms {}/{}",
        queries.len(),
        empty,
        qstats.unknown_terms,
        qstats.total_terms
    );

    let t = Instant::now();
    let results = query::exhaustive_search(&idx, &queries, a.k);
    let wall = t.elapsed().as_secs_f64();
    let stats = query::summarize(&results, empty, wall);

    ensure_parent(&a.out)?;
    let mut w = BufWriter::new(
        std::fs::File::create(&a.out).with_context(|| format!("create {:?}", a.out))?,
    );
    for (qid, r) in queries.qids.iter().zip(&results) {
        trec::write_trec_run(&mut w, qid, &r.top, &a.run_name)?;
    }
    w.flush()?;

    let rep = SearchReport {
        run_name: &a.run_name,
        index: display(&a.index),
        queries: display(&a.queries),
        format: a.format,
        k: a.k,
        threads: rayon::current_num_threads(),
        peak_rss_bytes: peak_rss_bytes(),
        query_terms_total: qstats.total_terms,
        query_terms_unknown: qstats.unknown_terms,
        stats,
    };
    let json = serde_json::to_string_pretty(&rep)?;
    println!("{json}");
    if let Some(p) = &a.report {
        ensure_parent(p)?;
        std::fs::write(p, &json).with_context(|| format!("write {p:?}"))?;
    }
    Ok(())
}

fn check_gt(a: CheckGtArgs) -> Result<()> {
    let run = trec::read_trec_run(common::io::open_maybe_gz(&a.run)?)?;
    let gt = query::parse_groundtruth(common::io::open_maybe_gz(&a.groundtruth)?)?;
    let doc_ids = npy::read_npy_u32_ids(&a.doc_ids)?;
    let qids = npy::read_npy_unicode_1d(&a.qids)?;
    let rep = query::check_groundtruth(&run, &gt, &doc_ids, &qids)?;
    let json = serde_json::to_string_pretty(&rep)?;
    println!("{json}");
    eprintln!(
        "[check-gt] {} queries: exact {} ({:.4}), tie-aware {} ({:.4}), max |score diff| {:.3e}, missing {}",
        rep.num_queries,
        rep.exact,
        rep.exact_rate,
        rep.tie_aware,
        rep.tie_aware_rate,
        rep.max_abs_score_diff,
        rep.missing_from_run
    );
    if let Some(p) = &a.report {
        ensure_parent(p)?;
        std::fs::write(p, &json).with_context(|| format!("write {p:?}"))?;
    }
    Ok(())
}

fn stats(index_path: &Path) -> Result<()> {
    let idx = rinv::load(index_path)?;
    let dropped = rinv::load_meta(index_path)
        .map(|m| m.stats.dropped)
        .unwrap_or_default();
    let s = IndexStats::compute(&idx, dropped);
    println!("{}", serde_json::to_string_pretty(&s)?);
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(n) = cli.threads {
        if n == 0 {
            bail!("--threads must be >= 1");
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .context("configuring thread pool")?;
    }
    match cli.cmd {
        Cmd::Build(b) => build(b),
        Cmd::Search(a) => search(a),
        Cmd::CheckGt(a) => check_gt(a),
        Cmd::Stats { index } => stats(&index),
        Cmd::Profile(p) => profile::run(p),
        Cmd::Quant(q) => quant::run(q),
        Cmd::Lsx(l) => lsx::run(l),
        Cmd::Prune(p) => prune::run(p),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::tmp::TempDir;

    /// Writes a 4-query Seismic file (qids "10", "20", "30", "40") and returns its paths.
    fn fixture(dir: &TempDir) -> (PathBuf, PathBuf) {
        let rows = vec![
            (vec![1u32], vec![1.0f32]),
            (vec![2], vec![1.0]),
            (vec![3], vec![1.0]),
            (vec![4], vec![1.0]),
        ];
        let bin = dir.path().join("q.bin");
        let ids = dir.path().join("q_ids.npy");
        std::fs::write(&bin, ingest::seismic::encode_seismic(&rows)).unwrap();
        std::fs::write(&ids, npy::encode_unicode_1d(&["10", "20", "30", "40"], 4)).unwrap();
        (bin, ids)
    }

    #[test]
    fn qid_list_keeps_the_query_sets_order_and_rejects_missing_qids() {
        let dir = TempDir::new("qidlist");
        let (bin, ids) = fixture(&dir);
        let idx = dir.path().join("unused.rinv");

        // The list is in a different order, has blank lines, CRLF, a duplicate: the *set's*
        // order wins.
        let list = dir.path().join("list.txt");
        std::fs::write(&list, "40\r\n\n 10 \n40\n").unwrap();
        let (qs, st) =
            load_queries(QFormat::SpladeBin, &bin, Some(&ids), Some(&list), &idx, 100).unwrap();
        assert_eq!(qs.qids, ["10", "40"]);
        assert_eq!(qs.terms[0], vec![(1, 1.0)]);
        assert_eq!(qs.terms[1], vec![(4, 1.0)]);
        assert_eq!(st.total_terms, 4); // statistics describe the whole file

        // Without a list nothing changes.
        let (all, _) = load_queries(QFormat::SpladeBin, &bin, Some(&ids), None, &idx, 100).unwrap();
        assert_eq!(all.qids, ["10", "20", "30", "40"]);

        // A listed qid that is not in the set is an error that names it.
        std::fs::write(&list, "10\n99\n").unwrap();
        let err =
            load_queries(QFormat::SpladeBin, &bin, Some(&ids), Some(&list), &idx, 100).unwrap_err();
        assert!(format!("{err:#}").contains("99"), "{err:#}");

        // An empty list is an error, not an empty query set.
        std::fs::write(&list, "\n \n").unwrap();
        let err =
            load_queries(QFormat::SpladeBin, &bin, Some(&ids), Some(&list), &idx, 100).unwrap_err();
        assert!(format!("{err:#}").contains("empty"), "{err:#}");
    }

    #[test]
    fn duplicate_qids_are_rejected() {
        let dir = TempDir::new("dupq");
        let (bin, _) = fixture(&dir);
        let ids = dir.path().join("dup_ids.npy");
        std::fs::write(&ids, npy::encode_unicode_1d(&["10", "20", "10", "40"], 4)).unwrap();
        let err = load_queries(
            QFormat::SpladeBin,
            &bin,
            Some(&ids),
            None,
            &dir.path().join("x.rinv"),
            100,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("duplicate qid"), "{err:#}");
    }

    #[test]
    fn restrict_to_qids_is_pure_and_ordered() {
        let mut qs = QuerySet::new();
        for q in ["b", "a", "c"] {
            qs.push(q, [(1, 1.0)]);
        }
        let got = restrict_to_qids(qs.clone(), &["c".into(), "b".into()]).unwrap();
        assert_eq!(got.qids, ["b", "c"]);
        assert!(restrict_to_qids(qs, &["z".into()]).is_err());
    }
}
