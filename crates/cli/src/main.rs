//! `lsr` - the command line: build raw `f32` inverted indexes, run exhaustive search, write
//! TREC runs, check SPLADE results against the bundled ground truth (Phase 0) and profile the
//! indexes (Phase 1).
//!
//! ```text
//! lsr build splade|deepimpact|bm25 ...   # ingest + invert + save .rinv (+ .vocab, .meta.json)
//! lsr search --index X.rinv --format splade-bin|pretokenized|text --queries Q --run-name N --out R
//! lsr check-gt --run R --groundtruth G --doc-ids D --qids Q
//! lsr stats --index X.rinv
//! lsr profile global  --index X.rinv --model M
//! lsr profile terms   --index X.rinv --model M [--format F --queries Q [--qids I] [--run R]]
//! lsr profile compare --bm25 A.rinv --deepimpact B.rinv --splade C.rinv [--terms a,b]
//! ```
//!
//! Always run with `cargo run --release -p cli -- ...` (or `target/release/lsr`).

#![forbid(unsafe_code)]

mod profile;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use common::{QuerySet, Vocab, npy, peak_rss_bytes, trec};
use index::{DropCounts, IndexMeta, IndexStats, InvertedIndex, rinv};
use serde::Serialize;
use std::collections::BTreeMap;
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

/// Reads a query file in `format` and maps it to the term ids of the index at `index_path`
/// (which has `num_terms` terms).
fn load_queries(
    format: QFormat,
    queries_path: &Path,
    qids: Option<&Path>,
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
    }
}
