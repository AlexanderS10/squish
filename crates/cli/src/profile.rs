//! `lsr profile global|terms|compare`: argument handling for the `profiler` crate.

use crate::{QFormat, load_queries, load_vocab_sidecar};
use anyhow::{Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use common::trec;
use index::{InvertedIndex, rinv};
use profiler::compare::{self, ModelData, Models, Params};
use profiler::{IndexRef, Provenance, global, terms};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Subcommand)]
pub(crate) enum ProfileCmd {
    /// Weight distribution over all postings: percentiles, floor, histograms, per-doc shape.
    Global(GlobalArgs),
    /// Per-term list shape, DF strata, MaxScore distribution and query-side diagnostics.
    Terms(TermsArgs),
    /// Cross-model term case studies with BM25 as the lexical ground truth.
    Compare(CompareArgs),
}

#[derive(Args)]
pub(crate) struct ModelArgs {
    /// Raw f32 `.rinv` index (its `.vocab` and `.meta.json` sidecars sit next to it).
    #[arg(long)]
    index: PathBuf,
    /// Model name; used as the output sub-directory (bm25, deepimpact, splade).
    #[arg(long)]
    model: String,
    /// Root of the small, tracked summaries.
    #[arg(long, default_value = "results/phase1")]
    results_dir: PathBuf,
}

#[derive(Args)]
pub(crate) struct GlobalArgs {
    #[command(flatten)]
    common: ModelArgs,
}

#[derive(Args)]
pub(crate) struct TermsArgs {
    #[command(flatten)]
    common: ModelArgs,
    /// Root of the large tables (git-ignored).
    #[arg(long, default_value = "artifacts/phase1")]
    artifacts_dir: PathBuf,
    /// Query file format (enables the query statistics).
    #[arg(long, value_enum, requires = "queries")]
    format: Option<QFormat>,
    /// Query file, in the --format given.
    #[arg(long, requires = "format")]
    queries: Option<PathBuf>,
    /// queries_ids.npy (required for --format splade-bin).
    #[arg(long, requires = "queries")]
    qids: Option<PathBuf>,
    /// Exhaustive-search TREC run of these queries on this index (enables UB tightness).
    #[arg(long, requires = "queries")]
    run: Option<PathBuf>,
}

#[derive(Args)]
pub(crate) struct CompareArgs {
    /// BM25 index (the lexical ground truth).
    #[arg(long)]
    bm25: PathBuf,
    /// DeepImpact index.
    #[arg(long)]
    deepimpact: PathBuf,
    /// SPLADE index.
    #[arg(long)]
    splade: PathBuf,
    /// Words to study.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "kangaroo,dog,the,what,cancer,money,python,nyu"
    )]
    terms: Vec<String>,
    /// Additional words drawn from each BM25 document-frequency stratum.
    #[arg(long, default_value_t = 5)]
    strata_sample: usize,
    /// Seed of the strata sample.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Words that also get a lexical / expansion weight histogram.
    #[arg(long, value_delimiter = ',', default_value = "kangaroo,dog")]
    hist_terms: Vec<String>,
    /// Root of the small, tracked summaries (outputs go to its `compare/`).
    #[arg(long, default_value = "results/phase1")]
    results_dir: PathBuf,
}

fn load_index(path: &Path) -> Result<InvertedIndex> {
    let t = Instant::now();
    let idx = rinv::load(path)?;
    eprintln!(
        "[profile] loaded {} ({} docs, {} terms, {} postings) in {:.1}s",
        path.display(),
        idx.num_docs,
        idx.num_terms(),
        idx.num_postings(),
        t.elapsed().as_secs_f64()
    );
    Ok(idx)
}

/// Provenance of this invocation: the exact command line and the input indexes.
fn provenance(indexes: &[(&str, &Path)]) -> Provenance {
    Provenance {
        cli_args: std::env::args_os()
            .map(|a| a.to_string_lossy().into_owned())
            .collect(),
        indexes: indexes
            .iter()
            .map(|&(model, path)| (model.to_owned(), IndexRef::from_path(path)))
            .collect::<BTreeMap<_, _>>(),
    }
}

/// Warns if the index metadata names a different model than the one it is used as.
fn check_model(prov: &Provenance, model: &str) {
    let Some(meta) = prov.indexes.get(model).and_then(|i| i.build_meta.as_ref()) else {
        return;
    };
    if !meta.model.starts_with(model) {
        eprintln!(
            "[profile] warning: index used as {model:?} was built as {:?}",
            meta.model
        );
    }
}

fn run_global(a: GlobalArgs) -> Result<()> {
    let m = &a.common;
    // Fail on a bad model name before spending time on the index.
    profiler::output::model_dir(&m.results_dir, &m.model)?;
    let prov = provenance(&[(&m.model, &m.index)]);
    check_model(&prov, &m.model);
    let analysis = global::analyze(load_index(&m.index)?)?;
    global::write(&analysis, &m.results_dir, &m.model, &prov)?;
    eprintln!(
        "[profile] wrote {}/{}/global.json",
        m.results_dir.display(),
        m.model
    );
    Ok(())
}

fn run_terms(a: TermsArgs) -> Result<()> {
    let m = &a.common;
    profiler::output::model_dir(&m.results_dir, &m.model)?;
    let prov = provenance(&[(&m.model, &m.index)]);
    check_model(&prov, &m.model);
    let idx = load_index(&m.index)?;
    let vocab = load_vocab_sidecar(&m.index)?;
    let input = match (a.format, &a.queries) {
        (Some(format), Some(path)) => {
            let (queries, stats) = load_queries(
                format,
                path,
                a.qids.as_deref(),
                None,
                &m.index,
                idx.num_terms(),
            )?;
            let run = match &a.run {
                Some(p) => Some((
                    p.display().to_string(),
                    trec::read_trec_run(common::io::open_maybe_gz(p)?)
                        .with_context(|| format!("reading run {p:?}"))?,
                )),
                None => None,
            };
            Some(terms::QueryInput {
                queries,
                format: format
                    .to_possible_value()
                    .map(|v| v.get_name().to_owned())
                    .unwrap_or_default(),
                path: path.display().to_string(),
                total_terms: stats.total_terms,
                unknown_terms: stats.unknown_terms,
                run,
            })
        }
        _ => None,
    };
    let analysis = terms::analyze(&idx, input.as_ref())?;
    terms::write(
        &analysis,
        &vocab,
        &m.results_dir,
        &a.artifacts_dir,
        &m.model,
        &prov,
    )?;
    eprintln!(
        "[profile] wrote {}/{}/terms.json",
        m.results_dir.display(),
        m.model
    );
    Ok(())
}

fn run_compare(a: CompareArgs) -> Result<()> {
    let prov = provenance(&[
        ("bm25", &a.bm25),
        ("deepimpact", &a.deepimpact),
        ("splade", &a.splade),
    ]);
    for m in compare::Model::ALL {
        check_model(&prov, m.name());
    }
    let load = |p: &Path| -> Result<ModelData> {
        // The small sidecar first, so a missing file fails before the big load.
        let vocab = load_vocab_sidecar(p)?;
        Ok(ModelData {
            idx: load_index(p)?,
            vocab,
        })
    };
    let models = Models {
        bm25: load(&a.bm25)?,
        deepimpact: load(&a.deepimpact)?,
        splade: load(&a.splade)?,
    };
    let analysis = compare::analyze(
        &models,
        &Params {
            terms: a.terms,
            strata_sample: a.strata_sample,
            seed: a.seed,
            hist_terms: a.hist_terms,
        },
    )?;
    compare::write(&analysis, &a.results_dir, &prov)?;
    eprintln!(
        "[profile] {} words -> {}/compare/",
        analysis.cases.len(),
        a.results_dir.display()
    );
    Ok(())
}

pub(crate) fn run(cmd: ProfileCmd) -> Result<()> {
    match cmd {
        ProfileCmd::Global(a) => run_global(a),
        ProfileCmd::Terms(a) => run_terms(a),
        ProfileCmd::Compare(a) => run_compare(a),
    }
}
