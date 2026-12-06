//! `lsr quant sweep`: the Phase 2 impact-quantization sweep (spec `docs/phase2-quantize-spec.md`
//! section 6.1).
//!
//! ```text
//! lsr quant sweep --index indexes/<m>.f32.rinv --model <m> --configs scripts/phase2_configs.json
//!    --set name=dev,format=splade-bin,queries=..,qids=..[,qid-list=..][,oracle=runs/..trec]   (repeatable)
//!    --k 1000 --batch 16 --out-runs runs/phase2/<m> --out-results results/phase2/<m>
//!    [--out-artifacts artifacts/phase2/<m>] [--only id1,id2] [--fit-only] [--max-queries N]
//!    [--coverage-set train] [--native-dict-implied]
//! ```
//!
//! Stages:
//! 1. load the `.rinv`, build the [`GridIndex`], per-term counts and the global histogram;
//! 2. fit every config (parallel), measure reconstruction error and exact space, write the
//!    codebooks and `configs.jsonl`, then drop the counts and the histogram;
//! 3. run batches of `batch - 1` configs plus the identity slot through the batched native-grid
//!    scorer, check the identity results against the stored oracle runs, write the run files and
//!    the overlap tables;
//! 4. write `sweep_meta.json` (provenance).

use crate::sha256::sha256_hex;
use crate::{QFormat, load_queries, read_qid_list, restrict_to_qids};
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Subcommand, ValueEnum};
use common::{DocId, QuerySet, ScoredDoc, TermId, peak_rss_bytes, trec};
use index::{GridIndex, rinv};
use quantize::config::Scope;
use quantize::error::{ErrorStats, error_stats_with_max, global_max};
use quantize::space::{
    BLOCK_SIZES, BlockMaxLevels, DEFAULT_BLOCK, ImpactCoding, Overheads, SpaceReport,
    directory_bytes, docid_space, impact_space, native_width, space_report,
};
use quantize::{
    Codebook, ConfigFitReport, QuantConfig, TermCodebooks, TermCounts, fit_configs, global_hist,
    load_configs, query_coverage,
};
use query::{SearchResult, Slot, grid_batch_search_dyn};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::BuildHasher;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Overlap is reported at these two depths (spec section 5.3).
const OV_SMALL: usize = 10;
const OV_LARGE: usize = 1000;

/// Header of `overlap.tsv`.
const OVERLAP_HEADER: &str = "config\tset\tqueries\tscored\tskipped_empty\tshort_oracle\t\
overlap10\toverlap1000\tidentical10\tmean_postings\tbatch_wall_s\tbatch_id";

/// The query-set name whose queries define `pt_query_coverage`.
const COVERAGE_SET: &str = "train";

/// The only supported number of results per query.
const REQUIRED_K: usize = 1000;

/// Header of the per-query overlap files.
const PERQUERY_HEADER: &str = "config\tqid\tov10\tov1000";

#[derive(Subcommand)]
pub(crate) enum QuantCmd {
    /// Fit all codebooks, then score every config over the query sets in batched passes.
    Sweep(SweepArgs),
}

/// One `--set name=..,format=..,queries=..[,qids=..][,qid-list=..][,oracle=..]` query set.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SetSpec {
    /// Short name (file-name safe): used in output paths and the `set` column.
    pub(crate) name: String,
    pub(crate) format: QFormat,
    pub(crate) queries: PathBuf,
    /// `queries_ids.npy` (required for `splade-bin`).
    pub(crate) qids: Option<PathBuf>,
    /// Restricts the set to these qids (set order kept).
    pub(crate) qid_list: Option<PathBuf>,
    /// Stored exact run the identity results must reproduce.
    pub(crate) oracle: Option<PathBuf>,
}

/// Parses one `--set` value (`key=value` pairs separated by commas; paths must not contain
/// commas).
pub(crate) fn parse_set(s: &str) -> std::result::Result<SetSpec, String> {
    let mut kv: BTreeMap<&str, &str> = BTreeMap::new();
    for part in s.split(',') {
        let (k, v) = part
            .split_once('=')
            .ok_or_else(|| format!("expected key=value, got {part:?}"))?;
        if !["name", "format", "queries", "qids", "qid-list", "oracle"].contains(&k) {
            return Err(format!("unknown --set key {k:?}"));
        }
        if v.is_empty() {
            return Err(format!("--set key {k:?} has an empty value"));
        }
        if kv.insert(k, v).is_some() {
            return Err(format!("--set key {k:?} given twice"));
        }
    }
    let need = |k: &str| {
        kv.get(k)
            .copied()
            .ok_or_else(|| format!("--set needs `{k}=`"))
    };
    let name = need("name")?;
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(format!("--set name {name:?} must match [A-Za-z0-9_-]+"));
    }
    let format = <QFormat as ValueEnum>::from_str(need("format")?, true)
        .map_err(|e| format!("--set format: {e}"))?;
    let path = |k: &str| kv.get(k).map(PathBuf::from);
    if matches!(format, QFormat::SpladeBin) && !kv.contains_key("qids") {
        return Err("--set format=splade-bin needs `qids=`".into());
    }
    Ok(SetSpec {
        name: name.to_owned(),
        format,
        queries: PathBuf::from(need("queries")?),
        qids: path("qids"),
        qid_list: path("qid-list"),
        oracle: path("oracle"),
    })
}

#[derive(Args)]
pub(crate) struct SweepArgs {
    /// Raw f32 `.rinv` index (its `.vocab` sidecar sits next to it).
    #[arg(long)]
    index: PathBuf,
    /// Model label (names the output directories and `sweep_meta.json`).
    #[arg(long)]
    model: String,
    /// Config grid JSON (`scripts/phase2_configs.json`).
    #[arg(long)]
    configs: PathBuf,
    /// Query set (repeatable): `name=..,format=splade-bin|pretokenized|text,queries=..`
    /// `[,qids=..][,qid-list=..][,oracle=..]`.
    #[arg(long = "set", value_parser = parse_set, required = true)]
    sets: Vec<SetSpec>,
    /// Results kept per query; must be 1000 (Overlap@1000 / R@1000 are part of the output
    /// contract).
    #[arg(long, default_value_t = 1000)]
    k: usize,
    /// Slots per scoring pass: `batch - 1` configs plus the identity slot (2..=16).
    #[arg(long, default_value_t = 16)]
    batch: usize,
    /// Run files go to `<out-runs>/<set>/<config id>.trec` (git-ignored). Like the other output
    /// roots it is written as `<root>.staging-<pid>` and renamed into place on success.
    #[arg(long)]
    out_runs: PathBuf,
    /// Tracked summaries: `configs.jsonl`, `codebooks/`, `overlap.tsv`, `sweep_meta.json`.
    #[arg(long)]
    out_results: PathBuf,
    /// Large git-ignored tables (default `artifacts/phase2/<model>`).
    #[arg(long)]
    out_artifacts: Option<PathBuf>,
    /// Only these config ids (comma separated).
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Fit, measure and write the codebooks, but do not score anything.
    #[arg(long)]
    fit_only: bool,
    /// Use only the first N queries of every set (pilot).
    #[arg(long)]
    max_queries: Option<usize>,
    /// Skip the check that the output roots live under `runs/phase2`, `results/phase2` and
    /// `artifacts/phase2` (tests and scratch runs). Overlap checks between the roots and the
    /// inputs always apply.
    #[arg(long)]
    allow_any_out: bool,
    /// Replace existing output directories (they are removed only after this run succeeds).
    /// Without it an existing output directory is an error.
    #[arg(long)]
    overwrite: bool,
    /// The native identity row's dictionary is implied (DeepImpact: code + 1), costing 0 bytes.
    #[arg(long)]
    native_dict_implied: bool,
}

/// Dispatches a `lsr quant` subcommand.
pub(crate) fn run(cmd: QuantCmd) -> Result<()> {
    match cmd {
        QuantCmd::Sweep(a) => sweep(a),
    }
}

// ---------------------------------------------------------------------------------------------
// Oracle comparison and overlap (pure functions, unit tested below)
// ---------------------------------------------------------------------------------------------

/// Describes the first difference between two ranked lists (documents and score **bits**), or
/// `None` if they are identical.
fn first_difference(got: &[ScoredDoc], want: &[ScoredDoc]) -> Option<String> {
    if let Some(i) = got
        .iter()
        .zip(want)
        .position(|(g, w)| g.doc != w.doc || g.score.to_bits() != w.score.to_bits())
    {
        return Some(format!(
            "rank {}: got doc {} score {} (bits {:#x}), want doc {} score {} (bits {:#x})",
            i + 1,
            got[i].doc,
            got[i].score,
            got[i].score.to_bits(),
            want[i].doc,
            want[i].score,
            want[i].score.to_bits()
        ));
    }
    (got.len() != want.len()).then(|| {
        format!(
            "length {} vs {} (first {} ranks agree)",
            got.len(),
            want.len(),
            got.len().min(want.len())
        )
    })
}

/// Builds the oracle lists aligned to `qids` from a parsed stored run and checks that the
/// identity results reproduce it exactly (qid, documents in order, score bits; the run-name
/// column is irrelevant after parsing). A query absent from the run counts as an empty result
/// (`write_trec_run` writes nothing for it).
///
/// `universe` is every qid of the **unfiltered** query file: a stored run may omit or contain
/// queries that `qid-list` / `--max-queries` excluded, but a qid that is not in the query file
/// at all means the oracle belongs to a different query set and is an error.
fn oracle_from_run<S: BuildHasher>(
    set: &str,
    qids: &[String],
    identity: &[SearchResult],
    run: &HashMap<String, Vec<ScoredDoc>, S>,
    universe: &HashSet<String>,
) -> Result<Vec<Vec<ScoredDoc>>> {
    ensure!(qids.len() == identity.len(), "{set}: result count mismatch");
    let mut foreign: Vec<&str> = run
        .keys()
        .map(String::as_str)
        .filter(|q| !universe.contains(*q))
        .collect();
    if !foreign.is_empty() {
        foreign.sort_unstable();
        bail!(
            "ORACLE MISMATCH in set {set:?}: the stored run has {} qid(s) that are not in the \
             query file at all (first: {:?})",
            foreign.len(),
            &foreign[..foreign.len().min(5)]
        );
    }
    let mut tops = Vec::with_capacity(qids.len());
    for (qid, r) in qids.iter().zip(identity) {
        let want: &[ScoredDoc] = run.get(qid).map_or(&[], Vec::as_slice);
        if let Some(d) = first_difference(&r.top, want) {
            bail!(
                "ORACLE MISMATCH in set {set:?}, qid {qid}: the identity slot does not reproduce \
                 the stored run ({d})"
            );
        }
        tops.push(want.to_vec());
    }
    Ok(tops)
}

/// The oracle ranked lists plus sorted doc-id prefixes for fast set intersection.
struct Oracle {
    tops: Vec<Vec<ScoredDoc>>,
    /// Sorted doc ids of the first [`OV_SMALL`] results.
    sorted_small: Vec<Vec<DocId>>,
    /// Sorted doc ids of the first [`OV_LARGE`] results.
    sorted_large: Vec<Vec<DocId>>,
}

/// Returns the sorted document IDs of the first `k` entries in `top`.
fn sorted_prefix(top: &[ScoredDoc], k: usize) -> Vec<DocId> {
    let mut v: Vec<DocId> = top.iter().take(k).map(|s| s.doc).collect();
    v.sort_unstable();
    v
}

impl Oracle {
    /// Builds an [`Oracle`] from per-query ranked lists, pre-sorting the top-10 and top-1000
    /// prefixes for fast set-overlap checks.
    fn new(tops: Vec<Vec<ScoredDoc>>) -> Self {
        let sorted_small = tops.iter().map(|t| sorted_prefix(t, OV_SMALL)).collect();
        let sorted_large = tops.iter().map(|t| sorted_prefix(t, OV_LARGE)).collect();
        Self {
            tops,
            sorted_small,
            sorted_large,
        }
    }
}

/// Aggregated overlap of one config on one set (spec section 5.3).
#[derive(Clone, Debug, Default, PartialEq)]
struct OverlapSummary {
    /// Queries in the set.
    queries: usize,
    /// Queries with a non-empty oracle list (the overlap denominator).
    scored: usize,
    /// Queries skipped because the oracle list is empty.
    skipped_empty: usize,
    /// Scored queries whose oracle list has fewer than [`OV_LARGE`] results.
    short_oracle: usize,
    /// Mean `|top10(Q) & top10(O)| / |top10(O)|` over scored queries.
    overlap10: f64,
    /// The same at depth [`OV_LARGE`].
    overlap1000: f64,
    /// Scored queries whose top-10 *set* equals the oracle's.
    identical10: usize,
    /// Mean postings visited over all queries.
    mean_postings: f64,
}

/// Per-query `(ov10, ov1000)`; `None` for skipped queries.
type PerQuery = Vec<Option<(f64, f64)>>;

/// `ov_k(q) = |top_k(Q) & top_k(O)| / |top_k(O)|` per query, aggregated.
fn overlap(oracle: &Oracle, results: &[SearchResult]) -> (OverlapSummary, PerQuery) {
    assert_eq!(oracle.tops.len(), results.len());
    let mut s = OverlapSummary {
        queries: results.len(),
        ..Default::default()
    };
    let (mut sum10, mut sum1000) = (0.0f64, 0.0f64);
    let mut per = Vec::with_capacity(results.len());
    let mut postings = 0u64;
    for (qi, r) in results.iter().enumerate() {
        postings += r.postings_visited;
        let o = &oracle.tops[qi];
        if o.is_empty() {
            s.skipped_empty += 1;
            per.push(None);
            continue;
        }
        s.scored += 1;
        s.short_oracle += usize::from(o.len() < OV_LARGE);
        let inter = |k: usize, sorted: &[DocId]| {
            r.top
                .iter()
                .take(k)
                .filter(|x| sorted.binary_search(&x.doc).is_ok())
                .count()
        };
        let (so, sl) = (&oracle.sorted_small[qi], &oracle.sorted_large[qi]);
        let (i10, i1000) = (inter(OV_SMALL, so), inter(OV_LARGE, sl));
        let (ov10, ov1000) = (i10 as f64 / so.len() as f64, i1000 as f64 / sl.len() as f64);
        sum10 += ov10;
        sum1000 += ov1000;
        s.identical10 += usize::from(i10 == so.len() && r.top.len().min(OV_SMALL) == so.len());
        per.push(Some((ov10, ov1000)));
    }
    let n = s.scored.max(1) as f64;
    s.overlap10 = sum10 / n;
    s.overlap1000 = sum1000 / n;
    s.mean_postings = postings as f64 / results.len().max(1) as f64;
    (s, per)
}

// ---------------------------------------------------------------------------------------------
// Output helpers
// ---------------------------------------------------------------------------------------------

/// Writes per-query `results` as a 6-column TREC run file at `path`.
pub(crate) fn write_run(
    path: &Path,
    qids: &[String],
    results: &[SearchResult],
    run_name: &str,
) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("mkdir {d:?}"))?;
    }
    let mut w = BufWriter::with_capacity(
        1 << 20,
        std::fs::File::create(path).with_context(|| format!("create {path:?}"))?,
    );
    for (qid, r) in qids.iter().zip(results) {
        trec::write_trec_run(&mut w, qid, &r.top, run_name)?;
    }
    w.flush()?;
    Ok(())
}

/// Opens `path` for appending, writing `header` first if the file is new or empty.
fn open_append(path: &Path, header: &str) -> Result<BufWriter<std::fs::File>> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("mkdir {d:?}"))?;
    }
    let fresh = std::fs::metadata(path)
        .map(|m| m.len() == 0)
        .unwrap_or(true);
    let mut w = BufWriter::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("open {path:?}"))?,
    );
    if fresh {
        writeln!(w, "{header}")?;
    }
    Ok(w)
}

/// Serializes `value` as pretty-printed JSON with a trailing newline to `path`.
fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("mkdir {d:?}"))?;
    }
    let mut w =
        BufWriter::new(std::fs::File::create(path).with_context(|| format!("create {path:?}"))?);
    serde_json::to_writer_pretty(&mut w, value).with_context(|| format!("write {path:?}"))?;
    writeln!(w)?;
    w.flush()?;
    Ok(())
}

/// Output of `git` with `args`, or `None` if it cannot be run.
pub(crate) fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Wall time and peak RSS at the end of each stage.
struct Stages {
    last: Instant,
    rows: Vec<serde_json::Value>,
}

impl Stages {
    /// Starts timing from now with an empty stage log.
    fn new() -> Self {
        Self {
            last: Instant::now(),
            rows: Vec::new(),
        }
    }

    /// Records the elapsed wall time and current peak RSS for stage `name`, then resets the timer.
    fn mark(&mut self, name: &str) {
        let secs = self.last.elapsed().as_secs_f64();
        self.last = Instant::now();
        eprintln!(
            "[sweep] stage {name}: {secs:.1}s (peak RSS {:.2} GB)",
            peak_rss_bytes() as f64 / 1e9
        );
        self.rows.push(serde_json::json!({
            "stage": name,
            "wall_seconds": secs,
            "peak_rss_bytes_after": peak_rss_bytes(),
        }));
    }
}

/// Native identity description of `configs.jsonl`'s identity row.
#[derive(Serialize)]
struct NativeInfo {
    global_distinct: u64,
    width: u32,
    dictionary_implied: bool,
}

/// One line of `configs.jsonl`.
#[derive(Serialize)]
struct ConfigRow<'a> {
    id: &'a str,
    /// `"quant"` or `"identity"`.
    kind: &'static str,
    config: Option<&'a QuantConfig>,
    fit: Option<&'a ConfigFitReport>,
    error: Option<&'a ErrorStats>,
    space: &'a SpaceReport,
    /// Earlier config with bit-identical codebooks (the config still runs).
    duplicate_of: Option<&'a str>,
    /// Share of the postings visited by the coverage set's queries that lie in locally-coded
    /// lists; `None` if no coverage set exists.
    pt_query_coverage: Option<f64>,
    native: Option<NativeInfo>,
}

/// File of `results/phase2/<m>/codebooks/<id>.json` (tracked): the global codebook.
#[derive(Serialize)]
struct CodebookFile<'a> {
    id: &'a str,
    config: &'a QuantConfig,
    global: &'a Codebook,
    floor: Option<f32>,
    fit: &'a ConfigFitReport,
}

/// File of `artifacts/phase2/<m>/codebooks/<id>.json` (git-ignored): global + local codebooks.
#[derive(Serialize)]
struct LocalCodebookFile<'a> {
    id: &'a str,
    codebooks: &'a TermCodebooks,
}

/// Everything measured for one config in stage 2.
struct Measured {
    cbs: TermCodebooks,
    fit: ConfigFitReport,
    error: ErrorStats,
    space: SpaceReport,
    pt_query_coverage: f64,
}

/// A query set with its (lazily established) oracle.
struct SetData {
    spec: SetSpec,
    /// Qids of the whole query file, before `qid-list` / `--max-queries`.
    universe: HashSet<String>,
    universe_size: usize,
    /// The queries actually scored (the roster), in the set's own order.
    queries: QuerySet,
    /// The stored oracle run, parsed at load time (consumed by batch 0).
    oracle_run: Option<HashMap<String, Vec<ScoredDoc>>>,
    oracle: Option<Oracle>,
    roster_file: String,
    roster_sha256: String,
    oracle_sha256: Option<String>,
}

/// Loads the unfiltered query set described by `spec` against the index vocabulary.
fn load_set(
    spec: &SetSpec,
    index: &Path,
    num_terms: u32,
) -> Result<(QuerySet, ingest::queries::QueryLoadStats)> {
    load_queries(
        spec.format,
        &spec.queries,
        spec.qids.as_deref(),
        None, // the qid list is applied by the caller, which also needs the full universe
        index,
        num_terms,
    )
    .with_context(|| format!("loading query set {:?}", spec.name))
}

// ---------------------------------------------------------------------------------------------
// Output generations: staging directories, refusal to overwrite, atomic swap
// ---------------------------------------------------------------------------------------------

/// A final output directory and the sibling staging directory one invocation writes into.
#[derive(Clone, Debug)]
struct Root {
    dest: PathBuf,
    stage: PathBuf,
}

impl Root {
    /// `<dest>.staging-<pid>` next to `dest`.
    fn new(dest: &Path, pid: u32) -> Result<Self> {
        let name = dest
            .file_name()
            .with_context(|| format!("output path {dest:?} has no final component"))?
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            dest: dest.to_path_buf(),
            stage: dest.with_file_name(format!("{name}.staging-{pid}")),
        })
    }
}

/// Refuses to start if a final root exists (unless `overwrite`).
fn check_roots_free(roots: &[&Root], overwrite: bool) -> Result<()> {
    for r in roots {
        ensure!(
            overwrite || !r.dest.exists(),
            "output directory {:?} already exists; pass --overwrite to replace it (the old \
             contents are removed only after the new run succeeds)",
            r.dest
        );
    }
    Ok(())
}

/// Creates empty staging directories (a stale one with the same pid is removed first).
fn prepare_stages(roots: &[&Root]) -> Result<()> {
    for r in roots {
        if r.stage.exists() {
            std::fs::remove_dir_all(&r.stage)
                .with_context(|| format!("remove stale {:?}", r.stage))?;
        }
        std::fs::create_dir_all(&r.stage).with_context(|| format!("mkdir {:?}", r.stage))?;
    }
    Ok(())
}

/// `<dest>.old-<pid>`: where a replaced final directory is parked during the swap.
fn aside_path(r: &Root) -> Result<PathBuf> {
    let stage_name = r
        .stage
        .file_name()
        .with_context(|| format!("staging path {:?} has no final component", r.stage))?
        .to_string_lossy()
        .into_owned();
    // `<name>.staging-<pid>` -> `<name>.old-<pid>`.
    let (name, pid) = stage_name
        .rsplit_once(".staging-")
        .with_context(|| format!("unexpected staging name {stage_name:?}"))?;
    Ok(r.dest.with_file_name(format!("{name}.old-{pid}")))
}

/// Swaps the finished staging directories into place **without ever destroying a generation**.
///
/// `roots` are given in dependency order with the manifest-bearing root **last**.
/// 1. Each existing final directory is *renamed* aside to `<dest>.old-<pid>` (reverse order, so
///    the manifest disappears first and a half-swapped state never looks complete). Renames do
///    not depend on the directory's contents, so an undeletable file cannot stop them.
/// 2. Each staging directory is renamed to its final name (in order, the manifest last).
/// 3. Only then are the parked old directories removed, best effort: a failure there is only
///    reported (the new generation is already complete) and leaves `<dest>.old-<pid>` behind.
///
/// If step 1 or 2 fails, every rename already done is rolled back (new finals back to their
/// staging names, parked old finals back to their final names) and the error is returned; the
/// staging directories are kept for inspection. A root whose staging directory was never
/// created is skipped.
fn commit_roots(roots: &[&Root], overwrite: bool) -> Result<()> {
    let mut parked: Vec<(PathBuf, PathBuf)> = Vec::new(); // (dest, aside)
    let mut placed: Vec<(PathBuf, PathBuf)> = Vec::new(); // (stage, dest)
    let rollback = |parked: &[(PathBuf, PathBuf)], placed: &[(PathBuf, PathBuf)]| {
        for (stage, dest) in placed.iter().rev() {
            if let Err(e) = std::fs::rename(dest, stage) {
                eprintln!("[quant] ROLLBACK FAILED: rename {dest:?} -> {stage:?}: {e}");
            }
        }
        for (dest, aside) in parked.iter().rev() {
            if let Err(e) = std::fs::rename(aside, dest) {
                eprintln!("[quant] ROLLBACK FAILED: rename {aside:?} -> {dest:?}: {e}");
            }
        }
    };
    let result = (|| -> Result<()> {
        for r in roots.iter().rev() {
            if r.dest.exists() {
                ensure!(
                    overwrite,
                    "output directory {:?} appeared during the run",
                    r.dest
                );
                let aside = aside_path(r)?;
                ensure!(
                    !aside.exists(),
                    "{aside:?} already exists (left by an earlier swap); remove it and retry"
                );
                std::fs::rename(&r.dest, &aside)
                    .with_context(|| format!("park old {:?} -> {aside:?}", r.dest))?;
                parked.push((r.dest.clone(), aside));
            }
        }
        for r in roots {
            if !r.stage.exists() {
                continue;
            }
            if let Some(p) = r.dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(p).with_context(|| format!("mkdir {p:?}"))?;
            }
            std::fs::rename(&r.stage, &r.dest)
                .with_context(|| format!("rename {:?} -> {:?}", r.stage, r.dest))?;
            placed.push((r.stage.clone(), r.dest.clone()));
        }
        Ok(())
    })();
    if let Err(e) = result {
        rollback(&parked, &placed);
        return Err(e.context(
            "swapping the new generation into place failed; every rename was rolled back and the \
             staging directories were kept",
        ));
    }
    for (_, aside) in &parked {
        if let Err(e) = std::fs::remove_dir_all(aside) {
            eprintln!(
                "[quant] WARNING: the new generation is in place, but the old one parked at \
                 {aside:?} could not be removed ({e}); delete it by hand"
            );
        }
    }
    Ok(())
}

/// Removes this run's staging directories on any early exit (error or panic) before the swap.
/// It is disarmed **before** [`commit_roots`] starts: from then on the staging directories are
/// only ever renamed (never deleted), so a failed swap can never destroy the new generation.
struct StagingGuard {
    dirs: Vec<PathBuf>,
    armed: bool,
}

impl StagingGuard {
    /// Arms a drop guard that removes each root's staging directory unless [`Self::disarm`] is
    /// called.
    fn new(roots: &[&Root]) -> Self {
        Self {
            dirs: roots.iter().map(|r| r.stage.clone()).collect(),
            armed: true,
        }
    }

    /// Disarms the guard before committing staged directories into place.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.armed {
            for d in &self.dirs {
                let _ = std::fs::remove_dir_all(d);
            }
        }
    }
}

/// Is process `pid` alive? Asks `kill -0` (this crate forbids `unsafe`, so no libc). Any doubt
/// (no `kill` binary, permission error) counts as alive: a staging directory is only ever
/// removed when the system positively says `No such process`.
fn pid_alive(pid: u32) -> bool {
    match Command::new("kill").args(["-0", &pid.to_string()]).output() {
        Ok(o) => {
            o.status.success() || !String::from_utf8_lossy(&o.stderr).contains("No such process")
        }
        Err(_) => true,
    }
}

/// Removes `<root>.staging-<pid>` directories left behind by runs whose process is gone (killed
/// or crashed); live processes' staging directories and our own are kept.
fn remove_stale_stages(roots: &[&Root], own_pid: u32) {
    for r in roots {
        let (Some(parent), Some(name)) = (r.dest.parent(), r.dest.file_name()) else {
            continue;
        };
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let prefix = format!("{}.staging-", name.to_string_lossy());
        let Ok(rd) = std::fs::read_dir(parent) else {
            continue;
        };
        for e in rd.flatten() {
            let fname = e.file_name().to_string_lossy().into_owned();
            let Some(pid) = fname
                .strip_prefix(&prefix)
                .and_then(|s| s.parse::<u32>().ok())
            else {
                continue;
            };
            if pid != own_pid && !pid_alive(pid) {
                eprintln!("[sweep] removing stale staging directory {:?}", e.path());
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
}

/// Refuses to start while a parked `<root>.old-<pid>` directory exists next to any output root.
/// Such a directory means an earlier swap was interrupted (or could not delete the generation it
/// replaced); the matching staging directory may then hold the only copy of a finished
/// generation, so nothing is cleaned automatically and a human must decide what to keep.
fn refuse_parked_generations(roots: &[&Root]) -> Result<()> {
    for r in roots {
        let (Some(parent), Some(name)) = (r.dest.parent(), r.dest.file_name()) else {
            continue;
        };
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let prefix = format!("{}.old-", name.to_string_lossy());
        let Ok(rd) = std::fs::read_dir(parent) else {
            continue;
        };
        for e in rd.flatten() {
            let fname = e.file_name().to_string_lossy().into_owned();
            if fname
                .strip_prefix(&prefix)
                .is_some_and(|s| s.parse::<u32>().is_ok())
            {
                bail!(
                    "{:?} exists: an earlier generation swap was interrupted or could not remove \
                     the generation it replaced. Inspect it (and any matching `.staging-<pid>` \
                     directory), keep what you need, remove it, then rerun",
                    e.path()
                );
            }
        }
    }
    Ok(())
}

/// Makes `p` absolute, lexically cleans `.` / `..`, and resolves symlinks of its longest
/// existing prefix (the path itself may not exist yet).
fn absolutize(p: &Path) -> Result<PathBuf> {
    use std::path::Component;
    let joined = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()?.join(p)
    };
    let mut clean = PathBuf::new();
    for c in joined.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut base = clean.clone();
    while !base.exists() {
        match base.file_name() {
            Some(n) => tail.push(n.to_os_string()),
            None => break,
        }
        if !base.pop() {
            break;
        }
    }
    let mut out = base.canonicalize().unwrap_or(base);
    for n in tail.iter().rev() {
        out.push(n);
    }
    Ok(out)
}

/// Output-root hygiene: the three roots must be pairwise disjoint (not equal, not nested), must
/// not equal / contain / lie inside any input path (an `--overwrite` would delete the input), and
/// unless `allow_any` must live strictly under `runs/phase2`, `results/phase2` and
/// `artifacts/phase2` respectively.
fn validate_roots(
    runs: &Path,
    results: &Path,
    artifacts: &Path,
    inputs: &[&Path],
    allow_any: bool,
) -> Result<()> {
    let named = [
        ("--out-runs", runs),
        ("--out-results", results),
        ("--out-artifacts", artifacts),
    ];
    let abs: Vec<PathBuf> = named
        .iter()
        .map(|(_, p)| absolutize(p))
        .collect::<Result<_>>()?;
    for i in 0..abs.len() {
        for j in i + 1..abs.len() {
            ensure!(
                !abs[i].starts_with(&abs[j]) && !abs[j].starts_with(&abs[i]),
                "{} {:?} and {} {:?} are equal or nested",
                named[i].0,
                named[i].1,
                named[j].0,
                named[j].1
            );
        }
    }
    let inputs: Vec<PathBuf> = inputs
        .iter()
        .map(|p| absolutize(p))
        .collect::<Result<_>>()?;
    for ((name, orig), root) in named.iter().zip(&abs) {
        for inp in &inputs {
            ensure!(
                !root.starts_with(inp) && !inp.starts_with(root),
                "{name} {orig:?} overlaps the input {inp:?} (an --overwrite could delete it)"
            );
        }
    }
    if !allow_any {
        for ((name, orig), base) in
            named
                .iter()
                .zip(["runs/phase2", "results/phase2", "artifacts/phase2"])
        {
            let b = absolutize(Path::new(base))?;
            let r = absolutize(orig)?;
            ensure!(
                r.starts_with(&b) && r != b,
                "{name} {orig:?} must be a directory inside {base}/ (use --allow-any-out for scratch runs)"
            );
        }
    }
    Ok(())
}

/// Reads a stored oracle run **once**: the bytes that are hashed are exactly the bytes that are
/// parsed (strict reader). Returns the parsed run and the sha256 of the file. Compressed
/// oracles are refused (the hash must cover the parsed bytes).
fn read_oracle(path: &Path) -> Result<(HashMap<String, Vec<ScoredDoc>>, String)> {
    ensure!(
        path.extension().is_none_or(|e| e != "gz"),
        "oracle {path:?} must be an uncompressed run file"
    );
    let bytes = std::fs::read(path).with_context(|| format!("read oracle {path:?}"))?;
    let sha = sha256_hex(&bytes);
    let run = trec::read_trec_run_strict(&bytes[..])
        .with_context(|| format!("parsing oracle {path:?}"))?;
    Ok((run.into_iter().collect(), sha))
}

/// Config ids become file names and cross-script keys: `identity` is reserved, ids are unique
/// and match `[A-Za-z0-9._-]+` (and are not made only of dots).
fn validate_config_ids(cfgs: &[QuantConfig]) -> Result<()> {
    let mut seen: HashSet<&str> = HashSet::new();
    for c in cfgs {
        let id = c.id.as_str();
        ensure!(id != "identity", "config id `identity` is reserved");
        ensure!(
            !id.is_empty()
                && id
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
                && id.chars().any(|ch| ch != '.'),
            "config id {id:?} must match [A-Za-z0-9._-]+ (and not be only dots)"
        );
        ensure!(seen.insert(id), "duplicate config id {id:?}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The sweep
// ---------------------------------------------------------------------------------------------

/// Everything `configs.jsonl` / the scorer need that stage 2 produced.
struct Stage2 {
    measured: Vec<Measured>,
    dup_of: Vec<Option<usize>>,
}

/// Executes the full Phase 2 quantization sweep: validates inputs and staging roots, loads the
/// index and query sets, fits codebooks, computes error/space stats, scores all configs in
/// batches, verifies identity oracle equivalence, and atomically publishes outputs.
fn sweep(a: SweepArgs) -> Result<()> {
    let t_start = Instant::now();
    let mut stages = Stages::new();
    ensure!(
        (2..=16).contains(&a.batch),
        "--batch must be in 2..=16 (got {})",
        a.batch
    );
    ensure!(
        a.k == REQUIRED_K,
        "--k must be {REQUIRED_K} (the output contract: Overlap@1000 and R@1000); got {}",
        a.k
    );
    ensure!(a.max_queries != Some(0), "--max-queries must be >= 1");
    {
        let names: HashSet<&str> = a.sets.iter().map(|s| s.name.as_str()).collect();
        ensure!(names.len() == a.sets.len(), "duplicate --set names");
        ensure!(
            names.contains(COVERAGE_SET),
            "a --set named `{COVERAGE_SET}` is required: pt_query_coverage is computed from the \
             Train-tune queries only"
        );
    }
    // Fail fast on missing inputs before the multi-GB load.
    let mut must_exist: Vec<&Path> = vec![&a.index, &a.configs];
    for s in &a.sets {
        must_exist.push(&s.queries);
        must_exist.extend(s.qids.as_deref());
        must_exist.extend(s.qid_list.as_deref());
        must_exist.extend(s.oracle.as_deref());
    }
    for p in must_exist {
        ensure!(p.exists(), "input does not exist: {p:?}");
    }

    // Output generations: write into staging directories, swap in only on full success.
    let pid = std::process::id();
    let artifacts_dest = a
        .out_artifacts
        .clone()
        .unwrap_or_else(|| PathBuf::from("artifacts/phase2").join(&a.model));
    let runs = Root::new(&a.out_runs, pid)?;
    let artifacts = Root::new(&artifacts_dest, pid)?;
    let results = Root::new(&a.out_results, pid)?;
    // Dependency order, manifest-bearing root last.
    let roots: Vec<&Root> = if a.fit_only {
        vec![&artifacts, &results]
    } else {
        vec![&runs, &artifacts, &results]
    };
    let partial = !a.only.is_empty() || a.max_queries.is_some();
    const UNTAGGED: [&str; 3] = ["splade", "deepimpact", "bm25"];
    ensure!(
        !partial || !UNTAGGED.contains(&a.model.as_str()),
        "--only / --max-queries make a PARTIAL sweep: give it a tagged --model (e.g. {}-pilot) so \
         it can never be mistaken for the real one",
        a.model
    );
    // ... and never write a partial sweep into an untagged (real) output directory either.
    if partial {
        for r in &roots {
            let base = r.dest.file_name().map(|n| n.to_string_lossy().into_owned());
            ensure!(
                !base.as_deref().is_some_and(|b| UNTAGGED.contains(&b)),
                "--only / --max-queries make a PARTIAL sweep, but output directory {:?} is an \
                 untagged (real) model directory",
                r.dest
            );
        }
    }
    {
        let mut inputs: Vec<&Path> = vec![&a.index, &a.configs];
        for s in &a.sets {
            inputs.push(&s.queries);
            inputs.extend(s.qids.as_deref());
            inputs.extend(s.qid_list.as_deref());
            inputs.extend(s.oracle.as_deref());
        }
        validate_roots(
            &a.out_runs,
            &a.out_results,
            &artifacts_dest,
            &inputs,
            a.allow_any_out,
        )?;
    }
    check_roots_free(&roots, a.overwrite)?;
    refuse_parked_generations(&roots)?;
    remove_stale_stages(&roots, pid);

    let all_cfgs = load_configs(&a.configs)?;
    validate_config_ids(&all_cfgs)?;
    let cfgs: Vec<QuantConfig> = if a.only.is_empty() {
        all_cfgs
    } else {
        let known: HashSet<&str> = all_cfgs.iter().map(|c| c.id.as_str()).collect();
        if let Some(bad) = a.only.iter().find(|id| !known.contains(id.as_str())) {
            bail!("--only: unknown config id {bad:?}");
        }
        let want: HashSet<&str> = a.only.iter().map(String::as_str).collect();
        all_cfgs
            .iter()
            .filter(|c| want.contains(c.id.as_str()))
            .cloned()
            .collect()
    };
    ensure!(!cfgs.is_empty(), "no configs selected");
    // Armed before any staging directory exists, so a failure half-way through creating them
    // (e.g. an unwritable parent) still removes the ones already made.
    let mut guard = StagingGuard::new(&roots);
    prepare_stages(&roots)?;
    eprintln!(
        "[sweep] model {} | {} configs | batch {} | {} threads | staging {:?}",
        a.model,
        cfgs.len(),
        a.batch,
        rayon::current_num_threads(),
        results.stage
    );

    // ---- stage 1: load, grid ------------------------------------------------------------------
    let vocab_bytes = std::fs::metadata(rinv::vocab_path(&a.index))
        .with_context(|| format!("vocab sidecar of {:?}", a.index))?
        .len();
    let inv = rinv::load(&a.index)?;
    eprintln!(
        "[sweep] loaded {:?}: {} docs, {} terms, {} postings",
        a.index,
        inv.num_docs,
        inv.num_terms(),
        inv.num_postings()
    );
    stages.mark("load-index");
    let grid = GridIndex::from_inverted(inv)?;
    stages.mark("grid");
    let num_terms = grid.num_terms();

    // ---- query sets: duplicates rejected, qid lists / --max-queries applied, rosters written ---
    let mut sets: Vec<SetData> = Vec::new();
    let mut coverage_terms: Vec<TermId> = Vec::new();
    for spec in &a.sets {
        let (universe_qs, st) = load_set(spec, &a.index, num_terms)?;
        let universe: HashSet<String> = universe_qs.qids.iter().cloned().collect();
        let universe_size = universe_qs.len();
        let mut qs = match &spec.qid_list {
            Some(p) => restrict_to_qids(universe_qs, &read_qid_list(p)?)
                .with_context(|| format!("set {:?}: qid list {p:?}", spec.name))?,
            None => universe_qs,
        };
        ensure!(!qs.is_empty(), "set {:?} has no queries", spec.name);
        eprintln!(
            "[sweep] set {}: {} of {} queries ({} empty), unknown terms {}/{}",
            spec.name,
            qs.len(),
            universe_size,
            qs.num_empty(),
            st.unknown_terms,
            st.total_terms
        );
        if spec.name == COVERAGE_SET {
            // The full (qid-list restricted) Train-tune set, ignoring --max-queries.
            coverage_terms = qs.terms.iter().flatten().map(|&(t, _)| t).collect();
        }
        if let Some(n) = a.max_queries {
            qs.qids.truncate(n);
            qs.terms.truncate(n);
        }
        let roster_text = qs.qids.iter().fold(String::new(), |mut s, q| {
            s.push_str(q);
            s.push('\n');
            s
        });
        let roster_file = format!("roster.{}.qids", spec.name);
        std::fs::write(results.stage.join(&roster_file), &roster_text)
            .with_context(|| format!("write {roster_file}"))?;
        // One read: the manifest records the hash of the bytes that were parsed.
        let (oracle_run, oracle_sha256) = match spec.oracle.as_deref() {
            Some(p) => {
                let (run, sha) =
                    read_oracle(p).with_context(|| format!("oracle of set {:?}", spec.name))?;
                (Some(run), Some(sha))
            }
            None => (None, None),
        };
        sets.push(SetData {
            spec: spec.clone(),
            universe,
            universe_size,
            queries: qs,
            oracle_run,
            oracle: None,
            roster_file,
            roster_sha256: sha256_hex(roster_text.as_bytes()),
            oracle_sha256,
        });
    }
    stages.mark("load-queries");

    // ---- stage 2: histograms, fit, measure, write codebooks (everything here is dropped) ------
    let Stage2 { measured, dup_of } = {
        let counts = TermCounts::build(&grid);
        let hist = global_hist(&grid, &counts);
        let width = native_width(hist.len());
        eprintln!(
            "[sweep] {} distinct global values -> native width {width} bits",
            hist.len()
        );
        if a.native_dict_implied {
            // The dictionary costs 0 bytes only if native value i is exactly i + 1.
            if let Some(i) = hist
                .values
                .iter()
                .enumerate()
                .position(|(i, &v)| v != (i + 1) as f32)
            {
                bail!(
                    "--native-dict-implied: native value #{i} is {} but the implied dictionary \
                     says {} (only DeepImpact's integers 1..=N qualify)",
                    hist.values[i],
                    i + 1
                );
            }
        }
        stages.mark("histograms");

        let docid_by_block: Vec<_> = BLOCK_SIZES.iter().map(|&b| docid_space(&grid, b)).collect();
        let docid = *docid_by_block
            .iter()
            .find(|d| d.block == DEFAULT_BLOCK)
            .expect("DEFAULT_BLOCK is one of BLOCK_SIZES");
        let docid_json: Vec<serde_json::Value> = docid_by_block
            .iter()
            .map(|d| {
                serde_json::json!({
                    "block": d.block,
                    "postings": d.postings,
                    "blocks": d.blocks,
                    "docid_bytes": d.docid_bytes,
                    "docid_bits_per_posting": 8.0 * d.docid_bytes as f64 / d.postings.max(1) as f64,
                    "directory_fixed_bytes": directory_bytes(d.blocks, false),
                    "directory_adaptive_bytes": directory_bytes(d.blocks, true),
                })
            })
            .collect();
        write_json(&results.stage.join("docid_space.json"), &docid_json)?;
        stages.mark("docid-space");

        let bml = BlockMaxLevels::build(&grid, DEFAULT_BLOCK);
        let gmax = global_max(&grid);
        let fitted = fit_configs(&grid, &counts, &hist, &cfgs)?;
        stages.mark("fit");
        let done = AtomicUsize::new(0);
        let measured: Vec<Result<Measured>> = fitted
            .into_par_iter()
            .zip(cfgs.par_iter())
            .map(|((cbs, fit), cfg)| {
                let error = error_stats_with_max(&grid, &counts, &cbs, fit.floor, gmax);
                let imp = impact_space(
                    &grid,
                    &bml,
                    ImpactCoding::Codebooks {
                        cbs: &cbs,
                        b: cfg.b,
                    },
                )?;
                let ov = Overheads::for_codebooks(
                    num_terms as u64,
                    cfg.b,
                    fit.pt_codebooks,
                    cfg.scope == Scope::PerTerm,
                    vocab_bytes,
                );
                let space = space_report(&docid, &imp, &ov)?;
                let pt_query_coverage = query_coverage(&grid, &cbs, coverage_terms.iter().copied());
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                eprintln!("[measure] {n}/{} {}", cfgs.len(), cfg.id);
                Ok(Measured {
                    cbs,
                    fit,
                    error,
                    space,
                    pt_query_coverage,
                })
            })
            .collect();
        let measured: Vec<Measured> = measured.into_iter().collect::<Result<_>>()?;

        // Native identity row (the histogram is still alive here).
        let native_imp = impact_space(
            &grid,
            &bml,
            ImpactCoding::Native {
                global: &hist,
                width,
            },
        )?;
        let native_space = space_report(
            &docid,
            &native_imp,
            &Overheads::for_native(
                num_terms as u64,
                hist.len() as u64,
                a.native_dict_implied,
                vocab_bytes,
            ),
        )?;
        let global_distinct = hist.len() as u64;

        // duplicate_of: fingerprint first, then exact equality.
        let mut by_fp: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut dup_of: Vec<Option<usize>> = Vec::with_capacity(cfgs.len());
        for (i, m) in measured.iter().enumerate() {
            let earlier = by_fp.entry(m.fit.fingerprint).or_default();
            dup_of.push(earlier.iter().copied().find(|&j| measured[j].cbs == m.cbs));
            earlier.push(i);
        }

        let results_cb = results.stage.join("codebooks");
        let artifacts_cb = artifacts.stage.join("codebooks");
        for (cfg, m) in cfgs.iter().zip(&measured) {
            write_json(
                &results_cb.join(format!("{}.json", cfg.id)),
                &CodebookFile {
                    id: &cfg.id,
                    config: cfg,
                    global: &m.cbs.global,
                    floor: m.fit.floor,
                    fit: &m.fit,
                },
            )?;
            if cfg.scope == Scope::PerTerm {
                write_json(
                    &artifacts_cb.join(format!("{}.json", cfg.id)),
                    &LocalCodebookFile {
                        id: &cfg.id,
                        codebooks: &m.cbs,
                    },
                )?;
            }
        }
        {
            let path = results.stage.join("configs.jsonl");
            let mut w = BufWriter::new(
                std::fs::File::create(&path).with_context(|| format!("create {path:?}"))?,
            );
            let identity = ConfigRow {
                id: "identity",
                kind: "identity",
                config: None,
                fit: None,
                error: None,
                space: &native_space,
                duplicate_of: None,
                pt_query_coverage: None,
                native: Some(NativeInfo {
                    global_distinct,
                    width,
                    dictionary_implied: a.native_dict_implied,
                }),
            };
            serde_json::to_writer(&mut w, &identity)?;
            writeln!(w)?;
            for (i, (cfg, m)) in cfgs.iter().zip(&measured).enumerate() {
                let row = ConfigRow {
                    id: &cfg.id,
                    kind: "quant",
                    config: Some(cfg),
                    fit: Some(&m.fit),
                    error: Some(&m.error),
                    space: &m.space,
                    duplicate_of: dup_of[i].map(|j| cfgs[j].id.as_str()),
                    pt_query_coverage: Some(m.pt_query_coverage),
                    native: None,
                };
                serde_json::to_writer(&mut w, &row)?;
                writeln!(w)?;
            }
            w.flush()?;
        }
        stages.mark("measure-write");
        Stage2 { measured, dup_of }
        // `counts`, `hist`, `bml`, `gmax` and the fit scratch are dropped here.
    };
    drop(coverage_terms);
    drop(dup_of);

    let cfg_ids: Vec<String> = cfgs.iter().map(|c| c.id.clone()).collect();
    if a.fit_only {
        write_meta(&a, &results.stage, &cfgs, &sets, &stages, &[], t_start)?;
        write_manifest(&a, &results.stage, &cfg_ids, &sets, "fit-only")?;
        guard.disarm(); // from here on staging directories are only renamed, never deleted
        commit_roots(&roots, a.overwrite)?;
        eprintln!("[sweep] --fit-only: done; outputs in {:?}", results.dest);
        return Ok(());
    }

    // ---- stage 3: batches -------------------------------------------------------------------
    let cbs_all: Vec<&TermCodebooks> = measured.iter().map(|m| &m.cbs).collect();
    let overlap_path = results.stage.join("overlap.tsv");
    let mut batches_meta: Vec<serde_json::Value> = Vec::new();
    let order: Vec<usize> = (0..cfgs.len()).collect();
    let num_batches = order.chunks(a.batch - 1).len();
    for (batch_id, chunk) in order.chunks(a.batch - 1).enumerate() {
        let mut slots: Vec<Slot<'_>> = vec![Slot::Identity];
        slots.extend(chunk.iter().map(|&i| Slot::Quant(cbs_all[i])));
        let mut set_walls = Vec::new();
        for set in sets.iter_mut() {
            let name = set.spec.name.clone();
            let t0 = Instant::now();
            let mut res = grid_batch_search_dyn(&grid, &slots, &set.queries, a.k)
                .with_context(|| format!("batch {batch_id}, set {name}"))?;
            let wall = t0.elapsed().as_secs_f64();
            let cfg_res = res.split_off(1);
            let identity = res.pop().expect("slot 0 exists");

            let set_runs = runs.stage.join(&name);
            if batch_id == 0 {
                let tops = match (&set.spec.oracle, set.oracle_run.take()) {
                    (Some(p), Some(run)) => {
                        let tops = oracle_from_run(
                            &name,
                            &set.queries.qids,
                            &identity,
                            &run,
                            &set.universe,
                        )?;
                        eprintln!(
                            "[sweep] set {name}: identity reproduces {p:?} exactly ({} queries)",
                            tops.len()
                        );
                        tops
                    }
                    _ => {
                        eprintln!(
                            "[sweep] set {name}: no stored oracle; batch 0's identity results \
                             become the oracle"
                        );
                        identity.iter().map(|r| r.top.clone()).collect()
                    }
                };
                set.oracle = Some(Oracle::new(tops));
                write_run(
                    &set_runs.join("identity.trec"),
                    &set.queries.qids,
                    &identity,
                    "identity",
                )?;
            } else {
                let oracle = set.oracle.as_ref().expect("established in batch 0");
                for (qid, (r, o)) in set
                    .queries
                    .qids
                    .iter()
                    .zip(identity.iter().zip(&oracle.tops))
                {
                    if let Some(d) = first_difference(&r.top, o) {
                        bail!(
                            "IDENTITY DRIFT in set {name:?}, batch {batch_id}, qid {qid}: the \
                             identity results differ from batch 0 / the oracle ({d})"
                        );
                    }
                }
            }
            let oracle = set.oracle.as_ref().expect("established above");

            // Config slots: write runs and compute overlap in parallel, append in config order.
            let outs: Vec<Result<(OverlapSummary, PerQuery)>> = cfg_res
                .par_iter()
                .zip(chunk.par_iter())
                .map(|(r, &ci)| {
                    let id = &cfgs[ci].id;
                    write_run(
                        &set_runs.join(format!("{id}.trec")),
                        &set.queries.qids,
                        r,
                        id,
                    )?;
                    Ok(overlap(oracle, r))
                })
                .collect();
            let mut rows: Vec<(&str, OverlapSummary, PerQuery)> = Vec::new();
            if batch_id == 0 {
                let (s, p) = overlap(oracle, &identity);
                rows.push(("identity", s, p));
            }
            for (&ci, out) in chunk.iter().zip(outs) {
                let (s, p) = out?;
                rows.push((cfgs[ci].id.as_str(), s, p));
            }
            let mut ow = open_append(&overlap_path, OVERLAP_HEADER)?;
            let mut pw = open_append(
                &artifacts
                    .stage
                    .join("perquery")
                    .join(format!("{name}.overlap.tsv")),
                PERQUERY_HEADER,
            )?;
            for (id, s, per) in &rows {
                // Means are written with round-trip precision (`Display` of f64).
                writeln!(
                    ow,
                    "{id}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{wall:.3}\t{batch_id}",
                    s.queries,
                    s.scored,
                    s.skipped_empty,
                    s.short_oracle,
                    s.overlap10,
                    s.overlap1000,
                    s.identical10,
                    s.mean_postings,
                )?;
                for (qid, v) in set.queries.qids.iter().zip(per) {
                    if let Some((o10, o1000)) = v {
                        writeln!(pw, "{id}\t{qid}\t{o10}\t{o1000}")?;
                    }
                }
            }
            ow.flush()?;
            pw.flush()?;
            eprintln!(
                "[batch {}/{num_batches}] set {name}: {} slots over {} queries in {wall:.1}s \
                 (peak RSS {:.2} GB)",
                batch_id + 1,
                slots.len(),
                set.queries.len(),
                peak_rss_bytes() as f64 / 1e9
            );
            set_walls.push(serde_json::json!({
                "set": name,
                "queries": set.queries.len(),
                "wall_seconds": wall,
            }));
            // `res`, `cfg_res`, `identity` and `outs` are freed here, before the next set.
        }
        batches_meta.push(serde_json::json!({
            "batch_id": batch_id,
            "configs": chunk.iter().map(|&i| cfgs[i].id.clone()).collect::<Vec<_>>(),
            "slots": slots.len(),
            "sets": set_walls,
            "peak_rss_bytes_after": peak_rss_bytes(),
        }));
    }
    stages.mark("batches");
    write_meta(
        &a,
        &results.stage,
        &cfgs,
        &sets,
        &stages,
        &batches_meta,
        t_start,
    )?;
    write_manifest(&a, &results.stage, &cfg_ids, &sets, "sweep")?;
    guard.disarm(); // from here on staging directories are only renamed, never deleted
    commit_roots(&roots, a.overwrite)?;
    eprintln!(
        "[sweep] done in {:.1}s (peak RSS {:.2} GB); outputs in {:?} / {:?} / {:?}",
        t_start.elapsed().as_secs_f64(),
        peak_rss_bytes() as f64 / 1e9,
        results.dest,
        runs.dest,
        artifacts.dest
    );
    Ok(())
}

/// Writes `sweep_meta.json`: argv, git state, threads, per-stage and per-batch timings.
fn write_meta(
    a: &SweepArgs,
    results_stage: &Path,
    cfgs: &[QuantConfig],
    sets: &[SetData],
    stages: &Stages,
    batches: &[serde_json::Value],
    t_start: Instant,
) -> Result<()> {
    let dirty = git(&["status", "--porcelain"]).map(|s| !s.is_empty());
    let meta = serde_json::json!({
        "argv": std::env::args().collect::<Vec<_>>(),
        "model": a.model,
        "index": a.index,
        "configs_file": a.configs,
        "configs_run": cfgs.len(),
        "git_commit": git(&["rev-parse", "HEAD"]),
        "git_dirty": dirty,
        "threads": rayon::current_num_threads(),
        "k": a.k,
        "batch_slots": a.batch,
        "max_queries": a.max_queries,
        "only": a.only,
        "fit_only": a.fit_only,
        "set_sizes": sets.iter().map(|s| serde_json::json!({"set": s.spec.name, "queries": s.queries.len()})).collect::<Vec<_>>(),
        "stages": stages.rows,
        "batches": batches,
        "wall_seconds": t_start.elapsed().as_secs_f64(),
        "peak_rss_bytes": peak_rss_bytes(),
    });
    write_json(&results_stage.join("sweep_meta.json"), &meta)
}

/// Writes `manifest.json` (the last file of a successful run): the identity of this output
/// generation that every later script keys on (config roster, per-set query rosters and oracle
/// hashes, parameters, provenance).
fn write_manifest(
    a: &SweepArgs,
    results_stage: &Path,
    cfg_ids: &[String],
    sets: &[SetData],
    mode: &str,
) -> Result<()> {
    let dirty = git(&["status", "--porcelain"]).map(|s| !s.is_empty());
    let set_rows: Vec<serde_json::Value> = sets
        .iter()
        .map(|s| {
            serde_json::json!({
                "name": s.spec.name,
                "format": s.spec.format,
                "queries_file": s.spec.queries,
                "qids_file": s.spec.qids,
                "qid_list_file": s.spec.qid_list,
                "universe_queries": s.universe_size,
                "queries": s.queries.len(),
                "roster_file": s.roster_file,
                "roster_sha256": s.roster_sha256,
                "oracle": s.spec.oracle.as_ref().map(|p| serde_json::json!({
                    "path": p,
                    "sha256": s.oracle_sha256,
                })),
            })
        })
        .collect();
    let manifest = serde_json::json!({
        "manifest_version": 1,
        "mode": mode,
        "model": a.model,
        "argv": std::env::args().collect::<Vec<_>>(),
        "git_commit": git(&["rev-parse", "HEAD"]),
        "git_dirty": dirty,
        "index": a.index,
        "configs_file": a.configs,
        "configs": cfg_ids,
        "k": a.k,
        "batch_slots": a.batch,
        "max_queries": a.max_queries,
        "only": a.only,
        "partial": !a.only.is_empty() || a.max_queries.is_some(),
        "native_dict_implied": a.native_dict_implied,
        "sets": set_rows,
    });
    write_json(&results_stage.join("manifest.json"), &manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sd(doc: u32, score: f32) -> ScoredDoc {
        ScoredDoc { doc, score }
    }

    fn res(top: Vec<ScoredDoc>) -> SearchResult {
        SearchResult {
            top,
            postings_visited: 10,
            micros: 0,
        }
    }

    #[test]
    fn parse_set_accepts_all_keys_and_rejects_bad_input() {
        let s = parse_set(
            "name=dev,format=splade-bin,queries=q.bin,qids=ids.npy,qid-list=l.txt,oracle=o.trec",
        )
        .unwrap();
        assert_eq!(s.name, "dev");
        assert!(matches!(s.format, QFormat::SpladeBin));
        assert_eq!(s.queries, PathBuf::from("q.bin"));
        assert_eq!(s.qids, Some(PathBuf::from("ids.npy")));
        assert_eq!(s.qid_list, Some(PathBuf::from("l.txt")));
        assert_eq!(s.oracle, Some(PathBuf::from("o.trec")));
        let t = parse_set("name=train,format=text,queries=q.tsv").unwrap();
        assert!(t.qids.is_none() && t.qid_list.is_none() && t.oracle.is_none());
        assert!(matches!(
            parse_set("name=x,format=pretokenized,queries=q")
                .unwrap()
                .format,
            QFormat::Pretokenized
        ));

        for bad in [
            "format=text,queries=q",                // no name
            "name=a,queries=q",                     // no format
            "name=a,format=text",                   // no queries
            "name=a,format=splade-bin,queries=q",   // splade-bin needs qids
            "name=a/b,format=text,queries=q",       // unsafe name
            "name=a,format=nope,queries=q",         // unknown format
            "name=a,format=text,queries=q,extra=1", // unknown key
            "name=a,name=b,format=text,queries=q",  // duplicate key
            "name=a,format=text,queries=",          // empty value
            "name=a,format=text,queries",           // not key=value
        ] {
            assert!(parse_set(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn overlap_matches_hand_computation() {
        // Oracle: q0 has 12 results (docs 1..=12), q1 is empty, q2 has 3 results.
        let o0: Vec<ScoredDoc> = (1..=12).map(|d| sd(d, 100.0 - d as f32)).collect();
        let o2 = vec![sd(7, 3.0), sd(8, 2.0), sd(9, 1.0)];
        let oracle = Oracle::new(vec![o0, vec![], o2]);

        // q0: top-10 shares 8 docs with the oracle's top-10 (swap two ranks inside, and replace
        // docs 9 and 10 by 11 and 12 -> still inside the top-1000 list but outside its top 10).
        let q0 = vec![
            sd(2, 9.0),
            sd(1, 8.0),
            sd(3, 7.0),
            sd(4, 6.0),
            sd(5, 5.0),
            sd(6, 4.5),
            sd(7, 4.0),
            sd(8, 3.0),
            sd(11, 2.0),
            sd(12, 1.0),
        ];
        let q1 = vec![sd(5, 1.0)]; // oracle empty: skipped
        let q2 = vec![sd(9, 3.0), sd(8, 2.0), sd(7, 1.0)]; // same set, different order
        let results = vec![res(q0), res(q1), res(q2)];
        let (s, per) = overlap(&oracle, &results);
        assert_eq!(s.queries, 3);
        assert_eq!(s.scored, 2);
        assert_eq!(s.skipped_empty, 1);
        assert_eq!(s.short_oracle, 2); // both scored oracle lists have < 1000 results
        assert_eq!(per[1], None);
        let (a10, a1000) = per[0].unwrap();
        assert!((a10 - 0.8).abs() < 1e-12);
        assert!((a1000 - 10.0 / 12.0).abs() < 1e-12); // ov1000 = 10 of the oracle's 12
        assert_eq!(per[2], Some((1.0, 1.0)));
        assert!((s.overlap10 - 0.9).abs() < 1e-12);
        assert!((s.overlap1000 - (10.0 / 12.0 + 1.0) / 2.0).abs() < 1e-12);
        assert_eq!(s.identical10, 1); // only q2's top-10 set is identical
        assert!((s.mean_postings - 10.0).abs() < 1e-12);
    }

    #[test]
    fn oracle_check_compares_docs_and_score_bits_and_qid_universe() {
        let qids: Vec<String> = ["1", "2", "3"].map(String::from).to_vec();
        let universe: HashSet<String> = ["1", "2", "3", "4", "5"].map(String::from).into();
        let list = vec![sd(5, 2.0), sd(3, 1.0)];
        let identity = vec![res(list.clone()), res(vec![]), res(list.clone())];
        let mut run: HashMap<String, Vec<ScoredDoc>> = HashMap::new();
        run.insert("1".into(), list.clone());
        run.insert("3".into(), list.clone());
        // Query "2" is empty in the identity results and absent from the run: fine.
        let tops = oracle_from_run("dev", &qids, &identity, &run, &universe).unwrap();
        assert_eq!(tops, vec![list.clone(), vec![], list.clone()]);

        // One bit of difference in a score is a mismatch ...
        let mut off = identity.clone();
        off[0].top[1].score = f32::from_bits(1.0f32.to_bits() + 1);
        let err = oracle_from_run("dev", &qids, &off, &run, &universe).unwrap_err();
        assert!(err.to_string().contains("ORACLE MISMATCH") && err.to_string().contains("rank 2"));
        // ... a different doc, a shorter list, and a result where the oracle has none as well.
        let mut off = identity.clone();
        off[2].top[0].doc = 6;
        assert!(oracle_from_run("dev", &qids, &off, &run, &universe).is_err());
        let mut off = identity.clone();
        off[2].top.pop();
        assert!(oracle_from_run("dev", &qids, &off, &run, &universe).is_err());
        let mut off = identity.clone();
        off[1].top = vec![sd(1, 1.0)];
        assert!(oracle_from_run("dev", &qids, &off, &run, &universe).is_err());

        // A stored-run qid that the query file does not contain at all is always an error ...
        run.insert("99".into(), list.clone());
        let err = oracle_from_run("dev", &qids, &identity, &run, &universe).unwrap_err();
        assert!(err.to_string().contains("99"), "{err}");
        // ... even with a filtered roster; a qid that the filter merely excluded is fine.
        run.remove("99");
        run.insert("4".into(), list.clone());
        assert!(oracle_from_run("dev", &qids, &identity, &run, &universe).is_ok());
    }

    #[test]
    fn first_difference_reports_negative_zero_free_bit_comparison() {
        let a = [sd(1, 1.0)];
        let b = [sd(1, 1.0), sd(2, 0.5)];
        assert_eq!(first_difference(&a, &a), None);
        assert!(first_difference(&a, &b).unwrap().contains("length"));
    }

    #[test]
    fn append_writes_the_header_once() {
        let dir = common::tmp::TempDir::new("quant-append");
        let p = dir.path().join("sub").join("o.tsv");
        for row in ["a", "b"] {
            let mut w = open_append(&p, "h1\th2").unwrap();
            writeln!(w, "{row}").unwrap();
            w.flush().unwrap();
        }
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "h1\th2\na\nb\n");
    }

    fn cfg(id: &str) -> QuantConfig {
        QuantConfig {
            id: id.into(),
            family: quantize::config::FamilyKind::LinRaw,
            b: 4,
            q: None,
            p: None,
            scope: Scope::Global,
            pt_min_df: None,
        }
    }

    #[test]
    fn config_ids_are_validated() {
        assert!(validate_config_ids(&[cfg("lin-raw-b4"), cfg("a.b_c-1")]).is_ok());
        for bad in ["identity", "", "a b", "a/b", "..", ".", "x:y", "é"] {
            assert!(validate_config_ids(&[cfg(bad)]).is_err(), "{bad:?}");
        }
        assert!(validate_config_ids(&[cfg("x"), cfg("x")]).is_err());
    }

    #[test]
    fn output_generations_refuse_overwrite_and_swap_cleanly() {
        let dir = common::tmp::TempDir::new("gen");
        let mk = |name: &str| Root::new(&dir.path().join("out").join(name), 4242).unwrap();
        let (runs, results) = (mk("runs"), mk("results"));
        assert_eq!(
            results.stage.file_name().unwrap().to_string_lossy(),
            "results.staging-4242"
        );
        let roots = [&runs, &results];
        let write = |text: &str| {
            prepare_stages(&roots).unwrap();
            std::fs::write(runs.stage.join("a.trec"), text).unwrap();
            std::fs::write(results.stage.join("manifest.json"), text).unwrap();
        };

        // First generation: nothing exists, no --overwrite needed.
        check_roots_free(&roots, false).unwrap();
        write("gen1");
        commit_roots(&roots, false).unwrap();
        assert_eq!(
            std::fs::read_to_string(runs.dest.join("a.trec")).unwrap(),
            "gen1"
        );
        assert!(!runs.stage.exists() && !results.stage.exists());

        // Second invocation without --overwrite refuses before doing anything.
        let err = check_roots_free(&roots, false).unwrap_err();
        assert!(err.to_string().contains("--overwrite"), "{err}");
        // With --overwrite the new generation replaces the old one completely (no stale file).
        std::fs::write(runs.dest.join("stale.trec"), "old").unwrap();
        check_roots_free(&roots, true).unwrap();
        write("gen2");
        // A failure before the commit leaves the old generation untouched ...
        assert_eq!(
            std::fs::read_to_string(runs.dest.join("a.trec")).unwrap(),
            "gen1"
        );
        // ... and the commit replaces it, removing the stale file.
        commit_roots(&roots, true).unwrap();
        assert_eq!(
            std::fs::read_to_string(runs.dest.join("a.trec")).unwrap(),
            "gen2"
        );
        assert!(!runs.dest.join("stale.trec").exists());
        assert_eq!(
            std::fs::read_to_string(results.dest.join("manifest.json")).unwrap(),
            "gen2"
        );
        // Without --overwrite a commit onto an existing root fails and changes nothing.
        write("gen3");
        assert!(commit_roots(&roots, false).is_err());
        assert_eq!(
            std::fs::read_to_string(runs.dest.join("a.trec")).unwrap(),
            "gen2"
        );
    }

    #[test]
    fn parked_generation_blocks_new_runs() {
        let dir = common::tmp::TempDir::new("parked");
        let root = Root::new(&dir.path().join("out").join("results"), 4444).unwrap();
        std::fs::create_dir_all(root.dest.parent().unwrap()).unwrap();
        refuse_parked_generations(&[&root]).unwrap();
        // Lookalikes do not block.
        std::fs::create_dir_all(dir.path().join("out").join("results.old-x")).unwrap();
        std::fs::create_dir_all(dir.path().join("out").join("other.old-12")).unwrap();
        refuse_parked_generations(&[&root]).unwrap();
        std::fs::create_dir_all(dir.path().join("out").join("results.old-12")).unwrap();
        let err = refuse_parked_generations(&[&root]).unwrap_err();
        assert!(err.to_string().contains("results.old-12"), "{err}");
    }

    #[test]
    fn failed_swap_rolls_back_and_keeps_both_generations() {
        let dir = common::tmp::TempDir::new("genfail");
        let mk = |name: &str| Root::new(&dir.path().join("out").join(name), 4343).unwrap();
        let (runs, results) = (mk("runs"), mk("results"));
        let roots = [&runs, &results];
        let write = |text: &str| {
            prepare_stages(&roots).unwrap();
            std::fs::write(runs.stage.join("a.trec"), text).unwrap();
            std::fs::write(results.stage.join("manifest.json"), text).unwrap();
        };
        write("gen1");
        commit_roots(&roots, false).unwrap();
        write("gen2");
        // Block step 2 for `results`: a stray (non-directory) file where its final dir must be
        // renamed to is impossible here, so instead pre-create the parking spot of `runs`, which
        // makes step 1 fail after `results` was already parked.
        let aside = aside_path(&runs).unwrap();
        std::fs::create_dir_all(&aside).unwrap();
        let err = commit_roots(&roots, true).unwrap_err();
        assert!(format!("{err:#}").contains("rolled back"), "{err:#}");
        // Old generation fully restored ...
        assert_eq!(
            std::fs::read_to_string(runs.dest.join("a.trec")).unwrap(),
            "gen1"
        );
        assert_eq!(
            std::fs::read_to_string(results.dest.join("manifest.json")).unwrap(),
            "gen1"
        );
        // ... and the new generation is still in its staging directories.
        assert_eq!(
            std::fs::read_to_string(runs.stage.join("a.trec")).unwrap(),
            "gen2"
        );
        assert_eq!(
            std::fs::read_to_string(results.stage.join("manifest.json")).unwrap(),
            "gen2"
        );
        // Once the obstacle is gone the swap succeeds and leaves no parked directory.
        std::fs::remove_dir_all(&aside).unwrap();
        commit_roots(&roots, true).unwrap();
        assert_eq!(
            std::fs::read_to_string(runs.dest.join("a.trec")).unwrap(),
            "gen2"
        );
        assert!(!aside.exists() && !aside_path(&results).unwrap().exists());
        assert!(!runs.stage.exists() && !results.stage.exists());
    }

    #[test]
    fn roots_must_be_disjoint_from_each_other_and_from_inputs() {
        let dir = common::tmp::TempDir::new("roots");
        let d = dir.path();
        let (r, m, a) = (d.join("runs/x"), d.join("results/x"), d.join("art/x"));
        let oracle = d.join("runs/oracle.trec");
        let ok = |runs: &Path, res: &Path, art: &Path, inp: &[&Path]| {
            validate_roots(runs, res, art, inp, true)
        };
        assert!(ok(&r, &m, &a, &[&oracle]).is_ok());
        // Equal or nested roots.
        assert!(ok(&r, &r, &a, &[]).is_err());
        assert!(ok(&r, &r.join("sub"), &a, &[]).is_err());
        assert!(ok(&d.join("runs"), &m, &r, &[]).is_err());
        // A root that contains an input (`--out-runs runs --overwrite` would delete the oracle).
        assert!(ok(&d.join("runs"), &m, &a, &[&oracle]).is_err());
        // ... or lies inside one, or equals one; `..` and `.` do not hide it.
        assert!(ok(&r, &m, &a, &[&d.join("runs")]).is_err());
        assert!(ok(&oracle, &m, &a, &[&oracle]).is_err());
        assert!(
            ok(
                &d.join("runs/./y/../x"),
                &m,
                &a,
                &[&d.join("runs/x/in.tsv")]
            )
            .is_err()
        );
        // Without --allow-any-out the roots must live under the phase2 directories.
        let cwd = std::env::current_dir().unwrap();
        assert!(
            validate_roots(
                Path::new("runs/phase2/m"),
                Path::new("results/phase2/m"),
                Path::new("artifacts/phase2/m"),
                &[],
                false
            )
            .is_ok()
        );
        for bad in [
            ("runs", "results/phase2/m", "artifacts/phase2/m"),
            ("runs/phase2", "results/phase2/m", "artifacts/phase2/m"),
            ("runs/other/m", "results/phase2/m", "artifacts/phase2/m"),
            ("runs/phase2/m", "results/phase2/../m", "artifacts/phase2/m"),
        ] {
            assert!(
                validate_roots(
                    Path::new(bad.0),
                    Path::new(bad.1),
                    Path::new(bad.2),
                    &[],
                    false
                )
                .is_err(),
                "{bad:?} (cwd {cwd:?})"
            );
        }
    }

    #[test]
    fn oracle_is_read_once_hashed_and_strictly_parsed() {
        let dir = common::tmp::TempDir::new("oracle");
        let p = dir.path().join("o.trec");
        let text = "1 Q0 5 1 2.5 name\n1 Q0 7 2 1.5 name\n2 Q0 9 1 1 name\n";
        std::fs::write(&p, text).unwrap();
        let (run, sha) = read_oracle(&p).unwrap();
        assert_eq!(sha, sha256_hex(text.as_bytes()));
        assert_eq!(run["1"].len(), 2);
        std::fs::write(&p, "1 Q0 5 2 2.5 name\n").unwrap(); // first rank must be 1
        assert!(read_oracle(&p).is_err());
        let gz = dir.path().join("o.trec.gz");
        std::fs::write(&gz, text).unwrap();
        assert!(read_oracle(&gz).is_err());
    }

    #[test]
    fn staging_guard_removes_directories_unless_disarmed() {
        let dir = common::tmp::TempDir::new("guard");
        let root = Root::new(&dir.path().join("out/x"), 7).unwrap();
        prepare_stages(&[&root]).unwrap();
        {
            let _g = StagingGuard::new(&[&root]);
        }
        assert!(!root.stage.exists());
        prepare_stages(&[&root]).unwrap();
        {
            let mut g = StagingGuard::new(&[&root]);
            g.disarm();
        }
        assert!(root.stage.exists());
        // Stale staging of a dead pid is removed; our own and a live one are kept.
        let dead = dir.path().join("out/x.staging-2147483646");
        let own = dir.path().join("out/x.staging-4242");
        let live = dir
            .path()
            .join(format!("out/x.staging-{}", std::process::id()));
        for d in [&dead, &own, &live] {
            std::fs::create_dir_all(d).unwrap();
        }
        remove_stale_stages(&[&root], 4242);
        assert!(!dead.exists(), "stale directory of a dead process must go");
        assert!(own.exists() && live.exists());
        assert!(pid_alive(std::process::id()));
    }
}
