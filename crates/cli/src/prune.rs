//! `lsr prune …` (spec §4.2): `train-pt` query counts, pruned artifact chains, and the
//! independent verifier.
//!
//! `build` loads the rinv once, converts it to a `GridIndex`, then walks one arm's ρ chain in
//! place (`100 → 75 → …`): select the next `K_ρ − K_prev` keys (or the next cost slice for `a0c`)
//! → compact → fit (`pq`) or reuse the unpruned fit (`pf`, `qp`) → write the `.lsx` with the
//! space check → staged atomic publish → optional pruned-f32 runs on the grid.

use crate::lsx::{Model, Provenance, Staging, require_absent, sha256_prefix, write_json};
use crate::prune_meta::{
    self, BudgetRecord, CostMatchRecord, Dec128, Hex64, KeyRecord, Manifest, PT_FORMAT_VERSION,
    PruneRecord, read_verified,
};
use crate::prune_verify::{self, sha256_file};
use crate::quant::{SetSpec, git, parse_set, write_run};
use crate::sha256::sha256_hex;
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Subcommand, ValueEnum};
use index::lsx::{FileSink, Packing};
use index::{GridIndex, rinv};
use prune::{
    ApplyOptions, Arm, Cut, LevelValues, PostingKey, PtCounts, PtHeader, Rho, StepStats, Weight,
    apply_in_place_with_options, select,
};
use quantize::error::{error_stats_with_max, global_max};
use quantize::materialize::{Materialize, check_space, components};
use quantize::space::{self, BlockMaxLevels};
use quantize::{QuantConfig, TermCodebooks, TermCounts, fit_configs, global_hist, load_configs};
use query::{Slot, grid_batch_search_dyn};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Subcommand)]
pub enum PruneCmd {
    /// Count `n_t` over the train-pt queries and write `pt_counts.tsv` (spec §1.1).
    Pt(PtArgs),
    /// Build one arm's ρ chain of pruned `.lsx` artifacts (spec §2, §4.2).
    Build(BuildArgs),
    /// Independently re-derive and check one pruned artifact (spec §4.2).
    Verify(VerifyCliArgs),
    /// Check that artifacts carry current verification stamps (no decoding); prints one JSON
    /// line per artifact and fails if any is not current.
    StampCheck(StampCheckArgs),
    /// Print the digest of a resolved config (after the Phase 2 record check), so scripts can
    /// compare it with `config_sha256` in stamps.
    ConfigDigest(ConfigDigestArgs),
}

#[derive(Args)]
pub struct ConfigDigestArgs {
    #[arg(long)]
    configs: PathBuf,
    #[arg(long)]
    phase2_configs: PathBuf,
    #[arg(long)]
    config: String,
}

/// The resolved config `id`, required to equal its Phase 2 record, and its digest.
fn resolved_config(
    configs: &Path,
    phase2_configs: &Path,
    id: &str,
) -> Result<(quantize::QuantConfig, String)> {
    let config = load_configs(configs)?
        .into_iter()
        .find(|c| c.id == id)
        .with_context(|| format!("config {id} not in {configs:?}"))?;
    let records = crate::lsx::load_records(phase2_configs, &HashSet::from([id]))?;
    ensure!(
        records[id].config.as_ref() == Some(&config),
        "config {id} differs from its Phase 2 record"
    );
    let digest = prune_meta::config_digest(&config)?;
    Ok((config, digest))
}

fn config_digest_cmd(a: &ConfigDigestArgs) -> Result<()> {
    let (_, digest) = resolved_config(&a.configs, &a.phase2_configs, &a.config)?;
    println!(
        "{}",
        serde_json::json!({"config": a.config, "config_sha256": digest})
    );
    Ok(())
}

#[derive(Args)]
pub struct StampCheckArgs {
    #[arg(long, required = true, num_args = 1..)]
    lsx: Vec<PathBuf>,
    /// Check only the Phase 3 `lsx verify --decode` stamp (the unpruned base).
    #[arg(long)]
    phase3_only: bool,
}

/// The stamp-check record of one artifact (an error if its stamps are not current).
fn stamp_record(lsx: &Path, phase3_only: bool) -> Result<serde_json::Value> {
    ensure!(
        index::lsx::is_verified(lsx)?,
        "{lsx:?} has no current lsx verification stamp"
    );
    if phase3_only {
        return Ok(serde_json::json!({
            "lsx": lsx,
            "ok": true,
            "phase3_only": true,
            "lsx_sha256": sha256_file(lsx)?,
            // Not covered by the Phase 3 stamp; scripts compare it with the source vocabulary.
            "vocab_sha256": sha256_file(&rinv::vocab_path(lsx))?,
        }));
    }
    let v = prune_meta::read_verified(lsx)?;
    let stamp: serde_json::Value =
        serde_json::from_slice(&fs::read(rinv::sidecar(lsx, ".prune-verified.json"))?)?;
    // The stamp's cost-match reference must be the one in the (hash-bound) record.
    let want = v.record.cost_match.as_ref().map(|m| {
        serde_json::json!({
            "artifact_id": m.artifact_id,
            "lsx_sha256": m.lsx_sha256,
            "meta_sha256": m.meta_sha256,
            "retained_cost": m.retained_cost.0.to_string(),
        })
    });
    ensure!(
        stamp["cost_match_from"] == want.unwrap_or(serde_json::Value::Null),
        "{lsx:?}: the stamp's cost_match_from differs from the record"
    );
    Ok(serde_json::json!({
        "lsx": lsx,
        "ok": true,
        "artifact_id": v.record.artifact_id,
        "lsx_sha256": v.lsx_sha256,
        "meta_sha256": v.meta_sha256,
        "nested_with": stamp["nested_with"],
        "cost_match_from": stamp["cost_match_from"],
        // What verify checked the artifact against, for comparison with the current inputs.
        "inputs": stamp["inputs"],
        "config": v.record.config,
        "config_sha256": v.record.config_sha256,
        "verifier": stamp["verifier"],
    }))
}

fn stamp_check(a: &StampCheckArgs) -> Result<()> {
    let mut failed = 0;
    for lsx in &a.lsx {
        match stamp_record(lsx, a.phase3_only) {
            Ok(v) => println!("{v}"),
            Err(e) => {
                failed += 1;
                println!(
                    "{}",
                    serde_json::json!({"lsx": lsx, "ok": false, "error": format!("{e:#}")})
                );
            }
        }
    }
    ensure!(failed == 0, "{failed} artifact(s) without current stamps");
    Ok(())
}

pub fn run(cmd: PruneCmd) -> Result<()> {
    match cmd {
        PruneCmd::Pt(a) => pt(&a),
        PruneCmd::Build(a) => build(&a),
        PruneCmd::StampCheck(a) => stamp_check(&a),
        PruneCmd::ConfigDigest(a) => config_digest_cmd(&a),
        PruneCmd::Verify(a) => prune_verify::verify(&prune_verify::VerifyArgs {
            lsx: a.lsx,
            index: a.index,
            pt: a.pt,
            ptset_meta: a.ptset_meta,
            configs: a.configs,
            phase2_configs: a.phase2_configs,
            nested_with: a.nested_with,
            cost_match_from: a.cost_match_from,
            no_stamp: a.no_stamp,
        }),
    }
}

/// Removes a path (file or directory) on drop unless disarmed.
struct Cleanup {
    path: PathBuf,
    armed: bool,
}

impl Cleanup {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_dir_all(&self.path).or_else(|_| fs::remove_file(&self.path));
        }
    }
}

// ---------------------------------------------------------------------------------------- pt

#[derive(Args)]
pub struct PtArgs {
    /// Raw f32 `.rinv` index of the model (its `.vocab` sidecar is hashed into the header).
    #[arg(long)]
    index: PathBuf,
    #[arg(long, value_enum)]
    model: Model,
    /// `name=train-pt,format=..,queries=..[,qids=..],qid-list=results/phase4/train_pt.qids`.
    #[arg(long, value_parser = parse_set)]
    set: SetSpec,
    /// `results/phase4/train_pt.meta.json`: the roster, payload and exclusion sources it names
    /// are all enforced.
    #[arg(long)]
    ptset_meta: PathBuf,
    /// Extra qid lists (one qid per line) that must not overlap the roster, in addition to the
    /// manifest's exclusion sources.
    #[arg(long = "forbid-qids")]
    forbid_qids: Vec<PathBuf>,
    /// Also write the per-term sums of query weights (needed by the `qw` arm).
    #[arg(long)]
    qsum: bool,
    #[arg(long)]
    out: PathBuf,
}

/// One qid per line, no whitespace inside a line, no blank lines (a TSV is refused).
fn read_qids_strict(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path).with_context(|| format!("read qid list {path:?}"))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        ensure!(
            !line.is_empty() && !line.bytes().any(|b| b.is_ascii_whitespace()),
            "{path:?} line {}: expected exactly one qid per line",
            i + 1
        );
        out.push(line.to_owned());
    }
    ensure!(!out.is_empty(), "qid list {path:?} is empty");
    Ok(out)
}

/// Qids of one exclusion source, after checking its hash.
fn exclusion_qids(m: &Manifest, e: &prune_meta::Exclusion) -> Result<Vec<String>> {
    let path = m.resolve(&e.path);
    ensure!(
        sha256_file(&path)? == e.sha256,
        "exclusion source {path:?} changed since the manifest was written"
    );
    match e.kind.as_str() {
        "qid-list" => read_qids_strict(&path),
        "queries-tsv" => Ok(common::io::read_tsv2(&path)?
            .into_iter()
            .map(|(qid, _)| qid)
            .collect()),
        other => bail!("unknown exclusion kind {other:?}"),
    }
}

fn pt(a: &PtArgs) -> Result<()> {
    require_absent(&a.out, "refusing to replace existing pt counts")?;
    ensure!(
        a.set.oracle.is_none(),
        "--set oracle= is not used by prune pt"
    );
    let qid_list = a
        .set
        .qid_list
        .as_deref()
        .context("--set needs qid-list= (the train-pt roster)")?;
    let manifest = Manifest::read(&a.ptset_meta)?;
    let model = a.model.name();
    let payload = manifest.payload(model)?;

    // The query payload must be the one the manifest names for this model.
    let format = a
        .set
        .format
        .to_possible_value()
        .context("query format name")?;
    ensure!(
        format.get_name() == payload.format,
        "--set format {} differs from the manifest's {} for {model}",
        format.get_name(),
        payload.format
    );
    ensure!(
        sha256_file(&a.set.queries)? == payload.queries_sha256,
        "--set queries {:?} is not the manifest's {model} payload",
        a.set.queries
    );
    match (&payload.qids_sha256, &a.set.qids) {
        (Some(want), Some(p)) => ensure!(
            &sha256_file(p)? == want,
            "--set qids {p:?} is not the manifest's {model} qid file"
        ),
        (None, None) => {}
        _ => bail!("--set qids= must be given exactly when the manifest names a qid file"),
    }

    // The roster.
    let qids_sha = sha256_file(qid_list)?;
    ensure!(
        qids_sha == manifest.qids_sha256,
        "qid list {qid_list:?} does not match the manifest (sha256 {qids_sha})"
    );
    let roster = read_qids_strict(qid_list)?;
    let unique: HashSet<&str> = roster.iter().map(String::as_str).collect();
    ensure!(
        unique.len() == roster.len(),
        "qid list {qid_list:?} has {} duplicate qid(s)",
        roster.len() - unique.len()
    );
    ensure!(
        roster.len() as u64 == manifest.n,
        "qid list has {} qids, the manifest says {}",
        roster.len(),
        manifest.n
    );

    // Exclusions: every manifest source (hash-checked) plus any extra lists.
    let mut sources: Vec<(String, Vec<String>)> = Vec::new();
    for e in &manifest.exclusions {
        sources.push((
            format!("{} ({})", e.path.display(), e.role),
            exclusion_qids(&manifest, e)?,
        ));
    }
    for f in &a.forbid_qids {
        sources.push((f.display().to_string(), read_qids_strict(f)?));
    }
    for (name, forbidden) in &sources {
        let mut hits: Vec<&str> = forbidden
            .iter()
            .map(String::as_str)
            .filter(|q| unique.contains(q))
            .collect();
        hits.sort_unstable();
        hits.dedup();
        ensure!(
            hits.is_empty(),
            "{} roster qid(s) are forbidden by {name} (first: {:?})",
            hits.len(),
            &hits[..hits.len().min(5)]
        );
    }

    let num_terms = rinv::RinvReader::open(&a.index)?.num_terms();
    let (qs, stats) = crate::load_queries(
        a.set.format,
        &a.set.queries,
        a.set.qids.as_deref(),
        Some(qid_list),
        &a.index,
        num_terms,
    )?;
    ensure!(
        qs.len() == roster.len(),
        "loaded {} queries for {} roster qids",
        qs.len(),
        roster.len()
    );
    // Sums in roster order (spec §1.2 `qw`; chunk B review, Sol F8).
    let qs = {
        let pos: HashMap<&str, usize> = roster
            .iter()
            .enumerate()
            .map(|(i, q)| (q.as_str(), i))
            .collect();
        let mut order: Vec<usize> = (0..qs.len()).collect();
        order.sort_by_key(|&i| pos[qs.qids[i].as_str()]);
        let mut sorted = common::QuerySet::new();
        for i in order {
            sorted.qids.push(qs.qids[i].clone());
            sorted.terms.push(qs.terms[i].clone());
        }
        ensure!(sorted.qids == roster, "roster reordering failed");
        sorted
    };
    let counts = PtCounts::from_queryset(&qs, num_terms, a.qsum)?;
    ensure!(counts.n == manifest.n, "N {} != {}", counts.n, manifest.n);

    let header = PtHeader {
        format_version: PT_FORMAT_VERSION.into(),
        model: model.into(),
        n: counts.n.to_string(),
        qids_sha256: qids_sha,
        payload_sha256: payload.queries_sha256.clone(),
        payload_qids_sha256: payload.qids_sha256.clone().unwrap_or_else(|| "none".into()),
        ptset_meta_sha256: manifest.sha256.clone(),
        vocab_sha256: sha256_file(&rinv::vocab_path(&a.index))?,
    };
    if let Some(dir) = a.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)?;
    }
    // Created exclusively before the guard is armed, so the guard only removes what this
    // invocation created (chunk B round 2, Sol R2-10).
    let tmp_path = rinv::sidecar(&a.out, &format!(".tmp-{}", std::process::id()));
    let file = fs::File::create_new(&tmp_path)
        .with_context(|| format!("reserve temporary {tmp_path:?}"))?;
    let mut tmp = Cleanup::new(tmp_path);
    {
        let mut w = BufWriter::new(file);
        counts.write_tsv(&mut w, &header, num_terms)?;
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    // Round trip through both readers before publishing.
    let (h2, c2) = PtCounts::read_tsv(BufReader::new(fs::File::open(&tmp.path)?), num_terms)?;
    ensure!(h2 == header, "pt_counts.tsv header does not round-trip");
    // A rowless file cannot carry the qsum column (documented in `read_tsv`).
    ensure!(
        c2.n == counts.n
            && c2.counts == counts.counts
            && (counts.counts.is_empty() || c2.qsum == counts.qsum),
        "pt_counts.tsv rows do not round-trip"
    );
    let vpt = prune_verify::parse_pt(&fs::read_to_string(&tmp.path)?, num_terms)?;
    manifest.check_pt_header(&vpt.header, &header.vocab_sha256)?;
    if counts.counts.is_empty() {
        eprintln!("[prune pt] WARNING: no roster query term is in the vocabulary");
    }
    require_absent(&a.out, "refusing to replace existing pt counts")?;
    fs::rename(&tmp.path, &a.out)?;
    tmp.armed = false;

    let occurrences: u64 = counts.counts.iter().map(|&(_, c)| u64::from(c)).sum();
    eprintln!(
        "[prune pt] {}: N={} ({} empty), {} terms with n_t>0, {occurrences} term occurrences \
         ({:.2}/query), unknown query terms {}/{}",
        a.out.display(),
        counts.n,
        qs.num_empty(),
        counts.counts.len(),
        occurrences as f64 / counts.n.max(1) as f64,
        stats.unknown_terms,
        stats.total_terms
    );
    Ok(())
}

/// `pt_counts.tsv` with its provenance checked against the manifest and the index vocabulary.
struct LoadedPt {
    counts: PtCounts,
    sha256: String,
    manifest: Manifest,
    vocab_sha256: String,
}

fn load_pt(
    pt_path: &Path,
    ptset_meta: &Path,
    index: &Path,
    model: Model,
    num_terms: u32,
) -> Result<LoadedPt> {
    let text = fs::read_to_string(pt_path).with_context(|| format!("read {pt_path:?}"))?;
    let (header, counts) = PtCounts::read_tsv(text.as_bytes(), num_terms)?;
    let manifest = Manifest::read(ptset_meta)?;
    let vocab_sha256 = sha256_file(&rinv::vocab_path(index))?;
    let map: BTreeMap<String, String> = [
        ("format_version", &header.format_version),
        ("model", &header.model),
        ("N", &header.n),
        ("qids_sha256", &header.qids_sha256),
        ("payload_sha256", &header.payload_sha256),
        ("payload_qids_sha256", &header.payload_qids_sha256),
        ("ptset_meta_sha256", &header.ptset_meta_sha256),
        ("vocab_sha256", &header.vocab_sha256),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.clone()))
    .collect();
    let named = manifest.check_pt_header(&map, &vocab_sha256)?;
    ensure!(named == model.name(), "pt_counts is for model {named}");
    ensure!(
        counts.n == manifest.n,
        "pt_counts N differs from the manifest"
    );
    Ok(LoadedPt {
        counts,
        sha256: sha256_hex(text.as_bytes()),
        manifest,
        vocab_sha256,
    })
}

// ------------------------------------------------------------------------------------- build

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Pipeline {
    Pq,
    Pf,
    Qp,
}

impl Pipeline {
    fn name(self) -> &'static str {
        match self {
            Self::Pq => "pq",
            Self::Pf => "pf",
            Self::Qp => "qp",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ArmArg {
    Am1,
    A0,
    A0p5,
    A1,
    Df,
    Qw,
    A0c,
}

impl ArmArg {
    fn name(self) -> &'static str {
        match self {
            Self::Am1 => "am1",
            Self::A0 => "a0",
            Self::A0p5 => "a0p5",
            Self::A1 => "a1",
            Self::Df => "df",
            Self::Qw => "qw",
            Self::A0c => "a0c",
        }
    }

    /// Priority arm (`a0c` orders like `a0`).
    fn arm(self) -> Arm {
        match self {
            Self::Am1 => Arm::Am1,
            Self::A0 | Self::A0c => Arm::A0,
            Self::A0p5 => Arm::A0p5,
            Self::A1 => Arm::A1,
            Self::Df => Arm::Df,
            Self::Qw => Arm::Qw,
        }
    }
}

#[derive(Args)]
pub struct BuildArgs {
    #[arg(long)]
    index: PathBuf,
    #[arg(long, value_enum)]
    model: Model,
    /// Phase 2 config id (`kmeans-pt-p2-b4`).
    #[arg(long)]
    config: String,
    #[arg(long, default_value = "scripts/phase2_configs.json")]
    configs: PathBuf,
    /// Phase 2 `configs.jsonl` (fit fingerprint of the unpruned grid).
    #[arg(long)]
    phase2_configs: PathBuf,
    #[arg(long)]
    pt: PathBuf,
    #[arg(long)]
    ptset_meta: PathBuf,
    #[arg(long, value_enum)]
    pipeline: Pipeline,
    #[arg(long, value_enum)]
    arm: ArmArg,
    /// Strictly decreasing retention percents, e.g. `100,75,50,30,20,10`.
    #[arg(long, value_delimiter = ',', required = true)]
    rho: Vec<u8>,
    /// `a0c` only: the verified `pq-a1` artifacts (`.lsx`) whose retained cost each ρ matches.
    #[arg(long = "cost-match-from")]
    cost_match_from: Vec<PathBuf>,
    #[arg(long, default_value_t = 13)]
    seed: u64,
    #[arg(long, default_value_t = 128)]
    block: u16,
    #[arg(long)]
    out: PathBuf,
    /// Directory for pruned-f32 exhaustive runs (`<dir>/<artifact id>/<set>.trec`), `pq` only.
    #[arg(long)]
    f32_runs: Option<PathBuf>,
    #[arg(long, value_parser = parse_set)]
    set: Vec<SetSpec>,
    #[arg(long, default_value_t = 1000)]
    k: usize,
    /// Clean up what a killed build left behind: abandoned artifact and run staging
    /// directories, and side files (`.vocab`, `meta.json`) of an artifact whose `.lsx` (always
    /// published last) is absent. Only for a caller that guarantees no other build of these
    /// artifacts runs (the Phase 4 driver holds a kernel lock).
    #[arg(long)]
    recover_interrupted: bool,
}

/// Takes the exclusive build lock of `dir` (`.prune-build.lock`), held until the returned file
/// is dropped. Every `prune build` holds it on its output (and runs) directory, so no two builds
/// write to one directory and `--recover-interrupted` never touches a live build's files.
fn build_lock(dir: &Path) -> Result<fs::File> {
    let path = dir.join(".prune-build.lock");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("open build lock {path:?}"))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(fs::TryLockError::WouldBlock) => {
            bail!("another prune build is writing to {dir:?} (lock {path:?} is held)")
        }
        Err(fs::TryLockError::Error(e)) => Err(e).with_context(|| format!("lock {path:?}")),
    }
}

/// `symlink_metadata` of `path`, or `None` if nothing is there.
fn entry_meta(path: &Path) -> Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(m) => Ok(Some(m)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("inspect {path:?}")),
    }
}

/// Removes a leftover side file of an unpublished artifact. Anything but a regular file is
/// refused, never removed.
fn remove_leftover_file(path: &Path) -> Result<()> {
    let Some(m) = entry_meta(path)? else {
        return Ok(());
    };
    ensure!(
        m.file_type().is_file(),
        "{path:?} is not a regular file; not removing it (inspect it by hand)"
    );
    fs::remove_file(path).with_context(|| format!("remove interrupted-build leftover {path:?}"))?;
    eprintln!("[prune] removed interrupted-build leftover {path:?}");
    Ok(())
}

/// Removes an abandoned staging directory, but only if it holds nothing except regular files
/// that a build stages there (`expected`).
fn remove_leftover_staging(dir: &Path, expected: &dyn Fn(&str) -> bool) -> Result<()> {
    let Some(m) = entry_meta(dir)? else {
        return Ok(());
    };
    ensure!(
        m.file_type().is_dir(),
        "{dir:?} is not a directory; not removing it (inspect it by hand)"
    );
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("list {dir:?}"))? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_str().unwrap_or("");
        ensure!(
            entry.file_type()?.is_file() && expected(name),
            "{dir:?} holds {:?}, which a build never stages; not removing it (inspect it by hand)",
            entry.path()
        );
        files.push(entry.path());
    }
    for f in &files {
        fs::remove_file(f).with_context(|| format!("remove {f:?}"))?;
    }
    fs::remove_dir(dir).with_context(|| format!("remove interrupted-build leftover {dir:?}"))?;
    eprintln!("[prune] removed interrupted-build leftover {dir:?}");
    Ok(())
}

struct Planned {
    rho: Rho,
    id: String,
    lsx: PathBuf,
    vocab: PathBuf,
    meta: PathBuf,
    staging: PathBuf,
    runs: Option<PathBuf>,
    /// The artifact was published by an earlier run of the same chain (resume).
    exists: bool,
    /// `a0c`: retained cost the step must reach (`≤`) and the artifact it comes from.
    cost_match: Option<CostMatchRecord>,
}

impl Planned {
    fn destinations(&self) -> [&Path; 3] {
        [&self.vocab, &self.meta, &self.lsx]
    }
}

/// The inputs every record of this build shares.
struct Inputs<'a> {
    total: u64,
    pt_sha: &'a str,
    ptset_sha: &'a str,
    vocab_sha: &'a str,
    rinv_prefix: &'a str,
    config_sha256: &'a str,
}

/// Reads the verified `pq-a1` artifacts an `a0c` chain is matched to (current stamps only).
fn cost_targets(a: &BuildArgs, inputs: &Inputs<'_>) -> Result<Vec<CostMatchRecord>> {
    ensure!(
        a.cost_match_from.len() == a.rho.len(),
        "a0c needs one --cost-match-from artifact per ρ"
    );
    let mut out: Vec<CostMatchRecord> = Vec::new();
    for (lsx, &rho) in a.cost_match_from.iter().zip(&a.rho) {
        let v = read_verified(lsx)?;
        let r = &v.record;
        ensure!(
            r.pipeline == "pq"
                && r.arm == "a1"
                && r.rho == rho
                && r.seed == a.seed
                && r.config == a.config
                && r.config_sha256 == inputs.config_sha256
                && r.block == a.block
                && r.total_postings == inputs.total
                && r.pt_counts_sha256 == inputs.pt_sha
                && r.ptset_meta_sha256 == inputs.ptset_sha
                && r.vocab_sha256 == inputs.vocab_sha
                && r.rinv_sha256_prefix == inputs.rinv_prefix,
            "{lsx:?} is not the verified pq-a1 r{rho:03} artifact of these inputs"
        );
        out.push(CostMatchRecord {
            artifact_id: r.artifact_id.clone(),
            lsx_sha256: v.lsx_sha256,
            meta_sha256: v.meta_sha256,
            retained_cost: r.retained_cost,
        });
    }
    ensure!(
        out.windows(2)
            .all(|w| w[1].retained_cost.0 <= w[0].retained_cost.0),
        "cost targets must not increase along the chain"
    );
    Ok(out)
}

fn key_record(k: PostingKey) -> KeyRecord {
    KeyRecord {
        pi_bits: Hex64(k.0.to_bits()),
        h: Hex64(k.1),
        t: k.2,
        d: k.3,
    }
}

/// Fits `config` on `grid`, returning the codebooks, the fit report and impact error stats.
fn fit_one(
    grid: &GridIndex,
    config: &QuantConfig,
    frozen: Option<&TermCodebooks>,
    gmax: f32,
) -> Result<(TermCodebooks, serde_json::Value)> {
    let counts = TermCounts::build(grid);
    let (cbs, report) = match frozen {
        Some(cbs) => (cbs.clone(), serde_json::Value::Null),
        None => {
            let hist = global_hist(grid, &counts);
            let (cbs, report) = fit_configs(grid, &counts, &hist, std::slice::from_ref(config))?
                .pop()
                .context("fit returned nothing")?;
            (cbs, serde_json::to_value(&report)?)
        }
    };
    let err = error_stats_with_max(grid, &counts, &cbs, None, gmax);
    let local_postings: u64 = cbs
        .local
        .keys()
        .map(|&t| grid.offsets[t as usize + 1] - grid.offsets[t as usize])
        .sum();
    let fit = serde_json::json!({
        "fit_report": report,
        "pt_codebooks": cbs.local.len(),
        "pt_posting_share": local_postings as f64 / grid.num_postings().max(1) as f64,
        "error": err,
    });
    Ok((cbs, fit))
}

/// The cutoff tie set `{π = τ}` of the artifact, across chain steps (review F1): a step whose
/// `τ` equals the previous cut's continues the same tie set (its `before` counts only what is
/// left), a step with a new `τ` starts a fresh one (no earlier step removed a posting with
/// `π > τ_prev`), and an empty step changes nothing.
#[derive(Default, serde::Serialize)]
struct TieAcc {
    tau_bits: Option<Hex64>,
    /// `|{π = τ}|` in the unpruned index.
    count: u64,
    /// Removed members of the tie set (the `m` postings decided by the hash).
    removed: u64,
    /// Per pid decile: `before` over the unpruned tie set, `retained` now.
    docid_deciles: Vec<prune::stats::Retention>,
}

impl TieAcc {
    fn add(&mut self, cut: &Cut, deciles: &[prune::stats::Retention]) {
        let bits = Hex64(cut.tau.to_bits());
        if self.tau_bits == Some(bits) {
            self.removed += cut.tie_removed;
            for (acc, step) in self.docid_deciles.iter_mut().zip(deciles) {
                acc.retained = step.retained;
            }
        } else {
            *self = Self {
                tau_bits: Some(bits),
                count: cut.tie_count,
                removed: cut.tie_removed,
                docid_deciles: deciles.to_vec(),
            };
        }
    }
}

fn retained_cost(grid: &GridIndex, pt: &PtCounts) -> u128 {
    let mut n = vec![0u32; grid.num_terms() as usize];
    for &(t, c) in &pt.counts {
        n[t as usize] = c;
    }
    (0..grid.num_terms() as usize)
        .map(|t| (u128::from(n[t]) + 1) * u128::from(grid.offsets[t + 1] - grid.offsets[t]))
        .sum()
}

/// Whether a directory entry exists, without following symlinks (a dangling link counts).
fn entry_exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("stat {path:?}")),
    }
}

/// What a pruned-f32 run directory was made from: the keep set, `k` and every query set by
/// hash (`runs.json`; chunk B round 2, Sol R2-03).
fn runs_binding(rec: &PruneRecord, k: usize, set_hashes: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "artifact_id": rec.artifact_id,
        "keep": {
            "pipeline": rec.pipeline,
            "arm": rec.arm,
            "seed": rec.seed,
            "retained": rec.retained,
            "k_star": rec.k_star,
            "pt_counts_sha256": rec.pt_counts_sha256,
            "ptset_meta_sha256": rec.ptset_meta_sha256,
            "vocab_sha256": rec.vocab_sha256,
            "rinv_sha256_prefix": rec.rinv_sha256_prefix,
        },
        "k": k,
        "sets": set_hashes,
    })
}

fn set_hashes(sets: &[SetSpec]) -> Result<serde_json::Value> {
    let opt = |p: &Option<PathBuf>| -> Result<Option<String>> {
        p.as_deref().map(sha256_file).transpose()
    };
    sets.iter()
        .map(|s| {
            Ok(serde_json::json!({
                "name": s.name,
                "format": s.format.to_possible_value().context("format name")?.get_name(),
                "queries_sha256": sha256_file(&s.queries)?,
                "qids_sha256": opt(&s.qids)?,
                "qid_list_sha256": opt(&s.qid_list)?,
            }))
        })
        .collect::<Result<Vec<_>>>()
        .map(serde_json::Value::Array)
}

/// An existing run directory is reused only if it was made from the same inputs and holds
/// every set's run.
fn check_existing_runs(dir: &Path, binding: &serde_json::Value, sets: &[SetSpec]) -> Result<()> {
    let path = dir.join("runs.json");
    let found: serde_json::Value = serde_json::from_slice(
        &fs::read(&path).with_context(|| format!("existing runs {dir:?} have no runs.json"))?,
    )?;
    let mut inputs = found.clone();
    let runs = inputs
        .as_object_mut()
        .and_then(|o| o.remove("runs"))
        .with_context(|| format!("existing runs {dir:?}: runs.json has no run hashes"))?;
    ensure!(
        &inputs == binding,
        "existing runs {dir:?} were made from other inputs; remove them to rebuild"
    );
    let runs = runs
        .as_object()
        .context("runs.json: runs is not an object")?;
    ensure!(
        runs.len() == sets.len(),
        "existing runs {dir:?} hold other sets; remove them to rebuild"
    );
    for s in sets {
        let f = dir.join(format!("{}.trec", s.name));
        ensure!(f.is_file(), "existing runs {dir:?} lack {f:?}");
        ensure!(
            runs.get(&s.name).and_then(|v| v.as_str()) == Some(sha256_file(&f)?.as_str()),
            "existing run {f:?} differs from the run recorded in runs.json"
        );
    }
    Ok(())
}

/// Writes every set's pruned-f32 run into an exclusively reserved staging directory, then
/// publishes it with one rename.
fn write_f32_runs(
    grid: &GridIndex,
    sets: &[(String, common::QuerySet)],
    k: usize,
    dir: &Path,
    run_name: &str,
    binding: &serde_json::Value,
) -> Result<()> {
    let stage_path = rinv::sidecar(dir, ".staging");
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&stage_path)
        .with_context(|| format!("reserve run staging directory {stage_path:?}"))?;
    let mut stage = Cleanup::new(stage_path);
    let mut runs = serde_json::Map::new();
    for (name, qs) in sets {
        let t = Instant::now();
        let mut res = grid_batch_search_dyn(grid, &[Slot::Identity], qs, k)
            .with_context(|| format!("pruned-f32 run {name}"))?;
        let identity = res.pop().context("no identity slot")?;
        let file = stage.path.join(format!("{name}.trec"));
        write_run(&file, &qs.qids, &identity, run_name)?;
        fs::File::open(&file)?.sync_all()?;
        runs.insert(name.clone(), sha256_file(&file)?.into());
        eprintln!(
            "[prune] f32 {name}: {} queries in {:.1}s",
            qs.len(),
            t.elapsed().as_secs_f64()
        );
    }
    // The inputs binding plus the hash of every run written ("runs": {set: sha256}).
    let mut record = binding.clone();
    record
        .as_object_mut()
        .context("runs binding is not an object")?
        .insert("runs".into(), runs.into());
    write_json(&stage.path.join("runs.json"), &record)?;
    require_absent(dir, "refusing to replace existing runs")?;
    fs::rename(&stage.path, dir)?;
    stage.armed = false;
    if let Some(parent) = dir.parent() {
        fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}

fn build(a: &BuildArgs) -> Result<()> {
    let t_start = Instant::now();
    // ---- arguments ------------------------------------------------------------------------
    ensure!(!a.rho.is_empty(), "--rho is empty");
    ensure!(
        a.rho.windows(2).all(|w| w[1] < w[0]) && a.rho.iter().all(|&r| r >= 1),
        "--rho must be strictly decreasing percents in 1..=100"
    );
    let rhos = a
        .rho
        .iter()
        .map(|&r| Rho::new(r))
        .collect::<Result<Vec<_>>>()?;
    match (a.arm, a.pipeline) {
        (ArmArg::A0c, Pipeline::Pq) => ensure!(
            a.rho.iter().all(|&r| r < 100),
            "a0c needs rho < 100 (pq-a1 at 100 removes nothing)"
        ),
        (ArmArg::A0c, _) => bail!("a0c is built in the pq pipeline only"),
        _ => ensure!(
            a.cost_match_from.is_empty(),
            "--cost-match-from is for a0c only"
        ),
    }
    ensure!(
        a.f32_runs.is_some() == !a.set.is_empty(),
        "--f32-runs and --set go together"
    );
    ensure!(
        a.f32_runs.is_none() || a.pipeline == Pipeline::Pq,
        "pruned-f32 runs are made for pq keep sets only (pf shares them; qp has none)"
    );
    for s in &a.set {
        ensure!(
            s.oracle.is_none(),
            "--set oracle= is not used by prune build"
        );
    }
    let mut names = HashSet::new();
    ensure!(
        a.set.iter().all(|s| names.insert(s.name.as_str())),
        "duplicate --set name"
    );
    if let Some(runs) = &a.f32_runs {
        // Runs and artifacts live in disjoint trees (chunk B review, Sol F6). Both are
        // created first, so the comparison sees real, symlink-resolved paths (Neon R2-F3).
        fs::create_dir_all(runs)?;
        fs::create_dir_all(&a.out)?;
        let (r, o) = (runs.canonicalize()?, a.out.canonicalize()?);
        ensure!(
            !r.starts_with(&o) && !o.starts_with(&r),
            "--f32-runs {runs:?} and --out {:?} must not contain each other",
            a.out
        );
    }
    // One build per output (and runs) directory at a time; held until `build` returns.
    fs::create_dir_all(&a.out)?;
    let _out_lock = build_lock(&a.out)?;
    let _runs_lock = match &a.f32_runs {
        Some(runs) => {
            fs::create_dir_all(runs)?;
            Some(build_lock(runs)?)
        }
        None => None,
    };
    let (config, config_sha256) = resolved_config(&a.configs, &a.phase2_configs, &a.config)?;
    let records = crate::lsx::load_records(&a.phase2_configs, &HashSet::from([a.config.as_str()]))?;
    let record = &records[&a.config];

    // ---- plan and preflight every destination before loading anything large ------------------
    let pipeline = a.pipeline.name();
    let arm_name = a.arm.name();
    crate::lsx::artifact_id(&a.config, a.block, "fx")?; // config id is file-name safe
    let mut plan: Vec<Planned> = Vec::new();
    for &rho in &rhos {
        let id = prune_meta::artifact_id(pipeline, arm_name, rho.percent(), &a.config, a.block);
        let lsx = a.out.join(format!("{id}.lsx"));
        let mut p = Planned {
            rho,
            vocab: rinv::vocab_path(&lsx),
            meta: rinv::meta_path(&lsx),
            staging: a.out.join(format!(".{id}.staging")),
            runs: a.f32_runs.as_ref().map(|d| d.join(&id)),
            lsx,
            id,
            exists: false,
            cost_match: None,
        };
        if a.recover_interrupted {
            // Safe: this build holds the output's lock, so no other build stages here.
            let names: Vec<String> = p
                .destinations()
                .iter()
                .map(|d| d.file_name().unwrap().to_string_lossy().into_owned())
                .collect();
            remove_leftover_staging(&p.staging, &|n| names.iter().any(|x| x == n))?;
            if let Some(r) = &p.runs {
                let sets: Vec<String> = a.set.iter().map(|s| format!("{}.trec", s.name)).collect();
                remove_leftover_staging(&rinv::sidecar(r, ".staging"), &|n| {
                    n == "runs.json" || sets.iter().any(|x| x == n)
                })?;
            }
            // The .lsx is renamed last, so side files without it are an unfinished publication.
            if !entry_exists(&p.lsx)? {
                remove_leftover_file(&p.vocab)?;
                remove_leftover_file(&p.meta)?;
            }
        }
        require_absent(&p.staging, "artifact staging path already exists:")?;
        let mut present = 0;
        for d in p.destinations() {
            present += usize::from(entry_exists(d)?);
        }
        ensure!(
            present == 0 || present == 3,
            "partial artifact {} ({present} of 3 files); remove it before rebuilding",
            p.id
        );
        p.exists = present == 3;
        if let Some(r) = &p.runs {
            require_absent(
                &rinv::sidecar(r, ".staging"),
                "run staging path already exists:",
            )?;
        }
        plan.push(p);
    }

    let reader = rinv::RinvReader::open(&a.index)?;
    let (num_terms, total) = (reader.num_terms(), reader.num_postings());
    drop(reader);
    for p in &plan {
        ensure!(
            p.rho.retained(total) >= 1,
            "rho {} keeps no posting of {total}",
            p.rho.percent()
        );
    }
    let loaded = load_pt(&a.pt, &a.ptset_meta, &a.index, a.model, num_terms)?;
    let pt = &loaded.counts;
    let rinv_prefix = sha256_prefix(&a.index)?;
    let inputs = Inputs {
        total,
        pt_sha: &loaded.sha256,
        ptset_sha: &loaded.manifest.sha256,
        vocab_sha: &loaded.vocab_sha256,
        rinv_prefix: &rinv_prefix,
        config_sha256: &config_sha256,
    };
    if a.arm == ArmArg::A0c {
        for (p, m) in plan.iter_mut().zip(cost_targets(a, &inputs)?) {
            p.cost_match = Some(m);
        }
    }
    let sets = a
        .set
        .iter()
        .map(|s| {
            let (qs, _) = crate::load_queries(
                s.format,
                &s.queries,
                s.qids.as_deref(),
                s.qid_list.as_deref(),
                &a.index,
                num_terms,
            )
            .with_context(|| format!("load set {}", s.name))?;
            Ok((s.name.clone(), qs))
        })
        .collect::<Result<Vec<_>>>()?;
    let set_hashes = set_hashes(&a.set)?;
    let vocab_src = rinv::vocab_path(&a.index);
    let vocab_bytes = fs::metadata(&vocab_src)?.len();
    let provenance = Provenance {
        argv: std::env::args().collect(),
        git_commit: git(&["rev-parse", "HEAD"]),
        git_dirty: git(&["status", "--porcelain"]).map(|s| !s.is_empty()),
        source_rinv_bytes: fs::metadata(&a.index)?.len(),
        source_rinv_sha256_prefix: rinv_prefix.clone(),
        source_rinv: a.index.clone(),
        model: a.model,
    };

    // ---- load -----------------------------------------------------------------------------
    eprintln!("[prune] loading {}", a.index.display());
    let mut grid = GridIndex::from_inverted(rinv::load(&a.index)?)?;
    ensure!(
        grid.num_postings() == total && grid.num_terms() == num_terms,
        "rinv changed while loading"
    );
    let original_df: Vec<u64> = grid.offsets.windows(2).map(|w| w[1] - w[0]).collect();
    let factors = a.arm.arm().factors(&original_df, total, pt)?;
    // The same f64 factors drive every step of the chain (chunk A review, Sonnet F3).
    let factors_sha256 = {
        let bytes: Vec<u8> = factors
            .iter()
            .flat_map(|f| f.to_bits().to_le_bytes())
            .collect();
        sha256_hex(&bytes)
    };
    let gmax = global_max(&grid);
    let cost_original = retained_cost(&grid, pt);
    eprintln!(
        "[prune] grid: {} postings, {} terms, {} value cells; peak RSS {:.2} GB",
        total,
        num_terms,
        grid.values.len(),
        common::peak_rss_bytes() as f64 / 1e9
    );

    // pf / qp: the unpruned Phase 2 fit, frozen for the whole chain.
    let frozen = if a.pipeline == Pipeline::Pq {
        None
    } else {
        eprintln!("[prune] fitting the unpruned {} (frozen)", a.config);
        let (cbs, _) = fit_one(&grid, &config, None, gmax)?;
        record.check_fit(&config, &cbs)?;
        Some(cbs)
    };
    let values = match (&frozen, a.pipeline) {
        (Some(cbs), Pipeline::Qp) => LevelValues::Reconstructed(cbs),
        _ => LevelValues::Raw,
    };
    let weight = if a.arm == ArmArg::A0c {
        Weight::Cost(pt)
    } else {
        Weight::Count
    };
    // Validate every compacted grid, also in release builds (chunk A review, Sonnet F1).
    let options = ApplyOptions { validate: true };
    fs::create_dir_all(&a.out)?;

    // ---- chain ----------------------------------------------------------------------------
    let mut removed_count: u64 = 0;
    let mut removed_cost: u128 = 0;
    let mut last_key: Option<PostingKey> = None;
    let mut ties = TieAcc::default();
    let mut steps: Vec<StepStats> = Vec::new();
    for p in &plan {
        let t_step = Instant::now();
        let target = match &p.cost_match {
            Some(m) => {
                let c = m.retained_cost.0;
                ensure!(c <= cost_original, "cost target above the unpruned cost");
                (cost_original - c).saturating_sub(removed_cost)
            }
            None => u128::from(p.rho.removed(total) - removed_count),
        };
        let cut: Cut = select(&grid, &factors, values, a.seed, weight, target)?;
        let applied =
            apply_in_place_with_options(&mut grid, &factors, values, a.seed, &cut, options)?;
        ensure!(
            applied.removed_postings == cut.removed_count,
            "apply removed {} postings, select chose {}",
            applied.removed_postings,
            cut.removed_count
        );
        let step = StepStats::collect(&original_df, &grid, pt, &cut, &applied)?;
        removed_count += cut.removed_count;
        removed_cost += step.cost_before - step.cost_after;
        if cut.k_star.is_some() {
            last_key = cut.k_star;
            ties.add(&cut, &applied.tie_docid_deciles);
        }
        let retained = grid.num_postings();
        ensure!(retained >= 1, "{}: the budget keeps no posting", p.id);
        let cost = retained_cost(&grid, pt);
        ensure!(
            retained == total - removed_count && cost == cost_original - removed_cost,
            "chain bookkeeping is inconsistent"
        );
        let budget = match &p.cost_match {
            Some(m) => {
                let c = m.retained_cost.0;
                ensure!(cost <= c, "retained cost {cost} above the target {c}");
                BudgetRecord::Cost {
                    target_retained_cost: Dec128(c),
                }
            }
            None => {
                ensure!(
                    retained == p.rho.retained(total),
                    "retained count off budget"
                );
                BudgetRecord::Count
            }
        };
        steps.push(step);
        let mut record_out = PruneRecord {
            artifact_id: p.id.clone(),
            pipeline: pipeline.into(),
            arm: arm_name.into(),
            rho: p.rho.percent(),
            seed: a.seed,
            config: a.config.clone(),
            config_sha256: config_sha256.clone(),
            block: a.block,
            total_postings: total,
            retained,
            budget,
            k_star: last_key.map(key_record),
            retained_cost: Dec128(cost),
            fit_fingerprint: 0,
            pt_counts_sha256: inputs.pt_sha.to_owned(),
            ptset_meta_sha256: inputs.ptset_sha.to_owned(),
            vocab_sha256: inputs.vocab_sha.to_owned(),
            rinv_sha256_prefix: rinv_prefix.clone(),
            cost_match: p.cost_match.clone(),
        };

        if p.exists {
            // Resume: the published artifact must be exactly this step. A current verification
            // stamp vouches for its fit; otherwise the fit is recomputed (Sol R2-07). Its bytes
            // are checked by `verify`, which every consumer requires.
            let old = PruneRecord::read_from_meta(&p.meta)?;
            let stamped = prune_meta::read_verified(&p.lsx).is_ok_and(|v| v.record == old);
            record_out.fit_fingerprint = if stamped {
                old.fit_fingerprint
            } else {
                fit_one(&grid, &config, frozen.as_ref(), gmax)?
                    .0
                    .fingerprint()
            };
            ensure!(
                old == record_out,
                "existing artifact {} differs from this chain step; remove it to rebuild",
                p.id
            );
            eprintln!(
                "[prune] kept existing {} (same record; {})",
                p.id,
                if stamped {
                    "verified"
                } else {
                    "fit recomputed"
                }
            );
        } else {
            // Codebooks.
            let (cbs, fit) = fit_one(&grid, &config, frozen.as_ref(), gmax)?;
            record_out.fit_fingerprint = cbs.fingerprint();
            if removed_count == 0 {
                // Identity: the grid is the unpruned one, so the Phase 2 fit must reappear.
                record.check_fit(&config, &cbs)?;
            }
            record_out.validate()?;

            // Materialize.
            let opts = Materialize::for_config(&config, a.block, vocab_bytes)?;
            let docids = space::docid_space(&grid, a.block as usize);
            let maxima = BlockMaxLevels::build(&grid, a.block as usize);
            let report = opts.space(&grid, &cbs, &docids, &maxima)?;
            drop((docids, maxima));
            let stage = Staging::new(&p.staging)?;
            let temp = stage.path(&p.lsx);
            let (_, bytes) = opts.write(&grid, &cbs, Packing::Fixed, FileSink::create(&temp)?)?;
            ensure!(
                fs::metadata(&temp)?.len() == bytes.file_len(),
                "{}: file length differs from components",
                p.id
            );
            check_space(bytes, &report, Packing::Fixed)?;
            let copied = fs::copy(&vocab_src, stage.path(&p.vocab))?;
            ensure!(copied == bytes.vocab, "vocab size changed during build");

            let first = steps.first().expect("pushed above");
            let last = steps.last().expect("pushed above");
            let cumulative = serde_json::json!({
                "removed": removed_count,
                "removed_cost": removed_cost.to_string(),
                "cost_original": cost_original.to_string(),
                "removed_raw_mass": steps.iter().map(|s| s.removed_raw_mass).sum::<f64>(),
                "removed_cost_weighted_mass":
                    steps.iter().map(|s| s.removed_cost_weighted_mass).sum::<f64>(),
                "emptied_documents": steps.iter().map(|s| s.emptied_documents).sum::<u64>(),
                "emptied_lists": last.emptied_lists_since_original,
                "df_strata": last.df_strata,
                "docid_deciles": first
                    .docid_deciles
                    .iter()
                    .zip(&last.docid_deciles)
                    .map(|(f, l)| serde_json::json!({"before": f.before, "retained": l.retained}))
                    .collect::<Vec<_>>(),
                "tau_bits": last_key.map(|k| format!("{:016x}", k.0.to_bits())),
                "factors_sha256_le_bits": factors_sha256,
                "ties": ties,
            });
            let meta = serde_json::json!({
                "artifact_id": p.id,
                "prune": record_out,
                "cumulative": cumulative,
                "steps": steps,
                "config": config,
                "block": a.block,
                "fit": fit,
                "provenance": provenance,
                "space_report": report,
                "written": {
                    "packing": Packing::Fixed,
                    "measured": bytes,
                    "space_report": components(&report.bytes, Packing::Fixed),
                },
                "peak_rss_bytes": common::peak_rss_bytes(),
                "step_seconds": t_step.elapsed().as_secs_f64(),
            });
            write_json(&stage.path(&p.meta), &meta)?;
            stage.publish_paths(&p.destinations())?;
            eprintln!(
                "[prune] wrote {} ({retained} postings, cost {cost}, {} bytes) in {:.1}s; peak \
                 RSS {:.2} GB",
                p.lsx.display(),
                bytes.total,
                t_step.elapsed().as_secs_f64(),
                common::peak_rss_bytes() as f64 / 1e9
            );
        }

        // Pruned-f32 runs on the grid (raw values; bit-exact with exhaustive search).
        if let Some(dir) = &p.runs {
            let binding = runs_binding(&record_out, a.k, &set_hashes);
            if entry_exists(dir)? {
                check_existing_runs(dir, &binding, &a.set)?;
                eprintln!("[prune] kept existing runs {}", dir.display());
            } else {
                write_f32_runs(&grid, &sets, a.k, dir, &format!("{}.f32", p.id), &binding)?;
            }
        }
    }
    eprintln!(
        "[prune] chain {pipeline}-{arm_name} done in {:.1}s; peak RSS {:.2} GB",
        t_start.elapsed().as_secs_f64(),
        common::peak_rss_bytes() as f64 / 1e9
    );
    Ok(())
}

// ------------------------------------------------------------------------------------ verify

#[derive(Args)]
pub struct VerifyCliArgs {
    #[arg(long)]
    lsx: PathBuf,
    #[arg(long)]
    index: PathBuf,
    #[arg(long)]
    pt: PathBuf,
    #[arg(long)]
    ptset_meta: PathBuf,
    #[arg(long, default_value = "scripts/phase2_configs.json")]
    configs: PathBuf,
    #[arg(long)]
    phase2_configs: PathBuf,
    /// The next-larger verified artifact of the same chain (keep(ρ) ⊆ keep(ρ_prev)).
    #[arg(long)]
    nested_with: Option<PathBuf>,
    /// `a0c` only: the verified `pq-a1` artifact (`.lsx`) the cost target comes from.
    #[arg(long)]
    cost_match_from: Option<PathBuf>,
    /// Run every check but write no stamp; an existing stamp must match byte for byte.
    #[arg(long)]
    no_stamp: bool,
}

#[cfg(test)]
mod tests {
    //! Spec §9 tests 7–8: end to end on a toy rinv (`pt` → `build` for pq/pf/qp/a0c →
    //! `verify`), the identity gate, pruned-f32 = exhaustive search on an equivalent
    //! `InvertedIndex`, MaxScore ≡ exhaustive, and verifier rejections.
    use super::*;
    use crate::lsx::{LsxCmd, OutputPacking};
    use crate::prune_verify::{VerifyArgs, factors, parse_pt, rebuild_pruned};
    use clap::Parser;
    use common::Vocab;
    use common::tmp::TempDir;
    use index::{ForwardCsr, InvertedIndex, invert};
    use quantize::Codebook;

    const CFG: &str = "kmeans-pt-p2-b4";
    const TERMS: u32 = 8;

    struct Fx {
        _dir: TempDir,
        root: PathBuf,
        rinv: PathBuf,
        configs: PathBuf,
        records: PathBuf,
        queries: PathBuf,
        roster: PathBuf,
        forbid: PathBuf,
        ptset: PathBuf,
        pt: PathBuf,
        out: PathBuf,
        runs: PathBuf,
    }

    fn xorshift(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    /// Heavy-tailed weights; term 7 has integer weights (DeepImpact-like cutoff ties).
    fn write_rinv(path: &Path, names: &[String]) {
        let mut next = xorshift(0x9E37_79B9_7F4A_7C15);
        let mut rows: Vec<Vec<(u32, f32)>> = Vec::new();
        for _ in 0..9000 {
            let mut row = Vec::new();
            for t in 0..TERMS {
                if !next().is_multiple_of(3) {
                    let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
                    let e = -(1.0 - u).ln();
                    let w = 0.02 + e * e * 0.6 * f64::from(1 + t % 3);
                    let w = if t == 7 { (w * 3.0).ceil() } else { w };
                    row.push((t, w as f32));
                }
            }
            rows.push(row);
        }
        index::rinv::save(&invert(&ForwardCsr::from_docs(&rows, TERMS)), path).unwrap();
        Vocab::new(names.to_vec())
            .save(&rinv::vocab_path(path))
            .unwrap();
    }

    fn names(prefix: &str) -> Vec<String> {
        (0..TERMS).map(|t| format!("{prefix}{t}")).collect()
    }

    fn fixture() -> Fx {
        let dir = TempDir::new("cli-prune");
        let root = dir.path().to_path_buf();
        let rinv = root.join("toy.f32.rinv");
        write_rinv(&rinv, &names("t"));
        let configs =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/phase2_configs.json");

        // Phase 2 style record of the unpruned fit.
        let grid = GridIndex::from_inverted(rinv::load(&rinv).unwrap()).unwrap();
        let cfg = load_configs(&configs)
            .unwrap()
            .into_iter()
            .find(|c| c.id == CFG)
            .unwrap();
        let cbs = crate::lsx::fit_selected(&grid, std::slice::from_ref(&cfg))
            .unwrap()
            .pop()
            .unwrap();
        assert!(!cbs.local.is_empty(), "toy has locally coded lists");
        let vocab_bytes = fs::metadata(rinv::vocab_path(&rinv)).unwrap().len();
        let report = Materialize::for_config(&cfg, 128, vocab_bytes)
            .unwrap()
            .space(
                &grid,
                &cbs,
                &space::docid_space(&grid, 128),
                &BlockMaxLevels::build(&grid, 128),
            )
            .unwrap();
        let records = root.join("records.jsonl");
        fs::write(
            &records,
            format!(
                "{}\n",
                serde_json::json!({
                    "id": CFG,
                    "config": cfg,
                    "fit": {"fingerprint": cbs.fingerprint()},
                    "space": {"block": 128, "bytes": report.bytes},
                })
            ),
        )
        .unwrap();

        // 80 queries with a skewed term mix; q5 is empty (unknown token), q7 repeats a term.
        let mut next = xorshift(7);
        let mut text = String::new();
        for q in 0..80 {
            let mut toks: Vec<String> = Vec::new();
            for t in 0..TERMS {
                if next().is_multiple_of(u64::from(t + 2)) {
                    toks.push(format!("t{t}"));
                }
            }
            match q {
                5 => toks = vec!["zzz".into()],
                7 => toks.extend(["t1".into(), "t1".into()]),
                _ if toks.is_empty() => toks.push("t0".into()),
                _ => {}
            }
            text.push_str(&format!("q{q}\t{}\n", toks.join(" ")));
        }
        let queries = root.join("queries.tsv");
        fs::write(&queries, text).unwrap();
        let roster_text: String = (0..60).map(|q| format!("q{q}\n")).collect();
        let roster = root.join("train_pt.qids");
        fs::write(&roster, &roster_text).unwrap();
        let forbid = root.join("dev.qids");
        fs::write(
            &forbid,
            (60..70).map(|q| format!("q{q}\n")).collect::<String>(),
        )
        .unwrap();
        let forbid_tsv = root.join("dl.tsv");
        fs::write(
            &forbid_tsv,
            (70..80)
                .map(|q| format!("q{q}\tsome text\n"))
                .collect::<String>(),
        )
        .unwrap();
        fs::write(root.join("tune.qids"), "q90\nq91\n").unwrap();
        fs::write(root.join("dl20.tsv"), "q95\tsome text\n").unwrap();
        let ptset = root.join("train_pt.meta.json");
        write_manifest(&ptset, &roster_text, 60, &queries, &exclusions(&[]));
        Fx {
            _dir: dir,
            pt: root.join("pt_counts.tsv"),
            out: root.join("phase4"),
            runs: root.join("runs"),
            root,
            rinv,
            configs,
            records,
            queries,
            roster,
            forbid,
            ptset,
        }
    }

    /// The four exclusion roles (paths relative to the manifest's directory), with overrides.
    fn exclusions(
        over: &[(&'static str, &'static str, &'static str)],
    ) -> Vec<(String, String, String)> {
        let mut v = vec![
            ("train_tune5k", "tune.qids", "qid-list"),
            ("dev", "dev.qids", "qid-list"),
            ("dl19", "dl.tsv", "queries-tsv"),
            ("dl20", "dl20.tsv", "queries-tsv"),
        ];
        for o in over {
            match v.iter_mut().find(|e| e.0 == o.0) {
                Some(e) => *e = *o,
                None => v.push(*o),
            }
        }
        v.into_iter()
            .filter(|e| !e.1.is_empty())
            .map(|(r, p, k)| (r.into(), p.into(), k.into()))
            .collect()
    }

    /// A `train-pt-manifest v2` with one DeepImpact payload; relative exclusion paths resolve
    /// against the manifest's directory (`root: "."`).
    fn write_manifest(
        path: &Path,
        roster_text: &str,
        n: u64,
        queries: &Path,
        exclusions: &[(String, String, String)],
    ) {
        let dir = path.parent().unwrap();
        let exclusions: Vec<_> = exclusions
            .iter()
            .map(|(role, p, kind)| {
                serde_json::json!({
                    "role": role,
                    "path": p,
                    "kind": kind,
                    "sha256": sha256_file(&dir.join(p)).unwrap(),
                })
            })
            .collect();
        let m = serde_json::json!({
            "format": "train-pt-manifest v2",
            "root": ".",
            "n": n,
            "qids_sha256": sha256_hex(roster_text.as_bytes()),
            "payloads": {"deepimpact": {
                "format": "pretokenized",
                "queries": queries,
                "queries_sha256": sha256_file(queries).unwrap(),
                "qids": null,
                "qids_sha256": null,
            }},
            "exclusions": exclusions,
        });
        fs::write(path, serde_json::to_string_pretty(&m).unwrap()).unwrap();
    }

    fn pt_args(fx: &Fx, rinv: &Path, roster: &Path, extra: &[&Path], out: &Path) -> PtArgs {
        PtArgs {
            index: rinv.to_path_buf(),
            model: Model::Deepimpact,
            set: parse_set(&format!(
                "name=train-pt,format=pretokenized,queries={},qid-list={}",
                fx.queries.display(),
                roster.display()
            ))
            .unwrap(),
            ptset_meta: fx.ptset.clone(),
            forbid_qids: extra.iter().map(|p| p.to_path_buf()).collect(),
            qsum: true,
            out: out.to_path_buf(),
        }
    }

    fn build_args(
        fx: &Fx,
        pipeline: Pipeline,
        arm: ArmArg,
        rho: &[u8],
        cost: Vec<PathBuf>,
    ) -> BuildArgs {
        let runs = pipeline == Pipeline::Pq;
        BuildArgs {
            index: fx.rinv.clone(),
            model: Model::Deepimpact,
            config: CFG.into(),
            configs: fx.configs.clone(),
            phase2_configs: fx.records.clone(),
            pt: fx.pt.clone(),
            ptset_meta: fx.ptset.clone(),
            pipeline,
            arm,
            rho: rho.to_vec(),
            cost_match_from: cost,
            seed: 13,
            block: 128,
            out: fx.out.clone(),
            f32_runs: runs.then(|| fx.runs.clone()),
            recover_interrupted: false,
            set: if runs {
                vec![
                    parse_set(&format!(
                        "name=dev,format=pretokenized,queries={}",
                        fx.queries.display()
                    ))
                    .unwrap(),
                ]
            } else {
                vec![]
            },
            k: 50,
        }
    }

    fn lsx(fx: &Fx, p: &str, arm: &str, rho: u8) -> PathBuf {
        fx.out.join(format!(
            "{}.lsx",
            prune_meta::artifact_id(p, arm, rho, CFG, 128)
        ))
    }

    fn verify_with(
        fx: &Fx,
        lsx: &Path,
        pt: &Path,
        nested: Option<&Path>,
        cost: Option<&Path>,
    ) -> Result<()> {
        prune_verify::verify(&VerifyArgs {
            lsx: lsx.to_path_buf(),
            index: fx.rinv.clone(),
            pt: pt.to_path_buf(),
            ptset_meta: fx.ptset.clone(),
            configs: fx.configs.clone(),
            phase2_configs: fx.records.clone(),
            nested_with: nested.map(Path::to_path_buf),
            cost_match_from: cost.map(Path::to_path_buf),
            no_stamp: false,
        })
    }

    /// Copies an artifact (lsx, vocab, meta, and optionally its prune stamp) into `<root>/bad/<name>`.
    fn copy_artifact(fx: &Fx, base: &Path, name: &str, stamp: bool) -> PathBuf {
        let dir = fx.root.join("bad").join(name);
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join(base.file_name().unwrap());
        fs::copy(base, &dest).unwrap();
        fs::copy(rinv::vocab_path(base), rinv::vocab_path(&dest)).unwrap();
        fs::copy(rinv::meta_path(base), rinv::meta_path(&dest)).unwrap();
        if stamp {
            let s = ".prune-verified.json";
            fs::copy(rinv::sidecar(base, s), rinv::sidecar(&dest, s)).unwrap();
        }
        dest
    }

    /// The pruned index of an artifact, rebuilt independently from the rinv.
    fn pruned_index(fx: &Fx, lsx: &Path) -> (PruneRecord, InvertedIndex) {
        let rec = PruneRecord::read_from_meta(&rinv::meta_path(lsx)).unwrap();
        let reader = rinv::RinvReader::open(&fx.rinv).unwrap();
        let pt = parse_pt(&fs::read_to_string(&fx.pt).unwrap(), TERMS).unwrap();
        let df: Vec<u64> = reader.offsets().windows(2).map(|w| w[1] - w[0]).collect();
        let f = factors(&rec.arm, &pt, &df, reader.num_postings()).unwrap();
        let k = rec.k_star.map(|k| (k.pi(), k.h.0, k.t, k.d));
        let (inv, found) = rebuild_pruned(&reader, &f, rec.seed, k, &|_, w| w).unwrap();
        assert!(found || k.is_none());
        (rec, inv)
    }

    /// Writes `<root>/bad/<name>/<id>.lsx` from a modified copy of a pruned artifact.
    fn tampered(
        fx: &Fx,
        base: &Path,
        name: &str,
        edit_index: impl FnOnce(&mut InvertedIndex),
        edit_cbs: impl FnOnce(&mut TermCodebooks),
    ) -> PathBuf {
        rewritten(fx, base, name, edit_index, edit_cbs, Packing::Fixed)
    }

    fn rewritten(
        fx: &Fx,
        base: &Path,
        name: &str,
        edit_index: impl FnOnce(&mut InvertedIndex),
        edit_cbs: impl FnOnce(&mut TermCodebooks),
        packing: Packing,
    ) -> PathBuf {
        let (_, mut inv) = pruned_index(fx, base);
        let cfg = load_configs(&fx.configs)
            .unwrap()
            .into_iter()
            .find(|c| c.id == CFG)
            .unwrap();
        let mut cbs = crate::lsx::fit_selected(
            &GridIndex::from_inverted(inv.clone()).unwrap(),
            std::slice::from_ref(&cfg),
        )
        .unwrap()
        .pop()
        .unwrap();
        edit_index(&mut inv);
        edit_cbs(&mut cbs);
        let grid = GridIndex::from_inverted(inv).unwrap();
        let dir = fx.root.join("bad").join(name);
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join(base.file_name().unwrap());
        let vocab_bytes = fs::metadata(rinv::vocab_path(base)).unwrap().len();
        Materialize::for_config(&cfg, 128, vocab_bytes)
            .unwrap()
            .write(&grid, &cbs, packing, FileSink::create(&dest).unwrap())
            .unwrap();
        fs::copy(rinv::vocab_path(base), rinv::vocab_path(&dest)).unwrap();
        fs::copy(rinv::meta_path(base), rinv::meta_path(&dest)).unwrap();
        dest
    }

    #[derive(Parser)]
    struct SearchCli {
        #[command(flatten)]
        s: crate::lsx_query::SearchArgs,
    }

    fn lsx_search(lsx: &Path, queries: &Path, algo: &str, extra: &[&str]) -> Result<()> {
        let mut argv = vec![
            "lsr".to_string(),
            "--lsx".into(),
            lsx.display().to_string(),
            "--format".into(),
            "pretokenized".into(),
            "--queries".into(),
            queries.display().to_string(),
            "--algo".into(),
            algo.into(),
            "--order".into(),
            "ubdf".into(),
            "--k".into(),
            "50".into(),
            "--run-name".into(),
            "t".into(),
        ];
        argv.extend(extra.iter().map(|s| s.to_string()));
        crate::lsx_query::search(SearchCli::try_parse_from(argv)?.s)
    }

    /// Asserts that `r` failed for the intended reason.
    fn rejected(r: Result<()>, what: &str, needle: &str) {
        let err = format!("{:#}", r.expect_err(what));
        eprintln!("REJECT {what}: {err}");
        assert!(err.contains(needle), "{what}: unexpected error {err}");
    }

    #[test]
    fn end_to_end_build_verify_and_rejections() {
        let fx = fixture();

        // ---- pt, with its refusals ----
        let roster_text = fs::read_to_string(&fx.roster).unwrap();
        let bad_forbid = fx.root.join("bad_forbid.qids");
        fs::write(&bad_forbid, "q70\nq3\n").unwrap();
        rejected(
            pt(&pt_args(&fx, &fx.rinv, &fx.roster, &[&bad_forbid], &fx.pt)),
            "extra list overlaps",
            "forbidden by",
        );
        rejected(
            pt(&pt_args(&fx, &fx.rinv, &fx.roster, &[&fx.queries], &fx.pt)),
            "TSV as an extra qid list",
            "exactly one qid per line",
        );
        // A manifest whose own exclusion source overlaps the roster.
        let mut a = pt_args(&fx, &fx.rinv, &fx.roster, &[], &fx.pt);
        a.ptset_meta = fx.root.join("hit.meta.json");
        write_manifest(
            &a.ptset_meta,
            &roster_text,
            60,
            &fx.queries,
            &exclusions(&[("dev", "bad_forbid.qids", "qid-list")]),
        );
        rejected(pt(&a), "manifest exclusion overlaps", "forbidden by");
        // A manifest without one of the four exclusion roles.
        a.ptset_meta = fx.root.join("norole.meta.json");
        write_manifest(
            &a.ptset_meta,
            &roster_text,
            60,
            &fx.queries,
            &exclusions(&[("dl20", "", "")]),
        );
        rejected(pt(&a), "missing exclusion role", "exclusion roles");
        // An exclusion source changed after the manifest was written.
        let moving = fx.root.join("moving.qids");
        fs::write(&moving, "q60\n").unwrap();
        a.ptset_meta = fx.root.join("moving.meta.json");
        write_manifest(
            &a.ptset_meta,
            &roster_text,
            60,
            &fx.queries,
            &exclusions(&[("dl20", "moving.qids", "qid-list")]),
        );
        fs::write(&moving, "q61\n").unwrap();
        rejected(pt(&a), "changed exclusion", "changed since the manifest");
        // A query payload other than the manifest's.
        let other_q = fx.root.join("queries2.tsv");
        fs::write(
            &other_q,
            fs::read_to_string(&fx.queries).unwrap() + "q99\tt1\n",
        )
        .unwrap();
        let mut a = pt_args(&fx, &fx.rinv, &fx.roster, &[], &fx.pt);
        a.set.queries = other_q;
        rejected(
            pt(&a),
            "other payload",
            "is not the manifest's deepimpact payload",
        );
        // A roster that is not the manifest's, and a manifest-consistent roster with a duplicate.
        let dup_text: String = (0..59).chain([0]).map(|q| format!("q{q}\n")).collect();
        let dup_roster = fx.root.join("dup.qids");
        fs::write(&dup_roster, &dup_text).unwrap();
        rejected(
            pt(&pt_args(&fx, &fx.rinv, &dup_roster, &[], &fx.pt)),
            "foreign roster",
            "does not match the manifest",
        );
        let mut a = pt_args(&fx, &fx.rinv, &dup_roster, &[], &fx.pt);
        a.ptset_meta = fx.root.join("dup.meta.json");
        write_manifest(&a.ptset_meta, &dup_text, 60, &fx.queries, &exclusions(&[]));
        rejected(pt(&a), "duplicate roster qid", "duplicate qid");
        assert!(!fx.pt.exists(), "refusals publish nothing");
        pt(&pt_args(&fx, &fx.rinv, &fx.roster, &[&fx.forbid], &fx.pt)).unwrap();
        let counts = parse_pt(&fs::read_to_string(&fx.pt).unwrap(), TERMS).unwrap();
        assert_eq!(counts.n, 60);
        assert!(counts.counts[1] >= 1, "q7's repeated t1 counts once");

        // ---- Phase 3 base and the identity gate ----
        crate::lsx::run(LsxCmd::Build(crate::lsx::BuildArgs {
            index: fx.rinv.clone(),
            model: Model::Deepimpact,
            configs: fx.configs.clone(),
            only: vec![CFG.into()],
            phase2_configs: Some(fx.records.clone()),
            block: 128,
            packing: OutputPacking::Fx,
            out: Some(fx.root.join("base")),
            clip: None,
            low_b: None,
            clip_p: 64,
        }))
        .unwrap();
        let base = fs::read(fx.root.join("base").join(format!("{CFG}.B128.fx.lsx"))).unwrap();

        // ---- chains ----
        use ArmArg::*;
        use Pipeline::*;
        build(&build_args(&fx, Pq, A1, &[100, 50, 20], vec![])).unwrap();
        build(&build_args(&fx, Pq, A0, &[100, 50, 20], vec![])).unwrap();
        build(&build_args(&fx, Pf, A0, &[50, 20], vec![])).unwrap();
        build(&build_args(&fx, Qp, A1, &[50, 20], vec![])).unwrap();
        assert_eq!(fs::read(lsx(&fx, "pq", "a1", 100)).unwrap(), base);
        assert_eq!(fs::read(lsx(&fx, "pq", "a0", 100)).unwrap(), base);

        // Resume: a rerun keeps every published step (same record) and rewrites only missing runs.
        let id050 = prune_meta::artifact_id("pq", "a1", 50, CFG, 128);
        let run050 = fx.runs.join(&id050).join("dev.trec");
        let (lsx_before, run_before) = (
            fs::read(lsx(&fx, "pq", "a1", 50)).unwrap(),
            fs::read(&run050).unwrap(),
        );
        fs::remove_dir_all(fx.runs.join(&id050)).unwrap();
        build(&build_args(&fx, Pq, A1, &[100, 50, 20], vec![])).unwrap();
        assert_eq!(fs::read(lsx(&fx, "pq", "a1", 50)).unwrap(), lsx_before);
        assert_eq!(fs::read(&run050).unwrap(), run_before);
        // ...but refuses a step that would differ from the published one.
        let mut b = build_args(&fx, Pq, A1, &[50], vec![]);
        b.seed = 14;
        rejected(build(&b), "other seed", "differs from this chain step");
        // An unverified artifact's fit is recomputed on resume, so a wrong recorded fit is caught.
        let meta020 = rinv::meta_path(&lsx(&fx, "pq", "a1", 20));
        let saved = fs::read(&meta020).unwrap();
        let mut m: serde_json::Value = serde_json::from_slice(&saved).unwrap();
        let fp = m["prune"]["fit_fingerprint"].as_u64().unwrap();
        m["prune"]["fit_fingerprint"] = (fp ^ 1).into();
        fs::write(&meta020, m.to_string()).unwrap();
        rejected(
            build(&build_args(&fx, Pq, A1, &[100, 50, 20], vec![])),
            "wrong fit on resume",
            "differs from this chain step",
        );
        fs::write(&meta020, &saved).unwrap();
        // Existing runs are reused only for the same keep set, k and query sets.
        let mut b = build_args(&fx, Pq, A1, &[100, 50, 20], vec![]);
        b.k = 51;
        rejected(build(&b), "runs with another k", "made from other inputs");
        // ...and only while each run still has the bytes recorded at publication.
        let run_saved = fs::read(&run050).unwrap();
        let mut edited = run_saved.clone();
        edited.extend_from_slice(b"\n");
        fs::write(&run050, &edited).unwrap();
        rejected(
            build(&build_args(&fx, Pq, A1, &[100, 50, 20], vec![])),
            "edited run",
            "differs from the run recorded in runs.json",
        );
        fs::write(&run050, &run_saved).unwrap();
        let rj: serde_json::Value =
            serde_json::from_slice(&fs::read(run050.with_file_name("runs.json")).unwrap()).unwrap();
        assert_eq!(
            rj["runs"].as_object().unwrap().len(),
            rj["sets"].as_array().unwrap().len()
        );
        // Partial artifacts, nested run/output trees and a0c at rho 100 are refused up front.
        let mut b = build_args(&fx, Pq, A1, &[50], vec![]);
        b.out = fx.root.join("partial");
        b.f32_runs = Some(fx.root.join("runs-partial"));
        fs::create_dir_all(&b.out).unwrap();
        fs::write(b.out.join(format!("{id050}.lsx")), b"").unwrap();
        rejected(build(&b), "partial artifact", "partial artifact");
        // --recover-interrupted never removes a published .lsx...
        b.recover_interrupted = true;
        rejected(build(&b), "partial with .lsx", "partial artifact");
        // ...but cleans what a killed build leaves: staging directories and side files without the .lsx.
        fs::remove_file(b.out.join(format!("{id050}.lsx"))).unwrap();
        fs::write(b.out.join(format!("{id050}.lsx.vocab")), b"half").unwrap();
        fs::write(b.out.join(format!("{id050}.lsx.meta.json")), b"{}").unwrap();
        fs::create_dir_all(b.out.join(format!(".{id050}.staging"))).unwrap();
        let run_stage = rinv::sidecar(&b.f32_runs.as_ref().unwrap().join(&id050), ".staging");
        fs::create_dir_all(&run_stage).unwrap();
        b.recover_interrupted = false;
        rejected(
            build(&b),
            "leftovers without recovery",
            "staging path already exists",
        );
        b.recover_interrupted = true;
        build(&b).unwrap();
        for f in [".lsx", ".lsx.vocab", ".lsx.meta.json"] {
            assert!(b.out.join(format!("{id050}{f}")).is_file(), "{f}");
        }
        assert!(!b.out.join(format!(".{id050}.staging")).exists());
        assert!(!run_stage.exists());
        assert!(
            b.f32_runs
                .as_ref()
                .unwrap()
                .join(&id050)
                .join("runs.json")
                .is_file()
        );
        // Recovery removes only what a build leaves: a directory at a sidecar path, or a staging
        // directory holding anything a build never stages, is refused and left intact.
        let mut b2 = build_args(&fx, Pq, A1, &[50], vec![]);
        b2.out = fx.root.join("recover-guard");
        b2.f32_runs = Some(fx.root.join("runs-recover-guard"));
        b2.recover_interrupted = true;
        fs::create_dir_all(b2.out.join(format!("{id050}.lsx.meta.json"))).unwrap();
        fs::write(b2.out.join(format!("{id050}.lsx.meta.json/keep.lsx")), b"x").unwrap();
        rejected(
            build(&b2),
            "directory at a sidecar path",
            "is not a regular file",
        );
        assert!(
            b2.out
                .join(format!("{id050}.lsx.meta.json/keep.lsx"))
                .is_file()
        );
        fs::remove_dir_all(b2.out.join(format!("{id050}.lsx.meta.json"))).unwrap();
        let st = b2.out.join(format!(".{id050}.staging"));
        fs::create_dir_all(&st).unwrap();
        fs::write(st.join("unrelated.lsx"), b"x").unwrap();
        rejected(
            build(&b2),
            "foreign file in staging",
            "which a build never stages",
        );
        assert!(st.join("unrelated.lsx").is_file());
        fs::remove_dir_all(&st).unwrap();
        // A second build on the same output is refused while the first holds the lock.
        let held = build_lock(&b2.out).unwrap();
        rejected(
            build(&b2),
            "concurrent build",
            "another prune build is writing",
        );
        drop(held);
        build(&b2).unwrap();
        let mut b = build_args(&fx, Pq, A1, &[50], vec![]);
        b.f32_runs = Some(fx.out.join("runs"));
        rejected(build(&b), "runs inside out", "must not contain each other");
        rejected(
            build(&build_args(
                &fx,
                Pq,
                A0c,
                &[100],
                vec![lsx(&fx, "pq", "a1", 100)],
            )),
            "a0c at rho 100",
            "a0c needs rho < 100",
        );

        for (p, arm) in [("pq", "a1"), ("pq", "a0")] {
            verify_with(&fx, &lsx(&fx, p, arm, 100), &fx.pt, None, None).unwrap();
            let r100 = lsx(&fx, p, arm, 100);
            let r050 = lsx(&fx, p, arm, 50);
            verify_with(&fx, &r050, &fx.pt, Some(&r100), None).unwrap();
            verify_with(&fx, &lsx(&fx, p, arm, 20), &fx.pt, Some(&r050), None).unwrap();
        }
        for (p, arm) in [("pf", "a0"), ("qp", "a1")] {
            let r050 = lsx(&fx, p, arm, 50);
            verify_with(&fx, &r050, &fx.pt, None, None).unwrap();
            verify_with(&fx, &lsx(&fx, p, arm, 20), &fx.pt, Some(&r050), None).unwrap();
        }
        {
            // `--no-stamp`: a full re-verify that leaves the published stamp untouched,
            // creates none when absent, and refuses a stamp that differs from its result.
            use std::os::unix::fs::MetadataExt;
            let r050 = lsx(&fx, "pq", "a1", 50);
            let r100 = lsx(&fx, "pq", "a1", 100);
            let dest = rinv::sidecar(&r050, ".prune-verified.json");
            let no_stamp = || {
                prune_verify::verify(&VerifyArgs {
                    lsx: r050.clone(),
                    index: fx.rinv.clone(),
                    pt: fx.pt.clone(),
                    ptset_meta: fx.ptset.clone(),
                    configs: fx.configs.clone(),
                    phase2_configs: fx.records.clone(),
                    nested_with: Some(r100.clone()),
                    cost_match_from: None,
                    no_stamp: true,
                })
            };
            let (bytes, ino) = (fs::read(&dest).unwrap(), fs::metadata(&dest).unwrap().ino());
            no_stamp().unwrap();
            assert_eq!(fs::read(&dest).unwrap(), bytes);
            assert_eq!(fs::metadata(&dest).unwrap().ino(), ino, "stamp replaced");
            let aside = fx.root.join("stamp-aside.json");
            fs::rename(&dest, &aside).unwrap();
            no_stamp().unwrap();
            assert!(!dest.exists(), "--no-stamp wrote a stamp");
            let mut edited = bytes.clone();
            edited.push(b'\n');
            fs::write(&dest, &edited).unwrap();
            rejected(no_stamp(), "edited stamp", "differs from this verification");
            fs::rename(&aside, &dest).unwrap();
        }
        let rec = |p: &str, arm: &str, rho: u8| {
            PruneRecord::read_from_meta(&rinv::meta_path(&lsx(&fx, p, arm, rho))).unwrap()
        };
        // pf shares pq's keep set and the unpruned fit.
        assert_eq!(rec("pf", "a0", 50).k_star, rec("pq", "a0", 50).k_star);
        assert_eq!(rec("pf", "a0", 20).retained, rec("pq", "a0", 20).retained);
        assert_eq!(
            rec("pf", "a0", 20).fit_fingerprint,
            rec("pq", "a0", 100).fit_fingerprint
        );
        assert_ne!(
            rec("pq", "a0", 20).fit_fingerprint,
            rec("pq", "a0", 100).fit_fingerprint,
            "pq refits"
        );

        // ---- a0c, cost-matched to pq-a1 ----
        let (a1_050, a1_020) = (lsx(&fx, "pq", "a1", 50), lsx(&fx, "pq", "a1", 20));
        // The targets must come from verified pq-a1 artifacts.
        let unstamped = copy_artifact(&fx, &a1_050, "unstamped", false);
        rejected(
            build(&build_args(
                &fx,
                Pq,
                A0c,
                &[50, 20],
                vec![unstamped.clone(), a1_020.clone()],
            )),
            "unverified cost source",
            "is not prune-verified",
        );
        build(&build_args(
            &fx,
            Pq,
            A0c,
            &[50, 20],
            vec![a1_050.clone(), a1_020.clone()],
        ))
        .unwrap();
        let c050 = lsx(&fx, "pq", "a0c", 50);
        let c020 = lsx(&fx, "pq", "a0c", 20);
        verify_with(&fx, &c050, &fx.pt, None, Some(&a1_050)).unwrap();
        verify_with(&fx, &c020, &fx.pt, Some(&c050), Some(&a1_020)).unwrap();
        rejected(
            verify_with(&fx, &c020, &fx.pt, None, Some(&a1_050)),
            "a0c with another pq-a1",
            "not the artifact recorded",
        );
        rejected(
            verify_with(&fx, &c050, &fx.pt, None, None),
            "a0c without its source",
            "needs --cost-match-from",
        );
        rejected(
            verify_with(&fx, &a1_050, &fx.pt, None, Some(&a1_050)),
            "count budget with a cost source",
            "for a0c artifacts only",
        );
        for rho in [50, 20] {
            let (c, a) = (rec("pq", "a0c", rho), rec("pq", "a1", rho));
            assert!(c.retained_cost.0 <= a.retained_cost.0);
        }

        // ---- pruned-f32 runs = exhaustive search on an equivalent InvertedIndex ----
        let (qs, _) = crate::load_queries(
            crate::QFormat::Pretokenized,
            &fx.queries,
            None,
            None,
            &fx.rinv,
            TERMS,
        )
        .unwrap();
        for rho in [100, 50, 20] {
            let artifact = lsx(&fx, "pq", "a1", rho);
            let (rec, inv) = pruned_index(&fx, &artifact);
            let want = fx.root.join(format!("want-{rho}.trec"));
            let res = query::exhaustive_search(&inv, &qs, 50);
            write_run(&want, &qs.qids, &res, &format!("{}.f32", rec.artifact_id)).unwrap();
            let got = fx.runs.join(&rec.artifact_id).join("dev.trec");
            assert_eq!(fs::read(got).unwrap(), fs::read(want).unwrap(), "ρ={rho}");
        }

        // ---- MaxScore ≡ exhaustive (Phase 3 harness) ----
        let r020 = lsx(&fx, "pq", "a1", 20);
        let ex = fx.root.join("ex.trec");
        lsx_search(
            &r020,
            &fx.queries,
            "exhaustive",
            &["--out-run", ex.to_str().unwrap()],
        )
        .unwrap();
        lsx_search(
            &r020,
            &fx.queries,
            "maxscore",
            &["--check-against", ex.to_str().unwrap()],
        )
        .unwrap();

        // ---- rejections ----
        let r050 = lsx(&fx, "pq", "a1", 50);
        // The tamper harness itself produces a valid artifact when nothing is changed.
        let same = tampered(&fx, &r050, "same", |_| {}, |_| {});
        verify_with(&fx, &same, &fx.pt, None, None).unwrap();
        let cases: Vec<(&str, &str, PathBuf)> = vec![
            (
                "docid changed",
                "bytes differ",
                tampered(
                    &fx,
                    &r050,
                    "docid",
                    |inv| {
                        let i = (0..inv.docids.len() - 1)
                            .find(|&i| inv.docids[i] + 1 < inv.docids[i + 1])
                            .unwrap();
                        inv.docids[i] += 1;
                    },
                    |_| {},
                ),
            ),
            (
                "posting removed",
                "bytes differ",
                tampered(
                    &fx,
                    &r050,
                    "removed",
                    |inv| {
                        inv.docids.remove(3);
                        inv.weights.remove(3);
                        for o in &mut inv.offsets[1..] {
                            *o -= 1;
                        }
                    },
                    |_| {},
                ),
            ),
            (
                "posting added",
                "bytes differ",
                tampered(
                    &fx,
                    &r050,
                    "added",
                    |inv| {
                        let end = inv.offsets[1] as usize;
                        let i = (0..end - 1)
                            .find(|&i| inv.docids[i] + 1 < inv.docids[i + 1])
                            .unwrap();
                        let w = inv.weights[..end].iter().copied().fold(0.0, f32::max);
                        inv.docids.insert(i + 1, inv.docids[i] + 1);
                        inv.weights.insert(i + 1, w);
                        for o in &mut inv.offsets[1..] {
                            *o += 1;
                        }
                    },
                    |_| {},
                ),
            ),
            (
                "codebook point changed",
                "bytes differ",
                tampered(
                    &fx,
                    &r050,
                    "point",
                    |_| {},
                    |cbs| {
                        let cb = cbs.get(0).clone();
                        let mut points = cb.points.clone();
                        points[0] *= 0.5;
                        let cb = Codebook::new(points, cb.thresholds.clone()).unwrap();
                        match cbs.local.get_mut(&0) {
                            Some(local) => *local = cb,
                            None => cbs.global = cb,
                        }
                    },
                ),
            ),
        ];
        for (what, needle, path) in cases {
            rejected(verify_with(&fx, &path, &fx.pt, None, None), what, needle);
        }
        // The same postings and codebooks written with adaptive packing.
        let adaptive = rewritten(&fx, &r050, "adaptive", |_| {}, |_| {}, Packing::Adaptive);
        rejected(
            verify_with(&fx, &adaptive, &fx.pt, None, None),
            "adaptive packing",
            "bytes differ",
        );

        // Wrong K*: same files, another docid in the record.
        let kdir = fx.root.join("bad").join("kstar");
        fs::create_dir_all(&kdir).unwrap();
        let kfile = kdir.join(r050.file_name().unwrap());
        fs::copy(&r050, &kfile).unwrap();
        fs::copy(rinv::vocab_path(&r050), rinv::vocab_path(&kfile)).unwrap();
        let mut meta: serde_json::Value =
            serde_json::from_slice(&fs::read(rinv::meta_path(&r050)).unwrap()).unwrap();
        let d = meta["prune"]["k_star"]["d"].as_u64().unwrap();
        meta["prune"]["k_star"]["d"] = (d ^ 1).into();
        fs::write(rinv::meta_path(&kfile), meta.to_string()).unwrap();
        rejected(
            verify_with(&fx, &kfile, &fx.pt, None, None),
            "wrong K*",
            "K* is not a posting",
        );

        // Cross-model pt_counts: counted on another vocabulary.
        let other = fx.root.join("other");
        fs::create_dir_all(&other).unwrap();
        let other_rinv = other.join("toy.f32.rinv");
        write_rinv(&other_rinv, &names("u"));
        let other_pt = other.join("pt_counts.tsv");
        pt(&pt_args(&fx, &other_rinv, &fx.roster, &[], &other_pt)).unwrap();
        rejected(
            verify_with(&fx, &r050, &other_pt, None, None),
            "cross-model pt",
            "another vocabulary",
        );

        // Broken nesting: another arm, or the smaller artifact as the larger one.
        let a0_050 = lsx(&fx, "pq", "a0", 50);
        rejected(
            verify_with(&fx, &r020, &fx.pt, Some(&a0_050), None),
            "other arm",
            "different order",
        );
        rejected(
            verify_with(&fx, &r050, &fx.pt, Some(&r020), None),
            "reversed",
            "must be the larger",
        );
        // Reported meta.json fields are recomputed by verify.
        type MetaEdit = (&'static str, fn(&mut serde_json::Value), &'static str);
        let edits: [MetaEdit; 6] = [
            (
                "raw mass",
                |m| {
                    let x = m["cumulative"]["removed_raw_mass"].as_f64().unwrap();
                    m["cumulative"]["removed_raw_mass"] = (x * 1.001).into();
                },
                "removed_raw_mass",
            ),
            (
                "rmse",
                |m| {
                    let x = m["fit"]["error"]["rmse"].as_f64().unwrap();
                    m["fit"]["error"]["rmse"] = (x * 1.5).into();
                },
                "fit.error",
            ),
            (
                "emptied docs",
                |m| m["cumulative"]["emptied_documents"] = 12345.into(),
                "emptied documents",
            ),
            (
                "tie count",
                |m| {
                    let x = m["cumulative"]["ties"]["count"].as_u64().unwrap();
                    m["cumulative"]["ties"]["count"] = (x + 1).into();
                },
                "tie statistics",
            ),
            (
                "written bytes",
                |m| m["written"]["measured"]["docids"] = 1.into(),
                "written bytes",
            ),
            (
                "config digest",
                |m| m["prune"]["config_sha256"] = "0".repeat(64).into(),
                "config digest",
            ),
        ];
        for (i, (what, edit, needle)) in edits.into_iter().enumerate() {
            let copy = copy_artifact(&fx, &r050, &format!("meta-{i}"), false);
            let mut m: serde_json::Value =
                serde_json::from_slice(&fs::read(rinv::meta_path(&copy)).unwrap()).unwrap();
            edit(&mut m);
            fs::write(rinv::meta_path(&copy), m.to_string()).unwrap();
            rejected(verify_with(&fx, &copy, &fx.pt, None, None), what, needle);
        }
        // A stamped reference whose vocabulary sidecar was replaced.
        let revocab = copy_artifact(&fx, &r050, "nest-vocab", true);
        fs::write(rinv::vocab_path(&revocab), "wrong\n").unwrap();
        rejected(
            verify_with(&fx, &r020, &fx.pt, Some(&revocab), None),
            "reference vocab replaced",
            "vocabulary sidecar differs",
        );
        // Nesting references must carry a current verification stamp.
        let unstamped = copy_artifact(&fx, &r050, "nest-unstamped", false);
        rejected(
            verify_with(&fx, &r020, &fx.pt, Some(&unstamped), None),
            "unstamped reference",
            "is not prune-verified",
        );
        let stale = copy_artifact(&fx, &r050, "nest-stale", true);
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(rinv::meta_path(&stale)).unwrap()).unwrap();
        fs::write(
            rinv::meta_path(&stale),
            meta.to_string(), // same record, other bytes
        )
        .unwrap();
        rejected(
            verify_with(&fx, &r020, &fx.pt, Some(&stale), None),
            "stale stamp",
            "stamp is stale",
        );

        // stamp-check: current stamps pass; a stale or copied artifact does not.
        stamp_check(&StampCheckArgs {
            lsx: vec![r050.clone(), r020.clone(), c050.clone()],
            phase3_only: false,
        })
        .unwrap();
        let (r_c050, r_a050) = (
            stamp_record(&c050, false).unwrap(),
            stamp_record(&lsx(&fx, "pq", "a1", 50), false).unwrap(),
        );
        assert_eq!(
            r_c050["cost_match_from"]["artifact_id"],
            r_a050["artifact_id"]
        );
        assert_eq!(
            r_c050["cost_match_from"]["lsx_sha256"],
            r_a050["lsx_sha256"]
        );
        assert_eq!(
            r_c050["cost_match_from"]["meta_sha256"],
            r_a050["meta_sha256"]
        );
        assert!(r_c050["cost_match_from"]["retained_cost"].is_string());
        assert_eq!(r_c050["nested_with"], serde_json::Value::Null);
        assert_eq!(r_a050["cost_match_from"], serde_json::Value::Null);
        let p3 = stamp_record(&lsx(&fx, "pq", "a1", 50), true).unwrap();
        assert_eq!(
            p3["vocab_sha256"].as_str().unwrap(),
            sha256_file(&rinv::vocab_path(&fx.rinv)).unwrap()
        );
        assert_eq!(
            r_a050["inputs"]["rinv_sha256_prefix"].as_str().unwrap(),
            &crate::lsx::sha256_prefix(&fx.rinv).unwrap()
        );
        assert_eq!(
            r_a050["config_sha256"].as_str().unwrap(),
            resolved_config(&fx.configs, &fx.records, r_a050["config"].as_str().unwrap())
                .unwrap()
                .1
        );
        let nested = &stamp_record(&r020, false).unwrap()["nested_with"];
        assert_eq!(nested["artifact_id"], r_a050["artifact_id"]);
        assert_eq!(nested["lsx_sha256"], r_a050["lsx_sha256"]);
        for bad in [&stale, &unstamped] {
            rejected(
                stamp_check(&StampCheckArgs {
                    lsx: vec![bad.to_path_buf()],
                    phase3_only: false,
                }),
                "stamp-check on a stale artifact",
                "without current stamps",
            );
        }

        // Keep the toy workspace for the Python keep-set check (scripts/tests).
        if let Some(dest) = std::env::var_os("LSR_PRUNE_E2E_KEEP") {
            let status = std::process::Command::new("cp")
                .arg("-R")
                .arg(&fx.root)
                .arg(&dest)
                .status()
                .unwrap();
            assert!(status.success());
        }
    }
}
