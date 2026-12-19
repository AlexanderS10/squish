//! CLI for materializing and validating the compressed `.lsx` base index.

use crate::{quant::git, sha256::Sha256};
use anyhow::{Context, Result, ensure};
use clap::{Args, Subcommand, ValueEnum};
use index::lsx::{self, ComponentBytes, CountingSink, FileSink, LsxIndex, Packing};
use index::{GridIndex, rinv};
use quantize::materialize::{Materialize, Phase2Record, check_space, components};
use quantize::space::{self, BlockMaxLevels, SpaceReport};
use quantize::{QuantConfig, TermCodebooks, TermCounts, fit_configs, global_hist, load_configs};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Commands for fixed and adaptive LSX base indexes.
#[derive(Subcommand)]
pub enum LsxCmd {
    /// Refit the selected quantization configs, check their identity and materialize them.
    Build(BuildArgs),
    /// Check the index structure, fully decode it or compare it with the source model.
    Verify(VerifyArgs),
    /// Fixed-point exhaustive or MaxScore search over a verified index (parallel).
    Search(crate::lsx_query::SearchArgs),
    /// Single-thread latency benchmark (prefault, warm-up, timed passes, counting pass).
    Bench(crate::lsx_query::BenchArgs),
    /// Print the decoded postings of selected terms as `term  docid  code  point` (read-only).
    DumpTerms(DumpTermsArgs),
}

/// Flags for `lsx dump-terms`.
#[derive(Args)]
pub struct DumpTermsArgs {
    /// Serialized index (opened with `LsxIndex::open`).
    #[arg(long)]
    lsx: PathBuf,
    /// File with one term id per line.
    #[arg(long)]
    terms: PathBuf,
    /// Output path: a TSV (`term doc code point_bits`), or with `--binary` little-endian
    /// `(u32 term, u32 doc)` pairs.
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    binary: bool,
}

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Model {
    Bm25,
    Deepimpact,
    Splade,
}

impl Model {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Bm25 => "bm25",
            Self::Deepimpact => "deepimpact",
            Self::Splade => "splade",
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum OutputPacking {
    Fx,
    Ad,
    CountOnly,
}

/// Flags for materialization. Count-only prices both packings without writing posting files.
#[derive(Args)]
pub struct BuildArgs {
    /// Source f32 .rinv index.
    #[arg(long)]
    pub(crate) index: PathBuf,
    /// Model associated with the source index.
    #[arg(long, value_enum)]
    pub(crate) model: Model,
    /// Codebook configuration grid of the quantization sweep.
    #[arg(long, default_value = "scripts/phase2_configs.json")]
    pub(crate) configs: PathBuf,
    /// Comma-separated config ids.
    #[arg(long, required = true, value_delimiter = ',')]
    pub(crate) only: Vec<String>,
    /// Fits and sizes recorded by the quantization sweep (defaults to results/phase2/<model>/configs.jsonl).
    #[arg(long)]
    pub(crate) phase2_configs: Option<PathBuf>,
    /// Posting block length.
    #[arg(long, default_value_t = space::DEFAULT_BLOCK as u16, value_parser = clap::value_parser!(u16).range(1..))]
    pub(crate) block: u16,
    /// File packing, or count-only to simulate both packings.
    #[arg(long, value_enum, default_value = "fx")]
    pub(crate) packing: OutputPacking,
    /// Output directory (defaults to indexes/lsx/<model>).
    #[arg(long)]
    pub(crate) out: Option<PathBuf>,
    /// Postings clipping: `a` writes the sidecar of an existing verified base
    /// (`<base id>.clipA-f<p>.hi`); `b` builds the capped low base `clipB-<family>-b<low>-f<p>`
    /// from each `--only` config plus its residual sidecar.
    #[arg(long, value_enum)]
    pub(crate) clip: Option<crate::lsx_clip::ClipArg>,
    /// Setting B: assert the low width of every `--only` config.
    #[arg(long, requires = "clip")]
    pub(crate) low_b: Option<u32>,
    /// Clip fraction denominator `p` (at most `df / p` postings of a list are high).
    #[arg(long, default_value_t = 64, requires = "clip", value_parser = clap::value_parser!(u32).range(2..))]
    pub(crate) clip_p: u32,
}

/// Flags for independent verification of an LSX artifact.
#[derive(Args)]
pub struct VerifyArgs {
    /// Serialized index.
    #[arg(long)]
    lsx: PathBuf,
    /// Clipping sidecar of `--lsx`: always fully decoded, re-derived (setting A) or checked for the
    /// priming invariant (setting B), priced against the independent oracle, and stamped for
    /// exactly this base file. The base must already be stamped, or pass `--decode` to decode and
    /// stamp it first.
    #[arg(long)]
    hi: Option<PathBuf>,
    /// Fully decode the index and write the verification stamp required by search.
    #[arg(long)]
    decode: bool,
    /// Refit on the source and check every component and posting.
    #[arg(long, requires_all = ["index", "config", "phase2_configs"])]
    space: bool,
    /// Original .rinv index used for --space.
    #[arg(long, requires = "space")]
    index: Option<PathBuf>,
    /// Quantization config id used for --space.
    #[arg(long, requires = "space")]
    config: Option<String>,
    /// Quantization sweep records for --space.
    #[arg(long, requires = "space")]
    phase2_configs: Option<PathBuf>,
}

/// Dispatches the LSX subcommand.
pub fn run(cmd: LsxCmd) -> Result<()> {
    match cmd {
        LsxCmd::Build(args) => build(args),
        LsxCmd::Verify(args) => verify(args),
        LsxCmd::Search(args) => crate::lsx_query::search(args),
        LsxCmd::Bench(args) => crate::lsx_query::bench(args),
        LsxCmd::DumpTerms(args) => dump_terms(&args),
    }
}

pub(crate) fn fit_selected(
    grid: &GridIndex,
    configs: &[QuantConfig],
) -> Result<Vec<TermCodebooks>> {
    let counts = TermCounts::build(grid);
    let hist = global_hist(grid, &counts);
    Ok(fit_configs(grid, &counts, &hist, configs)?
        .into_iter()
        .map(|(cbs, _)| cbs)
        .collect())
}

pub(crate) fn load_records(
    path: &Path,
    ids: &HashSet<&str>,
) -> Result<HashMap<String, Phase2Record>> {
    let file =
        File::open(path).with_context(|| format!("open quantization sweep records {path:?}"))?;
    let mut records = HashMap::new();
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Phase2Record = serde_json::from_str(&line)
            .with_context(|| format!("parse {path:?} line {}", i + 1))?;
        if ids.contains(row.id.as_str()) {
            ensure!(
                !records.contains_key(&row.id),
                "duplicate sweep row for {}",
                row.id
            );
            records.insert(row.id.clone(), row);
        }
    }
    for id in ids {
        ensure!(
            records.contains_key(*id),
            "missing sweep record {id} in {path:?}"
        );
    }
    Ok(records)
}

pub(crate) fn artifact_id(config: &str, block: u16, suffix: &str) -> Result<String> {
    ensure!(
        !config.is_empty()
            && config != "."
            && config != ".."
            && config
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
        "invalid LSX config id for an artifact name: {config:?}"
    );
    Ok(format!("{config}.B{block}.{suffix}"))
}

pub(crate) fn sha256_prefix(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open source {path:?} for hashing"))?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hash.finish_hex()[..16].to_owned())
}

#[derive(Serialize)]
pub(crate) struct Provenance {
    pub(crate) argv: Vec<String>,
    pub(crate) git_commit: Option<String>,
    pub(crate) git_dirty: Option<bool>,
    pub(crate) source_rinv: PathBuf,
    pub(crate) source_rinv_bytes: u64,
    pub(crate) source_rinv_sha256_prefix: String,
    pub(crate) model: Model,
}

#[derive(Serialize)]
struct Comparison {
    packing: Packing,
    measured: ComponentBytes,
    space_report: ComponentBytes,
    phase2: Option<ComponentBytes>,
}

fn compare(
    actual: ComponentBytes,
    report: &SpaceReport,
    packing: Packing,
    recorded: &Phase2Record,
) -> Result<Comparison> {
    check_space(actual, report, packing)?;
    let phase2 = recorded.check_space(actual, report.block as u16, packing)?;
    Ok(Comparison {
        packing,
        measured: actual,
        space_report: components(&report.bytes, packing),
        phase2,
    })
}

pub(crate) fn write_json(path: &Path, data: &impl Serialize) -> Result<()> {
    let mut file = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer_pretty(&mut file, data)?;
    writeln!(file)?;
    file.flush()?;
    Ok(())
}

pub(crate) fn require_absent(path: &Path, message: &str) -> Result<()> {
    match path.symlink_metadata() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("check destination {path:?}")),
        Ok(_) => anyhow::bail!("{message} {path:?}"),
    }
}

struct ArtifactPaths {
    id: String,
    staging: PathBuf,
    index: Option<IndexPaths>,
    meta: PathBuf,
}

struct IndexPaths {
    packing: Packing,
    lsx: PathBuf,
    vocab: PathBuf,
}

impl ArtifactPaths {
    fn new(out: &Path, config: &str, block: u16, packing: Option<Packing>) -> Result<Self> {
        let id = artifact_id(config, block, packing.map_or("count-only", Packing::suffix))?;
        let staging = out.join(format!(".{id}.staging"));
        let index = packing.map(|packing| {
            let lsx = out.join(format!("{id}.lsx"));
            let vocab = rinv::vocab_path(&lsx);
            IndexPaths {
                packing,
                lsx,
                vocab,
            }
        });
        let meta = index.as_ref().map_or_else(
            || out.join(format!("{id}.meta.json")),
            |paths| rinv::meta_path(&paths.lsx),
        );
        Ok(Self {
            id,
            staging,
            index,
            meta,
        })
    }

    fn destinations(&self) -> impl Iterator<Item = &Path> {
        let index = self.index.as_ref();
        [
            index.map(|paths| paths.vocab.as_path()),
            Some(self.meta.as_path()),
            index.map(|paths| paths.lsx.as_path()),
        ]
        .into_iter()
        .flatten()
    }

    fn preflight(&self) -> Result<()> {
        require_absent(
            &self.staging,
            "artifact staging path already exists (active or stale build):",
        )?;
        for path in self.destinations() {
            require_absent(path, "refusing to replace existing artifact")?;
        }
        Ok(())
    }
}

/// A same-filesystem staging directory that also serializes builds of the same artifact.
pub(crate) struct Staging {
    dir: PathBuf,
    removed: bool,
}

impl Staging {
    pub(crate) fn new(path: &Path) -> Result<Self> {
        fs::create_dir(path)
            .with_context(|| format!("reserve artifact staging directory {path:?}"))?;
        Ok(Self {
            dir: path.to_path_buf(),
            removed: false,
        })
    }

    pub(crate) fn path(&self, final_path: &Path) -> PathBuf {
        self.dir.join(final_path.file_name().unwrap())
    }

    fn publish(self, artifact: &ArtifactPaths) -> Result<()> {
        let paths: Vec<&Path> = artifact.destinations().collect();
        self.publish_paths(&paths)
    }

    /// Syncs, then renames every staged file to its final path (all or none), then removes the
    /// staging directory.
    pub(crate) fn publish_paths(mut self, paths: &[&Path]) -> Result<()> {
        for &path in paths {
            let staged = self.path(path);
            File::open(&staged)
                .and_then(|file| file.sync_all())
                .with_context(|| format!("sync staged artifact {staged:?}"))?;
        }
        for &path in paths {
            require_absent(path, "refusing to replace existing artifact")?;
        }
        for (i, &path) in paths.iter().enumerate() {
            if let Err(error) = fs::rename(self.path(path), path) {
                for &published in &paths[..i] {
                    let _ = fs::remove_file(published);
                }
                return Err(error).with_context(|| format!("publish {path:?}"));
            }
        }
        fs::remove_dir(&self.dir)
            .with_context(|| format!("remove published staging directory {:?}", self.dir))?;
        self.removed = true;
        let out = self
            .dir
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        File::open(out)
            .and_then(|dir| dir.sync_all())
            .with_context(|| format!("sync output directory {out:?}"))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.removed {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

fn build(args: BuildArgs) -> Result<()> {
    if let Some(mode) = args.clip {
        return crate::lsx_clip::build(&args, mode);
    }
    let model = args.model.name();
    let out = args
        .out
        .unwrap_or_else(|| PathBuf::from(format!("indexes/lsx/{model}")));
    let phase2_path = args
        .phase2_configs
        .unwrap_or_else(|| PathBuf::from(format!("results/phase2/{model}/configs.jsonl")));
    let only: HashSet<&str> = args.only.iter().map(String::as_str).collect();
    ensure!(
        only.len() == args.only.len(),
        "--only contains duplicate ids"
    );
    let configs: Vec<_> = load_configs(&args.configs)?
        .into_iter()
        .filter(|cfg| only.contains(cfg.id.as_str()))
        .collect();
    ensure!(
        configs.len() == only.len(),
        "unknown --only config(s): {:?}",
        args.only
            .iter()
            .filter(|id| !configs.iter().any(|c| &c.id == *id))
            .collect::<Vec<_>>()
    );
    let (file_packing, to_count): (_, &[_]) = match args.packing {
        OutputPacking::Fx => (Some(Packing::Fixed), &[Packing::Adaptive]),
        OutputPacking::Ad => (Some(Packing::Adaptive), &[Packing::Fixed]),
        OutputPacking::CountOnly => (None, &[Packing::Fixed, Packing::Adaptive]),
    };
    let artifacts = configs
        .iter()
        .map(|cfg| ArtifactPaths::new(&out, &cfg.id, args.block, file_packing))
        .collect::<Result<Vec<_>>>()?;
    for artifact in &artifacts {
        artifact.preflight()?;
    }
    let records = load_records(&phase2_path, &only)?;
    let source_vocab = rinv::vocab_path(&args.index);
    let vocab_bytes = fs::metadata(&source_vocab)
        .with_context(|| format!("stat {source_vocab:?}"))?
        .len();
    let provenance = Provenance {
        argv: std::env::args().collect(),
        git_commit: git(&["rev-parse", "HEAD"]),
        git_dirty: git(&["status", "--porcelain"]).map(|s| !s.is_empty()),
        source_rinv_bytes: fs::metadata(&args.index)?.len(),
        source_rinv_sha256_prefix: sha256_prefix(&args.index)?,
        source_rinv: args.index,
        model: args.model,
    };

    eprintln!("[lsx] loading {}", provenance.source_rinv.display());
    let grid = GridIndex::from_inverted(rinv::load(&provenance.source_rinv)?)?;
    eprintln!(
        "[lsx] fitting {} config(s) over {} postings",
        configs.len(),
        grid.num_postings()
    );
    let fits = fit_selected(&grid, &configs)?;
    let fingerprints = configs
        .iter()
        .zip(&fits)
        .map(|(config, cbs)| records[&config.id].check_fit(config, cbs))
        .collect::<Result<Vec<_>>>()?;
    let docids = space::docid_space(&grid, args.block as usize);
    let maxima = BlockMaxLevels::build(&grid, args.block as usize);
    fs::create_dir_all(&out)?;

    for (((config, cbs), fingerprint), artifact) in
        configs.iter().zip(fits).zip(fingerprints).zip(artifacts)
    {
        let record = &records[&config.id];
        let opts = Materialize::for_config(config, args.block, vocab_bytes)?;
        let report = opts.space(&grid, &cbs, &docids, &maxima)?;
        let id = &artifact.id;
        let stage = Staging::new(&artifact.staging)?;

        let mut counted = Vec::new();
        for &packing in to_count {
            let (sink, bytes) = opts.write(&grid, &cbs, packing, CountingSink::default())?;
            ensure!(
                sink.file_len() == bytes.file_len(),
                "{id}: counting sink length differs from components"
            );
            counted.push(compare(bytes, &report, packing, record)?);
            eprintln!(
                "[lsx] {}.{} counted {} bytes with vocab",
                config.id,
                packing.suffix(),
                bytes.total
            );
        }
        let written = if let Some(paths) = &artifact.index {
            let temp = stage.path(&paths.lsx);
            let (_, bytes) = opts.write(&grid, &cbs, paths.packing, FileSink::create(&temp)?)?;
            ensure!(
                fs::metadata(&temp)?.len() == bytes.file_len(),
                "{id}: file length differs from components"
            );
            let copied = fs::copy(&source_vocab, stage.path(&paths.vocab))?;
            ensure!(
                copied == bytes.vocab,
                "{id}: vocab size changed during build"
            );
            Some(compare(bytes, &report, paths.packing, record)?)
        } else {
            None
        };
        let meta = serde_json::json!({
            "artifact_id": file_packing.map(|_| id),
            "config": config,
            "fit_fingerprint": fingerprint,
            "block": args.block,
            "provenance": provenance,
            "space_report": report,
            "written": written,
            "counted": counted,
            "peak_rss_bytes": common::peak_rss_bytes(),
        });
        write_json(&stage.path(&artifact.meta), &meta)?;
        stage.publish(&artifact)?;
        if let (Some(written), Some(paths)) = (written, &artifact.index) {
            eprintln!(
                "[lsx] wrote {} ({} bytes with vocab)",
                paths.lsx.display(),
                written.measured.total
            );
        } else {
            eprintln!("[lsx] wrote {}", artifact.meta.display());
        }
    }
    Ok(())
}

fn dump_terms(args: &DumpTermsArgs) -> Result<()> {
    let index = LsxIndex::open(&args.lsx)?;
    let text = fs::read_to_string(&args.terms).with_context(|| format!("read {:?}", args.terms))?;
    let mut out = BufWriter::new(File::create_new(&args.out)?);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let term: u32 = line
            .trim()
            .parse()
            .with_context(|| format!("bad term id {line:?}"))?;
        let list = index
            .list(term)
            .with_context(|| format!("term {term} outside the index"))?;
        let points = index.points(term).unwrap_or(&[]);
        let mut cursor = lsx::ListCursor::<false>::new(list);
        let mut doc = cursor.advance_block();
        while doc != u32::MAX {
            let code = cursor.code().context("positioned cursor without a code")?;
            let point = points
                .get(code as usize)
                .with_context(|| format!("term {term}: code {code} outside its codebook"))?;
            if args.binary {
                out.write_all(&term.to_le_bytes())?;
                out.write_all(&doc.to_le_bytes())?;
            } else {
                writeln!(out, "{term}\t{doc}\t{code}\t{:08x}", point.to_bits())?;
            }
            doc = cursor.next();
        }
    }
    out.flush()?;
    Ok(())
}

fn verify(args: VerifyArgs) -> Result<()> {
    if let Some(hi) = &args.hi {
        ensure!(!args.space, "--space checks the base; run it without --hi");
        return crate::lsx_clip::verify_hi(&args.lsx, hi, args.decode);
    }
    if args.space {
        verify_space(&args)?;
    } else if args.decode {
        print_stamp_written(&lsx::verify(&args.lsx)?);
    } else {
        LsxIndex::open(&args.lsx)?;
    }
    Ok(())
}

fn print_stamp_written(index: &LsxIndex) {
    eprintln!(
        "[lsx] decoded {} postings and wrote verification stamp",
        index.num_postings()
    );
}

fn verify_space(args: &VerifyArgs) -> Result<()> {
    let rinv = args.index.as_deref().context("--space requires --index")?;
    let id = args
        .config
        .as_deref()
        .context("--space requires --config")?;
    let phase2 = args
        .phase2_configs
        .as_deref()
        .context("--space requires --phase2-configs")?;
    let rows = load_records(phase2, &HashSet::from([id]))?;
    let row = &rows[id];
    let config = row
        .config
        .as_ref()
        .context("sweep row has no quantization config")?;
    let source_vocab = fs::read(rinv::vocab_path(rinv)).context("read source vocabulary")?;
    let target_vocab = fs::read(rinv::vocab_path(&args.lsx)).context("read LSX vocabulary")?;
    ensure!(
        source_vocab == target_vocab,
        "LSX vocabulary differs from source"
    );
    let vocab_bytes = source_vocab.len() as u64;
    drop((source_vocab, target_vocab));
    let grid = GridIndex::from_inverted(rinv::load(rinv)?)?;
    let mut fits = fit_selected(&grid, std::slice::from_ref(config))?;
    let cbs = fits.pop().unwrap();
    row.check_fit(config, &cbs)?;
    let (index, comparison) = lsx::verify_with(&args.lsx, args.decode, |index| {
        let layout = index.layout();
        let opts = Materialize::for_config(config, layout.block, vocab_bytes)?;
        let docids = space::docid_space(&grid, layout.block as usize);
        let maxima = BlockMaxLevels::build(&grid, layout.block as usize);
        let report = opts.space(&grid, &cbs, &docids, &maxima)?;
        let comparison = compare(
            index.component_bytes(vocab_bytes),
            &report,
            layout.packing,
            row,
        )?;
        Ok((opts.round_trip_check(index, &grid, &cbs)?, comparison))
    })?;
    if args.decode {
        print_stamp_written(&index);
    }
    println!("{}", serde_json::to_string_pretty(&comparison)?);
    eprintln!("[lsx] space and source round trip verified");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::tmp::TempDir;

    #[test]
    fn build_checks_every_destination_before_opening_the_source() {
        let dir = TempDir::new("lsx-build-preflight");
        let out = dir.path().join("output");
        fs::create_dir(&out).unwrap();
        let id = "kmeans-pt-p2-b4";
        let artifact = ArtifactPaths::new(&out, id, 128, Some(Packing::Fixed)).unwrap();
        let build_args = || BuildArgs {
            index: dir.path().join("missing-source"),
            model: Model::Bm25,
            configs: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../scripts/phase2_configs.json"),
            only: vec!["kmeans-pt-p1-b4".into(), id.into()],
            phase2_configs: Some(dir.path().join("missing-phase2-records")),
            block: 128,
            packing: OutputPacking::Fx,
            out: Some(out.clone()),
            clip: None,
            low_b: None,
            clip_p: 64,
        };
        fs::create_dir(&artifact.staging).unwrap();
        let error = build(build_args()).unwrap_err().to_string();
        assert!(error.contains("active or stale build"), "{error}");
        fs::remove_dir(&artifact.staging).unwrap();
        for path in artifact.destinations() {
            fs::write(path, []).unwrap();
            let error = build(build_args()).unwrap_err().to_string();
            assert!(
                error.contains("refusing to replace existing artifact"),
                "{error}"
            );
            assert!(error.contains(path.to_str().unwrap()), "{error}");
            fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn publish_checks_again_after_preflight_and_publishes_all_staged_files() {
        let dir = TempDir::new("lsx-publish");
        let artifact =
            ArtifactPaths::new(dir.path(), "config", 128, Some(Packing::Adaptive)).unwrap();
        artifact.preflight().unwrap();
        let populate = || {
            let stage = Staging::new(&artifact.staging).unwrap();
            for path in artifact.destinations() {
                fs::write(stage.path(path), b"new").unwrap();
            }
            stage
        };
        let stage = populate();
        fs::write(&artifact.meta, b"existing").unwrap();
        assert!(stage.publish(&artifact).is_err());
        assert_eq!(fs::read(&artifact.meta).unwrap(), b"existing");
        let paths = artifact.index.as_ref().unwrap();
        assert!(!paths.lsx.exists());
        assert!(!paths.vocab.exists());
        fs::remove_file(&artifact.meta).unwrap();
        populate().publish(&artifact).unwrap();
        assert!(!artifact.staging.exists());
        for path in artifact.destinations() {
            assert_eq!(fs::read(path).unwrap(), b"new");
        }
    }
}
