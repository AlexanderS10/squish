//! `lsr lsx build --clip a|b` and `lsr lsx verify --hi`: postings-clipping sidecars (spec §6–8).

use crate::lsx::{
    BuildArgs, OutputPacking, Provenance, Staging, artifact_id, fit_selected, load_records,
    require_absent, sha256_prefix, write_json,
};
use crate::quant::git;
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use index::lsx::{
    self, ClipMode, DecodedBlock, FileSink, HiIndex, HiPricer, LsxIndex, Packing, hi_verify_with,
};
use index::{GridIndex, rinv};
use quantize::clip::{
    BOptions, BaseRef, ClipRule, build_a, check_a, clip_grid_in_place, write_b_sidecar,
};
use quantize::materialize::{Materialize, check_space};
use quantize::space::{self, BlockMaxLevels};
use quantize::{FamilyKind, QuantConfig, Scope, load_configs};
use std::cell::RefCell;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Clipping setting on the command line.
#[derive(Clone, Copy, ValueEnum)]
pub enum ClipArg {
    /// Setting A: quantize, then clip (sidecar of an existing base).
    A,
    /// Setting B: clip, then quantize (capped low base plus residual sidecar).
    B,
}

struct Selected {
    out: PathBuf,
    configs: Vec<QuantConfig>,
    packing: Packing,
    rule: ClipRule,
}

fn select(args: &BuildArgs, model: &str) -> Result<Selected> {
    let packing = match args.packing {
        OutputPacking::Fx => Packing::Fixed,
        OutputPacking::Ad => Packing::Adaptive,
        OutputPacking::CountOnly => anyhow::bail!("--clip needs --packing fx or ad"),
    };
    let rule = ClipRule {
        p: args.clip_p,
        l_min: ClipRule::PAPER.l_min,
    };
    rule.validate()?;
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
    Ok(Selected {
        out: args
            .out
            .clone()
            .unwrap_or_else(|| PathBuf::from(format!("indexes/lsx/{model}"))),
        configs,
        packing,
        rule,
    })
}

fn provenance(args: &BuildArgs) -> Result<Provenance> {
    Ok(Provenance {
        argv: std::env::args().collect(),
        git_commit: git(&["rev-parse", "HEAD"]),
        git_dirty: git(&["status", "--porcelain"]).map(|s| !s.is_empty()),
        source_rinv_bytes: fs::metadata(&args.index)?.len(),
        source_rinv_sha256_prefix: sha256_prefix(&args.index)?,
        source_rinv: args.index.clone(),
        model: args.model,
    })
}

fn artifact_name(config: &str, block: u16, packing: Packing) -> Result<String> {
    artifact_id(config, block, packing.suffix())
}

/// The sidecar's verification stamp next to `path`.
fn stamp_path(path: &Path) -> PathBuf {
    rinv::sidecar(path, ".verified.json")
}

/// The setting B protocol (spec §7): families `lin-pt` and `kmeans-pt-p2`, `b_low` in `{3, 4}`,
/// and the Phase 2 hybrid rule (`pt_min_df = 256·2^b`, i.e. no override). Returns the family name.
fn check_b_config(cfg: &QuantConfig) -> Result<&'static str> {
    let family = match (cfg.family, cfg.p) {
        (FamilyKind::LinRaw, None) => "lin-pt",
        (FamilyKind::KMeans, Some(2)) => "kmeans-pt-p2",
        _ => anyhow::bail!(
            "{}: setting B supports only the lin-pt and kmeans-pt-p2 families",
            cfg.id
        ),
    };
    ensure!(
        cfg.scope == Scope::PerTerm,
        "{}: setting B refits per-term configs (hybrid rule df >= 256·2^b)",
        cfg.id
    );
    ensure!(
        matches!(cfg.b, 3 | 4),
        "{}: setting B needs b_low in {{3, 4}} (got {})",
        cfg.id,
        cfg.b
    );
    ensure!(
        cfg.min_df() == 256u64 << cfg.b,
        "{}: setting B needs the hybrid rule pt_min_df = 256·2^b = {} (got {})",
        cfg.id,
        256u64 << cfg.b,
        cfg.min_df()
    );
    ensure!(
        cfg.id == format!("{family}-b{}", cfg.b),
        "{}: expected the id {family}-b{}",
        cfg.id,
        cfg.b
    );
    Ok(family)
}

/// Dispatches `lsr lsx build --clip ...`.
pub fn build(args: &BuildArgs, mode: ClipArg) -> Result<()> {
    match mode {
        ClipArg::A => build_setting_a(args),
        ClipArg::B => build_setting_b(args),
    }
}

fn build_setting_a(args: &BuildArgs) -> Result<()> {
    ensure!(args.low_b.is_none(), "--low-b applies to setting B only");
    let model = args.model.name();
    let sel = select(args, model)?;
    let phase2_path = args
        .phase2_configs
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("results/phase2/{model}/configs.jsonl")));
    struct Item {
        base: PathBuf,
        hi: PathBuf,
        stamp: PathBuf,
        meta: PathBuf,
        staging: PathBuf,
        id: String,
    }
    let mut items = Vec::new();
    for cfg in &sel.configs {
        let base_id = artifact_name(&cfg.id, args.block, sel.packing)?;
        let base = sel.out.join(format!("{base_id}.lsx"));
        ensure!(
            lsx::is_verified(&base).with_context(|| format!("base {base:?} (build it first)"))?,
            "{base:?}: the base has no verification stamp; run lsr lsx verify --decode"
        );
        let id = format!("{base_id}.clipA-f{}", sel.rule.p);
        let hi = sel.out.join(format!("{id}.hi"));
        let meta = rinv::meta_path(&hi);
        let staging = sel.out.join(format!(".{id}.staging"));
        let stamp = stamp_path(&hi);
        require_absent(&staging, "sidecar staging path already exists:")?;
        for p in [&hi, &meta, &stamp] {
            require_absent(p, "refusing to replace existing sidecar file")?;
        }
        items.push(Item {
            base,
            hi,
            stamp,
            meta,
            staging,
            id,
        });
    }
    let only: HashSet<&str> = args.only.iter().map(String::as_str).collect();
    let records = load_records(&phase2_path, &only)?;
    let provenance = provenance(args)?;
    eprintln!("[clip] loading {}", args.index.display());
    let grid = GridIndex::from_inverted(rinv::load(&args.index)?)?;
    eprintln!("[clip] refitting {} config(s)", sel.configs.len());
    let fits = fit_selected(&grid, &sel.configs)?;
    for (cfg, cbs) in sel.configs.iter().zip(&fits) {
        records[&cfg.id].check_fit(cfg, cbs)?;
    }
    for ((cfg, cbs), item) in sel.configs.iter().zip(&fits).zip(&items) {
        let base = LsxIndex::open_verified(&item.base)?;
        let stage = Staging::new(&item.staging)?;
        let staged = stage.path(&item.hi);
        let (_, bytes, stats) = build_a(&grid, cbs, &base, sel.rule, FileSink::create(&staged)?)?;
        ensure!(
            fs::metadata(&staged)?.len() == bytes.file_len(),
            "{}: sidecar length differs from its components",
            item.id
        );
        // The gate runs on the staged file; its stamp is staged with it and published atomically.
        let gate = verify_gate(&base, &staged, Some(sel.rule))
            .with_context(|| format!("{}: verification gate (nothing was published)", item.id))?;
        let meta = serde_json::json!({
            "artifact_id": item.id,
            "setting": "A",
            "base": {"path": item.base, "identity": base.identity(), "config": cfg.id, "fit_fingerprint": cbs.fingerprint()},
            "block": args.block,
            "packing": sel.packing,
            "rule": sel.rule,
            "provenance": provenance,
            "clip": stats,
            "verification": gate.report,
            "peak_rss_bytes": common::peak_rss_bytes(),
        });
        write_json(&stage.path(&item.meta), &meta)?;
        stage.publish_paths(&[item.hi.as_path(), item.stamp.as_path(), item.meta.as_path()])?;
        HiIndex::open_verified(&item.hi, &base)
            .with_context(|| format!("{}: published sidecar fails exact-search open", item.id))?;
        eprintln!(
            "[clip] {}: {} clipped / {} degenerate of {} eligible lists, {} high postings ({:.3} bits/posting, {} bytes); verified and stamped",
            item.id,
            stats.clipped,
            stats.degenerate,
            stats.eligible_lists,
            stats.high_postings,
            stats.sidecar_bits_per_posting,
            stats.sidecar_bytes
        );
    }
    Ok(())
}

fn build_setting_b(args: &BuildArgs) -> Result<()> {
    let model = args.model.name();
    let sel = select(args, model)?;
    let mut low_ids = Vec::new();
    for cfg in &sel.configs {
        if let Some(b) = args.low_b {
            ensure!(
                cfg.b == b,
                "{}: --low-b {b} but the config has b = {}",
                cfg.id,
                cfg.b
            );
        }
        let family = check_b_config(cfg)?;
        low_ids.push(format!("clipB-{family}-b{}-f{}", cfg.b, sel.rule.p));
    }
    struct Item {
        lsx: PathBuf,
        lsx_stamp: PathBuf,
        vocab: PathBuf,
        meta: PathBuf,
        hi: PathBuf,
        hi_stamp: PathBuf,
        hi_meta: PathBuf,
        staging: PathBuf,
        id: String,
    }
    let mut items = Vec::new();
    for low_id in &low_ids {
        let id = artifact_name(low_id, args.block, sel.packing)?;
        let lsx = sel.out.join(format!("{id}.lsx"));
        let hi = sel.out.join(format!("{id}.hi"));
        let item = Item {
            vocab: rinv::vocab_path(&lsx),
            meta: rinv::meta_path(&lsx),
            lsx_stamp: stamp_path(&lsx),
            hi_meta: rinv::meta_path(&hi),
            hi_stamp: stamp_path(&hi),
            staging: sel.out.join(format!(".{id}.staging")),
            lsx,
            hi,
            id,
        };
        require_absent(&item.staging, "artifact staging path already exists:")?;
        for p in [
            &item.lsx,
            &item.lsx_stamp,
            &item.vocab,
            &item.meta,
            &item.hi,
            &item.hi_stamp,
            &item.hi_meta,
        ] {
            require_absent(p, "refusing to replace existing artifact")?;
        }
        items.push(item);
    }
    let source_vocab = rinv::vocab_path(&args.index);
    let vocab_bytes = fs::metadata(&source_vocab)
        .with_context(|| format!("stat {source_vocab:?}"))?
        .len();
    let provenance = provenance(args)?;
    eprintln!("[clip] loading {}", args.index.display());
    let mut grid = GridIndex::from_inverted(rinv::load(&args.index)?)?;
    let docids = space::docid_space(&grid, args.block as usize);
    eprintln!("[clip] clipping the grid in place (p = {})", sel.rule.p);
    let high = clip_grid_in_place(&mut grid, sel.rule)?;
    grid.validate().context("capped grid")?;
    eprintln!(
        "[clip] {} clipped / {} degenerate of {} eligible lists; {} high postings",
        high.stats.clipped,
        high.stats.degenerate,
        high.stats.eligible_lists,
        high.stats.high_postings
    );
    let maxima = BlockMaxLevels::build(&grid, args.block as usize);
    eprintln!("[clip] refitting {} low config(s)", sel.configs.len());
    let fits = fit_selected(&grid, &sel.configs)?;
    fs::create_dir_all(&sel.out)?;
    for ((cfg, cbs), item) in sel.configs.iter().zip(fits).zip(&items) {
        let opts = Materialize::for_config(cfg, args.block, vocab_bytes)?;
        let report = opts.space(&grid, &cbs, &docids, &maxima)?;
        let stage = Staging::new(&item.staging)?;
        let staged_lsx = stage.path(&item.lsx);
        let (_, bytes, identity) =
            opts.write_identified(&grid, &cbs, sel.packing, FileSink::create(&staged_lsx)?)?;
        ensure!(
            fs::metadata(&staged_lsx)?.len() == bytes.file_len(),
            "{}: file length differs from components",
            item.id
        );
        check_space(bytes, &report, sel.packing)?;
        let copied = fs::copy(&source_vocab, stage.path(&item.vocab))?;
        ensure!(
            copied == bytes.vocab,
            "{}: vocab size changed during build",
            item.id
        );
        let staged_hi = stage.path(&item.hi);
        let base_ref = BaseRef {
            layout: opts.layout(&grid, sel.packing),
            identity,
        };
        let (_, hi_bytes, stats) = write_b_sidecar(
            &grid,
            &cbs,
            base_ref,
            &high,
            BOptions {
                rule: sel.rule,
                b_high: 8,
                low_bits: cfg.b,
            },
            FileSink::create(&staged_hi)?,
        )?;
        ensure!(
            fs::metadata(&staged_hi)?.len() == hi_bytes.file_len(),
            "{}: sidecar length differs from its components",
            item.id
        );
        // Gate on the staged pair: full decode and stamp of the base, then the sidecar's decode,
        // pricing oracle and setting B invariants, stamped against exactly that staged base file.
        // Nothing is published unless both pass.
        let staged_base = lsx::verify(&staged_lsx)
            .with_context(|| format!("{}: base decode (nothing was published)", item.id))?;
        ensure!(
            staged_base.identity() == identity,
            "{}: the staged base differs from the identity the sidecar was built against",
            item.id
        );
        let gate = verify_gate(&staged_base, &staged_hi, Some(sel.rule))
            .with_context(|| format!("{}: verification gate (nothing was published)", item.id))?;
        let meta = serde_json::json!({
            "artifact_id": item.id,
            "setting": "B",
            "config": cfg,
            "fit_fingerprint": cbs.fingerprint(),
            "block": args.block,
            "packing": sel.packing,
            "rule": sel.rule,
            "provenance": provenance,
            "space_report": report,
            "written": {"packing": sel.packing, "measured": bytes},
            "sidecar": item.hi.file_name(),
            "clip": stats,
            "verification": gate.report,
            "peak_rss_bytes": common::peak_rss_bytes(),
        });
        write_json(&stage.path(&item.meta), &meta)?;
        let hi_meta = serde_json::json!({
            "artifact_id": item.id,
            "setting": "B",
            "base": {"path": item.lsx, "identity": identity},
            "rule": sel.rule,
            "provenance": provenance,
            "clip": stats,
            "verification": gate.report,
        });
        write_json(&stage.path(&item.hi_meta), &hi_meta)?;
        drop(staged_base);
        stage.publish_paths(&[
            item.vocab.as_path(),
            item.meta.as_path(),
            item.lsx.as_path(),
            item.lsx_stamp.as_path(),
            item.hi.as_path(),
            item.hi_stamp.as_path(),
            item.hi_meta.as_path(),
        ])?;
        let published = LsxIndex::open_verified(&item.lsx)?;
        HiIndex::open_verified(&item.hi, &published)
            .with_context(|| format!("{}: published pair fails exact-search open", item.id))?;
        eprintln!(
            "[clip] {}: base {} bytes + sidecar {} bytes ({:.3} bits/posting); overshoot {:.4}; verified and stamped",
            item.id,
            bytes.total,
            stats.sidecar_bytes,
            stats.sidecar_bits_per_posting,
            stats.overshoot_share_of_clipped_lists.unwrap_or(0.0)
        );
    }
    Ok(())
}

/// What the gate established about one sidecar.
struct GateReport {
    report: serde_json::Value,
}

/// The verification gate of one (base, sidecar) pair, run on the staged files before anything is
/// published: structure, full block decode, the independent pricing oracle, the setting A
/// re-derivation ([`check_a`], mandatory for stamping) or the setting B invariants (implied-codebook
/// validity and the priming invariant, both inside the decode), and finally the exact-search stamp,
/// bound to `base`'s file. `rule` is the expected clip rule (builds) or `None` to take the one the
/// sidecar declares (standalone verification).
fn verify_gate(base: &LsxIndex, hi_path: &Path, rule: Option<ClipRule>) -> Result<GateReport> {
    #[cfg(test)]
    ensure!(
        !tests::FAIL_GATE.with(std::cell::Cell::get),
        "injected gate failure"
    );
    let layout = base.layout();
    let check_cell: RefCell<Option<quantize::clip::CheckA>> = RefCell::new(None);
    let rederive = |b: &LsxIndex, idx: &HiIndex| -> Result<()> {
        let rule = rule.unwrap_or(ClipRule {
            p: idx.clip_p(),
            l_min: idx.l_min(),
        });
        *check_cell.borrow_mut() = Some(check_a(b, idx, rule)?);
        Ok(())
    };
    let (hi, ()) = hi_verify_with(
        hi_path,
        base,
        Some(&rederive),
        |idx| {
            if let Some(rule) = rule {
                ensure!(
                    idx.clip_p() == rule.p && idx.l_min() == rule.l_min,
                    "sidecar rule (p = {}, L_min = {}) differs from the requested one",
                    idx.clip_p(),
                    idx.l_min()
                );
            }
            let pricer = Rc::new(RefCell::new(HiPricer::new(
                layout.block,
                layout.packing,
                idx.b_high(),
            )));
            let sink = Rc::clone(&pricer);
            let mut prev = None;
            Ok((
                move |b: DecodedBlock<'_>| {
                    if b.start == 0 {
                        prev = None;
                    }
                    let max = b.codes.iter().copied().max().unwrap_or(0);
                    sink.borrow_mut().add_block(prev, b.docids, max);
                    prev = b.docids.last().copied();
                    Ok(())
                },
                pricer,
            ))
        },
        |idx, pricer| {
            let priced = pricer
                .borrow()
                .clone()
                .finish(layout.num_terms, idx.num_clipped());
            ensure!(
                priced == idx.component_bytes(),
                "sidecar bytes differ from the pricing oracle:\nfile:   {:?}\noracle: {priced:?}",
                idx.component_bytes()
            );
            Ok(())
        },
    )?;
    let bits = 8.0 * hi.component_bytes().file_len() as f64 / base.num_postings().max(1) as f64;
    let check = *check_cell.borrow();
    ensure!(
        (hi.mode() == ClipMode::A) == check.is_some(),
        "setting A re-derivation must run exactly for setting A sidecars"
    );
    Ok(GateReport {
        report: serde_json::json!({
            "mode": hi.mode(),
            "clipped_terms": hi.num_clipped(),
            "components": hi.component_bytes(),
            "sidecar_bits_per_posting": bits,
            "pricing_oracle": "equal",
            "setting_a_check": check,
            "setting_b_priming_invariant": (hi.mode() == ClipMode::B).then_some("checked"),
            "stamp_bound_to_base": base.identity(),
        }),
    })
}

/// `lsr lsx verify --lsx BASE --hi HI [--decode]`: the [`verify_gate`] on published files. The
/// base must carry its own verification stamp (with `decode`, it is decoded and stamped first), so
/// a stamped sidecar never sits next to an unsearchable base.
pub fn verify_hi(lsx_path: &Path, hi_path: &Path, decode_base: bool) -> Result<()> {
    let base = if decode_base {
        lsx::verify(lsx_path)?
    } else {
        LsxIndex::open_verified(lsx_path).with_context(|| {
            format!("base {lsx_path:?}: verify it first (lsr lsx verify --decode, or add --decode)")
        })?
    };
    let gate = verify_gate(&base, hi_path, None)?;
    let mut report = gate.report;
    report["hi"] = serde_json::json!(hi_path);
    report["base"] = serde_json::json!(lsx_path);
    println!("{}", serde_json::to_string_pretty(&report)?);
    eprintln!("[lsx] sidecar decoded, priced and stamped");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsx::{LsxCmd, Model, run};
    use common::tmp::TempDir;
    use index::{ForwardCsr, invert};

    thread_local! {
        /// Test seam: make [`verify_gate`] fail, to check that nothing is published.
        pub(super) static FAIL_GATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Every file under `dir` (recursively), sorted.
    fn listing(dir: &Path) -> Vec<String> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    stack.push(p.clone());
                }
                out.push(p.strip_prefix(dir).unwrap().display().to_string());
            }
        }
        out.sort();
        out
    }

    /// A heavy-tailed toy index (so the 4-bit top code is rare and clipping is not degenerate).
    fn toy_rinv(dir: &Path) -> PathBuf {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let terms = 6u32;
        let mut rows: Vec<Vec<(u32, f32)>> = Vec::new();
        for _ in 0..9000 {
            let mut row = Vec::new();
            for t in 0..terms {
                if next() % 3 != 0 {
                    let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
                    let e = -(1.0 - u).ln();
                    row.push((t, (0.02 + e * e * 0.6 * f64::from(1 + t % 3)) as f32));
                }
            }
            rows.push(row);
        }
        let path = dir.join("toy.f32.rinv");
        index::rinv::save(&invert(&ForwardCsr::from_docs(&rows, terms)), &path).unwrap();
        fs::write(rinv::vocab_path(&path), b"vocabulary bytes").unwrap();
        path
    }

    fn args(
        index: &Path,
        only: &str,
        records: Option<&Path>,
        out: &Path,
        clip: Option<ClipArg>,
        low_b: Option<u32>,
    ) -> BuildArgs {
        BuildArgs {
            index: index.to_path_buf(),
            model: Model::Bm25,
            configs: Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../scripts/phase2_configs.json"),
            only: vec![only.to_string()],
            phase2_configs: records.map(Path::to_path_buf),
            block: 128,
            packing: OutputPacking::Fx,
            out: Some(out.to_path_buf()),
            clip,
            low_b,
            clip_p: 64,
        }
    }

    #[test]
    fn clip_builds_end_to_end_and_refuse_unsafe_requests() {
        let dir = TempDir::new("cli-clip");
        let rinv_path = toy_rinv(dir.path());
        let id = "kmeans-pt-p2-b4";
        // Phase 2 style records for the toy index, so the base build and setting A can check them.
        let grid = GridIndex::from_inverted(rinv::load(&rinv_path).unwrap()).unwrap();
        let cfg = load_configs(&args(&rinv_path, id, None, dir.path(), None, None).configs)
            .unwrap()
            .into_iter()
            .find(|c| c.id == id)
            .unwrap();
        let cbs = fit_selected(&grid, std::slice::from_ref(&cfg))
            .unwrap()
            .pop()
            .unwrap();
        let vocab_bytes = fs::metadata(rinv::vocab_path(&rinv_path)).unwrap().len();
        let opts = Materialize::for_config(&cfg, 128, vocab_bytes).unwrap();
        let report = opts
            .space(
                &grid,
                &cbs,
                &space::docid_space(&grid, 128),
                &BlockMaxLevels::build(&grid, 128),
            )
            .unwrap();
        assert!(
            !cbs.local.is_empty(),
            "the toy index has locally coded lists"
        );
        let records = dir.path().join("records.jsonl");
        fs::write(
            &records,
            format!(
                "{}\n",
                serde_json::json!({
                    "id": id,
                    "config": cfg,
                    "fit": {"fingerprint": cbs.fingerprint()},
                    "space": {"block": 128, "bytes": report.bytes},
                })
            ),
        )
        .unwrap();
        let out = dir.path().join("out");

        // Base, then setting A.
        run(LsxCmd::Build(args(
            &rinv_path,
            id,
            Some(&records),
            &out,
            None,
            None,
        )))
        .unwrap();
        let base = out.join(format!("{id}.B128.fx.lsx"));
        let try_a = || {
            run(LsxCmd::Build(args(
                &rinv_path,
                id,
                Some(&records),
                &out,
                Some(ClipArg::A),
                None,
            )))
        };
        let err = format!("{:#}", try_a().unwrap_err());
        assert!(
            err.contains("no verification stamp"),
            "unverified base refused: {err}"
        );
        lsx::verify(&base).unwrap();
        // A failing gate leaves nothing published (and no staging directory behind).
        let before = listing(&out);
        FAIL_GATE.with(|f| f.set(true));
        let err = format!("{:#}", try_a().unwrap_err());
        FAIL_GATE.with(|f| f.set(false));
        assert!(err.contains("nothing was published"), "{err}");
        assert_eq!(listing(&out), before, "a failed gate publishes nothing");
        try_a().unwrap();
        let hi_path = out.join(format!("{id}.B128.fx.clipA-f64.hi"));
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(rinv::meta_path(&hi_path)).unwrap()).unwrap();
        let clip = &meta["clip"];
        assert_eq!(meta["setting"], "A");
        assert!(
            clip["clipped"].as_u64().unwrap() > 0 && clip["high_postings"].as_u64().unwrap() > 0
        );
        for key in [
            "eligible_lists",
            "degenerate",
            "sidecar_bytes",
            "sidecar_bits_per_posting",
            "ub_ratio_median",
            "ub_ratio_mean",
            "high_share_of_base",
        ] {
            assert!(clip.get(key).is_some(), "missing clip stat {key}");
        }
        assert!(
            stamp_path(&hi_path).exists(),
            "the stamp is published with the sidecar"
        );
        assert!(
            meta["verification"]["setting_a_check"]["clipped"]
                .as_u64()
                .unwrap()
                > 0
        );
        let b = LsxIndex::open_verified(&base).unwrap();
        index::lsx::HiIndex::open_verified(&hi_path, &b).unwrap();
        verify_hi(&base, &hi_path, false).unwrap();
        // Existing artifacts are never replaced; count-only and a --low-b with setting A are refused.
        assert!(try_a().is_err());
        let mut bad = args(&rinv_path, id, Some(&records), &out, Some(ClipArg::A), None);
        bad.packing = OutputPacking::CountOnly;
        assert!(run(LsxCmd::Build(bad)).is_err());
        let bad = args(
            &rinv_path,
            id,
            Some(&records),
            &out,
            Some(ClipArg::A),
            Some(4),
        );
        assert!(run(LsxCmd::Build(bad)).is_err());

        // Setting B: low base plus residual sidecar, both verified at the end of the build.
        let low = "kmeans-pt-p2-b3";
        let out_b = dir.path().join("out-b");
        let wrong = args(&rinv_path, low, None, &out_b, Some(ClipArg::B), Some(4));
        assert!(
            run(LsxCmd::Build(wrong)).is_err(),
            "--low-b must match the config"
        );
        let build_b = || {
            run(LsxCmd::Build(args(
                &rinv_path,
                low,
                None,
                &out_b,
                Some(ClipArg::B),
                Some(3),
            )))
        };
        FAIL_GATE.with(|f| f.set(true));
        let err = format!("{:#}", build_b().unwrap_err());
        FAIL_GATE.with(|f| f.set(false));
        assert!(err.contains("nothing was published"), "{err}");
        assert!(
            listing(&out_b).is_empty(),
            "a failed gate publishes nothing: {:?}",
            listing(&out_b)
        );
        build_b().unwrap();
        let stem = "clipB-kmeans-pt-p2-b3-f64.B128.fx";
        let low_path = out_b.join(format!("{stem}.lsx"));
        let hi_b = out_b.join(format!("{stem}.hi"));
        let lb = LsxIndex::open_verified(&low_path).unwrap();
        let hb = index::lsx::HiIndex::open_verified(&hi_b, &lb).unwrap();
        assert_eq!(hb.mode(), ClipMode::B);
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(rinv::meta_path(&low_path)).unwrap()).unwrap();
        assert_eq!(meta["clip"]["low_bits"], 3);
        assert_eq!(meta["clip"]["high_bits"], 8);
        assert!(meta["clip"]["overshoot_share_of_clipped_lists"].is_number());
        assert!(meta["space_report"].is_object());
        assert!(rinv::vocab_path(&low_path).exists() && rinv::meta_path(&hi_b).exists());
        assert!(stamp_path(&low_path).exists() && stamp_path(&hi_b).exists());
        assert_eq!(
            meta["verification"]["setting_b_priming_invariant"],
            "checked"
        );

        // `verify --hi` never leaves a stamped sidecar next to an unsearchable base: an unstamped
        // base is refused, or (with --decode) decoded and stamped first.
        fs::remove_file(stamp_path(&low_path)).unwrap();
        let err = format!("{:#}", verify_hi(&low_path, &hi_b, false).unwrap_err());
        assert!(err.contains("verify it first"), "{err}");
        verify_hi(&low_path, &hi_b, true).unwrap();
        let lb = LsxIndex::open_verified(&low_path).unwrap();
        index::lsx::HiIndex::open_verified(&hi_b, &lb).unwrap();
    }

    #[test]
    fn setting_b_accepts_only_the_protocol_configs() {
        let all = load_configs(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/phase2_configs.json"),
        )
        .unwrap();
        let get = |id: &str| all.iter().find(|c| c.id == id).unwrap().clone();
        for (id, family) in [
            ("lin-pt-b3", "lin-pt"),
            ("lin-pt-b4", "lin-pt"),
            ("kmeans-pt-p2-b3", "kmeans-pt-p2"),
            ("kmeans-pt-p2-b4", "kmeans-pt-p2"),
        ] {
            assert_eq!(check_b_config(&get(id)).unwrap(), family, "{id}");
        }
        let refused = |c: &QuantConfig, why: &str| {
            let err = check_b_config(c).unwrap_err().to_string();
            assert!(err.contains(why), "{}: {err}", c.id);
        };
        for id in [
            "lin-pt-b5",
            "kmeans-pt-p2-b5",
            "kmeans-pt-p2-b6",
            "kmeans-pt-p2-b8",
        ] {
            refused(&get(id), "b_low in {3, 4}");
        }
        for id in ["kmeans-pt-p1-b4", "kmeans-pt-p0-b4", "quantile-pt-b4"] {
            refused(&get(id), "lin-pt and kmeans-pt-p2");
        }
        refused(&get("lin-raw-b4"), "per-term");
        refused(&get("kmeans-p2-b4"), "per-term");
        // The hybrid rule is fixed: an overridden eligibility threshold is outside the protocol.
        for min_df in [1, 100, 256 * 16 - 1, 256 * 16 + 1, 65536] {
            let mut c = get("kmeans-pt-p2-b4");
            c.pt_min_df = Some(min_df);
            refused(&c, "pt_min_df = 256");
        }
        let mut same = get("kmeans-pt-p2-b4");
        same.pt_min_df = Some(256 * 16);
        assert!(
            check_b_config(&same).is_ok(),
            "the explicit default is the default"
        );
        // A config renamed to another family's id is refused.
        let mut odd = get("kmeans-pt-p2-b4");
        odd.id = "kmeans-pt-p2-b3".into();
        refused(&odd, "expected the id");
    }

    #[test]
    fn artifact_names_reuse_the_id_validation() {
        assert_eq!(
            artifact_name("kmeans-pt-p2-b4", 128, Packing::Fixed).unwrap(),
            "kmeans-pt-p2-b4.B128.fx"
        );
        for bad in ["", ".", "..", "a/b", "x y", "../escape"] {
            assert!(artifact_name(bad, 128, Packing::Fixed).is_err(), "{bad:?}");
        }
    }
}
