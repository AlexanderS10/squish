//! `lsr prune verify` (spec §4.2): an independent check of a Phase 4 pruned artifact.
//!
//! Deliberately shares **no** selection code with `crates/prune`: the per-term factor `f_t`,
//! the posting hash, the key order and the `pt_counts.tsv` parser are re-implemented here.
//! From the raw `.rinv` (memory-mapped) it rebuilds the keep set `{key > K*}` directly as a
//! `GridIndex`, checks the budget (exact `R`, or the minimal cost prefix against the verified
//! `pq-a1` artifact it names), that `K*` is a real removed posting and nesting against a
//! verified larger artifact, obtains the codebooks (refit for `pq`, the Phase 2-checked
//! unpruned fit for `pf`/`qp`), re-materializes the expected file and compares it **byte for
//! byte** with the artifact, and then runs the Phase 3 decode pass (`lsx::verify_with` +
//! `Materialize::round_trip_check` + `check_space`). Only if everything holds are the Phase 3
//! stamp and `<lsx>.prune-verified.json` written.

use crate::lsx::{fit_selected, load_records};
use crate::prune_meta::{
    BudgetRecord, KeyRecord, Manifest, PT_HEADER_KEYS, PruneRecord, VERIFIER, config_digest,
    parse_hex64, read_verified,
};
use crate::sha256::{Sha256, sha256_hex};
use anyhow::{Context, Result, bail, ensure};
use index::lsx::{self, FileSink, LsxIndex, Packing};
use index::rinv::{self, RinvReader};
use index::{GridIndex, term_groups};
use quantize::TermCounts;
use quantize::error::error_stats_with_max;
use quantize::materialize::{Materialize, check_space, components};
use quantize::space::{self, BlockMaxLevels};
use quantize::{QuantConfig, TermCodebooks, load_configs};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

// ---------------------------------------------------------------- independent arithmetic

/// splitmix64, written out independently of `prune::hash`.
pub(crate) fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(crate) fn key_hash(seed: u64, t: u32, d: u32) -> u64 {
    mix64(seed ^ ((u64::from(t) << 32) | u64::from(d)))
}

/// Total order on `(π, h, t, d)`. Priorities are checked finite and non-negative before any
/// comparison, so `total_cmp` agrees with the numeric order.
pub(crate) fn key_cmp(a: (f64, u64, u32, u32), b: (f64, u64, u32, u32)) -> Ordering {
    a.0.total_cmp(&b.0)
        .then(a.1.cmp(&b.1))
        .then(a.2.cmp(&b.2))
        .then(a.3.cmp(&b.3))
}

/// The `pt_counts.tsv` content needed here, parsed independently.
pub(crate) struct VerifyPt {
    pub n: u64,
    pub header: BTreeMap<String, String>,
    /// Dense `n_t` per term.
    pub counts: Vec<u32>,
    /// Dense query-weight sums (only when the file carries them).
    pub qsum: Option<Vec<f64>>,
}

fn canonical_u64(s: &str, what: &str) -> Result<u64> {
    ensure!(
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0')),
        "pt_counts: {what} {s:?} is not a canonical decimal"
    );
    Ok(s.parse()?)
}

/// Strict grammar: `# key=value` header lines (known keys, once each), then rows
/// `term \t n_t [\t 16 lowercase hex digits]` with canonical decimals.
pub(crate) fn parse_pt(text: &str, num_terms: u32) -> Result<VerifyPt> {
    let mut header = BTreeMap::new();
    let mut counts = vec![0u32; num_terms as usize];
    let mut qsum: Option<Vec<f64>> = None;
    let mut has_q: Option<bool> = None;
    let mut last: Option<u32> = None;
    let mut rows_started = false;
    for (i, line) in text.lines().enumerate() {
        if line.starts_with('#') {
            ensure!(!rows_started, "pt_counts line {}: header after rows", i + 1);
            let (k, v) = line
                .strip_prefix("# ")
                .and_then(|r| r.split_once('='))
                .with_context(|| format!("pt_counts line {}: bad header", i + 1))?;
            ensure!(
                PT_HEADER_KEYS.contains(&k),
                "pt_counts: unknown header key {k:?}"
            );
            ensure!(
                !v.is_empty() && header.insert(k.to_owned(), v.to_owned()).is_none(),
                "pt_counts: empty or duplicate header key {k:?}"
            );
            continue;
        }
        rows_started = true;
        let fields: Vec<&str> = line.split('\t').collect();
        ensure!(
            fields.len() == 2 || fields.len() == 3,
            "pt_counts line {}: expected 2 or 3 fields",
            i + 1
        );
        let t = u32::try_from(canonical_u64(fields[0], "term id")?)?;
        let n = u32::try_from(canonical_u64(fields[1], "n_t")?)?;
        ensure!(t < num_terms, "pt_counts: term {t} >= V {num_terms}");
        ensure!(
            last.is_none_or(|p| p < t),
            "pt_counts: terms not strictly ascending at {t}"
        );
        ensure!(n >= 1, "pt_counts: n_t = 0 row for term {t}");
        last = Some(t);
        counts[t as usize] = n;
        ensure!(
            *has_q.get_or_insert(fields.len() == 3) == (fields.len() == 3),
            "pt_counts: qsum column present on some rows only"
        );
        if fields.len() == 3 {
            let q = f64::from_bits(parse_hex64(fields[2])?);
            ensure!(q.is_finite() && q > 0.0, "pt_counts: bad qsum for term {t}");
            qsum.get_or_insert_with(|| vec![0.0; num_terms as usize])[t as usize] = q;
        }
    }
    let n = canonical_u64(header.get("N").context("pt_counts: missing header N")?, "N")?;
    ensure!(
        counts.iter().all(|&c| u64::from(c) <= n),
        "pt_counts: n_t > N"
    );
    ensure!(n < (1 << 52), "pt_counts: N too large for exact f64");
    Ok(VerifyPt {
        n,
        header,
        counts,
        qsum,
    })
}

/// `f_t` per spec §1.2, written independently of `prune::arm`.
pub(crate) fn factors(arm: &str, pt: &VerifyPt, df: &[u64], total: u64) -> Result<Vec<f64>> {
    ensure!(total < (1 << 52), "P too large for exact f64");
    let big = (pt.n + 1) as f64;
    let qmean = match arm {
        "qw" => {
            let q = pt.qsum.as_ref().context("arm qw needs qsum in pt_counts")?;
            let s: f64 = q.iter().sum();
            let c: u64 = pt.counts.iter().map(|&c| u64::from(c)).sum();
            ensure!(c > 0, "qw: no counts");
            Some(s / c as f64)
        }
        _ => None,
    };
    df.iter()
        .enumerate()
        .map(|(t, &df_t)| {
            let n = u64::from(pt.counts[t]);
            let small = (n + 1) as f64;
            Ok(match arm {
                "a0" | "a0c" => 1.0,
                "a1" => big / small,
                "a0p5" => (big / small).sqrt(),
                "am1" => small / big,
                "df" => {
                    if df_t == 0 {
                        1.0
                    } else {
                        total as f64 / df_t as f64
                    }
                }
                "qw" => {
                    if n == 0 {
                        qmean.unwrap()
                    } else {
                        pt.qsum.as_ref().unwrap()[t] / n as f64
                    }
                }
                other => bail!("unknown arm {other:?}"),
            })
        })
        .collect()
}

// ---------------------------------------------------------------- keep-set reconstruction

/// How a posting compares with `K*`; `Greater` means retained. `None` keeps everything.
struct KeepRule<'a> {
    f: &'a [f64],
    seed: u64,
    k_star: Option<(f64, u64, u32, u32)>,
    value: &'a (dyn Fn(u32, f32) -> f32 + Sync),
}

impl KeepRule<'_> {
    fn cmp(&self, t: u32, d: u32, w: f32) -> Result<Ordering> {
        let Some(ks) = self.k_star else {
            return Ok(Ordering::Greater);
        };
        let pi = f64::from((self.value)(t, w)) * self.f[t as usize];
        ensure!(
            pi.is_finite() && pi >= 0.0,
            "term {t} doc {d}: priority {pi} is not finite and non-negative"
        );
        Ok(key_cmp((pi, key_hash(self.seed, t, d), t, d), ks))
    }
}

/// Pass A over a group: validates the source postings, counts retained postings per term and
/// reports whether `K*` is one of the source postings.
fn scan_group(
    reader: &RinvReader,
    rule: &KeepRule<'_>,
    terms: Range<usize>,
) -> Result<(Vec<u64>, bool)> {
    let num_docs = reader.num_docs();
    let mut retained = Vec::with_capacity(terms.len());
    let mut found = false;
    for t in terms {
        let t = t as u32;
        let mut n = 0u64;
        let mut prev: Option<u32> = None;
        for (d, w) in reader.list(t) {
            ensure!(
                d < num_docs && prev.is_none_or(|p| p < d),
                "source term {t}: docids out of range or not ascending"
            );
            ensure!(
                w.is_finite() && w > 0.0,
                "source term {t}: weight {w} is not finite and positive"
            );
            prev = Some(d);
            match rule.cmp(t, d, w)? {
                Ordering::Greater => n += 1,
                Ordering::Equal => found = true,
                Ordering::Less => {}
            }
        }
        retained.push(n);
    }
    Ok((retained, found))
}

/// Rebuilds the pruned index `{key > K*}` from the memory-mapped source directly as a
/// `GridIndex` (docids `4R` + levels `2R` bytes; no f32 weight copy), with the same per-term
/// value tables as `GridIndex::from_inverted`.
pub(crate) fn rebuild_grid(
    reader: &RinvReader,
    f: &[f64],
    seed: u64,
    k_star: Option<(f64, u64, u32, u32)>,
    value: &(dyn Fn(u32, f32) -> f32 + Sync),
) -> Result<(GridIndex, bool)> {
    let rule = KeepRule {
        f,
        seed,
        k_star,
        value,
    };
    let offsets = reader.offsets();
    let groups = term_groups(offsets, 1 << 20, 1 << 16);
    let scans: Vec<(Vec<u64>, bool)> = groups
        .par_iter()
        .map(|g| scan_group(reader, &rule, g.clone()))
        .collect::<Result<_>>()?;
    let found = scans.iter().any(|s| s.1);
    let mut new_offsets = Vec::with_capacity(offsets.len());
    new_offsets.push(0u64);
    for (retained, _) in &scans {
        for &n in retained {
            new_offsets.push(new_offsets.last().unwrap() + n);
        }
    }
    drop(scans);
    let np = *new_offsets.last().unwrap() as usize;
    let mut docids = vec![0u32; np];
    let mut levels = vec![0u16; np];
    let mut parts = Vec::with_capacity(groups.len());
    let (mut drest, mut lrest) = (&mut docids[..], &mut levels[..]);
    for g in &groups {
        let len = (new_offsets[g.end] - new_offsets[g.start]) as usize;
        let (d0, d1) = drest.split_at_mut(len);
        let (l0, l1) = lrest.split_at_mut(len);
        parts.push((d0, l0));
        drest = d1;
        lrest = l1;
    }
    // Pass B: fill disjoint output ranges per group, with per-term value tables.
    let tables: Vec<(Vec<f32>, Vec<u64>)> = groups
        .par_iter()
        .zip(parts)
        .map(|(g, (dout, lout))| {
            let (mut values, mut distinct) = (Vec::new(), Vec::with_capacity(g.len()));
            let (mut kept, mut table) = (Vec::new(), Vec::new());
            let mut i = 0;
            for t in g.clone() {
                let t = t as u32;
                kept.clear();
                for (d, w) in reader.list(t) {
                    if rule.cmp(t, d, w)? == Ordering::Greater {
                        dout[i + kept.len()] = d;
                        kept.push(w);
                    }
                }
                table.clear();
                table.extend_from_slice(&kept);
                table.sort_unstable_by(f32::total_cmp);
                table.dedup_by(|a, b| a.to_bits() == b.to_bits());
                ensure!(
                    table.len() <= 1 << 16,
                    "term {t}: too many distinct weights"
                );
                for (j, w) in kept.iter().enumerate() {
                    let level = table.binary_search_by(|x| x.total_cmp(w)).unwrap();
                    lout[i + j] = level as u16;
                }
                i += kept.len();
                values.extend_from_slice(&table);
                distinct.push(table.len() as u64);
            }
            ensure!(i == dout.len(), "pass B retained count differs from pass A");
            Ok((values, distinct))
        })
        .collect::<Result<_>>()?;
    let mut values = Vec::with_capacity(tables.iter().map(|t| t.0.len()).sum());
    let mut value_offsets = Vec::with_capacity(offsets.len());
    value_offsets.push(0u64);
    for (v, distinct) in tables {
        values.extend_from_slice(&v);
        for n in distinct {
            value_offsets.push(value_offsets.last().unwrap() + n);
        }
    }
    let grid = GridIndex {
        num_docs: reader.num_docs(),
        offsets: new_offsets,
        docids,
        levels,
        value_offsets,
        values,
    };
    grid.validate().context("rebuilt pruned grid is invalid")?;
    Ok((grid, found))
}

/// The pruned index as an `InvertedIndex` (tests compare pruned-f32 runs with exhaustive search).
#[cfg(test)]
pub(crate) fn rebuild_pruned(
    reader: &RinvReader,
    f: &[f64],
    seed: u64,
    k_star: Option<(f64, u64, u32, u32)>,
    value: &(dyn Fn(u32, f32) -> f32 + Sync),
) -> Result<(index::InvertedIndex, bool)> {
    let (grid, found) = rebuild_grid(reader, f, seed, k_star, value)?;
    let weights = (0..grid.num_terms())
        .flat_map(|t| {
            let values = grid.term_values(t);
            grid.list(t).1.iter().map(move |&l| values[l as usize])
        })
        .collect();
    let inv = index::InvertedIndex {
        num_docs: grid.num_docs,
        offsets: grid.offsets,
        docids: grid.docids,
        weights,
    };
    Ok((inv, found))
}

// ---------------------------------------------------------------- reported diagnostics

const DECILES: usize = 10;

fn decile(d: u32, num_docs: u32) -> usize {
    (u64::from(d) * DECILES as u64 / u64::from(num_docs)) as usize
}

/// Original df strata: < 1K, 1K..100K, 100K..1M, >= 1M.
fn df_stratum(df: u64) -> usize {
    match df {
        0..1_000 => 0,
        1_000..100_000 => 1,
        100_000..1_000_000 => 2,
        _ => 3,
    }
}

/// `(count, removed, per-decile (before, retained))` of the cutoff tie set.
type TieDiag = (u64, u64, [(u64, u64); DECILES]);

/// The diagnostics `meta.json` reports, recomputed from the source and the rebuilt grid
/// (chunk B round 2, Sol R2-04).
struct Diagnostics {
    gmax: f32,
    removed_raw_mass: f64,
    removed_cost_weighted_mass: f64,
    emptied_documents: u64,
    emptied_lists: u64,
    /// `(original, retained)` per df stratum.
    df_strata: [(u64, u64); 4],
    /// `(before, retained)` per pid decile.
    deciles: [(u64, u64); DECILES],
    /// `(count, removed, per-decile (before, retained))` of `{π = π(K*)}`.
    ties: Option<TieDiag>,
}

#[derive(Default)]
struct GroupDiag {
    gmax: f32,
    mass: Vec<f64>,
    deciles: [u64; DECILES],
    ties: TieDiag,
}

fn diagnostics(
    reader: &RinvReader,
    rule: &KeepRule<'_>,
    grid: &GridIndex,
    pt: &VerifyPt,
) -> Result<Diagnostics> {
    let num_docs = reader.num_docs();
    let words = (num_docs as usize).div_ceil(64);
    let present: Vec<AtomicU64> = (0..words).map(|_| AtomicU64::new(0)).collect();
    let tau = rule.k_star.map(|k| k.0.to_bits());
    let offsets = reader.offsets();
    let groups = term_groups(offsets, 1 << 20, 1 << 16);
    let parts: Vec<GroupDiag> = groups
        .par_iter()
        .map(|g| -> Result<GroupDiag> {
            let mut out = GroupDiag {
                mass: Vec::with_capacity(g.len()),
                ..Default::default()
            };
            for t in g.clone() {
                let t = t as u32;
                let mut mass = 0.0f64;
                for (d, w) in reader.list(t) {
                    out.gmax = out.gmax.max(w);
                    let dec = decile(d, num_docs);
                    out.deciles[dec] += 1;
                    present[d as usize / 64].fetch_or(1 << (d % 64), AtomicOrdering::Relaxed);
                    let kept = rule.cmp(t, d, w)? == Ordering::Greater;
                    if !kept {
                        mass += f64::from(w);
                    }
                    if let Some(bits) = tau {
                        let pi = f64::from((rule.value)(t, w)) * rule.f[t as usize];
                        if pi.to_bits() == bits {
                            out.ties.0 += 1;
                            out.ties.2[dec].0 += 1;
                            if kept {
                                out.ties.2[dec].1 += 1;
                            } else {
                                out.ties.1 += 1;
                            }
                        }
                    }
                }
                out.mass.push(mass);
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;

    let mut diag = Diagnostics {
        gmax: 0.0,
        removed_raw_mass: 0.0,
        removed_cost_weighted_mass: 0.0,
        emptied_documents: 0,
        emptied_lists: 0,
        df_strata: [(0, 0); 4],
        deciles: [(0, 0); DECILES],
        ties: tau.map(|_| (0, 0, [(0, 0); DECILES])),
    };
    let mut t = 0usize;
    for part in &parts {
        diag.gmax = diag.gmax.max(part.gmax);
        for (i, c) in part.deciles.iter().enumerate() {
            diag.deciles[i].0 += c;
        }
        if let Some(ties) = &mut diag.ties {
            ties.0 += part.ties.0;
            ties.1 += part.ties.1;
            for (acc, x) in ties.2.iter_mut().zip(&part.ties.2) {
                acc.0 += x.0;
                acc.1 += x.1;
            }
        }
        for &m in &part.mass {
            let original = offsets[t + 1] - offsets[t];
            let retained = grid.offsets[t + 1] - grid.offsets[t];
            let s = &mut diag.df_strata[df_stratum(original)];
            s.0 += original;
            s.1 += retained;
            diag.emptied_lists += u64::from(original > 0 && retained == 0);
            diag.removed_raw_mass += m;
            diag.removed_cost_weighted_mass += m * (f64::from(pt.counts[t]) + 1.0);
            t += 1;
        }
    }
    ensure!(t == offsets.len() - 1, "diagnostics missed terms");
    let kept: Vec<u64> = {
        let mut kept = vec![0u64; words];
        for &d in &grid.docids {
            kept[d as usize / 64] |= 1 << (d % 64);
            diag.deciles[decile(d, num_docs)].1 += 1;
        }
        kept
    };
    diag.emptied_documents = present
        .iter()
        .zip(&kept)
        .map(|(p, k)| u64::from((p.load(AtomicOrdering::Relaxed) & !k).count_ones()))
        .sum();
    Ok(diag)
}

/// `x` as `meta.json` holds it after a write and a read (serde_json's float parsing is not
/// guaranteed to round-trip, so both sides go through the same text path).
fn as_json<T: serde::Serialize>(x: &T) -> Result<serde_json::Value> {
    Ok(serde_json::from_str(&serde_json::to_string(x)?)?)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1e-300)
}

/// Every reported `meta.json` field the Phase 4 tables read, against the recomputed values.
#[allow(clippy::too_many_arguments)]
fn check_reported(
    meta: &serde_json::Value,
    rec: &PruneRecord,
    diag: &Diagnostics,
    cost_original: u128,
    cost: u128,
    f: &[f64],
    config: &QuantConfig,
    fit: serde_json::Value,
    written: serde_json::Value,
    space_report: serde_json::Value,
) -> Result<()> {
    let c = &meta["cumulative"];
    let n = |v: &serde_json::Value| v.as_u64();
    ensure!(
        meta["artifact_id"].as_str() == Some(rec.artifact_id.as_str()),
        "meta artifact_id differs from the record"
    );
    ensure!(
        meta["config"] == as_json(config)? && n(&meta["block"]) == Some(u64::from(rec.block)),
        "meta config or block differs"
    );
    ensure!(
        n(&c["removed"]) == Some(rec.total_postings - rec.retained)
            && c["cost_original"].as_str() == Some(cost_original.to_string().as_str())
            && c["removed_cost"].as_str() == Some((cost_original - cost).to_string().as_str()),
        "reported removed counts or costs differ"
    );
    let mass = |k: &str, want: f64| -> Result<()> {
        let got = c[k]
            .as_f64()
            .with_context(|| format!("meta lacks cumulative.{k}"))?;
        ensure!(close(got, want), "reported {k} {got} != recomputed {want}");
        Ok(())
    };
    mass("removed_raw_mass", diag.removed_raw_mass)?;
    mass(
        "removed_cost_weighted_mass",
        diag.removed_cost_weighted_mass,
    )?;
    ensure!(
        n(&c["emptied_documents"]) == Some(diag.emptied_documents)
            && n(&c["emptied_lists"]) == Some(diag.emptied_lists),
        "reported emptied documents or lists differ"
    );
    let strata = c["df_strata"].as_array().context("meta lacks df_strata")?;
    ensure!(
        strata.len() == 4
            && strata
                .iter()
                .zip(&diag.df_strata)
                .all(|(s, &(o, r))| n(&s["original"]) == Some(o) && n(&s["retained"]) == Some(r)),
        "reported df strata differ"
    );
    let deciles = c["docid_deciles"]
        .as_array()
        .context("meta lacks docid_deciles")?;
    ensure!(
        deciles.len() == DECILES
            && deciles
                .iter()
                .zip(&diag.deciles)
                .all(|(s, &(b, r))| n(&s["before"]) == Some(b) && n(&s["retained"]) == Some(r)),
        "reported pid deciles differ"
    );
    let tau_hex = rec.k_star.map(|k| format!("{:016x}", k.pi_bits.0));
    ensure!(
        c["tau_bits"].as_str().map(str::to_owned) == tau_hex,
        "reported tau differs"
    );
    let fbits: Vec<u8> = f.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
    ensure!(
        c["factors_sha256_le_bits"].as_str() == Some(sha256_hex(&fbits).as_str()),
        "reported factor hash differs from the verifier's factors"
    );
    let ties = &c["ties"];
    let ok = match &diag.ties {
        None => {
            ties["tau_bits"].is_null()
                && n(&ties["count"]) == Some(0)
                && n(&ties["removed"]) == Some(0)
                && ties["docid_deciles"].as_array().is_some_and(Vec::is_empty)
        }
        Some((count, removed, dec)) => {
            ties["tau_bits"].as_str().map(str::to_owned) == tau_hex
                && n(&ties["count"]) == Some(*count)
                && n(&ties["removed"]) == Some(*removed)
                && ties["docid_deciles"].as_array().is_some_and(|a| {
                    a.len() == DECILES
                        && a.iter().zip(dec).all(|(s, &(b, r))| {
                            n(&s["before"]) == Some(b) && n(&s["retained"]) == Some(r)
                        })
                })
        }
    };
    ensure!(ok, "reported tie statistics differ");
    for key in ["pt_codebooks", "pt_posting_share", "error"] {
        ensure!(
            meta["fit"][key] == fit[key],
            "reported fit.{key} differs from the recomputed fit"
        );
    }
    ensure!(meta["written"] == written, "reported written bytes differ");
    ensure!(
        meta["space_report"] == space_report,
        "reported space report differs"
    );
    Ok(())
}

// ---------------------------------------------------------------- CLI

pub struct VerifyArgs {
    pub lsx: PathBuf,
    pub index: PathBuf,
    pub pt: PathBuf,
    pub ptset_meta: PathBuf,
    pub configs: PathBuf,
    pub phase2_configs: PathBuf,
    pub nested_with: Option<PathBuf>,
    /// `a0c` only: the verified `pq-a1` artifact the cost target comes from.
    pub cost_match_from: Option<PathBuf>,
    /// Run every check but publish nothing. A stamp already on disk must hold exactly the
    /// bytes this run would write (used to re-measure memory without touching stamps).
    pub no_stamp: bool,
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).with_context(|| format!("open {path:?}"))?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash.finish_hex())
}

fn k_star_tuple(k: Option<KeyRecord>) -> Option<(f64, u64, u32, u32)> {
    k.map(|k| (k.pi(), k.h.0, k.t, k.d))
}

fn find_config(path: &Path, id: &str) -> Result<QuantConfig> {
    load_configs(path)?
        .into_iter()
        .find(|c| c.id == id)
        .with_context(|| format!("config {id} not in {path:?}"))
}

/// Removes a scratch file on drop.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Streams two files: `Err(offset)` at the first difference, else the sha256 of the bytes of
/// `b` that were compared (so a stamp binds exactly the checked bytes).
fn same_bytes(a: &Path, b: &Path) -> Result<std::result::Result<String, u64>> {
    let (mut fa, mut fb) = (fs::File::open(a)?, fs::File::open(b)?);
    let (la, lb) = (fa.metadata()?.len(), fb.metadata()?.len());
    if la != lb {
        return Ok(Err(la.min(lb)));
    }
    let (mut ba, mut bb) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    let mut hash = Sha256::new();
    let mut pos = 0u64;
    loop {
        let n = fa.read(&mut ba)?;
        if n == 0 {
            ensure!(fb.read(&mut bb)? == 0, "{b:?} grew while being compared");
            return Ok(Ok(hash.finish_hex()));
        }
        fb.read_exact(&mut bb[..n])?;
        if let Some(i) = ba[..n].iter().zip(&bb[..n]).position(|(x, y)| x != y) {
            return Ok(Err(pos + i as u64));
        }
        hash.update(&bb[..n]);
        pos += n as u64;
    }
}

/// Runs every check of spec §4.2 and writes both verification records on success.
pub fn verify(args: &VerifyArgs) -> Result<()> {
    let meta_path = rinv::meta_path(&args.lsx);
    // Read once: the record, the reported fields and the stamped hash all come from these bytes.
    let meta_bytes = fs::read(&meta_path).with_context(|| format!("read {meta_path:?}"))?;
    let meta_sha256 = sha256_hex(&meta_bytes);
    let rec = PruneRecord::from_meta_bytes(&meta_bytes)?;
    let meta: serde_json::Value = serde_json::from_slice(&meta_bytes)?;
    drop(meta_bytes);
    let file_name = args
        .lsx
        .file_name()
        .and_then(|s| s.to_str())
        .context("bad --lsx path")?;
    ensure!(
        file_name == format!("{}.lsx", rec.artifact_id),
        "file name {file_name:?} does not match artifact id {:?}",
        rec.artifact_id
    );

    // Inputs and provenance.
    let src_vocab = fs::read(rinv::vocab_path(&args.index)).context("read source vocab")?;
    let lsx_vocab = fs::read(rinv::vocab_path(&args.lsx)).context("read LSX vocab")?;
    ensure!(
        src_vocab == lsx_vocab,
        "LSX vocabulary differs from the source"
    );
    let vocab_sha = sha256_hex(&src_vocab);
    let vocab_bytes = src_vocab.len() as u64;
    drop((src_vocab, lsx_vocab));
    ensure!(rec.vocab_sha256 == vocab_sha, "recorded vocab hash differs");
    let reader = RinvReader::open(&args.index)?;
    let pt_text = fs::read_to_string(&args.pt).with_context(|| format!("read {:?}", args.pt))?;
    let pt = parse_pt(&pt_text, reader.num_terms())?;
    let manifest = Manifest::read(&args.ptset_meta)?;
    let model = manifest.check_pt_header(&pt.header, &vocab_sha)?;
    ensure!(pt.n == manifest.n, "pt_counts N differs from the manifest");
    ensure!(
        rec.pt_counts_sha256 == sha256_hex(pt_text.as_bytes()),
        "recorded pt_counts hash differs"
    );
    ensure!(
        rec.ptset_meta_sha256 == manifest.sha256,
        "recorded ptset hash differs"
    );
    ensure!(
        rec.total_postings == reader.num_postings(),
        "P differs from the source"
    );
    let rinv_prefix = crate::lsx::sha256_prefix(&args.index)?;
    ensure!(
        rec.rinv_sha256_prefix == rinv_prefix,
        "recorded rinv hash differs"
    );

    let config = find_config(&args.configs, &rec.config)?;
    let records = load_records(&args.phase2_configs, &HashSet::from([rec.config.as_str()]))?;
    let record = &records[&rec.config];
    ensure!(
        record.config.as_ref() == Some(&config),
        "config {} differs from its Phase 2 record",
        rec.config
    );
    ensure!(
        rec.config_sha256 == config_digest(&config)?,
        "recorded config digest differs from config {}",
        rec.config
    );

    let df: Vec<u64> = reader.offsets().windows(2).map(|w| w[1] - w[0]).collect();
    let f = factors(&rec.arm, &pt, &df, reader.num_postings())?;
    ensure!(
        f.iter().all(|x| x.is_finite() && *x > 0.0),
        "non-positive factor"
    );

    // Frozen codebooks for pf / qp: the unpruned Phase 2 fit, re-derived and checked.
    // The rinv is unmapped while the unpruned grid is fitted (on SPLADE the mapping is 12 GB of
    // resident pages next to a ≈ 10 GB grid), then mapped again for the keep-set pass.
    let (frozen, reader): (Option<TermCodebooks>, _) = if rec.pipeline == "pq" {
        (None, reader)
    } else {
        eprintln!("[prune verify] fitting the unpruned codebooks");
        let (grid, _) = rebuild_grid(&reader, &f, rec.seed, None, &|_, w| w)?;
        let shape = (reader.num_terms(), reader.num_postings());
        drop(reader);
        let cbs = fit_selected(&grid, std::slice::from_ref(&config))?
            .pop()
            .unwrap();
        drop(grid);
        record.check_fit(&config, &cbs)?;
        let reader = RinvReader::open(&args.index)?;
        ensure!(
            (reader.num_terms(), reader.num_postings()) == shape,
            "the source changed during verification"
        );
        (Some(cbs), reader)
    };
    let value = |t: u32, w: f32| -> f32 {
        match (&frozen, rec.pipeline.as_str()) {
            (Some(cbs), "qp") => {
                let cb = cbs.get(t);
                cb.decode(cb.encode(w))
            }
            _ => w,
        }
    };

    eprintln!("[prune verify] rebuilding the keep set from the source");
    let k_star = k_star_tuple(rec.k_star);
    let (grid, found) = rebuild_grid(&reader, &f, rec.seed, k_star, &value)?;
    ensure!(
        k_star.is_none() || found,
        "K* is not a posting of the source"
    );
    let retained = grid.num_postings();
    ensure!(
        retained == rec.retained,
        "retained {retained} != recorded {}",
        rec.retained
    );
    let cost: u128 = (0..grid.num_terms() as usize)
        .map(|t| {
            let n = u128::from(grid.offsets[t + 1] - grid.offsets[t]);
            (u128::from(pt.counts[t]) + 1) * n
        })
        .sum();
    ensure!(
        cost == rec.retained_cost.0,
        "retained cost {cost} != recorded"
    );
    ensure!(
        retained >= 1,
        "a pruned index must keep at least one posting"
    );
    let cost_original: u128 = df
        .iter()
        .zip(&pt.counts)
        .map(|(&d, &n)| (u128::from(n) + 1) * u128::from(d))
        .sum();
    eprintln!("[prune verify] recomputing the reported diagnostics");
    let diag = {
        let rule = KeepRule {
            f: &f,
            seed: rec.seed,
            k_star,
            value: &value,
        };
        diagnostics(&reader, &rule, &grid, &pt)?
    };
    drop(reader);
    let mut cost_match_out = None;
    match rec.budget {
        BudgetRecord::Count => {
            ensure!(
                retained == crate::prune_meta::retained_for(rec.total_postings, rec.rho),
                "retained count is not floor(P·ρ/100)"
            );
            ensure!(
                args.cost_match_from.is_none(),
                "--cost-match-from is for a0c artifacts only"
            );
        }
        BudgetRecord::Cost {
            target_retained_cost,
        } => {
            // The target must be the retained cost of the verified pq-a1 artifact it names.
            let from = args
                .cost_match_from
                .as_ref()
                .context("a0c verification needs --cost-match-from <pq-a1 .lsx>")?;
            let m = rec.cost_match.as_ref().context("a0c without cost match")?;
            let a1 = read_verified(from)?;
            ensure!(
                a1.lsx_sha256 == m.lsx_sha256
                    && a1.meta_sha256 == m.meta_sha256
                    && a1.record.artifact_id == m.artifact_id,
                "--cost-match-from is not the artifact recorded in the a0c record"
            );
            ensure!(
                a1.record.pipeline == "pq"
                    && a1.record.arm == "a1"
                    && a1.record.rho == rec.rho
                    && a1.record.same_inputs(&rec),
                "the cost-match artifact is not pq-a1 at the same rho and inputs"
            );
            ensure!(
                a1.record.retained_cost.0 == target_retained_cost.0,
                "a0c target differs from the pq-a1 retained cost"
            );
            let ks = rec.k_star.context("cost budget without K*")?;
            let u = u128::from(pt.counts[ks.t as usize]) + 1;
            ensure!(
                cost <= target_retained_cost.0,
                "retained cost above the target"
            );
            ensure!(
                cost + u > target_retained_cost.0,
                "cost prefix is not minimal (K* could have been kept)"
            );
            cost_match_out = Some(serde_json::json!({
                "artifact_id": m.artifact_id,
                "lsx_sha256": m.lsx_sha256,
                "meta_sha256": m.meta_sha256,
                "retained_cost": m.retained_cost.0.to_string(),
            }));
        }
    }
    let mut nested_out = None;
    if let Some(other) = &args.nested_with {
        let o = read_verified(other)?;
        let o_rec = &o.record;
        ensure!(
            o_rec.pipeline == rec.pipeline
                && (o_rec.arm == rec.arm || (o_rec.arm == "a0" && rec.arm == "a0c"))
                && o_rec.same_inputs(&rec)
                && (rec.pipeline == "pq" || o_rec.fit_fingerprint == rec.fit_fingerprint),
            "--nested-with artifact uses a different order or inputs"
        );
        ensure!(
            o_rec.retained >= rec.retained,
            "--nested-with must be the larger artifact"
        );
        if let Some(ok) = k_star_tuple(o_rec.k_star) {
            let mine = k_star.context("smaller artifact without K*")?;
            ensure!(
                key_cmp(ok, mine) != Ordering::Greater,
                "keep sets are not nested"
            );
        }
        nested_out = Some(serde_json::json!({
            "artifact_id": o_rec.artifact_id,
            "lsx_sha256": o.lsx_sha256,
        }));
    }

    let cbs = match frozen {
        Some(cbs) => cbs,
        None => fit_selected(&grid, std::slice::from_ref(&config))?
            .pop()
            .unwrap(),
    };
    ensure!(
        cbs.fingerprint() == rec.fit_fingerprint,
        "codebook fingerprint differs from the recorded fit"
    );
    if rec.pipeline == "pq" && retained == rec.total_postings {
        record.check_fit(&config, &cbs)?;
    }
    let opts = Materialize::for_config(&config, rec.block, vocab_bytes)?;
    let docids = space::docid_space(&grid, rec.block as usize);
    let maxima = BlockMaxLevels::build(&grid, rec.block as usize);
    let report = opts.space(&grid, &cbs, &docids, &maxima)?;
    drop((docids, maxima));

    // Byte-for-byte: re-materialize the expected fixed-width file and compare. The scratch
    // file is created exclusively before its guard is armed (Sol R2-10).
    eprintln!("[prune verify] re-materializing and comparing bytes");
    let expect_path = rinv::sidecar(&args.lsx, &format!(".expect-{}", std::process::id()));
    let sink = FileSink::create(&expect_path)
        .with_context(|| format!("reserve scratch file {expect_path:?}"))?;
    let expect = TempFile(expect_path);
    let (_, bytes) = opts.write(&grid, &cbs, Packing::Fixed, sink)?;
    check_space(bytes, &report, Packing::Fixed)?;
    let lsx_sha256 = match same_bytes(&expect.0, &args.lsx)? {
        Ok(sha) => sha,
        Err(at) => bail!("artifact bytes differ from the re-materialized index at offset {at}"),
    };
    drop(expect);

    // The reported fields of meta.json (Sol R2-04).
    let fit = {
        let counts = TermCounts::build(&grid);
        let err = error_stats_with_max(&grid, &counts, &cbs, None, diag.gmax);
        let local: u64 = cbs.local.keys().map(|&t| grid.df(t)).sum();
        as_json(&serde_json::json!({
            "pt_codebooks": cbs.local.len(),
            "pt_posting_share": local as f64 / grid.num_postings().max(1) as f64,
            "error": err,
        }))?
    };
    let written = as_json(&serde_json::json!({
        "packing": Packing::Fixed,
        "measured": bytes,
        "space_report": components(&report.bytes, Packing::Fixed),
    }))?;
    check_reported(
        &meta,
        &rec,
        &diag,
        cost_original,
        cost,
        &f,
        &config,
        fit,
        written,
        as_json(&report)?,
    )?;

    eprintln!("[prune verify] decoding and comparing every block");
    let (index, ()) = lsx::verify_with(&args.lsx, true, |index: &LsxIndex| {
        ensure!(
            index.layout().block == rec.block && index.layout().packing == Packing::Fixed,
            "block size or packing differs"
        );
        check_space(
            index.component_bytes(vocab_bytes),
            &report,
            index.layout().packing,
        )?;
        Ok((opts.round_trip_check(index, &grid, &cbs)?, ()))
    })?;
    ensure!(
        index.num_postings() == retained,
        "LSX posting count differs"
    );

    let stamp_path = rinv::sidecar(&args.lsx, ".verified.json");
    let stamp: serde_json::Value = serde_json::from_slice(&fs::read(&stamp_path)?)?;
    let out = serde_json::json!({
        "artifact_id": rec.artifact_id,
        "model": model,
        "lsx_stamp": stamp,
        "lsx_sha256": lsx_sha256,
        "meta_sha256": meta_sha256,
        "retained": retained,
        "retained_cost": cost.to_string(),
        "k_star": rec.k_star,
        "fit_fingerprint": rec.fit_fingerprint,
        "inputs": {
            "rinv_sha256_prefix": rinv_prefix,
            "pt_counts_sha256": rec.pt_counts_sha256,
            "ptset_meta_sha256": manifest.sha256,
            "vocab_sha256": vocab_sha,
        },
        "nested_with": nested_out,
        "cost_match_from": cost_match_out,
        "verifier": VERIFIER,
    });
    let dest = rinv::sidecar(&args.lsx, ".prune-verified.json");
    let bytes = serde_json::to_vec_pretty(&out)?;
    if args.no_stamp {
        match fs::read(&dest) {
            Ok(have) => ensure!(
                have == bytes,
                "{dest:?} differs from this verification's result"
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("read {dest:?}")),
        }
        eprintln!(
            "[prune verify] OK (no stamp written): {} ({retained} postings)",
            rec.artifact_id
        );
        return Ok(());
    }
    let tmp_path = rinv::sidecar(&dest, &format!(".tmp-{}", std::process::id()));
    let mut file = fs::File::create_new(&tmp_path)
        .with_context(|| format!("reserve temporary {tmp_path:?}"))?;
    let tmp = TempFile(tmp_path);
    std::io::Write::write_all(&mut file, &bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp.0, &dest)?;
    eprintln!(
        "[prune verify] OK: {} ({retained} postings)",
        rec.artifact_id
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mix64_matches_reference_vectors() {
        // Reference: the published splitmix64 sequence from seed 0 (state += golden gamma first).
        assert_eq!(mix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(key_hash(0, 0, 0), mix64(0));
    }

    #[test]
    fn pt_parser_and_factors() {
        let text = "# N=9\n# model=toy\n0\t1\n2\t9\n";
        let pt = parse_pt(text, 3).unwrap();
        assert_eq!(pt.counts, vec![1, 0, 9]);
        let df = [4, 2, 0];
        let a1 = factors("a1", &pt, &df, 6).unwrap();
        assert_eq!(a1, vec![10.0 / 2.0, 10.0, 10.0 / 10.0]);
        let am1 = factors("am1", &pt, &df, 6).unwrap();
        assert_eq!(am1, vec![0.2, 0.1, 1.0]);
        let half = factors("a0p5", &pt, &df, 6).unwrap();
        assert_eq!(half[1].to_bits(), 10f64.sqrt().to_bits());
        assert_eq!(factors("df", &pt, &df, 6).unwrap(), vec![1.5, 3.0, 1.0]);
        assert!(parse_pt("# N=1\n0\t2\n", 3).is_err());
        assert!(parse_pt("# N=9\n2\t1\n0\t1\n", 3).is_err());
        assert!(parse_pt("# N=9\n3\t1\n", 3).is_err());
        assert!(parse_pt("# N=9\n0\t0\n", 3).is_err());
    }

    #[test]
    fn key_order_is_lexicographic() {
        let a = (1.0, 5, 1, 1);
        assert_eq!(key_cmp(a, (1.0, 5, 1, 2)), Ordering::Less);
        assert_eq!(key_cmp(a, (1.0, 4, 9, 9)), Ordering::Greater);
        assert_eq!(key_cmp(a, (0.5, u64::MAX, 9, 9)), Ordering::Greater);
        assert_eq!(key_cmp(a, a), Ordering::Equal);
    }
}
