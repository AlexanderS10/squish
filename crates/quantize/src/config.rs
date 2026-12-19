//! Quantization configurations and the codebook sets they produce (global or per-term scope, and the config grid).
//!
//! * [`QuantConfig`] mirrors one entry of `scripts/phase2_configs.json`.
//! * [`TermCodebooks`] is the sparse codebook assignment: one global codebook plus local
//!   codebooks for the (few) terms whose lists are long enough to afford their own.
//! * [`fit_config`] fits a config on the global histogram and, for per-term scope, on every
//!   eligible term (`df_t >= pt_min_df`, default `256 * 2^b`; the `fx` family fixes 65,536).

use crate::codebook::Codebook;
use crate::fit::{Family, FitInfo, Fitted, fit};
use crate::hist::{Hist, TermCounts, term_hist};
use anyhow::{Context, Result, bail, ensure};
use common::TermId;
use index::GridIndex;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHasher};
use serde::{Deserialize, Serialize};
use std::hash::Hasher;
use std::path::Path;

/// Codebook family tag as spelled in the config JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FamilyKind {
    /// `lin-raw`
    #[serde(rename = "lin-raw")]
    LinRaw,
    /// `lin-floor` (needs `q`)
    #[serde(rename = "lin-floor")]
    LinFloor,
    /// `log` (needs `q`)
    #[serde(rename = "log")]
    Log,
    /// `kmeans` (needs `p`)
    #[serde(rename = "kmeans")]
    KMeans,
    /// `quantile`
    #[serde(rename = "quantile")]
    Quantile,
}

/// Global codebook only, or global plus hybrid per-term codebooks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Scope {
    /// One codebook for every term.
    Global,
    /// Own codebook for terms with `df_t >= pt_min_df`, the global one otherwise.
    PerTerm,
}

/// One entry of the config grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantConfig {
    /// Unique id, e.g. `log-q1-b4`.
    pub id: String,
    /// Codebook family.
    pub family: FamilyKind,
    /// Bits per impact (`1..=8`).
    pub b: u32,
    /// Floor percentile (percent of postings) for `lin-floor` / `log`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q: Option<f64>,
    /// Weight exponent for `kmeans`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<u32>,
    /// Global or per-term scope.
    pub scope: Scope,
    /// Eligibility threshold for per-term codebooks (default `256 * 2^b`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pt_min_df: Option<u64>,
}

impl QuantConfig {
    /// Effective per-term eligibility threshold `pt_min_df` (default `256 * 2^b`, saturating for out-of-range `b`).
    pub fn min_df(&self) -> u64 {
        self.pt_min_df.unwrap_or_else(|| {
            // saturating: `b` may be unvalidated here (validate() restricts it to 1..=8)
            256u64.saturating_mul(1u64.checked_shl(self.b).unwrap_or(u64::MAX))
        })
    }

    /// Checks parameter presence and ranges for the family.
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.id.is_empty(), "empty config id");
        ensure!(
            (1..=8).contains(&self.b),
            "{}: b = {} outside 1..=8",
            self.id,
            self.b
        );
        match self.family {
            FamilyKind::LinFloor | FamilyKind::Log => {
                let q = self
                    .q
                    .with_context(|| format!("{}: family needs `q`", self.id))?;
                ensure!(
                    (0.0..=100.0).contains(&q),
                    "{}: q = {q} outside 0..=100",
                    self.id
                );
                ensure!(self.p.is_none(), "{}: unexpected `p`", self.id);
                // The floor is a property of the *global* histogram (it is what `sat_low` and
                // the lower clamp are defined against); a per-term floor would be a different,
                // unreported quantity per term, and the spec grid never uses it.
                ensure!(
                    self.scope == Scope::Global,
                    "{}: floor families (lin-floor, log) are global-scope only",
                    self.id
                );
            }
            FamilyKind::KMeans => {
                let p = self
                    .p
                    .with_context(|| format!("{}: kmeans needs `p`", self.id))?;
                ensure!(
                    p <= 2,
                    "{}: kmeans exponent p = {p} outside {{0, 1, 2}}",
                    self.id
                );
                ensure!(self.q.is_none(), "{}: unexpected `q`", self.id);
            }
            FamilyKind::LinRaw | FamilyKind::Quantile => {
                ensure!(
                    self.p.is_none() && self.q.is_none(),
                    "{}: unexpected `p` / `q`",
                    self.id
                );
            }
        }
        if self.scope == Scope::Global && self.pt_min_df.is_some() {
            bail!("{}: `pt_min_df` only applies to per-term scope", self.id);
        }
        Ok(())
    }

    /// The fitter's [`Family`] (errors on a missing parameter).
    pub fn family(&self) -> Result<Family> {
        self.validate()?;
        Ok(match self.family {
            FamilyKind::LinRaw => Family::LinRaw,
            FamilyKind::LinFloor => Family::LinFloor {
                q: self.q.unwrap_or_default(),
            },
            FamilyKind::Log => Family::Log {
                q: self.q.unwrap_or_default(),
            },
            FamilyKind::KMeans => Family::KMeans {
                p: self.p.unwrap_or_default(),
            },
            FamilyKind::Quantile => Family::Quantile,
        })
    }
}

/// Reads and validates a config grid JSON file (array of [`QuantConfig`], unique ids).
pub fn load_configs(path: &Path) -> Result<Vec<QuantConfig>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {path:?}"))?;
    let cfgs: Vec<QuantConfig> =
        serde_json::from_str(&text).with_context(|| format!("parse {path:?}"))?;
    let mut ids: Vec<&str> = cfgs.iter().map(|c| c.id.as_str()).collect();
    ids.sort_unstable();
    ensure!(
        ids.windows(2).all(|w| w[0] != w[1]),
        "{path:?}: duplicate config ids"
    );
    for c in &cfgs {
        c.validate()?;
    }
    Ok(cfgs)
}

/// Sparse codebook assignment: `local` holds the per-term codebooks, `global` serves all other
/// terms.
///
/// Equality is bit-for-bit on points and thresholds (`f32` `PartialEq` is fine here because
/// codebook values are finite), so `==` is the exact test for "duplicate config".
#[derive(Clone, Debug, PartialEq)]
pub struct TermCodebooks {
    /// Codebook of every term without a local one.
    pub global: Codebook,
    /// Per-term codebooks.
    pub local: FxHashMap<TermId, Codebook>,
}

impl TermCodebooks {
    /// A global-only assignment.
    pub fn global_only(global: Codebook) -> Self {
        Self {
            global,
            local: FxHashMap::default(),
        }
    }

    /// Codebook used for term `t`.
    pub fn get(&self, t: TermId) -> &Codebook {
        self.local.get(&t).unwrap_or(&self.global)
    }

    /// Local codebooks sorted by term id (the canonical order for serialization / hashing).
    pub fn local_sorted(&self) -> Vec<(TermId, &Codebook)> {
        let mut v: Vec<(TermId, &Codebook)> = self.local.iter().map(|(&t, c)| (t, c)).collect();
        v.sort_unstable_by_key(|&(t, _)| t);
        v
    }

    /// Deterministic fingerprint of the whole assignment (`FxHasher` over the global points and
    /// thresholds followed by the local ones in term order); equal assignments hash equal, and
    /// callers confirm a suspected duplicate with `==`.
    pub fn fingerprint(&self) -> u64 {
        fn feed(h: &mut FxHasher, cb: &Codebook) {
            h.write_usize(cb.points.len());
            for p in &cb.points {
                h.write_u32(p.to_bits());
            }
            for t in &cb.thresholds {
                h.write_u32(t.to_bits());
            }
        }
        let mut h = FxHasher::default();
        feed(&mut h, &self.global);
        for (t, cb) in self.local_sorted() {
            h.write_u32(t);
            feed(&mut h, cb);
        }
        h.finish()
    }
}

/// Serialized form: locals as a term-sorted list (JSON maps have unordered, string keys).
#[derive(Serialize, Deserialize)]
struct TermCodebooksRepr {
    global: Codebook,
    local: Vec<(TermId, Codebook)>,
}

impl Serialize for TermCodebooks {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        TermCodebooksRepr {
            global: self.global.clone(),
            local: self
                .local_sorted()
                .into_iter()
                .map(|(t, c)| (t, c.clone()))
                .collect(),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for TermCodebooks {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let r = TermCodebooksRepr::deserialize(d)?;
        Ok(Self {
            global: r.global,
            local: r.local.into_iter().collect(),
        })
    }
}

/// What [`fit_config`] measured besides the codebooks.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ConfigFitReport {
    /// The config's id.
    pub id: String,
    /// Fit diagnostics of the global codebook.
    pub global: FitInfo,
    /// Floor `f(q)` of the global fit (`lin-floor` / `log` only), the saturation threshold.
    pub floor: Option<f32>,
    /// Effective `pt_min_df` (`None` for global scope).
    pub pt_min_df: Option<u64>,
    /// Number of local codebooks (terms with `df >= pt_min_df`).
    pub pt_codebooks: u64,
    /// Share of all postings that lie in locally-coded lists.
    pub pt_posting_coverage: f64,
    /// Local fits that hit the Lloyd step cap.
    pub local_nonconverged: u64,
    /// Total empty-cell repairs over local fits.
    pub local_repairs: u64,
    /// Total merged points over local fits.
    pub local_points_merged: u64,
    /// Local fits with a degenerate floor.
    pub local_degenerate: u64,
    /// [`TermCodebooks::fingerprint`] of the result.
    pub fingerprint: u64,
}

/// Fits `cfg` on `global` (and per term, for per-term scope; parallel over terms, inserted in
/// term order). `global` must be the histogram of `grid`.
///
/// `lin-raw` per-term therefore uses each eligible term's own `max_t` (its list's maximum).
pub fn fit_config(
    grid: &GridIndex,
    counts: &TermCounts,
    global: &Hist,
    cfg: &QuantConfig,
) -> Result<(TermCodebooks, ConfigFitReport)> {
    let family = cfg.family()?;
    let g = fit(family, cfg.b, global).with_context(|| format!("{}: global fit", cfg.id))?;
    assemble(grid, counts, cfg, family, g)
}

/// Key under which two configs share one global fit: `(family, b, q, p)`; the scope and
/// `pt_min_df` do not influence the global codebook.
type GlobalKey = (FamilyKind, u32, Option<u64>, Option<u32>);

/// Builds the deduplication key for a config's global fit, normalizing `-0.0` to `0.0`.
fn global_key(cfg: &QuantConfig) -> GlobalKey {
    // `q` is compared by bit pattern; -0.0 is normalised so that it keys like 0.0.
    (
        cfg.family,
        cfg.b,
        cfg.q.map(|q| if q == 0.0 { 0.0f64 } else { q }.to_bits()),
        cfg.p,
    )
}

/// Fits all `cfgs`; the result is **bitwise identical** to calling [`fit_config`] on each
/// config, in input order.
///
/// Each distinct global codebook (key `(family, b, q, p)`) is fitted once, in parallel, and
/// shared by every config that needs it: global-scope configs use it directly, per-term configs
/// use it as the fallback for ineligible terms. Per-term fits then run in parallel over configs
/// and, inside each, over terms.
pub fn fit_configs(
    grid: &GridIndex,
    counts: &TermCounts,
    global: &Hist,
    cfgs: &[QuantConfig],
) -> Result<Vec<(TermCodebooks, ConfigFitReport)>> {
    let families: Vec<Family> = cfgs.iter().map(|c| c.family()).collect::<Result<_>>()?;
    // Distinct keys in first-occurrence order, with the first config that uses each (for errors).
    let mut keys: Vec<(GlobalKey, usize)> = Vec::new();
    for (i, c) in cfgs.iter().enumerate() {
        let k = global_key(c);
        if !keys.iter().any(|(x, _)| *x == k) {
            keys.push((k, i));
        }
    }
    let fits: Vec<Result<Fitted>> = keys
        .par_iter()
        .map(|&(_, i)| {
            fit(families[i], cfgs[i].b, global)
                .with_context(|| format!("{}: global fit", cfgs[i].id))
        })
        .collect();
    let fits: Vec<Fitted> = fits.into_iter().collect::<Result<_>>()?;
    cfgs.par_iter()
        .enumerate()
        .map(|(i, cfg)| {
            let k = global_key(cfg);
            let slot = keys
                .iter()
                .position(|(x, _)| *x == k)
                .expect("key registered");
            assemble(grid, counts, cfg, families[i], fits[slot].clone())
        })
        .collect()
}

/// Builds the codebooks and report of `cfg` from its (already fitted) global codebook.
fn assemble(
    grid: &GridIndex,
    counts: &TermCounts,
    cfg: &QuantConfig,
    family: Family,
    g: Fitted,
) -> Result<(TermCodebooks, ConfigFitReport)> {
    let mut cbs = TermCodebooks::global_only(g.codebook);
    let mut report = ConfigFitReport {
        id: cfg.id.clone(),
        global: g.info,
        floor: g.floor,
        pt_min_df: None,
        pt_codebooks: 0,
        pt_posting_coverage: 0.0,
        local_nonconverged: 0,
        local_repairs: 0,
        local_points_merged: 0,
        local_degenerate: 0,
        fingerprint: 0,
    };
    if cfg.scope == Scope::PerTerm {
        let min_df = cfg.min_df();
        report.pt_min_df = Some(min_df);
        let eligible: Vec<TermId> = (0..grid.num_terms())
            .filter(|&t| grid.df(t) >= min_df && grid.df(t) > 0)
            .collect();
        let fits: Vec<Result<Fitted>> = eligible
            .par_iter()
            .map(|&t| {
                let h = term_hist(grid, counts, t).to_hist();
                fit(family, cfg.b, &h).with_context(|| format!("{}: term {t}", cfg.id))
            })
            .collect();
        let mut covered = 0u64;
        for (&t, f) in eligible.iter().zip(fits) {
            let f = f?;
            report.local_nonconverged += u64::from(!f.info.converged);
            report.local_repairs += f.info.repairs as u64;
            report.local_points_merged += f.info.points_merged as u64;
            report.local_degenerate += u64::from(f.info.degenerate);
            covered += grid.df(t);
            cbs.local.insert(t, f.codebook);
        }
        report.pt_codebooks = eligible.len() as u64;
        report.pt_posting_coverage = covered as f64 / grid.num_postings().max(1) as f64;
    }
    report.fingerprint = cbs.fingerprint();
    Ok((cbs, report))
}

/// Share of the postings visited by `terms` (query-term occurrences, repeats counted; ids
/// `>= V` skipped) whose lists are locally coded: `sum df_t [t local] / sum df_t`. Returns `0.0`
/// if no posting is visited. Used for `pt_query_coverage` on the Train-tune queries.
pub fn query_coverage(
    grid: &GridIndex,
    cbs: &TermCodebooks,
    terms: impl IntoIterator<Item = TermId>,
) -> f64 {
    let (mut local, mut all) = (0u64, 0u64);
    for t in terms {
        if t >= grid.num_terms() {
            continue;
        }
        let df = grid.df(t);
        all += df;
        if cbs.local.contains_key(&t) {
            local += df;
        }
    }
    if all == 0 {
        0.0
    } else {
        local as f64 / all as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hist::global_hist;
    use crate::testutil::*;

    fn cfg(
        id: &str,
        family: FamilyKind,
        b: u32,
        q: Option<f64>,
        p: Option<u32>,
        scope: Scope,
    ) -> QuantConfig {
        QuantConfig {
            id: id.into(),
            family,
            b,
            q,
            p,
            scope,
            pt_min_df: None,
        }
    }

    #[test]
    fn tracked_config_grid_parses_and_matches_the_spec() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/phase2_configs.json");
        let cfgs = load_configs(&path).unwrap();
        assert_eq!(cfgs.len(), 110);
        let by_id = |id: &str| {
            cfgs.iter()
                .find(|c| c.id == id)
                .unwrap_or_else(|| panic!("{id}"))
        };
        let c = by_id("kmeans-pt-p1-fx-b4");
        assert_eq!(
            (c.family, c.p, c.scope, c.pt_min_df),
            (FamilyKind::KMeans, Some(1), Scope::PerTerm, Some(65536))
        );
        assert_eq!(c.min_df(), 65536);
        let c = by_id("kmeans-pt-p2-b3");
        assert_eq!(c.min_df(), 256 * 8);
        let c = by_id("log-q0p1-b5");
        assert_eq!((c.family, c.q), (FamilyKind::Log, Some(0.1)));
        assert_eq!(c.family().unwrap(), Family::Log { q: 0.1 });
        let c = by_id("lin-pt-b8");
        assert_eq!((c.family, c.scope), (FamilyKind::LinRaw, Scope::PerTerm));
        assert_eq!(c.min_df(), 256 * 256);
        // serde round trip keeps the optional fields exact
        let s = serde_json::to_string(&cfgs).unwrap();
        let back: Vec<QuantConfig> = serde_json::from_str(&s).unwrap();
        assert_eq!(back, cfgs);
    }

    #[test]
    fn min_df_never_panics_for_unvalidated_b() {
        for b in [0u32, 8, 40, 56, 57, 63, 64, 65, 1000, u32::MAX] {
            let c = cfg("a", FamilyKind::LinRaw, b, None, None, Scope::PerTerm);
            let m = c.min_df();
            if b <= 8 {
                assert_eq!(m, 256u64 << b);
            } else {
                assert!(m >= 256u64 << 8 || m == u64::MAX);
                assert!(c.validate().is_err());
            }
        }
    }

    #[test]
    fn validation_catches_bad_configs() {
        let ok = cfg("a", FamilyKind::Log, 4, Some(1.0), None, Scope::Global);
        ok.validate().unwrap();
        assert!(
            cfg("a", FamilyKind::Log, 4, None, None, Scope::Global)
                .validate()
                .is_err()
        );
        assert!(
            cfg("a", FamilyKind::KMeans, 4, None, None, Scope::Global)
                .validate()
                .is_err()
        );
        assert!(
            cfg("a", FamilyKind::LinRaw, 9, None, None, Scope::Global)
                .validate()
                .is_err()
        );
        assert!(
            cfg("a", FamilyKind::LinRaw, 4, Some(1.0), None, Scope::Global)
                .validate()
                .is_err()
        );
        assert!(
            cfg("a", FamilyKind::Log, 4, Some(101.0), None, Scope::Global)
                .validate()
                .is_err()
        );
        let mut g = cfg("a", FamilyKind::Quantile, 4, None, None, Scope::Global);
        g.pt_min_df = Some(5);
        assert!(g.validate().is_err());
        assert!(
            serde_json::from_str::<QuantConfig>(
                r#"{"id":"x","family":"lin-raw","b":4,"scope":"global","bogus":1}"#
            )
            .is_err()
        );
    }

    #[test]
    fn per_term_fit_uses_eligible_terms_only() {
        let (grid, _) = toy_grid(41, 3000, 24);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let mut c = cfg(
            "kmeans-pt-p1-b4",
            FamilyKind::KMeans,
            4,
            None,
            Some(1),
            Scope::PerTerm,
        );
        c.pt_min_df = Some(300);
        let (cbs, rep) = fit_config(&grid, &counts, &global, &c).unwrap();
        let eligible: Vec<u32> = (0..24).filter(|&t| grid.df(t) >= 300).collect();
        assert!(
            !eligible.is_empty() && eligible.len() < 24,
            "fixture: {eligible:?}"
        );
        assert_eq!(rep.pt_codebooks as usize, eligible.len());
        assert_eq!(rep.pt_min_df, Some(300));
        let mut keys: Vec<u32> = cbs.local.keys().copied().collect();
        keys.sort_unstable();
        assert_eq!(keys, eligible);
        let covered: u64 = eligible.iter().map(|&t| grid.df(t)).sum();
        assert_eq!(
            rep.pt_posting_coverage,
            covered as f64 / grid.num_postings() as f64
        );
        // local codebooks equal direct fits on the term histograms; others use the global one
        for t in 0..24 {
            if eligible.contains(&t) {
                let want = fit(
                    Family::KMeans { p: 1 },
                    4,
                    &term_hist(&grid, &counts, t).to_hist(),
                )
                .unwrap();
                assert_eq!(cbs.get(t), &want.codebook);
            } else {
                assert_eq!(cbs.get(t), &cbs.global);
            }
        }
        assert_eq!(rep.fingerprint, cbs.fingerprint());
        // query coverage
        let cov = query_coverage(&grid, &cbs, [eligible[0], 23, 9999, eligible[0]]);
        let (a, d) = (grid.df(eligible[0]), grid.df(23));
        let local_postings = 2 * a + if eligible.contains(&23) { d } else { 0 };
        assert_eq!(cov, local_postings as f64 / (2 * a + d) as f64);
        assert_eq!(query_coverage(&grid, &cbs, [9999]), 0.0);
        assert_eq!(query_coverage(&grid, &cbs, std::iter::empty()), 0.0);
    }

    #[test]
    fn lin_raw_per_term_uses_the_term_max() {
        let (grid, _) = toy_grid(42, 2000, 12);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let mut c = cfg(
            "lin-pt-b4",
            FamilyKind::LinRaw,
            4,
            None,
            None,
            Scope::PerTerm,
        );
        c.pt_min_df = Some(1);
        let (cbs, rep) = fit_config(&grid, &counts, &global, &c).unwrap();
        for t in 0..12 {
            if grid.df(t) == 0 {
                assert!(!cbs.local.contains_key(&t));
                continue;
            }
            let max_t = *grid.term_values(t).last().unwrap();
            assert_eq!(*cbs.get(t).points.last().unwrap(), max_t, "term {t}");
        }
        assert_eq!(*cbs.global.points.last().unwrap(), global.max());
        assert!(rep.pt_posting_coverage > 0.99);
    }

    #[test]
    fn global_scope_and_fingerprints() {
        let (grid, _) = toy_grid(43, 2000, 12);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let a = cfg("a", FamilyKind::KMeans, 3, None, Some(1), Scope::Global);
        let b = cfg("b", FamilyKind::KMeans, 3, None, Some(1), Scope::Global);
        let c = cfg("c", FamilyKind::KMeans, 3, None, Some(2), Scope::Global);
        let (ca, ra) = fit_config(&grid, &counts, &global, &a).unwrap();
        let (cb, rb) = fit_config(&grid, &counts, &global, &b).unwrap();
        let (cc, rc) = fit_config(&grid, &counts, &global, &c).unwrap();
        assert_eq!(ca, cb);
        assert_eq!(ra.fingerprint, rb.fingerprint);
        assert_ne!(ca, cc);
        assert_ne!(ra.fingerprint, rc.fingerprint);
        assert_eq!(
            (ra.pt_codebooks, ra.pt_posting_coverage, ra.pt_min_df),
            (0, 0.0, None)
        );
        assert!(ca.local.is_empty());
        // a local codebook changes the fingerprint
        let mut with_local = ca.clone();
        with_local.local.insert(3, ca.global.clone());
        assert_ne!(with_local.fingerprint(), ca.fingerprint());
    }

    #[test]
    fn serialization_is_canonical() {
        let g = crate::codebook::Codebook::from_points(
            vec![1.0, 2.0],
            crate::codebook::Midpoint::Arithmetic,
        )
        .unwrap();
        let l = crate::codebook::Codebook::from_points(
            vec![0.5, 3.0],
            crate::codebook::Midpoint::Arithmetic,
        )
        .unwrap();
        let mut a = TermCodebooks::global_only(g.clone());
        let mut b = TermCodebooks::global_only(g);
        for t in [9u32, 2, 40, 7] {
            a.local.insert(t, l.clone());
        }
        for t in [40u32, 7, 2, 9] {
            b.local.insert(t, l.clone());
        }
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
        let back: TermCodebooks =
            serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
        assert_eq!(back, a);
        assert_eq!(
            a.local_sorted().iter().map(|x| x.0).collect::<Vec<_>>(),
            vec![2, 7, 9, 40]
        );
    }

    #[test]
    fn fit_configs_matches_fit_config_exactly() {
        let (grid, _) = toy_grid(44, 3000, 24);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let mk = |id: &str, family, b, q, p, scope, min_df| QuantConfig {
            id: id.into(),
            family,
            b,
            q,
            p,
            scope,
            pt_min_df: min_df,
        };
        let cfgs = vec![
            mk(
                "km",
                FamilyKind::KMeans,
                3,
                None,
                Some(1),
                Scope::Global,
                None,
            ),
            mk(
                "km-pt",
                FamilyKind::KMeans,
                3,
                None,
                Some(1),
                Scope::PerTerm,
                Some(200),
            ), // shares km's global
            mk(
                "km-pt2",
                FamilyKind::KMeans,
                3,
                None,
                Some(1),
                Scope::PerTerm,
                Some(500),
            ),
            mk(
                "lin",
                FamilyKind::LinRaw,
                4,
                None,
                None,
                Scope::Global,
                None,
            ),
            mk(
                "lin-pt",
                FamilyKind::LinRaw,
                4,
                None,
                None,
                Scope::PerTerm,
                Some(100),
            ),
            mk(
                "log0",
                FamilyKind::Log,
                4,
                Some(0.0),
                None,
                Scope::Global,
                None,
            ),
            mk(
                "log1",
                FamilyKind::Log,
                4,
                Some(1.0),
                None,
                Scope::Global,
                None,
            ),
            mk(
                "log1b",
                FamilyKind::Log,
                4,
                Some(1.0),
                None,
                Scope::Global,
                None,
            ), // exact duplicate
            mk(
                "q",
                FamilyKind::Quantile,
                5,
                None,
                None,
                Scope::Global,
                None,
            ),
            mk(
                "q-pt",
                FamilyKind::Quantile,
                5,
                None,
                None,
                Scope::PerTerm,
                Some(150),
            ),
            mk(
                "km-p2",
                FamilyKind::KMeans,
                3,
                None,
                Some(2),
                Scope::Global,
                None,
            ),
        ];
        let want: Vec<_> = cfgs
            .iter()
            .map(|c| fit_config(&grid, &counts, &global, c).unwrap())
            .collect();
        let got = fit_configs(&grid, &counts, &global, &cfgs).unwrap();
        assert_eq!(got.len(), cfgs.len());
        for ((g, w), c) in got.iter().zip(&want).zip(&cfgs) {
            assert_eq!(g.0, w.0, "{}", c.id);
            assert_eq!(g.1, w.1, "{}", c.id);
            assert_eq!(g.1.id, c.id);
            assert_eq!(g.0.fingerprint(), w.0.fingerprint());
        }
        // per-term configs fall back to the very same global codebook as their global twin
        assert_eq!(got[1].0.global, got[0].0.global);
        assert_eq!(got[4].0.global, got[3].0.global);
        assert!(!got[1].0.local.is_empty() && got[1].0.local.len() >= got[2].0.local.len());
        // an invalid config anywhere fails the whole call
        let mut bad = cfgs.clone();
        bad.push(mk(
            "bad",
            FamilyKind::KMeans,
            3,
            None,
            Some(3),
            Scope::Global,
            None,
        ));
        assert!(fit_configs(&grid, &counts, &global, &bad).is_err());
        assert!(
            fit_configs(&grid, &counts, &global, &[])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn rejects_per_term_floor_families_and_bad_exponents() {
        let (grid, _) = toy_grid(45, 500, 8);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        for family in [FamilyKind::LinFloor, FamilyKind::Log] {
            let c = cfg("pt-floor", family, 4, Some(1.0), None, Scope::PerTerm);
            assert!(c.validate().is_err());
            assert!(c.family().is_err());
            assert!(fit_config(&grid, &counts, &global, &c).is_err());
            // the same family is fine at global scope
            cfg("g-floor", family, 4, Some(1.0), None, Scope::Global)
                .validate()
                .unwrap();
        }
        for p in [3u32, 4, 100] {
            let c = cfg("bad-p", FamilyKind::KMeans, 4, None, Some(p), Scope::Global);
            assert!(c.validate().is_err(), "p = {p}");
            assert!(fit_config(&grid, &counts, &global, &c).is_err());
            let c = cfg(
                "bad-p-pt",
                FamilyKind::KMeans,
                4,
                None,
                Some(p),
                Scope::PerTerm,
            );
            assert!(c.validate().is_err(), "p = {p}");
        }
        for p in [0u32, 1, 2] {
            cfg("ok-p", FamilyKind::KMeans, 4, None, Some(p), Scope::PerTerm)
                .validate()
                .unwrap();
        }
        // and through JSON
        let json = r#"{"id":"x","family":"kmeans","b":4,"p":5,"scope":"global"}"#;
        assert!(
            serde_json::from_str::<QuantConfig>(json)
                .unwrap()
                .validate()
                .is_err()
        );
    }
}
