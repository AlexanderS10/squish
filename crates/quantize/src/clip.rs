//! Postings clipping (Phase 3 spec §6–7): the threshold rule, the setting A sidecar builder and
//! checker, and the setting B in-place low grid with its residual sidecar.
//!
//! **Rule** (Mackenzie, Mallia, Moffat & Petri, Findings of EMNLP 2022; spec §6). Only lists with
//! `df > L_min = 256` are clipped. With `m = floor(df / p)` (`p = 64`) and the list's values sorted
//! descending `v_(1) >= v_(2) >= ...`, the cap is `c = v_(m+1)`; the high list `H` holds the
//! postings with `v > c` (at most `m`; ties at `c` stay low only) and the low list keeps *every*
//! posting at `min(v, c)`, so `low + high = v` for every posting. If the top `m + 1` values are
//! tied, `H` would be empty and the term is *degenerate*: it is not clipped.
//!
//! * **Setting A** (quantize, then clip) applies the rule to *codes*; the base `.lsx` is reused
//!   unchanged and the sidecar stores the original code of every high posting
//!   ([`build_a`], [`check_a`]).
//! * **Setting B** (clip, then quantize) applies it to *native values*: [`clip_grid_in_place`]
//!   caps the grid and returns the residual lists; the caller refits the low codebooks on the
//!   capped grid, writes the base, and [`write_b_sidecar`] encodes the residuals with the implied
//!   linear 8-bit code ([`crate::codebook::implied_linear`]).

use crate::codebook::implied_linear;
use crate::config::TermCodebooks;
use anyhow::{Context, Result, ensure};
use index::GridIndex;
use index::lsx::{
    ClipMode, ComponentBytes, HiIndex, HiParams, HiPricer, HiWriter, Identity, Layout, ListCursor,
    LsxIndex, Sink,
};
use rayon::prelude::*;
use serde::Serialize;

/// The clipping parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ClipRule {
    /// At most `df / p` postings of a list are high.
    pub p: u32,
    /// Only lists with more than this many postings are clipped.
    pub l_min: u32,
}

impl ClipRule {
    /// The paper's frozen setting: `p = 64`, lists longer than 256.
    pub const PAPER: ClipRule = ClipRule { p: 64, l_min: 256 };

    /// Checks `p >= 2` (so that the `(m+1)`-th largest value exists).
    pub fn validate(self) -> Result<()> {
        ensure!(self.p >= 2, "clip p must be at least 2 (got {})", self.p);
        Ok(())
    }

    /// `m = floor(df / p)` for an eligible list (`df > L_min` and `m >= 1`), else `None`. A list
    /// that is longer than `L_min` but too short for even one high posting (`df < p`) is
    /// *ineligible*, not degenerate: the rule cannot clip it whatever its values.
    pub fn max_high(self, df: u64) -> Option<u64> {
        (df > u64::from(self.l_min))
            .then(|| df / u64::from(self.p))
            .filter(|&m| m > 0)
    }
}

/// What the rule does to one list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// `df <= L_min`: never clipped.
    Ineligible,
    /// Eligible, but the top `m + 1` values are tied, so `H` would be empty: not clipped.
    Degenerate,
    /// Clipped: `cap` is the level (or code) of `c`, and `high` postings lie strictly above it.
    Clip {
        /// Level or code of the cap value `c = v_(m+1)`.
        cap: usize,
        /// Number of high postings (`1..=m`).
        high: u64,
    },
}

/// Applies the rule to a list given as `counts[l]` = postings at level (or code) `l`, with
/// ascending values. `df = Σ counts`.
pub fn decide(counts: &[u32], rule: ClipRule) -> Decision {
    let df: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    let Some(m) = rule.max_high(df) else {
        return Decision::Ineligible;
    };
    let mut above = 0u64;
    for (l, &c) in counts.iter().enumerate().rev() {
        if above + u64::from(c) > m {
            // The (m+1)-th largest posting lies at level `l`; `above <= m` postings are higher.
            return if above == 0 {
                Decision::Degenerate
            } else {
                Decision::Clip {
                    cap: l,
                    high: above,
                }
            };
        }
        above += u64::from(c);
    }
    Decision::Degenerate
}

/// Clip statistics of one build (JSON-serializable; the keys are the report schema).
#[derive(Clone, Debug, Default, Serialize)]
pub struct ClipStats {
    /// Setting.
    pub mode: Option<ClipMode>,
    /// Clip fraction denominator.
    pub p: u32,
    /// Eligibility threshold (`df > l_min`).
    pub l_min: u32,
    /// Vocabulary size.
    pub num_terms: u32,
    /// Lists with `df > l_min`.
    pub eligible_lists: u64,
    /// Postings in eligible lists.
    pub eligible_postings: u64,
    /// Lists that were clipped.
    pub clipped: u64,
    /// Eligible lists whose top `m + 1` values are tied (not clipped).
    pub degenerate: u64,
    /// Postings in the degenerate lists.
    pub degenerate_postings: u64,
    /// Postings of the clipped lists (low lists keep all of them).
    pub clipped_list_postings: u64,
    /// Postings of the *unclipped* base index (the normalizer of every `*_per_posting` field).
    pub base_postings: u64,
    /// Total high postings.
    pub high_postings: u64,
    /// `high_postings / base_postings`.
    pub high_share_of_base: f64,
    /// `high_postings / clipped_list_postings`.
    pub high_share_of_clipped_lists: f64,
    /// Sidecar file length in bytes.
    pub sidecar_bytes: u64,
    /// Exact sidecar components (the writer's counts, equal to the pricing oracle).
    pub components: ComponentBytes,
    /// `8 * sidecar_bytes / base_postings`: adds to the base's bits per posting.
    pub sidecar_bits_per_posting: f64,
    /// Median over clipped lists of `UB_low / UB_orig` (value space).
    pub ub_ratio_median: f64,
    /// Mean over clipped lists of `UB_low / UB_orig`.
    pub ub_ratio_mean: f64,
    /// Histogram of `UB_low / UB_orig`: ten equal bins on `[0, 1]` (the last includes 1;
    /// ratios above 1, possible in setting B, count in the last bin).
    pub ub_ratio_hist: [u64; 10],
    /// Setting B: the low codebooks' bit width.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low_bits: Option<u32>,
    /// Code width of the high lists.
    pub high_bits: u8,
    /// Setting B: postings of clipped lists whose low reconstruction exceeds the cap `c_t`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overshoot_postings: Option<u64>,
    /// Setting B: clipped lists with at least one overshooting posting.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overshoot_terms: Option<u64>,
    /// Setting B: `overshoot_postings / clipped_list_postings`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overshoot_share_of_clipped_lists: Option<f64>,
}

impl ClipStats {
    fn new(mode: ClipMode, rule: ClipRule, num_terms: u32, base_postings: u64) -> Self {
        Self {
            mode: Some(mode),
            p: rule.p,
            l_min: rule.l_min,
            num_terms,
            base_postings,
            ..Self::default()
        }
    }

    fn set_ratios(&mut self, mut ratios: Vec<f64>) {
        ratios.sort_by(f64::total_cmp);
        if !ratios.is_empty() {
            let n = ratios.len();
            self.ub_ratio_median = if n % 2 == 1 {
                ratios[n / 2]
            } else {
                (ratios[n / 2 - 1] + ratios[n / 2]) / 2.0
            };
            self.ub_ratio_mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        }
        for r in ratios {
            self.ub_ratio_hist[((r * 10.0) as usize).min(9)] += 1;
        }
    }

    fn finish(&mut self, bytes: ComponentBytes) {
        self.components = bytes;
        self.sidecar_bytes = bytes.file_len();
        let base = self.base_postings.max(1) as f64;
        self.sidecar_bits_per_posting = 8.0 * self.sidecar_bytes as f64 / base;
        self.high_share_of_base = self.high_postings as f64 / base;
        self.high_share_of_clipped_lists =
            self.high_postings as f64 / self.clipped_list_postings.max(1) as f64;
    }
}

/// Outcome of the rule on one term, plus what the sidecar needs.
enum Outcome<T> {
    Ineligible,
    Degenerate { df: u64 },
    Clipped(T),
}

/// Tallies eligibility/degeneracy and collects the clipped terms in term order.
fn tally<T>(
    outcomes: Vec<(u32, Outcome<T>)>,
    stats: &mut ClipStats,
    df_of: impl Fn(&T) -> u64,
    list_postings: impl Fn(&T) -> u64,
) -> Vec<T> {
    let mut clipped = Vec::new();
    for (_, o) in outcomes {
        match o {
            Outcome::Ineligible => {}
            Outcome::Degenerate { df } => {
                stats.eligible_lists += 1;
                stats.eligible_postings += df;
                stats.degenerate += 1;
                stats.degenerate_postings += df;
            }
            Outcome::Clipped(t) => {
                stats.eligible_lists += 1;
                stats.eligible_postings += list_postings(&t);
                stats.clipped += 1;
                stats.clipped_list_postings += list_postings(&t);
                stats.high_postings += df_of(&t);
                clipped.push(t);
            }
        }
    }
    clipped
}

fn eligible_terms(grid_df: impl Fn(u32) -> u64 + Sync, num_terms: u32, rule: ClipRule) -> Vec<u32> {
    (0..num_terms)
        .into_par_iter()
        .filter(|&t| grid_df(t) > u64::from(rule.l_min))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Setting A
// ---------------------------------------------------------------------------------------------

/// One clipped term of setting A: the original codes of its high postings.
struct TermA {
    term: u32,
    list_df: u64,
    docs: Vec<u32>,
    codes: Vec<u8>,
    max_code: u8,
    cap_code: u8,
}

#[derive(Default)]
struct ScratchA {
    table: Vec<u8>,
    counts: Vec<u32>,
}

fn clip_a_term(
    grid: &GridIndex,
    cbs: &TermCodebooks,
    base: &LsxIndex,
    rule: ClipRule,
    t: u32,
    s: &mut ScratchA,
) -> Result<Outcome<TermA>> {
    let (docs, levels) = grid.list(t);
    let df = docs.len() as u64;
    if df <= u64::from(rule.l_min) {
        return Ok(Outcome::Ineligible);
    }
    let cb = cbs.get(t);
    ensure!(
        base.points(t) == Some(&cb.points[..]),
        "term {t}: the base codebook differs from the refit; rebuild or use the matching fit"
    );
    cb.encode_sorted(grid.term_values(t), &mut s.table);
    s.counts.clear();
    s.counts.resize(cb.num_points(), 0);
    for &l in levels {
        s.counts[s.table[l as usize] as usize] += 1;
    }
    match decide(&s.counts, rule) {
        Decision::Ineligible => Ok(Outcome::Ineligible),
        Decision::Degenerate => Ok(Outcome::Degenerate { df }),
        Decision::Clip { cap, high } => {
            let mut hd = Vec::with_capacity(high as usize);
            let mut hc = Vec::with_capacity(high as usize);
            for (&d, &l) in docs.iter().zip(levels) {
                let c = s.table[l as usize];
                if c as usize > cap {
                    hd.push(d);
                    hc.push(c);
                }
            }
            ensure!(hd.len() as u64 == high, "term {t}: high count mismatch");
            let max_code = s.counts.iter().rposition(|&c| c != 0).unwrap() as u8;
            let list = base.list(t).context("base list")?;
            ensure!(
                u64::from(list.df) == df
                    && list.max_value.to_bits() == cb.points[max_code as usize].to_bits(),
                "term {t}: base list disagrees with the source (df or maximum)"
            );
            Ok(Outcome::Clipped(TermA {
                term: t,
                list_df: df,
                docs: hd,
                codes: hc,
                max_code,
                cap_code: cap as u8,
            }))
        }
    }
}

/// The part of a base file a sidecar binds to: its geometry and its [`Identity`].
#[derive(Clone, Copy, Debug)]
pub struct BaseRef {
    /// The base's geometry.
    pub layout: Layout,
    /// The base's length and header + lexicon hash.
    pub identity: Identity,
}

impl From<&LsxIndex> for BaseRef {
    fn from(base: &LsxIndex) -> Self {
        Self {
            layout: base.layout(),
            identity: base.identity(),
        }
    }
}

fn check_base_geometry(grid: &GridIndex, l: Layout) -> Result<()> {
    ensure!(
        l.num_terms == grid.num_terms() && l.num_docs == grid.num_docs,
        "the base .lsx geometry disagrees with the source grid"
    );
    Ok(())
}

/// Writes the setting A sidecar of `base` (which must be the verified materialization of `grid`
/// under `cbs`, the same refit). The base file is not modified.
///
/// Returns the sink, the writer's exact component bytes (checked equal to the independent
/// [`HiPricer`] oracle) and the clip statistics.
pub fn build_a<S: Sink>(
    grid: &GridIndex,
    cbs: &TermCodebooks,
    base: &LsxIndex,
    rule: ClipRule,
    sink: S,
) -> Result<(S, ComponentBytes, ClipStats)> {
    rule.validate()?;
    check_base_geometry(grid, base.layout())?;
    ensure!(
        base.num_postings() == grid.num_postings(),
        "the base .lsx posting count disagrees with the source grid"
    );
    let layout = base.layout();
    let eligible = eligible_terms(|t| grid.df(t), grid.num_terms(), rule);
    let outcomes: Vec<(u32, Outcome<TermA>)> = eligible
        .par_iter()
        .map_init(ScratchA::default, |s, &t| {
            clip_a_term(grid, cbs, base, rule, t, s).map(|o| (t, o))
        })
        .collect::<Result<_>>()?;
    let mut stats = ClipStats::new(ClipMode::A, rule, grid.num_terms(), grid.num_postings());
    let clipped = tally(outcomes, &mut stats, |t| t.docs.len() as u64, |t| t.list_df);
    stats.high_bits = layout.bits;

    let params = HiParams {
        mode: ClipMode::A,
        b_high: layout.bits,
        block: layout.block,
        packing: layout.packing,
        p: rule.p,
        l_min: rule.l_min,
        num_docs: layout.num_docs,
        num_terms: layout.num_terms,
        base: base.identity(),
    };
    let terms: Vec<u32> = clipped.iter().map(|t| t.term).collect();
    let mut writer = HiWriter::new(sink, params, &terms)?;
    let mut pricer = HiPricer::new(layout.block, layout.packing, layout.bits);
    let mut ratios = Vec::with_capacity(clipped.len());
    for t in &clipped {
        let points = &cbs.get(t.term).points;
        let (max, cap) = (points[t.max_code as usize], points[t.cap_code as usize]);
        writer.write_term(&t.docs, &t.codes, max, cap)?;
        pricer.add_list(&t.docs, &t.codes);
        ratios.push(f64::from(cap) / f64::from(max));
    }
    let (sink, bytes) = writer.finish()?;
    check_priced(bytes, pricer, &params, clipped.len())?;
    stats.set_ratios(ratios);
    stats.finish(bytes);
    Ok((sink, bytes, stats))
}

fn check_priced(
    actual: ComponentBytes,
    pricer: HiPricer,
    params: &HiParams,
    clipped: usize,
) -> Result<()> {
    let expected = pricer.finish(params.num_terms, clipped as u32);
    ensure!(
        actual == expected,
        "sidecar byte mismatch:\nwriter: {actual:?}\noracle: {expected:?}"
    );
    Ok(())
}

/// Counts reported by [`check_a`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CheckA {
    /// Lists with `df > L_min` in the base.
    pub eligible: u64,
    /// Lists the rule clips (all of which the sidecar must hold).
    pub clipped: u64,
    /// Degenerate eligible lists (which the sidecar must not hold).
    pub degenerate: u64,
    /// High postings compared.
    pub high_postings: u64,
}

/// Decodes a whole list into `(docids, codes)`.
fn read_list(list: index::lsx::List<'_>) -> (Vec<u32>, Vec<u32>) {
    let mut cursor = ListCursor::<false>::new(list);
    let (mut docs, mut codes, mut buf) = (Vec::new(), Vec::new(), Vec::new());
    while cursor.advance_block() != u32::MAX {
        docs.extend_from_slice(cursor.block_docids());
        cursor.decode_codes(&mut buf);
        codes.extend_from_slice(&buf);
    }
    (docs, codes)
}

/// Re-derives setting A from the base alone and requires the sidecar to equal it exactly: the
/// set of clipped terms, each high list's docids and original codes, and the lexicon's `max_value`
/// and `cap_value`. Independent of the builder (it decodes the base lists, applies [`decide`], and
/// compares with the sidecar's own decode), so it also validates a sidecar from another run.
pub fn check_a(base: &LsxIndex, hi: &HiIndex, rule: ClipRule) -> Result<CheckA> {
    rule.validate()?;
    ensure!(hi.mode() == ClipMode::A, "not a setting A sidecar");
    ensure!(
        hi.clip_p() == rule.p && hi.l_min() == rule.l_min,
        "sidecar rule (p = {}, L_min = {}) differs from the expected one",
        hi.clip_p(),
        hi.l_min()
    );
    let layout = base.layout();
    let eligible: Vec<u32> = (0..layout.num_terms)
        .into_par_iter()
        .filter(|&t| u64::from(base.list(t).unwrap().df) > u64::from(rule.l_min))
        .collect();
    let results: Vec<(u32, CheckA)> = eligible
        .par_iter()
        .map(|&t| -> Result<(u32, CheckA)> {
            let list = base.list(t).unwrap();
            let (docs, codes) = read_list(list);
            let points = base.points(t).unwrap();
            let mut counts = vec![0u32; points.len()];
            for &c in &codes {
                counts[c as usize] += 1;
            }
            let mut r = CheckA {
                eligible: 1,
                ..CheckA::default()
            };
            match decide(&counts, rule) {
                Decision::Ineligible => {
                    // Longer than `L_min` but too short for one high posting (`df < p`).
                    ensure!(
                        hi.list(t).is_none(),
                        "term {t}: ineligible but in the sidecar"
                    );
                    r.eligible = 0;
                }
                Decision::Degenerate => {
                    r.degenerate = 1;
                    ensure!(
                        hi.list(t).is_none(),
                        "term {t}: degenerate but in the sidecar"
                    );
                }
                Decision::Clip { cap, high } => {
                    r.clipped = 1;
                    r.high_postings = high;
                    let h = hi.list(t).with_context(|| {
                        format!("term {t}: clipped by the rule, absent from the sidecar")
                    })?;
                    let (hd, hc) = read_list(h.list);
                    let want: Vec<(u32, u32)> = docs
                        .iter()
                        .zip(&codes)
                        .filter(|&(_, &c)| c as usize > cap)
                        .map(|(&d, &c)| (d, c))
                        .collect();
                    ensure!(
                        want.len() as u64 == high
                            && want
                                .iter()
                                .copied()
                                .eq(hd.iter().copied().zip(hc.iter().copied())),
                        "term {t}: high postings differ from the base's codes above the cap"
                    );
                    let max_code = counts.iter().rposition(|&c| c != 0).unwrap();
                    ensure!(
                        h.cap_value.to_bits() == points[cap].to_bits()
                            && h.max_value.to_bits() == points[max_code].to_bits(),
                        "term {t}: lexicon cap/maximum differ from the base codebook points"
                    );
                }
            }
            Ok((t, r))
        })
        .collect::<Result<_>>()?;
    let mut total = CheckA::default();
    for (_, r) in &results {
        total.eligible += r.eligible;
        total.clipped += r.clipped;
        total.degenerate += r.degenerate;
        total.high_postings += r.high_postings;
    }
    ensure!(
        u64::from(hi.num_clipped()) == total.clipped,
        "sidecar holds {} lists but the rule clips {}",
        hi.num_clipped(),
        total.clipped
    );
    Ok(total)
}

// ---------------------------------------------------------------------------------------------
// Setting B
// ---------------------------------------------------------------------------------------------

/// One clipped term of setting B: residual high postings above the native cap.
#[derive(Clone, Debug, PartialEq)]
pub struct HighTermB {
    /// Term id.
    pub term: u32,
    /// Native cap value `c_t = v_(m+1)`.
    pub cap: f32,
    /// Native maximum value of the list before clipping.
    pub orig_max: f32,
    /// `R_t`: the largest residual, `orig_max - cap` rounded to the nearest `f32`.
    pub max_residual: f32,
    /// Documents with `v > c_t`, ascending.
    pub docs: Vec<u32>,
    /// `(v - c_t)` per high posting (computed in `f64`, rounded to the nearest `f32`, `> 0`).
    pub residuals: Vec<f32>,
    /// Postings of the whole (low) list.
    pub list_df: u64,
}

/// Result of [`clip_grid_in_place`].
#[derive(Clone, Debug, Default)]
pub struct HighListsB {
    /// The clipped terms, ascending.
    pub terms: Vec<HighTermB>,
    /// Rule statistics (the sidecar fields are filled by [`write_b_sidecar`]).
    pub stats: ClipStats,
}

struct ClippedLevel {
    term: u32,
    cap_level: usize,
    high: HighTermB,
}

fn clip_b_term(grid: &GridIndex, rule: ClipRule, t: u32) -> Result<Outcome<ClippedLevel>> {
    let (docs, levels) = grid.list(t);
    let df = docs.len() as u64;
    if df <= u64::from(rule.l_min) {
        return Ok(Outcome::Ineligible);
    }
    let values = grid.term_values(t);
    let mut counts = vec![0u32; values.len()];
    for &l in levels {
        counts[l as usize] += 1;
    }
    match decide(&counts, rule) {
        Decision::Ineligible => Ok(Outcome::Ineligible),
        Decision::Degenerate => Ok(Outcome::Degenerate { df }),
        Decision::Clip { cap, high } => {
            let c = values[cap];
            // One residual per distinct level above the cap, in f64 then rounded to f32.
            let residual = |v: f32| -> Result<f32> {
                let r = (f64::from(v) - f64::from(c)) as f32;
                ensure!(
                    r.is_finite() && r > 0.0,
                    "term {t}: residual of {v} over cap {c} is not a positive f32"
                );
                Ok(r)
            };
            let per_level: Vec<f32> = values[cap + 1..]
                .iter()
                .map(|&v| residual(v))
                .collect::<Result<_>>()?;
            let mut hd = Vec::with_capacity(high as usize);
            let mut hr = Vec::with_capacity(high as usize);
            for (&d, &l) in docs.iter().zip(levels) {
                if l as usize > cap {
                    hd.push(d);
                    hr.push(per_level[l as usize - cap - 1]);
                }
            }
            ensure!(hd.len() as u64 == high, "term {t}: high count mismatch");
            Ok(Outcome::Clipped(ClippedLevel {
                term: t,
                cap_level: cap,
                high: HighTermB {
                    term: t,
                    cap: c,
                    orig_max: *values.last().unwrap(),
                    max_residual: *per_level.last().unwrap(),
                    docs: hd,
                    residuals: hr,
                    list_df: df,
                },
            }))
        }
    }
}

/// Setting B step 1: collects every clipped term's high list (docids and residuals) and then
/// builds the *low grid in place*: each clipped term's value table is truncated at its cap and
/// its levels are remapped with `min(level, level(c_t))`. The posting docids are untouched (the
/// low list keeps every posting), so nothing is copied but the (at most `1/p`) high postings.
/// Afterwards `grid` satisfies [`GridIndex::validate`] and equals a grid freshly built from the
/// raw weights capped at `c_t`.
pub fn clip_grid_in_place(grid: &mut GridIndex, rule: ClipRule) -> Result<HighListsB> {
    rule.validate()?;
    let eligible = eligible_terms(|t| grid.df(t), grid.num_terms(), rule);
    let outcomes: Vec<(u32, Outcome<ClippedLevel>)> = eligible
        .par_iter()
        .map(|&t| clip_b_term(grid, rule, t).map(|o| (t, o)))
        .collect::<Result<_>>()?;
    let mut stats = ClipStats::new(ClipMode::B, rule, grid.num_terms(), grid.num_postings());
    let clipped = tally(
        outcomes,
        &mut stats,
        |c| c.high.docs.len() as u64,
        |c| c.high.list_df,
    );

    // Remap levels in place.
    for c in &clipped {
        let (lo, hi) = (
            grid.offsets[c.term as usize] as usize,
            grid.offsets[c.term as usize + 1] as usize,
        );
        let cap = c.cap_level as u16;
        for l in &mut grid.levels[lo..hi] {
            *l = (*l).min(cap);
        }
    }
    // Truncate the value tables, compacting `values` forward (never reading ahead of a write).
    let mut new_offsets = Vec::with_capacity(grid.value_offsets.len());
    new_offsets.push(0u64);
    let mut write = 0usize;
    let mut next = clipped.iter().peekable();
    for t in 0..grid.num_terms() {
        let (lo, hi) = (
            grid.value_offsets[t as usize] as usize,
            grid.value_offsets[t as usize + 1] as usize,
        );
        let len = match next.peek() {
            Some(c) if c.term == t => {
                let len = c.cap_level + 1;
                next.next();
                len
            }
            _ => hi - lo,
        };
        grid.values.copy_within(lo..lo + len, write);
        write += len;
        new_offsets.push(write as u64);
    }
    grid.values.truncate(write);
    grid.value_offsets = new_offsets;
    Ok(HighListsB {
        terms: clipped.into_iter().map(|c| c.high).collect(),
        stats,
    })
}

/// Parameters of the setting B sidecar.
#[derive(Clone, Copy, Debug)]
pub struct BOptions {
    /// The clipping rule used by [`clip_grid_in_place`].
    pub rule: ClipRule,
    /// Residual code width (8 in the spec).
    pub b_high: u8,
    /// Width of the low base's codebooks (reported only).
    pub low_bits: u32,
}

/// Setting B step 2: writes the residual sidecar for the low base `base` (the materialization of
/// the capped `grid` under the refitted `cbs`), with `b_high`-bit implied linear codes
/// (8 in the paper-style runs). Also measures the *overshoot*: postings of clipped lists whose low
/// reconstruction exceeds the cap `c_t` (the global fallback codebook can reconstruct above a
/// term's cap).
pub fn write_b_sidecar<S: Sink>(
    grid: &GridIndex,
    cbs: &TermCodebooks,
    base: BaseRef,
    high: &HighListsB,
    opts: BOptions,
    sink: S,
) -> Result<(S, ComponentBytes, ClipStats)> {
    let BOptions {
        rule,
        b_high,
        low_bits,
    } = opts;
    rule.validate()?;
    check_base_geometry(grid, base.layout)?;
    let layout = base.layout;
    let (terms, mut stats) = (&high.terms, high.stats.clone());
    stats.low_bits = Some(low_bits);
    stats.high_bits = b_high;
    let params = HiParams {
        mode: ClipMode::B,
        b_high,
        block: layout.block,
        packing: layout.packing,
        p: rule.p,
        l_min: rule.l_min,
        num_docs: layout.num_docs,
        num_terms: layout.num_terms,
        base: base.identity,
    };
    let ids: Vec<u32> = terms.iter().map(|t| t.term).collect();
    let mut writer = HiWriter::new(sink, params, &ids)?;
    let mut pricer = HiPricer::new(layout.block, layout.packing, b_high);
    let mut ratios = Vec::with_capacity(terms.len());
    let (mut over_postings, mut over_terms) = (0u64, 0u64);
    let (mut table, mut codes) = (Vec::new(), Vec::new());
    for t in terms {
        let cb = implied_linear(t.max_residual, b_high.into())
            .with_context(|| format!("term {}: residual codebook", t.term))?;
        codes.clear();
        codes.extend(t.residuals.iter().map(|&r| cb.encode(r)));
        ensure!(
            cb.points[cb.num_points() - 1].to_bits() == t.max_residual.to_bits(),
            "term {}: implied-linear top point differs from R",
            t.term
        );
        writer.write_term(&t.docs, &codes, t.max_residual, t.cap)?;
        pricer.add_list(&t.docs, &codes);

        // Low-side statistics: overshoot and UB_low / UB_orig.
        let low = cbs.get(t.term);
        low.encode_sorted(grid.term_values(t.term), &mut table);
        let recon = |level: u16| low.points[table[level as usize] as usize];
        let top = (grid.term_values(t.term).len() - 1) as u16;
        // The reconstruction is monotone in the level, so nothing overshoots when the top level
        // does not: skip the scan over the list.
        let over = if recon(top) > t.cap {
            let (_, levels) = grid.list(t.term);
            levels.iter().filter(|&&l| recon(l) > t.cap).count() as u64
        } else {
            0
        };
        over_postings += over;
        over_terms += u64::from(over > 0);
        ratios.push(f64::from(recon(top)) / f64::from(t.orig_max));
    }
    let (sink, bytes) = writer.finish()?;
    check_priced(bytes, pricer, &params, terms.len())?;
    stats.overshoot_postings = Some(over_postings);
    stats.overshoot_terms = Some(over_terms);
    stats.overshoot_share_of_clipped_lists =
        Some(over_postings as f64 / stats.clipped_list_postings.max(1) as f64);
    stats.set_ratios(ratios);
    stats.finish(bytes);
    Ok((sink, bytes, stats))
}

#[cfg(test)]
mod tests;
