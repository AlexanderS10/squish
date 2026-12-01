//! Exact, posting-weighted reconstruction / saturation / entropy statistics (spec section 6.3).
//!
//! Everything is summed over the **per-term** histograms with the codebook that term actually
//! uses ([`TermCodebooks::get`]), by one monotone walk over each term's sorted values
//! (O(sum |V_t|) per config). Per-term partial sums are accumulated in term order inside fixed
//! term groups ([`index::term_groups`]) and the groups are combined in group order, so the
//! result is bitwise reproducible regardless of thread count.

use crate::config::TermCodebooks;
use crate::hist::{TermCounts, term_hist};
use common::TermId;
use index::{GridIndex, term_groups};
use rayon::prelude::*;
use serde::Serialize;

/// Relative-error statistics restricted to `w >= REL_MAE_FRACTION * global max`.
pub const REL_MAE_FRACTION: f64 = 1e-2;

/// Reconstruction error statistics of one config, over all postings.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ErrorStats {
    /// Number of postings measured.
    pub postings: u64,
    /// Share of postings with `w < f`; `None` for families without a floor.
    pub sat_low: Option<f64>,
    /// Share of postings with `w < r_0` of the codebook used.
    pub below_r0: f64,
    /// Share of postings with `w > r_max` of the codebook used.
    pub above_rmax: f64,
    /// `sqrt(E[(r - w)^2])`.
    pub rmse: f64,
    /// `E[|r - w| / w]` (dominated by sub-1e-3 SPLADE weights).
    pub rel_mae: f64,
    /// `rel_mae` restricted to postings with `w >= 1e-2 * global max`; `None` (JSON `null`) if no
    /// posting passes the cut-off (only an empty index).
    pub rel_mae_ge_f: Option<f64>,
    /// `max |r - w|` over all postings.
    pub max_abs: f64,
    /// `(sum r - sum w) / sum w`.
    pub mass_bias: f64,
    /// `sqrt(E[w^2 (r - w)^2] / E[w^2])`.
    pub impact_weighted_rmse: f64,
    /// Entropy (bits) of the code distribution over all postings: a reference for a coder that
    /// knows nothing else.
    pub h_code: f64,
    /// `H(code | term)` in bits: a reference for a coder conditioned on the term only.
    pub h_code_given_term: f64,
}

/// Per-group partial sums (all `f64` sums are accumulated in term order within the group).
struct Partial {
    n: u64,
    n_sat: u64,
    n_below: u64,
    n_above: u64,
    n_ge: u64,
    sum_sq: f64,
    sum_rel: f64,
    sum_rel_ge: f64,
    max_abs: f64,
    /// `sum c * (r - w)`, accumulated directly (never as `sum r - sum w`, which cancels).
    sum_e: f64,
    sum_w: f64,
    sum_w2e2: f64,
    sum_w2: f64,
    /// `sum_t sum_code run * log2(df_t / run)`: the numerator of `H(code | term)`.
    cond_bits: f64,
    code_counts: [u64; 256],
}

impl Partial {
    fn new() -> Self {
        Self {
            n: 0,
            n_sat: 0,
            n_below: 0,
            n_above: 0,
            n_ge: 0,
            sum_sq: 0.0,
            sum_rel: 0.0,
            sum_rel_ge: 0.0,
            max_abs: 0.0,
            sum_e: 0.0,
            sum_w: 0.0,
            sum_w2e2: 0.0,
            sum_w2: 0.0,
            cond_bits: 0.0,
            code_counts: [0; 256],
        }
    }
}

/// Largest value stored in the grid: the maximum of each term's last (largest) table entry,
/// O(V). Compute it once per model and pass it to [`error_stats_with_max`].
pub fn global_max(grid: &GridIndex) -> f32 {
    (0..grid.num_terms())
        .into_par_iter()
        .filter_map(|t| grid.term_values(t).last().copied())
        .reduce(|| 0.0f32, f32::max)
}

/// Computes [`ErrorStats`] for the codebooks `cbs`; see [`error_stats_with_max`]. Recomputes
/// [`global_max`] (O(V)) on every call.
pub fn error_stats(
    grid: &GridIndex,
    counts: &TermCounts,
    cbs: &TermCodebooks,
    floor: Option<f32>,
) -> ErrorStats {
    error_stats_with_max(grid, counts, cbs, floor, global_max(grid))
}

/// Computes [`ErrorStats`] for the codebooks `cbs`. `floor` is the config's floor `f` (from
/// [`crate::config::ConfigFitReport::floor`]); `None` leaves `sat_low` as `None`. `gmax` is the
/// global maximum impact ([`global_max`]), the reference of the `rel_mae_ge_f` cut-off.
pub fn error_stats_with_max(
    grid: &GridIndex,
    counts: &TermCounts,
    cbs: &TermCodebooks,
    floor: Option<f32>,
    gmax: f32,
) -> ErrorStats {
    let gmax = gmax as f64;
    let rel_cut = REL_MAE_FRACTION * gmax;
    let groups = term_groups(&grid.offsets, 1 << 20, 1 << 16);
    let partials: Vec<Partial> = groups
        .par_iter()
        .map(|g| {
            let mut p = Partial::new();
            let mut codes: Vec<u8> = Vec::new();
            for t in g.clone() {
                let t = t as TermId;
                let th = term_hist(grid, counts, t);
                if th.values.is_empty() {
                    continue;
                }
                let cb = cbs.get(t);
                cb.encode_sorted(th.values, &mut codes);
                let df = grid.df(t);
                let (r0, rmax) = (cb.points[0], cb.points[cb.points.len() - 1]);
                let mut run_code = codes[0];
                let mut run = 0u64;
                for ((&v, &c32), &code) in th.values.iter().zip(th.counts).zip(&codes) {
                    let c = c32 as u64;
                    let cf = c as f64;
                    let (w, r) = (v as f64, cb.decode(code) as f64);
                    let e = r - w;
                    p.n += c;
                    if floor.is_some_and(|f| v < f) {
                        p.n_sat += c;
                    }
                    if v < r0 {
                        p.n_below += c;
                    }
                    if v > rmax {
                        p.n_above += c;
                    }
                    p.sum_sq += cf * e * e;
                    let rel = e.abs() / w;
                    p.sum_rel += cf * rel;
                    if w >= rel_cut {
                        p.n_ge += c;
                        p.sum_rel_ge += cf * rel;
                    }
                    p.max_abs = p.max_abs.max(e.abs());
                    p.sum_e += cf * e;
                    p.sum_w += cf * w;
                    p.sum_w2e2 += cf * w * w * e * e;
                    p.sum_w2 += cf * w * w;
                    p.code_counts[code as usize] += c;
                    // Runs of equal codes (codes are non-decreasing along the sorted values).
                    if code != run_code {
                        p.cond_bits += run as f64 * (df as f64 / run as f64).log2();
                        run_code = code;
                        run = 0;
                    }
                    run += c;
                }
                p.cond_bits += run as f64 * (df as f64 / run as f64).log2();
            }
            p
        })
        .collect();

    let mut tot = Partial::new();
    for p in &partials {
        tot.n += p.n;
        tot.n_sat += p.n_sat;
        tot.n_below += p.n_below;
        tot.n_above += p.n_above;
        tot.n_ge += p.n_ge;
        tot.sum_sq += p.sum_sq;
        tot.sum_rel += p.sum_rel;
        tot.sum_rel_ge += p.sum_rel_ge;
        tot.max_abs = tot.max_abs.max(p.max_abs);
        tot.sum_e += p.sum_e;
        tot.sum_w += p.sum_w;
        tot.sum_w2e2 += p.sum_w2e2;
        tot.sum_w2 += p.sum_w2;
        tot.cond_bits += p.cond_bits;
        for (a, b) in tot.code_counts.iter_mut().zip(&p.code_counts) {
            *a += b;
        }
    }
    let n = tot.n as f64;
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let mut h_code = 0.0f64;
    for &c in tot.code_counts.iter().filter(|&&c| c > 0) {
        h_code += c as f64 * (n / c as f64).log2();
    }
    ErrorStats {
        postings: tot.n,
        sat_low: floor.map(|_| ratio(tot.n_sat as f64, n)),
        below_r0: ratio(tot.n_below as f64, n),
        above_rmax: ratio(tot.n_above as f64, n),
        rmse: ratio(tot.sum_sq, n).sqrt(),
        rel_mae: ratio(tot.sum_rel, n),
        rel_mae_ge_f: (tot.n_ge > 0).then(|| tot.sum_rel_ge / tot.n_ge as f64),
        max_abs: tot.max_abs,
        mass_bias: ratio(tot.sum_e, tot.sum_w),
        impact_weighted_rmse: ratio(tot.sum_w2e2, tot.sum_w2).sqrt(),
        h_code: ratio(h_code, n),
        h_code_given_term: ratio(tot.cond_bits, n),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{FamilyKind, QuantConfig, Scope, fit_config};
    use crate::hist::global_hist;
    use crate::testutil::*;

    /// Brute force over the raw postings, straight from the section 6.3 definitions.
    fn brute(
        grid: &GridIndex,
        inv: &index::InvertedIndex,
        cbs: &TermCodebooks,
        floor: Option<f32>,
    ) -> ErrorStats {
        let gmax = inv.weights.iter().copied().fold(0.0f32, f32::max) as f64;
        let mut n = 0u64;
        let (mut sat, mut below, mut above, mut n_ge) = (0u64, 0u64, 0u64, 0u64);
        let (mut sq, mut rel, mut rel_ge, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut se, mut sw, mut w2e2, mut w2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut code_counts = vec![0u64; 256];
        let mut term_code_counts: Vec<Vec<u64>> = Vec::new();
        for t in 0..grid.num_terms() {
            let cb = cbs.get(t);
            let (_, ws) = inv.list(t);
            let mut tc = vec![0u64; 256];
            for &x in ws {
                let code = cb.encode(x);
                let (w, r) = (x as f64, cb.decode(code) as f64);
                n += 1;
                sat += u64::from(floor.is_some_and(|f| x < f));
                below += u64::from(x < cb.points[0]);
                above += u64::from(x > *cb.points.last().unwrap());
                sq += (r - w) * (r - w);
                rel += (r - w).abs() / w;
                if w >= REL_MAE_FRACTION * gmax {
                    n_ge += 1;
                    rel_ge += (r - w).abs() / w;
                }
                max_abs = max_abs.max((r - w).abs());
                se += r - w;
                sw += w;
                w2e2 += w * w * (r - w) * (r - w);
                w2 += w * w;
                code_counts[code as usize] += 1;
                tc[code as usize] += 1;
            }
            term_code_counts.push(tc);
        }
        let nf = n as f64;
        let entropy = |counts: &[u64]| -> f64 {
            let tot: u64 = counts.iter().sum();
            counts
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| -(c as f64 / tot as f64) * (c as f64 / tot as f64).log2())
                .sum()
        };
        let h_cond: f64 = term_code_counts
            .iter()
            .filter(|tc| tc.iter().sum::<u64>() > 0)
            .map(|tc| tc.iter().sum::<u64>() as f64 / nf * entropy(tc))
            .sum();
        ErrorStats {
            postings: n,
            sat_low: floor.map(|_| sat as f64 / nf),
            below_r0: below as f64 / nf,
            above_rmax: above as f64 / nf,
            rmse: (sq / nf).sqrt(),
            rel_mae: rel / nf,
            rel_mae_ge_f: (n_ge > 0).then(|| rel_ge / n_ge as f64),
            max_abs,
            mass_bias: se / sw,
            impact_weighted_rmse: (w2e2 / w2).sqrt(),
            h_code: entropy(&code_counts),
            h_code_given_term: h_cond,
        }
    }

    fn close(a: f64, b: f64, what: &str) {
        let tol = 1e-9 * a.abs().max(b.abs()).max(1e-12);
        assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
    }

    fn assert_stats_match(got: &ErrorStats, want: &ErrorStats, ctx: &str) {
        assert_eq!(got.postings, want.postings, "{ctx}");
        assert_eq!(got.sat_low.is_some(), want.sat_low.is_some(), "{ctx}");
        if let (Some(a), Some(b)) = (got.sat_low, want.sat_low) {
            assert_eq!(a, b, "{ctx} sat_low");
        }
        assert_eq!(got.below_r0, want.below_r0, "{ctx}");
        assert_eq!(got.above_rmax, want.above_rmax, "{ctx}");
        assert_eq!(got.max_abs, want.max_abs, "{ctx} max_abs");
        match (got.rel_mae_ge_f, want.rel_mae_ge_f) {
            (Some(a), Some(b)) => close(a, b, &format!("{ctx} rel_mae_ge_f")),
            (a, b) => assert_eq!(a, b, "{ctx} rel_mae_ge_f"),
        }
        for (a, b, name) in [
            (got.rmse, want.rmse, "rmse"),
            (got.rel_mae, want.rel_mae, "rel_mae"),
            (got.mass_bias, want.mass_bias, "mass_bias"),
            (
                got.impact_weighted_rmse,
                want.impact_weighted_rmse,
                "iw_rmse",
            ),
            (got.h_code, want.h_code, "h_code"),
            (got.h_code_given_term, want.h_code_given_term, "h_code|term"),
        ] {
            close(a, b, &format!("{ctx} {name}"));
        }
    }

    #[test]
    fn matches_brute_force_on_a_toy_index() {
        let (grid, inv) = toy_grid(51, 4000, 30);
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
                "lin-raw",
                FamilyKind::LinRaw,
                3,
                None,
                None,
                Scope::Global,
                None,
            ),
            mk(
                "lin-floor",
                FamilyKind::LinFloor,
                4,
                Some(10.0),
                None,
                Scope::Global,
                None,
            ),
            mk(
                "log",
                FamilyKind::Log,
                4,
                Some(5.0),
                None,
                Scope::Global,
                None,
            ),
            mk(
                "log0",
                FamilyKind::Log,
                3,
                Some(0.0),
                None,
                Scope::Global,
                None,
            ),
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
                "quant",
                FamilyKind::Quantile,
                5,
                None,
                None,
                Scope::Global,
                None,
            ),
            mk(
                "km-pt",
                FamilyKind::KMeans,
                3,
                None,
                Some(2),
                Scope::PerTerm,
                Some(200),
            ),
            mk(
                "lin-pt",
                FamilyKind::LinRaw,
                4,
                None,
                None,
                Scope::PerTerm,
                Some(50),
            ),
            mk(
                "quant-pt",
                FamilyKind::Quantile,
                3,
                None,
                None,
                Scope::PerTerm,
                Some(100),
            ),
            mk(
                "km-big",
                FamilyKind::KMeans,
                8,
                None,
                Some(0),
                Scope::Global,
                None,
            ),
        ];
        for cfg in &cfgs {
            let (cbs, rep) = fit_config(&grid, &counts, &global, cfg).unwrap();
            let got = error_stats(&grid, &counts, &cbs, rep.floor);
            let want = brute(&grid, &inv, &cbs, rep.floor);
            assert_stats_match(&got, &want, &cfg.id);
            assert_eq!(got.sat_low.is_some(), rep.floor.is_some());
            if cfg.id == "km-pt" {
                assert!(rep.pt_codebooks > 0 && rep.pt_codebooks < 30);
            }
        }
    }

    #[test]
    fn exact_grid_has_zero_error_and_known_entropy() {
        // 4 distinct values only -> kmeans b=3 is the exact grid.
        let docs: Vec<Vec<(u32, f32)>> = (0..64)
            .map(|d| vec![(0, [1.0, 2.0, 2.0, 4.0][d % 4]), (1, [0.5, 8.0][d % 2])])
            .collect();
        let inv = index::invert(&index::ForwardCsr::from_docs(&docs, 2));
        let grid = GridIndex::from_inverted(inv.clone()).unwrap();
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let cfg = QuantConfig {
            id: "km".into(),
            family: FamilyKind::KMeans,
            b: 3,
            q: None,
            p: Some(1),
            scope: Scope::Global,
            pt_min_df: None,
        };
        let (cbs, rep) = fit_config(&grid, &counts, &global, &cfg).unwrap();
        let s = error_stats(&grid, &counts, &cbs, rep.floor);
        assert_eq!(
            (s.rmse, s.max_abs, s.rel_mae, s.mass_bias),
            (0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!((s.below_r0, s.above_rmax), (0.0, 0.0));
        assert!(s.sat_low.is_none());
        // Global values {0.5,1,2,4,8} with counts {32,16,32,16,32}: H(code) over 128 postings.
        let cnt = [32.0f64, 16.0, 32.0, 16.0, 32.0];
        let h: f64 = cnt.iter().map(|c| -(c / 128.0) * (c / 128.0).log2()).sum();
        close(s.h_code, h, "h_code");
        // Conditioned on the term: term 0 has {1:16, 2:32, 4:16} (1.5 bits), term 1 {0.5:32, 8:32} (1 bit).
        close(s.h_code_given_term, 0.5 * 1.5 + 0.5 * 1.0, "h|term");
        assert_stats_match(&s, &brute(&grid, &inv, &cbs, None), "exact");
    }

    #[test]
    fn deterministic_across_calls() {
        let (grid, _) = toy_grid(52, 3000, 20);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let cfg = QuantConfig {
            id: "x".into(),
            family: FamilyKind::LinFloor,
            b: 4,
            q: Some(5.0),
            p: None,
            scope: Scope::Global,
            pt_min_df: None,
        };
        let (cbs, rep) = fit_config(&grid, &counts, &global, &cfg).unwrap();
        let a = error_stats(&grid, &counts, &cbs, rep.floor);
        let b = error_stats(&grid, &counts, &cbs, rep.floor);
        assert_eq!(a, b);
        assert!(a.sat_low.unwrap() > 0.0 && a.below_r0 > 0.0);
    }

    #[test]
    fn mass_bias_does_not_cancel() {
        // 128 weights of 1.0 reconstructed exactly plus one 2^-24 reconstructed one ulp higher:
        // sum r - sum w would round to 0, the direct sum of (r - w) is 2^-47.
        let tiny = 2f32.powi(-24);
        let rows: Vec<Vec<(u32, f32)>> = (0..129)
            .map(|d| vec![(0, if d < 128 { 1.0 } else { tiny })])
            .collect();
        let inv = index::invert(&index::ForwardCsr::from_docs(&rows, 1));
        let grid = GridIndex::from_inverted(inv.clone()).unwrap();
        let counts = TermCounts::build(&grid);
        let cb = crate::codebook::Codebook::from_points(
            vec![tiny.next_up(), 1.0],
            crate::codebook::Midpoint::Arithmetic,
        )
        .unwrap();
        let cbs = TermCodebooks::global_only(cb);
        let s = error_stats(&grid, &counts, &cbs, None);
        let want = 2f64.powi(-47) / (128.0 + 2f64.powi(-24));
        assert!(s.mass_bias > 0.0, "{}", s.mass_bias);
        assert!(
            (s.mass_bias - want).abs() <= 1e-12 * want,
            "{} vs {want}",
            s.mass_bias
        );
        assert!((s.mass_bias - 5.55e-17).abs() < 1e-18);
        let b = brute(&grid, &inv, &cbs, None);
        assert!((b.mass_bias - want).abs() <= 1e-12 * want);
    }

    #[test]
    fn bitwise_reproducible_across_thread_counts_and_groups() {
        // 140k terms > 2 groups of at most 65,536 terms each.
        let (grid, _) = toy_grid(53, 20_000, 140_000);
        assert!(index::term_groups(&grid.offsets, 1 << 20, 1 << 16).len() >= 3);
        let counts = TermCounts::build(&grid);
        let global = global_hist(&grid, &counts);
        let cfg = QuantConfig {
            id: "x".into(),
            family: FamilyKind::LinFloor,
            b: 4,
            q: Some(5.0),
            p: None,
            scope: Scope::Global,
            pt_min_df: None,
        };
        let (cbs, rep) = fit_config(&grid, &counts, &global, &cfg).unwrap();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| error_stats(&grid, &counts, &cbs, rep.floor))
        };
        let (a, b, c) = (run(1), run(3), run(7));
        for other in [&b, &c] {
            assert_eq!(a.postings, other.postings);
            assert_eq!(
                a.rel_mae_ge_f.map(f64::to_bits),
                other.rel_mae_ge_f.map(f64::to_bits)
            );
            for (x, y) in [
                (a.rmse, other.rmse),
                (a.rel_mae, other.rel_mae),
                (a.mass_bias, other.mass_bias),
                (a.impact_weighted_rmse, other.impact_weighted_rmse),
                (a.h_code, other.h_code),
                (a.h_code_given_term, other.h_code_given_term),
                (a.max_abs, other.max_abs),
            ] {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        assert_eq!(a, b);
        // the parameterised entry point agrees with the convenience wrapper
        assert_eq!(
            a,
            error_stats_with_max(&grid, &counts, &cbs, rep.floor, global_max(&grid))
        );
        assert_eq!(global_max(&grid), global.max());
    }

    #[test]
    fn rel_mae_ge_f_is_null_when_nothing_passes_the_cutoff() {
        // An index without postings: no posting can pass, so the statistic is absent, not 0.
        let grid = GridIndex::from_inverted(index::invert(&index::ForwardCsr::from_docs(
            &[vec![], vec![]],
            3,
        )))
        .unwrap();
        let counts = TermCounts::build(&grid);
        let cb = crate::codebook::Codebook::new(vec![1.0], vec![]).unwrap();
        let s = error_stats(&grid, &counts, &TermCodebooks::global_only(cb), None);
        assert_eq!(s.postings, 0);
        assert_eq!(s.rel_mae_ge_f, None);
        assert!(
            serde_json::to_string(&s)
                .unwrap()
                .contains("\"rel_mae_ge_f\":null")
        );
        // with postings the max itself always passes, so it is present
        let (g, _) = toy_grid(54, 500, 6);
        let c = TermCounts::build(&g);
        let gh = global_hist(&g, &c);
        let cb = crate::codebook::Codebook::from_points(
            vec![gh.min(), gh.max()],
            crate::codebook::Midpoint::Arithmetic,
        )
        .unwrap();
        let s = error_stats(&g, &c, &TermCodebooks::global_only(cb), None);
        assert!(s.rel_mae_ge_f.is_some());
    }
}
