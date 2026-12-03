//! Clipped layouts: MaxScore (every order, primed or not) must equal exhaustive search, and setting A
//! must equal the *unclipped* base bit for bit.

use super::*;
use crate::fixed::{choose_scale, scaled};
use crate::lsx_engine::{Algo, Searcher};
use crate::lsx_search::Order;
use common::tmp::TempDir;
use index::lsx::{FileSink, HiIndex, Identity, hi_verify, verify};
use index::{ForwardCsr, GridIndex, invert};
use quantize::clip::{
    BOptions, BaseRef, ClipRule, build_a, check_a, clip_grid_in_place, write_b_sidecar,
};
use quantize::materialize::Materialize;
use quantize::{FamilyKind, QuantConfig, Scope, TermCounts, fit_config, global_hist};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

const TERMS: u32 = 12;
const DOCS: usize = 4000;

/// Heavy-tailed weights (squared exponential draws, so the few largest values are rare and
/// clipping is not degenerate), rounded to multiples of `step` (a coarse step makes ties).
fn grid(seed: u64, step: f64) -> GridIndex {
    grid_without(seed, step, None)
}

/// [`grid`] where term `empty` (if any) has no postings at all (an empty list in the vocabulary).
fn grid_without(seed: u64, step: f64, empty: Option<u32>) -> GridIndex {
    let mut rng = Rng(seed | 1);
    let rows: Vec<Vec<(u32, f32)>> = (0..DOCS)
        .map(|_| {
            let mut row: Vec<(u32, f32)> = Vec::new();
            for _ in 0..(2 + rng.next() % 12) {
                let t = (rng.next() % TERMS as u64).min(rng.next() % TERMS as u64) as u32;
                if Some(t) != empty && row.iter().all(|&(x, _)| x != t) {
                    let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
                    let e = -(1.0 - u).ln();
                    let v = e * e * 0.8 * f64::from(1 + t % 3);
                    let w = (0.05 + (v / step).round() * step) as f32;
                    row.push((t, w));
                }
            }
            row
        })
        .collect();
    GridIndex::from_inverted(invert(&ForwardCsr::from_docs(&rows, TERMS))).unwrap()
}

fn config(b: u32) -> QuantConfig {
    config_min_df(b, 150)
}

/// Per-term k-means whose lists with fewer than `pt_min_df` postings use the global codebook.
fn config_min_df(b: u32, pt_min_df: u64) -> QuantConfig {
    QuantConfig {
        id: format!("kmeans-pt-p2-b{b}"),
        family: FamilyKind::KMeans,
        b,
        q: None,
        p: Some(2),
        scope: Scope::PerTerm,
        pt_min_df: Some(pt_min_df),
    }
}

fn fit(grid: &GridIndex, cfg: &QuantConfig) -> quantize::TermCodebooks {
    let counts = TermCounts::build(grid);
    fit_config(grid, &counts, &global_hist(grid, &counts), cfg)
        .unwrap()
        .0
}

/// A verified base and sidecar on disk.
struct Layout2 {
    _dir: TempDir,
    base: LsxIndex,
    hi: HiIndex,
}

fn open_a(seed: u64, b: u32, block: u16, packing: index::lsx::Packing, step: f64) -> Layout2 {
    open_a_with(
        grid(seed, step),
        &config(b),
        ClipRule::PAPER,
        block,
        packing,
    )
}

fn open_a_with(
    grid: GridIndex,
    cfg: &QuantConfig,
    rule: ClipRule,
    block: u16,
    packing: index::lsx::Packing,
) -> Layout2 {
    let dir = TempDir::new("clip-q-a");
    let cbs = fit(&grid, cfg);
    let opts = Materialize::for_config(cfg, block, 0).unwrap();
    let path = dir.path().join("base.lsx");
    opts.write(&grid, &cbs, packing, FileSink::create(&path).unwrap())
        .unwrap();
    let base = verify(&path).unwrap();
    let hi_path = dir.path().join("base.hi");
    build_a(
        &grid,
        &cbs,
        &base,
        rule,
        FileSink::create(&hi_path).unwrap(),
    )
    .unwrap();
    let hi = hi_verify(&hi_path, &base, &|b, h| check_a(b, h, rule).map(|_| ())).unwrap();
    assert!(hi.num_clipped() > 2, "{} clipped", hi.num_clipped());
    Layout2 {
        _dir: dir,
        base,
        hi,
    }
}

fn open_b(seed: u64, b: u32, block: u16, packing: index::lsx::Packing, step: f64) -> Layout2 {
    open_b_with(
        grid(seed, step),
        &config(b),
        ClipRule::PAPER,
        block,
        packing,
    )
    .0
}

/// A setting B layout (and the clip statistics of its sidecar).
fn open_b_with(
    mut grid: GridIndex,
    cfg: &QuantConfig,
    rule: ClipRule,
    block: u16,
    packing: index::lsx::Packing,
) -> (Layout2, quantize::clip::ClipStats) {
    let dir = TempDir::new("clip-q-b");
    let high = clip_grid_in_place(&mut grid, rule).unwrap();
    let b = cfg.b;
    let cbs = fit(&grid, cfg);
    let opts = Materialize::for_config(cfg, block, 0).unwrap();
    let path = dir.path().join("low.lsx");
    let (_, _, identity): (_, _, Identity) = opts
        .write_identified(&grid, &cbs, packing, FileSink::create(&path).unwrap())
        .unwrap();
    let base = verify(&path).unwrap();
    let hi_path = dir.path().join("low.hi");
    let (_, _, stats) = write_b_sidecar(
        &grid,
        &cbs,
        BaseRef {
            layout: opts.layout(&grid, packing),
            identity,
        },
        &high,
        BOptions {
            rule,
            b_high: 8,
            low_bits: b,
        },
        FileSink::create(&hi_path).unwrap(),
    )
    .unwrap();
    let hi = hi_verify(&hi_path, &base, &|_, _| Ok(())).unwrap();
    assert!(hi.num_clipped() > 2);
    (
        Layout2 {
            _dir: dir,
            base,
            hi,
        },
        stats,
    )
}

fn queries(seed: u64, n: usize, tie_heavy: bool) -> Vec<Vec<(TermId, f32)>> {
    let mut rng = Rng(seed | 1);
    (0..n)
        .map(|i| {
            let len = match i % 4 {
                0 => 1,
                1 => 2 + (rng.next() % 3) as usize,
                _ => 3 + (rng.next() % TERMS as u64) as usize,
            };
            let mut terms: Vec<TermId> = (0..len)
                .map(|_| (rng.next() % (TERMS as u64 + 2)) as u32)
                .collect();
            terms.sort_unstable();
            terms.dedup();
            terms
                .into_iter()
                .map(|t| {
                    let w = if tie_heavy {
                        1.0
                    } else {
                        0.1 + (rng.next() % 1000) as f32 / 120.0
                    };
                    (t, w)
                })
                .collect()
        })
        .collect()
}

const ORDERS: [Order; 3] = [Order::Ub, Order::Df, Order::UbDf];

#[test]
fn setting_a_clipped_search_equals_the_unclipped_base_bitwise() {
    use index::lsx::Packing::{Adaptive, Fixed};
    let mut exercised = (0u64, 0u64);
    for (seed, b, block, packing, step, tie_heavy) in [
        (1u64, 4u32, 64u16, Fixed, 0.001f64, false),
        (2, 4, 128, Adaptive, 0.001, false),
        (3, 8, 256, Fixed, 0.001, false),
        (4, 3, 64, Adaptive, 0.05, true),
        (5, 2, 128, Fixed, 0.25, true),
    ] {
        let l = open_a(seed, b, block, packing, step);
        let mut plain = Searcher::<true>::new(&l.base);
        let mut clipped: Vec<(bool, Searcher<true>)> = [false, true]
            .into_iter()
            .map(|prime| {
                (
                    prime,
                    Searcher::<true>::with_clip(&l.base, Some(ClipOpts { hi: &l.hi, prime })),
                )
            })
            .collect();
        for q in queries(seed * 17, 90, tie_heavy) {
            for k in [1usize, 10, 1000] {
                let want = plain.run(&q, Algo::Exhaustive, k).unwrap();
                for order in ORDERS {
                    assert_eq!(
                        plain.run(&q, Algo::MaxScore(order), k).unwrap().top,
                        want.top
                    );
                }
                for (prime, s) in &mut clipped {
                    let ex = s.run(&q, Algo::Exhaustive, k).unwrap();
                    assert_eq!(
                        ex.top, want.top,
                        "clipped exhaustive seed={seed} k={k} q={q:?}"
                    );
                    assert_eq!(
                        ex.scale_exp, want.scale_exp,
                        "setting A shares the base's scale"
                    );
                    assert_eq!(ex.lut_clamped, want.lut_clamped);
                    for order in ORDERS {
                        let got = s.run(&q, Algo::MaxScore(order), k).unwrap();
                        assert_eq!(
                            got.top, want.top,
                            "clipped maxscore {order:?} prime={prime} seed={seed} k={k} q={q:?}"
                        );
                        assert_eq!(got.scale_exp, want.scale_exp);
                        assert_eq!(got.stats.orig_cost, want.stats.orig_cost);
                        assert_eq!(got.stats.candidates, got.stats.rejected + got.stats.offered);
                        exercised.0 += got.clipped_terms as u64;
                        exercised.1 += got.high_postings;
                        // Two cursors per clipped term, minus dropped zero-bound ones.
                        assert!(
                            got.stats.cursors as u64 <= q.len() as u64 + got.clipped_terms as u64
                        );
                    }
                }
            }
        }
    }
    assert!(exercised.0 > 500 && exercised.1 > 5000, "{exercised:?}");
}

#[test]
fn setting_b_maxscore_equals_exhaustive_on_the_clipped_layout() {
    use index::lsx::Packing::{Adaptive, Fixed};
    let mut exercised = 0u64;
    for (seed, b, block, packing, step, tie_heavy) in [
        (11u64, 3u32, 64u16, Fixed, 0.001f64, false),
        (12, 4, 128, Adaptive, 0.001, false),
        (13, 3, 256, Fixed, 0.05, true),
        (14, 4, 64, Adaptive, 0.25, true),
    ] {
        let l = open_b(seed, b, block, packing, step);
        let mut searchers: Vec<(bool, Searcher<true>)> = [false, true]
            .into_iter()
            .map(|prime| {
                (
                    prime,
                    Searcher::<true>::with_clip(&l.base, Some(ClipOpts { hi: &l.hi, prime })),
                )
            })
            .collect();
        for q in queries(seed * 31, 90, tie_heavy) {
            // The B scale comes from U_low and R of every clipped term, as separate bounds.
            let mut items = Vec::new();
            for &(t, w) in &q {
                if let Some(list) = l.base.list(t).filter(|x| x.df > 0) {
                    items.push(BoundItem {
                        w,
                        u: list.max_value,
                    });
                    if let Some(h) = l.hi.list(t) {
                        items.push(BoundItem { w, u: h.max_value });
                    }
                }
            }
            let s_want = choose_scale(&items).unwrap();
            for k in [1usize, 10, 1000] {
                let want = searchers[0].1.run(&q, Algo::Exhaustive, k).unwrap();
                assert_eq!(want.scale_exp, s_want);
                for (prime, s) in &mut searchers {
                    for order in ORDERS {
                        let got = s.run(&q, Algo::MaxScore(order), k).unwrap();
                        assert_eq!(
                            got.top, want.top,
                            "B maxscore {order:?} prime={prime} seed={seed} k={k} q={q:?}"
                        );
                        exercised += got.high_postings;
                    }
                }
            }
        }
    }
    assert!(exercised > 5000);
}

/// Expected priming bound by direct computation: the largest low bound among clipped terms whose
/// high list has at least `k` postings.
#[test]
fn priming_bound_is_the_largest_qualifying_low_bound() {
    use index::lsx::Packing::Fixed;
    for (name, l) in [
        ("A", open_a(21, 4, 128, Fixed, 0.001)),
        ("B", open_b(22, 3, 128, Fixed, 0.001)),
    ] {
        let mut plan = Plan::<LsxCursor<'_, false>>::new();
        let mut pool = Vec::new();
        let mut scratch = ClipScratch::default();
        let mut tested = 0;
        let mut dfs: Vec<u32> = l.hi.terms().map(|t| l.hi.list(t).unwrap().df).collect();
        dfs.sort_unstable();
        for q in queries(77, 80, false) {
            for k in [1usize, 5, dfs[dfs.len() / 2] as usize, 1000] {
                let info = plan_query_clipped(
                    &l.base,
                    &l.hi,
                    Some(k),
                    &q,
                    &mut plan,
                    &mut pool,
                    &mut scratch,
                )
                .unwrap();
                let s = info.scale_exp;
                let mut want = 0u32;
                for &(t, w) in &q {
                    let (Some(list), Some(h)) = (l.base.list(t), l.hi.list(t)) else {
                        continue;
                    };
                    if list.df == 0 || (h.df as usize) < k {
                        continue;
                    }
                    // ub_low: the cap point (A) or the low list's top point (B).
                    let u = match l.hi.mode() {
                        index::lsx::ClipMode::A => h.cap_value,
                        index::lsx::ClipMode::B => list.max_value,
                    };
                    want = want.max(scaled(w, u, s).unwrap().max(1) as u32);
                }
                assert_eq!(plan.thr0, want, "{name} k={k} q={q:?}");
                tested += u32::from(want > 0);
                // Unprimed plans carry no bound.
                plan_query_clipped(&l.base, &l.hi, None, &q, &mut plan, &mut pool, &mut scratch)
                    .unwrap();
                assert_eq!(plan.thr0, 0);
            }
        }
        assert!(tested > 20, "{name}: priming exercised {tested} times");
    }
}

#[test]
fn clipped_plans_use_two_cursors_per_clipped_term_with_disjoint_keys() {
    use index::lsx::Packing::Fixed;
    let l = open_a(31, 4, 128, Fixed, 0.001);
    let clipped: Vec<u32> = l.hi.terms().collect();
    let t = clipped[0];
    let mut plan = Plan::<LsxCursor<'_, false>>::new();
    let (mut pool, mut scratch) = (Vec::new(), ClipScratch::default());
    let info = plan_query_clipped(
        &l.base,
        &l.hi,
        None,
        &[(t, 1.5)],
        &mut plan,
        &mut pool,
        &mut scratch,
    )
    .unwrap();
    assert_eq!((info.clipped_terms, plan.len()), (1, 2));
    assert_eq!(plan.tiebreak, vec![2 * t as u64, 2 * t as u64 + 1]);
    let h = l.hi.list(t).unwrap();
    assert_eq!(info.high_postings, h.df as u64);
    assert_eq!(plan.orig_cost, l.base.list(t).unwrap().df as u64);
    // low + high bounds add up to the term's unclipped bound
    let total: u64 = plan.ub.iter().map(|&u| u as u64).sum();
    let s = info.scale_exp;
    assert_eq!(
        total,
        scaled(1.5, l.base.list(t).unwrap().max_value, s)
            .unwrap()
            .max(1)
    );
}

// ---------------------------------------------------------------------------------------------
// Review additions: global-fallback clipped terms, mixed queries, k = 0, zero-bound high lists,
// and other clip fractions.
// ---------------------------------------------------------------------------------------------

type Query = Vec<(TermId, f32)>;

/// Setting A: clipped exhaustive and MaxScore (every order, primed or not) equal the *unclipped*
/// base, for every `k`. Returns `(clipped terms, high postings, dropped zero-bound cursors)` seen.
fn assert_a_equals_unclipped(l: &Layout2, qs: &[Query], ks: &[usize]) -> (u64, u64, u64) {
    let mut plain = Searcher::<true>::new(&l.base);
    let mut clipped: Vec<(bool, Searcher<true>)> = [false, true]
        .into_iter()
        .map(|prime| {
            (
                prime,
                Searcher::<true>::with_clip(&l.base, Some(ClipOpts { hi: &l.hi, prime })),
            )
        })
        .collect();
    let mut seen = (0, 0, 0);
    for q in qs {
        for &k in ks {
            let want = plain.run(q, Algo::Exhaustive, k).unwrap();
            for (prime, s) in &mut clipped {
                let ex = s.run(q, Algo::Exhaustive, k).unwrap();
                assert_eq!(ex.top, want.top, "A exhaustive k={k} q={q:?}");
                assert_eq!(ex.scale_exp, want.scale_exp);
                for order in ORDERS {
                    let got = s.run(q, Algo::MaxScore(order), k).unwrap();
                    assert_eq!(
                        got.top, want.top,
                        "A maxscore {order:?} prime={prime} k={k} q={q:?}"
                    );
                    assert_eq!(got.stats.orig_cost, want.stats.orig_cost);
                    seen.0 += got.clipped_terms as u64;
                    seen.1 += got.high_postings;
                    seen.2 += got.stats.dropped_zero_ub as u64;
                }
            }
        }
    }
    seen
}

/// Setting B: MaxScore (every order, primed or not) equals the clipped layout's own exhaustive
/// search, for every `k`. Returns the high postings seen.
fn assert_b_maxscore_equals_exhaustive(l: &Layout2, qs: &[Query], ks: &[usize]) -> u64 {
    let mut searchers: Vec<(bool, Searcher<true>)> = [false, true]
        .into_iter()
        .map(|prime| {
            (
                prime,
                Searcher::<true>::with_clip(&l.base, Some(ClipOpts { hi: &l.hi, prime })),
            )
        })
        .collect();
    let mut high = 0;
    for q in qs {
        for &k in ks {
            let want = searchers[0].1.run(q, Algo::Exhaustive, k).unwrap();
            for (prime, s) in &mut searchers {
                assert_eq!(s.run(q, Algo::Exhaustive, k).unwrap().top, want.top);
                for order in ORDERS {
                    let got = s.run(q, Algo::MaxScore(order), k).unwrap();
                    assert_eq!(
                        got.top, want.top,
                        "B maxscore {order:?} prime={prime} k={k} q={q:?}"
                    );
                    high += got.high_postings;
                }
            }
        }
    }
    high
}

#[test]
fn setting_b_global_fallback_clipped_terms_overshoot_and_stay_exact_with_priming() {
    use index::lsx::Packing::Fixed;
    let empty = 9u32;
    let g = grid_without(91, 0.001, Some(empty));
    // Clipped candidates: more than 256 postings. Those below the median use the global codebook.
    let mut dfs: Vec<u64> = (0..TERMS).map(|t| g.df(t)).filter(|&d| d > 256).collect();
    dfs.sort_unstable();
    let min_df = dfs[dfs.len() / 2];
    let short_df: Vec<(u32, u64)> = (0..TERMS)
        .map(|t| (t, g.df(t)))
        .filter(|&(_, d)| 0 < d && d <= 256)
        .collect();
    assert!(!short_df.is_empty(), "the toy has a short (df <= 256) list");
    let (l, stats) = open_b_with(g, &config_min_df(3, min_df), ClipRule::PAPER, 128, Fixed);
    assert!(
        stats.overshoot_postings.unwrap() > 0 && stats.overshoot_terms.unwrap() > 0,
        "global-fallback reconstruction exceeds a cap: {stats:?}"
    );
    // Clipped terms by codebook: local (df >= min_df) and global fallback (256 < df < min_df).
    let df = |t: u32| u64::from(l.base.list(t).unwrap().df);
    let clipped: Vec<u32> = l.hi.terms().collect();
    let local: Vec<u32> = clipped
        .iter()
        .copied()
        .filter(|&t| df(t) >= min_df)
        .collect();
    let fallback: Vec<u32> = clipped
        .iter()
        .copied()
        .filter(|&t| df(t) < min_df)
        .collect();
    assert!(
        !local.is_empty() && !fallback.is_empty(),
        "{local:?} {fallback:?}"
    );
    assert!(fallback.iter().all(|&t| df(t) > 256));
    assert_eq!(l.base.list(empty).unwrap().df, 0);

    // The mixed query: local clipped, global-fallback clipped, short, empty-list and OOV terms.
    let short = short_df[0].0;
    let mixed = |w: [f32; 3]| -> Query {
        vec![
            (local[0], w[0]),
            (fallback[0], w[1]),
            (short, w[2]),
            (empty, 1.0),
            (TERMS + 20, 1.0),
        ]
    };
    let mut qs: Vec<Query> = vec![
        mixed([1.0, 1.0, 1.0]),
        mixed([2.5, 0.3, 1.7]),
        mixed([0.2, 3.0, 0.9]),
    ];
    qs.extend(queries(5, 60, false));
    let hmax = clipped
        .iter()
        .map(|&t| l.hi.list(t).unwrap().df as usize)
        .max()
        .unwrap();
    let ks = [1usize, 3, hmax / 2 + 1, hmax, 1000];
    let high = assert_b_maxscore_equals_exhaustive(&l, &qs, &ks);
    assert!(high > 2000, "{high}");

    let out = Searcher::<true>::with_clip(
        &l.base,
        Some(ClipOpts {
            hi: &l.hi,
            prime: true,
        }),
    )
    .run(&qs[0], Algo::MaxScore(Order::Ub), 10)
    .unwrap();
    assert_eq!((out.skipped_terms, out.clipped_terms), (2, 2));

    // Priming really activates at depths up to the longest high list (|H| >= k for some term), and
    // never beyond it.
    let (mut plan, mut pool, mut scratch) = (
        Plan::<LsxCursor<'_, false>>::new(),
        Vec::new(),
        ClipScratch::default(),
    );
    let all: Query = clipped.iter().map(|&t| (t, 1.0)).collect();
    for (k, active) in [(1, true), (hmax, true), (hmax + 1, false)] {
        plan_query_clipped(
            &l.base,
            &l.hi,
            Some(k),
            &all,
            &mut plan,
            &mut pool,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(plan.thr0 > 0, active, "k = {k}, hmax = {hmax}");
    }
}

#[test]
fn top_zero_queries_are_empty_and_never_prime() {
    use index::lsx::Packing::Fixed;
    for l in [
        open_a(41, 4, 128, Fixed, 0.001),
        open_b(42, 3, 128, Fixed, 0.001),
    ] {
        let clipped: Vec<u32> = l.hi.terms().collect();
        let q: Query = clipped.iter().map(|&t| (t, 1.0)).collect();
        let (mut plan, mut pool, mut scratch) = (
            Plan::<LsxCursor<'_, false>>::new(),
            Vec::new(),
            ClipScratch::default(),
        );
        plan_query_clipped(
            &l.base,
            &l.hi,
            Some(0),
            &q,
            &mut plan,
            &mut pool,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(plan.thr0, 0, "k = 0 primes nothing");
        for prime in [false, true] {
            let mut s = Searcher::<true>::with_clip(&l.base, Some(ClipOpts { hi: &l.hi, prime }));
            assert!(s.run(&q, Algo::Exhaustive, 0).unwrap().top.is_empty());
            for order in ORDERS {
                assert!(s.run(&q, Algo::MaxScore(order), 0).unwrap().top.is_empty());
            }
        }
    }
}

#[test]
fn setting_a_zero_bound_high_lists_are_not_built_but_still_counted() {
    use index::lsx::Packing::Fixed;
    let l = open_a(51, 4, 128, Fixed, 0.001);
    let clipped: Vec<u32> = l.hi.terms().collect();
    assert!(clipped.len() >= 3);
    // A weight so small next to the other term's that its whole fixed-point LUT clamps to 1: the
    // cap and the maximum then score the same, and the high list has bound 0.
    let tiny = 1e-12f32;
    let q: Query = vec![(clipped[0], tiny), (clipped[1], 1.0), (clipped[2], tiny)];
    let (mut plan, mut pool, mut scratch) = (
        Plan::<LsxCursor<'_, false>>::new(),
        Vec::new(),
        ClipScratch::default(),
    );
    let info =
        plan_query_clipped(&l.base, &l.hi, None, &q, &mut plan, &mut pool, &mut scratch).unwrap();
    // Two clipped terms drop their high cursor; the third keeps both.
    assert_eq!(info.clipped_terms, 3);
    assert_eq!(plan.len(), 4, "3 low + 1 high cursor");
    assert!(plan.ub.iter().all(|&u| u > 0));
    // The counter is exactly what building and dropping them would have counted, in both algos.
    let mut s = Searcher::<true>::with_clip(
        &l.base,
        Some(ClipOpts {
            hi: &l.hi,
            prime: true,
        }),
    );
    let mut plain = Searcher::<true>::new(&l.base);
    let want = plain.run(&q, Algo::Exhaustive, 10).unwrap();
    for algo in [
        Algo::Exhaustive,
        Algo::MaxScore(Order::Ub),
        Algo::MaxScore(Order::Df),
        Algo::MaxScore(Order::UbDf),
    ] {
        let got = s.run(&q, algo, 10).unwrap();
        assert_eq!(got.stats.dropped_zero_ub, 2, "{algo:?}");
        assert_eq!(got.stats.cursors, 4, "{algo:?}");
        assert_eq!(got.top, want.top, "{algo:?}");
    }
    // And across random queries with a mix of weights, exactness holds with zero-bound lists in
    // play for both primed and unprimed searches.
    let mut rng = Rng(0xA110);
    let qs: Vec<Query> = (0..120)
        .map(|_| {
            let len = 2 + (rng.next() % 4) as usize;
            (0..len)
                .map(|_| {
                    let t = clipped[(rng.next() % clipped.len() as u64) as usize];
                    let w = if rng.next().is_multiple_of(3) {
                        tiny
                    } else {
                        0.5 + (rng.next() % 50) as f32 / 10.0
                    };
                    (t, w)
                })
                .fold(Vec::<(TermId, f32)>::new(), |mut acc, (t, w)| {
                    if acc.iter().all(|&(x, _)| x != t) {
                        acc.push((t, w));
                    }
                    acc
                })
        })
        .collect();
    let (_, _, dropped) = assert_a_equals_unclipped(&l, &qs, &[1, 10, 1000]);
    assert!(dropped > 100, "zero-bound high lists exercised: {dropped}");
}

#[test]
fn other_clip_fractions_stay_exact_in_both_settings() {
    use index::lsx::Packing::Fixed;
    for p in [16u32, 256] {
        let rule = ClipRule { p, l_min: 256 };
        let qs = queries(u64::from(p), 70, false);
        let a = open_a_with(grid(61, 0.001), &config(4), rule, 128, Fixed);
        let (clipped, high, _) = assert_a_equals_unclipped(&a, &qs, &[1, 10, 1000]);
        assert!(clipped > 100 && high > 500, "p = {p}: {clipped} {high}");
        assert_eq!(a.hi.clip_p(), p);
        let (b, stats) = open_b_with(grid(62, 0.001), &config(3), rule, 128, Fixed);
        assert!(stats.high_postings > 0);
        let high = assert_b_maxscore_equals_exhaustive(&b, &qs, &[1, 10, 1000]);
        assert!(high > 500, "p = {p}: {high}");
    }
}
