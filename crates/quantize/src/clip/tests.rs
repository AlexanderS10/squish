//! Threshold rule, setting A sidecar and setting B construction against brute force.

use super::*;
use crate::config::{FamilyKind, QuantConfig, Scope, fit_config};
use crate::hist::{TermCounts, global_hist};
use crate::materialize::Materialize;
use crate::testutil::{Rng, toy_grid};
use common::tmp::TempDir;
use index::lsx::{FileSink, HiIndex, ListCursor, Packing, hi_verify, verify};
use index::{ForwardCsr, InvertedIndex, invert};

/// Brute force of the paper's rule on a multiset of values: sort descending, `c = v_(m+1)`,
/// `H = {v > c}`; `None` for ineligible, `Some(None)` for degenerate.
fn brute(values: &[f32], rule: ClipRule) -> Option<Option<(f32, usize)>> {
    let df = values.len() as u64;
    let m = rule.max_high(df)? as usize;
    let mut v = values.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    let c = v[m];
    let high = v.iter().filter(|&&x| x > c).count();
    assert!(high <= m);
    Some((high > 0).then_some((c, high)))
}

#[test]
fn decide_matches_brute_force_including_ties_at_the_cap() {
    let mut rng = Rng(0x5EED_C11B);
    let mut seen = [0u32; 3];
    for case in 0..4000 {
        let df = match case % 5 {
            0 => 256,
            1 => 257,
            2 => 255,
            _ => (rng.next() % 900) as usize + 1,
        };
        // Few distinct values -> many ties; sometimes one value dominates (degenerate).
        let distinct = 1 + (rng.next() % if case % 3 == 0 { 3 } else { 40 }) as usize;
        let skew = rng.next() % 4;
        let values: Vec<f32> = (0..df)
            .map(|_| {
                let r = rng.next() % 100;
                let i = if skew == 0 && r < 90 {
                    0
                } else {
                    (rng.next() % distinct as u64) as usize
                };
                1.0 + i as f32 * 0.25
            })
            .collect();
        let mut levels: Vec<f32> = values.clone();
        levels.sort_by(f32::total_cmp);
        levels.dedup();
        let mut counts = vec![0u32; levels.len()];
        for v in &values {
            counts[levels.binary_search_by(|x| x.total_cmp(v)).unwrap()] += 1;
        }
        let rule = if case % 7 == 0 {
            ClipRule { p: 8, l_min: 256 }
        } else {
            ClipRule::PAPER
        };
        match (decide(&counts, rule), brute(&values, rule)) {
            (Decision::Ineligible, None) => seen[0] += 1,
            (Decision::Degenerate, Some(None)) => seen[1] += 1,
            (Decision::Clip { cap, high }, Some(Some((c, h)))) => {
                assert_eq!(levels[cap], c, "case {case}");
                assert_eq!(high as usize, h, "case {case}");
                seen[2] += 1;
            }
            (got, want) => panic!("case {case}: {got:?} vs {want:?}"),
        }
    }
    assert!(
        seen.iter().all(|&n| n > 50),
        "every outcome exercised: {seen:?}"
    );
    // Boundary: exactly 256 postings is never clipped; 257 is eligible with m = 4.
    assert_eq!(decide(&[1; 256], ClipRule::PAPER), Decision::Ineligible);
    assert_eq!(
        decide(&[1; 257], ClipRule::PAPER),
        Decision::Clip { cap: 252, high: 4 }
    );
    assert_eq!(ClipRule::PAPER.max_high(256), None);
    assert_eq!(ClipRule::PAPER.max_high(257), Some(4));
    // Ties at the cap stay low: five equal top values with m = 4 are degenerate.
    let mut counts = vec![1u32; 252];
    counts.push(5);
    assert_eq!(decide(&counts, ClipRule::PAPER), Decision::Degenerate);
    assert!(ClipRule { p: 1, l_min: 256 }.validate().is_err());
}

fn config(b: u32, family: FamilyKind, scope: Scope) -> QuantConfig {
    QuantConfig {
        id: format!("{family:?}-{b}-{scope:?}"),
        family,
        b,
        q: None,
        p: (family == FamilyKind::KMeans).then_some(2),
        scope,
        pt_min_df: (scope == Scope::PerTerm).then_some(200),
    }
}

fn fit(grid: &GridIndex, cfg: &QuantConfig) -> TermCodebooks {
    let counts = TermCounts::build(grid);
    let global = global_hist(grid, &counts);
    fit_config(grid, &counts, &global, cfg).unwrap().0
}

fn write_base(
    dir: &TempDir,
    name: &str,
    grid: &GridIndex,
    cbs: &TermCodebooks,
    cfg: &QuantConfig,
    block: u16,
    packing: Packing,
) -> (std::path::PathBuf, index::lsx::Identity) {
    let path = dir.path().join(name);
    let opts = Materialize::for_config(cfg, block, 0).unwrap();
    let (_, _, id) = opts
        .write_identified(grid, cbs, packing, FileSink::create(&path).unwrap())
        .unwrap();
    (path, id)
}

#[test]
fn setting_a_matches_brute_force_and_prices_exactly() {
    let dir = TempDir::new("clip-a");
    let rule = ClipRule::PAPER;
    let mut covered = [0usize; 2];
    for (seed, terms) in [(31u64, 19u32), (32, 41)] {
        let (grid, _) = toy_grid(seed, 3000, terms);
        for cfg in [
            config(4, FamilyKind::KMeans, Scope::PerTerm),
            config(3, FamilyKind::LinRaw, Scope::Global),
            config(8, FamilyKind::LinRaw, Scope::Global),
        ] {
            let cbs = fit(&grid, &cfg);
            for (block, packing) in [
                (64u16, Packing::Fixed),
                (128, Packing::Adaptive),
                (256, Packing::Fixed),
            ] {
                let name = format!("{seed}-{}-{block}-{}", cfg.id, packing.suffix());
                let (path, _) = write_base(&dir, &name, &grid, &cbs, &cfg, block, packing);
                let base = verify(&path).unwrap();
                let hi_path = dir.path().join(format!("{name}.hi"));
                let (_, bytes, stats) = build_a(
                    &grid,
                    &cbs,
                    &base,
                    rule,
                    FileSink::create(&hi_path).unwrap(),
                )
                .unwrap();
                assert_eq!(
                    std::fs::metadata(&hi_path).unwrap().len(),
                    bytes.file_len(),
                    "writer counts equal the file"
                );
                let hi =
                    hi_verify(&hi_path, &base, &|b, h| check_a(b, h, rule).map(|_| ())).unwrap();
                assert_eq!(hi.component_bytes(), bytes);
                let check = check_a(&base, &hi, rule).unwrap();
                assert_eq!(check.clipped, stats.clipped);
                assert_eq!(check.degenerate, stats.degenerate);
                assert_eq!(check.high_postings, stats.high_postings);
                // Brute force from the raw grid.
                let mut want_clipped = Vec::new();
                for t in 0..terms {
                    let (docs, levels) = grid.list(t);
                    let cb = cbs.get(t);
                    let vals = grid.term_values(t);
                    let codes: Vec<u8> = levels
                        .iter()
                        .map(|&l| cb.encode(vals[l as usize]))
                        .collect();
                    match brute(
                        &codes.iter().map(|&c| f32::from(c)).collect::<Vec<_>>(),
                        rule,
                    ) {
                        None => {
                            assert!(hi.list(t).is_none(), "df <= 256 is never clipped");
                        }
                        Some(None) => {
                            covered[0] += 1;
                            assert!(hi.list(t).is_none(), "degenerate term {t} clipped");
                        }
                        Some(Some((cap, high))) => {
                            covered[1] += 1;
                            let h = hi.list(t).expect("clipped term present");
                            assert_eq!(h.df as usize, high);
                            assert!(high <= docs.len() / 64);
                            assert_eq!(h.cap_value.to_bits(), cb.points[cap as usize].to_bits());
                            let mut cursor = ListCursor::<false>::new(h.list);
                            let (mut hd, mut hc, mut buf) = (vec![], vec![], vec![]);
                            while cursor.advance_block() != u32::MAX {
                                hd.extend_from_slice(cursor.block_docids());
                                cursor.decode_codes(&mut buf);
                                hc.extend_from_slice(&buf);
                            }
                            let want: Vec<(u32, u32)> = docs
                                .iter()
                                .zip(&codes)
                                .filter(|&(_, &c)| f32::from(c) > cap)
                                .map(|(&d, &c)| (d, u32::from(c)))
                                .collect();
                            assert_eq!(want, hd.into_iter().zip(hc).collect::<Vec<_>>());
                            want_clipped.push(t);
                        }
                    }
                }
                assert_eq!(hi.terms().collect::<Vec<_>>(), want_clipped);
                assert_eq!(stats.clipped as usize, want_clipped.len());
                assert!(stats.sidecar_bytes == bytes.file_len());
                assert!(stats.ub_ratio_hist.iter().sum::<u64>() == stats.clipped);
            }
        }
    }
    assert!(
        covered.iter().all(|&n| n > 0),
        "clipped and degenerate terms both occur"
    );
}

#[test]
fn a_sidecar_for_another_base_is_rejected() {
    let dir = TempDir::new("clip-a-identity");
    let (grid, _) = toy_grid(41, 3000, 19);
    let cfg = config(4, FamilyKind::KMeans, Scope::PerTerm);
    let cbs = fit(&grid, &cfg);
    let (path, _) = write_base(&dir, "a.lsx", &grid, &cbs, &cfg, 128, Packing::Fixed);
    let base = verify(&path).unwrap();
    let hi_path = dir.path().join("a.hi");
    build_a(
        &grid,
        &cbs,
        &base,
        ClipRule::PAPER,
        FileSink::create(&hi_path).unwrap(),
    )
    .unwrap();
    // Same geometry and lists, different codebooks (another config): a different base file.
    let cfg2 = config(4, FamilyKind::LinRaw, Scope::PerTerm);
    let cbs2 = fit(&grid, &cfg2);
    let (path2, _) = write_base(&dir, "b.lsx", &grid, &cbs2, &cfg2, 128, Packing::Fixed);
    let other = verify(&path2).unwrap();
    let err = HiIndex::open(&hi_path, &other)
        .err()
        .expect("must reject")
        .to_string();
    assert!(
        err.contains("different base") || err.contains("geometry"),
        "{err}"
    );
    // And `build_a` refuses a base whose codebooks differ from the refit.
    let err = build_a(
        &grid,
        &cbs,
        &other,
        ClipRule::PAPER,
        index::lsx::CountingSink::default(),
    )
    .expect_err("must reject")
    .to_string();
    assert!(err.contains("codebook differs"), "{err}");
}

/// Random raw index with long lists and many distinct weights per list.
fn raw_index(seed: u64, docs: usize, terms: u32) -> InvertedIndex {
    let mut rng = Rng(seed | 1);
    let rows: Vec<Vec<(u32, f32)>> = (0..docs)
        .map(|_| {
            let mut row: Vec<(u32, f32)> = Vec::new();
            for _ in 0..(rng.next() % 12) {
                let t = (rng.next() % terms as u64).min(rng.next() % terms as u64) as u32;
                if row.iter().all(|&(x, _)| x != t) {
                    let w = 0.01 + (rng.next() % 600) as f32 * 0.013 * (1 + t % 4) as f32;
                    row.push((t, w));
                }
            }
            row
        })
        .collect();
    invert(&ForwardCsr::from_docs(&rows, terms))
}

#[test]
fn setting_b_in_place_grid_equals_a_freshly_built_capped_grid() {
    let rule = ClipRule::PAPER;
    for (seed, terms) in [(51u64, 17u32), (52, 33)] {
        let inv = raw_index(seed, 2600, terms);
        let mut grid = GridIndex::from_inverted(inv.clone()).unwrap();
        let original = grid.clone();
        let high = clip_grid_in_place(&mut grid, rule).unwrap();
        grid.validate().unwrap();

        // Freshly capped raw weights.
        let mut capped = inv.clone();
        let mut want_terms = 0;
        for t in 0..terms {
            let (lo, hi) = (
                inv.offsets[t as usize] as usize,
                inv.offsets[t as usize + 1] as usize,
            );
            let ws = &inv.weights[lo..hi];
            if let Some(Some((c, h))) = brute(ws, rule) {
                want_terms += 1;
                let ht = high
                    .terms
                    .iter()
                    .find(|x| x.term == t)
                    .expect("clipped term");
                assert_eq!(ht.cap, c);
                assert_eq!(ht.docs.len(), h);
                assert_eq!(ht.orig_max, ws.iter().copied().fold(0.0, f32::max));
                assert!(ht.residuals.iter().all(|&r| r > 0.0 && r.is_finite()));
                assert_eq!(
                    ht.max_residual,
                    ht.residuals.iter().copied().fold(0.0, f32::max)
                );
                // Residuals are exact (f64) differences rounded to f32 for each high posting.
                let (docs, _) = (&inv.docids[lo..hi], ());
                let expect: Vec<(u32, f32)> = docs
                    .iter()
                    .zip(ws)
                    .filter(|&(_, &w)| w > c)
                    .map(|(&d, &w)| (d, (f64::from(w) - f64::from(c)) as f32))
                    .collect();
                assert_eq!(
                    expect,
                    ht.docs
                        .iter()
                        .copied()
                        .zip(ht.residuals.iter().copied())
                        .collect::<Vec<_>>()
                );
                for w in &mut capped.weights[lo..hi] {
                    *w = w.min(c);
                }
            }
        }
        assert!(want_terms > 3 && high.terms.len() == want_terms);
        let fresh = GridIndex::from_inverted(capped).unwrap();
        assert_eq!(grid.num_docs, fresh.num_docs);
        assert_eq!(grid.offsets, fresh.offsets);
        assert_eq!(grid.docids, fresh.docids);
        assert_eq!(grid.levels, fresh.levels);
        assert_eq!(grid.value_offsets, fresh.value_offsets);
        assert_eq!(
            grid.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            fresh.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // Unclipped terms are untouched; clipped value tables shrink.
        assert!(grid.values.len() < original.values.len());
        assert_eq!(grid.num_postings(), original.num_postings());
    }
}

#[test]
fn setting_b_sidecar_round_trips_and_prices_exactly() {
    let dir = TempDir::new("clip-b");
    let rule = ClipRule::PAPER;
    let inv = raw_index(61, 3200, 21);
    let mut grid = GridIndex::from_inverted(inv).unwrap();
    let high = clip_grid_in_place(&mut grid, rule).unwrap();
    assert!(!high.terms.is_empty());
    for cfg in [
        config(3, FamilyKind::LinRaw, Scope::PerTerm),
        config(4, FamilyKind::KMeans, Scope::PerTerm),
    ] {
        let cbs = fit(&grid, &cfg);
        for (block, packing) in [(64u16, Packing::Fixed), (128, Packing::Adaptive)] {
            let name = format!("{}-{block}-{}", cfg.id, packing.suffix());
            let (path, identity) = write_base(&dir, &name, &grid, &cbs, &cfg, block, packing);
            let opts = Materialize::for_config(&cfg, block, 0).unwrap();
            let base = verify(&path).unwrap();
            assert_eq!(
                base.identity(),
                identity,
                "writer identity equals the file's"
            );
            let hi_path = dir.path().join(format!("{name}.hi"));
            let (_, bytes, stats) = write_b_sidecar(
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
                    low_bits: cfg.b,
                },
                FileSink::create(&hi_path).unwrap(),
            )
            .unwrap();
            assert_eq!(std::fs::metadata(&hi_path).unwrap().len(), bytes.file_len());
            let hi = hi_verify(&hi_path, &base, &|_, _| Ok(())).unwrap();
            assert_eq!(hi.component_bytes(), bytes);
            assert_eq!(hi.mode(), ClipMode::B);
            assert_eq!(stats.low_bits, Some(cfg.b));
            assert!(stats.overshoot_postings.is_some());
            // Writer and reader share one implied-linear codebook: decoded codes are the
            // encodings of the residuals, and `max_value` is the top point.
            for ht in &high.terms {
                let h = hi.list(ht.term).unwrap();
                assert_eq!(h.max_value.to_bits(), ht.max_residual.to_bits());
                assert_eq!(h.cap_value.to_bits(), ht.cap.to_bits());
                let cb = implied_linear(h.max_value, 8).unwrap();
                let mut cursor = ListCursor::<false>::new(h.list);
                let (mut hd, mut hc, mut buf) = (vec![], vec![], vec![]);
                while cursor.advance_block() != u32::MAX {
                    hd.extend_from_slice(cursor.block_docids());
                    cursor.decode_codes(&mut buf);
                    hc.extend_from_slice(&buf);
                }
                assert_eq!(hd, ht.docs);
                for (&code, &r) in hc.iter().zip(&ht.residuals) {
                    assert_eq!(code, u32::from(cb.encode(r)));
                    // A residual is within one step of its reconstruction.
                    let rec = cb.points[code as usize];
                    assert!(
                        (f64::from(rec) - f64::from(r)).abs()
                            <= f64::from(h.max_value) / 256.0 + 1e-6
                    );
                }
                assert_eq!(*hc.iter().max().unwrap(), 255);
            }
        }
    }
}

#[test]
fn ub_ratio_median_is_the_mean_of_the_two_middle_values_for_even_counts() {
    let stats = |ratios: Vec<f64>| {
        let mut s = ClipStats::default();
        s.set_ratios(ratios);
        s
    };
    assert_eq!(stats(vec![0.9, 0.1, 0.5, 0.3]).ub_ratio_median, 0.4);
    assert_eq!(stats(vec![0.9, 0.1, 0.5]).ub_ratio_median, 0.5);
    assert_eq!(stats(vec![0.25, 0.75]).ub_ratio_median, 0.5);
    assert_eq!(stats(vec![0.7]).ub_ratio_median, 0.7);
    assert_eq!(stats(vec![]).ub_ratio_median, 0.0);
}

#[test]
fn lists_too_short_for_one_high_posting_are_ineligible_not_degenerate() {
    // `p` larger than the list: floor(df / p) = 0, so no posting could ever be high.
    let rule = ClipRule {
        p: 1000,
        l_min: 256,
    };
    assert_eq!(rule.max_high(300), None);
    assert_eq!(rule.max_high(1000), Some(1));
    assert_eq!(decide(&[1; 300], rule), Decision::Ineligible);
    assert_eq!(
        decide(&[299, 1], rule),
        Decision::Ineligible,
        "values do not matter"
    );

    // End to end: lists of 257..3000 postings, all `m = 0`: nothing eligible, nothing clipped,
    // and the verifier agrees (zero eligible, an empty sidecar).
    let dir = TempDir::new("clip-short");
    let (grid, _) = toy_grid(77, 3000, 19);
    let cfg = config(4, FamilyKind::KMeans, Scope::PerTerm);
    let cbs = fit(&grid, &cfg);
    let (path, _) = write_base(&dir, "a.lsx", &grid, &cbs, &cfg, 128, Packing::Fixed);
    let base = verify(&path).unwrap();
    let hi_path = dir.path().join("a.hi");
    let (_, _, stats) = build_a(
        &grid,
        &cbs,
        &base,
        ClipRule {
            p: 5000,
            l_min: 256,
        },
        FileSink::create(&hi_path).unwrap(),
    )
    .unwrap();
    assert!(
        (0..grid.num_terms()).any(|t| grid.df(t) > 256),
        "the toy has lists above L_min"
    );
    assert_eq!(
        (stats.eligible_lists, stats.clipped, stats.degenerate),
        (0, 0, 0)
    );
    let rule = ClipRule {
        p: 5000,
        l_min: 256,
    };
    let hi = hi_verify(&hi_path, &base, &|b, h| check_a(b, h, rule).map(|_| ())).unwrap();
    let check = check_a(&base, &hi, rule).unwrap();
    assert_eq!((check.eligible, check.clipped, check.degenerate), (0, 0, 0));
}

#[test]
fn check_a_validates_the_rule_and_the_sidecars_declared_rule() {
    let dir = TempDir::new("clip-rule");
    let (grid, _) = toy_grid(78, 3000, 19);
    let cfg = config(4, FamilyKind::KMeans, Scope::PerTerm);
    let cbs = fit(&grid, &cfg);
    let (path, _) = write_base(&dir, "a.lsx", &grid, &cbs, &cfg, 128, Packing::Fixed);
    let base = verify(&path).unwrap();
    let hi_path = dir.path().join("a.hi");
    build_a(
        &grid,
        &cbs,
        &base,
        ClipRule::PAPER,
        FileSink::create(&hi_path).unwrap(),
    )
    .unwrap();
    let hi = hi_verify(&hi_path, &base, &|b, h| {
        check_a(b, h, ClipRule::PAPER).map(|_| ())
    })
    .unwrap();
    for bad in [ClipRule { p: 1, l_min: 256 }, ClipRule { p: 0, l_min: 256 }] {
        let err = check_a(&base, &hi, bad).unwrap_err().to_string();
        assert!(err.contains("at least 2"), "{err}");
    }
    // A valid rule that the sidecar was not built with is rejected, too.
    let other = ClipRule { p: 32, l_min: 256 };
    assert!(check_a(&base, &hi, other).is_err());
    assert!(check_a(&base, &hi, ClipRule::PAPER).is_ok());
}

#[test]
fn setting_b_overshoot_equals_the_brute_force_count() {
    // The overshoot scan is skipped when the top reconstruction does not exceed the cap; check
    // the reported counts against a scan of every clipped list.
    let dir = TempDir::new("clip-over");
    let rule = ClipRule::PAPER;
    let mut grid = GridIndex::from_inverted(raw_index(63, 3200, 21)).unwrap();
    let high = clip_grid_in_place(&mut grid, rule).unwrap();
    let mut saw = [false; 2];
    for cfg in [
        config(3, FamilyKind::LinRaw, Scope::PerTerm),
        config(4, FamilyKind::KMeans, Scope::PerTerm),
        config(3, FamilyKind::KMeans, Scope::Global),
    ] {
        let cbs = fit(&grid, &cfg);
        let (path, identity) = write_base(&dir, &cfg.id, &grid, &cbs, &cfg, 128, Packing::Fixed);
        let opts = Materialize::for_config(&cfg, 128, 0).unwrap();
        let _ = verify(&path).unwrap();
        let (_, _, stats) = write_b_sidecar(
            &grid,
            &cbs,
            BaseRef {
                layout: opts.layout(&grid, Packing::Fixed),
                identity,
            },
            &high,
            BOptions {
                rule,
                b_high: 8,
                low_bits: cfg.b,
            },
            index::lsx::CountingSink::default(),
        )
        .unwrap();
        let (mut postings, mut terms) = (0u64, 0u64);
        for t in &high.terms {
            let cb = cbs.get(t.term);
            let mut table = Vec::new();
            cb.encode_sorted(grid.term_values(t.term), &mut table);
            let over = grid
                .list(t.term)
                .1
                .iter()
                .filter(|&&l| cb.points[table[l as usize] as usize] > t.cap)
                .count() as u64;
            postings += over;
            terms += u64::from(over > 0);
        }
        assert_eq!(stats.overshoot_postings, Some(postings), "{}", cfg.id);
        assert_eq!(stats.overshoot_terms, Some(terms), "{}", cfg.id);
        saw[usize::from(postings > 0)] = true;
    }
    assert!(saw[1], "some config overshoots (so the scan runs): {saw:?}");
}
