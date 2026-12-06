use super::*;
use crate::{ApplyOptions, Arm, Rho, StepStats, apply_in_place, apply_in_place_with_options};
use index::InvertedIndex;
use quantize::codebook::Midpoint;
use rayon::ThreadPoolBuilder;

fn grid(num_docs: u32, lists: impl IntoIterator<Item = Vec<(u32, f32)>>) -> GridIndex {
    let mut inv = InvertedIndex {
        num_docs,
        offsets: vec![0],
        docids: Vec::new(),
        weights: Vec::new(),
    };
    for list in lists {
        for (d, w) in list {
            inv.docids.push(d);
            inv.weights.push(w);
        }
        inv.offsets.push(inv.docids.len() as u64);
    }
    GridIndex::from_inverted(inv).unwrap()
}

fn pt(terms: u32) -> PtCounts {
    let counts: Vec<_> = (0..terms)
        .filter(|t| t % 3 != 1)
        .map(|t| (t, t % 13 + 1))
        .collect();
    PtCounts {
        n: 13,
        qsum: Some(
            counts
                .iter()
                .map(|&(t, n)| (t, f64::from(n) * (1.25 + f64::from(t % 5))))
                .collect(),
        ),
        counts,
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn random_grid(seed: u64) -> GridIndex {
    let mut rng = Rng(seed);
    let terms = match seed % 6 {
        0 => 0,
        1 => 1,
        _ => 7,
    };
    grid(
        23,
        (0..terms).map(|t| {
            let mut list = Vec::new();
            for d in 0..23 {
                if t != 3 && rng.next() % 5 < 3 {
                    let raw = match seed % 4 {
                        0 => 7.0,
                        1 => (1 + rng.next() % 256) as f32,
                        2 => f32::from_bits(0x3f80_0000 + (rng.next() % 4) as u32),
                        _ => (1 + rng.next() % 719) as f32 / 4.0,
                    };
                    list.push((d, raw));
                }
            }
            list
        }),
    )
}

fn books() -> TermCodebooks {
    let three = |points| Codebook::from_points(points, Midpoint::Arithmetic).unwrap();
    let mut books = TermCodebooks::global_only(three(vec![2.0, 64.0, 256.0]));
    books.local.insert(1, three(vec![1.0, 9.0, 13.0]));
    books
}

fn postings(g: &GridIndex) -> Vec<(u32, u32, u32)> {
    (0..g.num_terms())
        .flat_map(|t| {
            let raw = g.term_values(t);
            let (docs, levels) = g.list(t);
            docs.iter()
                .zip(levels)
                .map(move |(&d, &l)| (t, d, raw[l as usize].to_bits()))
        })
        .collect()
}

fn sorted(
    grid: &GridIndex,
    factors: &[f64],
    values: LevelValues<'_>,
    weight: Weight<'_>,
    hash: impl Fn(u32, u32) -> u64,
) -> Vec<(PostingKey, u128)> {
    let mut keys: Vec<_> = postings(grid)
        .into_iter()
        .map(|(t, d, bits)| {
            let raw = f32::from_bits(bits);
            let value = match values {
                LevelValues::Raw => raw,
                LevelValues::Reconstructed(books) => {
                    let book = books.get(t);
                    book.points[book.thresholds.iter().filter(|&&x| x <= raw).count()]
                }
            };
            let cost = match weight {
                Weight::Count => 1,
                Weight::Cost(pt) => u128::from(pt.n_t(t)) + 1,
            };
            (
                (f64::from(value) * factors[t as usize], hash(t, d), t, d),
                cost,
            )
        })
        .collect();
    keys.sort_unstable_by(|&(a, _), &(b, _)| a.partial_cmp(&b).unwrap());
    keys
}

fn oracle(keys: &[(PostingKey, u128)], target: u128) -> Cut {
    if target == 0 {
        return Cut::default();
    }
    let mut weight = 0;
    for (i, &(key, cost)) in keys.iter().enumerate() {
        assert!(weight < target);
        weight += cost;
        if weight >= target {
            let tau = key.0;
            return Cut {
                tau,
                k_star: Some(key),
                removed_count: (i + 1) as u64,
                removed_weight: weight,
                tie_count: keys.iter().filter(|&&(k, _)| k.0 == tau).count() as u64,
                tie_removed: keys[..=i].iter().filter(|&&(k, _)| k.0 == tau).count() as u64,
            };
        }
    }
    panic!("target exceeds available weight")
}

fn assert_grid_eq(lhs: &GridIndex, rhs: &GridIndex) {
    assert_eq!(lhs.num_docs, rhs.num_docs);
    assert_eq!(lhs.offsets, rhs.offsets);
    assert_eq!(lhs.docids, rhs.docids);
    assert_eq!(lhs.levels, rhs.levels);
    assert_eq!(lhs.value_offsets, rhs.value_offsets);
    assert_eq!(
        lhs.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        rhs.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
}

#[test]
fn selection_and_apply_match_brute_force() {
    let books = books();
    for seed in 1..=24 {
        let original = random_grid(seed);
        let df: Vec<_> = (0..original.num_terms()).map(|t| original.df(t)).collect();
        let pt = pt(original.num_terms());
        let arms = [Arm::A0, Arm::A1, Arm::A0p5, Arm::Am1, Arm::Df];
        let factors = arms[(seed % 5) as usize]
            .factors(&df, original.num_postings(), &pt)
            .unwrap();
        for values in [LevelValues::Raw, LevelValues::Reconstructed(&books)] {
            for weight in [Weight::Count, Weight::Cost(&pt)] {
                let keys = sorted(&original, &factors, values, weight, |t, d| {
                    posting_hash(seed, t, d)
                });
                let total: u128 = keys.iter().map(|&(_, cost)| cost).sum();
                let mut targets = vec![0, total];
                if total > 0 {
                    targets.extend([1, total - 1, 1 + (u128::from(seed) * 397) % total]);
                }
                targets.sort_unstable();
                targets.dedup();
                for target in targets {
                    let cut = select(&original, &factors, values, seed, weight, target).unwrap();
                    let expected = oracle(&keys, target);
                    assert_eq!(cut, expected, "seed {seed}, target {target}, {weight:?}");
                    assert_eq!(cut.tau.to_bits(), expected.tau.to_bits());
                    assert!(total - cut.removed_weight <= total - target);
                    if cut.removed_count > 0 {
                        let last_weight = keys[cut.removed_count as usize - 1].1;
                        assert!(cut.removed_weight - last_weight < target);
                    }
                    let mut current = original.clone();
                    let applied =
                        apply_in_place(&mut current, &factors, values, seed, &cut).unwrap();
                    let stats = StepStats::collect(&df, &current, &pt, &cut, &applied).unwrap();
                    if matches!(weight, Weight::Cost(_)) {
                        assert_eq!(stats.cost_before - stats.cost_after, cut.removed_weight);
                    }
                    current.validate().unwrap();
                    let mut expected_keeps: Vec<_> = keys[cut.removed_count as usize..]
                        .iter()
                        .map(|&((_, _, t, d), _)| (t, d))
                        .collect();
                    expected_keeps.sort_unstable();
                    assert_eq!(
                        postings(&current)
                            .iter()
                            .map(|&(t, d, _)| (t, d))
                            .collect::<Vec<_>>(),
                        expected_keeps
                    );
                    let rebuilt = grid(
                        original.num_docs,
                        (0..original.num_terms()).map(|t| {
                            let (docs, levels) = original.list(t);
                            let raw = original.term_values(t);
                            docs.iter()
                                .zip(levels)
                                .filter(|&(&d, _)| expected_keeps.binary_search(&(t, d)).is_ok())
                                .map(|(&d, &l)| (d, raw[l as usize]))
                                .collect()
                        }),
                    );
                    assert_grid_eq(&current, &rebuilt);
                }
                assert!(select(&original, &factors, values, seed, weight, total + 1).is_err());
            }
        }
    }
}

#[test]
fn radix_handles_cross_term_ties_and_hash_collisions() {
    let original = grid(
        4,
        [
            vec![(0, 1.0), (1, 7.0), (2, 7.0), (3, 7.0)],
            vec![(0, 7.0), (1, 7.0), (3, 9.0)],
            vec![],
            vec![(0, 7.0), (1, 7.0), (2, 7.0)],
        ],
    );
    let counts = pt(original.num_terms());
    let factors = [1.0; 4];
    for hash in [|_, _| 0u64, |t: u32, d: u32| u64::from((t ^ d) & 1) << 47] {
        for weight in [Weight::Count, Weight::Cost(&counts)] {
            let keys = sorted(&original, &factors, LevelValues::Raw, weight, hash);
            let total = keys.iter().map(|&(_, cost)| cost).sum();
            for target in 0..=total {
                let actual =
                    select_with_hash(&original, &factors, LevelValues::Raw, weight, target, hash)
                        .unwrap();
                assert_eq!(actual, oracle(&keys, target));
                let mut current = original.clone();
                crate::apply::apply_with_hash(
                    &mut current,
                    &factors,
                    LevelValues::Raw,
                    &actual,
                    ApplyOptions::default(),
                    hash,
                )
                .unwrap();
                let mut expected: Vec<_> = keys[actual.removed_count as usize..]
                    .iter()
                    .map(|&((_, _, t, d), _)| (t, d))
                    .collect();
                expected.sort_unstable();
                let actual: Vec<_> = postings(&current)
                    .into_iter()
                    .map(|(t, d, _)| (t, d))
                    .collect();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn remap_preserves_the_highest_u16_level() {
    let mut current = grid(65_536, [(0..65_536).map(|d| (d, (d + 1) as f32)).collect()]);
    let cut = select(&current, &[1.0], LevelValues::Raw, 13, Weight::Count, 1).unwrap();
    apply_in_place(&mut current, &[1.0], LevelValues::Raw, 13, &cut).unwrap();
    assert_eq!(current.docids.last(), Some(&65_535));
    assert_eq!(current.levels.last(), Some(&65_534));
    assert_eq!(current.values.last(), Some(&65_536.0));
    assert_eq!(current.df(0), 65_535);
}

#[test]
fn chain_matches_independent_selection_for_all_arms() {
    let original = random_grid(19);
    let df: Vec<_> = (0..original.num_terms()).map(|t| original.df(t)).collect();
    let counts = pt(original.num_terms());
    let books = books();
    let seed = 13;
    for arm in [Arm::Am1, Arm::A0, Arm::A0p5, Arm::A1, Arm::Df, Arm::Qw] {
        let factors = arm.factors(&df, original.num_postings(), &counts).unwrap();
        for values in [LevelValues::Raw, LevelValues::Reconstructed(&books)] {
            let mut chained = original.clone();
            let mut previous = 0;
            for percent in [100, 75, 50, 30, 20, 10, 0] {
                let cumulative = Rho::new(percent).unwrap().removed(original.num_postings());
                let step = select(
                    &chained,
                    &factors,
                    values,
                    seed,
                    Weight::Count,
                    u128::from(cumulative - previous),
                )
                .unwrap();
                let direct = select(
                    &original,
                    &factors,
                    values,
                    seed,
                    Weight::Count,
                    u128::from(cumulative),
                )
                .unwrap();
                let mut independent = original.clone();
                let ptrs = (
                    chained.docids.as_ptr(),
                    chained.levels.as_ptr(),
                    chained.values.as_ptr(),
                );
                apply_in_place(&mut chained, &factors, values, seed, &step).unwrap();
                assert_eq!(
                    ptrs,
                    (
                        chained.docids.as_ptr(),
                        chained.levels.as_ptr(),
                        chained.values.as_ptr()
                    )
                );
                apply_in_place(&mut independent, &factors, values, seed, &direct).unwrap();
                if percent == 100 {
                    assert_grid_eq(&chained, &original);
                }
                assert_grid_eq(&chained, &independent);
                previous = cumulative;
            }
        }
    }
}

#[test]
fn cost_chain_accounts_for_previous_overshoot() {
    let original = random_grid(21);
    let counts = pt(original.num_terms());
    let factors = vec![1.0; original.num_terms() as usize];
    let total: u128 = (0..original.num_terms())
        .map(|t| u128::from(original.df(t)) * (u128::from(counts.n_t(t)) + 1))
        .sum();
    let weight = Weight::Cost(&counts);
    let mut chained = original.clone();
    let mut prev_weight = 0u128;
    for target in [1, total / 4, total / 2, total] {
        let step = select(
            &chained,
            &factors,
            LevelValues::Raw,
            13,
            weight,
            target.saturating_sub(prev_weight),
        )
        .unwrap();
        prev_weight += step.removed_weight;
        let cut = select(&original, &factors, LevelValues::Raw, 13, weight, target).unwrap();
        let mut direct = original.clone();
        apply_in_place(&mut chained, &factors, LevelValues::Raw, 13, &step).unwrap();
        apply_in_place(&mut direct, &factors, LevelValues::Raw, 13, &cut).unwrap();
        assert_eq!(prev_weight, cut.removed_weight);
        assert_grid_eq(&chained, &direct);
    }
}

#[test]
fn different_pool_sizes_produce_identical_cuts_and_grids() {
    let original = grid(
        31,
        (0..3 * GROUP_TERMS + 1).map(|t| {
            if t % 137 == 0 {
                vec![(0, 1.0), (3, 11.0), (7, 1.0), (27, 128.0 + (t % 12) as f32)]
            } else {
                vec![]
            }
        }),
    );
    let pt = pt(original.num_terms());
    let factors = vec![1.0; original.num_terms() as usize];
    let df: Vec<_> = (0..original.num_terms()).map(|t| original.df(t)).collect();
    let values = books();
    let run = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut current = original.clone();
                let cut = select(
                    &current,
                    &factors,
                    LevelValues::Reconstructed(&values),
                    13,
                    Weight::Cost(&pt),
                    3_126,
                )
                .unwrap();
                let applied = apply_in_place_with_options(
                    &mut current,
                    &factors,
                    LevelValues::Reconstructed(&values),
                    13,
                    &cut,
                    ApplyOptions { validate: true },
                )
                .unwrap();
                let stats = StepStats::collect(&df, &current, &pt, &cut, &applied).unwrap();
                (current, serde_json::to_vec(&stats).unwrap())
            })
    };
    let (expected_grid, expected_stats) = run(1);
    for threads in [3, 12] {
        let (actual_grid, actual_stats) = run(threads);
        assert_eq!(actual_stats, expected_stats);
        assert_grid_eq(&actual_grid, &expected_grid);
    }
}

#[test]
fn step_stats_track_nonempty_docs_and_term_order_mass() {
    let mut current = grid(
        11,
        [
            vec![(0, 1.0), (3, 2.0), (9, 4.0)],
            vec![(3, 7.0), (10, 4.0)],
            vec![],
            vec![(9, 2.0)],
        ],
    );
    let df = [5, 2_000, 0, 1_000_000];
    let pt = pt(current.num_terms());
    let factors = [1.0; 4];
    let cut = select(&current, &factors, LevelValues::Raw, 13, Weight::Count, 3).unwrap();
    let applied = apply_in_place(&mut current, &factors, LevelValues::Raw, 13, &cut).unwrap();
    let stats = StepStats::collect(&df, &current, &pt, &cut, &applied).unwrap();
    assert_eq!(stats.postings.removed(), 3);
    assert_eq!(stats.cost_before, 13);
    assert_eq!(stats.cost_after, 4);
    assert_eq!(stats.removed_raw_mass.to_bits(), 5.0f64.to_bits());
    assert_eq!(
        stats.removed_cost_weighted_mass.to_bits(),
        16.0f64.to_bits()
    );
    assert_eq!(stats.emptied_lists, 1);
    assert_eq!(stats.emptied_documents, 1);
    assert_eq!(stats.df_strata.map(|s| s.retained), [1, 2, 0, 0]);
    assert_eq!(stats.docid_deciles[0].removed(), 1);
    assert_eq!(stats.docid_deciles[2].removed(), 1);
    assert_eq!(stats.docid_deciles[8].removed(), 1);
    assert_eq!(stats.tie_docid_deciles[0].before, 0);
    assert_eq!(stats.tie_docid_deciles[2].removed(), 1);
    assert_eq!(stats.tie_docid_deciles[8].removed(), 1);
    let json = serde_json::to_string(&stats).unwrap();
    assert_eq!(serde_json::from_str::<StepStats>(&json).unwrap(), stats);
}

#[test]
fn zero_targets_still_validate_their_inputs() {
    // Review F5: rho = 100 must not let bad factors or a bad pt through.
    let g = grid(4, [vec![(0, 1.0), (2, 2.0)], vec![(1, 0.5)]]);
    assert!(select(&g, &[f64::NAN, 1.0], LevelValues::Raw, 13, Weight::Count, 0).is_err());
    assert!(select(&g, &[1.0], LevelValues::Raw, 13, Weight::Count, 0).is_err());
    let bad_pt = PtCounts {
        n: 1,
        counts: vec![(5, 1)],
        qsum: None,
    };
    assert!(
        select(
            &g,
            &[1.0, 1.0],
            LevelValues::Raw,
            13,
            Weight::Cost(&bad_pt),
            0
        )
        .is_err()
    );
    let mut g2 = g.clone();
    assert!(
        apply_in_place(
            &mut g2,
            &[f64::NAN, 1.0],
            LevelValues::Raw,
            13,
            &Cut::default()
        )
        .is_err()
    );
    let cut = select(&g, &[1.0, 1.0], LevelValues::Raw, 13, Weight::Count, 0).unwrap();
    assert_eq!(cut, Cut::default());
}

/// Chunk A review (Sonnet F4): force non-zero digits in every radix pass (shifts 48, 32, 16, 0),
/// and bracket searches over terms with hundreds to thousands of levels.
#[test]
fn radix_digits_in_every_pass_and_deep_level_tables() {
    let ties = grid(
        300,
        (0..3).map(|_| (0..300).map(|d| (d, 7.0)).collect::<Vec<_>>()),
    );
    let deep = grid(
        2000,
        (0..3u32).map(|t| {
            (0..2000u32)
                .filter(|d| (d + t) % 4 != 0)
                .map(|d| (d, ((d * 7919 + t * 13) % 1999 + 1) as f32 / 3.0))
                .collect::<Vec<_>>()
        }),
    );
    let counts = pt(3);
    let hashes: [fn(u32, u32) -> u64; 5] = [
        |t, d| u64::from((t ^ d) & 3) << 48,
        |t, d| u64::from((t ^ d) & 3) << 32,
        |t, d| u64::from((t ^ d) & 3) << 16,
        |t, d| u64::from((t ^ d) & 3),
        |t, d| {
            (u64::from((t ^ d) & 3) << 48)
                | (u64::from((t + d) & 3) << 32)
                | (u64::from((t * 7 + d) & 3) << 16)
                | u64::from((d >> 2) & 3)
        },
    ];
    for g in [&ties, &deep] {
        let df: Vec<u64> = (0..g.num_terms()).map(|t| g.df(t)).collect();
        let total_postings = df.iter().sum();
        for factors in [
            vec![1.0; 3],
            Arm::A1.factors(&df, total_postings, &counts).unwrap(),
        ] {
            for hash in hashes {
                for weight in [Weight::Count, Weight::Cost(&counts)] {
                    let keys = sorted(g, &factors, LevelValues::Raw, weight, hash);
                    let total: u128 = keys.iter().map(|&(_, c)| c).sum();
                    let targets = (0..=total).step_by(97).chain([1, total - 1, total]);
                    for target in targets {
                        let actual =
                            select_with_hash(g, &factors, LevelValues::Raw, weight, target, hash)
                                .unwrap();
                        assert_eq!(actual, oracle(&keys, target), "target {target}");
                    }
                }
            }
        }
    }
}

/// Chunk A review (Sonnet F5): cost chains with reconstructed values and per-term factors.
#[test]
fn cost_chain_with_reconstructed_values_and_factors() {
    for seed in [21, 23, 27] {
        let original = random_grid(seed);
        let counts = pt(original.num_terms());
        let df: Vec<u64> = (0..original.num_terms()).map(|t| original.df(t)).collect();
        let factors = Arm::A1.factors(&df, df.iter().sum(), &counts).unwrap();
        let books = books();
        let values = LevelValues::Reconstructed(&books);
        let weight = Weight::Cost(&counts);
        let total: u128 = (0..original.num_terms())
            .map(|t| u128::from(original.df(t)) * (u128::from(counts.n_t(t)) + 1))
            .sum();
        let mut chained = original.clone();
        let mut prev = 0u128;
        for target in [1, total / 5, total / 3, total / 3, total / 2, total] {
            let step = select(
                &chained,
                &factors,
                values,
                13,
                weight,
                target.saturating_sub(prev),
            )
            .unwrap();
            prev += step.removed_weight;
            let cut = select(&original, &factors, values, 13, weight, target).unwrap();
            let mut direct = original.clone();
            apply_in_place(&mut chained, &factors, values, 13, &step).unwrap();
            apply_in_place(&mut direct, &factors, values, 13, &cut).unwrap();
            assert_eq!(prev, cut.removed_weight, "seed {seed} target {target}");
            assert_grid_eq(&chained, &direct);
        }
    }
}
