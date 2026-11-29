//! Exact order statistics, deterministic sums and histogram binning.

use rayon::prelude::*;
use serde::Serialize;

/// Percentiles reported for posting weights and per-document quantities.
pub const PERCENTILES: [f64; 13] = [
    0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 99.9, 99.99, 100.0,
];

/// Block length of the deterministic parallel sums.
const SUM_BLOCK: usize = 1 << 16;

/// Percentiles are expressed in millionths (`p` may have at most 4 decimals).
const PPM: u128 = 1_000_000;

/// `p` (in percent, `0..=100`) as an integer number of millionths of the population.
fn to_ppm(p: f64) -> u128 {
    assert!((0.0..=100.0).contains(&p), "percentile {p} out of range");
    (p * 1e4).round() as u128
}

/// 1-based nearest rank `max(1, ceil(p / 100 * total))`, in exact integer arithmetic.
pub fn nearest_rank(p: f64, total: u64) -> u64 {
    let k = (to_ppm(p) * total as u128).div_ceil(PPM);
    (k as u64).clamp(1, total.max(1))
}

/// Index of the nearest-rank `p`-th percentile in a sorted slice of length `n > 0`.
pub fn rank_index(p: f64, n: usize) -> usize {
    assert!(n > 0, "percentile of an empty population");
    nearest_rank(p, n as u64) as usize - 1
}

/// One percentile of a distribution.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Percentile {
    pub p: f64,
    pub value: f64,
}

/// Nearest-rank percentiles of an ascending slice (empty input gives an empty list).
pub fn percentiles<T: Copy + Into<f64>>(sorted: &[T], ps: &[f64]) -> Vec<Percentile> {
    if sorted.is_empty() {
        return Vec::new();
    }
    ps.iter()
        .map(|&p| Percentile {
            p,
            value: sorted[rank_index(p, sorted.len())].into(),
        })
        .collect()
}

/// Nearest-rank percentiles of a population given as ascending `(value, multiplicity)` pairs;
/// equivalent to repeating every value `multiplicity` times.
pub fn weighted_percentiles(sorted: &[(f64, u64)], ps: &[f64]) -> Vec<Percentile> {
    let total: u64 = sorted.iter().map(|&(_, w)| w).sum();
    if total == 0 {
        return Vec::new();
    }
    let mut cum = Vec::with_capacity(sorted.len());
    let mut acc = 0u64;
    for &(_, w) in sorted {
        acc += w;
        cum.push(acc);
    }
    ps.iter()
        .map(|&p| {
            let k = nearest_rank(p, total);
            let i = cum.partition_point(|&c| c < k);
            Percentile {
                p,
                value: sorted[i].0,
            }
        })
        .collect()
}

/// Min / max / mean / percentiles of a small-to-medium population.
#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    pub count: u64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub percentiles: Vec<Percentile>,
}

/// Summarizes `values` (`None` if empty). The mean is summed in ascending order.
pub fn summarize(mut values: Vec<f64>, ps: &[f64]) -> Option<Summary> {
    if values.is_empty() {
        return None;
    }
    values.par_sort_unstable_by(f64::total_cmp);
    let n = values.len();
    Some(Summary {
        count: n as u64,
        min: values[0],
        max: values[n - 1],
        mean: values.iter().sum::<f64>() / n as f64,
        percentiles: percentiles(&values, ps),
    })
}

/// Nearest-rank median of unsorted values (`None` if empty).
pub fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    Some(values[rank_index(50.0, values.len())])
}

/// Sequential `f64` sum that is `+0.0` when empty (`Iterator::sum` yields `-0.0`, which would
/// show up as `-0` in the output files).
pub fn sum_f64(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0, |a, b| a + b)
}

/// `sum f(x)` over `v` in `f64`. Blocks are fixed and their sums are added in order, so the
/// result is independent of the thread count.
pub fn par_sum_by(v: &[f32], f: impl Fn(f64) -> f64 + Sync) -> f64 {
    let blocks: Vec<f64> = v
        .par_chunks(SUM_BLOCK)
        .map(|c| sum_f64(c.iter().map(|&x| f(x as f64))))
        .collect();
    sum_f64(blocks.into_iter())
}

/// [`par_sum_by`] with the identity.
pub fn par_sum(v: &[f32]) -> f64 {
    par_sum_by(v, |x| x)
}

/// Prefix sums of a slice, stored per block: `first(i)` costs at most one block.
pub struct PrefixSum<'a> {
    v: &'a [f32],
    block: usize,
    /// `prefix[b]` = sum of the first `b` full blocks.
    prefix: Vec<f64>,
}

impl<'a> PrefixSum<'a> {
    pub fn new(v: &'a [f32]) -> Self {
        Self::with_block(v, SUM_BLOCK)
    }

    pub fn with_block(v: &'a [f32], block: usize) -> Self {
        assert!(block > 0);
        let sums: Vec<f64> = v
            .par_chunks(block)
            .map(|c| c.iter().map(|&x| x as f64).sum())
            .collect();
        let mut prefix = Vec::with_capacity(sums.len() + 1);
        let mut acc = 0.0;
        prefix.push(acc);
        for s in sums {
            acc += s;
            prefix.push(acc);
        }
        Self { v, block, prefix }
    }

    /// Sum of the first `i` elements.
    pub fn first(&self, i: usize) -> f64 {
        assert!(i <= self.v.len());
        if i == self.v.len() {
            return self.total();
        }
        let b = i / self.block;
        let rest: f64 = self.v[b * self.block..i].iter().map(|&x| x as f64).sum();
        self.prefix[b] + rest
    }

    pub fn total(&self) -> f64 {
        *self.prefix.last().unwrap()
    }
}

/// `bins + 1` log-spaced edges from `min` to `max` (both exact); requires `0 < min <= max`.
pub fn log_edges(min: f64, max: f64, bins: usize) -> Vec<f64> {
    assert!(
        bins > 0 && min > 0.0 && min <= max,
        "bad log range {min}..{max}"
    );
    // `powf` (rather than `exp(ln)`) keeps exact edges exact, e.g. the powers of two between
    // DeepImpact's 1 and 256, which are observed values.
    let ratio = max / min;
    let mut e: Vec<f64> = (0..=bins)
        .map(|i| (min * ratio.powf(i as f64 / bins as f64)).clamp(min, max))
        .collect();
    e[0] = min;
    e[bins] = max;
    e
}

/// `bins + 1` equally spaced edges from `0` to `max`.
pub fn lin_edges(max: f64, bins: usize) -> Vec<f64> {
    assert!(bins > 0 && max > 0.0, "bad linear range 0..{max}");
    let mut e: Vec<f64> = (0..=bins).map(|i| max * i as f64 / bins as f64).collect();
    e[bins] = max;
    e
}

/// Which side of a bin is closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Closed {
    /// `[lo, hi)`, except the last bin which is `[lo, hi]`.
    Left,
    /// `(lo, hi]`.
    Right,
}

/// One histogram bin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bin {
    pub lo: f64,
    pub hi: f64,
    pub count: u64,
    pub weight_sum: f64,
}

/// Histogram of an **ascending** slice over the given edges (`f32` values are compared exactly,
/// widened to `f64`). Values outside `[edges[0], edges[last]]` fall into the end bins, so the
/// counts always add up to `sorted.len()`.
pub fn histogram_sorted(sorted: &[f32], edges: &[f64], closed: Closed) -> Vec<Bin> {
    assert!(edges.len() >= 2);
    let bins = edges.len() - 1;
    let mut cut = Vec::with_capacity(bins + 1);
    cut.push(0usize);
    for &e in &edges[1..bins] {
        cut.push(match closed {
            Closed::Left => sorted.partition_point(|&w| (w as f64) < e),
            Closed::Right => sorted.partition_point(|&w| (w as f64) <= e),
        });
    }
    cut.push(sorted.len());
    (0..bins)
        .map(|i| Bin {
            lo: edges[i],
            hi: edges[i + 1],
            count: (cut[i + 1] - cut[i]) as u64,
            weight_sum: par_sum(&sorted[cut[i]..cut[i + 1]]),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Obviously-correct nearest rank: smallest value with at least `p%` of values `<=` it.
    fn brute_pct(sorted: &[f32], p: f64) -> f32 {
        let n = sorted.len() as u128;
        let ppm = (p * 1e4).round() as u128;
        for (i, &v) in sorted.iter().enumerate() {
            if (i as u128 + 1) * 1_000_000 >= ppm * n {
                return v;
            }
        }
        *sorted.last().unwrap()
    }

    #[test]
    fn nearest_rank_is_exact_at_boundaries() {
        // 0.1 / 100 * 1000 is 1.0000000000000002 in f64; the integer formula gives rank 1.
        assert_eq!(nearest_rank(0.1, 1000), 1);
        assert_eq!(nearest_rank(99.9, 1000), 999);
        assert_eq!(nearest_rank(99.99, 10_000), 9999);
        assert_eq!(nearest_rank(50.0, 4), 2);
        assert_eq!(nearest_rank(50.0, 5), 3);
        assert_eq!(nearest_rank(0.0, 7), 1);
        assert_eq!(nearest_rank(100.0, 7), 7);
        assert_eq!(nearest_rank(99.0, 1_500_950_638), 1_485_941_132);
        assert_eq!(rank_index(100.0, 1), 0);
    }

    #[test]
    fn percentiles_match_brute_force() {
        for n in [1usize, 2, 3, 7, 100, 999, 1000, 1001] {
            let v: Vec<f32> = (0..n).map(|i| (i * i % 977) as f32 / 3.0).collect();
            let mut s = v.clone();
            s.sort_by(f32::total_cmp);
            for got in percentiles(&s, &PERCENTILES) {
                assert_eq!(got.value, brute_pct(&s, got.p) as f64, "n={n} p={}", got.p);
            }
        }
        assert!(percentiles::<f32>(&[], &PERCENTILES).is_empty());
    }

    #[test]
    fn weighted_percentiles_equal_expanded_population() {
        let pairs: [(f64, u64); 6] = [(0.5, 3), (1.0, 0), (2.0, 1), (3.5, 10), (4.0, 0), (9.0, 2)];
        let expanded: Vec<f64> = pairs
            .iter()
            .flat_map(|&(v, w)| std::iter::repeat_n(v, w as usize))
            .collect();
        let ps = [0.0, 0.1, 10.0, 18.75, 25.0, 50.0, 87.5, 90.0, 100.0];
        assert_eq!(
            weighted_percentiles(&pairs, &ps),
            percentiles(&expanded, &ps)
        );
        assert!(weighted_percentiles(&[(1.0, 0)], &ps).is_empty());
        assert!(weighted_percentiles(&[], &ps).is_empty());
    }

    #[test]
    fn summary_and_median() {
        let s = summarize(vec![4.0, 1.0, 3.0, 2.0], &[50.0, 100.0]).unwrap();
        assert_eq!((s.count, s.min, s.max, s.mean), (4, 1.0, 4.0, 2.5));
        assert_eq!(s.percentiles[0].value, 2.0);
        assert!(summarize(Vec::new(), &PERCENTILES).is_none());
        assert_eq!(median(vec![5.0, 1.0, 9.0]), Some(5.0));
        assert_eq!(median(Vec::new()), None);
    }

    #[test]
    fn prefix_sums_match_brute_force() {
        let v: Vec<f32> = (0..23).map(|i| 0.25 * i as f32 + 0.5).collect();
        for block in [1, 3, 8, 23, 100] {
            let p = PrefixSum::with_block(&v, block);
            for i in 0..=v.len() {
                let want: f64 = v[..i].iter().map(|&x| x as f64).sum();
                assert!((p.first(i) - want).abs() < 1e-9, "block={block} i={i}");
            }
        }
        assert_eq!(PrefixSum::new(&[]).total(), 0.0);
        assert_eq!(PrefixSum::new(&[]).first(0), 0.0);
        assert_eq!(par_sum(&v), PrefixSum::new(&v).total());
        // Empty sums are positive zero.
        assert!(par_sum(&[]).is_sign_positive());
        assert!(sum_f64(std::iter::empty()).is_sign_positive());
        assert!(PrefixSum::new(&v).first(0).is_sign_positive());
    }

    #[test]
    fn edges_are_exact_and_monotonic() {
        let e = log_edges(5.960464477539063e-8, 3.6997575759887695, 200);
        assert_eq!(e.len(), 201);
        assert_eq!(e[0], 5.960464477539063e-8);
        assert_eq!(e[200], 3.6997575759887695);
        assert!(e.windows(2).all(|w| w[0] < w[1]));
        // Constant ratio between consecutive edges.
        let r = e[1] / e[0];
        assert!(e.windows(2).all(|w| (w[1] / w[0] / r - 1.0).abs() < 1e-9));
        assert_eq!(log_edges(1.0, 16.0, 4), [1.0, 2.0, 4.0, 8.0, 16.0]);
        let di = log_edges(1.0, 256.0, 200);
        assert!((0..=8).all(|k| di[25 * k] == f64::powi(2.0, k as i32)));
        assert_eq!(log_edges(2.0, 2.0, 3), [2.0; 4]);
        let l = lin_edges(256.0, 256);
        assert_eq!(l.len(), 257);
        assert!(l.iter().enumerate().all(|(i, &x)| x == i as f64));
    }

    #[test]
    fn histogram_bin_edges() {
        let v = [1.0f32, 2.0, 2.0, 3.0, 4.0, 8.0];
        let counts = |b: &[Bin]| b.iter().map(|b| b.count).collect::<Vec<_>>();
        let sums = |b: &[Bin]| b.iter().map(|b| b.weight_sum).collect::<Vec<_>>();
        // [1,2) [2,4) [4,8]
        let h = histogram_sorted(&v, &[1.0, 2.0, 4.0, 8.0], Closed::Left);
        assert_eq!(counts(&h), [1, 3, 2]);
        assert_eq!(sums(&h), [1.0, 7.0, 12.0]);
        // (0,2] (2,4] (4,8]
        let h = histogram_sorted(&v, &[0.0, 2.0, 4.0, 8.0], Closed::Right);
        assert_eq!(counts(&h), [3, 2, 1]);
        assert_eq!(sums(&h), [5.0, 7.0, 8.0]);
        // Degenerate range: everything lands in the last (closed) bin.
        let h = histogram_sorted(&[2.0, 2.0], &log_edges(2.0, 2.0, 3), Closed::Left);
        assert_eq!(counts(&h), [0, 0, 2]);
        // Empty input.
        let h = histogram_sorted(&[], &[0.0, 1.0], Closed::Right);
        assert_eq!(counts(&h), [0]);
    }

    #[test]
    fn histogram_matches_brute_force() {
        let mut v: Vec<f32> = (1..4000u32)
            .map(|i| ((i * 7919) % 1009 + 1) as f32 * 0.0037)
            .collect();
        v.sort_by(f32::total_cmp);
        let (min, max) = (v[0] as f64, *v.last().unwrap() as f64);
        for (edges, closed) in [
            (log_edges(min, max, 200), Closed::Left),
            (lin_edges(max, 256), Closed::Right),
        ] {
            let h = histogram_sorted(&v, &edges, closed);
            assert_eq!(h.iter().map(|b| b.count).sum::<u64>(), v.len() as u64);
            for (i, b) in h.iter().enumerate() {
                let last = i + 1 == h.len();
                let want: Vec<f64> = v
                    .iter()
                    .map(|&x| x as f64)
                    .filter(|&x| match closed {
                        Closed::Left => x >= b.lo && (x < b.hi || (last && x <= b.hi)),
                        Closed::Right => x > b.lo && x <= b.hi,
                    })
                    .collect();
                assert_eq!(b.count, want.len() as u64, "bin {i} {closed:?}");
                assert!((b.weight_sum - want.iter().sum::<f64>()).abs() < 1e-9);
            }
        }
    }
}
