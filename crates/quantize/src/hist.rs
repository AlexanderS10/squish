//! Histograms of impact values: per-term counts, the global histogram and floor percentiles.
//!
//! A [`Hist`] is a sorted histogram `(v_i, c_i)` with strictly ascending, finite, positive
//! `v_i` and `c_i >= 1`. Every codebook family is fitted on a `Hist` (the global one, or one
//! term's list).

use anyhow::{Result, bail, ensure};
use common::TermId;
use index::{GridIndex, term_groups};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Sorted histogram of positive impact values.
///
/// Invariant (checked by [`Hist::new`]): `values.len() == counts.len()`, `values` strictly
/// ascending, finite and `> 0`, every count `>= 1`, and the total `N` fits in `u64`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hist {
    /// Distinct values, strictly ascending.
    pub values: Vec<f32>,
    /// Number of postings holding each value.
    pub counts: Vec<u64>,
}

impl Hist {
    /// Builds a histogram, checking the invariant.
    pub fn new(values: Vec<f32>, counts: Vec<u64>) -> Result<Self> {
        ensure!(
            values.len() == counts.len(),
            "values / counts length mismatch"
        );
        ensure!(
            values.iter().all(|&v| v.is_finite() && v > 0.0),
            "histogram values must be finite and > 0"
        );
        ensure!(
            values.windows(2).all(|p| p[0] < p[1]),
            "histogram values must be strictly ascending"
        );
        ensure!(
            counts.iter().all(|&c| c >= 1),
            "histogram counts must be >= 1"
        );
        ensure!(
            counts
                .iter()
                .try_fold(0u64, |a, &c| a.checked_add(c))
                .is_some(),
            "histogram total overflows u64"
        );
        Ok(Self { values, counts })
    }

    /// Number of distinct values `|H|`.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` when the histogram has no values.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Total number of postings `N = sum c_i`.
    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// Smallest value (panics when empty).
    pub fn min(&self) -> f32 {
        self.values[0]
    }

    /// Largest value (panics when empty).
    pub fn max(&self) -> f32 {
        self.values[self.values.len() - 1]
    }

    /// Index of `v` among the distinct values, if present (bitwise equality).
    pub fn index_of(&self, v: f32) -> Option<usize> {
        self.values.binary_search_by(|x| x.total_cmp(&v)).ok()
    }

    /// Maps each of `term_values` (sorted ascending, as returned by
    /// [`GridIndex::term_values`]) to its index among the global distinct values, i.e. a term's
    /// local level -> global level table. Errors if a value is missing from this histogram.
    ///
    /// `out` is cleared first; its capacity is reused. This is the native-identity code of a
    /// posting for space accounting.
    pub fn global_level_map(&self, term_values: &[f32], out: &mut Vec<u32>) -> Result<()> {
        out.clear();
        let mut lo = 0usize;
        for &v in term_values {
            match self.values[lo..].binary_search_by(|x| x.total_cmp(&v)) {
                Ok(i) => {
                    out.push((lo + i) as u32);
                    lo += i; // term values ascend, so the next search can start here
                }
                Err(_) => bail!("value {v} not present in the global histogram"),
            }
        }
        Ok(())
    }
}

/// Posting count of every `(term, distinct value)` pair, flat and parallel to
/// [`GridIndex::values`].
///
/// Needed only while fitting and measuring; callers drop it afterwards (it is 4 bytes per
/// distinct value, ~0.6 GB for DeepImpact).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TermCounts {
    /// `counts[value_offsets[t] + l]` = number of postings of `t` at local level `l`.
    pub counts: Vec<u32>,
}

impl TermCounts {
    /// Counts the levels of every posting (parallel over fixed term groups).
    pub fn build(grid: &GridIndex) -> Self {
        let mut counts = vec![0u32; grid.values.len()];
        let groups = term_groups(&grid.offsets, 1 << 20, 1 << 16);
        let mut slices: Vec<&mut [u32]> = Vec::with_capacity(groups.len());
        let mut rest: &mut [u32] = &mut counts;
        for g in &groups {
            let len = (grid.value_offsets[g.end] - grid.value_offsets[g.start]) as usize;
            let (head, tail) = rest.split_at_mut(len);
            slices.push(head);
            rest = tail;
        }
        groups
            .par_iter()
            .zip(slices.into_par_iter())
            .for_each(|(g, cnt)| {
                let vbase = grid.value_offsets[g.start];
                for t in g.clone() {
                    let (_, levels) = grid.list(t as TermId);
                    let off = (grid.value_offsets[t] - vbase) as usize;
                    for &l in levels {
                        cnt[off + l as usize] += 1;
                    }
                }
            });
        Self { counts }
    }

    /// Counts of `t`'s distinct values (parallel to [`GridIndex::term_values`]).
    pub fn term<'a>(&'a self, grid: &GridIndex, t: TermId) -> &'a [u32] {
        let (lo, hi) = (
            grid.value_offsets[t as usize] as usize,
            grid.value_offsets[t as usize + 1] as usize,
        );
        &self.counts[lo..hi]
    }
}

/// Borrowed view of one term's histogram.
#[derive(Clone, Copy, Debug)]
pub struct TermHist<'a> {
    /// The term's distinct values, strictly ascending.
    pub values: &'a [f32],
    /// Posting count of each value.
    pub counts: &'a [u32],
}

impl TermHist<'_> {
    /// Owned [`Hist`] copy (counts widened to `u64`), for the fitters.
    pub fn to_hist(&self) -> Hist {
        Hist {
            values: self.values.to_vec(),
            counts: self.counts.iter().map(|&c| c as u64).collect(),
        }
    }

    /// Number of postings of the term.
    pub fn total(&self) -> u64 {
        self.counts.iter().map(|&c| c as u64).sum()
    }
}

/// Histogram view of term `t`.
pub fn term_hist<'a>(grid: &'a GridIndex, counts: &'a TermCounts, t: TermId) -> TermHist<'a> {
    TermHist {
        values: grid.term_values(t),
        counts: counts.term(grid, t),
    }
}

/// Global histogram over all postings, by merging the per-term `(value, count)` pairs.
///
/// Per-thread hash maps keyed by the value's bit pattern (for positive floats the bit order is
/// the numeric order) are merged by integer addition, so the result is independent of thread
/// count and scheduling; the final sort makes the order canonical.
pub fn global_hist(grid: &GridIndex, counts: &TermCounts) -> Hist {
    let groups = term_groups(&grid.offsets, 1 << 20, 1 << 16);
    let merged: FxHashMap<u32, u64> = groups
        .par_iter()
        .fold(FxHashMap::<u32, u64>::default, |mut m, g| {
            for t in g.clone() {
                let th = term_hist(grid, counts, t as TermId);
                for (&v, &c) in th.values.iter().zip(th.counts) {
                    *m.entry(v.to_bits()).or_insert(0) += c as u64;
                }
            }
            m
        })
        .reduce(FxHashMap::default, |a, b| {
            let (mut big, small) = if a.len() >= b.len() { (a, b) } else { (b, a) };
            for (k, c) in small {
                *big.entry(k).or_insert(0) += c;
            }
            big
        });
    let mut pairs: Vec<(u32, u64)> = merged.into_iter().collect();
    pairs.sort_unstable_by_key(|&(k, _)| k);
    Hist {
        values: pairs.iter().map(|&(k, _)| f32::from_bits(k)).collect(),
        counts: pairs.iter().map(|&(_, c)| c).collect(),
    }
}

/// Decimal digits of `q` (percent) kept by [`floor_value`]: `q` is an exact multiple of
/// `10^-FLOOR_Q_DECIMALS` percent.
const FLOOR_Q_DECIMALS: usize = 9;

/// Parses `q` from its shortest round-trip decimal form into units of `10^-9` percent;
/// errors if it needs more than 9 decimals (it could not be represented exactly).
fn q_to_units(q: f64) -> Result<u128> {
    ensure!(
        q.is_finite() && (0.0..=100.0).contains(&q),
        "floor percentile {q} out of range"
    );
    let q = if q == 0.0 { 0.0 } else { q }; // normalise -0.0
    let text = format!("{q}"); // f64 Display never uses an exponent
    let (int, frac) = text.split_once('.').unwrap_or((&text, ""));
    ensure!(
        frac.len() <= FLOOR_Q_DECIMALS,
        "floor percentile {q} has more than {FLOOR_Q_DECIMALS} decimals"
    );
    let mut units: u128 = int.parse()?;
    for i in 0..FLOOR_Q_DECIMALS {
        let d = frac.as_bytes().get(i).map_or(0, |b| (b - b'0') as u128);
        units = units * 10 + d;
    }
    Ok(units)
}

/// The floor `f(q)` of spec section 4.2: for `q > 0` (percent) the value `v_k` of the smallest
/// `k` with cumulative count `>= ceil(q * N / 100)`; for `q = 0` the minimum.
///
/// The rank is computed in exact `u128` arithmetic on the decimal value of `q` (read from its
/// shortest round-trip form, at most 9 decimals, otherwise an error), so e.g. `q = 0.1` is
/// exactly one per mille and `q = 0.10001` over 1,000 postings needs rank 2.
pub fn floor_value(hist: &Hist, q_percent: f64) -> Result<f32> {
    ensure!(!hist.is_empty(), "floor of an empty histogram");
    let units = q_to_units(q_percent)?;
    if units == 0 {
        return Ok(hist.min());
    }
    // Summed in u128 so that a hand-built histogram whose total overflows u64 cannot panic.
    let n: u128 = hist.counts.iter().map(|&c| c as u128).sum();
    let denom = 100u128 * 10u128.pow(FLOOR_Q_DECIMALS as u32);
    let target = (units * n).div_ceil(denom).clamp(1, n);
    let mut cum = 0u128;
    for (&v, &c) in hist.values.iter().zip(&hist.counts) {
        cum += c as u128;
        if cum >= target {
            return Ok(v);
        }
    }
    Ok(hist.max())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn hist_invariants() {
        assert!(Hist::new(vec![1.0, 2.0], vec![1, 1]).is_ok());
        assert!(Hist::new(vec![2.0, 1.0], vec![1, 1]).is_err());
        assert!(Hist::new(vec![1.0, 1.0], vec![1, 1]).is_err());
        assert!(Hist::new(vec![0.0], vec![1]).is_err());
        assert!(Hist::new(vec![1.0], vec![0]).is_err());
        assert!(Hist::new(vec![1.0], vec![]).is_err());
    }

    #[test]
    fn term_counts_and_global_hist_match_brute_force() {
        let (grid, inv) = toy_grid(11, 1500, 25);
        let counts = TermCounts::build(&grid);
        assert_eq!(counts.counts.len(), grid.values.len());
        let mut brute: std::collections::BTreeMap<u32, u64> = Default::default();
        for t in 0..grid.num_terms() {
            let th = term_hist(&grid, &counts, t);
            assert_eq!(th.total(), grid.df(t));
            let (_, w) = inv.list(t);
            for (&v, &c) in th.values.iter().zip(th.counts) {
                let want = w.iter().filter(|x| x.to_bits() == v.to_bits()).count();
                assert_eq!(c as usize, want);
            }
            for &x in w {
                *brute.entry(x.to_bits()).or_default() += 1;
            }
        }
        let g = global_hist(&grid, &counts);
        assert_eq!(g.total(), grid.num_postings());
        let want: Vec<(u32, u64)> = brute.into_iter().collect();
        let got: Vec<(u32, u64)> = g
            .values
            .iter()
            .zip(&g.counts)
            .map(|(&v, &c)| (v.to_bits(), c))
            .collect();
        assert_eq!(got, want);
        Hist::new(g.values.clone(), g.counts.clone()).unwrap();
    }

    #[test]
    fn global_level_map_maps_to_global_indices() {
        let (grid, _) = toy_grid(12, 800, 10);
        let counts = TermCounts::build(&grid);
        let g = global_hist(&grid, &counts);
        let mut out = Vec::new();
        for t in 0..grid.num_terms() {
            g.global_level_map(grid.term_values(t), &mut out).unwrap();
            assert_eq!(out.len(), grid.term_values(t).len());
            for (&gi, &v) in out.iter().zip(grid.term_values(t)) {
                assert_eq!(g.values[gi as usize].to_bits(), v.to_bits());
                assert_eq!(g.index_of(v), Some(gi as usize));
            }
        }
        assert!(g.global_level_map(&[1234.5], &mut out).is_err());
    }

    #[test]
    fn totals_that_overflow_are_rejected_and_never_panic() {
        assert!(Hist::new(vec![1.0, 2.0], vec![u64::MAX, 1]).is_err());
        assert!(Hist::new(vec![1.0, 2.0], vec![u64::MAX - 1, 1]).is_ok());
        let big = Hist::new(vec![1.0], vec![u64::MAX]).unwrap();
        assert_eq!(big.total(), u64::MAX);
        assert_eq!(floor_value(&big, 100.0).unwrap(), 1.0);
        // A hand-built histogram bypassing `new` still must not panic in `floor_value`.
        let raw = Hist {
            values: vec![1.0, 2.0],
            counts: vec![u64::MAX, 1],
        };
        assert_eq!(floor_value(&raw, 100.0).unwrap(), 2.0);
        assert_eq!(floor_value(&raw, 50.0).unwrap(), 1.0);
    }

    #[test]
    fn floor_uses_exact_integer_percentiles() {
        // N = 1000: q=0.1% -> 1 posting, q=1% -> 10, q=25% -> 250.
        let h = Hist::new(
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1, 9, 240, 750], // cumulative 1, 10, 250, 1000
        )
        .unwrap();
        assert_eq!(floor_value(&h, 0.0).unwrap(), 1.0);
        assert_eq!(floor_value(&h, 0.1).unwrap(), 1.0); // target 1
        assert_eq!(floor_value(&h, 1.0).unwrap(), 2.0); // target 10
        assert_eq!(floor_value(&h, 1.1).unwrap(), 3.0); // target 11
        assert_eq!(floor_value(&h, 25.0).unwrap(), 3.0); // target 250
        assert_eq!(floor_value(&h, 25.0001).unwrap(), 4.0); // target 251
        assert_eq!(floor_value(&h, 100.0).unwrap(), 4.0);
        // Tiny q on a tiny histogram still needs at least one posting.
        let tiny = Hist::new(vec![5.0], vec![3]).unwrap();
        assert_eq!(floor_value(&tiny, 0.0001).unwrap(), 5.0);
        // Finer than the old 1e-4 percent resolution: 0.10001% of 1000 postings = 1.0001 -> rank 2.
        let two = Hist::new(vec![1.0, 2.0], vec![1, 999]).unwrap();
        assert_eq!(floor_value(&two, 0.1).unwrap(), 1.0);
        assert_eq!(floor_value(&two, 0.10001).unwrap(), 2.0);
        assert!(floor_value(&two, 0.1000000001).is_err()); // 10 decimals: not representable
        assert_eq!(floor_value(&two, -0.0).unwrap(), 1.0);
        assert!(floor_value(&two, f64::NAN).is_err());
        assert!(floor_value(&h, -1.0).is_err());
        assert!(floor_value(&h, 101.0).is_err());
        assert!(floor_value(&Hist::default(), 1.0).is_err());
    }
}
