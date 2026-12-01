//! Codebook families (spec section 4.2): `lin-raw`, `lin-floor(q)`, `log(q)`, weighted
//! `kmeans(p)` and `quantile`, all fitted on a [`Hist`] with `n = 2^b` codes.
//!
//! All arithmetic is `f64`; points are rounded to the nearest `f32` and thresholds are placed at
//! the exact boundary of the **stored** `f32` points and rounded up (see
//! [`crate::codebook::round_up_f32`]). Every fitter validates its codebook before returning.
//!
//! Exactness notes:
//! * `kmeans` and `quantile` return the **exact grid** (one point per distinct value, zero
//!   distortion) whenever `|H| <= n`.
//! * Floors saturate: with `f >= max` (degenerate) the codebook is the single point `max`.
//! * The Lloyd iteration is deterministic: fixed initialisation by weighted cell cutting,
//!   direct Neumaier-compensated `f64` centroid sums (prefix sums only cut the initial cells), repair of empty cells by splitting the largest-SSE cell.

use crate::codebook::{Codebook, Midpoint};
use crate::hist::{Hist, floor_value};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Hard cap on Lloyd steps (spec: 1,000).
pub const MAX_LLOYD_STEPS: u32 = 1000;

/// A codebook family with its parameters (`q` in percent, `p` the k-means weight exponent).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    /// `r_i = (i + 1) * max / n`, `r_{n-1} = max`: "lazy" scale-by-max.
    LinRaw,
    /// Linear between the floor `f(q)` and `max`; values below the floor saturate to code 0.
    LinFloor {
        /// Floor percentile in percent of postings.
        q: f64,
    },
    /// Geometric between the floor `f(q)` and `max`.
    Log {
        /// Floor percentile in percent of postings (`0` = the native minimum).
        q: f64,
    },
    /// Lloyd-Max with bin weights `c * w^p`.
    KMeans {
        /// Weight exponent (`0` = plain Lloyd-Max control).
        p: u32,
    },
    /// Equal-count cells (control).
    Quantile,
}

impl Family {
    /// Exponent `p` of the weight `c * w^p` used for the recorded distortion (`0` for every
    /// family except `KMeans`).
    pub fn weight_exponent(&self) -> u32 {
        match self {
            Family::KMeans { p } => *p,
            _ => 0,
        }
    }
}

/// Diagnostics of one fit (spec section 4.2 "Record ...").
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FitInfo {
    /// Lloyd steps performed (`0` for non-iterative families and exact grids).
    pub iters: u32,
    /// `false` only if the 1,000-step cap was hit before the cells stopped changing.
    pub converged: bool,
    /// Empty-cell repair steps performed (excluded from the monotone-distortion property).
    pub repairs: u32,
    /// Number of codes actually used (`<= 2^b`).
    pub points_used: u32,
    /// Adjacent points that collapsed to the same `f32` and were merged.
    pub points_merged: u32,
    /// `sum c * v^p * (v - decode(encode(v)))^2` over the histogram, computed by encoding every
    /// value with the stored codebook (`p` = the k-means exponent, `0` for other families).
    pub distortion: f64,
    /// `f >= max`: the floor swallowed the whole range and the codebook is the single point `max`.
    pub degenerate: bool,
}

/// Result of [`fit`].
#[derive(Clone, Debug, PartialEq)]
pub struct Fitted {
    /// The validated codebook.
    pub codebook: Codebook,
    /// Fit diagnostics.
    pub info: FitInfo,
    /// The floor `f(q)` for `lin-floor` / `log` (the saturation threshold), `None` otherwise.
    pub floor: Option<f32>,
}

/// Fits `family` with `b` bits (`1..=8`) to `hist`.
pub fn fit(family: Family, b: u32, hist: &Hist) -> Result<Fitted> {
    ensure!((1..=8).contains(&b), "bit-width {b} outside 1..=8");
    ensure!(
        !hist.is_empty(),
        "cannot fit a codebook to an empty histogram"
    );
    if let Family::KMeans { p } = family {
        ensure!(p <= 2, "k-means exponent p = {p} outside {{0, 1, 2}}");
    }
    let n = 1usize << b;
    let mut info = FitInfo {
        converged: true,
        ..FitInfo::default()
    };
    let mut floor = None;
    let codebook = match family {
        Family::LinRaw => {
            let max = hist.max() as f64;
            let raw: Vec<f64> = (0..n)
                .map(|i| {
                    if i == n - 1 {
                        max
                    } else {
                        (i + 1) as f64 * max / n as f64
                    }
                })
                .collect();
            formula_codebook(raw, Midpoint::Arithmetic, &mut info)?
        }
        Family::LinFloor { q } => {
            let f = floor_value(hist, q)?;
            floor = Some(f);
            floored(hist, f, n, Midpoint::Arithmetic, &mut info)?
        }
        Family::Log { q } => {
            let f = floor_value(hist, q)?;
            floor = Some(f);
            floored(hist, f, n, Midpoint::Geometric, &mut info)?
        }
        Family::KMeans { p } => fit_kmeans(hist, n, p, &mut info)?,
        Family::Quantile => fit_quantile(hist, n)?,
    };
    codebook.validate()?;
    info.points_used = codebook.num_points() as u32;
    info.distortion = distortion(hist, &codebook, family.weight_exponent());
    Ok(Fitted {
        codebook,
        info,
        floor,
    })
}

/// `sum c * v^p * (v - decode(encode(v)))^2`, encoding the histogram with `cb` itself.
pub fn distortion(hist: &Hist, cb: &Codebook, p: u32) -> f64 {
    let mut codes = Vec::new();
    cb.encode_sorted(&hist.values, &mut codes);
    let mut sum = 0.0f64;
    for ((&v, &c), &code) in hist.values.iter().zip(&hist.counts).zip(&codes) {
        let e = v as f64 - cb.decode(code) as f64;
        sum += c as f64 * (v as f64).powi(p as i32) * e * e;
    }
    sum
}

/// Rounds formula points to `f32`, merges collapsed neighbours (counted in `points_merged`) and
/// derives the thresholds from the stored points.
///
/// Points that underflow to `0.0` in `f32` (possible for `lin-raw` on subnormal ranges) are
/// folded into the first positive point, since every stored point must be `> 0`; the last raw
/// point is `max > 0`, so a positive point always exists.
fn formula_codebook(raw: Vec<f64>, rule: Midpoint, info: &mut FitInfo) -> Result<Codebook> {
    let mut pts: Vec<f32> = Vec::with_capacity(raw.len());
    for r in raw {
        let p = r as f32;
        if p <= 0.0 || pts.last() == Some(&p) {
            info.points_merged += 1;
        } else {
            pts.push(p);
        }
    }
    Codebook::from_points(pts, rule)
}

/// `lin-floor` / `log` points: `r_0 := f`, `r_{n-1} := max` (both exact), interior linear or
/// geometric; the degenerate `f >= max` case is a single point at `max`.
fn floored(hist: &Hist, f: f32, n: usize, rule: Midpoint, info: &mut FitInfo) -> Result<Codebook> {
    let max = hist.max();
    if f >= max {
        info.degenerate = true;
        return Codebook::new(vec![max], vec![]);
    }
    let (lo, hi) = (f as f64, max as f64);
    let raw: Vec<f64> = (0..n)
        .map(|i| {
            if i == 0 {
                lo
            } else if i == n - 1 {
                hi
            } else {
                let x = i as f64 / (n - 1) as f64;
                match rule {
                    Midpoint::Arithmetic => lo + x * (hi - lo),
                    Midpoint::Geometric => lo * (hi / lo).powf(x),
                }
            }
        })
        .collect();
    formula_codebook(raw, rule, info)
}

// ---------------------------------------------------------------------------------------------
// Cell cutting (shared by quantile and the k-means initialisation)
// ---------------------------------------------------------------------------------------------

/// Drops cuts `>= h` (cells would be empty) and deduplicates; the first start is always 0.
/// `raw` must be non-decreasing. The cells are the non-empty ranges between consecutive starts.
fn dedup_starts(raw: &[usize], h: usize) -> Vec<usize> {
    let mut starts = vec![0usize];
    for &s in raw {
        if s < h && starts.last() != Some(&s) {
            starts.push(s);
        }
    }
    starts
}

/// Quantile cell starts for integer weights (exact `u128` comparison of
/// `(sum_{i<=e_j} c_i) * n >= j * N`).
fn quantile_starts(counts: &[u64], n: usize) -> Vec<usize> {
    let mut cum = Vec::with_capacity(counts.len());
    let mut acc = 0u128;
    for &c in counts {
        acc += c as u128;
        cum.push(acc);
    }
    let total = acc;
    let raw: Vec<usize> = (1..n)
        .map(|j| {
            let e = cum.partition_point(|&s| s * (n as u128) < j as u128 * total);
            e + 1
        })
        .collect();
    dedup_starts(&raw, counts.len())
}

/// Fits an equal-mass quantile codebook with at most `n` levels, placing each point at its
/// cell's count-weighted mean and thresholds at cell starts.
fn fit_quantile(hist: &Hist, n: usize) -> Result<Codebook> {
    let h = hist.len();
    if h <= n {
        // Exact grid: boundaries are the data values themselves.
        return Codebook::new(hist.values.clone(), hist.values[1..].to_vec());
    }
    let starts = quantile_starts(&hist.counts, n);
    let mut points = Vec::with_capacity(starts.len());
    let mut thresholds = Vec::with_capacity(starts.len() - 1);
    for (i, &lo) in starts.iter().enumerate() {
        let hi = starts.get(i + 1).copied().unwrap_or(h);
        let (mut sw, mut swv) = (Neumaier::default(), Neumaier::default());
        for k in lo..hi {
            let c = hist.counts[k] as f64;
            sw.add(c);
            swv.add(c * hist.values[k] as f64);
        }
        // The mean lies in [v_lo, v_{hi-1}] mathematically; clamp against rounding so that
        // `points[i-1] < threshold_i <= points[i]` is guaranteed.
        let mean =
            (swv.value() / sw.value()).clamp(hist.values[lo] as f64, hist.values[hi - 1] as f64);
        points.push(mean as f32);
        if i > 0 {
            thresholds.push(hist.values[lo]);
        }
    }
    Codebook::new(points, thresholds)
}

// ---------------------------------------------------------------------------------------------
// Weighted Lloyd-Max
// ---------------------------------------------------------------------------------------------

/// Neumaier (improved Kahan-Babuska) compensated `f64` accumulator.
#[derive(Clone, Copy, Default)]
struct Neumaier {
    sum: f64,
    comp: f64,
}

impl Neumaier {
    /// Adds `x` to the compensated running sum.
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total (`sum + comp`).
    fn value(&self) -> f64 {
        self.sum + self.comp
    }
}

/// Neumaier prefix sums (`out[0] = 0`), forced monotone non-decreasing (compensation can make
/// the raw running value dip by an ulp).
fn neumaier_prefix(items: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut out = vec![0.0f64];
    let mut acc = Neumaier::default();
    for x in items {
        acc.add(x);
        let v = acc.value().max(out[out.len() - 1]);
        out.push(v);
    }
    out
}

/// Weighted 1-D Lloyd state over a histogram; a *cell* is a contiguous index range
/// `starts[i]..starts[i + 1]` (the last one ends at `|H|`).
///
/// The iteration runs in the **stored representation** (see [`Lloyd::stored_codebook`]), so that
/// "converged" means a fixed point of the codebook that is actually returned.
struct Lloyd<'a> {
    v: &'a [f32],
    /// Per-entry weight `c * v^p` (finite, `> 0`).
    w: Vec<f64>,
    /// Per-entry `w * v`.
    wv: Vec<f64>,
    /// Neumaier prefix sums of `w`, used only to cut the initial cells.
    m0: Vec<f64>,
}

impl<'a> Lloyd<'a> {
    /// Precomputes per-bin weights `c * v^p`, weighted values `w * v`, and cumulative weight
    /// prefix sums for weighted 1-D Lloyd-Max iteration.
    fn new(hist: &'a Hist, p: u32) -> Result<Self> {
        let w: Vec<f64> = hist
            .values
            .iter()
            .zip(&hist.counts)
            .map(|(&v, &c)| c as f64 * (v as f64).powi(p as i32))
            .collect();
        ensure!(
            w.iter().all(|x| x.is_finite() && *x > 0.0),
            "k-means weights c * v^{p} must be finite and positive"
        );
        let wv: Vec<f64> = w
            .iter()
            .zip(&hist.values)
            .map(|(&w, &v)| w * v as f64)
            .collect();
        let m0 = neumaier_prefix(w.iter().copied());
        Ok(Self {
            v: &hist.values,
            w,
            wv,
            m0,
        })
    }

    /// Number of distinct histogram entries (`|H|`).
    fn h(&self) -> usize {
        self.v.len()
    }

    /// End (exclusive) of cell `i`.
    fn end(&self, starts: &[usize], i: usize) -> usize {
        starts.get(i + 1).copied().unwrap_or(self.h())
    }

    /// Deterministic initial cells: weighted cell cutting with `u_i = c_i v_i^p`; if that yields
    /// fewer than `n` cells, `n` cells are forced with a forward then backward clamp.
    /// Requires `|H| > n`.
    fn init(&self, n: usize) -> Vec<usize> {
        let h = self.h();
        let total = self.m0[h];
        let cum = &self.m0[1..];
        let raw: Vec<usize> = (1..n)
            .map(|j| {
                let thr = j as f64 * total;
                (cum.partition_point(|&s| s * (n as f64) < thr) + 1).min(h)
            })
            .collect();
        let starts = dedup_starts(&raw, h);
        if starts.len() >= n {
            return starts;
        }
        // s_0 = 0, s_n = |H|; forward clamp s_j >= s_{j-1} + 1, then backward s_j <= s_{j+1} - 1.
        let mut s = Vec::with_capacity(n + 1);
        s.push(0usize);
        s.extend(raw.iter().copied());
        s.push(h);
        for j in 1..n {
            s[j] = s[j].max(s[j - 1] + 1);
        }
        for j in (1..n).rev() {
            s[j] = s[j].min(s[j + 1] - 1);
        }
        s.pop();
        s
    }

    /// Weighted centroid of the non-empty cell `lo..hi` by **direct** compensated summation
    /// (prefix-sum differences cancel catastrophically), clamped into the cell's value range.
    fn centroid(&self, lo: usize, hi: usize) -> f64 {
        let (mut sw, mut swv) = (Neumaier::default(), Neumaier::default());
        for k in lo..hi {
            sw.add(self.w[k]);
            swv.add(self.wv[k]);
        }
        (swv.value() / sw.value()).clamp(self.v[lo] as f64, self.v[hi - 1] as f64)
    }

    /// One Lloyd half-step in the stored representation: every cell's points is its `f64`
    /// centroid rounded to the nearest `f32`; cells whose rounded points coincide are merged
    /// (defensive: cannot happen, centroids lie in disjoint value ranges of distinct `f32`s;
    /// counted in `merged`) and the codebook gets exact rounded-up midpoint thresholds. `starts`
    /// is updated to the merged cells. Requires every cell non-empty.
    ///
    /// `prev` is the `(starts, points)` of the previous step: a cell whose `(lo, hi)` range is
    /// unchanged keeps its previous point (the centroid is a pure function of the range, so this
    /// is bitwise identical to recomputing it).
    fn stored_codebook(
        &self,
        starts: &mut Vec<usize>,
        merged: &mut u32,
        prev: Option<(&[usize], &[f32])>,
    ) -> Result<Codebook> {
        let h = self.h();
        let mut pts: Vec<f32> = (0..starts.len())
            .map(|i| {
                let (lo, hi) = (starts[i], self.end(starts, i));
                if let Some((ps, pp)) = prev
                    && let Ok(j) = ps.binary_search(&lo)
                    && ps.get(j + 1).copied().unwrap_or(h) == hi
                {
                    return pp[j];
                }
                self.centroid(lo, hi) as f32
            })
            .collect();
        while let Some(i) = pts.windows(2).position(|w| w[0] == w[1]) {
            starts.remove(i + 1);
            pts.remove(i + 1);
            pts[i] = self.centroid(starts[i], self.end(starts, i)) as f32;
            *merged += 1;
        }
        Codebook::from_points(pts, Midpoint::Arithmetic)
    }

    /// Cells produced by encoding the histogram with `cb` (`v >= threshold` goes up); cells may
    /// be empty.
    fn encode_cells(&self, cb: &Codebook) -> Vec<usize> {
        let mut s = Vec::with_capacity(cb.num_points());
        s.push(0usize);
        for &t in &cb.thresholds {
            s.push(self.v.partition_point(|&x| x < t));
        }
        s
    }

    /// Directly computed `sum w (v - r)^2` of the cell `lo..hi` around its own centroid.
    fn sse(&self, lo: usize, hi: usize) -> f64 {
        let r = self.centroid(lo, hi);
        (lo..hi)
            .map(|k| {
                let e = self.v[k] as f64 - r;
                self.w[k] * e * e
            })
            .sum()
    }

    /// Repairs empty cells: while any cell is empty, delete it and split the cell with the
    /// largest SSE among those with `>= 2` entries (ties to the lower index) at its weighted
    /// median, clamped so that both halves are non-empty. Returns the number of repairs.
    ///
    /// SSEs are computed once per call (only if a repair is needed) and cached per cell; each
    /// repair recomputes just the two halves of the split cell. Terminates: each step removes
    /// one empty cell and adds none; a splittable cell always exists because there are fewer
    /// cells than entries (`|H| > n`).
    fn repair(&self, starts: &mut Vec<usize>) -> u32 {
        let empty =
            |starts: &[usize]| (0..starts.len()).find(|&i| starts[i] == self.end(starts, i));
        if empty(starts).is_none() {
            return 0;
        }
        let mut cache: Vec<f64> = (0..starts.len())
            .map(|i| {
                let (lo, hi) = (starts[i], self.end(starts, i));
                if hi > lo { self.sse(lo, hi) } else { 0.0 }
            })
            .collect();
        let mut repairs = 0;
        while let Some(i) = empty(starts) {
            starts.remove(i);
            cache.remove(i);
            let mut best: Option<(f64, usize)> = None;
            for k in 0..starts.len() {
                let (lo, hi) = (starts[k], self.end(starts, k));
                if hi - lo >= 2 && best.is_none_or(|(b, _)| cache[k] > b) {
                    best = Some((cache[k], k));
                }
            }
            let (_, k) = best.expect("no splittable cell although |H| exceeds the cell count");
            let (lo, hi) = (starts[k], self.end(starts, k));
            let total: f64 = self.w[lo..hi].iter().sum();
            let mut acc = 0.0;
            let mut split = hi - 1;
            for (off, &wk) in self.w[lo..hi].iter().enumerate() {
                acc += wk;
                if acc * 2.0 >= total {
                    split = lo + off + 1;
                    break;
                }
            }
            let split = split.clamp(lo + 1, hi - 1);
            starts.insert(k + 1, split);
            cache[k] = self.sse(lo, split);
            cache.insert(k + 1, self.sse(split, hi));
            repairs += 1;
        }
        repairs
    }

    /// Centroids of all cells in `f64` (plain-Lloyd analysis in tests).
    #[cfg(test)]
    fn centroids(&self, starts: &[usize]) -> Vec<f64> {
        (0..starts.len())
            .map(|i| self.centroid(starts[i], self.end(starts, i)))
            .collect()
    }

    /// Nearest-point reassignment against `f64` points (midpoint boundaries, `v >= boundary`
    /// goes up); cells may be empty. Plain textbook Lloyd step, tests only.
    #[cfg(test)]
    fn assign(&self, points: &[f64]) -> Vec<usize> {
        let mut s = vec![0usize];
        for j in 1..points.len() {
            let boundary = (points[j - 1] + points[j]) / 2.0;
            s.push(self.v.partition_point(|&x| (x as f64) < boundary));
        }
        s
    }
}

/// Weighted Lloyd-Max in the stored representation (spec section 4.2, refined by review):
/// each step sets the points to the `f32`-rounded centroids of the current cells, builds the
/// real codebook (rounded-up thresholds) and re-derives the cells by **encoding** the histogram
/// with it. Converged iff a step leaves the cells unchanged **and** needed no repair, so the
/// returned codebook's encoder reproduces the cells whose centroids are its points. If the
/// 1,000-step cap is hit, the codebook of the last step is returned with `converged = false`.
fn fit_kmeans(hist: &Hist, n: usize, p: u32, info: &mut FitInfo) -> Result<Codebook> {
    fit_kmeans_impl(hist, n, p, info, true)
}

/// [`fit_kmeans`]; `reuse` toggles the unchanged-cell centroid reuse (results are identical,
/// the switch exists so a test can prove it).
fn fit_kmeans_impl(
    hist: &Hist,
    n: usize,
    p: u32,
    info: &mut FitInfo,
    reuse: bool,
) -> Result<Codebook> {
    let h = hist.len();
    if h <= n {
        // Exact grid; midpoints (rounded up) keep it the nearest-point quantizer off-grid.
        return Codebook::from_points(hist.values.clone(), Midpoint::Arithmetic);
    }
    let lm = Lloyd::new(hist, p)?;
    let mut starts = lm.init(n);
    info.converged = false;
    let mut last: Option<Codebook> = None;
    let mut prev: Option<(Vec<usize>, Vec<f32>)> = None;
    for step in 1..=MAX_LLOYD_STEPS {
        let cache = prev.as_ref().map(|(s, p)| (s.as_slice(), p.as_slice()));
        let cur = lm.stored_codebook(&mut starts, &mut info.points_merged, cache)?;
        let mut next = lm.encode_cells(&cur);
        let repaired = lm.repair(&mut next);
        info.repairs += repaired;
        info.iters = step;
        let fixed = repaired == 0 && next == starts;
        if reuse {
            prev = Some((starts.clone(), cur.points.clone()));
        }
        last = Some(cur);
        if fixed {
            info.converged = true;
            break;
        }
        starts = next;
    }
    Ok(last.expect("at least one Lloyd step runs"))
}

/// Midpoint of `a` and `b` rounded up to `f32` (exposed for tests of the boundary rule).
#[cfg(test)]
fn mid_up(a: f32, b: f32) -> f32 {
    crate::codebook::round_up_f32((a as f64 + b as f64) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    const FAMILIES: [Family; 11] = [
        Family::LinRaw,
        Family::LinFloor { q: 0.0 },
        Family::LinFloor { q: 1.0 },
        Family::LinFloor { q: 25.0 },
        Family::Log { q: 0.0 },
        Family::Log { q: 5.0 },
        Family::KMeans { p: 0 },
        Family::KMeans { p: 1 },
        Family::KMeans { p: 2 },
        Family::Quantile,
        Family::Log { q: 100.0 },
    ];

    fn hist(values: &[f32], counts: &[u64]) -> Hist {
        Hist::new(values.to_vec(), counts.to_vec()).unwrap()
    }

    /// Random + adversarial histograms of spec section 9 item 1.
    fn corpus() -> Vec<(String, Hist)> {
        let one = 1.0f32;
        let mut v: Vec<(String, Hist)> = vec![
            ("single".into(), hist(&[0.37], &[5])),
            ("two".into(), hist(&[0.5, 3.0], &[2, 9])),
            (
                "ulp3".into(),
                hist(&[one, one.next_up(), one.next_up().next_up()], &[3, 1, 4]),
            ),
            (
                "ulp-many".into(),
                Hist::new(
                    (0..40)
                        .scan(1.0f32, |x, _| {
                            let r = *x;
                            *x = x.next_up();
                            Some(r)
                        })
                        .collect(),
                    vec![2; 40],
                )
                .unwrap(),
            ),
            (
                "integers".into(),
                Hist::new((1..=256).map(|i| i as f32).collect(), vec![3; 256]).unwrap(),
            ),
            (
                "ties-ends".into(),
                Hist::new(
                    (1..=300).map(|i| i as f32 * 0.01).collect(),
                    (1..=300)
                        .map(|i| if i == 1 || i == 300 { 5_000_000 } else { 1 })
                        .collect(),
                )
                .unwrap(),
            ),
            (
                "tiny-n".into(),
                hist(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 1, 1, 1]),
            ),
        ];
        for (i, (h, lo, hi, mc)) in [
            (20, 0.1, 4.0, 5u64),
            (300, 1e-8, 4.0, 1000),
            (3000, 1e-3, 14.8, 100_000),
            (50, 5.96e-8, 3.7, 3),
            (700, 0.34, 14.81, 10),
        ]
        .into_iter()
        .enumerate()
        {
            v.push((
                format!("rand{i}"),
                random_hist(100 + i as u64, h, lo, hi, mc),
            ));
        }
        v
    }

    fn check_invariants(name: &str, fam: Family, b: u32, hist: &Hist) -> Fitted {
        let n = 1usize << b;
        let f = fit(fam, b, hist).unwrap_or_else(|e| panic!("{name} {fam:?} b={b}: {e:#}"));
        let cb = &f.codebook;
        let ctx = format!("{name} {fam:?} b={b}");
        cb.validate().unwrap();
        assert!(cb.num_points() >= 1 && cb.num_points() <= n, "{ctx}");
        assert_eq!(f.info.points_used as usize, cb.num_points(), "{ctx}");
        // decode strictly increasing, encode(points[i]) == i
        for (i, &p) in cb.points.iter().enumerate() {
            assert_eq!(cb.encode(p) as usize, i, "{ctx}");
        }
        assert!(cb.thresholds.windows(2).all(|p| p[0] < p[1]), "{ctx}");
        // monotone encode over the histogram, the thresholds and their neighbours
        let mut probes: Vec<f32> = hist.values.clone();
        for &t in &cb.thresholds {
            probes.extend([t, t.next_up(), t.next_down()]);
        }
        probes.extend([f32::MIN_POSITIVE, 1e-9, 1e3]);
        probes.sort_by(f32::total_cmp);
        let codes: Vec<u8> = probes.iter().map(|&w| cb.encode(w)).collect();
        assert!(codes.windows(2).all(|p| p[0] <= p[1]), "{ctx}");
        // exact against the stored thresholds
        for (i, &t) in cb.thresholds.iter().enumerate() {
            assert_eq!(cb.encode(t) as usize, i + 1, "{ctx}");
            assert_eq!(cb.encode(t.next_down()) as usize, i, "{ctx}");
        }
        assert!(
            f.info.distortion >= 0.0 && f.info.distortion.is_finite(),
            "{ctx}"
        );
        f
    }

    #[test]
    fn codebook_invariants_for_every_family() {
        for (name, h) in corpus() {
            for fam in FAMILIES {
                for b in 1..=8 {
                    check_invariants(&name, fam, b, &h);
                }
            }
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let h = hist(&[1.0, 2.0], &[1, 1]);
        assert!(fit(Family::LinRaw, 0, &h).is_err());
        assert!(fit(Family::LinRaw, 9, &h).is_err());
        assert!(fit(Family::LinRaw, 4, &Hist::default()).is_err());
        assert!(fit(Family::Log { q: 101.0 }, 4, &h).is_err());
    }

    #[test]
    fn floor_clamping_endpoints_and_saturation() {
        for (name, h) in corpus() {
            for fam in FAMILIES {
                let (Family::LinFloor { q } | Family::Log { q }) = fam else {
                    continue;
                };
                for b in [3u32, 4, 8] {
                    let n = 1usize << b;
                    let f = check_invariants(&name, fam, b, &h);
                    let floor = f.floor.expect("floor families report the floor");
                    assert_eq!(floor, floor_value(&h, q).unwrap());
                    let cb = &f.codebook;
                    if f.info.degenerate {
                        assert!(floor >= h.max());
                        assert_eq!(cb.points, vec![h.max()]);
                        continue;
                    }
                    assert_eq!(cb.decode(0), floor, "{name} {fam:?} b={b}");
                    assert_eq!(*cb.points.last().unwrap(), h.max(), "{name} {fam:?} b={b}");
                    assert!(cb.num_points() <= n);
                    // w < f encodes to code 0, and the saturation count matches brute force.
                    let (mut sat, mut brute) = (0u64, 0u64);
                    for (&v, &c) in h.values.iter().zip(&h.counts) {
                        if cb.encode(v) == 0 && v < floor {
                            sat += c;
                        }
                        if v < floor {
                            brute += c;
                            assert_eq!(cb.encode(v), 0);
                        }
                    }
                    assert_eq!(sat, brute);
                    assert_eq!(cb.encode(f32::MIN_POSITIVE), 0);
                }
            }
        }
    }

    #[test]
    fn degenerate_floor_is_a_single_point() {
        let h = hist(&[1.0, 2.0, 3.0], &[1, 1, 100]);
        // q=50 -> target 51 postings -> floor = 3.0 = max.
        for fam in [Family::LinFloor { q: 50.0 }, Family::Log { q: 50.0 }] {
            let f = fit(fam, 4, &h).unwrap();
            assert!(f.info.degenerate);
            assert_eq!(f.codebook.points, vec![3.0]);
            assert!(f.codebook.thresholds.is_empty());
            assert_eq!(f.codebook.encode(0.001), 0);
        }
        assert!(
            !fit(Family::LinFloor { q: 0.0 }, 4, &h)
                .unwrap()
                .info
                .degenerate
        );
    }

    /// Brute-force nearest stored point (absolute error), ties go up.
    fn nearest_abs(points: &[f32], w: f32) -> usize {
        let mut best = 0;
        for i in 1..points.len() {
            let (da, db) = (
                (w as f64 - points[best] as f64).abs(),
                (w as f64 - points[i] as f64).abs(),
            );
            if db <= da {
                best = i;
            }
        }
        best
    }

    /// Brute-force nearest stored point in `|ln(r / w)|`, ties up. `w` lies between `ra < rb`
    /// and is closer to `rb` iff `w^2 >= ra * rb`; both sides are exact in `f64` (48-bit
    /// products of `f32`s), so no logarithm is evaluated.
    fn nearest_geo(points: &[f32], w: f32) -> usize {
        let mut best = 0;
        for i in 1..points.len() {
            let (ra, rb, w) = (points[best] as f64, points[i] as f64, w as f64);
            if w >= rb || (w > ra && w * w >= ra * rb) {
                best = i;
            }
        }
        best
    }

    #[test]
    fn error_bounds() {
        let mut rng = Rng(77);
        for (name, h) in corpus() {
            for b in [3u32, 4, 6, 8] {
                let n = (1usize << b) as f64;
                let mut probes: Vec<f32> = h.values.clone();
                for _ in 0..300 {
                    probes.push((h.min() as f64 + rng.unit() * (h.max() - h.min()) as f64) as f32);
                }
                // log-spaced probes: the geometric families live on the ratio scale
                let (ln_lo, ln_hi) = ((h.min() as f64).ln(), (h.max() as f64).ln());
                for _ in 0..300 {
                    probes.push((ln_lo + rng.unit() * (ln_hi - ln_lo)).exp() as f32);
                }
                probes.retain(|&w| w > 0.0);
                // lin-raw: |w - r| <= delta/2 (+ulp) on [delta/2, max]
                let f = fit(Family::LinRaw, b, &h).unwrap();
                let delta = h.max() as f64 / n;
                let maxulp = (h.max().next_up() - h.max()) as f64;
                for &w in &probes {
                    let r = f.codebook.decode(f.codebook.encode(w)) as f64;
                    let ulp = (w.next_up() - w) as f64;
                    if w as f64 >= delta / 2.0 && f.codebook.num_points() == (1 << b) {
                        assert!(
                            (w as f64 - r).abs() <= delta / 2.0 + 4.0 * ulp + 2.0 * maxulp,
                            "lin-raw {name} b={b} w={w} r={r}"
                        );
                    }
                    assert_eq!(
                        f.codebook.encode(w) as usize,
                        nearest_abs(&f.codebook.points, w)
                    );
                }
                // lin-floor: same bound on [f, max], nearest-point
                let f = fit(Family::LinFloor { q: 1.0 }, b, &h).unwrap();
                if !f.info.degenerate {
                    let fl = f.floor.unwrap() as f64;
                    let delta = (h.max() as f64 - fl) / (n - 1.0);
                    let maxulp = (h.max().next_up() - h.max()) as f64;
                    for &w in &probes {
                        let r = f.codebook.decode(f.codebook.encode(w)) as f64;
                        let ulp = (w.next_up() - w) as f64;
                        if w as f64 >= fl && f.codebook.num_points() == (1 << b) {
                            assert!(
                                (w as f64 - r).abs()
                                    <= delta / 2.0 + 4.0 * ulp + 2.0 * maxulp + 1e-6 * delta,
                                "lin-floor {name} b={b}"
                            );
                        }
                        assert_eq!(
                            f.codebook.encode(w) as usize,
                            nearest_abs(&f.codebook.points, w)
                        );
                    }
                }
                // log: decode(encode(w)) is the nearest stored point in |ln(r/w)| (ties up),
                // checked by brute force on exact products (no logarithms).
                for q in [0.0, 1.0, 10.0] {
                    let lf = fit(Family::Log { q }, b, &h).unwrap();
                    for &w in &probes {
                        assert_eq!(
                            lf.codebook.encode(w) as usize,
                            nearest_geo(&lf.codebook.points, w),
                            "log q={q} {name} b={b} w={w}"
                        );
                    }
                }
                // log: r/w in [rho^-1/2, rho^1/2] (1 +- ulp) on [f, max], rho = (max/f)^(1/(n-1))
                let f = fit(Family::Log { q: 1.0 }, b, &h).unwrap();
                if !f.info.degenerate && f.codebook.num_points() == (1 << b) {
                    let fl = f.floor.unwrap() as f64;
                    let rho = (h.max() as f64 / fl).powf(1.0 / (n - 1.0));
                    for &w in &probes {
                        if (w as f64) < fl {
                            continue;
                        }
                        let r = f.codebook.decode(f.codebook.encode(w)) as f64;
                        let ratio = r / w as f64;
                        let tol = 1.0 + 1e-5;
                        assert!(
                            ratio <= rho.sqrt() * tol && ratio >= tol.recip() / rho.sqrt(),
                            "log {name} b={b} w={w} r={r} rho={rho}"
                        );
                    }
                }
                // kmeans: decode(encode(w)) is a nearest point (brute force, ties up)
                for p in [0, 1, 2] {
                    let f = fit(Family::KMeans { p }, b, &h).unwrap();
                    for &w in &probes {
                        assert_eq!(
                            f.codebook.encode(w) as usize,
                            nearest_abs(&f.codebook.points, w),
                            "kmeans p={p} {name} b={b} w={w}"
                        );
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ k-means

    /// Direct distortion of cells `starts` around their (direct) centroids, in f64.
    fn cell_distortion(lm: &Lloyd, starts: &[usize]) -> f64 {
        (0..starts.len())
            .map(|i| {
                let (lo, hi) = (starts[i], lm.end(starts, i));
                lm.sse(lo, hi)
            })
            .sum()
    }

    /// Distortion after each Lloyd step (`bool` = a repair happened in that step).
    fn trace(hist: &Hist, n: usize, p: u32) -> Vec<(f64, bool)> {
        let lm = Lloyd::new(hist, p).unwrap();
        let mut starts = lm.init(n);
        let mut out = vec![(cell_distortion(&lm, &starts), false)];
        for _ in 0..MAX_LLOYD_STEPS {
            let pts = lm.centroids(&starts);
            let mut next = lm.assign(&pts);
            let repaired = lm.repair(&mut next) > 0;
            out.push((cell_distortion(&lm, &next), repaired));
            if next == starts {
                break;
            }
            starts = next;
        }
        out
    }

    #[test]
    fn kmeans_distortion_is_monotone_over_plain_lloyd_steps() {
        for (name, h) in corpus() {
            for p in [0, 1, 2] {
                for b in [2u32, 3, 4, 5] {
                    if h.len() <= (1 << b) {
                        continue;
                    }
                    let t = trace(&h, 1 << b, p);
                    for w in t.windows(2) {
                        if !w[1].1 {
                            assert!(
                                w[1].0 <= w[0].0 * (1.0 + 1e-12),
                                "{name} p={p} b={b}: {} -> {}",
                                w[0].0,
                                w[1].0
                            );
                        }
                    }
                }
            }
        }
    }

    /// Plain textbook weighted Lloyd from the same initial cells.
    fn brute_lloyd(hist: &Hist, n: usize, p: u32) -> Vec<f64> {
        let lm = Lloyd::new(hist, p).unwrap();
        let starts = lm.init(n);
        let wts: Vec<f64> = hist
            .values
            .iter()
            .zip(&hist.counts)
            .map(|(&v, &c)| c as f64 * (v as f64).powi(p as i32))
            .collect();
        let m = starts.len();
        let mut pts: Vec<f64> = (0..m)
            .map(|i| {
                let (lo, hi) = (starts[i], lm.end(&starts, i));
                let sw: f64 = wts[lo..hi].iter().sum();
                (lo..hi)
                    .map(|k| wts[k] * hist.values[k] as f64)
                    .sum::<f64>()
                    / sw
            })
            .collect();
        for _ in 0..MAX_LLOYD_STEPS {
            let (mut sw, mut swv) = (vec![0.0; m], vec![0.0; m]);
            for (k, &v) in hist.values.iter().enumerate() {
                let mut best = 0;
                for i in 1..m {
                    if (v as f64 - pts[i]).abs() <= (v as f64 - pts[best]).abs() {
                        best = i;
                    }
                }
                sw[best] += wts[k];
                swv[best] += wts[k] * v as f64;
            }
            assert!(sw.iter().all(|&s| s > 0.0), "brute force hit an empty cell");
            let new: Vec<f64> = (0..m).map(|i| swv[i] / sw[i]).collect();
            let done = new
                .iter()
                .zip(&pts)
                .all(|(a, b)| (a - b).abs() <= 1e-13 * b.abs());
            pts = new;
            if done {
                break;
            }
        }
        pts
    }

    #[test]
    fn kmeans_matches_brute_force_weighted_lloyd() {
        for (seed, h, lo, hi, mc) in [(1u64, 60usize, 0.05, 4.0, 40u64), (2, 200, 1e-4, 3.7, 500)] {
            let hist = random_hist(seed, h, lo, hi, mc);
            for p in [0u32, 1, 2] {
                for b in [2u32, 3, 4] {
                    let f = fit(Family::KMeans { p }, b, &hist).unwrap();
                    assert!(f.info.converged);
                    assert_eq!(f.info.repairs, 0, "fixture should not need repairs");
                    let want = brute_lloyd(&hist, 1 << b, p);
                    assert_eq!(f.codebook.num_points(), want.len());
                    for (got, w) in f.codebook.points.iter().zip(&want) {
                        assert!(
                            ((*got as f64) - w).abs() <= 1e-5 * w.abs(),
                            "p={p} b={b}: {got} vs {w}"
                        );
                    }
                }
            }
        }
    }

    /// Weighted centroid of the cell of `hist` that `cb` encodes to `code`, by direct compensated
    /// summation (independent of the fitter's bookkeeping).
    fn encoded_cell_centroid(hist: &Hist, cb: &Codebook, p: u32, code: usize) -> Option<f32> {
        let (mut sw, mut swv) = (Neumaier::default(), Neumaier::default());
        let mut any = false;
        for (&v, &c) in hist.values.iter().zip(&hist.counts) {
            if cb.encode(v) as usize == code {
                let w = c as f64 * (v as f64).powi(p as i32);
                sw.add(w);
                swv.add(w * v as f64);
                any = true;
            }
        }
        any.then(|| (swv.value() / sw.value()) as f32)
    }

    /// A converged k-means fit is a fixed point of its own *stored* encoder: every stored point
    /// is the `f32`-rounded weighted centroid of the cell that the stored thresholds encode.
    fn assert_stored_fixed_point(name: &str, hist: &Hist, p: u32, f: &Fitted) {
        assert!(f.info.converged, "{name} p={p}: not converged");
        for (i, &pt) in f.codebook.points.iter().enumerate() {
            let c = encoded_cell_centroid(hist, &f.codebook, p, i)
                .unwrap_or_else(|| panic!("{name} p={p}: empty final cell {i}"));
            assert_eq!(c, pt, "{name} p={p} cell {i}");
        }
    }

    #[test]
    fn kmeans_converged_result_is_a_fixed_point_of_the_stored_encoder() {
        let mut checked = 0;
        for (name, h) in corpus() {
            for p in [0u32, 1, 2] {
                for b in [1u32, 2, 3, 4, 5] {
                    if h.len() <= (1 << b) {
                        continue;
                    }
                    let f = fit(Family::KMeans { p }, b, &h).unwrap();
                    assert!(f.info.iters >= 1);
                    assert_stored_fixed_point(&format!("{name} b={b}"), &h, p, &f);
                    checked += 1;
                }
            }
        }
        assert!(checked >= 60, "only {checked} fits checked");
        for (seed, hn) in [(5u64, 120usize), (6, 500)] {
            let hist = random_hist(seed, hn, 1e-3, 5.0, 200);
            for p in [0u32, 1, 2] {
                let f = fit(Family::KMeans { p }, 3, &hist).unwrap();
                assert_stored_fixed_point("rand", &hist, p, &f);
            }
        }
    }

    /// Sol: Lloyd on f64 midpoints reported convergence while the stored (rounded-up) thresholds
    /// encoded a different cell split.
    #[test]
    fn regression_stored_encoder_fixed_point_sol() {
        let h = hist(
            &[0.375, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
            &[
                24_000_000, 6_000_001, 30_000_000, 30_000_000, 30_000_000, 30_000_000, 30_000_000,
                30_000_000, 30_000_000,
            ],
        );
        let f = fit(Family::KMeans { p: 0 }, 3, &h).unwrap();
        assert_stored_fixed_point("sol", &h, 0, &f);
        f.codebook.validate().unwrap();
    }

    /// Sol: prefix-sum differences gave finite but wrong centroids here.
    #[test]
    fn regression_direct_centroids_sol_cancellation() {
        let h = hist(
            &[
                1.0,
                1.01,
                1.02,
                1.03,
                1.04,
                1.05,
                1.06,
                1.4f32,
                1.4f32.next_up(),
            ],
            &[8_841_815, 1, 1, 1, 1, 1, 1, 1, 1],
        );
        let f = fit(Family::KMeans { p: 2 }, 3, &h).unwrap();
        assert_stored_fixed_point("sol-cancel", &h, 2, &f);
        // the top cell holds only the two 1.4 values: its centroid is ~1.4, not garbage
        let top = *f.codebook.points.last().unwrap();
        assert!((top - 1.4).abs() < 1e-6, "top point {top}");
    }

    /// Neon: b=1, counts [1e16, 1, 1]: the upper cell {2, 3} has centroid exactly 2.5.
    #[test]
    fn regression_direct_centroids_neon_huge_counts() {
        let h = hist(&[1.0, 2.0, 3.0], &[10_000_000_000_000_000u64, 1, 1]);
        let f = fit(Family::KMeans { p: 0 }, 1, &h).unwrap();
        assert_eq!(f.codebook.points, vec![1.0, 2.5]);
        assert_stored_fixed_point("neon", &h, 0, &f);
    }

    /// Neon: plain Kahan prefix sums can decrease; the Neumaier prefix is forced monotone.
    #[test]
    fn prefix_sums_are_monotone_and_init_is_valid() {
        let h = hist(&[0.01, 0.1, 0.2], &[10_000, 900_719_925_474_099_400, 1]);
        let w: Vec<f64> = h
            .values
            .iter()
            .zip(&h.counts)
            .map(|(&v, &c)| c as f64 * (v as f64).powi(2))
            .collect();
        let pre = neumaier_prefix(w.iter().copied());
        assert!(pre.windows(2).all(|p| p[0] <= p[1]));
        let lm = Lloyd::new(&h, 2).unwrap();
        let s = lm.init(2);
        assert_eq!(s[0], 0);
        assert!(s.windows(2).all(|p| p[0] < p[1]) && *s.last().unwrap() < 3);
        let f = fit(Family::KMeans { p: 2 }, 1, &h).unwrap();
        f.codebook.validate().unwrap();
        // random monotonicity of the prefix on wide-dynamic-range data
        let hh = random_hist(3, 2000, 1e-8, 4.0, 1_000_000_000);
        let lm = Lloyd::new(&hh, 2).unwrap();
        assert!(lm.m0.windows(2).all(|p| p[0] <= p[1]));
    }

    #[test]
    fn kmeans_rejects_bad_exponents_and_weights() {
        let h = random_hist(4, 100, 0.1, 3.0, 10);
        assert!(fit(Family::KMeans { p: 3 }, 3, &h).is_err());
        // weights c * v^p must be finite and positive: v^2 underflows to 0 only in f32, not f64,
        // but a count of 0 / non-finite value is rejected earlier by Hist::new.
        assert!(Hist::new(vec![f32::INFINITY], vec![1]).is_err());
        let tiny = Hist::new(vec![f32::from_bits(1); 1], vec![1]).unwrap();
        assert!(Lloyd::new(&tiny, 2).is_ok());
    }

    /// End to end: a skewed histogram whose Lloyd steps empty a cell, so `fit` must repair.
    #[test]
    fn kmeans_fit_triggers_and_survives_repair() {
        let (hist, p, b) = repair_fixture();
        let f = fit(Family::KMeans { p }, b, &hist).unwrap();
        assert!(
            f.info.repairs > 0,
            "fixture no longer triggers a repair: {:?}",
            f.info
        );
        assert_eq!(f.codebook.num_points(), 1 << b);
        f.codebook.validate().unwrap();
        // every final cell is non-empty, and a converged fit is a stored fixed point
        for i in 0..f.codebook.num_points() {
            assert!(
                encoded_cell_centroid(&hist, &f.codebook, p, i).is_some(),
                "cell {i} empty"
            );
        }
        if f.info.converged {
            assert_stored_fixed_point("repair", &hist, p, &f);
        }
    }

    #[test]
    fn kmeans_is_lossless_when_the_grid_fits_and_deterministic() {
        let small = random_hist(9, 14, 0.1, 3.0, 9);
        for p in [0, 1, 2] {
            let f = fit(Family::KMeans { p }, 4, &small).unwrap();
            assert_eq!(f.codebook.points, small.values);
            assert_eq!(f.info.distortion, 0.0);
            assert_eq!(f.info.iters, 0);
            assert!(f.info.converged);
            let mut codes = Vec::new();
            f.codebook.encode_sorted(&small.values, &mut codes);
            assert!(codes.iter().enumerate().all(|(i, &c)| c as usize == i));
        }
        let big = random_hist(10, 800, 1e-5, 4.0, 300);
        let a = fit(Family::KMeans { p: 1 }, 4, &big).unwrap();
        let b = fit(Family::KMeans { p: 1 }, 4, &big).unwrap();
        assert_eq!(a, b);
        let bits = |f: &Fitted| -> Vec<u32> {
            f.codebook
                .points
                .iter()
                .chain(&f.codebook.thresholds)
                .map(|x| x.to_bits())
                .collect()
        };
        assert_eq!(bits(&a), bits(&b));
        assert_eq!(a.info.distortion.to_bits(), b.info.distortion.to_bits());
    }

    #[test]
    fn kmeans_stored_distortion_equals_direct_recomputation() {
        let hist = random_hist(21, 400, 1e-4, 4.0, 1000);
        for p in [0u32, 1, 2] {
            let f = fit(Family::KMeans { p }, 4, &hist).unwrap();
            let mut direct = 0.0f64;
            for (&v, &c) in hist.values.iter().zip(&hist.counts) {
                let r = f.codebook.decode(f.codebook.encode(v)) as f64;
                direct += c as f64 * (v as f64).powi(p as i32) * (v as f64 - r) * (v as f64 - r);
            }
            assert_eq!(f.info.distortion, direct);
            assert!(f.info.distortion > 0.0);
        }
    }

    #[test]
    fn weighting_trades_bulk_precision_for_tail_precision() {
        // Abundant tiny weights + a rare, important tail.
        let mut vals = Vec::new();
        let mut cnts = Vec::new();
        for i in 1..=200 {
            vals.push(i as f32 * 1e-3); // bulk in (0, 0.2]
            cnts.push(10_000);
        }
        for i in 1..=100 {
            vals.push(0.2 + i as f32 * 0.03); // tail up to 3.2
            cnts.push(10);
        }
        let h = Hist::new(vals, cnts).unwrap();
        let p0 = fit(Family::KMeans { p: 0 }, 3, &h).unwrap();
        for p in [1u32, 2] {
            let fp = fit(Family::KMeans { p }, 3, &h).unwrap();
            assert_ne!(fp.codebook, p0.codebook);
            // Each p minimises its own weighted distortion, so it beats the p = 0 codebook there.
            let own = distortion(&h, &fp.codebook, p);
            let other = distortion(&h, &p0.codebook, p);
            assert!(own < other, "p={p}: {own} !< {other}");
        }
    }

    #[test]
    fn repair_produces_nonempty_cells_and_terminates() {
        let h = random_hist(31, 40, 0.1, 3.0, 5);
        let lm = Lloyd::new(&h, 1).unwrap();
        // One empty middle cell.
        let mut s = vec![0, 10, 10, 30];
        assert_eq!(lm.repair(&mut s), 1);
        assert_eq!(s.len(), 4);
        assert!(s.windows(2).all(|w| w[0] < w[1]) && *s.last().unwrap() < h.len());
        // Many empty cells, including the first and the last.
        let n = 8;
        let mut s = vec![0, 0, 0, 0, 0, 0, 0, 40.min(h.len())];
        s.truncate(n);
        s[n - 1] = h.len(); // last cell empty as well
        let repairs = lm.repair(&mut s);
        assert!(repairs >= 1);
        assert_eq!(s.len(), n);
        assert!(s[0] == 0 && s.windows(2).all(|w| w[0] < w[1]) && s[n - 1] < h.len());
        // No empties -> untouched.
        let mut s = vec![0, 5, 20];
        assert_eq!(lm.repair(&mut s), 0);
        assert_eq!(s, vec![0, 5, 20]);
        // The split goes to the largest-SSE cell (ties: lower index): cells of equal SSE
        // [1,2] [3,4] [5,6] with a duplicated start.
        let eq = Hist::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![1; 6]).unwrap();
        let lm2 = Lloyd::new(&eq, 0).unwrap();
        let mut s = vec![0, 2, 2, 4];
        lm2.repair(&mut s);
        assert_eq!(s, vec![0, 1, 2, 4]); // split of the lowest-index cell [0,2) at its median
    }

    #[test]
    fn kmeans_with_forced_init_still_gets_n_cells() {
        // A huge first entry swallows every cut: plain cutting yields 2 cells for n = 8.
        let mut vals: Vec<f32> = (1..=20).map(|i| i as f32).collect();
        vals.sort_by(f32::total_cmp);
        let mut cnts = vec![1u64; 20];
        cnts[0] = 1_000_000_000;
        let h = Hist::new(vals, cnts).unwrap();
        let lm = Lloyd::new(&h, 0).unwrap();
        let s = lm.init(8);
        assert_eq!(s.len(), 8);
        assert_eq!(s[0], 0);
        assert!(s.windows(2).all(|w| w[0] < w[1]) && *s.last().unwrap() < 20);
        let f = fit(Family::KMeans { p: 0 }, 3, &h).unwrap();
        assert!(f.codebook.num_points() <= 8);
        f.codebook.validate().unwrap();
    }

    // ------------------------------------------------------------------ quantile

    #[test]
    fn quantile_cut_convention_hand_example() {
        // counts [5,1,1,1,1,1], N = 10, cum = 5,6,7,8,9,10.
        // n = 3: j=1: smallest e with cum*3 >= 10 is e=0 (15) -> next cell starts at 1;
        //        j=2: smallest e with cum*3 >= 20 is e=2 (21) -> next cell starts at 3.
        //        cells [0], [1,2], [3,4,5].
        let h = hist(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[5, 1, 1, 1, 1, 1]);
        assert_eq!(quantile_starts(&h.counts, 3), vec![0, 1, 3]);
        // n = 4: j=1 -> cum*4 >= 10 -> e=0; j=2 -> cum*4 >= 20 -> e=0 (duplicate cut, dropped);
        //        j=3 -> cum*4 >= 30 -> cum >= 8 -> e=3 -> starts 1, 1, 4 -> cells [0], [1,2,3], [4,5].
        assert_eq!(quantile_starts(&h.counts, 4), vec![0, 1, 4]);
        // A cut that would start a cell at |H| is dropped: all mass on the last entry.
        let last = hist(&[1.0, 2.0, 3.0], &[1, 1, 100]);
        assert_eq!(quantile_starts(&last.counts, 4), vec![0]); // every cut is e=2 -> start 3 = |H|
        // End to end through `fit` (n = 4, |H| = 6 > n): 3 cells, so 3 codes.
        let f = fit(Family::Quantile, 2, &h).unwrap();
        assert_eq!(f.codebook.num_points(), 3);
        assert_eq!(f.codebook.thresholds, vec![2.0, 5.0]); // first value of cells 1 and 2
        assert_eq!(f.codebook.points[0], 1.0);
    }

    #[test]
    fn quantile_points_and_thresholds() {
        // n = 3 is not a power of two, so check the pieces directly: starts -> means/thresholds.
        let h = hist(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[1, 1, 1, 1, 1, 1, 1, 1],
        );
        // b = 2 -> n = 4 equal-count cells of two values each.
        let f = fit(Family::Quantile, 2, &h).unwrap();
        assert_eq!(f.codebook.points, vec![1.5, 3.5, 5.5, 7.5]);
        assert_eq!(f.codebook.thresholds, vec![3.0, 5.0, 7.0]); // first value of each next cell
        // Weighted means: cell [3,4] with counts 3,1 -> (9+4)/4.
        let h = hist(&[1.0, 2.0, 3.0, 4.0, 5.0], &[2, 2, 3, 1, 2]);
        // n = 2 cannot be requested (b >= 1 gives n = 2): cum 2,4,7,8,10; N = 10
        //   j=1: cum*2 >= 10 -> cum>=5 -> e=2 -> cells [0..=2] and [3..=4]
        let f = fit(Family::Quantile, 1, &h).unwrap();
        let m0 = (2.0 * 1.0 + 2.0 * 2.0 + 3.0 * 3.0) / 7.0;
        let m1 = (1.0 * 4.0 + 2.0 * 5.0) / 3.0;
        assert_eq!(f.codebook.points, vec![m0 as f32, m1 as f32]);
        assert_eq!(f.codebook.thresholds, vec![4.0]);
    }

    #[test]
    fn quantile_cells_are_balanced_up_to_one_tie_group() {
        for (name, h) in corpus() {
            for b in [2u32, 3, 4, 5] {
                let n = 1usize << b;
                if h.len() <= n {
                    continue;
                }
                let starts = quantile_starts(&h.counts, n);
                assert!(starts.len() <= n && starts[0] == 0);
                assert!(
                    starts.windows(2).all(|w| w[0] < w[1]) && *starts.last().unwrap() < h.len()
                );
                let total = h.total() as f64;
                let cmax = *h.counts.iter().max().unwrap() as f64;
                for i in 0..starts.len() {
                    let hi = starts.get(i + 1).copied().unwrap_or(h.len());
                    let cnt: u64 = h.counts[starts[i]..hi].iter().sum();
                    assert!(cnt > 0);
                    assert!(
                        (cnt as f64) <= total / n as f64 + cmax,
                        "{name} b={b} cell {i}: {cnt} > {} + {cmax}",
                        total / n as f64
                    );
                }
                let f = fit(Family::Quantile, b, &h).unwrap();
                // thresholds are data values; each point lies in its own cell
                for (i, &t) in f.codebook.thresholds.iter().enumerate() {
                    assert_eq!(t, h.values[starts[i + 1]]);
                }
            }
        }
    }

    // ------------------------------------------------------------------ lossless cases

    #[test]
    fn lossless_cases() {
        // lin-raw at b=8 on the integers 1..256.
        let ints = Hist::new((1..=256).map(|i| i as f32).collect(), vec![1; 256]).unwrap();
        let f = fit(Family::LinRaw, 8, &ints).unwrap();
        assert_eq!(f.codebook.points, ints.values);
        assert_eq!(f.info.distortion, 0.0);
        for &v in &ints.values {
            assert_eq!(f.codebook.decode(f.codebook.encode(v)), v);
        }
        // lin-raw at b=8 is lossy elsewhere.
        let other = Hist::new(vec![0.1, 0.2, 7.7], vec![1; 3]).unwrap();
        assert!(fit(Family::LinRaw, 8, &other).unwrap().info.distortion > 0.0);
        // kmeans / quantile with |H| <= n are exact for every b with 2^b >= |H|.
        for (name, h) in corpus() {
            for b in 1..=8u32 {
                if h.len() > (1 << b) {
                    continue;
                }
                for fam in [Family::KMeans { p: 1 }, Family::Quantile] {
                    let f = fit(fam, b, &h).unwrap();
                    assert_eq!(f.codebook.points, h.values, "{name} {fam:?} b={b}");
                    assert_eq!(f.info.distortion, 0.0);
                }
                // floor families are lossy even when |H| <= n
            }
        }
        let h = Hist::new(vec![1.0, 2.0, 3.0], vec![1; 3]).unwrap();
        assert!(
            fit(Family::LinFloor { q: 0.0 }, 4, &h)
                .unwrap()
                .info
                .distortion
                > 0.0
        );
        assert!(fit(Family::Log { q: 0.0 }, 4, &h).unwrap().info.distortion > 0.0);
        // kmeans thresholds on the exact grid are the rounded-up midpoints.
        let f = fit(Family::KMeans { p: 0 }, 4, &h).unwrap();
        assert_eq!(
            f.codebook.thresholds,
            vec![mid_up(1.0, 2.0), mid_up(2.0, 3.0)]
        );
    }

    #[test]
    fn merged_points_are_counted() {
        // Adjacent-ulp range: formula points collapse in f32 and are merged.
        let a = 1.0f32;
        let h = Hist::new(vec![a, a.next_up(), a.next_up().next_up()], vec![1; 3]).unwrap();
        let f = fit(Family::LinFloor { q: 0.0 }, 8, &h).unwrap();
        assert_eq!(f.codebook.num_points(), 3);
        assert_eq!(f.info.points_merged, 256 - 3);
        f.codebook.validate().unwrap();
    }

    /// Subnormal ranges: `lin-raw` points that underflow to 0 are folded into the first
    /// positive point instead of failing validation.
    #[test]
    fn lin_raw_on_subnormals_folds_zero_points() {
        let one_ulp = f32::from_bits(1);
        let h = hist(&[one_ulp], &[7]);
        let f = fit(Family::LinRaw, 3, &h).unwrap();
        assert_eq!(f.codebook.points, vec![one_ulp]);
        assert_eq!(f.info.points_merged, 7); // 7 of the 8 raw points rounded to 0
        assert_eq!(f.info.distortion, 0.0);
        let max = 1e-44f32; // a few subnormal ulps
        assert!(max > 0.0 && max.is_subnormal());
        let h = hist(&[f32::from_bits(2), max], &[1, 1]);
        let f = fit(Family::LinRaw, 8, &h).unwrap();
        f.codebook.validate().unwrap();
        assert!(f.codebook.points.iter().all(|&p| p > 0.0));
        assert_eq!(*f.codebook.points.last().unwrap(), max);
        assert!(f.info.points_merged > 0);
        assert_eq!(f.info.points_merged as usize + f.codebook.num_points(), 256);
        // the other families accept the same histograms
        for fam in FAMILIES {
            check_invariants("subnormal", fam, 4, &h);
        }
    }

    #[test]
    fn centroid_reuse_is_bitwise_identical() {
        let mut checked = 0;
        for (name, h) in corpus() {
            for p in [0u32, 1, 2] {
                for b in [1u32, 2, 3, 4, 6] {
                    if h.len() <= (1 << b) {
                        continue;
                    }
                    let (mut ia, mut ib) = (FitInfo::default(), FitInfo::default());
                    let a = fit_kmeans_impl(&h, 1 << b, p, &mut ia, true).unwrap();
                    let c = fit_kmeans_impl(&h, 1 << b, p, &mut ib, false).unwrap();
                    assert_eq!(a, c, "{name} p={p} b={b}");
                    assert_eq!(ia, ib);
                    checked += 1;
                }
            }
        }
        let (rh, p, b) = repair_fixture();
        let (mut ia, mut ib) = (FitInfo::default(), FitInfo::default());
        assert_eq!(
            fit_kmeans_impl(&rh, 1 << b, p, &mut ia, true).unwrap(),
            fit_kmeans_impl(&rh, 1 << b, p, &mut ib, false).unwrap()
        );
        assert!(checked > 50);
    }

    /// Found by a seeded random search; 10 values, b = 3, p = 1: the first Lloyd step leaves a
    /// cell empty, which is repaired.
    fn repair_fixture() -> (Hist, u32, u32) {
        (
            hist(
                &[1.5, 2.25, 3.5, 7.0, 7.25, 8.25, 8.75, 9.0, 9.5, 10.0],
                &[
                    8192, 268435456, 2048, 1024, 1024, 262144, 131072, 4194304, 268435456, 2,
                ],
            ),
            1,
            3,
        )
    }
}
