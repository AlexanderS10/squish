//! The codebook representation shared by every quantizer family (spec section 4.1).
//!
//! A [`Codebook`] with `m <= 2^b` points maps a positive impact `w` to a code
//! `partition_point(thresholds, |t| t <= w)`, i.e. ties go **up**, and back to
//! `points[code]`. Thresholds are stored explicitly (they cannot always be derived from the
//! points: quantile boundaries are data values), and each is the **smallest `f32` that is
//! `>=` its exact `f64` boundary** ([`round_up_f32`]), which makes encoding with the `t <= w`
//! rule exact against the real-valued boundary for every `f32` input.

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Largest number of points a codebook may hold (`b <= 8`, codes are `u8`).
pub const MAX_POINTS: usize = 256;

/// Smallest `f32` that is `>= m` (spec section 4.1, threshold rounding).
///
/// Round-to-nearest would be wrong: the midpoint of `1.0` and `1.0.next_up()` rounds to `1.0`,
/// which would send `1.0` itself to the upper code under the `t <= w` rule. Requires a finite
/// `m` inside the `f32` range.
pub fn round_up_f32(m: f64) -> f32 {
    let t = m as f32;
    if (t as f64) < m { t.next_up() } else { t }
}

/// Checks the point invariants of a codebook: `1..=MAX_POINTS` points, finite, `> 0`, strictly
/// increasing.
fn validate_points(points: &[f32]) -> Result<()> {
    let m = points.len();
    ensure!(
        (1..=MAX_POINTS).contains(&m),
        "codebook has {m} points (need 1..={MAX_POINTS})"
    );
    if let Some(p) = points.iter().find(|p| !(p.is_finite() && **p > 0.0)) {
        bail!("codebook point {p} is not finite and positive");
    }
    ensure!(
        points.windows(2).all(|p| p[0] < p[1]),
        "codebook points not strictly increasing"
    );
    Ok(())
}

/// Smallest `f32` `t` that is exactly at or above the boundary of the adjacent stored points
/// `lo < hi`, i.e. the smallest `f32` that `encode` must send to the upper code.
///
/// `Arithmetic`: smallest `t` with `2t >= lo + hi`; `Geometric`: smallest `t` with
/// `t^2 >= lo * hi`. The `f64` midpoint is only a starting guess: it can lose `lo` entirely when
/// the points are far apart (`lo = 2^-60`, `hi = 2` gives `(lo + hi) / 2 == 1.0` in `f64`, so
/// `1.0` would be sent to the upper code although `2 * 1.0 < lo + hi`). The guess is therefore
/// corrected with **exact** `f64` tests, which need no extra precision:
/// * `2t - hi >= lo` (for `t >= hi / 2` the subtraction is exact by Sterbenz's lemma; below
///   that it is negative and `lo > 0` rejects it either way);
/// * `t * t >= lo * hi` (products of two `f32`s are exact in `f64`).
///
/// The result lies in `(lo, hi]` and is strictly increasing across adjacent pairs.
pub fn midpoint_threshold(lo: f32, hi: f32, rule: Midpoint) -> f32 {
    let (a, b) = (lo as f64, hi as f64);
    let ok = |t: f32| -> bool {
        match rule {
            Midpoint::Arithmetic => 2.0 * t as f64 - b >= a,
            Midpoint::Geometric => (t as f64) * (t as f64) >= a * b,
        }
    };
    let guess = match rule {
        Midpoint::Arithmetic => (a + b) / 2.0,
        Midpoint::Geometric => (a * b).sqrt(),
    };
    let mut t = round_up_f32(guess).clamp(lo.next_up().min(hi), hi);
    while !ok(t) && t < hi {
        t = t.next_up();
    }
    while t > lo.next_up() && ok(t.next_down()) {
        t = t.next_down();
    }
    t
}

/// How the boundary between two adjacent points is placed by [`Codebook::from_points`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Midpoint {
    /// `(r_i + r_{i+1}) / 2` (linear, k-means).
    Arithmetic,
    /// `sqrt(r_i * r_{i+1})` (log).
    Geometric,
}

/// A scalar quantizer: `points` (reconstruction values) and the `thresholds` between them.
///
/// Invariants (checked by [`Codebook::validate`]): `1 <= points.len() <= 256`; points strictly
/// increasing, finite, `> 0`; `thresholds.len() == points.len() - 1`, strictly increasing, and
/// `points[i] < thresholds[i] <= points[i + 1]`. Together they give `encode(points[i]) == i`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Codebook {
    /// Reconstruction values, strictly increasing.
    pub points: Vec<f32>,
    /// `thresholds[i]` is the smallest value mapped to code `i + 1`.
    pub thresholds: Vec<f32>,
}

impl Codebook {
    /// Builds a codebook from explicit points and thresholds and validates it.
    pub fn new(points: Vec<f32>, thresholds: Vec<f32>) -> Result<Self> {
        let cb = Self { points, thresholds };
        cb.validate()?;
        Ok(cb)
    }

    /// Builds a codebook from its points, placing each threshold at the exact boundary `rule` of
    /// the two adjacent *stored* `f32` points: the smallest `f32` at or above it
    /// ([`midpoint_threshold`]).
    ///
    /// The points are validated first (1..=[`MAX_POINTS`], finite, `> 0`, strictly increasing),
    /// so malformed input is an error and never reaches the threshold arithmetic.
    pub fn from_points(points: Vec<f32>, rule: Midpoint) -> Result<Self> {
        validate_points(&points)?;
        let thresholds = points
            .windows(2)
            .map(|p| midpoint_threshold(p[0], p[1], rule))
            .collect();
        Self::new(points, thresholds)
    }

    /// Number of codes in use (`points_used`).
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// Code of `w`: the number of thresholds `<= w`.
    pub fn encode(&self, w: f32) -> u8 {
        self.thresholds.partition_point(|&t| t <= w) as u8
    }

    /// Reconstruction value of `code` (panics if `code >= num_points()`).
    pub fn decode(&self, code: u8) -> f32 {
        self.points[code as usize]
    }

    /// Encodes ascending `values` with one monotone walk (O(|values| + thresholds)); `out`
    /// receives one code per value and is cleared first. Identical to calling
    /// [`Codebook::encode`] on each value, because the code pointer advances past **every**
    /// threshold `<= value`, duplicates included.
    pub fn encode_sorted(&self, values: &[f32], out: &mut Vec<u8>) {
        out.clear();
        let th = &self.thresholds;
        let mut c = 0usize;
        for &v in values {
            while c < th.len() && th[c] <= v {
                c += 1;
            }
            out.push(c as u8);
        }
    }

    /// Checks every invariant listed on the type.
    pub fn validate(&self) -> Result<()> {
        validate_points(&self.points)?;
        let m = self.points.len();
        ensure!(
            self.thresholds.len() == m - 1,
            "codebook has {} thresholds for {m} points",
            self.thresholds.len()
        );
        ensure!(
            self.thresholds.windows(2).all(|p| p[0] < p[1]),
            "codebook thresholds not strictly increasing"
        );
        for (i, &t) in self.thresholds.iter().enumerate() {
            ensure!(
                self.points[i] < t && t <= self.points[i + 1],
                "threshold {i} = {t} outside ({}, {}]",
                self.points[i],
                self.points[i + 1]
            );
        }
        Ok(())
    }
}

pub use index::lsx::implied_linear_points;

/// The implied linear codebook of range `r` at `b` bits: [`implied_linear_points`] with the
/// Phase 2 arithmetic rounded-up midpoint thresholds ([`Midpoint::Arithmetic`]).
pub fn implied_linear(r: f32, b: u32) -> Result<Codebook> {
    let mut points = Vec::new();
    implied_linear_points(r, b, &mut points)?;
    Codebook::from_points(points, Midpoint::Arithmetic)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_up_is_the_smallest_f32_at_least_m() {
        let one = 1.0f32;
        let mid = (one as f64 + one.next_up() as f64) / 2.0;
        // Round-to-nearest-even sends the midpoint down to 1.0; the rule must go up.
        assert_eq!(mid as f32, 1.0);
        assert_eq!(round_up_f32(mid), one.next_up());
        // Exactly representable boundaries are kept.
        assert_eq!(round_up_f32(1.5), 1.5);
        assert_eq!(round_up_f32(one as f64), one);
        // Property: result >= m and its predecessor < m.
        let mut x = 0x9E3779B97F4A7C15u64;
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let m = (x >> 11) as f64 / (1u64 << 53) as f64 * 3.7 + 1e-9;
            let t = round_up_f32(m);
            assert!(t as f64 >= m);
            assert!((t.next_down() as f64) < m);
        }
    }

    /// Exact integer oracle for the arithmetic boundary: all `f32`s in `[2^-40, 2^40]` are
    /// integer multiples of `2^-63` below `2^104`, so `2t >= lo + hi` is decidable in `i128`.
    fn scaled(x: f32) -> i128 {
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = (bits & 0x7f_ffff) as i128 | (1 << 23);
        // value = mant * 2^(exp - 150); scale by 2^63
        let sh = exp - 150 + 63;
        assert!((0..100).contains(&sh), "outside the oracle's range");
        mant << sh
    }

    #[test]
    fn arithmetic_threshold_is_exact_for_extreme_gaps() {
        // The motivating case: (2^-60 + 2.0) / 2 rounds to 1.0 in f64, yet 1.0 < the boundary.
        let (lo, hi) = (2f32.powi(-60), 2.0f32);
        assert_eq!((lo as f64 + hi as f64) / 2.0, 1.0);
        let cb = Codebook::from_points(vec![lo, hi], Midpoint::Arithmetic).unwrap();
        assert_eq!(cb.thresholds, vec![1.0f32.next_up()]);
        assert_eq!(cb.encode(1.0), 0);
        assert_eq!(cb.encode(1.0f32.next_up()), 1);
        // Randomised against the i128 oracle, including huge gaps and adjacent ulps.
        let mut x = 0x2545F4914F6CDD1Du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for case in 0..20_000u32 {
            let e1 = (next() % 80) as i32 - 40;
            let gap = if case % 3 == 0 {
                (next() % 3) as i32
            } else {
                (next() % 70) as i32
            };
            let e2 = (e1 + gap).min(39);
            let f =
                |e: i32, r: u64| (1.0 + (r % (1 << 23)) as f32 / (1 << 23) as f32) * 2f32.powi(e);
            let (mut lo, mut hi) = (f(e1, next()), f(e2, next()));
            if case % 5 == 0 {
                hi = lo.next_up();
            }
            if lo >= hi {
                std::mem::swap(&mut lo, &mut hi);
            }
            if lo >= hi {
                continue;
            }
            let t = midpoint_threshold(lo, hi, Midpoint::Arithmetic);
            let (l, h) = (scaled(lo), scaled(hi));
            assert!(
                2 * scaled(t) >= l + h,
                "t {t} below boundary of ({lo}, {hi})"
            );
            assert!(
                t.next_down() <= lo || 2 * scaled(t.next_down()) < l + h,
                "t {t} not the smallest for ({lo}, {hi})"
            );
            assert!(lo < t && t <= hi);
        }
    }

    #[test]
    fn geometric_threshold_is_exact_for_extreme_gaps() {
        let mut x = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for case in 0..20_000u32 {
            let e1 = (next() % 200) as i32 - 100;
            let gap = if case % 3 == 0 {
                0
            } else {
                (next() % 120) as i32
            };
            let f =
                |e: i32, r: u64| (1.0 + (r % (1 << 23)) as f32 / (1 << 23) as f32) * 2f32.powi(e);
            let (mut lo, mut hi) = (f(e1, next()), f(e1 + gap, next()));
            if case % 4 == 0 {
                hi = lo.next_up();
            }
            if lo > hi {
                std::mem::swap(&mut lo, &mut hi);
            }
            if lo == hi {
                continue;
            }
            let t = midpoint_threshold(lo, hi, Midpoint::Geometric);
            let sq = |v: f32| v as f64 * v as f64;
            let prod = lo as f64 * hi as f64; // exact
            assert!(sq(t) >= prod, "t {t} below boundary of ({lo}, {hi})");
            assert!(
                t.next_down() <= lo || sq(t.next_down()) < prod,
                "not smallest ({lo}, {hi})"
            );
            assert!(lo < t && t <= hi);
        }
        // e.g. [2^-60, 2.0]: geometric boundary is 2^-29.5
        let cb = Codebook::from_points(vec![2f32.powi(-60), 2.0], Midpoint::Geometric).unwrap();
        assert_eq!(cb.encode(2f32.powi(-31)), 0);
        assert_eq!(cb.encode(2f32.powi(-29)), 1);
    }

    #[test]
    fn thresholds_stay_strictly_increasing_with_wild_points() {
        let pts = vec![
            2f32.powi(-60),
            2f32.powi(-59),
            1.0,
            1.0f32.next_up(),
            2.0,
            1e30,
        ];
        for rule in [Midpoint::Arithmetic, Midpoint::Geometric] {
            let cb = Codebook::from_points(pts.clone(), rule).unwrap();
            assert!(cb.thresholds.windows(2).all(|w| w[0] < w[1]));
            for (i, &p) in cb.points.iter().enumerate() {
                assert_eq!(cb.encode(p) as usize, i);
            }
        }
    }

    #[test]
    fn from_points_rejects_malformed_points_without_panicking() {
        for rule in [Midpoint::Arithmetic, Midpoint::Geometric] {
            for bad in [
                vec![1.0, f32::NAN],
                vec![f32::NAN, 1.0],
                vec![f32::NEG_INFINITY, 1.0],
                vec![1.0, f32::INFINITY],
                vec![-1.0, 1.0],
                vec![0.0, 1.0],
                vec![2.0, 1.0],
                vec![1.0, 1.0],
                vec![],
            ] {
                assert!(Codebook::from_points(bad.clone(), rule).is_err(), "{bad:?}");
            }
        }
        assert!(Codebook::new(vec![1.0, f32::NAN], vec![1.5]).is_err());
    }

    #[test]
    fn adjacent_ulp_points_encode_exactly() {
        let a = 1.0f32;
        let b = a.next_up();
        let c = b.next_up();
        let cb = Codebook::from_points(vec![a, b, c], Midpoint::Arithmetic).unwrap();
        assert_eq!(cb.thresholds, vec![b, c]);
        for (i, &p) in cb.points.iter().enumerate() {
            assert_eq!(cb.encode(p) as usize, i);
        }
    }

    #[test]
    fn validate_rejects_broken_codebooks() {
        let ok = Codebook::new(vec![1.0, 2.0, 4.0], vec![1.5, 3.0]).unwrap();
        assert_eq!(ok.num_points(), 3);
        assert_eq!(ok.encode(0.1), 0);
        assert_eq!(ok.encode(1.5), 1); // ties go up
        assert_eq!(ok.encode(2.9999), 1);
        assert_eq!(ok.encode(3.0), 2);
        assert_eq!(ok.encode(100.0), 2);
        assert_eq!(ok.decode(2), 4.0);
        assert!(Codebook::new(vec![], vec![]).is_err());
        assert!(Codebook::new(vec![2.0, 1.0], vec![1.5]).is_err());
        assert!(Codebook::new(vec![1.0, 1.0], vec![1.0]).is_err());
        assert!(Codebook::new(vec![0.0, 1.0], vec![0.5]).is_err());
        assert!(Codebook::new(vec![1.0, f32::NAN], vec![1.5]).is_err());
        assert!(Codebook::new(vec![1.0, 2.0], vec![]).is_err());
        assert!(Codebook::new(vec![1.0, 2.0], vec![1.0]).is_err()); // t must be > point
        assert!(Codebook::new(vec![1.0, 2.0], vec![2.5]).is_err()); // t must be <= next point
        assert!(Codebook::new(vec![1.0, 2.0, 3.0], vec![2.0, 1.5]).is_err());
        let too_many: Vec<f32> = (1..=257).map(|i| i as f32).collect();
        assert!(Codebook::from_points(too_many, Midpoint::Arithmetic).is_err());
    }

    #[test]
    fn encode_sorted_equals_encode() {
        let cb = Codebook::from_points(vec![0.5, 1.0, 2.0, 8.0], Midpoint::Geometric).unwrap();
        let mut vals: Vec<f32> = vec![0.001, 0.5, 0.7, 0.7072, 1.4, 1.5, 4.0, 5.0, 100.0];
        vals.extend(cb.thresholds.iter().copied());
        vals.extend(cb.thresholds.iter().map(|t| t.next_down()));
        vals.sort_by(f32::total_cmp);
        vals.dedup();
        let mut out = Vec::new();
        cb.encode_sorted(&vals, &mut out);
        let want: Vec<u8> = vals.iter().map(|&v| cb.encode(v)).collect();
        assert_eq!(out, want);
    }

    #[test]
    fn implied_linear_is_exact_monotone_and_ends_at_r() {
        for (r, b) in [
            (1.0f32, 8u32),
            (0.37, 8),
            (12.5, 4),
            (1e-6, 8),
            (3.0e7, 8),
            (1.0, 1),
        ] {
            let cb = implied_linear(r, b).unwrap();
            let n = 1usize << b;
            assert_eq!(cb.num_points(), n);
            assert_eq!(cb.points[n - 1], r);
            for (i, &p) in cb.points.iter().enumerate() {
                let exact = (i + 1) as f64 * r as f64 / n as f64;
                assert_eq!(p, exact as f32, "r={r} b={b} i={i}");
                assert!(p > 0.0);
                assert_eq!(cb.encode(p) as usize, i);
            }
            // Arithmetic thresholds: the residual R itself maps to the top code.
            assert_eq!(cb.encode(r) as usize, n - 1);
            let mut pts = vec![9.0];
            implied_linear_points(r, b, &mut pts).unwrap();
            assert_eq!(pts, cb.points);
        }
        assert!(implied_linear(0.0, 8).is_err());
        assert!(implied_linear(f32::NAN, 8).is_err());
        assert!(implied_linear(f32::INFINITY, 8).is_err());
        assert!(implied_linear(1.0, 0).is_err());
        assert!(implied_linear(1.0, 9).is_err());
        // Subnormal range: points collapse or hit zero, which must be an error, not a panic.
        assert!(implied_linear(f32::from_bits(5), 8).is_err());
    }

    #[test]
    fn serde_round_trip() {
        let cb = Codebook::from_points(vec![0.25, 1.0, 3.0], Midpoint::Arithmetic).unwrap();
        let s = serde_json::to_string(&cb).unwrap();
        let back: Codebook = serde_json::from_str(&s).unwrap();
        assert_eq!(cb, back);
    }
}
