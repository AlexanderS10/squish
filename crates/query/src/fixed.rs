//! Fixed-point query scoring (Phase 3 spec §4).
//!
//! Every query term contributes `lut[c] = max(1, round_half_even(w_q * P[c] * 2^s))` (`u32`) per
//! posting with code `c`, where `P` is the term's codebook. The product `w_q * P[c]` of two `f32`s
//! is exact in `f64` (24 + 24 mantissa bits < 53) and scaling by a power of two is exact, so the
//! only rounding is the final one. The exponent `s` is the **largest** one in
//! [`MIN_EXP`]`..=`[`MAX_EXP`] for which every bound fits a `u32` and the bounds' sum does too
//! ([`choose_scale`]); then no document score can overflow, and because integer addition is
//! associative every traversal (TAAT, DAAT, MaxScore with any pruning, a clipped layout of the
//! same base) yields the **same integer** for a document.
//!
//! The scale must depend only on the query and the *original* (unclipped) term bounds, so that a
//! clipped layout scores exactly like its base (spec §4.3, §6.1); callers pass those bounds.

use anyhow::{Result, bail, ensure};

/// Smallest scale exponent tried.
pub const MIN_EXP: i32 = -60;
/// Largest scale exponent tried.
pub const MAX_EXP: i32 = 60;

/// `2^s` as an exact `f64` (built from exponent bits; valid for `MIN_EXP..=MAX_EXP`).
#[inline]
pub fn pow2(s: i32) -> f64 {
    debug_assert!((MIN_EXP..=MAX_EXP).contains(&s));
    f64::from_bits(((s + 1023) as u64) << 52)
}

/// `round_half_even(w * p * 2^s)` as an integer, or `None` if it exceeds `u32::MAX` (or is not
/// finite). Checked **before** any cast: `f64 as u32` would saturate silently.
#[inline]
pub fn scaled(w: f32, p: f32, s: i32) -> Option<u64> {
    let x = (w as f64 * p as f64 * pow2(s)).round_ties_even();
    if x.is_finite() && x >= 0.0 && x <= u32::MAX as f64 {
        Some(x as u64)
    } else {
        None
    }
}

/// One bound item: a cursor's query weight and its upper-bound value (`max_value`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundItem {
    /// Query term weight (`> 0`, finite).
    pub w: f32,
    /// Largest reconstructed value of the list (`>= 0`; `0` for an empty list).
    pub u: f32,
}

/// `true` iff exponent `s` is admissible for `items`: every `round(w·u·2^s) <= u32::MAX` and
/// `Σ max(1, round(w·u·2^s)) <= u32::MAX` (summed in `u64`). Items with `u == 0` are skipped
/// (empty lists contribute nothing). Admissibility is monotone (non-increasing) in `s`.
pub fn admissible(items: &[BoundItem], s: i32) -> bool {
    let mut sum = 0u64;
    for it in items {
        if it.u <= 0.0 {
            continue;
        }
        match scaled(it.w, it.u, s) {
            Some(v) => sum += v.max(1),
            None => return false,
        }
        if sum > u32::MAX as u64 {
            return false;
        }
    }
    true
}

/// The largest admissible exponent in `MIN_EXP..=MAX_EXP` (spec §4.2): start from
/// `floor(log2(u32::MAX / Σ w·u))`, move up while the next exponent is admissible, down while the
/// current one is not. Errors when no exponent is admissible (never silent). Queries whose items
/// are all empty get `MAX_EXP` (no LUT is ever built for them).
pub fn choose_scale(items: &[BoundItem]) -> Result<i32> {
    for it in items {
        ensure!(
            it.w.is_finite() && it.w > 0.0 && it.u.is_finite() && it.u >= 0.0,
            "invalid bound item {it:?}"
        );
    }
    let total: f64 = items
        .iter()
        .filter(|it| it.u > 0.0)
        .map(|it| it.w as f64 * it.u as f64)
        .sum();
    let mut s = if total > 0.0 {
        ((u32::MAX as f64 / total).log2().floor() as i64).clamp(MIN_EXP as i64, MAX_EXP as i64)
            as i32
    } else {
        MAX_EXP
    };
    if admissible(items, s) {
        while s < MAX_EXP && admissible(items, s + 1) {
            s += 1;
        }
    } else {
        while s > MIN_EXP && !admissible(items, s) {
            s -= 1;
        }
        if !admissible(items, s) {
            bail!("no admissible fixed-point scale in {MIN_EXP}..={MAX_EXP} for {items:?}");
        }
    }
    Ok(s)
}

/// Appends `lut[c] = max(1, round(w·points[c]·2^s))` for `c in 0..=max_code` to `out` (only the
/// reachable codes: entries above the list's maximum are never built). Errors if an entry does
/// not fit `u32` (the caller's scale was not chosen from this list's bound). Returns the number of
/// entries clamped from 0 to 1.
pub fn push_lut(
    w: f32,
    points: &[f32],
    max_code: usize,
    s: i32,
    out: &mut Vec<u32>,
) -> Result<u32> {
    ensure!(
        max_code < points.len(),
        "max code {max_code} outside a codebook of {} points",
        points.len()
    );
    let mut clamped = 0u32;
    for &p in &points[..=max_code] {
        let Some(v) = scaled(w, p, s) else {
            bail!("LUT entry w={w} p={p} s={s} overflows u32");
        };
        if v == 0 {
            clamped += 1;
        }
        out.push(v.max(1) as u32);
    }
    Ok(clamped)
}

/// Setting A (quantize -> clip, spec §6.1) LUTs from a term's base LUT and cap code `cc`:
/// `low[c] = lut[min(c, cc)]` for every reachable code, and `high[c] = lut[c] - lut[cc]` for
/// `c > cc` (`high[c] = 0` for `c <= cc`, which a high list never stores). For every code,
/// `low[c] + high[c] == lut[c]` exactly, and the bounds are `low = lut[cc]`,
/// `high = lut[max] - lut[cc]`.
pub fn clip_a_luts(lut: &[u32], cc: usize) -> (Vec<u32>, Vec<u32>) {
    let (mut low, mut high) = (Vec::new(), Vec::new());
    push_clip_a_low(lut, cc, &mut low);
    push_clip_a_high(lut, cc, &mut high);
    (low, high)
}

/// Appends the setting A *low* LUT `low[c] = lut[min(c, cc)]` of `lut` to `out` (no temporaries).
pub fn push_clip_a_low(lut: &[u32], cc: usize, out: &mut Vec<u32>) {
    assert!(
        cc < lut.len(),
        "cap code {cc} outside a LUT of {}",
        lut.len()
    );
    out.extend((0..lut.len()).map(|c| lut[c.min(cc)]));
}

/// Appends the setting A *high* LUT `high[c] = lut[c] - lut[cc]` for `c > cc` (zero for
/// `c <= cc`) of `lut` to `out`. `lut` is non-decreasing, so no entry underflows.
pub fn push_clip_a_high(lut: &[u32], cc: usize, out: &mut Vec<u32>) {
    assert!(
        cc < lut.len(),
        "cap code {cc} outside a LUT of {}",
        lut.len()
    );
    let cap = lut[cc];
    out.extend(
        lut.iter()
            .enumerate()
            .map(|(c, &v)| if c > cc { v - cap } else { 0 }),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    fn brute(items: &[BoundItem]) -> Option<i32> {
        (MIN_EXP..=MAX_EXP).rev().find(|&s| admissible(items, s))
    }

    #[test]
    fn pow2_is_exact() {
        for s in MIN_EXP..=MAX_EXP {
            assert_eq!(pow2(s), 2f64.powi(s));
        }
    }

    #[test]
    fn scale_is_the_exact_maximum_on_adversarial_inputs() {
        let mut x = 0xC0FF_EE00_1234_5678u64;
        let mags = [
            1e-30f32, 1e-12, 1e-6, 0.01, 1.0, 3.7, 256.0, 1e6, 1e12, 1e30,
        ];
        for trial in 0..3000 {
            let n = 1 + (xorshift(&mut x) % 300) as usize;
            let items: Vec<BoundItem> = (0..n)
                .map(|_| {
                    let w = mags[(xorshift(&mut x) % 10) as usize]
                        * (1.0 + (xorshift(&mut x) % 1000) as f32 / 1000.0);
                    let u = if xorshift(&mut x).is_multiple_of(17) {
                        0.0
                    } else {
                        mags[(xorshift(&mut x) % 10) as usize]
                            * (1.0 + (xorshift(&mut x) % 1000) as f32 / 1000.0)
                    };
                    BoundItem { w, u }
                })
                .collect();
            match (choose_scale(&items), brute(&items)) {
                (Ok(s), Some(b)) => assert_eq!(s, b, "trial {trial}"),
                (Err(_), None) => {}
                (a, b) => panic!("trial {trial}: {a:?} vs {b:?}"),
            }
        }
    }

    #[test]
    fn scaled_accepts_exactly_u32_max_and_rejects_above() {
        // 65_535 · 65_537 = 2^32 − 1 exactly (both are exact f32 integers).
        assert_eq!(scaled(65_535.0, 65_537.0, 0), Some(u32::MAX as u64));
        assert_eq!(scaled(65_535.0, 65_538.0, 0), None);
        assert_eq!(scaled(65_535.0, 65_537.0, 1), None);
        assert_eq!(scaled(f32::MAX, f32::MAX, 0), None);
    }

    #[test]
    fn single_cursor_at_the_u32_edge_is_not_saturated() {
        // One huge bound: the old "cast then check" would saturate to u32::MAX and pass.
        let items = [BoundItem { w: 1e30, u: 1e30 }];
        assert!(choose_scale(&items).is_err(), "1e60 · 2^-60 > u32::MAX");
        let items = [BoundItem { w: 4.0, u: 1.0 }];
        let s = choose_scale(&items).unwrap();
        let v = scaled(4.0, 1.0, s).unwrap();
        assert!(v <= u32::MAX as u64 && scaled(4.0, 1.0, s + 1).is_none());
        // Sum of many bounds stays within u32.
        let items = vec![BoundItem { w: 1.0, u: 1.0 }; 300];
        let s = choose_scale(&items).unwrap();
        let sum: u64 = items.iter().map(|i| scaled(i.w, i.u, s).unwrap()).sum();
        assert!(sum <= u32::MAX as u64);
        assert!(300 * scaled(1.0, 1.0, s + 1).unwrap() > u32::MAX as u64);
        // Empty / all-empty queries.
        assert_eq!(choose_scale(&[]).unwrap(), MAX_EXP);
        assert_eq!(
            choose_scale(&[BoundItem { w: 1.0, u: 0.0 }]).unwrap(),
            MAX_EXP
        );
        assert!(
            choose_scale(&[BoundItem {
                w: f32::NAN,
                u: 1.0
            }])
            .is_err()
        );
        assert!(choose_scale(&[BoundItem { w: 0.0, u: 1.0 }]).is_err());
    }

    #[test]
    fn lut_is_monotone_bounded_and_counts_clamps() {
        let points = [1e-12f32, 1e-3, 0.5, 0.75, 3.0];
        let items = [BoundItem { w: 2.0, u: 3.0 }];
        let s = choose_scale(&items).unwrap();
        let mut lut = Vec::new();
        let clamped = push_lut(2.0, &points, 4, s, &mut lut).unwrap();
        assert_eq!(lut.len(), 5);
        assert!(lut.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(lut[4] as u64, scaled(2.0, 3.0, s).unwrap());
        assert!(lut.iter().all(|&v| v >= 1));
        assert_eq!(clamped, 1, "1e-12·2 · 2^{s} rounds to 0 and is clamped");
        // Only reachable codes are built; a scale too large for an unreachable point errors.
        let mut l2 = Vec::new();
        push_lut(2.0, &[1.0, 1e30], 0, s, &mut l2).unwrap();
        assert_eq!(l2.len(), 1);
        assert!(push_lut(2.0, &[1.0, 1e30], 1, s, &mut l2).is_err());
        assert!(push_lut(2.0, &[1.0], 1, s, &mut l2).is_err());
    }

    #[test]
    fn clip_a_luts_reconstruct_exactly() {
        let lut = [1u32, 1, 5, 9, 9, 40, 1000];
        for cc in 0..lut.len() {
            let (low, high) = clip_a_luts(&lut, cc);
            for c in 0..lut.len() {
                assert_eq!(low[c] + high[c], lut[c], "cc={cc} c={c}");
                assert!(low[c] <= lut[cc]);
            }
            assert_eq!(*low.iter().max().unwrap(), lut[cc]);
            assert_eq!(*high.iter().max().unwrap(), lut[lut.len() - 1] - lut[cc]);
        }
    }
}
