//! Deterministic fixtures shared by the unit tests (no external RNG crate).

use crate::hist::Hist;
use common::TermId;
use index::{ForwardCsr, GridIndex, InvertedIndex, invert};

/// xorshift64 generator.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Histogram with about `h` distinct log-uniform values in `[lo, hi]` and counts in
/// `1..=max_count` (duplicates after `f32` rounding are dropped, so `len() <= h`).
pub fn random_hist(seed: u64, h: usize, lo: f64, hi: f64, max_count: u64) -> Hist {
    let mut rng = Rng(seed | 1);
    let mut vals: Vec<f32> = (0..h)
        .map(|_| (lo.ln() + rng.unit() * (hi.ln() - lo.ln())).exp() as f32)
        .collect();
    vals.sort_by(f32::total_cmp);
    vals.dedup();
    let counts = vals.iter().map(|_| 1 + rng.next() % max_count).collect();
    Hist::new(vals, counts).unwrap()
}

/// A raw random index (many repeated values per list, some empty docs / terms) and its
/// [`GridIndex`].
pub fn toy_grid(seed: u64, docs: usize, terms: u32) -> (GridIndex, InvertedIndex) {
    let mut rng = Rng(seed | 1);
    let rows: Vec<Vec<(TermId, f32)>> = (0..docs)
        .map(|_| {
            let n = (rng.next() % 14) as usize;
            let mut row: Vec<(TermId, f32)> = Vec::new();
            for _ in 0..n {
                // Skew toward low term ids so a few lists are long.
                let a = rng.next() % terms as u64;
                let b = rng.next() % terms as u64;
                let t = a.min(b) as u32;
                if row.iter().all(|&(x, _)| x != t) {
                    let scale = 0.5 + (t % 5) as f32;
                    let w = (1 + rng.next() % 400) as f32 * 0.0125 * scale;
                    row.push((t, w));
                }
            }
            row
        })
        .collect();
    let inv = invert(&ForwardCsr::from_docs(&rows, terms));
    let grid = GridIndex::from_inverted(inv.clone()).unwrap();
    (grid, inv)
}
