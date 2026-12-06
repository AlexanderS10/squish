//! Bounded-memory exact selection by priority, then seeded posting key.

use crate::{PtCounts, hash::posting_hash};
use anyhow::{Context, Result, ensure};
use index::grid::{GridIndex, term_groups};
use quantize::{Codebook, TermCodebooks};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::ops::Range;

const GROUP_POSTINGS: u64 = 1 << 20;
const GROUP_TERMS: usize = 1 << 14;
const RADIX: usize = 1 << 16;

pub type PostingKey = (f64, u64, u32, u32);

#[derive(Clone, Copy, Debug)]
pub enum LevelValues<'a> {
    Raw,
    /// Use the fixed codebooks of the original grid, including on subsequent chain steps.
    Reconstructed(&'a TermCodebooks),
}

#[derive(Clone, Copy, Debug)]
pub enum Weight<'a> {
    Count,
    /// The integer expected-cost multiplier is `n_t + 1`.
    Cost(&'a PtCounts),
}

/// The last key in the smallest prefix reaching the requested weight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Cut {
    /// Exact priority of the last removed posting, or +0.0 for an empty prefix.
    pub tau: f64,
    pub k_star: Option<PostingKey>,
    pub removed_count: u64,
    /// May exceed the target for cost-weighted selection by less than the last posting's weight.
    pub removed_weight: u128,
    pub tie_count: u64,
    pub tie_removed: u64,
}

pub(crate) struct Priorities<'a> {
    factors: &'a [f64],
    values: LevelValues<'a>,
}

impl<'a> Priorities<'a> {
    pub(crate) fn new(
        grid: &GridIndex,
        factors: &'a [f64],
        values: LevelValues<'a>,
    ) -> Result<Self> {
        ensure!(
            factors.len() == grid.num_terms() as usize,
            "factor/vocabulary length mismatch"
        );
        if let LevelValues::Reconstructed(codebooks) = values {
            codebooks
                .global
                .validate()
                .context("invalid global codebook")?;
            for (&t, book) in &codebooks.local {
                book.validate()
                    .with_context(|| format!("invalid codebook for term {t}"))?;
            }
        }
        let priorities = Self { factors, values };
        for (t, &factor) in factors.iter().enumerate() {
            ensure!(
                factor.is_finite() && factor > 0.0,
                "term {t}: invalid priority factor"
            );
            if let Some(&max) = grid.term_values(t as u32).last() {
                ensure!(
                    priorities.term(t).of(max).is_finite(),
                    "term {t}: priority overflow"
                );
            }
        }
        Ok(priorities)
    }

    pub(crate) fn term(&self, t: usize) -> TermPriority<'a> {
        TermPriority {
            factor: self.factors[t],
            codebook: match self.values {
                LevelValues::Raw => None,
                LevelValues::Reconstructed(books) => Some(books.get(t as u32)),
            },
        }
    }
}

pub(crate) struct TermPriority<'a> {
    factor: f64,
    codebook: Option<&'a Codebook>,
}

impl TermPriority<'_> {
    pub(crate) fn of(&self, raw: f32) -> f64 {
        let value = self
            .codebook
            .map_or(raw, |book| book.decode(book.encode(raw)));
        f64::from(value) * self.factor
    }

    pub(crate) fn tie_levels(&self, values: &[f32], tau: f64) -> Range<usize> {
        let lo = values.partition_point(|&v| self.of(v) < tau);
        let hi = lo + values[lo..].partition_point(|&v| self.of(v) <= tau);
        lo..hi
    }
}

#[derive(Default)]
struct Probe {
    lo: u32,
    hi: u32,
    pivot: u32,
}

fn cumulative_counts(grid: &GridIndex, groups: &[Range<usize>]) -> Vec<u32> {
    let mut cells = vec![0u32; grid.values.len()];
    let mut rest = cells.as_mut_slice();
    let mut slices = Vec::with_capacity(groups.len());
    for g in groups {
        let size = (grid.value_offsets[g.end] - grid.value_offsets[g.start]) as usize;
        let (head, tail) = rest.split_at_mut(size);
        slices.push(head);
        rest = tail;
    }
    groups.par_iter().zip(slices).for_each(|(group, out)| {
        let base = grid.value_offsets[group.start];
        for t in group.clone() {
            let lo = (grid.value_offsets[t] - base) as usize;
            let hi = (grid.value_offsets[t + 1] - base) as usize;
            let counts = &mut out[lo..hi];
            for &level in grid.list(t as u32).1 {
                counts[level as usize] += 1;
            }
            let mut prefix = 0;
            for count in counts {
                prefix += *count;
                *count = prefix;
            }
        }
    });
    cells
}

fn prefix_count(counts: &[u32], end: usize) -> u64 {
    if end == 0 {
        0
    } else {
        u64::from(counts[end - 1])
    }
}

struct Selection<'a> {
    grid: &'a GridIndex,
    priorities: Priorities<'a>,
    weights: Option<Vec<u64>>,
    groups: Vec<Range<usize>>,
    cells: Vec<u32>,
}

impl Selection<'_> {
    fn weight(&self, term: usize) -> u64 {
        self.weights.as_ref().map_or(1, |weights| weights[term])
    }

    fn counts(&self, term: usize) -> &[u32] {
        let offsets = &self.grid.value_offsets;
        &self.cells[offsets[term] as usize..offsets[term + 1] as usize]
    }

    fn threshold(&self, min: f64, max: f64, target: u128, brackets: &mut [Probe]) -> f64 {
        let (mut lo, mut hi) = (min.to_bits(), max.to_bits());
        if lo == hi {
            return min;
        }
        let mut rest = brackets;
        let mut groups = Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            let (head, tail) = rest.split_at_mut(group.len());
            groups.push((group.start, head));
            rest = tail;
        }

        // After a successful probe the next x is smaller, so its partition end is at most
        // the previous end. After a failed probe it is at least the previous end.
        let mut lower_probe = None;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let x = f64::from_bits(mid);
            let sum = groups
                .par_iter_mut()
                .map(|(start, brackets)| {
                    let mut sum = 0;
                    for (t, bracket) in (*start..).zip(brackets.iter_mut()) {
                        match lower_probe {
                            Some(true) => bracket.hi = bracket.pivot,
                            Some(false) => bracket.lo = bracket.pivot,
                            None => {}
                        }
                        if bracket.lo == bracket.hi {
                            bracket.pivot = bracket.lo;
                        } else {
                            let priority = self.priorities.term(t);
                            let values = self.grid.term_values(t as u32);
                            let first = bracket.lo as usize;
                            bracket.pivot = bracket.lo
                                + values[first..bracket.hi as usize]
                                    .partition_point(|&v| priority.of(v) <= x)
                                    as u32;
                        }
                        sum += u128::from(prefix_count(self.counts(t), bracket.pivot as usize))
                            * u128::from(self.weight(t));
                    }
                    sum
                })
                .sum::<u128>();
            let sufficient = sum >= target;
            lower_probe = Some(sufficient);
            if sufficient {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        f64::from_bits(lo)
    }

    fn tie_cut(
        &self,
        tau: f64,
        target: u128,
        hash: impl Fn(u32, u32) -> u64,
        brackets: &mut [Probe],
    ) -> Result<Cut> {
        let mut below_count = 0;
        let mut below_weight = 0;
        let mut tie_count = 0;
        let mut tie_terms = 0;
        for i in 0..brackets.len() {
            let values = self.grid.term_values(i as u32);
            if values.is_empty() {
                continue;
            }
            let range = self.priorities.term(i).tie_levels(values, tau);
            let counts = self.counts(i);
            let below = prefix_count(counts, range.start);
            below_count += below;
            below_weight += u128::from(below) * u128::from(self.weight(i));
            if !range.is_empty() {
                tie_count += prefix_count(counts, range.end) - below;
                // Reuse the threshold's per-term brackets for the compact list of tie cells.
                // The write index never exceeds the term currently being processed.
                brackets[tie_terms] = Probe {
                    lo: range.start as u32,
                    hi: range.end as u32,
                    pivot: i as u32,
                };
                tie_terms += 1;
            }
        }
        let cells = &brackets[..tie_terms];
        ensure!(
            below_weight < target && !cells.is_empty(),
            "threshold did not land on a cutoff tie"
        );
        let mut remaining = target - below_weight;
        let mut removed = Bucket::default();
        let mut histogram = vec![Bucket::default(); RADIX];
        let mut prefix = 0;
        let mut mask = 0;

        // Scan only terms that contain a tie level. The mask filters the next digit to the
        // winning prefix. A skipped bucket contributes both postings and exact removal weight.
        for shift in [48, 32, 16, 0] {
            histogram.fill(Bucket::default());
            for (h, _, _, weight) in self.tie_postings(cells, &hash) {
                if h & mask == prefix {
                    histogram[((h >> shift) & 0xffff) as usize].add(weight);
                }
            }
            let mut chosen = None;
            for (digit, bucket) in histogram.iter().enumerate() {
                if remaining <= bucket.weight {
                    chosen = Some(digit);
                    break;
                }
                remaining -= bucket.weight;
                removed.weight += bucket.weight;
                removed.count += bucket.count;
            }
            let digit = chosen.context("radix histogram does not reach the target")?;
            prefix |= (digit as u64) << shift;
            mask |= 0xffffu64 << shift;
        }

        // The remaining hash bucket is already streamed in ascending (t, d) order.
        for (h, t, d, weight) in self.tie_postings(cells, &hash) {
            if h == prefix {
                removed.add(weight);
                if remaining <= u128::from(weight) {
                    return Ok(Cut {
                        tau,
                        k_star: Some((tau, h, t, d)),
                        removed_count: below_count + removed.count,
                        removed_weight: below_weight + removed.weight,
                        tie_count,
                        tie_removed: removed.count,
                    });
                }
                remaining -= u128::from(weight);
            }
        }
        anyhow::bail!("final hash bucket does not reach the target")
    }

    fn tie_postings<'a>(
        &'a self,
        cells: &'a [Probe],
        hash: &'a impl Fn(u32, u32) -> u64,
    ) -> impl Iterator<Item = (u64, u32, u32, u64)> + 'a {
        cells.iter().flat_map(move |&Probe { lo, hi, pivot: t }| {
            let (docs, levels) = self.grid.list(t);
            let weight = self.weight(t as usize);
            docs.iter()
                .copied()
                .zip(levels.iter().copied())
                .filter(move |&(_, level)| (lo..hi).contains(&u32::from(level)))
                .map(move |(d, _)| (hash(t, d), t, d, weight))
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Bucket {
    weight: u128,
    count: u64,
}

impl Bucket {
    fn add(&mut self, weight: u64) {
        self.weight += u128::from(weight);
        self.count += 1;
    }
}

/// Finds the smallest ascending-key prefix whose cumulative weight is at least `target`.
///
/// The input grid must satisfy [`GridIndex`]'s invariants. A zero target selects nothing.
/// A target equal to the total selects everything for either weighting scheme. A target above
/// the total is always an error.
///
/// When chaining cost-weighted budgets, subtract the actual cumulative
/// [`Cut::removed_weight`] from the new cumulative target, saturating at zero.
pub fn select(
    grid: &GridIndex,
    factors: &[f64],
    values: LevelValues<'_>,
    seed: u64,
    weight: Weight<'_>,
    target: u128,
) -> Result<Cut> {
    select_with_hash(grid, factors, values, weight, target, |t, d| {
        posting_hash(seed, t, d)
    })
}

fn select_with_hash(
    grid: &GridIndex,
    factors: &[f64],
    values: LevelValues<'_>,
    weight: Weight<'_>,
    target: u128,
    hash: impl Fn(u32, u32) -> u64,
) -> Result<Cut> {
    // Validate every input before the zero-target shortcut (review F5).
    let priorities = Priorities::new(grid, factors, values)?;
    if let Weight::Cost(pt) = weight {
        pt.validate(grid.num_terms())?;
    }
    if target == 0 {
        return Ok(Cut::default());
    }
    let weights = match weight {
        Weight::Count => None,
        Weight::Cost(pt) => {
            pt.validate(grid.num_terms())?;
            let mut weights = vec![1; grid.num_terms() as usize];
            for &(t, count) in &pt.counts {
                weights[t as usize] = u64::from(count) + 1;
            }
            Some(weights)
        }
    };
    let mut min = f64::INFINITY;
    let mut max = 0.0f64;
    let mut total = 0u128;
    for t in 0..grid.num_terms() {
        let values = grid.term_values(t);
        if let Some((&lo, rest)) = values.split_first() {
            let priority = priorities.term(t as usize);
            min = min.min(priority.of(lo));
            max = max.max(priority.of(*rest.last().unwrap_or(&lo)));
            let weight = weights.as_ref().map_or(1, |w| w[t as usize]);
            total += u128::from(weight) * u128::from(grid.df(t));
        }
    }
    ensure!(
        target <= total,
        "removal target {target} exceeds total weight {total}"
    );
    let groups = term_groups(&grid.offsets, GROUP_POSTINGS, GROUP_TERMS);
    let cells = cumulative_counts(grid, &groups);
    let selection = Selection {
        grid,
        priorities,
        weights,
        groups,
        cells,
    };
    let mut brackets: Vec<_> = grid
        .value_offsets
        .windows(2)
        .map(|offsets| Probe {
            hi: (offsets[1] - offsets[0]) as u32,
            ..Probe::default()
        })
        .collect();
    let tau = selection.threshold(min, max, target, &mut brackets);
    selection.tie_cut(tau, target, hash, &mut brackets)
}

#[cfg(test)]
mod tests;
