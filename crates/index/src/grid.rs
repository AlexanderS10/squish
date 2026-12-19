//! Native-grid inverted index: each term stores its distinct values once, and each posting stores a level.
//!
//! A [`GridIndex`] stores, instead of one `f32` weight per posting, the **sorted distinct
//! weights of every posting list** (`values`) and one `u16` *level* per posting (its index into
//! the list's value table). This is lossless (`values_t[level] == original weight`, bit for
//! bit), 2 bytes per posting instead of 4, and it lets codebooks be fitted and evaluated on
//! distinct values (SPLADE has 20.7K of them, DeepImpact 256) instead of on 1.5 billion
//! postings.
//!
//! Invariants (checked by [`GridIndex::validate`]): all of [`crate::InvertedIndex`]'s, plus
//! per term `values` are strictly ascending, finite and `> 0`, at most [`MAX_LEVELS`] of them,
//! every level is `< values.len()` of its term, and every table entry is used by at least one
//! posting.
//!
//! This module contains no `unsafe` code.

use crate::inverted::InvertedIndex;
use anyhow::{Result, bail, ensure};
use common::{DocId, TermId};
use rayon::prelude::*;
use std::ops::Range;

/// A term may own at most this many distinct weights (levels are `u16`).
pub const MAX_LEVELS: usize = 1 << 16;

/// Target number of postings per parallel work group.
const GROUP_POSTINGS: u64 = 1 << 20;
/// Cap on the number of terms per group (empty / tiny terms would otherwise form one huge group).
const GROUP_TERMS: usize = 1 << 16;

/// Splits `0..V` (`V = offsets.len() - 1`) into contiguous, non-empty term ranges of about
/// `target_postings` postings (at least one term each, at most `max_terms` terms).
///
/// The boundaries depend only on `offsets` and the two parameters, never on the thread count,
/// so reductions over groups in group order are bitwise reproducible.
pub fn term_groups(offsets: &[u64], target_postings: u64, max_terms: usize) -> Vec<Range<usize>> {
    let v = offsets.len().saturating_sub(1);
    let max_terms = max_terms.max(1);
    let mut out = Vec::new();
    let mut start = 0;
    while start < v {
        let mut end = start;
        while end < v && end - start < max_terms {
            end += 1;
            if offsets[end] - offsets[start] >= target_postings {
                break;
            }
        }
        out.push(start..end);
        start = end;
    }
    out
}

/// Inverted index whose weights are replaced by per-term value tables and `u16` levels.
#[derive(Clone, Debug, Default)]
pub struct GridIndex {
    /// Exclusive upper bound on doc ids.
    pub num_docs: u32,
    /// Length `V + 1`; term `t` owns postings `[offsets[t], offsets[t + 1])`.
    pub offsets: Vec<u64>,
    /// Doc ids, strictly ascending within each term.
    pub docids: Vec<DocId>,
    /// Per posting: index into the term's local value table (`values_t[level]` is its weight).
    pub levels: Vec<u16>,
    /// Length `V + 1`; term `t` owns `values[value_offsets[t]..value_offsets[t + 1]]`.
    pub value_offsets: Vec<u64>,
    /// Per term: the sorted, strictly ascending distinct weights of its list.
    pub values: Vec<f32>,
}

/// Value table and per-value counts produced for one group of terms.
struct GroupOut {
    /// Concatenated per-term value tables.
    values: Vec<f32>,
    /// Number of distinct values of each term of the group.
    distinct: Vec<u32>,
}

/// Builds the value tables of `terms` and fills `levels` (the group's slice of the global level
/// array, starting at posting `offsets[terms.start]`); also checks the docids of every list
/// (`< num_docs`, strictly ascending).
fn build_group(
    offsets: &[u64],
    docids: &[DocId],
    num_docs: u32,
    weights: &[f32],
    terms: Range<usize>,
    levels: &mut [u16],
) -> Result<GroupOut> {
    let base = offsets[terms.start];
    let mut out = GroupOut {
        values: Vec::new(),
        distinct: Vec::with_capacity(terms.len()),
    };
    let mut tmp: Vec<f32> = Vec::new();
    for t in terms {
        let (lo, hi) = (offsets[t] as usize, offsets[t + 1] as usize);
        let w = &weights[lo..hi];
        let d = &docids[lo..hi];
        if let Some(&last) = d.last()
            && last >= num_docs
        {
            bail!("term {t}: doc id {last} >= num_docs {num_docs}");
        }
        if d.windows(2).any(|p| p[0] >= p[1]) {
            bail!("term {t}: docids not strictly ascending");
        }
        if let Some(bad) = w.iter().find(|&&x| !(x.is_finite() && x > 0.0)) {
            bail!("term {t}: non-finite or non-positive weight {bad}");
        }
        tmp.clear();
        tmp.extend_from_slice(w);
        tmp.sort_unstable_by(f32::total_cmp);
        tmp.dedup_by(|a, b| a.to_bits() == b.to_bits());
        if tmp.len() > MAX_LEVELS {
            bail!(
                "term {t}: {} distinct weights exceed the {MAX_LEVELS}-level limit",
                tmp.len()
            );
        }
        let dst = &mut levels[lo - base as usize..hi - base as usize];
        for (l, &x) in dst.iter_mut().zip(w) {
            // Present by construction: `tmp` holds every weight of the list.
            let pos = tmp
                .binary_search_by(|y| y.total_cmp(&x))
                .expect("weight missing from its own value table");
            *l = pos as u16;
        }
        out.distinct.push(tmp.len() as u32);
        out.values.extend_from_slice(&tmp);
    }
    Ok(out)
}

impl GridIndex {
    /// Converts a raw index, consuming it (its `f32` weights are dropped once the levels exist).
    ///
    /// Parallel over groups of terms. Errors if the input is structurally inconsistent, any
    /// docid is `>= num_docs` or not strictly ascending within its list, any weight is not
    /// finite and positive, or any term has more than [`MAX_LEVELS`] distinct weights. With several failing terms, the error of the lowest-numbered failing group is
    /// reported.
    pub fn from_inverted(inv: InvertedIndex) -> Result<GridIndex> {
        let InvertedIndex {
            num_docs,
            offsets,
            docids,
            weights,
        } = inv;
        ensure!(
            offsets.first() == Some(&0),
            "offsets must be non-empty and start at 0"
        );
        ensure!(
            docids.len() == weights.len() && offsets.last().copied() == Some(docids.len() as u64),
            "offsets / array lengths inconsistent"
        );
        ensure!(
            offsets.windows(2).all(|p| p[0] <= p[1]),
            "offsets must be non-decreasing"
        );
        let groups = term_groups(&offsets, GROUP_POSTINGS, GROUP_TERMS);
        let mut levels = vec![0u16; weights.len()];
        let mut slices: Vec<&mut [u16]> = Vec::with_capacity(groups.len());
        let mut rest: &mut [u16] = &mut levels;
        for g in &groups {
            let len = (offsets[g.end] - offsets[g.start]) as usize;
            let (head, tail) = rest.split_at_mut(len);
            slices.push(head);
            rest = tail;
        }
        let outs: Vec<Result<GroupOut>> = groups
            .par_iter()
            .zip(slices.into_par_iter())
            .map(|(g, lv)| build_group(&offsets, &docids, num_docs, &weights, g.clone(), lv))
            .collect();
        drop(weights);

        let outs: Vec<GroupOut> = outs.into_iter().collect::<Result<_>>()?;
        let mut values: Vec<f32> = Vec::with_capacity(outs.iter().map(|o| o.values.len()).sum());
        let mut value_offsets: Vec<u64> = Vec::with_capacity(offsets.len());
        value_offsets.push(0);
        for out in outs {
            values.extend_from_slice(&out.values);
            for d in out.distinct {
                value_offsets.push(value_offsets.last().copied().unwrap_or(0) + d as u64);
            }
        }
        debug_assert_eq!(value_offsets.len(), offsets.len());
        Ok(GridIndex {
            num_docs,
            offsets,
            docids,
            levels,
            value_offsets,
            values,
        })
    }

    /// Vocabulary size `V`.
    pub fn num_terms(&self) -> u32 {
        self.offsets.len().saturating_sub(1) as u32
    }

    /// Total number of postings.
    pub fn num_postings(&self) -> u64 {
        self.docids.len() as u64
    }

    /// Document frequency (posting-list length) of `t`.
    pub fn df(&self, t: TermId) -> u64 {
        self.offsets[t as usize + 1] - self.offsets[t as usize]
    }

    /// Posting list of `t`: parallel `(docids, levels)` slices, docids strictly ascending.
    pub fn list(&self, t: TermId) -> (&[DocId], &[u16]) {
        let (lo, hi) = (
            self.offsets[t as usize] as usize,
            self.offsets[t as usize + 1] as usize,
        );
        (&self.docids[lo..hi], &self.levels[lo..hi])
    }

    /// Sorted, strictly ascending distinct weights of `t`'s list.
    pub fn term_values(&self, t: TermId) -> &[f32] {
        let (lo, hi) = (
            self.value_offsets[t as usize] as usize,
            self.value_offsets[t as usize + 1] as usize,
        );
        &self.values[lo..hi]
    }

    /// Checks every structural invariant in parallel (O(P)).
    pub fn validate(&self) -> Result<()> {
        let v = self.num_terms() as usize;
        ensure!(self.offsets.first() == Some(&0), "offsets must start at 0");
        ensure!(
            self.docids.len() == self.levels.len()
                && self.offsets.last().copied() == Some(self.docids.len() as u64),
            "offsets / array lengths inconsistent"
        );
        ensure!(
            self.value_offsets.len() == self.offsets.len()
                && self.value_offsets.first() == Some(&0)
                && self.value_offsets.last().copied() == Some(self.values.len() as u64),
            "value_offsets / values lengths inconsistent"
        );
        // Both offset arrays must be sane before any slicing below.
        for (name, offs, len) in [
            ("offsets", &self.offsets, self.docids.len()),
            ("value_offsets", &self.value_offsets, self.values.len()),
        ] {
            ensure!(offs.first() == Some(&0), "{name} must start at 0");
            ensure!(
                offs.last().copied() == Some(len as u64),
                "{name} must end at the array length"
            );
            ensure!(
                offs.windows(2).all(|p| p[0] <= p[1]),
                "{name} must be non-decreasing"
            );
        }
        (0..v)
            .into_par_iter()
            .try_for_each_init(Vec::<bool>::new, |seen, t| -> Result<()> {
                if self.offsets[t] > self.offsets[t + 1] {
                    bail!("term {t}: offsets decrease");
                }
                if self.value_offsets[t] > self.value_offsets[t + 1] {
                    bail!("term {t}: value_offsets decrease");
                }
                let (d, lv) = self.list(t as TermId);
                let vals = self.term_values(t as TermId);
                if vals.len() > MAX_LEVELS {
                    bail!("term {t}: more than {MAX_LEVELS} distinct values");
                }
                if (d.is_empty()) != vals.is_empty() {
                    bail!("term {t}: value table and posting list disagree on emptiness");
                }
                if let Some(&last) = d.last()
                    && last >= self.num_docs
                {
                    bail!("term {t}: doc id {last} >= num_docs {}", self.num_docs);
                }
                if d.windows(2).any(|p| p[0] >= p[1]) {
                    bail!("term {t}: docids not strictly ascending");
                }
                if vals.iter().any(|&x| !(x.is_finite() && x > 0.0)) {
                    bail!("term {t}: non-finite or non-positive value");
                }
                if vals.windows(2).any(|p| p[0] >= p[1]) {
                    bail!("term {t}: values not strictly ascending");
                }
                if lv.iter().any(|&l| l as usize >= vals.len()) {
                    bail!("term {t}: level out of range");
                }
                // Every table entry must be used by at least one posting (tables are exact).
                seen.clear();
                seen.resize(vals.len(), false);
                for &l in lv {
                    seen[l as usize] = true;
                }
                if seen.iter().any(|&s| !s) {
                    bail!("term {t}: value table has an unreferenced entry");
                }
                Ok(())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ForwardCsr, invert};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Random forward index whose weights come from a small pool (so lists have repeated values).
    fn random_index(seed: u64, docs: usize, terms: u32) -> InvertedIndex {
        let mut rng = Rng(seed);
        let pool: Vec<f32> = (0..40)
            .map(|i| 1e-6 * 1.5f32.powi(i) + (rng.next() % 7) as f32 * 1e-3)
            .collect();
        let rows: Vec<Vec<(TermId, f32)>> = (0..docs)
            .map(|_| {
                let n = (rng.next() % 10) as usize;
                let mut row: Vec<(TermId, f32)> = Vec::new();
                for _ in 0..n {
                    let t = (rng.next() % terms as u64) as u32;
                    if row.iter().all(|&(x, _)| x != t) {
                        row.push((t, pool[(rng.next() % pool.len() as u64) as usize]));
                    }
                }
                row
            })
            .collect();
        invert(&ForwardCsr::from_docs(&rows, terms))
    }

    #[test]
    fn bit_exact_round_trip() {
        for (seed, docs, terms) in [(1, 0, 4), (2, 5, 3), (3, 700, 20), (4, 3000, 64)] {
            let inv = random_index(seed, docs, terms);
            let g = GridIndex::from_inverted(inv.clone()).unwrap();
            g.validate().unwrap();
            assert_eq!(g.num_docs, inv.num_docs);
            assert_eq!(g.num_terms(), inv.num_terms());
            assert_eq!(g.num_postings(), inv.num_postings());
            assert_eq!(g.offsets, inv.offsets);
            assert_eq!(g.docids, inv.docids);
            for t in 0..terms {
                let (_, w) = inv.list(t);
                let (d, lv) = g.list(t);
                let vals = g.term_values(t);
                assert_eq!(d.len(), w.len());
                assert_eq!(g.df(t), w.len() as u64);
                assert!(vals.windows(2).all(|p| p[0] < p[1]));
                for (&l, &x) in lv.iter().zip(w) {
                    assert_eq!(vals[l as usize].to_bits(), x.to_bits(), "term {t}");
                }
                // The table holds exactly the distinct bit patterns of the list.
                let mut bits: Vec<u32> = w.iter().map(|x| x.to_bits()).collect();
                bits.sort_unstable();
                bits.dedup();
                assert_eq!(vals.len(), bits.len());
            }
        }
    }

    #[test]
    fn empty_lists_and_empty_index() {
        let inv = random_index(7, 3, 50); // most terms are empty
        let g = GridIndex::from_inverted(inv).unwrap();
        g.validate().unwrap();
        assert!(
            (0..50).any(|t| g.df(t) == 0 && g.term_values(t).is_empty() && g.list(t).0.is_empty())
        );
        let empty = GridIndex::from_inverted(InvertedIndex {
            num_docs: 0,
            offsets: vec![0],
            docids: vec![],
            weights: vec![],
        })
        .unwrap();
        assert_eq!(empty.num_terms(), 0);
        empty.validate().unwrap();
    }

    #[test]
    fn level_limit_is_enforced() {
        let make = |distinct: usize| InvertedIndex {
            num_docs: distinct as u32,
            offsets: vec![0, distinct as u64],
            docids: (0..distinct as u32).collect(),
            weights: (0..distinct).map(|i| 1.0 + i as f32).collect(),
        };
        let ok = GridIndex::from_inverted(make(MAX_LEVELS)).unwrap();
        ok.validate().unwrap();
        assert_eq!(ok.term_values(0).len(), MAX_LEVELS);
        assert_eq!(*ok.list(0).1.last().unwrap(), (MAX_LEVELS - 1) as u16);
        let err = GridIndex::from_inverted(make(MAX_LEVELS + 1)).unwrap_err();
        assert!(format!("{err:#}").contains("distinct"), "{err:#}");
    }

    #[test]
    fn rejects_bad_weights_and_shapes() {
        let base = InvertedIndex {
            num_docs: 4,
            offsets: vec![0, 2],
            docids: vec![0, 3],
            weights: vec![1.0, 2.0],
        };
        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let mut inv = base.clone();
            inv.weights[1] = bad;
            assert!(GridIndex::from_inverted(inv).is_err(), "weight {bad}");
        }
        let mut inv = base.clone();
        inv.weights.pop();
        assert!(GridIndex::from_inverted(inv).is_err());
        let mut inv = base.clone();
        inv.offsets = vec![0, 5];
        assert!(GridIndex::from_inverted(inv).is_err());
        // docid bounds and ordering are checked during conversion
        let mut inv = base.clone();
        inv.docids = vec![0, 4]; // 4 >= num_docs = 4
        assert!(GridIndex::from_inverted(inv).is_err());
        let one_doc = InvertedIndex {
            num_docs: 1,
            offsets: vec![0, 1],
            docids: vec![1],
            weights: vec![1.0],
        };
        let err = GridIndex::from_inverted(one_doc).unwrap_err();
        assert!(format!("{err:#}").contains("num_docs"), "{err:#}");
        let mut inv = base.clone();
        inv.docids = vec![3, 0];
        assert!(GridIndex::from_inverted(inv).is_err());
        let mut inv = base.clone();
        inv.docids = vec![2, 2];
        assert!(GridIndex::from_inverted(inv).is_err());
        let mut g = GridIndex::from_inverted(base).unwrap();
        g.validate().unwrap();
        // an unreferenced table entry is rejected
        let mut h = g.clone();
        h.levels[1] = 0; // value 2.0 is no longer used
        assert!(format!("{:#}", h.validate().unwrap_err()).contains("unreferenced"));
        g.levels[0] = 9;
        assert!(g.validate().is_err());
    }

    #[test]
    fn validate_checks_offsets_before_slicing() {
        let mut g = GridIndex::from_inverted(InvertedIndex {
            num_docs: 4,
            offsets: vec![0, 1, 1],
            docids: vec![2],
            weights: vec![1.0],
        })
        .unwrap();
        g.validate().unwrap();
        let good = g.clone();
        g.offsets = vec![0, 3, 1]; // ends at len, but decreases (and overshoots)
        assert!(g.validate().is_err());
        let mut g2 = good.clone();
        g2.value_offsets = vec![0, 3, 1];
        assert!(g2.validate().is_err());
        let mut g3 = good.clone();
        g3.value_offsets = vec![1, 1, 1];
        assert!(g3.validate().is_err());
        let mut g4 = good;
        g4.offsets = vec![0, 0, 0];
        assert!(g4.validate().is_err());
    }

    #[test]
    fn term_groups_partition_the_terms() {
        let offsets = [0u64, 0, 5, 5, 100, 101, 101, 101, 300];
        for (target, max_terms) in [(1u64, 1usize), (10, 3), (1000, 100), (0, 2)] {
            let g = term_groups(&offsets, target, max_terms);
            let mut next = 0;
            for r in &g {
                assert_eq!(r.start, next);
                assert!(!r.is_empty() && r.len() <= max_terms.max(1));
                next = r.end;
            }
            assert_eq!(next, offsets.len() - 1);
        }
        assert!(term_groups(&[0], 10, 10).is_empty());
        assert!(term_groups(&[], 10, 10).is_empty());
    }
}
