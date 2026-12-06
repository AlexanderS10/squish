//! Deterministic, serializable diagnostics for a pruning step.

use crate::{ApplyStats, Cut, PtCounts};
use anyhow::{Result, ensure};
use index::grid::GridIndex;
use serde::{Deserialize, Serialize};

pub const DECILES: usize = 10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Retention {
    pub before: u64,
    pub retained: u64,
}

impl Retention {
    pub fn removed(self) -> u64 {
        self.before - self.retained
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DfStratum {
    pub original: u64,
    pub before: u64,
    pub retained: u64,
}

/// Diagnostics for one select/apply step. `original_*` fields refer to the unpruned grid;
/// `before` fields refer to the input to this step, which may already have been pruned.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepStats {
    pub cut: Cut,
    pub original_postings: u64,
    pub postings: Retention,
    pub cost_original: u128,
    pub cost_before: u128,
    pub cost_after: u128,
    pub removed_raw_mass: f64,
    pub removed_cost_weighted_mass: f64,
    pub emptied_lists: u64,
    pub emptied_lists_since_original: u64,
    pub emptied_documents: u64,
    /// In order: original df < 1K, 1K..100K, 100K..1M, and >= 1M.
    pub df_strata: [DfStratum; 4],
    pub docid_deciles: [Retention; DECILES],
    pub tie_docid_deciles: [Retention; DECILES],
}

impl StepStats {
    /// Summarizes an application without requiring another copy of the original grid.
    pub fn collect(
        original_df: &[u64],
        current: &GridIndex,
        pt: &PtCounts,
        cut: &Cut,
        applied: &ApplyStats,
    ) -> Result<Self> {
        ensure!(
            original_df.len() == current.num_terms() as usize,
            "original df/vocabulary length mismatch"
        );
        ensure!(
            applied.retained_postings == current.num_postings(),
            "apply stats do not match current grid"
        );
        ensure!(
            applied.removed_postings == cut.removed_count,
            "apply/selection removed count mismatch"
        );
        let tie_total: u64 = applied.tie_docid_deciles.iter().map(|bin| bin.before).sum();
        let tie_removed: u64 = applied
            .tie_docid_deciles
            .iter()
            .map(|bin| bin.removed())
            .sum();
        ensure!(
            tie_total == cut.tie_count && tie_removed == cut.tie_removed,
            "apply/selection tie count mismatch"
        );
        pt.validate(current.num_terms())?;

        let mut stats = Self {
            cut: *cut,
            original_postings: 0,
            postings: Retention {
                before: applied.postings_before,
                retained: applied.retained_postings,
            },
            cost_original: 0,
            cost_before: 0,
            cost_after: 0,
            removed_raw_mass: applied.removed_raw_mass,
            removed_cost_weighted_mass: 0.0,
            emptied_lists: applied.emptied_lists,
            emptied_lists_since_original: 0,
            emptied_documents: applied.emptied_documents,
            df_strata: [DfStratum::default(); 4],
            docid_deciles: applied.docid_deciles,
            tie_docid_deciles: applied.tie_docid_deciles,
        };
        let mut removals = applied.removed_terms.iter().peekable();
        let mut counts = pt.counts.iter().peekable();
        // Accumulate both masses in term order. Multiplying a term's removed mass once
        // by its constant cost weight avoids converting the overall integer cost to f64.
        for (t, &original) in (0..).zip(original_df) {
            let retained = current.df(t);
            let (removed, mass) = match removals.next_if(|row| row.term == t) {
                Some(row) => (row.count, row.mass),
                None => (0, 0.0),
            };
            let before = retained + removed;
            ensure!(before <= original, "term {t}: prior df exceeds original df");
            let weight = counts
                .next_if(|row| row.0 == t)
                .map_or(1, |row| u64::from(row.1) + 1);
            let stratum = &mut stats.df_strata[df_stratum(original)];
            stratum.original += original;
            stratum.before += before;
            stratum.retained += retained;
            stats.original_postings += original;
            stats.cost_original += u128::from(original) * u128::from(weight);
            stats.cost_before += u128::from(before) * u128::from(weight);
            stats.cost_after += u128::from(retained) * u128::from(weight);
            stats.removed_cost_weighted_mass += mass * weight as f64;
            stats.emptied_lists_since_original += u64::from(original > 0 && retained == 0);
        }
        // Every removal row and pt row must have been consumed (review F8).
        ensure!(
            removals.next().is_none() && counts.next().is_none(),
            "removal or pt rows outside the vocabulary or out of order"
        );
        let before: u64 = stats.df_strata.iter().map(|s| s.before).sum();
        ensure!(
            before == applied.postings_before,
            "df strata do not add up to the step's input"
        );
        Ok(stats)
    }
}

fn df_stratum(original: u64) -> usize {
    match original {
        0..1_000 => 0,
        1_000..100_000 => 1,
        100_000..1_000_000 => 2,
        _ => 3,
    }
}
