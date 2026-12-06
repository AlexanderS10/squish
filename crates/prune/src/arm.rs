//! Pre-registered posting priority factors.

use crate::PtCounts;
use anyhow::{Context, Result, bail, ensure};
use std::{fmt, str::FromStr};

const EXACT_LIMIT: u64 = 1 << 53;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Am1,
    A0,
    A0p5,
    A1,
    Df,
    Qw,
}

impl Arm {
    pub const fn token(self) -> &'static str {
        match self {
            Self::Am1 => "am1",
            Self::A0 => "a0",
            Self::A0p5 => "a0p5",
            Self::A1 => "a1",
            Self::Df => "df",
            Self::Qw => "qw",
        }
    }

    /// Computes one factor per term using the ORIGINAL, unpruned df and posting count.
    pub fn factors(&self, grid_df: &[u64], total_postings: u64, pt: &PtCounts) -> Result<Vec<f64>> {
        let num_terms = u32::try_from(grid_df.len()).context("vocabulary exceeds u32")?;
        pt.validate(num_terms)?;

        match self {
            Self::A0 => Ok(vec![1.0; grid_df.len()]),
            Self::Am1 | Self::A0p5 | Self::A1 => {
                ensure!(pt.n < EXACT_LIMIT - 1, "N + 1 must be below 2^53");
                let numerator = (pt.n + 1) as f64;
                let mut factors = vec![smoothed_factor(*self, numerator, 0); grid_df.len()];
                for &(t, n_t) in &pt.counts {
                    factors[t as usize] = smoothed_factor(*self, numerator, n_t);
                }
                Ok(factors)
            }
            Self::Df => {
                ensure!(total_postings < EXACT_LIMIT, "P must be below 2^53");
                // The df table must be the unpruned one that P describes (review F7).
                ensure!(
                    grid_df.iter().try_fold(0u64, |a, &d| a.checked_add(d)) == Some(total_postings),
                    "df arm needs the original df table (sum of df != P)"
                );
                grid_df
                    .iter()
                    .map(|&df| {
                        ensure!(df <= total_postings, "df exceeds original P");
                        // Empty lists have no priorities, so their factor is immaterial.
                        Ok(if df == 0 {
                            1.0
                        } else {
                            total_postings as f64 / df as f64
                        })
                    })
                    .collect()
            }
            Self::Qw => {
                let sums = pt.qsum.as_ref().context("qw requires query-weight sums")?;
                let sum_counts = pt
                    .counts
                    .iter()
                    .map(|&(_, count)| u64::from(count))
                    .sum::<u64>();
                ensure!(
                    (1..EXACT_LIMIT).contains(&sum_counts),
                    "sum of n_t must be positive and below 2^53 for qw"
                );
                let sum_weights: f64 = sums.iter().map(|&(_, sum)| sum).sum();
                let global = sum_weights / sum_counts as f64;
                ensure!(
                    global.is_finite() && global > 0.0,
                    "invalid global query-weight mean"
                );
                let mut factors = vec![global; grid_df.len()];
                for (&(t, n_t), &(_, sum)) in pt.counts.iter().zip(sums) {
                    let mean = sum / f64::from(n_t);
                    ensure!(
                        mean.is_finite() && mean > 0.0,
                        "term {t}: invalid query-weight mean"
                    );
                    factors[t as usize] = mean;
                }
                Ok(factors)
            }
        }
    }
}

fn smoothed_factor(arm: Arm, numerator: f64, n_t: u32) -> f64 {
    let denominator = (u64::from(n_t) + 1) as f64;
    match arm {
        Arm::Am1 => denominator / numerator,
        Arm::A0p5 => (numerator / denominator).sqrt(),
        Arm::A1 => numerator / denominator,
        _ => unreachable!("only smoothed arms use this factor"),
    }
}

impl FromStr for Arm {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "am1" => Self::Am1,
            "a0" => Self::A0,
            "a0p5" => Self::A0p5,
            "a1" => Self::A1,
            "df" => Self::Df,
            "qw" => Self::Qw,
            _ => bail!("unknown pruning arm {s}"),
        })
    }
}

impl fmt::Display for Arm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.token())
    }
}
