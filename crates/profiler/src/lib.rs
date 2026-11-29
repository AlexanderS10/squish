//! Phase 1 diagnostics: how do the BM25, DeepImpact and SPLADE-v3 impact indexes differ
//! structurally? (`lsr profile ...`, spec in `docs/phase1-profiler-spec.md`.)
//!
//! * [`stats`] - exact nearest-rank percentiles, prefix sums and histogram binning.
//! * [`global`] - impact distribution over **all** postings: percentiles, the lowest-value
//!   floor (posting share vs. weight-mass share), histograms and per-document shape.
//! * [`terms`] - one row per posting list, document-frequency strata and the distribution of
//!   term upper bounds (MaxScores).
//! * [`ub`] - query side: upper-bound tightness against an oracle run and the analytical query
//!   cost `sum_t |I_t|`.
//! * [`compare`] - cross-model term case studies with BM25 as the lexical ground truth.
//! * [`output`] - provenance records and CSV / JSON writers.
//!
//! Everything here is measurement code: exact (no sampling or sketches) and deterministic
//! (parallel reductions use fixed block boundaries or order-preserving collects, so the output
//! does not depend on the thread count).
//!
//! **Percentiles** are nearest-rank everywhere: the `p`-th percentile of `n` sorted values is
//! the element of 1-based rank `ceil(p / 100 * n)` (at least 1), i.e. always an observed value.
#![forbid(unsafe_code)]

pub mod compare;
pub mod global;
pub mod output;
pub mod stats;
pub mod terms;
pub mod ub;

pub use output::{IndexRef, Provenance};
