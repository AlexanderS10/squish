//! Phase 2: impact quantization codebooks and exact space accounting
//! (spec `docs/phase2-quantize-spec.md`).
//!
//! * [`hist`] - per-term value counts ([`hist::TermCounts`]), the global histogram
//!   ([`hist::Hist`]) and the posting-percentile floor.
//! * [`codebook`] - [`codebook::Codebook`] (points + thresholds), exact encoding and the
//!   threshold rounding rule.
//! * [`fit`] - the codebook families: `lin-raw`, `lin-floor(q)`, `log(q)`, weighted
//!   `kmeans(p)` and `quantile`.
//! * [`config`] - [`config::QuantConfig`] (the tracked JSON grid), [`config::TermCodebooks`]
//!   (global + hybrid per-term codebooks) and [`config::fit_config`].
//! * [`error`] - exact, posting-weighted reconstruction / saturation / entropy statistics.
//! * [`space`] - exact byte accounting of the 128-posting-block layout that Phase 3 writes.
//!
//! Everything operates on a [`index::GridIndex`], i.e. on each list's *distinct* values with
//! their counts, so a sweep over 110 configurations never touches 1.5 billion floats.
//!
//! Determinism: all fitting math is `f64`; parallel reductions use fixed group boundaries
//! ([`index::term_groups`]) summed in group order, and no hash-map iteration order leaks into
//! any output, so results are bitwise reproducible across runs and thread counts.
#![forbid(unsafe_code)]

pub mod clip;
pub mod codebook;
pub mod config;
pub mod error;
pub mod fit;
pub mod hist;
pub mod materialize;
pub mod space;

#[cfg(test)]
mod testutil;

pub use codebook::Codebook;
pub use config::{
    ConfigFitReport, FamilyKind, QuantConfig, Scope, TermCodebooks, fit_config, fit_configs,
    load_configs, query_coverage,
};
pub use fit::{Family, FitInfo, Fitted, fit};
pub use hist::{Hist, TermCounts, TermHist, floor_value, global_hist, term_hist};
