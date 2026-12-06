//! Exact, deterministic posting-level static pruning on a lossless grid.

#![deny(unsafe_code)]

pub mod apply;
pub mod arm;
pub mod hash;
pub mod pt;
pub mod rho;
pub mod select;
pub mod stats;

pub use apply::{ApplyOptions, ApplyStats, apply_in_place, apply_in_place_with_options};
pub use arm::Arm;
pub use pt::{PtCounts, PtHeader};
pub use rho::Rho;
pub use select::{Cut, LevelValues, PostingKey, Weight, select};
pub use stats::StepStats;
