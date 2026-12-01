//! Exhaustive (exact) retrieval over a raw `f32` [`index::InvertedIndex`] and the SPLADE
//! ground-truth checker.
//!
//! This is the *oracle* of the project: later quantized / pruned / MaxScore results are compared
//! against it, so it favours determinism and exactness over speed.
#![forbid(unsafe_code)]

pub mod batch;
pub mod groundtruth;
pub mod search;
pub mod topk;

pub use batch::{
    SUPPORTED_K, Slot, grid_batch_search, grid_batch_search_dyn, materialize_codes, score_codes,
};
pub use groundtruth::{GtEntry, GtFailure, GtReport, check_groundtruth, parse_groundtruth};
pub use search::{SearchResult, SearchStats, exhaustive_search, summarize};
pub use topk::{TopK, top_k_dense};
