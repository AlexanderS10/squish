//! Exhaustive (exact) retrieval over a raw `f32` [`index::InvertedIndex`], the SPLADE
//! ground-truth checker, the Phase 2 quantized scorers, and the Phase 3 fixed-point exhaustive
//! and MaxScore scorers ([`fixed`], [`lsx_search`]).
//!
//! This is the *oracle* of the project: later quantized / pruned / MaxScore results are compared
//! against it, so it favours determinism and exactness over speed.
#![forbid(unsafe_code)]

pub mod batch;
pub mod fixed;
pub mod groundtruth;
pub mod lsx_clip;
pub mod lsx_engine;
pub mod lsx_search;
pub mod search;
pub mod topk;

pub use batch::{
    SUPPORTED_K, Slot, grid_batch_search, grid_batch_search_dyn, materialize_codes, score_codes,
};
pub use groundtruth::{GtEntry, GtFailure, GtReport, check_groundtruth, parse_groundtruth};
pub use search::{SearchResult, SearchStats, exhaustive_search, summarize};
pub use topk::{IntScored, RankScore, TopK, TopKOf, TopKU32, rank_cmp_u32, top_k_dense};
