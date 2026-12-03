//! Raw (unquantized `f32`) inverted indexes.
//!
//! * [`forward`] - the [`ForwardSource`] trait (anything that can enumerate documents as
//!   `(terms, weights)` rows in ascending doc-id order) and the in-memory [`ForwardCsr`].
//! * [`inverted`] - [`InvertedIndex`] and the parallel two-pass counting inversion [`invert`].
//! * [`grid`] - [`GridIndex`], the native-grid (per-term distinct value table + `u16` level)
//!   representation used by the Phase 2 quantization sweep.
//! * [`rinv`] - the `.rinv` on-disk format plus `.vocab` / `.meta.json` sidecars.
//! * [`stats`] - [`IndexStats`] / [`DropCounts`].
//!
//! Global invariants of an [`InvertedIndex`]: every posting list is strictly ascending in doc
//! id, every weight is finite and `> 0` (zero weights are never stored), and
//! `offsets[V] == docids.len() == weights.len()`.
//!
//! The compressed [`lsx`] format uses [`bitpack`] for its posting blocks.
#![deny(unsafe_code)]

pub mod bitpack;
pub mod forward;
pub mod grid;
pub mod inverted;
pub mod lsx;
pub mod rinv;
pub mod stats;

pub use forward::{ForwardCsr, ForwardSource};
pub use grid::{GridIndex, MAX_LEVELS, term_groups};
pub use inverted::{INVERT_PASSES, InvertedIndex, invert, invert_with_chunks};
pub use stats::{DropCounts, IndexMeta, IndexStats};
