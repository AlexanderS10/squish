//! Shared types and helpers for the learned-sparse-retrieval (LSR) Phase 0 codebase.
//!
//! * [`ranking`] - the canonical result order (`rank_cmp`), which reproduces `trec_eval`'s
//!   sorting (score descending, then **decimal docno string descending** on exact ties).
//! * [`trec`] - TREC run-file writer / reader.
//! * [`queryset`] - [`QuerySet`], the model-independent representation of weighted queries.
//! * [`vocab`] - term-id <-> string vocabulary with a trivial text serialization.
//! * [`npy`] - a minimal, *non-pickle* reader for 1-D `<U{n}` NumPy arrays.
//! * [`io`] - gzip-aware opening and CRLF-safe line iteration.
//! * [`rss`] - peak resident-set-size probe.
//! * [`tmp`] - tiny self-deleting temp directory used by tests.
//!
//! Document ids are MS MARCO v1 passage ids (`0..8_841_823`) in **every** model, so results
//! from different indexes are directly comparable.
#![deny(unsafe_code)]

pub mod io;
pub mod npy;
pub mod queryset;
pub mod ranking;
pub mod rss;
pub mod tmp;
pub mod trec;
pub mod vocab;

/// Document id == MS MARCO passage id.
pub type DocId = u32;
/// Dense term id `0..V`.
pub type TermId = u32;

pub use queryset::QuerySet;
pub use ranking::{ScoredDoc, docno_lex_cmp, docno_lex_key, rank_cmp};
pub use rss::peak_rss_bytes;
pub use vocab::Vocab;

#[cfg(not(target_endian = "little"))]
compile_error!("this project assumes a little-endian target (binary formats are LE)");
