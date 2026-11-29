//! Source readers that turn the three models' raw data into [`index::ForwardSource`]s and
//! [`common::QuerySet`]s.
//!
//! * [`seismic`] - SPLADE-v3 in the Seismic binary format (documents are memory-mapped, **never**
//!   copied into RAM; rows are a permutation of passage ids that `doc_ids.npy` undoes).
//! * [`deepimpact`] - Castorini DeepImpact JSONL shards (`docs*.json.gz`, integer impacts).
//! * [`bm25`] - `collection.tsv` + an approximation of Anserini's English analyzer, with Lucene
//!   BM25 impacts computed at build time.
//! * [`queries`] - text / pre-tokenized query readers.
//!
//! All sources use docID == MS MARCO passage id, so any two indexes share a doc-id space.
//! Unsafe code is confined to the `mmap` calls in [`seismic`] and [`bm25`].
#![deny(unsafe_code)]

pub mod bm25;
pub mod deepimpact;
pub mod queries;
pub mod seismic;
