//! Forward (document -> postings) sources.

use common::{DocId, TermId};
use std::ops::Range;

/// A read-only, thread-shareable stream of documents.
///
/// Contract for implementors: `visit_range` calls `f` for the docs of `range` (clamped to
/// `0..num_docs`) in **strictly ascending** doc-id order and may skip docs with no postings.
/// `terms` and `weights` have equal length, weights are finite and `> 0`, and no term repeats
/// within a document. The inversion calls `visit_range` twice per chunk and requires both
/// passes to yield identical data.
pub trait ForwardSource: Sync {
    /// Exclusive upper bound on doc ids (`num_docs = max_doc_id + 1`).
    fn num_docs(&self) -> u32;
    /// Vocabulary size `V`; every term id is `< V`.
    fn num_terms(&self) -> u32;
    #[allow(clippy::type_complexity)]
    fn visit_range(&self, range: Range<u32>, f: &mut dyn FnMut(DocId, &[TermId], &[f32]));
}

/// Compressed-sparse-row forward index held in RAM. Doc `d` owns
/// `[doc_offsets[d], doc_offsets[d + 1])` of `terms` / `weights`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForwardCsr {
    /// Length `num_docs + 1`.
    pub doc_offsets: Vec<u64>,
    pub terms: Vec<TermId>,
    pub weights: Vec<f32>,
    pub num_terms: u32,
}

impl ForwardCsr {
    /// Builds a CSR from per-document rows (mainly for tests and tiny fixtures).
    pub fn from_docs(docs: &[Vec<(TermId, f32)>], num_terms: u32) -> Self {
        let mut c = Self {
            doc_offsets: vec![0],
            terms: Vec::new(),
            weights: Vec::new(),
            num_terms,
        };
        for d in docs {
            for &(t, w) in d {
                c.terms.push(t);
                c.weights.push(w);
            }
            c.doc_offsets.push(c.terms.len() as u64);
        }
        c
    }

    pub fn num_postings(&self) -> u64 {
        self.terms.len() as u64
    }
}

impl ForwardSource for ForwardCsr {
    fn num_docs(&self) -> u32 {
        (self.doc_offsets.len().saturating_sub(1)) as u32
    }

    fn num_terms(&self) -> u32 {
        self.num_terms
    }

    fn visit_range(&self, range: Range<u32>, f: &mut dyn FnMut(DocId, &[TermId], &[f32])) {
        let end = range.end.min(self.num_docs());
        for d in range.start..end {
            let (lo, hi) = (
                self.doc_offsets[d as usize] as usize,
                self.doc_offsets[d as usize + 1] as usize,
            );
            if lo < hi {
                f(d, &self.terms[lo..hi], &self.weights[lo..hi]);
            }
        }
    }
}
