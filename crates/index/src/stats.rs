//! Index statistics and sidecar metadata.

use crate::InvertedIndex;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Postings discarded by a source while reading (they are never indexed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropCounts {
    /// Weights `<= 0` (mostly exact zeros).
    pub zero_or_negative: u64,
    /// NaN / infinite weights.
    pub non_finite: u64,
    /// Weights with a fractional part (counted only by sources expected to be integral,
    /// i.e. DeepImpact; informational, such postings are kept).
    pub non_integral: u64,
}

impl DropCounts {
    pub fn add(&mut self, o: &DropCounts) {
        self.zero_or_negative += o.zero_or_negative;
        self.non_finite += o.non_finite;
        self.non_integral += o.non_integral;
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct IndexStats {
    pub num_docs: u32,
    pub num_terms: u32,
    pub nonempty_terms: u32,
    pub num_postings: u64,
    pub avg_postings_per_doc: f64,
    /// Average list length over non-empty terms.
    pub avg_list_len: f64,
    pub max_list_len: u64,
    pub weight_min: f64,
    pub weight_max: f64,
    pub weight_mean: f64,
    pub dropped: DropCounts,
}

impl IndexStats {
    pub fn compute(idx: &InvertedIndex, dropped: DropCounts) -> Self {
        let v = idx.num_terms() as usize;
        let (nonempty, maxlen) = (0..v)
            .into_par_iter()
            .map(|t| {
                let l = idx.offsets[t + 1] - idx.offsets[t];
                (u32::from(l > 0), l)
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1.max(b.1)));
        let (mn, mx, sum) = idx
            .weights
            .par_chunks(1 << 20)
            .map(|c| {
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                let mut s = 0f64;
                for &w in c {
                    mn = mn.min(w);
                    mx = mx.max(w);
                    s += w as f64;
                }
                (mn, mx, s)
            })
            .reduce(
                || (f32::INFINITY, f32::NEG_INFINITY, 0.0),
                |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2),
            );
        let p = idx.num_postings();
        Self {
            num_docs: idx.num_docs,
            num_terms: idx.num_terms(),
            nonempty_terms: nonempty,
            num_postings: p,
            avg_postings_per_doc: p as f64 / idx.num_docs.max(1) as f64,
            avg_list_len: p as f64 / nonempty.max(1) as f64,
            max_list_len: maxlen,
            weight_min: if p == 0 { 0.0 } else { mn as f64 },
            weight_max: if p == 0 { 0.0 } else { mx as f64 },
            weight_mean: if p == 0 { 0.0 } else { sum / p as f64 },
            dropped,
        }
    }
}

/// Contents of `<index>.meta.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct IndexMeta {
    /// e.g. `"splade-v3"`, `"deepimpact"`, `"bm25"`.
    pub model: String,
    pub sources: Vec<String>,
    /// Build parameters (e.g. `k1`, `b`).
    pub params: BTreeMap<String, serde_json::Value>,
    pub build_seconds: f64,
    pub peak_rss_bytes: u64,
    pub stats: IndexStats,
}
