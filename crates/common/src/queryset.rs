//! Weighted queries, independent of the model that produced them.

use crate::TermId;

/// A batch of queries.
///
/// Invariants (enforced by [`QuerySet::push`]): per query, terms are unique, sorted by
/// [`TermId`] and have finite weights `> 0`. Duplicate input terms have their weights summed
/// (in input order, so the result is deterministic).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QuerySet {
    pub qids: Vec<String>,
    pub terms: Vec<Vec<(TermId, f32)>>,
}

/// Sorts by term id, sums duplicates and drops non-positive / non-finite weights.
pub fn normalize_terms(mut raw: Vec<(TermId, f32)>) -> Vec<(TermId, f32)> {
    raw.retain(|&(_, w)| w.is_finite() && w > 0.0);
    raw.sort_by_key(|&(t, _)| t); // stable: duplicate sums follow input order
    let mut out: Vec<(TermId, f32)> = Vec::with_capacity(raw.len());
    for (t, w) in raw {
        match out.last_mut() {
            Some(last) if last.0 == t => last.1 += w,
            _ => out.push((t, w)),
        }
    }
    out
}

impl QuerySet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a query, normalizing its terms (see type docs).
    pub fn push(&mut self, qid: impl Into<String>, raw: impl IntoIterator<Item = (TermId, f32)>) {
        self.qids.push(qid.into());
        self.terms.push(normalize_terms(raw.into_iter().collect()));
    }

    pub fn len(&self) -> usize {
        self.qids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.qids.is_empty()
    }

    /// Number of queries with no terms.
    pub fn num_empty(&self) -> usize {
        self.terms.iter().filter(|t| t.is_empty()).count()
    }

    /// Largest term id used by any query, if any.
    pub fn max_term(&self) -> Option<TermId> {
        self.terms.iter().flatten().map(|&(t, _)| t).max()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_dedups_sorts_and_filters() {
        let mut qs = QuerySet::new();
        qs.push(
            "a",
            [
                (5, 1.0),
                (2, 0.5),
                (5, 2.0),
                (9, 0.0),
                (1, f32::NAN),
                (3, -1.0),
            ],
        );
        qs.push("b", std::iter::empty());
        assert_eq!(qs.terms[0], vec![(2, 0.5), (5, 3.0)]);
        assert_eq!(qs.num_empty(), 1);
        assert_eq!(qs.max_term(), Some(5));
        assert_eq!(qs.len(), 2);
    }
}
