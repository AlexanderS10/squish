//! Query readers: `qid <TAB> text` files (optionally gzipped, CRLF-safe).

use crate::bm25::Analyzer;
use anyhow::{Context, Result};
use common::{QuerySet, TermId, Vocab, io::read_tsv2};
use std::path::Path;

/// How many query terms were found / lost while mapping to a vocabulary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryLoadStats {
    pub total_terms: u64,
    pub unknown_terms: u64,
}

/// `qid \t space-separated pre-tokenized terms` (DeepImpact topics). Weight 1.0 per occurrence;
/// terms missing from `vocab` are dropped and counted.
pub fn read_pretokenized_queries(path: &Path, vocab: &Vocab) -> Result<(QuerySet, QueryLoadStats)> {
    let map = vocab.lookup_map();
    let mut qs = QuerySet::new();
    let mut st = QueryLoadStats::default();
    for (qid, text) in read_tsv2(path)? {
        let mut raw: Vec<(TermId, f32)> = Vec::new();
        for tok in text.split_whitespace() {
            st.total_terms += 1;
            match map.get(tok) {
                Some(&t) => raw.push((t, 1.0)),
                None => st.unknown_terms += 1,
            }
        }
        qs.push(qid, raw);
    }
    Ok((qs, st))
}

/// `qid \t raw text` (MS MARCO / TREC DL). The text goes through `analyzer`; the query weight of a
/// term is its count in the analyzed query. Unknown terms are dropped and counted.
pub fn read_text_queries(
    path: &Path,
    vocab: &Vocab,
    analyzer: &Analyzer,
) -> Result<(QuerySet, QueryLoadStats)> {
    let map = vocab.lookup_map();
    let mut qs = QuerySet::new();
    let mut st = QueryLoadStats::default();
    for (qid, text) in read_tsv2(path).with_context(|| format!("queries {path:?}"))? {
        let mut raw: Vec<(TermId, f32)> = Vec::new();
        analyzer.for_each_token(&text, |tok| {
            st.total_terms += 1;
            match map.get(tok) {
                Some(&t) => raw.push((t, 1.0)),
                None => st.unknown_terms += 1,
            }
        });
        qs.push(qid, raw);
    }
    Ok((qs, st))
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::tmp::TempDir;

    fn vocab() -> Vocab {
        Vocab::new(
            ["brother", "deen", "paula", "what"]
                .map(String::from)
                .to_vec(),
        )
    }

    #[test]
    fn text_queries_crlf_and_counts() {
        let dir = TempDir::new("q");
        let p = dir.path().join("q.tsv");
        std::fs::write(
            &p,
            "1\twhat is Paula Deen's brother\r\n2\t paula paula zzzz\r\n3\tthe\r\n",
        )
        .unwrap();
        let (qs, st) = read_text_queries(&p, &vocab(), &Analyzer::new()).unwrap();
        assert_eq!(qs.qids, ["1", "2", "3"]);
        assert_eq!(qs.terms[0], vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]);
        assert_eq!(qs.terms[1], vec![(2, 2.0)]);
        assert!(qs.terms[2].is_empty());
        assert_eq!(
            st,
            QueryLoadStats {
                total_terms: 7,
                unknown_terms: 1
            }
        );
    }

    #[test]
    fn pretokenized_queries() {
        let dir = TempDir::new("q2");
        let p = dir.path().join("q.tsv");
        std::fs::write(&p, "7\tpaula what brother s deen\r\n8\tnothing known\r\n").unwrap();
        let (qs, st) = read_pretokenized_queries(&p, &vocab()).unwrap();
        assert_eq!(qs.terms[0], vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]);
        assert!(qs.terms[1].is_empty());
        assert_eq!(
            st,
            QueryLoadStats {
                total_terms: 7,
                unknown_terms: 3
            }
        );
    }
}
