//! BM25 over `collection.tsv` (`pid <TAB> passage`, one passage per line).
//!
//! # Analyzer (approximation of Anserini's `DefaultEnglishAnalyzer`; used for docs *and* queries)
//!
//! 1. Lowercase (Unicode `to_lowercase`).
//! 2. Tokens are maximal runs of Unicode alphanumerics; an apostrophe (`'` or `’`) *between two
//!    alphanumerics* stays inside the token.
//! 3. A trailing possessive `'s` is stripped, then any remaining apostrophes are removed
//!    (`don't` -> `dont`, `Deen's` -> `deen`).
//! 4. Lucene's 33 English stopwords are removed.
//! 5. Snowball English (Porter2) stemming via `rust-stemmers`.
//!
//! # Ingestion
//!
//! The file is memory-mapped and split into `~4 x threads` newline-aligned byte ranges that are
//! tokenized in parallel, each with a local vocabulary and per-document `(term, tf)` lists
//! ([`parse_chunk`]). [`merge_chunks`] builds the sorted global vocabulary (deterministic),
//! remaps ids and verifies that passage ids are exactly `0..N` in file order.
//! `dl` is the number of analyzed tokens (after stopword removal).
//!
//! # Impacts (Lucene BM25)
//!
//! `idf_t = ln(1 + (N - df_t + 0.5) / (df_t + 0.5))`,
//! `w(t,d) = idf_t * tf / (tf + k1 * (1 - b + b * dl / avgdl))`, computed in `f64`, stored `f32`.

use anyhow::{Context, Result, bail, ensure};
use common::Vocab;
use index::ForwardCsr;
use memmap2::Mmap;
use rayon::prelude::*;
use rust_stemmers::{Algorithm, Stemmer};
use rustc_hash::FxHashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

/// Default Lucene BM25 parameters used for the baseline check (Anserini MS MARCO v1 tuned).
pub const DEFAULT_K1: f64 = 0.82;
pub const DEFAULT_B: f64 = 0.68;

fn is_stopword(t: &str) -> bool {
    matches!(
        t,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "but"
            | "by"
            | "for"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "no"
            | "not"
            | "of"
            | "on"
            | "or"
            | "such"
            | "that"
            | "the"
            | "their"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "to"
            | "was"
            | "will"
            | "with"
    )
}

/// Text analyzer (see module docs).
pub struct Analyzer {
    stemmer: Stemmer,
}

impl Default for Analyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl Analyzer {
    pub fn new() -> Self {
        Self {
            stemmer: Stemmer::create(Algorithm::English),
        }
    }

    /// Calls `f` with every final (stemmed) term of `text`, in order.
    pub fn for_each_token(&self, text: &str, mut f: impl FnMut(&str)) {
        let mut lowered = String::with_capacity(text.len());
        for c in text.chars() {
            lowered.extend(c.to_lowercase());
        }
        let mut tok = String::new();
        let mut it = lowered.chars().peekable();
        let emit = |tok: &mut String, f: &mut dyn FnMut(&str)| {
            if tok.is_empty() {
                return;
            }
            if tok.ends_with("'s") {
                tok.truncate(tok.len() - 2);
            }
            tok.retain(|c| c != '\'');
            if !tok.is_empty() && !is_stopword(tok) {
                f(&self.stemmer.stem(tok));
            }
            tok.clear();
        };
        while let Some(c) = it.next() {
            if c.is_alphanumeric() {
                tok.push(c);
            } else if (c == '\'' || c == '’')
                && !tok.is_empty()
                && it.peek().is_some_and(|n| n.is_alphanumeric())
            {
                tok.push('\'');
            } else {
                emit(&mut tok, &mut f);
            }
        }
        emit(&mut tok, &mut f);
    }

    /// Convenience: all terms of `text` as owned strings.
    pub fn analyze(&self, text: &str) -> Vec<String> {
        let mut v = Vec::new();
        self.for_each_token(text, |t| v.push(t.to_owned()));
        v
    }
}

/// Parsed byte range of the collection with chunk-local term ids.
#[derive(Debug, Default)]
pub struct Chunk {
    pub pids: Vec<u32>,
    pub doc_lens: Vec<u32>,
    /// Length `pids.len() + 1`, indexes `terms` / `tfs`.
    pub doc_offsets: Vec<u64>,
    pub terms: Vec<u32>,
    pub tfs: Vec<u32>,
    /// Local id -> term (arbitrary order).
    pub local_terms: Vec<String>,
}

/// Tokenizes every line in `bytes` (which must start and end on line boundaries).
pub fn parse_chunk(bytes: &[u8], analyzer: &Analyzer) -> Result<Chunk> {
    let mut ch = Chunk {
        doc_offsets: vec![0],
        ..Default::default()
    };
    let mut local: FxHashMap<String, u32> = FxHashMap::default();
    let mut ids: Vec<u32> = Vec::new();
    for raw in bytes.split(|&b| b == b'\n') {
        let line = common::io::strip_eol(raw);
        if line.is_empty() {
            continue;
        }
        let tab = line
            .iter()
            .position(|&b| b == b'\t')
            .context("collection line without a TAB")?;
        let pid: u32 = std::str::from_utf8(&line[..tab])
            .ok()
            .and_then(|s| s.parse().ok())
            .with_context(|| {
                format!(
                    "bad passage id {:?}",
                    String::from_utf8_lossy(&line[..tab.min(20)])
                )
            })?;
        let text = String::from_utf8_lossy(&line[tab + 1..]);
        ids.clear();
        analyzer.for_each_token(&text, |tok| {
            let id = match local.get(tok) {
                Some(&i) => i,
                None => {
                    let i = local.len() as u32;
                    local.insert(tok.to_owned(), i);
                    i
                }
            };
            ids.push(id);
        });
        ch.pids.push(pid);
        ch.doc_lens.push(ids.len() as u32);
        ids.sort_unstable();
        let mut i = 0;
        while i < ids.len() {
            let mut j = i + 1;
            while j < ids.len() && ids[j] == ids[i] {
                j += 1;
            }
            ch.terms.push(ids[i]);
            ch.tfs.push((j - i) as u32);
            i = j;
        }
        ch.doc_offsets.push(ch.terms.len() as u64);
    }
    let mut names = vec![String::new(); local.len()];
    for (t, i) in local {
        names[i as usize] = t;
    }
    ch.local_terms = names;
    Ok(ch)
}

/// Splits `bytes` into at most `n` non-empty ranges, each starting at the beginning of a line
/// and ending just after a `\n` (or at EOF).
pub fn split_ranges(bytes: &[u8], n: usize) -> Vec<Range<usize>> {
    let n = n.max(1);
    let mut cuts = vec![0usize];
    for i in 1..n {
        let guess = (bytes.len() as u128 * i as u128 / n as u128) as usize;
        let from = guess.max(*cuts.last().unwrap());
        let cut = bytes[from..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(bytes.len(), |p| from + p + 1);
        cuts.push(cut);
    }
    cuts.push(bytes.len());
    cuts.windows(2)
        .filter(|w| w[0] < w[1])
        .map(|w| w[0]..w[1])
        .collect()
}

/// Merged term-frequency forward data (before impacts are computed).
pub struct Bm25Raw {
    pub vocab: Vocab,
    pub doc_lens: Vec<u32>,
    pub doc_offsets: Vec<u64>,
    pub terms: Vec<u32>,
    pub tfs: Vec<u32>,
}

/// Merges chunks given **in file order**; verifies pids are exactly `0, 1, 2, ...`.
pub fn merge_chunks(mut chunks: Vec<Chunk>) -> Result<Bm25Raw> {
    let mut expect = 0u32;
    for ch in &chunks {
        for &p in &ch.pids {
            if p != expect {
                bail!("collection is not in passage-id order 0..N: expected {expect}, found {p}");
            }
            expect += 1;
        }
    }
    let mut all: Vec<&str> = chunks
        .iter()
        .flat_map(|c| c.local_terms.iter().map(String::as_str))
        .collect();
    all.par_sort_unstable();
    all.dedup();
    let terms: Vec<String> = all.into_iter().map(str::to_owned).collect();
    ensure!(terms.len() < u32::MAX as usize, "vocabulary too large");

    chunks.par_iter_mut().try_for_each(|c| -> Result<()> {
        let map: Vec<u32> = c
            .local_terms
            .iter()
            .map(|t| {
                terms
                    .binary_search_by(|g| g.as_str().cmp(t))
                    .map(|i| i as u32)
            })
            .collect::<Result<_, _>>()
            .map_err(|_| anyhow::anyhow!("local term missing from global vocabulary"))?;
        for t in &mut c.terms {
            *t = map[*t as usize];
        }
        Ok(())
    })?;

    let total: usize = chunks.iter().map(|c| c.terms.len()).sum();
    let mut raw = Bm25Raw {
        vocab: Vocab::new(terms),
        doc_lens: Vec::with_capacity(expect as usize),
        doc_offsets: Vec::with_capacity(expect as usize + 1),
        terms: Vec::with_capacity(total),
        tfs: Vec::with_capacity(total),
    };
    raw.doc_offsets.push(0);
    for c in chunks {
        let base = raw.terms.len() as u64;
        raw.doc_offsets
            .extend(c.doc_offsets[1..].iter().map(|o| o + base));
        raw.terms.extend_from_slice(&c.terms);
        raw.tfs.extend_from_slice(&c.tfs);
        raw.doc_lens.extend_from_slice(&c.doc_lens);
    }
    Ok(raw)
}

/// Reads and analyzes the whole collection in parallel.
pub fn parse_collection(path: &Path) -> Result<Bm25Raw> {
    let t0 = Instant::now();
    let f = File::open(path).with_context(|| format!("open {path:?}"))?;
    // SAFETY: read-only mapping of an immutable input file; only shared slices are created.
    // (Undefined behaviour if another process truncates the file while mapped; accepted.)
    #[allow(unsafe_code)]
    let mmap = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {path:?}"))?;
    let ranges = split_ranges(&mmap, 4 * rayon::current_num_threads());
    eprintln!("[bm25] {} bytes in {} ranges", mmap.len(), ranges.len());
    let chunks: Vec<Chunk> = ranges
        .par_iter()
        .map(|r| {
            let an = Analyzer::new();
            parse_chunk(&mmap[r.clone()], &an)
        })
        .collect::<Result<_>>()?;
    eprintln!(
        "[bm25] tokenized at {:.0}s; merging",
        t0.elapsed().as_secs_f64()
    );
    let raw = merge_chunks(chunks)?;
    eprintln!(
        "[bm25] {} docs, {} terms, {} postings at {:.0}s",
        raw.doc_lens.len(),
        raw.vocab.len(),
        raw.terms.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(raw)
}

/// BM25 impacts attached to the forward data.
pub struct Bm25Forward {
    pub csr: ForwardCsr,
    pub vocab: Vocab,
    pub avgdl: f64,
}

impl Bm25Raw {
    /// Computes Lucene-BM25 impacts and returns a [`ForwardCsr`] (consumes `self`).
    pub fn into_forward(self, k1: f64, b: f64) -> Bm25Forward {
        let n = self.doc_lens.len();
        let v = self.vocab.len();
        let sum_dl: u64 = self.doc_lens.iter().map(|&x| x as u64).sum();
        let avgdl = sum_dl as f64 / n.max(1) as f64;
        let mut df = vec![0u32; v];
        for &t in &self.terms {
            df[t as usize] += 1;
        }
        let nn = n as f64;
        let idf: Vec<f64> = df
            .iter()
            .map(|&d| (1.0 + (nn - d as f64 + 0.5) / (d as f64 + 0.5)).ln())
            .collect();

        // Fill weights in parallel over blocks of documents (safe disjoint slices).
        let mut weights = vec![0f32; self.terms.len()];
        const BLOCK: usize = 8192;
        let mut jobs: Vec<(Range<usize>, &mut [f32])> = Vec::new();
        let mut rest: &mut [f32] = &mut weights;
        let mut d0 = 0usize;
        while d0 < n {
            let d1 = (d0 + BLOCK).min(n);
            let len = (self.doc_offsets[d1] - self.doc_offsets[d0]) as usize;
            let (head, tail) = rest.split_at_mut(len);
            jobs.push((d0..d1, head));
            rest = tail;
            d0 = d1;
        }
        let (doc_offsets, doc_lens, terms, tfs) =
            (&self.doc_offsets, &self.doc_lens, &self.terms, &self.tfs);
        jobs.par_iter_mut().for_each(|(docs, out)| {
            let base = doc_offsets[docs.start] as usize;
            for d in docs.clone() {
                let norm = k1 * (1.0 - b + b * doc_lens[d] as f64 / avgdl);
                for i in doc_offsets[d] as usize..doc_offsets[d + 1] as usize {
                    let tf = tfs[i] as f64;
                    out[i - base] = (idf[terms[i] as usize] * tf / (tf + norm)) as f32;
                }
            }
        });
        drop(jobs);
        let csr = ForwardCsr {
            doc_offsets: self.doc_offsets,
            terms: self.terms,
            weights,
            num_terms: v as u32,
        };
        Bm25Forward {
            csr,
            vocab: self.vocab,
            avgdl,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn an(s: &str) -> Vec<String> {
        Analyzer::new().analyze(s)
    }

    #[test]
    fn analyzer_paula_deen() {
        assert_eq!(
            an("What is Paula Deen's brother?"),
            ["what", "paula", "deen", "brother"]
        );
    }

    #[test]
    fn analyzer_details() {
        assert_eq!(an("don't"), ["dont"]);
        assert_eq!(an("Don’t STOP"), ["dont", "stop"]);
        assert_eq!(an("The cat and the hat"), ["cat", "hat"]);
        assert_eq!(an("running runs RAN"), ["run", "run", "ran"]);
        assert_eq!(an("rock'n'roll"), ["rocknrol"]); // apostrophes removed, then stemmed
        assert_eq!(an("'quoted' words'"), ["quot", "word"]);
        assert_eq!(an("U.S.A. 3.14 café"), ["u", "s", "3", "14", "café"]); // "a" is a stopword; no accent folding
        assert!(an("a an the of").is_empty());
        assert!(an("").is_empty());
    }

    #[test]
    fn analyzer_crlf_is_not_a_token() {
        assert_eq!(an("hello world\r"), ["hello", "world"]);
    }

    #[test]
    fn split_ranges_cover_exactly_and_align() {
        let data = b"0\ta\n1\tb\n2\tccc\n3\td\n4\te\n";
        for n in 1..12 {
            let rs = split_ranges(data, n);
            assert!(rs.len() <= n);
            assert_eq!(rs.first().unwrap().start, 0);
            assert_eq!(rs.last().unwrap().end, data.len());
            for w in rs.windows(2) {
                assert_eq!(w[0].end, w[1].start);
            }
            for r in &rs {
                assert!(r.start == 0 || data[r.start - 1] == b'\n');
                assert!(data[r.end - 1] == b'\n');
            }
        }
        assert!(split_ranges(b"", 4).is_empty());
        // No trailing newline.
        let rs = split_ranges(b"0\ta\n1\tb", 2);
        assert_eq!(rs.last().unwrap().end, 7);
    }

    #[test]
    fn end_to_end_small_collection_and_weights() {
        let text = "0\tcat dog dog\r\n1\tthe cat\n2\t\n3\tdog fish fish fish\n";
        let a = Analyzer::new();
        // Parse as two chunks (split between docs 1 and 2) and merge.
        let split = text.find("2\t").unwrap();
        let c1 = parse_chunk(&text.as_bytes()[..split], &a).unwrap();
        let c2 = parse_chunk(&text.as_bytes()[split..], &a).unwrap();
        let raw = merge_chunks(vec![c1, c2]).unwrap();
        assert_eq!(raw.vocab.terms, ["cat", "dog", "fish"]);
        assert_eq!(raw.doc_lens, [3, 1, 0, 4]);
        assert_eq!(raw.doc_offsets, [0, 2, 3, 3, 5]);
        assert_eq!(raw.terms, [0, 1, 0, 1, 2]);
        assert_eq!(raw.tfs, [1, 2, 1, 1, 3]);

        let (k1, b) = (0.82, 0.68);
        let fwd = raw.into_forward(k1, b);
        let avgdl = 8.0 / 4.0;
        assert!((fwd.avgdl - avgdl).abs() < 1e-12);
        // df: cat=2, dog=2, fish=1; N=4
        let idf = |df: f64| (1.0 + (4.0 - df + 0.5) / (df + 0.5)).ln();
        let w =
            |idf: f64, tf: f64, dl: f64| (idf * tf / (tf + k1 * (1.0 - b + b * dl / avgdl))) as f32;
        let c = &fwd.csr;
        assert_eq!(c.weights.len(), 5);
        assert_eq!(c.weights[0], w(idf(2.0), 1.0, 3.0));
        assert_eq!(c.weights[1], w(idf(2.0), 2.0, 3.0));
        assert_eq!(c.weights[2], w(idf(2.0), 1.0, 1.0));
        assert_eq!(c.weights[3], w(idf(2.0), 1.0, 4.0));
        assert_eq!(c.weights[4], w(idf(1.0), 3.0, 4.0));
        assert!(c.weights.iter().all(|&x| x > 0.0));
    }

    #[test]
    fn merge_rejects_out_of_order_or_gappy_pids() {
        let a = Analyzer::new();
        let c = parse_chunk(b"0\tx\n2\ty\n", &a).unwrap();
        assert!(merge_chunks(vec![c]).is_err());
        let c1 = parse_chunk(b"1\tx\n", &a).unwrap();
        assert!(merge_chunks(vec![c1]).is_err());
        assert!(parse_chunk(b"nopid\n", &a).is_err());
        assert!(parse_chunk(b"x\ttext\n", &a).is_err());
    }
}
