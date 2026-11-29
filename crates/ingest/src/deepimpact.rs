//! Castorini DeepImpact collection: `docs00.json.gz` .. `docs17.json.gz`, one JSON object per line
//!
//! ```json
//! {"id": 0, "contents": "passage text", "vector": {"term": 65.0, "other": 12.0}}
//! ```
//!
//! `id` is the MS MARCO passage id (a JSON integer; a numeric string is also accepted).
//! Weights are integer-valued floats (8-bit impacts, 0..255); exact zeros exist (e.g. `"how":
//! 0.0`) and are **dropped** (counted in [`DropCounts`]). Non-integral weights are counted but
//! kept (expected: none).
//!
//! Each shard is parsed independently (rayon, one task per file) into a [`Shard`] with a local
//! vocabulary; [`merge_shards`] then builds the final vocabulary as the **lexicographically
//! sorted** union of all local vocabularies (so term ids are deterministic regardless of thread
//! timing or shard order), remaps the local ids and concatenates the shards in doc-id order into
//! a [`ForwardCsr`]. Shards must cover `0..N` exactly once as contiguous id ranges.
//!
//! Keys are deserialized without allocating when serde_json can borrow them from the input line;
//! keys containing JSON escapes fall back to an owned `String`. `contents` is not declared, so
//! serde skips it.

use anyhow::{Context, Result, bail, ensure};
use common::{Vocab, io::open_maybe_gz};
use index::{DropCounts, ForwardCsr};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, Visitor};
use std::borrow::Cow;
use std::fmt;
use std::io::BufRead;
use std::path::{Path, PathBuf};

/// `"vector": {...}` as an ordered list of `(term, weight)` (borrowing keys when possible).
struct Vector<'a>(Vec<(Cow<'a, str>, f32)>);

struct Key<'a>(Cow<'a, str>);

impl<'de: 'a, 'a> Deserialize<'de> for Key<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct KeyVisitor<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> Visitor<'de> for KeyVisitor<'a> {
            type Value = Key<'a>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string key")
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Key<'a>, E> {
                Ok(Key(Cow::Borrowed(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Key<'a>, E> {
                Ok(Key(Cow::Owned(v.to_owned())))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Key<'a>, E> {
                Ok(Key(Cow::Owned(v)))
            }
        }
        d.deserialize_str(KeyVisitor(std::marker::PhantomData))
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for Vector<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> Visitor<'de> for V<'a> {
            type Value = Vector<'a>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a map of term -> weight")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Vector<'a>, A::Error> {
                let mut v = Vec::with_capacity(m.size_hint().unwrap_or(64));
                while let Some((Key(k), w)) = m.next_entry::<Key<'a>, f32>()? {
                    v.push((k, w));
                }
                Ok(Vector(v))
            }
        }
        d.deserialize_map(V(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IdField {
    Num(u64),
    Str(String),
}

#[derive(Deserialize)]
struct Line<'a> {
    id: IdField,
    #[serde(borrow)]
    vector: Vector<'a>,
}

/// One parsed shard with shard-local term ids.
#[derive(Debug, Default)]
pub struct Shard {
    /// Doc id of the first document; docs are `first_id .. first_id + num_docs`.
    pub first_id: u32,
    pub num_docs: u32,
    /// Local id -> term (arbitrary order).
    pub local_terms: Vec<String>,
    /// Length `num_docs + 1`.
    pub doc_offsets: Vec<u64>,
    /// Shard-local term ids.
    pub terms: Vec<u32>,
    pub weights: Vec<f32>,
    pub drops: DropCounts,
}

/// Parses one JSONL shard. Doc ids must be consecutive (`first, first+1, ...`).
pub fn parse_shard(mut reader: impl BufRead) -> Result<Shard> {
    let mut sh = Shard {
        doc_offsets: vec![0],
        ..Default::default()
    };
    let mut local: FxHashMap<String, u32> = FxHashMap::default();
    let mut line = Vec::new();
    let mut scratch: Vec<u32> = Vec::new();
    let mut lineno = 0usize;
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        lineno += 1;
        let l = common::io::strip_eol(&line);
        if l.is_empty() {
            continue;
        }
        let rec: Line = serde_json::from_slice(l).with_context(|| format!("line {lineno}"))?;
        let id: u32 = match rec.id {
            IdField::Num(n) => u32::try_from(n).context("id exceeds u32")?,
            IdField::Str(s) => s.trim().parse().with_context(|| format!("id {s:?}"))?,
        };
        if sh.num_docs == 0 {
            sh.first_id = id;
        } else if id != sh.first_id + sh.num_docs {
            bail!(
                "line {lineno}: id {id} is not consecutive (expected {})",
                sh.first_id + sh.num_docs
            );
        }
        let start = sh.terms.len();
        for (term, w) in rec.vector.0 {
            if !w.is_finite() {
                sh.drops.non_finite += 1;
                continue;
            }
            if w <= 0.0 {
                sh.drops.zero_or_negative += 1;
                continue;
            }
            if w.fract() != 0.0 {
                sh.drops.non_integral += 1;
            }
            let lid = match local.get(term.as_ref()) {
                Some(&i) => i,
                None => {
                    let i = local.len() as u32;
                    local.insert(term.into_owned(), i);
                    i
                }
            };
            sh.terms.push(lid);
            sh.weights.push(w);
        }
        // No duplicate terms within a document (a JSON object with repeated keys).
        scratch.clear();
        scratch.extend_from_slice(&sh.terms[start..]);
        scratch.sort_unstable();
        if scratch.windows(2).any(|p| p[0] == p[1]) {
            bail!("line {lineno} (id {id}): duplicate term in vector");
        }
        sh.num_docs += 1;
        sh.doc_offsets.push(sh.terms.len() as u64);
    }
    ensure!(sh.num_docs > 0, "empty shard");
    let mut names = vec![String::new(); local.len()];
    for (t, i) in local {
        names[i as usize] = t;
    }
    sh.local_terms = names;
    Ok(sh)
}

/// The merged DeepImpact forward index.
pub struct DeepImpactForward {
    pub csr: ForwardCsr,
    pub vocab: Vocab,
    pub drops: DropCounts,
}

/// Merges shards (any input order) into one pid-ordered CSR with a sorted global vocabulary.
pub fn merge_shards(mut shards: Vec<Shard>) -> Result<DeepImpactForward> {
    ensure!(!shards.is_empty(), "no shards");
    shards.sort_by_key(|s| s.first_id);
    let mut expect = 0u32;
    for s in &shards {
        ensure!(
            s.first_id == expect,
            "shards are not contiguous: expected a shard starting at id {expect}, found {}",
            s.first_id
        );
        expect = expect
            .checked_add(s.num_docs)
            .context("doc id space overflows u32")?;
    }
    let num_docs = expect;

    // Global vocabulary: sorted union (deterministic).
    let mut all: Vec<&str> = shards
        .iter()
        .flat_map(|s| s.local_terms.iter().map(String::as_str))
        .collect();
    all.par_sort_unstable();
    all.dedup();
    let terms: Vec<String> = all.into_iter().map(str::to_owned).collect();
    ensure!(terms.len() < u32::MAX as usize, "vocabulary too large");

    // Remap local -> global ids in place (parallel over shards).
    shards.par_iter_mut().try_for_each(|s| -> Result<()> {
        let map: Vec<u32> = s
            .local_terms
            .iter()
            .map(|t| {
                terms
                    .binary_search_by(|g| g.as_str().cmp(t))
                    .map(|i| i as u32)
            })
            .collect::<Result<_, _>>()
            .map_err(|_| anyhow::anyhow!("local term missing from global vocabulary"))?;
        for t in &mut s.terms {
            *t = map[*t as usize];
        }
        Ok(())
    })?;

    // Concatenate, freeing each shard's arrays as soon as they are copied.
    let total: usize = shards.iter().map(|s| s.terms.len()).sum();
    let mut csr = ForwardCsr {
        doc_offsets: Vec::with_capacity(num_docs as usize + 1),
        terms: Vec::with_capacity(total),
        weights: Vec::with_capacity(total),
        num_terms: terms.len() as u32,
    };
    csr.doc_offsets.push(0);
    let mut drops = DropCounts::default();
    for s in shards {
        let base = csr.terms.len() as u64;
        csr.doc_offsets
            .extend(s.doc_offsets[1..].iter().map(|o| o + base));
        csr.terms.extend_from_slice(&s.terms);
        csr.weights.extend_from_slice(&s.weights);
        drops.add(&s.drops);
    }
    Ok(DeepImpactForward {
        csr,
        vocab: Vocab::new(terms),
        drops,
    })
}

/// Lists `docs*.json.gz` (or `.json`) shards in `dir`, sorted by name.
pub fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read_dir {dir:?}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n.starts_with("docs") && (n.ends_with(".json.gz") || n.ends_with(".json"))
            })
        })
        .collect();
    v.sort();
    ensure!(!v.is_empty(), "no docs*.json.gz shards found in {dir:?}");
    Ok(v)
}

/// Loads every shard in `dir` in parallel and merges them.
pub fn load_deepimpact_dir(dir: &Path) -> Result<DeepImpactForward> {
    let paths = shard_paths(dir)?;
    eprintln!("[deepimpact] parsing {} shards", paths.len());
    let t0 = std::time::Instant::now();
    let shards: Vec<Shard> = paths
        .par_iter()
        .map(|p| {
            let sh = parse_shard(open_maybe_gz(p)?).with_context(|| format!("shard {p:?}"))?;
            eprintln!(
                "[deepimpact] {:?}: ids {}..{} ({} postings) at {:.0}s",
                p.file_name().unwrap_or_default(),
                sh.first_id,
                sh.first_id + sh.num_docs,
                sh.terms.len(),
                t0.elapsed().as_secs_f64()
            );
            Ok(sh)
        })
        .collect::<Result<_>>()?;
    let out = merge_shards(shards)?;
    eprintln!(
        "[deepimpact] merged: {} docs, {} terms, {} postings; dropped {:?}",
        out.csr.doc_offsets.len() - 1,
        out.vocab.len(),
        out.csr.terms.len(),
        out.drops
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use index::ForwardSource;

    const A: &str = r#"{"id": 0, "contents": "x \"q\" y", "vector": {"zebra": 10.0, "how": 0.0, "ant": 255.0}}
{"id": 1, "contents": "", "vector": {"ant": 3.0}}
"#;
    const B: &str = r#"{"id": 2, "contents": "z", "vector": {"b\u00e9": 7.0, "cat": 1.5, "zebra": 2.0}}
{"id": "3", "contents": "z", "vector": {"how": 0.0}}
"#;

    fn rows(csr: &ForwardCsr, vocab: &Vocab) -> Vec<Vec<(String, f32)>> {
        let mut out = Vec::new();
        for d in 0..csr.num_docs() as usize {
            let (lo, hi) = (csr.doc_offsets[d] as usize, csr.doc_offsets[d + 1] as usize);
            let mut r: Vec<(String, f32)> = (lo..hi)
                .map(|i| (vocab.terms[csr.terms[i] as usize].clone(), csr.weights[i]))
                .collect();
            r.sort_by(|a, b| a.0.cmp(&b.0));
            out.push(r);
        }
        out
    }

    #[test]
    fn parses_drops_zeros_and_handles_escapes() {
        let s = parse_shard(A.as_bytes()).unwrap();
        assert_eq!((s.first_id, s.num_docs), (0, 2));
        assert_eq!(s.drops.zero_or_negative, 1);
        assert_eq!(s.drops.non_integral, 0);
        assert_eq!(s.terms.len(), 3);
        let t = parse_shard(B.as_bytes()).unwrap();
        assert_eq!((t.first_id, t.num_docs), (2, 2));
        assert_eq!(t.drops.non_integral, 1); // cat: 1.5 (kept)
        assert!(t.local_terms.iter().any(|x| x == "bé")); // escaped key unescaped
        assert_eq!(t.doc_offsets, vec![0, 3, 3]); // doc 3 is empty after dropping
    }

    #[test]
    fn merge_is_deterministic_across_shard_order() {
        let fwd1 = merge_shards(vec![
            parse_shard(A.as_bytes()).unwrap(),
            parse_shard(B.as_bytes()).unwrap(),
        ])
        .unwrap();
        let fwd2 = merge_shards(vec![
            parse_shard(B.as_bytes()).unwrap(),
            parse_shard(A.as_bytes()).unwrap(),
        ])
        .unwrap();
        assert_eq!(fwd1.vocab, fwd2.vocab);
        assert_eq!(fwd1.csr, fwd2.csr);
        assert_eq!(fwd1.vocab.terms, ["ant", "bé", "cat", "zebra"]); // sorted
        assert_eq!(fwd1.csr.num_docs(), 4);
        assert_eq!(fwd1.drops.zero_or_negative, 2);
        let r = rows(&fwd1.csr, &fwd1.vocab);
        assert_eq!(
            r[0],
            vec![("ant".to_string(), 255.0), ("zebra".to_string(), 10.0)]
        );
        assert_eq!(r[1], vec![("ant".to_string(), 3.0)]);
        assert_eq!(r[2].len(), 3);
        assert!(r[3].is_empty());
    }

    #[test]
    fn rejects_gaps_overlaps_and_duplicates() {
        // Gap (ids 0,1 then 3).
        let c = r#"{"id": 3, "vector": {"a": 1.0}}"#;
        assert!(
            merge_shards(vec![
                parse_shard(A.as_bytes()).unwrap(),
                parse_shard(c.as_bytes()).unwrap()
            ])
            .is_err()
        );
        // Must start at 0.
        assert!(merge_shards(vec![parse_shard(B.as_bytes()).unwrap()]).is_err());
        // Non-consecutive ids inside a shard.
        let bad = "{\"id\": 0, \"vector\": {\"a\": 1.0}}\n{\"id\": 2, \"vector\": {\"a\": 1.0}}\n";
        assert!(parse_shard(bad.as_bytes()).is_err());
        // Duplicate key in one vector.
        let dup = r#"{"id": 0, "vector": {"a": 1.0, "a": 2.0}}"#;
        assert!(parse_shard(dup.as_bytes()).is_err());
        assert!(parse_shard(&b""[..]).is_err());
    }
}
