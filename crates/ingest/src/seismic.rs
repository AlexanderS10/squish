//! SPLADE-v3 in the Seismic binary format (little-endian):
//!
//! ```text
//! u32 n_vectors
//! repeat n_vectors:  u32 nnz | nnz x u32 component ids (strictly ascending) | nnz x f32 weights
//! ```
//!
//! `documents.bin` (12 GB, 1.5 B postings) is memory-mapped read-only and never copied. Its rows
//! are **not** in passage-id order: `doc_ids.npy` (`<U7`) gives the passage id of row `i` and is a
//! permutation of `0..n`. [`SpladeDocs`] therefore iterates by *pid* (ascending) and maps
//! `pid -> row -> byte offset`; pids in a contiguous run mostly map to contiguous rows, so the
//! page cache sees mostly sequential reads.
//!
//! Weights `<= 0` are dropped (counted); non-finite weights, out-of-range or non-ascending
//! component ids are data errors. Because [`ForwardSource::visit_range`] has no error channel,
//! such errors are recorded (first one wins), the offending row is skipped, and the caller must
//! check [`SpladeDocs::check_error`] after inversion.

use anyhow::{Context, Result, bail, ensure};
use common::{QuerySet, Vocab, npy};
use index::ForwardSource;
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

fn read_u32(b: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]])
}

/// Memory-mapped SPLADE document collection.
pub struct SpladeDocs {
    mmap: Mmap,
    /// Byte offset of each row's `nnz` word, indexed by row.
    row_offsets: Vec<u64>,
    /// `pid_to_row[pid]` = row of `documents.bin` holding that passage.
    pid_to_row: Vec<u32>,
    num_terms: u32,
    dropped_nonpositive: AtomicU64,
    first_error: Mutex<Option<String>>,
}

impl SpladeDocs {
    /// Maps `docs_bin`, validates its framing, and builds the pid -> row table from `doc_ids_npy`
    /// (which must be a permutation of `0..n_vectors`).
    pub fn open(docs_bin: &Path, doc_ids_npy: &Path, num_terms: u32) -> Result<Self> {
        let f = File::open(docs_bin).with_context(|| format!("open {docs_bin:?}"))?;
        // SAFETY: the file is opened read-only and treated as immutable input data. The map is
        // only accessed through shared slices; the usual mmap caveat (undefined behaviour if
        // another process truncates or rewrites the file while mapped) is accepted for this
        // read-only dataset.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {docs_bin:?}"))?;
        let bytes: &[u8] = &mmap;
        ensure!(bytes.len() >= 4, "{docs_bin:?}: too short");
        let n = read_u32(bytes, 0) as usize;

        let doc_ids = npy::read_npy_u32_ids(doc_ids_npy)?;
        ensure!(
            doc_ids.len() == n,
            "doc_ids.npy has {} entries but documents.bin has {n} vectors",
            doc_ids.len()
        );
        let mut pid_to_row = vec![u32::MAX; n];
        for (row, &pid) in doc_ids.iter().enumerate() {
            ensure!((pid as usize) < n, "doc id {pid} out of range 0..{n}");
            ensure!(
                pid_to_row[pid as usize] == u32::MAX,
                "doc_ids.npy is not a permutation: pid {pid} appears twice"
            );
            pid_to_row[pid as usize] = row as u32;
        }

        let mut row_offsets = Vec::with_capacity(n);
        let mut pos = 4usize;
        for row in 0..n {
            ensure!(pos + 4 <= bytes.len(), "row {row}: truncated at byte {pos}");
            let nnz = read_u32(bytes, pos) as usize;
            let end = nnz
                .checked_mul(8)
                .and_then(|x| x.checked_add(pos + 4))
                .filter(|&e| e <= bytes.len());
            let Some(end) = end else {
                bail!("row {row}: nnz={nnz} runs past end of file");
            };
            row_offsets.push(pos as u64);
            pos = end;
        }
        ensure!(
            pos == bytes.len(),
            "{} trailing bytes after {n} rows",
            bytes.len() - pos
        );
        Ok(Self {
            mmap,
            row_offsets,
            pid_to_row,
            num_terms,
            dropped_nonpositive: AtomicU64::new(0),
            first_error: Mutex::new(None),
        })
    }

    pub fn num_rows(&self) -> usize {
        self.row_offsets.len()
    }

    /// Postings dropped so far because their weight was `<= 0`.
    pub fn dropped_nonpositive(&self) -> u64 {
        self.dropped_nonpositive.load(Ordering::Relaxed)
    }

    /// Returns the first data error recorded during `visit_range`, if any.
    pub fn check_error(&self) -> Result<()> {
        match self.first_error.lock().unwrap().as_ref() {
            Some(e) => bail!("SPLADE data error: {e}"),
            None => Ok(()),
        }
    }

    fn fail(&self, msg: String) {
        let mut g = self.first_error.lock().unwrap();
        if g.is_none() {
            *g = Some(msg);
        }
    }

    /// Typed views of one row: `(component ids, weights)`. Framing was verified in `open`.
    fn row(&self, row: usize) -> Result<(&[u32], &[f32])> {
        let b: &[u8] = &self.mmap;
        let off = self.row_offsets[row] as usize;
        let nnz = read_u32(b, off) as usize;
        let ids_start = off + 4;
        let w_start = ids_start + 4 * nnz;
        let ids = bytemuck::try_cast_slice(&b[ids_start..w_start])
            .map_err(|e| anyhow::anyhow!("row {row}: unaligned component ids: {e}"))?;
        let ws = bytemuck::try_cast_slice(&b[w_start..w_start + 4 * nnz])
            .map_err(|e| anyhow::anyhow!("row {row}: unaligned weights: {e}"))?;
        Ok((ids, ws))
    }
}

impl ForwardSource for SpladeDocs {
    fn num_docs(&self) -> u32 {
        self.pid_to_row.len() as u32
    }

    fn num_terms(&self) -> u32 {
        self.num_terms
    }

    fn visit_range(&self, range: Range<u32>, f: &mut dyn FnMut(u32, &[u32], &[f32])) {
        let end = range.end.min(self.num_docs());
        let (mut tbuf, mut wbuf): (Vec<u32>, Vec<f32>) = (Vec::new(), Vec::new());
        for pid in range.start..end {
            let row = self.pid_to_row[pid as usize] as usize;
            let (ids, ws) = match self.row(row) {
                Ok(x) => x,
                Err(e) => {
                    self.fail(format!("pid {pid}: {e:#}"));
                    continue;
                }
            };
            // Component ids: in range and strictly ascending.
            let ascending = ids.windows(2).all(|p| p[0] < p[1]);
            if !ascending || ids.last().is_some_and(|&t| t >= self.num_terms) {
                self.fail(format!(
                    "pid {pid} (row {row}): component ids not strictly ascending or >= {}",
                    self.num_terms
                ));
                continue;
            }
            if ws.iter().any(|w| !w.is_finite()) {
                self.fail(format!("pid {pid} (row {row}): non-finite weight"));
                continue;
            }
            if ws.iter().all(|&w| w > 0.0) {
                if !ids.is_empty() {
                    f(pid, ids, ws);
                }
            } else {
                tbuf.clear();
                wbuf.clear();
                for (&t, &w) in ids.iter().zip(ws) {
                    if w > 0.0 {
                        tbuf.push(t);
                        wbuf.push(w);
                    }
                }
                self.dropped_nonpositive
                    .fetch_add((ids.len() - tbuf.len()) as u64, Ordering::Relaxed);
                if !tbuf.is_empty() {
                    f(pid, &tbuf, &wbuf);
                }
            }
        }
    }
}

/// Loads `token_to_id_mapping.json` (`{"term": id}`); ids must be dense `0..len`.
pub fn read_splade_vocab(path: &Path) -> Result<Vocab> {
    let bytes = std::fs::read(path).with_context(|| format!("read {path:?}"))?;
    let map: BTreeMap<String, u32> =
        serde_json::from_slice(&bytes).with_context(|| format!("parse {path:?}"))?;
    let mut terms = vec![String::new(); map.len()];
    let mut seen = vec![false; map.len()];
    for (term, id) in map {
        let i = id as usize;
        ensure!(
            i < terms.len() && !seen[i],
            "token ids are not dense 0..{} (offending id {id})",
            terms.len()
        );
        seen[i] = true;
        terms[i] = term;
    }
    Ok(Vocab::new(terms))
}

/// Parsed Seismic file: per-vector `(component ids, weights)`.
pub type SeismicRows = Vec<(Vec<u32>, Vec<f32>)>;

/// Parses a whole (small) Seismic file image, validating framing and ascending ids.
pub fn parse_seismic(bytes: &[u8]) -> Result<SeismicRows> {
    ensure!(bytes.len() >= 4, "seismic file too short");
    let n = read_u32(bytes, 0) as usize;
    let mut pos = 4usize;
    let mut rows = Vec::with_capacity(n.min(1 << 24));
    for i in 0..n {
        ensure!(pos + 4 <= bytes.len(), "vector {i}: truncated");
        let nnz = read_u32(bytes, pos) as usize;
        let end = nnz
            .checked_mul(8)
            .and_then(|x| x.checked_add(pos + 4))
            .filter(|&e| e <= bytes.len())
            .with_context(|| format!("vector {i}: nnz={nnz} runs past end of file"))?;
        let ids: Vec<u32> = (0..nnz).map(|k| read_u32(bytes, pos + 4 + 4 * k)).collect();
        let ws: Vec<f32> = (0..nnz)
            .map(|k| f32::from_bits(read_u32(bytes, pos + 4 + 4 * nnz + 4 * k)))
            .collect();
        ensure!(
            ids.windows(2).all(|p| p[0] < p[1]),
            "vector {i}: component ids not strictly ascending"
        );
        rows.push((ids, ws));
        pos = end;
    }
    ensure!(pos == bytes.len(), "{} trailing bytes", bytes.len() - pos);
    Ok(rows)
}

/// Serializes rows in the Seismic format (fixture / test helper).
pub fn encode_seismic(rows: &[(Vec<u32>, Vec<f32>)]) -> Vec<u8> {
    let mut out = (rows.len() as u32).to_le_bytes().to_vec();
    for (ids, ws) in rows {
        assert_eq!(ids.len(), ws.len());
        out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        for t in ids {
            out.extend_from_slice(&t.to_le_bytes());
        }
        for w in ws {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

/// Reads `queries.bin` + `queries_ids.npy` (Dev Small; ids order matches
/// `queries.dev.small.tsv`). Non-positive weights are dropped; non-finite weights are an error.
pub fn read_seismic_queries(queries_bin: &Path, queries_ids_npy: &Path) -> Result<QuerySet> {
    let bytes = std::fs::read(queries_bin).with_context(|| format!("read {queries_bin:?}"))?;
    let rows = parse_seismic(&bytes).with_context(|| format!("parsing {queries_bin:?}"))?;
    let qids = npy::read_npy_unicode_1d(queries_ids_npy)?;
    ensure!(
        qids.len() == rows.len(),
        "{} query ids but {} query vectors",
        qids.len(),
        rows.len()
    );
    let mut qs = QuerySet::new();
    for (qid, (ids, ws)) in qids.into_iter().zip(rows) {
        ensure!(
            ws.iter().all(|w| w.is_finite()),
            "query {qid}: non-finite weight"
        );
        qs.push(qid, ids.into_iter().zip(ws));
    }
    Ok(qs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::tmp::TempDir;

    /// 4 docs stored in row order; `doc_ids[row] = pid`.
    fn fixture(
        dir: &TempDir,
        rows: &[(Vec<u32>, Vec<f32>)],
        pids: &[&str],
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let docs = dir.path().join("documents.bin");
        let ids = dir.path().join("doc_ids.npy");
        std::fs::write(&docs, encode_seismic(rows)).unwrap();
        std::fs::write(&ids, npy::encode_unicode_1d(pids, 7)).unwrap();
        (docs, ids)
    }

    fn collect(d: &SpladeDocs) -> Vec<(u32, Vec<u32>, Vec<f32>)> {
        let mut out = Vec::new();
        d.visit_range(0..d.num_docs(), &mut |pid, t, w| {
            out.push((pid, t.to_vec(), w.to_vec()))
        });
        out
    }

    #[test]
    fn permuted_rows_are_visited_in_pid_order() {
        let dir = TempDir::new("seis");
        let rows = vec![
            (vec![1, 5], vec![0.5, 1.5]),          // row 0 -> pid 2
            (vec![0], vec![2.0]),                  // row 1 -> pid 0
            (vec![2, 3, 9], vec![1.0, 0.0, -1.0]), // row 2 -> pid 3 (two non-positive)
            (vec![], vec![]),                      // row 3 -> pid 1 (empty)
        ];
        let (docs, ids) = fixture(&dir, &rows, &["2", "0", "3", "1"]);
        let d = SpladeDocs::open(&docs, &ids, 10).unwrap();
        assert_eq!(d.num_rows(), 4);
        let got = collect(&d);
        let pids: Vec<u32> = got.iter().map(|g| g.0).collect();
        assert_eq!(pids, [0, 2, 3]); // pid 1 is empty and skipped
        assert_eq!(got[0], (0, vec![0], vec![2.0]));
        assert_eq!(got[1], (2, vec![1, 5], vec![0.5, 1.5]));
        assert_eq!(got[2], (3, vec![2], vec![1.0]));
        assert_eq!(d.dropped_nonpositive(), 2);
        d.check_error().unwrap();
        // Sub-range.
        let mut seen = Vec::new();
        d.visit_range(2..4, &mut |pid, _, _| seen.push(pid));
        assert_eq!(seen, [2, 3]);
        // Out-of-range end is clamped.
        d.visit_range(3..100, &mut |pid, _, _| seen.push(pid));
        assert_eq!(seen, [2, 3, 3]);
        // And it composes with the inversion.
        // A fresh source through the full inversion: each dropped posting is seen once per pass,
        // so callers report `dropped_nonpositive() / INVERT_PASSES` (regression: was 2x).
        let d2 = SpladeDocs::open(&docs, &ids, 10).unwrap();
        let inv = index::invert(&d2);
        assert_eq!(inv.num_terms(), 10);
        assert_eq!(inv.list(2).0, &[3]);
        assert_eq!(d2.dropped_nonpositive() / index::INVERT_PASSES, 2);
    }

    #[test]
    fn rejects_truncated_trailing_and_bad_permutation() {
        let dir = TempDir::new("seis2");
        let rows = vec![(vec![1, 2], vec![1.0, 2.0]), (vec![0], vec![1.0])];
        let (docs, ids) = fixture(&dir, &rows, &["1", "0"]);
        let good = std::fs::read(&docs).unwrap();
        std::fs::write(&docs, &good[..good.len() - 3]).unwrap();
        assert!(SpladeDocs::open(&docs, &ids, 10).is_err());
        let mut longer = good.clone();
        longer.extend_from_slice(&[0, 0, 0, 0]);
        std::fs::write(&docs, &longer).unwrap();
        assert!(SpladeDocs::open(&docs, &ids, 10).is_err());
        std::fs::write(&docs, &good).unwrap();
        assert!(SpladeDocs::open(&docs, &ids, 10).is_ok());
        // Duplicate pid (not a permutation), out-of-range pid, wrong length.
        for bad in [&["1", "1"][..], &["0", "5"][..], &["0"][..]] {
            std::fs::write(&ids, npy::encode_unicode_1d(bad, 7)).unwrap();
            assert!(SpladeDocs::open(&docs, &ids, 10).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn non_ascending_ids_and_bad_weights_are_recorded() {
        let dir = TempDir::new("seis3");
        for rows in [
            vec![(vec![3, 2], vec![1.0, 1.0])], // not ascending
            vec![(vec![1, 1], vec![1.0, 1.0])], // duplicate
            vec![(vec![10], vec![1.0])],        // >= num_terms
            vec![(vec![1], vec![f32::NAN])],    // non-finite
        ] {
            let (docs, ids) = fixture(&dir, &rows, &["0"]);
            let d = SpladeDocs::open(&docs, &ids, 10).unwrap();
            assert!(collect(&d).is_empty());
            assert!(d.check_error().is_err());
        }
        // The query-side parser rejects non-ascending ids outright.
        assert!(parse_seismic(&encode_seismic(&[(vec![3, 2], vec![1.0, 1.0])])).is_err());
    }

    #[test]
    fn queries_roundtrip_and_vocab() {
        let dir = TempDir::new("seis4");
        let q = dir.path().join("queries.bin");
        let ids = dir.path().join("queries_ids.npy");
        std::fs::write(
            &q,
            encode_seismic(&[(vec![0, 4], vec![1.0, 0.5]), (vec![2], vec![0.0])]),
        )
        .unwrap();
        std::fs::write(&ids, npy::encode_unicode_1d(&["1048585", "2"], 7)).unwrap();
        let qs = read_seismic_queries(&q, &ids).unwrap();
        assert_eq!(qs.qids, ["1048585", "2"]);
        assert_eq!(qs.terms[0], vec![(0, 1.0), (4, 0.5)]);
        assert!(qs.terms[1].is_empty());
        std::fs::write(&ids, npy::encode_unicode_1d(&["1"], 7)).unwrap();
        assert!(read_seismic_queries(&q, &ids).is_err());

        let vj = dir.path().join("vocab.json");
        std::fs::write(&vj, r#"{"b": 1, "a": 0, "c": 2}"#).unwrap();
        assert_eq!(read_splade_vocab(&vj).unwrap().terms, ["a", "b", "c"]);
        std::fs::write(&vj, r#"{"b": 1, "a": 3}"#).unwrap();
        assert!(read_splade_vocab(&vj).is_err());
        std::fs::write(&vj, r#"{"b": 1, "a": 1}"#).unwrap();
        assert!(read_splade_vocab(&vj).is_err());
    }
}
