//! The `.rinv` raw-inverted-index file (all integers little-endian).
//!
//! ```text
//! [0..8)   magic  b"LSRINV01"
//! u64 num_docs, u64 num_terms, u64 num_postings
//! u64 offsets[num_terms + 1]
//! u32 docids[num_postings]
//! u32 zero pad            (only if num_postings is odd, so weights start 8-byte aligned)
//! f32 weights[num_postings]
//! ```
//!
//! Sidecars next to the file: `<path>.vocab` ([`common::Vocab`] text) and `<path>.meta.json`
//! ([`IndexMeta`]). Because the arrays are plain little-endian words, loading is a straight
//! `read_exact` into pre-sized vectors.

use crate::{InvertedIndex, stats::IndexMeta};
use anyhow::{Context, Result, bail, ensure};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 8] = b"LSRINV01";
const HEADER_BYTES: u64 = 8 + 3 * 8;

/// `<path><suffix>`, e.g. `sidecar("a/x.rinv", ".vocab") == "a/x.rinv.vocab"`.
pub fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

pub fn vocab_path(path: &Path) -> PathBuf {
    sidecar(path, ".vocab")
}

pub fn meta_path(path: &Path) -> PathBuf {
    sidecar(path, ".meta.json")
}

fn expected_len(num_terms: u64, num_postings: u64) -> u64 {
    HEADER_BYTES
        + 8 * (num_terms + 1)
        + 4 * num_postings
        + 4 * (num_postings % 2)
        + 4 * num_postings
}

/// Writes the index to `path` (parent directory is created).
pub fn save(idx: &InvertedIndex, path: &Path) -> Result<()> {
    if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    // Write to a temp file and rename at the end so an interrupted save never leaves a
    // truncated `.rinv` that a later "skip if exists" check would trust.
    let tmp = path.with_extension("rinv.tmp");
    let f = File::create(&tmp).with_context(|| format!("create {tmp:?}"))?;
    let mut w = BufWriter::with_capacity(8 << 20, f);
    let np = idx.docids.len() as u64;
    ensure!(
        idx.weights.len() as u64 == np && idx.offsets.last() == Some(&np),
        "inconsistent index"
    );
    w.write_all(MAGIC)?;
    w.write_all(&(idx.num_docs as u64).to_le_bytes())?;
    w.write_all(&(idx.num_terms() as u64).to_le_bytes())?;
    w.write_all(&np.to_le_bytes())?;
    w.write_all(bytemuck::cast_slice(&idx.offsets))?;
    w.write_all(bytemuck::cast_slice(&idx.docids))?;
    if np % 2 == 1 {
        w.write_all(&[0u8; 4])?;
    }
    w.write_all(bytemuck::cast_slice(&idx.weights))?;
    w.into_inner()?.sync_all()?;
    std::fs::rename(&tmp, path).with_context(|| format!("rename {tmp:?} -> {path:?}"))?;
    Ok(())
}

/// Loads and validates an index (exact file length, `offsets[V] == num_postings`).
/// Does not re-scan postings; call [`InvertedIndex::validate`] if you distrust the file.
pub fn load(path: &Path) -> Result<InvertedIndex> {
    let mut f = File::open(path).with_context(|| format!("open {path:?}"))?;
    let file_len = f.metadata()?.len();
    ensure!(file_len >= HEADER_BYTES, "{path:?}: too short for a .rinv");
    let mut hdr = [0u8; HEADER_BYTES as usize];
    f.read_exact(&mut hdr)?;
    if &hdr[..8] != MAGIC {
        bail!("{path:?}: bad magic (not a LSRINV01 file)");
    }
    let rd = |i: usize| u64::from_le_bytes(hdr[8 + 8 * i..16 + 8 * i].try_into().unwrap());
    let (nd, nt, np) = (rd(0), rd(1), rd(2));
    ensure!(
        nd <= u32::MAX as u64 && nt <= u32::MAX as u64,
        "{path:?}: absurd header"
    );
    // Guard against overflow in the length formula before trusting `np`.
    ensure!(np < (1u64 << 40), "{path:?}: absurd posting count {np}");
    let expect = expected_len(nt, np);
    ensure!(
        file_len == expect,
        "{path:?}: file length {file_len} != expected {expect}"
    );
    let mut offsets = vec![0u64; nt as usize + 1];
    f.read_exact(bytemuck::cast_slice_mut(&mut offsets))?;
    ensure!(
        offsets[nt as usize] == np && offsets[0] == 0,
        "{path:?}: offsets inconsistent with posting count"
    );
    ensure!(
        offsets.windows(2).all(|w| w[0] <= w[1]),
        "{path:?}: offsets not monotonic"
    );
    let mut docids = vec![0u32; np as usize];
    f.read_exact(bytemuck::cast_slice_mut(&mut docids))?;
    if np % 2 == 1 {
        let mut pad = [0u8; 4];
        f.read_exact(&mut pad)?;
    }
    let mut weights = vec![0f32; np as usize];
    f.read_exact(bytemuck::cast_slice_mut(&mut weights))?;
    Ok(InvertedIndex {
        num_docs: nd as u32,
        offsets,
        docids,
        weights,
    })
}

/// Writes `<path>.meta.json`.
pub fn save_meta(meta: &IndexMeta, path: &Path) -> Result<()> {
    let p = meta_path(path);
    std::fs::write(&p, serde_json::to_vec_pretty(meta)?).with_context(|| format!("write {p:?}"))
}

/// Reads `<path>.meta.json`.
pub fn load_meta(path: &Path) -> Result<IndexMeta> {
    let p = meta_path(path);
    let b = std::fs::read(&p).with_context(|| format!("read {p:?}"))?;
    serde_json::from_slice(&b).with_context(|| format!("parse {p:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::tmp::TempDir;

    fn toy(np_odd: bool) -> InvertedIndex {
        // 3 terms; term0: docs 0,2,5 ; term1: empty ; term2: docs 1 (+ 4 if even)
        let mut docids = vec![0, 2, 5, 1];
        let mut weights = vec![1.0, 2.5, 0.125, 7.0];
        if !np_odd {
            docids.push(4);
            weights.push(0.5);
        }
        let end = docids.len() as u64;
        InvertedIndex {
            num_docs: 6,
            offsets: vec![0, 3, 3, end],
            docids,
            weights,
        }
    }

    #[test]
    fn roundtrip_odd_and_even() {
        let dir = TempDir::new("rinv");
        for odd in [true, false] {
            let idx = toy(odd);
            idx.validate().unwrap();
            let p = dir.path().join(format!("t{odd}.rinv"));
            save(&idx, &p).unwrap();
            assert_eq!(
                std::fs::metadata(&p).unwrap().len(),
                expected_len(3, idx.num_postings())
            );
            let back = load(&p).unwrap();
            assert_eq!(back.num_docs, idx.num_docs);
            assert_eq!(back.offsets, idx.offsets);
            assert_eq!(back.docids, idx.docids);
            assert_eq!(back.weights, idx.weights);
        }
    }

    #[test]
    fn rejects_corruption() {
        let dir = TempDir::new("rinv2");
        let idx = toy(false);
        let p = dir.path().join("x.rinv");
        save(&idx, &p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        // truncated
        std::fs::write(&p, &bytes[..bytes.len() - 4]).unwrap();
        assert!(load(&p).is_err());
        // trailing garbage
        let mut longer = bytes.clone();
        longer.extend_from_slice(&[0; 8]);
        std::fs::write(&p, &longer).unwrap();
        assert!(load(&p).is_err());
        // bad magic
        let mut bad = bytes.clone();
        bad[0] = b'X';
        std::fs::write(&p, &bad).unwrap();
        assert!(load(&p).is_err());
    }

    #[test]
    fn sidecar_paths_and_meta_roundtrip() {
        let dir = TempDir::new("rinv3");
        let p = dir.path().join("a.f32.rinv");
        assert!(
            vocab_path(&p)
                .to_string_lossy()
                .ends_with("a.f32.rinv.vocab")
        );
        let mut m = IndexMeta {
            model: "toy".into(),
            ..Default::default()
        };
        m.params.insert("k1".into(), serde_json::json!(0.82));
        save_meta(&m, &p).unwrap();
        let back = load_meta(&p).unwrap();
        assert_eq!(back.model, "toy");
        assert_eq!(back.params["k1"], serde_json::json!(0.82));
    }
}
