//! Provenance records and the CSV / JSON writers.

use crate::stats::Bin;
use anyhow::{Context, Result, ensure};
use index::{IndexMeta, rinv};
use serde::Serialize;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Display;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// An input index and the metadata written when it was built.
#[derive(Clone, Debug, Serialize)]
pub struct IndexRef {
    pub index_path: String,
    /// Contents of `<index>.meta.json` (`null` if the sidecar is missing or unreadable).
    pub build_meta: Option<IndexMeta>,
}

impl IndexRef {
    /// Records `path` and loads its `.meta.json` sidecar (warns on stderr if unavailable).
    pub fn from_path(path: &Path) -> Self {
        let build_meta = match rinv::load_meta(path) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!("[profile] warning: no build metadata for {path:?}: {e:#}");
                None
            }
        };
        Self {
            index_path: path.display().to_string(),
            build_meta,
        }
    }
}

/// How an output file was produced. Embedded in every output JSON.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Provenance {
    /// The exact command line, program name included.
    pub cli_args: Vec<String>,
    /// Input indexes keyed by model name.
    pub indexes: BTreeMap<String, IndexRef>,
}

/// `<root>/<model>`; the model name must be a plain path component.
pub fn model_dir(root: &Path, model: &str) -> Result<PathBuf> {
    ensure!(
        !model.is_empty()
            && !model.starts_with('.')
            && model
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)),
        "model name {model:?} must consist of letters, digits, '-', '_' or '.'"
    );
    Ok(root.join(model))
}

/// Creates `path` (and its parent directories) for buffered writing.
pub fn create(path: &Path) -> Result<BufWriter<File>> {
    if let Some(d) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).with_context(|| format!("mkdir {d:?}"))?;
    }
    let f = File::create(path).with_context(|| format!("create {path:?}"))?;
    Ok(BufWriter::with_capacity(1 << 20, f))
}

/// Pretty JSON with object keys in sorted order.
pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let tree = serde_json::to_value(value)?;
    let mut w = create(path)?;
    serde_json::to_writer_pretty(&mut w, &tree)?;
    w.write_all(b"\n")?;
    w.flush().with_context(|| format!("write {path:?}"))
}

/// RFC 4180 quoting for a free-text CSV field.
pub fn csv_field(s: &str) -> Cow<'_, str> {
    if s.contains([',', '"', '\n', '\r']) || s.trim() != s {
        Cow::Owned(format!("\"{}\"", s.replace('"', "\"\"")))
    } else {
        Cow::Borrowed(s)
    }
}

/// A missing value is an empty CSV field.
pub fn opt<T: Display>(v: Option<T>) -> String {
    v.map_or_else(String::new, |x| x.to_string())
}

/// Writes `bin_lo,bin_hi,count,weight_sum`.
pub fn write_histogram(path: &Path, bins: &[Bin]) -> Result<()> {
    let mut w = create(path)?;
    writeln!(w, "bin_lo,bin_hi,count,weight_sum")?;
    for b in bins {
        writeln!(w, "{},{},{},{}", b.lo, b.hi, b.count, b.weight_sum)?;
    }
    w.flush().with_context(|| format!("write {path:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::tmp::TempDir;

    #[test]
    fn csv_quoting() {
        assert_eq!(csv_field("dog"), "dog");
        assert_eq!(csv_field("##ing"), "##ing");
        assert_eq!(csv_field(","), "\",\"");
        assert_eq!(csv_field("\""), "\"\"\"\"");
        assert_eq!(csv_field("[1,10)"), "\"[1,10)\"");
        assert_eq!(csv_field(" x"), "\" x\"");
        assert_eq!(opt(Some(1.5)), "1.5");
        assert_eq!(opt::<u32>(None), "");
    }

    #[test]
    fn model_dir_rejects_paths() {
        let root = Path::new("r");
        assert_eq!(
            model_dir(root, "splade-v3").unwrap(),
            root.join("splade-v3")
        );
        for bad in ["", "..", ".x", "a/b", "a b"] {
            assert!(model_dir(root, bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn json_keys_are_sorted() {
        #[derive(Serialize)]
        struct S {
            zeta: u32,
            alpha: f64,
        }
        let dir = TempDir::new("out");
        let p = dir.path().join("a/b.json");
        write_json(
            &p,
            &S {
                zeta: 1,
                alpha: 0.5,
            },
        )
        .unwrap();
        let s = std::fs::read_to_string(&p).unwrap();
        assert!(s.find("alpha").unwrap() < s.find("zeta").unwrap(), "{s}");
        assert!(s.ends_with('\n'));
    }
}
