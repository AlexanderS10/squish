//! I/O helpers: transparent gzip and CRLF-safe line iteration.
//!
//! TREC DL query files use CRLF line endings, so every line reader here strips a trailing `\r`.

use anyhow::{Context, Result, anyhow};
use flate2::bufread::MultiGzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

const BUF: usize = 1 << 20;

/// Opens `path` for buffered reading, gunzipping (multi-member) if the name ends in `.gz`.
pub fn open_maybe_gz(path: &Path) -> Result<Box<dyn BufRead>> {
    let f = File::open(path).with_context(|| format!("open {path:?}"))?;
    if path.extension().is_some_and(|e| e == "gz") {
        let raw = BufReader::with_capacity(BUF, f);
        Ok(Box::new(BufReader::with_capacity(
            BUF,
            MultiGzDecoder::new(raw),
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(BUF, f)))
    }
}

/// Calls `f` for every line (without `\n` / `\r\n`). Lines must be valid UTF-8.
pub fn for_each_line(mut r: impl BufRead, mut f: impl FnMut(&str) -> Result<()>) -> Result<()> {
    let mut buf = Vec::new();
    let mut n = 0usize;
    loop {
        buf.clear();
        if r.read_until(b'\n', &mut buf)? == 0 {
            return Ok(());
        }
        n += 1;
        let line = strip_eol(&buf);
        let s = std::str::from_utf8(line).map_err(|e| anyhow!("line {n}: invalid UTF-8: {e}"))?;
        f(s).with_context(|| format!("line {n}"))?;
    }
}

/// Removes a trailing `\n` and then a trailing `\r`.
pub fn strip_eol(mut b: &[u8]) -> &[u8] {
    if let [rest @ .., b'\n'] = b {
        b = rest;
    }
    if let [rest @ .., b'\r'] = b {
        b = rest;
    }
    b
}

/// Reads `qid \t text` style files (optionally gzipped): returns `(first_field, rest)` pairs,
/// skipping blank lines. CRLF-safe.
pub fn read_tsv2(path: &Path) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for_each_line(open_maybe_gz(path)?, |line| {
        if line.is_empty() {
            return Ok(());
        }
        let (a, b) = line
            .split_once('\t')
            .ok_or_else(|| anyhow!("expected a TAB in {line:?}"))?;
        out.push((a.to_owned(), b.to_owned()));
        Ok(())
    })
    .with_context(|| format!("reading {path:?}"))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tmp::TempDir;
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write;

    #[test]
    fn crlf_and_lf_are_stripped() {
        let mut got = Vec::new();
        for_each_line(&b"a\tb\r\nc\td\ne\tf"[..], |l| {
            got.push(l.to_owned());
            Ok(())
        })
        .unwrap();
        assert_eq!(got, ["a\tb", "c\td", "e\tf"]);
    }

    #[test]
    fn tsv2_reads_plain_and_gz() {
        let dir = TempDir::new("io");
        let plain = dir.path().join("q.tsv");
        std::fs::write(&plain, "1\twhat is x\r\n\r\n2\t Foo bar\r\n").unwrap();
        let expect = vec![
            ("1".to_string(), "what is x".to_string()),
            ("2".to_string(), " Foo bar".to_string()),
        ];
        assert_eq!(read_tsv2(&plain).unwrap(), expect);

        let gz = dir.path().join("q.tsv.gz");
        let mut e = GzEncoder::new(File::create(&gz).unwrap(), Compression::fast());
        e.write_all(b"1\twhat is x\r\n\r\n2\t Foo bar\r\n").unwrap();
        e.finish().unwrap();
        assert_eq!(read_tsv2(&gz).unwrap(), expect);
    }

    #[test]
    fn rejects_invalid_utf8_and_missing_tab() {
        assert!(for_each_line(&b"\xff\xfe\n"[..], |_| Ok(())).is_err());
        let dir = TempDir::new("io2");
        let p = dir.path().join("bad.tsv");
        std::fs::write(&p, "no tab here\n").unwrap();
        assert!(read_tsv2(&p).is_err());
    }
}
