//! Minimal NumPy `.npy` reader for **1-D, C-order, little-endian UTF-32 string arrays**.
//!
//! This is deliberately *not* a general `.npy` parser. The only accepted layout is
//!
//! ```text
//! \x93NUMPY <major> <minor> <header_len: u16 (v1) | u32 (v2, v3) LE> <header dict text>
//! {'descr': '<U{n}', 'fortran_order': False, 'shape': (N,), }   (space padded, ends in '\n')
//! N * n * 4 bytes: each element = n little-endian UTF-32 code units, NUL padded on the right
//! ```
//!
//! Everything else (object dtype `'|O'`, which would require unpickling; Fortran order;
//! multi-dimensional shapes; other dtypes; byte-order marks other than `<`) is rejected with an
//! error. We never unpickle anything.

use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

const MAGIC: &[u8] = b"\x93NUMPY";

/// A validated, in-memory `<U{n}` 1-D array.
pub struct NpyUnicode {
    data: Vec<u8>,
    /// Offset of the first element.
    start: usize,
    /// Code units per element.
    width: usize,
    len: usize,
}

/// Returns the text following `key` (e.g. `'descr':`) in the header, with leading spaces removed.
fn after_key<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let i = header
        .find(key)
        .with_context(|| format!("npy header lacks {key}: {header:?}"))?;
    Ok(header[i + key.len()..].trim_start())
}

impl NpyUnicode {
    /// Parses and validates an in-memory `.npy` image.
    pub fn parse(data: Vec<u8>) -> Result<Self> {
        ensure!(
            data.len() >= 10 && &data[..6] == MAGIC,
            "not an .npy file (bad magic)"
        );
        let major = data[6];
        let (hlen, hstart) = match major {
            1 => (u16::from_le_bytes([data[8], data[9]]) as usize, 10usize),
            2 | 3 => {
                ensure!(data.len() >= 12, "truncated npy header");
                (
                    u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize,
                    12usize,
                )
            }
            v => bail!("unsupported npy version {v}"),
        };
        let start = hstart
            .checked_add(hlen)
            .filter(|&e| e <= data.len())
            .context("npy header length exceeds file")?;
        let header = std::str::from_utf8(&data[hstart..start]).context("npy header not UTF-8")?;

        // descr: must be exactly '<U{n}' (quotes may be ' or ").
        let d = after_key(header, "'descr':")?;
        let quote = d.chars().next().filter(|c| *c == '\'' || *c == '"');
        let Some(q) = quote else {
            bail!("npy descr is not a plain string: {header:?}");
        };
        let d = &d[1..];
        let end = d.find(q).context("unterminated npy descr")?;
        let descr = &d[..end];
        let Some(n) = descr.strip_prefix("<U") else {
            bail!(
                "unsupported npy dtype {descr:?} (only '<U{{n}}' is accepted; \
                 object/pickled arrays are refused)"
            );
        };
        let width: usize = n.parse().with_context(|| format!("bad dtype {descr:?}"))?;
        ensure!(
            width > 0 && width <= 1 << 20,
            "unreasonable string width {width}"
        );

        // fortran_order: must be False.
        let f = after_key(header, "'fortran_order':")?;
        ensure!(
            f.starts_with("False"),
            "fortran_order must be False: {header:?}"
        );

        // shape: must be a 1-tuple "(N,)" (a bare "(N)" is also tolerated).
        let s = after_key(header, "'shape':")?;
        let s = s.strip_prefix('(').context("shape is not a tuple")?;
        let close = s.find(')').context("unterminated shape tuple")?;
        let inner = s[..close].trim();
        let inner = inner.strip_suffix(',').unwrap_or(inner).trim();
        ensure!(
            !inner.is_empty() && !inner.contains(','),
            "only 1-D arrays are supported (shape=({}))",
            s[..close].trim()
        );
        let len: usize = inner
            .parse()
            .with_context(|| format!("bad shape {inner:?}"))?;

        let expect = len
            .checked_mul(width)
            .and_then(|x| x.checked_mul(4))
            .and_then(|x| x.checked_add(start))
            .context("npy size overflow")?;
        ensure!(
            data.len() == expect,
            "npy data length {} != expected {expect} (len={len}, width={width})",
            data.len()
        );
        Ok(Self {
            data,
            start,
            width,
            len,
        })
    }

    /// Reads and validates a file.
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("read {path:?}"))?;
        Self::parse(data).with_context(|| format!("parsing {path:?}"))
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Code units per element (the `n` of `<U{n}`).
    pub fn width(&self) -> usize {
        self.width
    }

    fn units(&self, i: usize) -> impl Iterator<Item = u32> + '_ {
        let s = self.start + i * self.width * 4;
        let (units, _) = self.data[s..s + self.width * 4].as_chunks::<4>();
        units
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .take_while(|&u| u != 0)
    }

    /// Element `i` as a `String` (trailing NUL padding removed).
    pub fn get(&self, i: usize) -> Result<String> {
        self.units(i)
            .map(|u| char::from_u32(u).with_context(|| format!("invalid code point {u:#x}")))
            .collect()
    }

    /// Element `i` parsed as a decimal `u32` (digits only; no allocation).
    pub fn get_u32(&self, i: usize) -> Result<u32> {
        let mut v: u64 = 0;
        let mut any = false;
        for u in self.units(i) {
            ensure!(
                (b'0' as u32..=b'9' as u32).contains(&u),
                "element {i} is not a decimal integer"
            );
            v = v * 10 + (u - b'0' as u32) as u64;
            ensure!(v <= u32::MAX as u64, "element {i} overflows u32");
            any = true;
        }
        ensure!(any, "element {i} is empty");
        Ok(v as u32)
    }
}

/// Reads a `<U{n}` 1-D array as strings.
pub fn read_npy_unicode_1d(path: &Path) -> Result<Vec<String>> {
    let a = NpyUnicode::open(path)?;
    (0..a.len())
        .map(|i| a.get(i).with_context(|| format!("{path:?}")))
        .collect()
}

/// Reads a `<U{n}` 1-D array whose elements are decimal integers, as `u32`s.
pub fn read_npy_u32_ids(path: &Path) -> Result<Vec<u32>> {
    let a = NpyUnicode::open(path)?;
    (0..a.len())
        .map(|i| a.get_u32(i).with_context(|| format!("{path:?}")))
        .collect()
}

/// Builds the bytes of a v1.0 `<U{width}` 1-D `.npy` file (fixture / test helper).
///
/// Panics if an element has more than `width` characters.
pub fn encode_unicode_1d(items: &[&str], width: usize) -> Vec<u8> {
    let mut header = format!(
        "{{'descr': '<U{width}', 'fortran_order': False, 'shape': ({},), }}",
        items.len()
    );
    // Pad with spaces so that (10 + header + '\n') is a multiple of 64.
    while !(10 + header.len() + 1).is_multiple_of(64) {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for s in items {
        let chars: Vec<char> = s.chars().collect();
        assert!(chars.len() <= width, "{s:?} longer than width {width}");
        for i in 0..width {
            let u = chars.get(i).map_or(0u32, |&c| c as u32);
            out.extend_from_slice(&u.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tmp::TempDir;

    #[test]
    fn roundtrip_u7() {
        let bytes = encode_unicode_1d(&["5157705", "0", "42", "8841822"], 7);
        let a = NpyUnicode::parse(bytes.clone()).unwrap();
        assert_eq!((a.len(), a.width()), (4, 7));
        assert_eq!(a.get(0).unwrap(), "5157705");
        assert_eq!(a.get(1).unwrap(), "0");
        assert_eq!(a.get_u32(3).unwrap(), 8841822);

        let dir = TempDir::new("npy");
        let p = dir.path().join("ids.npy");
        std::fs::write(&p, &bytes).unwrap();
        assert_eq!(
            read_npy_unicode_1d(&p).unwrap(),
            ["5157705", "0", "42", "8841822"]
        );
        assert_eq!(read_npy_u32_ids(&p).unwrap(), [5157705, 0, 42, 8841822]);
    }

    #[test]
    fn unicode_elements_and_empty_array() {
        let bytes = encode_unicode_1d(&["héllo", "日本"], 5);
        let a = NpyUnicode::parse(bytes).unwrap();
        assert_eq!(a.get(0).unwrap(), "héllo");
        assert_eq!(a.get(1).unwrap(), "日本");
        assert!(a.get_u32(1).is_err());
        let e = NpyUnicode::parse(encode_unicode_1d(&[], 3)).unwrap();
        assert!(e.is_empty());
    }

    fn with_header(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut h = header.to_string();
        while !(10 + h.len() + 1).is_multiple_of(64) {
            h.push(' ');
        }
        h.push('\n');
        let mut v = MAGIC.to_vec();
        v.extend_from_slice(&[1, 0]);
        v.extend_from_slice(&(h.len() as u16).to_le_bytes());
        v.extend_from_slice(h.as_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn rejects_object_fortran_2d_and_others() {
        let obj = with_header(
            "{'descr': '|O', 'fortran_order': False, 'shape': (1,), }",
            &[0; 8],
        );
        assert!(NpyUnicode::parse(obj).is_err());
        let fortran = with_header(
            "{'descr': '<U1', 'fortran_order': True, 'shape': (1,), }",
            &[0; 4],
        );
        assert!(NpyUnicode::parse(fortran).is_err());
        let two_d = with_header(
            "{'descr': '<U1', 'fortran_order': False, 'shape': (2, 2), }",
            &[0; 16],
        );
        assert!(NpyUnicode::parse(two_d).is_err());
        let be = with_header(
            "{'descr': '>U1', 'fortran_order': False, 'shape': (1,), }",
            &[0; 4],
        );
        assert!(NpyUnicode::parse(be).is_err());
        let int = with_header(
            "{'descr': '<i8', 'fortran_order': False, 'shape': (1,), }",
            &[0; 8],
        );
        assert!(NpyUnicode::parse(int).is_err());
        // Truncated payload.
        let trunc = with_header(
            "{'descr': '<U2', 'fortran_order': False, 'shape': (3,), }",
            &[0; 8],
        );
        assert!(NpyUnicode::parse(trunc).is_err());
        assert!(NpyUnicode::parse(b"not numpy at all".to_vec()).is_err());
    }

    #[test]
    fn get_u32_validates() {
        let a = NpyUnicode::parse(encode_unicode_1d(
            &["4294967295", "4294967296", "", "1a"],
            10,
        ))
        .unwrap();
        assert_eq!(a.get_u32(0).unwrap(), u32::MAX);
        assert!(a.get_u32(1).is_err());
        assert!(a.get_u32(2).is_err());
        assert!(a.get_u32(3).is_err());
    }
}
