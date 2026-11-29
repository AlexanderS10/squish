//! Term vocabulary: dense `TermId -> String`, saved as UTF-8 text, one term per line.

use crate::TermId;
use anyhow::{Context, Result, bail};
use rustc_hash::FxHashMap;
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vocab {
    /// `terms[id]` is the term string.
    pub terms: Vec<String>,
}

impl Vocab {
    pub fn new(terms: Vec<String>) -> Self {
        Self { terms }
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn term(&self, id: TermId) -> Option<&str> {
        self.terms.get(id as usize).map(String::as_str)
    }

    /// Term string -> id lookup table (borrowing from `self`).
    pub fn lookup_map(&self) -> FxHashMap<&str, TermId> {
        let mut m = FxHashMap::with_capacity_and_hasher(self.terms.len(), Default::default());
        for (i, t) in self.terms.iter().enumerate() {
            m.insert(t.as_str(), i as TermId);
        }
        m
    }

    /// Writes one term per line in id order. Refuses terms containing `\n` or `\t`.
    pub fn save(&self, path: &Path) -> Result<()> {
        for (i, t) in self.terms.iter().enumerate() {
            if t.contains(['\n', '\t']) {
                bail!("vocab term #{i} ({t:?}) contains a newline or tab; cannot serialize");
            }
        }
        let f = std::fs::File::create(path).with_context(|| format!("create {path:?}"))?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        for t in &self.terms {
            w.write_all(t.as_bytes())?;
            w.write_all(b"\n")?;
        }
        w.flush()?;
        Ok(())
    }

    /// Inverse of [`Vocab::save`] (does not strip `\r`, so it round-trips exactly).
    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("read {path:?}"))?;
        if s.is_empty() {
            return Ok(Self::default());
        }
        let Some(body) = s.strip_suffix('\n') else {
            bail!("{path:?}: vocab file must end with a newline");
        };
        Ok(Self {
            terms: body.split('\n').map(str::to_owned).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tmp::TempDir;

    #[test]
    fn roundtrip_and_lookup() {
        let dir = TempDir::new("vocab");
        let p = dir.path().join("v.vocab");
        let v = Vocab::new(vec!["a".into(), "bé".into(), "".into(), "x y".into()]);
        v.save(&p).unwrap();
        let w = Vocab::load(&p).unwrap();
        assert_eq!(v, w);
        let m = w.lookup_map();
        assert_eq!(m["bé"], 1);
        assert_eq!(m["x y"], 3);
        assert_eq!(w.term(0), Some("a"));
        assert_eq!(w.term(9), None);
    }

    #[test]
    fn empty_and_refusals() {
        let dir = TempDir::new("vocab2");
        let p = dir.path().join("v.vocab");
        Vocab::default().save(&p).unwrap();
        assert!(Vocab::load(&p).unwrap().is_empty());
        assert!(Vocab::new(vec!["a\tb".into()]).save(&p).is_err());
        assert!(Vocab::new(vec!["a\nb".into()]).save(&p).is_err());
    }
}
