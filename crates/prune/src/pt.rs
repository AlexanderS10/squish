//! Sparse query frequencies and optional query-weight sums.

use anyhow::{Context, Result, bail, ensure};
use common::{QuerySet, TermId, queryset::normalize_terms};
use rustc_hash::{FxHashMap, FxHashSet};
use std::io::{BufRead, Write};

const HEADER_KEYS: [&str; 8] = [
    "format_version",
    "model",
    "N",
    "qids_sha256",
    "payload_sha256",
    "payload_qids_sha256",
    "ptset_meta_sha256",
    "vocab_sha256",
];

/// Provenance strings. Callers supply and verify the hashes against their input artifacts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtHeader {
    pub format_version: String,
    pub model: String,
    pub n: String,
    pub qids_sha256: String,
    pub payload_sha256: String,
    pub payload_qids_sha256: String,
    pub ptset_meta_sha256: String,
    pub vocab_sha256: String,
}

impl PtHeader {
    fn values(&self) -> [&str; 8] {
        [
            &self.format_version,
            &self.model,
            &self.n,
            &self.qids_sha256,
            &self.payload_sha256,
            &self.payload_qids_sha256,
            &self.ptset_meta_sha256,
            &self.vocab_sha256,
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PtCounts {
    /// Query count, including queries with no supported terms.
    pub n: u64,
    /// Positive query frequencies sorted by strictly increasing term id.
    pub counts: Vec<(TermId, u32)>,
    /// Positive f64 sums over normalized query weights, aligned with `counts`.
    pub qsum: Option<Vec<(TermId, f64)>>,
}

impl PtCounts {
    pub fn from_queryset(qs: &QuerySet, num_terms: u32, with_qsum: bool) -> Result<Self> {
        ensure!(
            qs.qids.len() == qs.terms.len(),
            "query roster/term count mismatch"
        );
        let mut qids = FxHashSet::default();
        let mut table = FxHashMap::<TermId, (u32, f64)>::default();
        for (qid, terms) in qs.qids.iter().zip(&qs.terms) {
            ensure!(qids.insert(qid), "duplicate query id {qid}");
            for &(t, w) in terms {
                ensure!(t < num_terms, "query {qid}: term id {t} outside vocabulary");
                ensure!(
                    w.is_finite() && w > 0.0,
                    "query {qid}: invalid weight for term {t}"
                );
            }
            // QuerySet::push already normalizes. Handle direct construction of its public fields
            // with the same semantics, so duplicates still count once per query.
            let normalized;
            let terms = if terms.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
                normalized = normalize_terms(terms.clone());
                &normalized
            } else {
                terms
            };
            for &(t, w) in terms {
                ensure!(
                    w.is_finite(),
                    "query {qid}: normalized weight overflow for term {t}"
                );
                let (count, sum) = table.entry(t).or_default();
                *count = count
                    .checked_add(1)
                    .context("term query count exceeds u32")?;
                if with_qsum {
                    *sum += f64::from(w);
                }
            }
        }

        let mut entries: Vec<_> = table.into_iter().collect();
        entries.sort_unstable_by_key(|&(t, _)| t);
        let out = Self {
            n: qs.len() as u64,
            counts: entries.iter().map(|&(t, (count, _))| (t, count)).collect(),
            qsum: with_qsum.then(|| entries.into_iter().map(|(t, (_, sum))| (t, sum)).collect()),
        };
        out.validate(num_terms)?;
        Ok(out)
    }

    pub fn n_t(&self, term: TermId) -> u32 {
        self.counts
            .binary_search_by_key(&term, |&(t, _)| t)
            .map_or(0, |i| self.counts[i].1)
    }

    pub fn validate(&self, num_terms: u32) -> Result<()> {
        if let Some(sums) = &self.qsum {
            ensure!(sums.len() == self.counts.len(), "qsum/count row mismatch");
        }
        let mut prev = None;
        for (i, &(t, count)) in self.counts.iter().enumerate() {
            ensure!(
                prev.is_none_or(|p| p < t),
                "term ids must be strictly increasing"
            );
            ensure!(t < num_terms, "term id {t} outside vocabulary");
            ensure!(
                count > 0 && u64::from(count) <= self.n,
                "term {t}: n_t outside 1..=N"
            );
            if let Some(sums) = &self.qsum {
                let (sum_term, sum) = sums[i];
                ensure!(t == sum_term, "term {t}: qsum term id mismatch");
                ensure!(sum.is_finite() && sum > 0.0, "term {t}: invalid qsum");
            }
            prev = Some(t);
        }
        Ok(())
    }

    /// Writes a header and sorted records. Query-weight sums use 16 hexadecimal digits.
    pub fn write_tsv(
        &self,
        mut writer: impl Write,
        header: &PtHeader,
        num_terms: u32,
    ) -> Result<()> {
        self.validate(num_terms)?;
        ensure!(
            header.n.parse::<u64>()? == self.n,
            "header N/count mismatch"
        );
        for (key, value) in HEADER_KEYS.into_iter().zip(header.values()) {
            ensure!(
                !value.is_empty() && !value.contains(['\r', '\n', '\t']),
                "invalid header {key}"
            );
        }
        for (key, value) in HEADER_KEYS.into_iter().zip(header.values()) {
            writeln!(writer, "# {key}={value}")?;
        }
        for (i, &(t, count)) in self.counts.iter().enumerate() {
            if let Some(sums) = &self.qsum {
                writeln!(writer, "{t}\t{count}\t{:016x}", sums[i].1.to_bits())?;
            } else {
                writeln!(writer, "{t}\t{count}")?;
            }
        }
        Ok(())
    }

    /// Reads the header and records. In a rowless file there is no qsum column to detect.
    pub fn read_tsv(reader: impl BufRead, num_terms: u32) -> Result<(PtHeader, Self)> {
        let mut lines = reader.lines().peekable();
        let mut fields: [Option<String>; HEADER_KEYS.len()] = Default::default();
        loop {
            match lines.peek() {
                Some(Ok(s)) if s.starts_with('#') => {}
                // Surface read errors instead of reporting a missing header (review F4).
                Some(Err(_)) => return Err(lines.next().unwrap().unwrap_err().into()),
                _ => break,
            }
            let line = lines.next().unwrap()?;
            let (key, value) = line
                .strip_prefix("# ")
                .and_then(|s| s.split_once('='))
                .context("expected '# key=value' header")?;
            let i = HEADER_KEYS
                .iter()
                .position(|&k| k == key)
                .with_context(|| format!("unknown pt header key {key}"))?;
            ensure!(
                !value.is_empty() && !value.contains(['\r', '\t']),
                "invalid header {key}"
            );
            ensure!(fields[i].is_none(), "duplicate pt header key {key}");
            fields[i] = Some(value.to_owned());
        }
        for (key, value) in HEADER_KEYS.into_iter().zip(&fields) {
            ensure!(value.is_some(), "missing pt header key {key}");
        }
        let [
            format_version,
            model,
            n,
            qids_sha256,
            payload_sha256,
            payload_qids_sha256,
            ptset_meta_sha256,
            vocab_sha256,
        ] = fields.map(Option::unwrap);
        let header = PtHeader {
            format_version,
            model,
            n,
            qids_sha256,
            payload_sha256,
            payload_qids_sha256,
            ptset_meta_sha256,
            vocab_sha256,
        };
        let mut out = Self {
            n: header.n.parse().context("invalid header N")?,
            counts: Vec::new(),
            qsum: None,
        };
        for (i, line) in lines.enumerate() {
            let line = line?;
            let mut cols = line.split('\t');
            let term_text = cols.next().unwrap();
            ensure!(
                is_canonical_decimal(term_text),
                "row {}: invalid term id",
                i + 1
            );
            let term = term_text
                .parse()
                .with_context(|| format!("row {}: invalid term id", i + 1))?;
            let count_text = cols.next().context("missing n_t column")?;
            ensure!(
                is_canonical_decimal(count_text),
                "row {}: invalid n_t",
                i + 1
            );
            let count = count_text.parse().context("invalid n_t")?;
            match cols.next() {
                Some(bits) if out.qsum.is_some() || out.counts.is_empty() => {
                    ensure!(
                        bits.len() == 16
                            && bits
                                .bytes()
                                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                            && cols.next().is_none(),
                        "expected one 16-digit qsum column"
                    );
                    let bits = u64::from_str_radix(bits, 16).context("invalid qsum hex bits")?;
                    out.qsum
                        .get_or_insert_with(Vec::new)
                        .push((term, f64::from_bits(bits)));
                }
                None if out.qsum.is_none() => {}
                _ => bail!("inconsistent qsum column"),
            }
            out.counts.push((term, count));
        }
        out.validate(num_terms)?;
        Ok((header, out))
    }
}

/// Plain ASCII digits without sign or redundant leading zeros.
fn is_canonical_decimal(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0'))
}
