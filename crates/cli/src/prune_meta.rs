//! The `prune` record stored in a Phase 4 artifact's `meta.json` (spec §3), shared by
//! `lsr prune build` (writer) and `lsr prune verify` (reader). Pure data: no selection logic.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The full removal key `(π, h, t, d)` of a posting. `π` and `h` are stored as 16-digit
/// lowercase hex of their bits so JSON never rounds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRecord {
    pub pi_bits: Hex64,
    pub h: Hex64,
    pub t: u32,
    pub d: u32,
}

impl KeyRecord {
    pub fn pi(&self) -> f64 {
        f64::from_bits(self.pi_bits.0)
    }
}

/// A `u64` serialized as exactly 16 lowercase hex digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hex64(pub u64);

impl Serialize for Hex64 {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&format!("{:016x}", self.0))
    }
}

impl<'de> Deserialize<'de> for Hex64 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        parse_hex64(&s).map(Hex64).map_err(serde::de::Error::custom)
    }
}

pub fn parse_hex64(s: &str) -> Result<u64> {
    ensure!(
        s.len() == 16
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "expected 16 lowercase hex digits, got {s:?}"
    );
    Ok(u64::from_str_radix(s, 16)?)
}

/// A `u128` serialized as a decimal string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dec128(pub u128);

impl Serialize for Dec128 {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.0.to_string())
    }
}

impl<'de> Deserialize<'de> for Dec128 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        ensure_digits(&s)
            .and_then(|()| Ok(s.parse::<u128>()?))
            .map(Dec128)
            .map_err(serde::de::Error::custom)
    }
}

fn ensure_digits(s: &str) -> Result<()> {
    ensure!(
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0')),
        "expected a canonical decimal integer, got {s:?}"
    );
    Ok(())
}

/// How the removal prefix length was fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum BudgetRecord {
    /// Remove exactly `P - floor(P·ρ/100)` postings.
    Count,
    /// Remove the shortest prefix whose retained cost `Σ (n_t+1)|I_t|` is `<= target`.
    Cost { target_retained_cost: Dec128 },
}

/// Everything `verify` needs to re-derive the keep set independently.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PruneRecord {
    pub artifact_id: String,
    /// `pq` (prune raw, refit), `pf` (prune raw, frozen unpruned fit), `qp` (prune on
    /// reconstructed values of the unpruned fit, frozen fit).
    pub pipeline: String,
    /// `am1`, `a0`, `a0p5`, `a1`, `df`, `qw`, or `a0c` (`a0` priorities with a cost budget).
    pub arm: String,
    pub rho: u8,
    pub seed: u64,
    pub config: String,
    /// sha256 of the resolved quantization config (`config_digest`), so two configs that share
    /// an id never compare equal.
    pub config_sha256: String,
    pub block: u16,
    /// Original posting count `P`.
    pub total_postings: u64,
    /// Retained postings.
    pub retained: u64,
    pub budget: BudgetRecord,
    /// Key of the last removed posting; `None` when nothing was removed.
    pub k_star: Option<KeyRecord>,
    /// `Σ_t (n_t + 1)·|I_t|` of the retained index.
    pub retained_cost: Dec128,
    /// `TermCodebooks::fingerprint` of the codebooks in the file.
    pub fit_fingerprint: u64,
    pub pt_counts_sha256: String,
    pub ptset_meta_sha256: String,
    pub vocab_sha256: String,
    pub rinv_sha256_prefix: String,
    /// `a0c` only: the verified `pq-a1` artifact whose retained cost is the target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_match: Option<CostMatchRecord>,
}

/// Binds an `a0c` artifact to the exact `pq-a1` artifact it was cost-matched to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostMatchRecord {
    pub artifact_id: String,
    pub lsx_sha256: String,
    pub meta_sha256: String,
    pub retained_cost: Dec128,
}

pub const PIPELINES: [&str; 3] = ["pq", "pf", "qp"];
pub const ARMS: [&str; 7] = ["am1", "a0", "a0p5", "a1", "df", "qw", "a0c"];

impl PruneRecord {
    /// Structural checks that do not need any input file.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            PIPELINES.contains(&self.pipeline.as_str()),
            "bad pipeline {:?}",
            self.pipeline
        );
        ensure!(ARMS.contains(&self.arm.as_str()), "bad arm {:?}", self.arm);
        ensure!(
            (1..=100).contains(&self.rho),
            "rho {} outside 1..=100",
            self.rho
        );
        ensure!(self.retained <= self.total_postings, "retained > P");
        ensure!(
            self.retained >= 1,
            "a pruned index must keep at least one posting"
        );
        ensure!(
            self.config_sha256.len() == 64
                && self
                    .config_sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "config_sha256 is not a lowercase sha256"
        );
        ensure!(
            (self.retained == self.total_postings) == self.k_star.is_none(),
            "k_star must be present exactly when postings were removed"
        );
        match (self.arm.as_str(), self.budget) {
            (
                "a0c",
                BudgetRecord::Cost {
                    target_retained_cost,
                },
            ) => {
                ensure!(self.pipeline == "pq", "a0c is a pq arm");
                ensure!(self.rho < 100, "a0c needs rho < 100");
                let m = self
                    .cost_match
                    .as_ref()
                    .context("a0c without a cost-match record")?;
                ensure!(
                    m.retained_cost == target_retained_cost
                        && m.artifact_id
                            == artifact_id("pq", "a1", self.rho, &self.config, self.block),
                    "a0c cost-match record does not name pq-a1 at the same rho and target"
                );
            }
            ("a0c", BudgetRecord::Count) => bail!("a0c needs a cost budget"),
            (_, BudgetRecord::Cost { .. }) => bail!("only a0c uses a cost budget"),
            (_, BudgetRecord::Count) => {
                ensure!(
                    self.retained == retained_for(self.total_postings, self.rho),
                    "retained {} != floor(P·{}/100)",
                    self.retained,
                    self.rho
                );
                ensure!(
                    self.cost_match.is_none(),
                    "only a0c has a cost-match record"
                );
            }
        }
        if let Some(k) = self.k_star {
            let pi = k.pi();
            ensure!(
                pi.is_finite() && pi >= 0.0,
                "k_star π is not a finite non-negative f64"
            );
        }
        let expected_id = artifact_id(
            &self.pipeline,
            &self.arm,
            self.rho,
            &self.config,
            self.block,
        );
        ensure!(
            self.artifact_id == expected_id,
            "artifact id {:?} != {expected_id:?}",
            self.artifact_id
        );
        Ok(())
    }

    /// Reads the `prune` object of an artifact's `meta.json`.
    pub fn read_from_meta(meta_path: &Path) -> Result<Self> {
        let bytes = std::fs::read(meta_path).with_context(|| format!("read {meta_path:?}"))?;
        Self::from_meta_bytes(&bytes).with_context(|| format!("{meta_path:?}"))
    }

    /// Parses and validates the `prune` object of `meta.json` bytes.
    pub fn from_meta_bytes(bytes: &[u8]) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_slice(bytes).context("parse meta.json")?;
        let record: PruneRecord = serde_json::from_value(
            value
                .get("prune")
                .cloned()
                .context("meta.json has no `prune` record")?,
        )
        .context("parse the prune record")?;
        record.validate()?;
        Ok(record)
    }
}

/// `floor(P·ρ/100)` in `u128`.
pub fn retained_for(total: u64, rho: u8) -> u64 {
    (u128::from(total) * u128::from(rho) / 100) as u64
}

/// `prune-<pipeline>-<arm>-r<ρ:03>.<config>.B<block>.fx`
pub fn artifact_id(pipeline: &str, arm: &str, rho: u8, config: &str, block: u16) -> String {
    format!("prune-{pipeline}-{arm}-r{rho:03}.{config}.B{block}.fx")
}

// ------------------------------------------------------------------ train-pt manifest

/// sha256 of the canonical JSON of a resolved quantization config.
pub fn config_digest(config: &quantize::QuantConfig) -> Result<String> {
    Ok(crate::sha256::sha256_hex(&serde_json::to_vec(config)?))
}

/// The exclusion roles every manifest must name, each exactly once.
pub const EXCLUSION_ROLES: [&str; 4] = ["train_tune5k", "dev", "dl19", "dl20"];

/// `train_pt.meta.json` (format `train-pt-manifest v2`, written by `phase4_make_ptset.py`).
#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub format: String,
    /// The project root relative to the manifest's directory; relative paths in the
    /// manifest resolve against it (independent of the caller's working directory).
    pub root: PathBuf,
    pub n: u64,
    pub qids_sha256: String,
    pub payloads: BTreeMap<String, Payload>,
    pub exclusions: Vec<Exclusion>,
    /// sha256 of the manifest file itself.
    #[serde(skip)]
    pub sha256: String,
    /// The resolved project root.
    #[serde(skip)]
    pub root_dir: PathBuf,
}

/// One model's Train query payload.
#[derive(Debug, Deserialize)]
pub struct Payload {
    pub format: String,
    /// The payload is bound by hash; its recorded path is informational.
    pub queries_sha256: String,
    pub qids_sha256: Option<String>,
}

/// A source of qids that must not be in the roster.
#[derive(Debug, Deserialize)]
pub struct Exclusion {
    /// One of [`EXCLUSION_ROLES`].
    pub role: String,
    pub path: PathBuf,
    /// `qid-list` (one qid per line) or `queries-tsv` (`qid \t text`, optionally gzipped).
    pub kind: String,
    pub sha256: String,
}

pub const PT_FORMAT_VERSION: &str = "1";
pub const PT_HEADER_KEYS: [&str; 8] = [
    "format_version",
    "model",
    "N",
    "qids_sha256",
    "payload_sha256",
    "payload_qids_sha256",
    "ptset_meta_sha256",
    "vocab_sha256",
];

impl Manifest {
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {path:?}"))?;
        let mut m: Manifest =
            serde_json::from_slice(&bytes).with_context(|| format!("parse manifest {path:?}"))?;
        ensure!(
            m.format == "train-pt-manifest v2",
            "{path:?}: unsupported manifest format {:?} (rerun phase4_make_ptset.py)",
            m.format
        );
        let mut roles: Vec<&str> = m.exclusions.iter().map(|e| e.role.as_str()).collect();
        roles.sort_unstable();
        let mut want = EXCLUSION_ROLES.to_vec();
        want.sort_unstable();
        ensure!(
            roles == want,
            "{path:?}: exclusion roles {roles:?} must be exactly {want:?}"
        );
        m.sha256 = crate::sha256::sha256_hex(&bytes);
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
        m.root_dir = dir.unwrap_or(Path::new(".")).join(&m.root);
        Ok(m)
    }

    /// A manifest path resolved against the project root.
    pub fn resolve(&self, p: &Path) -> PathBuf {
        self.root_dir.join(p)
    }

    pub fn payload(&self, model: &str) -> Result<&Payload> {
        self.payloads
            .get(model)
            .with_context(|| format!("manifest has no payload for model {model:?}"))
    }

    /// Checks a complete `pt_counts.tsv` header (exactly the eight keys) against this manifest
    /// and the index vocabulary; returns the model it names.
    pub fn check_pt_header(
        &self,
        header: &BTreeMap<String, String>,
        vocab_sha256: &str,
    ) -> Result<String> {
        let keys: Vec<&str> = header.keys().map(String::as_str).collect();
        let mut want = PT_HEADER_KEYS.to_vec();
        want.sort_unstable();
        ensure!(
            keys == want,
            "pt_counts header keys {keys:?} differ from {want:?}"
        );
        let get = |k: &str| header[k].as_str();
        ensure!(
            get("format_version") == PT_FORMAT_VERSION,
            "pt_counts format {}",
            get("format_version")
        );
        let model = get("model");
        let payload = self.payload(model)?;
        ensure!(
            get("vocab_sha256") == vocab_sha256,
            "pt_counts was built on another vocabulary"
        );
        ensure!(
            get("ptset_meta_sha256") == self.sha256,
            "pt_counts was built from another ptset manifest"
        );
        ensure!(
            get("qids_sha256") == self.qids_sha256,
            "pt_counts roster hash differs from the manifest"
        );
        ensure!(
            get("N") == self.n.to_string(),
            "pt_counts N differs from the manifest"
        );
        ensure!(
            get("payload_sha256") == payload.queries_sha256,
            "pt_counts was counted from another query payload"
        );
        ensure!(
            get("payload_qids_sha256") == payload.qids_sha256.as_deref().unwrap_or("none"),
            "pt_counts payload qid-file hash differs from the manifest"
        );
        Ok(model.to_owned())
    }
}

// ------------------------------------------------------------------ verification stamps

pub const VERIFIER: &str = "lsr prune verify v2";

/// A pruned artifact whose `prune-verified.json` stamp is current.
pub struct Verified {
    pub record: PruneRecord,
    pub lsx_sha256: String,
    pub meta_sha256: String,
}

/// Reads `<lsx>.prune-verified.json` and checks that it describes the artifact as it is now:
/// file name, record, artifact and metadata hashes.
pub fn read_verified(lsx: &Path) -> Result<Verified> {
    let meta = index::rinv::meta_path(lsx);
    let record = PruneRecord::read_from_meta(&meta)?;
    ensure!(
        lsx.file_name().and_then(|s| s.to_str()) == Some(&format!("{}.lsx", record.artifact_id)),
        "{lsx:?}: file name does not match its artifact id {}",
        record.artifact_id
    );
    let stamp_path = index::rinv::sidecar(lsx, ".prune-verified.json");
    let stamp: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&stamp_path).with_context(|| format!("{lsx:?} is not prune-verified"))?,
    )?;
    let lsx_sha256 = crate::prune_verify::sha256_file(lsx)?;
    let meta_sha256 = crate::prune_verify::sha256_file(&meta)?;
    let vocab_sha256 = crate::prune_verify::sha256_file(&index::rinv::vocab_path(lsx))?;
    ensure!(
        vocab_sha256 == record.vocab_sha256,
        "{lsx:?}: vocabulary sidecar differs from the record"
    );
    ensure!(
        stamp["verifier"].as_str() == Some(VERIFIER)
            && stamp["artifact_id"].as_str() == Some(record.artifact_id.as_str())
            && stamp["lsx_sha256"].as_str() == Some(lsx_sha256.as_str())
            && stamp["meta_sha256"].as_str() == Some(meta_sha256.as_str()),
        "{lsx:?}: verification stamp is stale or from another verifier"
    );
    Ok(Verified {
        record,
        lsx_sha256,
        meta_sha256,
    })
}

impl PruneRecord {
    /// Same source, vocabulary, p_t inputs, seed, configuration and block size.
    pub fn same_inputs(&self, o: &PruneRecord) -> bool {
        self.total_postings == o.total_postings
            && self.seed == o.seed
            && self.config == o.config
            && self.config_sha256 == o.config_sha256
            && self.block == o.block
            && self.pt_counts_sha256 == o.pt_counts_sha256
            && self.ptset_meta_sha256 == o.ptset_meta_sha256
            && self.vocab_sha256 == o.vocab_sha256
            && self.rinv_sha256_prefix == o.rinv_sha256_prefix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> PruneRecord {
        PruneRecord {
            artifact_id: artifact_id("pq", "a1", 30, "kmeans-pt-p2-b4", 128),
            pipeline: "pq".into(),
            arm: "a1".into(),
            rho: 30,
            seed: 13,
            config: "kmeans-pt-p2-b4".into(),
            config_sha256: "e".repeat(64),
            block: 128,
            total_postings: 1_000,
            retained: 300,
            budget: BudgetRecord::Count,
            k_star: Some(KeyRecord {
                pi_bits: Hex64(1.5f64.to_bits()),
                h: Hex64(u64::MAX),
                t: 3,
                d: 7,
            }),
            retained_cost: Dec128(u128::MAX),
            fit_fingerprint: 42,
            pt_counts_sha256: "a".into(),
            ptset_meta_sha256: "b".into(),
            vocab_sha256: "c".into(),
            rinv_sha256_prefix: "d".into(),
            cost_match: None,
        }
    }

    #[test]
    fn round_trip_is_exact() {
        let r = record();
        r.validate().unwrap();
        let json = serde_json::to_string(&serde_json::json!({ "prune": r })).unwrap();
        assert!(json.contains("\"retained_cost\":\"340282366920938463463374607431768211455\""));
        assert!(json.contains("\"pi_bits\":\"3ff8000000000000\""));
        let back: PruneRecord = serde_json::from_value(
            serde_json::from_str::<serde_json::Value>(&json).unwrap()["prune"].clone(),
        )
        .unwrap();
        assert_eq!(back, r);
        assert_eq!(r.artifact_id, "prune-pq-a1-r030.kmeans-pt-p2-b4.B128.fx");
    }

    #[test]
    fn rejects_inconsistent_records() {
        let mut r = record();
        r.retained = 301;
        assert!(r.validate().is_err());
        let mut r = record();
        r.k_star = None;
        assert!(r.validate().is_err());
        let mut r = record();
        r.arm = "a0c".into();
        assert!(r.validate().is_err());
        let mut r = record();
        r.artifact_id = "prune-pq-a1-r30.kmeans-pt-p2-b4.B128.fx".into();
        assert!(r.validate().is_err());
        assert!(parse_hex64("3FF8000000000000").is_err());
        assert!(parse_hex64("3ff800000000000").is_err());
        assert!(serde_json::from_str::<Dec128>("\"012\"").is_err());
        assert_eq!(retained_for(u64::MAX, 100), u64::MAX);
        assert_eq!(retained_for(10, 30), 3);
    }
}
