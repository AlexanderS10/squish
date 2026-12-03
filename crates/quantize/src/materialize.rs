//! Encode grid levels into LSX codes and check the result against the Phase 2 byte model.

use crate::space::{
    self, BlockMaxLevels, Components, DocidSpace, ImpactCoding, Overheads, SpaceReport,
};
use crate::{Codebook, QuantConfig, Scope, TermCodebooks};
use anyhow::{Context, Result, ensure};
use index::GridIndex;
use index::lsx::{
    ComponentBytes, DecodedBlock, Identity, Layout, LsxIndex, LsxWriter, Packing, Sink,
};
use serde::Deserialize;

/// Index options shared by materialization and the independent space model.
#[derive(Clone, Copy)]
pub struct Materialize {
    /// Number of configured bits per code.
    pub bits: u8,
    /// Posting block length.
    pub block: u16,
    /// Whether the config permits local rows, even if no term has one.
    pub per_term_scope: bool,
    /// Vocabulary sidecar size.
    pub vocab_bytes: u64,
}

impl Materialize {
    /// Takes width and scope from the fitted configuration.
    pub fn for_config(cfg: &QuantConfig, block: u16, vocab_bytes: u64) -> Result<Self> {
        cfg.validate()?;
        ensure!(block > 0, "LSX block size must be positive");
        Ok(Self {
            bits: cfg.b as u8,
            block,
            per_term_scope: cfg.scope == Scope::PerTerm,
            vocab_bytes,
        })
    }

    /// The file layout this configuration writes for `grid`.
    pub fn layout(self, grid: &GridIndex, packing: Packing) -> Layout {
        Layout {
            num_docs: grid.num_docs,
            num_terms: grid.num_terms(),
            block: self.block,
            bits: self.bits,
            packing,
            per_term_scope: self.per_term_scope,
        }
    }

    /// Writes every list. Each sorted value table is encoded once and its code is gathered
    /// by level for each posting. The posting-sized scratch is bounded by the largest list.
    pub fn write<S: Sink>(
        self,
        grid: &GridIndex,
        cbs: &TermCodebooks,
        packing: Packing,
        sink: S,
    ) -> Result<(S, ComponentBytes)> {
        self.write_identified(grid, cbs, packing, sink)
            .map(|(sink, bytes, _)| (sink, bytes))
    }

    /// As [`Materialize::write`], also returning the written file's [`Identity`] so a clipping
    /// sidecar can be bound to it without reading the file back.
    pub fn write_identified<S: Sink>(
        self,
        grid: &GridIndex,
        cbs: &TermCodebooks,
        packing: Packing,
        sink: S,
    ) -> Result<(S, ComponentBytes, Identity)> {
        ensure!((1..=8).contains(&self.bits), "invalid LSX code width");
        ensure!(
            self.per_term_scope || cbs.local.is_empty(),
            "global LSX with local codebooks"
        );
        let mut bitmap = if self.per_term_scope {
            vec![0; (grid.num_terms() as usize).div_ceil(8)]
        } else {
            vec![]
        };
        let stride = 1usize << self.bits;
        let padded = |cb: &Codebook| -> Result<Vec<f32>> {
            ensure!(cb.points.len() <= stride, "codebook exceeds LSX row stride");
            let mut row = cb.points.clone();
            row.resize(stride, 0.0);
            Ok(row)
        };
        let mut rows = vec![padded(&cbs.global)?];
        for (term, cb) in cbs.local_sorted() {
            ensure!(
                term < grid.num_terms(),
                "local codebook term {term} outside the grid"
            );
            bitmap[term as usize / 8] |= 1 << (term % 8);
            rows.push(padded(cb)?);
        }

        let mut writer = LsxWriter::new(
            sink,
            self.layout(grid, packing),
            rows,
            bitmap,
            self.vocab_bytes,
        )?;
        let mut table = Vec::new();
        let mut codes = Vec::new();
        for term in 0..grid.num_terms() {
            let (docs, levels) = grid.list(term);
            cbs.get(term)
                .encode_sorted(grid.term_values(term), &mut table);
            codes.clear();
            codes.extend(levels.iter().map(|&level| table[level as usize]));
            writer.write_term(docs, &codes)?;
        }
        writer.finish_identified()
    }

    /// Computes the Phase 2 report using reusable, configuration-independent block statistics.
    pub fn space(
        self,
        grid: &GridIndex,
        cbs: &TermCodebooks,
        docs: &DocidSpace,
        maxima: &BlockMaxLevels,
    ) -> Result<SpaceReport> {
        ensure!(
            docs.block == self.block as usize && docs.postings == grid.num_postings(),
            "LSX docid statistics disagree with the grid or block size"
        );
        let impacts = space::impact_space(
            grid,
            maxima,
            ImpactCoding::Codebooks {
                cbs,
                b: self.bits.into(),
            },
        )?;
        let overheads = Overheads::for_codebooks(
            grid.num_terms().into(),
            self.bits.into(),
            cbs.local.len() as u64,
            self.per_term_scope,
            self.vocab_bytes,
        );
        space::space_report(docs, &impacts, &overheads)
    }

    /// Checks every decoded docid and code, and every used reconstruction point, against the source.
    pub fn check_round_trip(
        self,
        index: &LsxIndex,
        grid: &GridIndex,
        cbs: &TermCodebooks,
    ) -> Result<()> {
        index.verify_blocks_with(self.round_trip_check(index, grid, cbs)?)
    }

    /// Checks geometry and codebooks, then prepares a source comparison for the verification
    /// decoder so the same blocks do not have to be decoded separately.
    pub fn round_trip_check<'a>(
        self,
        index: &LsxIndex,
        grid: &'a GridIndex,
        cbs: &'a TermCodebooks,
    ) -> Result<impl FnMut(DecodedBlock<'_>) -> Result<()> + use<'a>> {
        ensure!(
            index.layout() == self.layout(grid, index.layout().packing)
                && index.num_postings() == grid.num_postings(),
            "LSX geometry disagrees with the source"
        );
        for term in 0..grid.num_terms() {
            let list = index.list(term).unwrap();
            let (docs, _) = grid.list(term);
            ensure!(list.df as usize == docs.len(), "term {term}: wrong df");
            ensure!(
                index.points(term) == Some(&cbs.get(term).points),
                "term {term}: wrong codebook"
            );
        }
        let mut table = Vec::new();
        let mut docs: &[u32] = &[];
        let mut levels: &[u16] = &[];
        Ok(move |block: DecodedBlock<'_>| {
            let DecodedBlock {
                term,
                start,
                docids,
                codes,
            } = block;
            if start == 0 {
                (docs, levels) = grid.list(term);
                cbs.get(term)
                    .encode_sorted(grid.term_values(term), &mut table);
            }
            let end = start + docids.len();
            ensure!(
                docs.get(start..end) == Some(docids),
                "term {term}: docids differ at posting {start}"
            );
            ensure!(
                levels[start..end]
                    .iter()
                    .zip(codes)
                    .all(|(&level, &code)| u32::from(table[level as usize]) == code),
                "term {term}: codes differ in block starting at posting {start}"
            );
            Ok(())
        })
    }
}

/// Picks the components for one packing from a Phase 2 space report.
pub fn components(bytes: &Components<u64>, packing: Packing) -> ComponentBytes {
    let (impacts, directory, total) = match packing {
        Packing::Fixed => (
            bytes.impacts_fixed,
            bytes.directory_fixed,
            bytes.total_fixed,
        ),
        Packing::Adaptive => (
            bytes.impacts_adaptive,
            bytes.directory_adaptive,
            bytes.total_adaptive,
        ),
    };
    ComponentBytes {
        docids: bytes.docids,
        impacts,
        directory,
        lexicon: bytes.lexicon,
        cb_map: bytes.cb_map,
        codebooks: bytes.codebooks,
        header: bytes.header,
        vocab: bytes.vocab,
        total,
    }
}

/// Rejects any mismatch between emitted or decoded lengths and the independent model.
pub fn check_space(actual: ComponentBytes, report: &SpaceReport, packing: Packing) -> Result<()> {
    let expected = components(&report.bytes, packing);
    ensure!(
        actual == expected,
        "LSX byte mismatch for {}:\nactual:   {actual:?}\nexpected: {expected:?}",
        packing.suffix()
    );
    Ok(())
}

/// Verification fields from one Phase 2 `configs.jsonl` row, ignoring unrelated metrics.
#[derive(Debug, Deserialize)]
pub struct Phase2Record {
    /// Config identifier.
    pub id: String,
    /// Full quantization configuration. Native identity rows have no config.
    pub config: Option<QuantConfig>,
    fit: Option<RecordedFit>,
    space: RecordedSpace,
}

#[derive(Debug, Deserialize)]
struct RecordedFit {
    fingerprint: u64,
}

#[derive(Debug, Deserialize)]
struct RecordedSpace {
    block: usize,
    bytes: Components<u64>,
}

impl Phase2Record {
    /// Verifies the selected config and the bit-exact fingerprint (points and thresholds).
    pub fn check_fit(&self, cfg: &QuantConfig, cbs: &TermCodebooks) -> Result<u64> {
        ensure!(
            self.id == cfg.id && self.config.as_ref() == Some(cfg),
            "Phase 2 configuration differs for {}",
            cfg.id
        );
        let expected = self
            .fit
            .as_ref()
            .context("missing Phase 2 fit")?
            .fingerprint;
        let actual = cbs.fingerprint();
        ensure!(
            actual == expected,
            "{}: fit fingerprint {actual} != Phase 2 {expected}",
            cfg.id
        );
        Ok(actual)
    }

    /// Requires the observed components, including the total, to match the Phase 2 row.
    /// Other block sizes have no recorded comparison.
    pub fn check_space(
        &self,
        actual: ComponentBytes,
        block: u16,
        packing: Packing,
    ) -> Result<Option<ComponentBytes>> {
        ensure!(
            self.space.block == space::DEFAULT_BLOCK,
            "{}: expected block-128 Phase 2 record",
            self.id
        );
        if block as usize != self.space.block {
            return Ok(None);
        }
        let expected = components(&self.space.bytes, packing);
        ensure!(
            actual == expected,
            "{}: {} bytes differ from Phase 2:\nactual:   {actual:?}\nrecorded: {expected:?}",
            self.id,
            packing.suffix()
        );
        Ok(Some(expected))
    }
}

#[cfg(test)]
mod tests;
