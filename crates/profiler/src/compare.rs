//! `lsr profile compare`: the same words looked up in the BM25, DeepImpact and SPLADE-v3
//! indexes.
//!
//! BM25 is the **lexical ground truth**: its list for a word holds exactly the passages that
//! contain the word (after analysis, i.e. stem-level matching). A posting of another model's
//! list is *lexical* if its document is in the BM25 list and an *expansion* posting otherwise.
//!
//! Word resolution per model:
//! * BM25: the word goes through the BM25 analyzer (stopwords are absent; stems);
//! * DeepImpact: exact vocabulary lookup of the lowercase word;
//! * SPLADE: exact lookup of the lowercase word as a whole-word wordpiece.

use crate::output::{self, Provenance, csv_field, opt};
use crate::stats::{Closed, histogram_sorted, log_edges, rank_index, sum_f64};
use crate::terms::{STRATA, stratum_of};
use anyhow::{Context, Result, ensure};
use common::{DocId, ScoredDoc, TermId, Vocab, rank_cmp};
use index::InvertedIndex;
use ingest::bm25::Analyzer;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use std::io::Write;
use std::path::Path;

/// Log-spaced bins of the per-term histograms.
pub const HIST_BINS: usize = 40;
const TOP_DOCS: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Bm25,
    DeepImpact,
    Splade,
}

impl Model {
    pub const ALL: [Model; 3] = [Model::Bm25, Model::DeepImpact, Model::Splade];

    /// Key used in output files.
    pub fn name(self) -> &'static str {
        match self {
            Model::Bm25 => "bm25",
            Model::DeepImpact => "deepimpact",
            Model::Splade => "splade",
        }
    }
}

/// Outcome of looking a word up in one model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resolution {
    Found { token: String, term_id: TermId },
    Absent { reason: &'static str },
}

impl Resolution {
    pub fn term_id(&self) -> Option<TermId> {
        match self {
            Resolution::Found { term_id, .. } => Some(*term_id),
            Resolution::Absent { .. } => None,
        }
    }
}

/// Looks `word` (case-insensitive) up the way `model` would index it.
pub fn resolve(
    model: Model,
    word: &str,
    vocab: &FxHashMap<&str, TermId>,
    analyzer: &Analyzer,
) -> Resolution {
    let lower = word.to_lowercase();
    let (token, missing) = match model {
        Model::Bm25 => {
            let mut tokens = analyzer.analyze(&lower);
            match tokens.len() {
                0 => {
                    return Resolution::Absent {
                        reason: "stopword (the analyzer yields no token)",
                    };
                }
                1 => (tokens.remove(0), "not in vocabulary"),
                _ => {
                    return Resolution::Absent {
                        reason: "analyzes to several tokens",
                    };
                }
            }
        }
        Model::DeepImpact => (lower, "not in vocabulary"),
        Model::Splade => {
            if lower.starts_with("##") {
                return Resolution::Absent {
                    reason: "not a single wordpiece",
                };
            }
            (lower, "not a single wordpiece")
        }
    };
    match vocab.get(token.as_str()) {
        Some(&term_id) => Resolution::Found { token, term_id },
        None => Resolution::Absent { reason: missing },
    }
}

/// Splits the weights of a list into (lexical, expansion) by merging its ascending doc ids with
/// the ascending doc ids of the lexical list.
pub fn split_by_membership(
    docs: &[DocId],
    weights: &[f32],
    lexical_docs: &[DocId],
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(docs.len(), weights.len());
    let (mut lex, mut exp) = (Vec::new(), Vec::new());
    let mut j = 0;
    for (&d, &w) in docs.iter().zip(weights) {
        while j < lexical_docs.len() && lexical_docs[j] < d {
            j += 1;
        }
        if lexical_docs.get(j) == Some(&d) {
            lex.push(w);
        } else {
            exp.push(w);
        }
    }
    (lex, exp)
}

/// Nearest-rank summary of a list's weights.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct WeightPercentiles {
    pub min: f32,
    pub p50: f32,
    pub p90: f32,
    pub p99: f32,
    pub max: f32,
}

impl WeightPercentiles {
    pub fn of_sorted(sorted: &[f32]) -> Option<Self> {
        let n = sorted.len();
        (n > 0).then(|| {
            let at = |p: f64| sorted[rank_index(p, n)];
            Self {
                min: sorted[0],
                p50: at(50.0),
                p90: at(90.0),
                p99: at(99.0),
                max: sorted[n - 1],
            }
        })
    }
}

/// One model's list `L_m` against the BM25 list of the same word.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Expansion {
    pub bm25_df: u64,
    /// `|L_m ∩ L_bm25|`.
    pub intersection: u64,
    /// `|L_m \ L_bm25|`.
    pub expansion_postings: u64,
    /// `|L_m| / |L_bm25|`.
    pub expansion_factor: Option<f64>,
    /// Fraction of `L_m` postings in documents without the word.
    pub expansion_fraction: Option<f64>,
    /// Share of `L_m`'s weight mass in those postings.
    pub expansion_mass_share: Option<f64>,
    /// `|L_m ∩ L_bm25| / |L_bm25|`: lexical documents the model keeps.
    pub lexical_coverage: Option<f64>,
    pub lexical_weights: Option<WeightPercentiles>,
    pub expansion_weights: Option<WeightPercentiles>,
}

/// Expansion statistics plus the sorted lexical and expansion weights.
pub fn expansion_stats(
    docs: &[DocId],
    weights: &[f32],
    lexical_docs: &[DocId],
) -> (Expansion, Vec<f32>, Vec<f32>) {
    let (mut lex, mut exp) = split_by_membership(docs, weights, lexical_docs);
    // Sum in list order is irrelevant after sorting; sort first so the sums are canonical.
    lex.sort_unstable_by(f32::total_cmp);
    exp.sort_unstable_by(f32::total_cmp);
    let sum = |v: &[f32]| sum_f64(v.iter().map(|&w| w as f64));
    let (lex_mass, exp_mass) = (sum(&lex), sum(&exp));
    let ratio = |a: f64, b: f64| (b > 0.0).then(|| a / b);
    let stats = Expansion {
        bm25_df: lexical_docs.len() as u64,
        intersection: lex.len() as u64,
        expansion_postings: exp.len() as u64,
        expansion_factor: ratio(docs.len() as f64, lexical_docs.len() as f64),
        expansion_fraction: ratio(exp.len() as f64, docs.len() as f64),
        expansion_mass_share: ratio(exp_mass, lex_mass + exp_mass),
        lexical_coverage: ratio(lex.len() as f64, lexical_docs.len() as f64),
        lexical_weights: WeightPercentiles::of_sorted(&lex),
        expansion_weights: WeightPercentiles::of_sorted(&exp),
    };
    (stats, lex, exp)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TopDoc {
    pub pid: DocId,
    pub weight: f32,
}

/// The `n` highest-weighted documents, ties broken like search results (`rank_cmp`).
pub fn top_docs(docs: &[DocId], weights: &[f32], n: usize) -> Vec<TopDoc> {
    let mut all: Vec<ScoredDoc> = docs
        .iter()
        .zip(weights)
        .map(|(&doc, &score)| ScoredDoc { doc, score })
        .collect();
    if n < all.len() && n > 0 {
        all.select_nth_unstable_by(n - 1, rank_cmp);
    }
    all.truncate(n);
    all.sort_unstable_by(rank_cmp);
    all.into_iter()
        .map(|s| TopDoc {
            pid: s.doc,
            weight: s.score,
        })
        .collect()
}

/// A word in one model.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ModelCase {
    pub resolved: bool,
    /// Why the word is absent.
    pub reason: Option<&'static str>,
    pub token: Option<String>,
    pub term_id: Option<TermId>,
    pub df: Option<u64>,
    pub weights: Option<WeightPercentiles>,
    pub max_over_p99: Option<f64>,
    pub top_docs: Vec<TopDoc>,
    /// `None` if the word is absent here or has no BM25 ground truth.
    pub expansion: Option<Expansion>,
    /// File name of the per-term histogram, if one was written.
    pub histogram_csv: Option<String>,
}

/// An index with its vocabulary.
pub struct ModelData {
    pub idx: InvertedIndex,
    pub vocab: Vocab,
}

/// The three models being compared.
pub struct Models {
    pub bm25: ModelData,
    pub deepimpact: ModelData,
    pub splade: ModelData,
}

impl Models {
    pub fn get(&self, m: Model) -> &ModelData {
        match m {
            Model::Bm25 => &self.bm25,
            Model::DeepImpact => &self.deepimpact,
            Model::Splade => &self.splade,
        }
    }
}

/// Vocabulary lookup tables of the three models.
struct Lookup<'a> {
    models: &'a Models,
    maps: [FxHashMap<&'a str, TermId>; 3],
}

impl<'a> Lookup<'a> {
    fn new(models: &'a Models) -> Result<Self> {
        for m in Model::ALL {
            let d = models.get(m);
            ensure!(
                d.vocab.len() == d.idx.num_terms() as usize,
                "{}: vocab has {} terms but the index has {}",
                m.name(),
                d.vocab.len(),
                d.idx.num_terms()
            );
        }
        Ok(Self {
            models,
            maps: Model::ALL.map(|m| models.get(m).vocab.lookup_map()),
        })
    }

    fn resolve(&self, m: Model, word: &str, analyzer: &Analyzer) -> Resolution {
        resolve(m, word, &self.maps[m as usize], analyzer)
    }

    /// `(docs, weights)` of the word in `m`, if it resolves.
    fn list(&self, m: Model, r: &Resolution) -> Option<(&'a [DocId], &'a [f32])> {
        let models: &'a Models = self.models;
        r.term_id().map(|t| models.get(m).idx.list(t))
    }

    /// Whether the BM25 term is itself a word that resolves to a non-empty list everywhere.
    fn is_shared_word(&self, bm25_term: TermId, analyzer: &Analyzer) -> bool {
        let Some(word) = self.models.bm25.vocab.term(bm25_term) else {
            return false;
        };
        Model::ALL.iter().all(|&m| {
            let r = self.resolve(m, word, analyzer);
            // The word must analyze back to the same stem, or it would leave its stratum.
            (m != Model::Bm25 || r.term_id() == Some(bm25_term))
                && self.list(m, &r).is_some_and(|(d, _)| !d.is_empty())
        })
    }
}

/// Seeded SplitMix64.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Draws `min(n, len)` items without replacement (partial Fisher-Yates), returned ascending.
pub fn sample(mut items: Vec<TermId>, n: usize, seed: u64) -> Vec<TermId> {
    let n = n.min(items.len());
    let mut rng = SplitMix64(seed);
    for i in 0..n {
        let j = i + (rng.next() % (items.len() - i) as u64) as usize;
        items.swap(i, j);
    }
    items.truncate(n);
    items.sort_unstable();
    items
}

/// Sampling bookkeeping per BM25 document-frequency stratum.
#[derive(Clone, Debug, Serialize)]
pub struct StratumSample {
    pub stratum: &'static str,
    /// BM25 terms of the stratum resolving in all three models (requested words excluded).
    pub eligible: u64,
    pub drawn: Vec<String>,
}

fn strata_sample(lookup: &Lookup, requested: &[String], n: usize, seed: u64) -> Vec<StratumSample> {
    if n == 0 {
        return Vec::new();
    }
    let analyzer = Analyzer::new();
    let taken: FxHashSet<TermId> = requested
        .iter()
        .filter_map(|w| lookup.resolve(Model::Bm25, w, &analyzer).term_id())
        .collect();
    let bm25 = lookup.models.bm25.idx.num_terms();
    // Order-preserving collect: ascending term ids regardless of the thread count.
    let eligible: Vec<TermId> = (0..bm25)
        .into_par_iter()
        .map_init(Analyzer::new, |a, t| {
            (!taken.contains(&t) && lookup.is_shared_word(t, a)).then_some(t)
        })
        .filter_map(|t| t)
        .collect();
    let mut groups: Vec<Vec<TermId>> = vec![Vec::new(); STRATA.len()];
    for t in eligible {
        let df = lookup.models.bm25.idx.list(t).0.len() as u64;
        groups[stratum_of(df)].push(t);
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(i, g)| {
            let eligible = g.len() as u64;
            let stream = SplitMix64(seed ^ (i as u64 + 1)).next();
            StratumSample {
                stratum: STRATA[i].2,
                eligible,
                drawn: sample(g, n, stream)
                    .into_iter()
                    .filter_map(|t| lookup.models.bm25.vocab.term(t).map(str::to_owned))
                    .collect(),
            }
        })
        .collect()
}

/// All models of one word.
#[derive(Clone, Debug, Serialize)]
pub struct CaseStudy {
    pub word: String,
    /// `"requested"` or `"strata-sample"`.
    pub source: &'static str,
    /// Stratum of the word's BM25 document frequency.
    pub bm25_stratum: Option<&'static str>,
    pub bm25: ModelCase,
    pub deepimpact: ModelCase,
    pub splade: ModelCase,
}

impl CaseStudy {
    pub fn get(&self, m: Model) -> &ModelCase {
        match m {
            Model::Bm25 => &self.bm25,
            Model::DeepImpact => &self.deepimpact,
            Model::Splade => &self.splade,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Params {
    pub terms: Vec<String>,
    pub strata_sample: usize,
    pub seed: u64,
    pub hist_terms: Vec<String>,
}

/// A per-term histogram, separated into lexical and expansion postings.
#[derive(Clone, Debug)]
pub struct Histogram {
    pub file: String,
    /// `(bin_lo, bin_hi, lexical count, expansion count, lexical mass, expansion mass)`.
    pub bins: Vec<(f64, f64, u64, u64, f64, f64)>,
}

pub struct Analysis {
    pub params: Params,
    pub strata_sample: Vec<StratumSample>,
    pub cases: Vec<CaseStudy>,
    pub histograms: Vec<Histogram>,
}

/// Histogram file name. ASCII letters and digits are kept; every other UTF-8 byte (including
/// `_` itself) becomes `_xHH`, so distinct words always get distinct names (e.g. `a-b` ->
/// `a_x2db`, `a_b` -> `a_x5fb`).
pub fn histogram_file(word: &str, model: Model) -> String {
    let mut safe = String::with_capacity(word.len());
    for b in word.bytes() {
        if b.is_ascii_alphanumeric() {
            safe.push(b as char);
        } else {
            safe.push_str(&format!("_x{b:02x}"));
        }
    }
    format!("hist_{safe}_{}.csv", model.name())
}

fn histogram(file: String, lex: &[f32], exp: &[f32]) -> Histogram {
    let ends = |v: &[f32]| v.first().copied().zip(v.last().copied());
    let (lo, hi) = [ends(lex), ends(exp)]
        .into_iter()
        .flatten()
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        .expect("histogram of an empty list");
    let edges = log_edges(lo as f64, hi as f64, HIST_BINS);
    let l = histogram_sorted(lex, &edges, Closed::Left);
    let e = histogram_sorted(exp, &edges, Closed::Left);
    Histogram {
        file,
        bins: l
            .iter()
            .zip(&e)
            .map(|(l, e)| (l.lo, l.hi, l.count, e.count, l.weight_sum, e.weight_sum))
            .collect(),
    }
}

fn case_study(
    lookup: &Lookup,
    word: &str,
    source: &'static str,
    want_hist: bool,
    histograms: &mut Vec<Histogram>,
) -> CaseStudy {
    let analyzer = Analyzer::new();
    let resolutions = Model::ALL.map(|m| lookup.resolve(m, word, &analyzer));
    let lexical = lookup
        .list(Model::Bm25, &resolutions[Model::Bm25 as usize])
        .map(|l| l.0);
    let mut cases = Model::ALL.map(|m| {
        let r = &resolutions[m as usize];
        let (token, term_id) = match r {
            Resolution::Found { token, term_id } => (token.clone(), *term_id),
            Resolution::Absent { reason } => {
                return ModelCase {
                    reason: Some(reason),
                    ..Default::default()
                };
            }
        };
        let (docs, ws) = lookup.list(m, r).expect("resolved term has a list");
        let mut sorted = ws.to_vec();
        sorted.par_sort_unstable_by(f32::total_cmp);
        let weights = WeightPercentiles::of_sorted(&sorted);
        let mut case = ModelCase {
            resolved: true,
            reason: None,
            token: Some(token),
            term_id: Some(term_id),
            df: Some(docs.len() as u64),
            weights,
            max_over_p99: weights.map(|w| w.max as f64 / w.p99 as f64),
            top_docs: top_docs(docs, ws, TOP_DOCS),
            expansion: None,
            histogram_csv: None,
        };
        if let Some(lexical) = lexical {
            let (stats, lex, exp) = expansion_stats(docs, ws, lexical);
            case.expansion = Some(stats);
            if want_hist && !docs.is_empty() {
                let file = histogram_file(word, m);
                case.histogram_csv = Some(file.clone());
                histograms.push(histogram(file, &lex, &exp));
            }
        }
        case
    });
    let bm25 = std::mem::take(&mut cases[0]);
    let deepimpact = std::mem::take(&mut cases[1]);
    let splade = std::mem::take(&mut cases[2]);
    CaseStudy {
        word: word.to_owned(),
        source,
        bm25_stratum: bm25.df.filter(|&d| d > 0).map(|d| STRATA[stratum_of(d)].2),
        bm25,
        deepimpact,
        splade,
    }
}

/// Lowercases, trims, drops empties and duplicates, keeping the first-seen order.
fn clean_words(words: &[String]) -> Vec<String> {
    let mut seen = FxHashSet::default();
    words
        .iter()
        .map(|w| w.trim().to_lowercase())
        .filter(|w| !w.is_empty() && seen.insert(w.clone()))
        .collect()
}

/// Runs the case studies for the requested words (histogram words are added to them) plus
/// `strata_sample` words per BM25 stratum drawn with `seed`.
pub fn analyze(models: &Models, params: &Params) -> Result<Analysis> {
    let lookup = Lookup::new(models)?;
    let hist_terms = clean_words(&params.hist_terms);
    let mut requested = params.terms.clone();
    requested.extend(hist_terms.iter().cloned());
    let requested = clean_words(&requested);
    let strata = strata_sample(&lookup, &requested, params.strata_sample, params.seed);

    let words = requested.iter().map(|w| (w.as_str(), "requested")).chain(
        strata
            .iter()
            .flat_map(|s| &s.drawn)
            .map(|w| (w.as_str(), "strata-sample")),
    );
    let mut histograms = Vec::new();
    let cases = words
        .map(|(w, source)| {
            let want = hist_terms.iter().any(|h| h == w);
            case_study(&lookup, w, source, want, &mut histograms)
        })
        .collect();
    Ok(Analysis {
        params: Params {
            terms: requested,
            hist_terms,
            ..params.clone()
        },
        strata_sample: strata,
        cases,
        histograms,
    })
}

fn write_expansion_csv(path: &Path, cases: &[CaseStudy]) -> Result<()> {
    let mut w = output::create(path)?;
    writeln!(
        w,
        "term,source,model,status,token,df,bm25_df,intersection,expansion_postings,\
         expansion_factor,expansion_fraction,expansion_mass_share,lexical_coverage,\
         lex_min,lex_p50,lex_p90,lex_p99,lex_max,exp_min,exp_p50,exp_p90,exp_p99,exp_max"
    )?;
    let pcts = |p: Option<WeightPercentiles>| match p {
        Some(p) => format!("{},{},{},{},{}", p.min, p.p50, p.p90, p.p99, p.max),
        None => ",,,,".to_owned(),
    };
    for c in cases {
        for m in Model::ALL {
            let mc = c.get(m);
            let e = mc.expansion.as_ref();
            writeln!(
                w,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                csv_field(&c.word),
                c.source,
                m.name(),
                csv_field(mc.reason.unwrap_or("ok")),
                csv_field(mc.token.as_deref().unwrap_or("")),
                opt(mc.df),
                opt(e.map(|e| e.bm25_df)),
                opt(e.map(|e| e.intersection)),
                opt(e.map(|e| e.expansion_postings)),
                opt(e.and_then(|e| e.expansion_factor)),
                opt(e.and_then(|e| e.expansion_fraction)),
                opt(e.and_then(|e| e.expansion_mass_share)),
                opt(e.and_then(|e| e.lexical_coverage)),
                pcts(e.and_then(|e| e.lexical_weights)),
                pcts(e.and_then(|e| e.expansion_weights)),
            )?;
        }
    }
    w.flush().with_context(|| format!("write {path:?}"))
}

#[derive(Serialize)]
struct Report<'a> {
    provenance: &'a Provenance,
    percentile_method: &'static str,
    lexical_ground_truth: &'static str,
    params: &'a Params,
    strata_sample: &'a [StratumSample],
    expansion_csv: &'static str,
    histogram_convention: &'static str,
    terms: &'a [CaseStudy],
}

/// Writes `case_studies.json`, `expansion.csv` and the histograms to `<results>/compare/`.
pub fn write(a: &Analysis, results: &Path, prov: &Provenance) -> Result<()> {
    let dir = results.join("compare");
    for h in &a.histograms {
        let p = dir.join(&h.file);
        let mut w = output::create(&p)?;
        writeln!(
            w,
            "bin_lo,bin_hi,lexical_count,expansion_count,lexical_weight_sum,expansion_weight_sum"
        )?;
        for &(lo, hi, lc, ec, lm, em) in &h.bins {
            writeln!(w, "{lo},{hi},{lc},{ec},{lm},{em}")?;
        }
        w.flush().with_context(|| format!("write {p:?}"))?;
    }
    write_expansion_csv(&dir.join("expansion.csv"), &a.cases)?;
    output::write_json(
        &dir.join("case_studies.json"),
        &Report {
            provenance: prov,
            percentile_method: "nearest-rank",
            lexical_ground_truth: "bm25",
            params: &a.params,
            strata_sample: &a.strata_sample,
            expansion_csv: "expansion.csv",
            histogram_convention: "log-spaced bins [lo, hi), last bin [lo, hi]",
            terms: &a.cases,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_file_names_are_injective() {
        let m = Model::Bm25;
        assert_eq!(
            histogram_file("dog", m),
            format!("hist_dog_{}.csv", m.name())
        );
        assert_ne!(histogram_file("a-b", m), histogram_file("a_b", m));
        assert_ne!(histogram_file("café", m), histogram_file("caf_", m));
    }
    use common::tmp::TempDir;
    use index::{ForwardCsr, invert};

    fn model(terms: &[&str], docs: &[Vec<(u32, f32)>]) -> ModelData {
        ModelData {
            idx: invert(&ForwardCsr::from_docs(docs, terms.len() as u32)),
            vocab: Vocab::new(terms.iter().map(|s| s.to_string()).collect()),
        }
    }

    /// Six docs. BM25 uses stems; "money" is a stem that is also a word.
    fn toy() -> Models {
        let bm25 = model(
            &["dog", "kangaroo", "money", "run", "univers"],
            &[
                vec![(0, 2.0), (1, 3.0)],
                vec![(0, 1.5), (2, 1.0)],
                vec![(1, 2.5), (4, 1.0)],
                vec![(2, 2.0), (3, 1.0)],
                vec![],
                vec![(0, 1.0)],
            ],
        );
        let deepimpact = model(
            &["dog", "kangaroo", "money", "running", "the", "univers"],
            &[
                vec![(0, 90.0), (1, 200.0), (4, 3.0)],
                vec![(0, 50.0), (1, 4.0), (2, 70.0)],
                vec![(1, 150.0)],
                vec![(2, 60.0), (3, 10.0)],
                vec![(0, 7.0), (5, 1.0)],
                vec![(4, 1.0)],
            ],
        );
        let splade = model(
            &["##aroo", "dog", "money", "the"],
            &[
                vec![(0, 0.5), (1, 1.5), (3, 0.01)],
                vec![(1, 1.0), (2, 0.9)],
                vec![(1, 0.2)],
                vec![(2, 1.1)],
                vec![(1, 0.1), (2, 0.05)],
                vec![(1, 2.0)],
            ],
        );
        Models {
            bm25,
            deepimpact,
            splade,
        }
    }

    #[test]
    fn term_resolution_per_model() {
        let m = toy();
        let l = Lookup::new(&m).unwrap();
        let a = Analyzer::new();
        let found = |t: &str, id| Resolution::Found {
            token: t.into(),
            term_id: id,
        };
        // BM25: analyzer (lowercasing, stemming); stopwords are absent.
        assert_eq!(l.resolve(Model::Bm25, "Dogs", &a), found("dog", 0));
        assert_eq!(l.resolve(Model::Bm25, "running", &a), found("run", 3));
        for stop in ["the", "The", "of"] {
            let r = l.resolve(Model::Bm25, stop, &a);
            assert!(
                matches!(r, Resolution::Absent { reason } if reason.starts_with("stopword")),
                "{r:?}"
            );
        }
        assert_eq!(
            l.resolve(Model::Bm25, "u.s.", &a),
            Resolution::Absent {
                reason: "analyzes to several tokens"
            }
        );
        assert_eq!(
            l.resolve(Model::Bm25, "cat", &a),
            Resolution::Absent {
                reason: "not in vocabulary"
            }
        );
        // DeepImpact: exact lowercase word, stopwords included.
        assert_eq!(l.resolve(Model::DeepImpact, "THE", &a), found("the", 4));
        assert_eq!(l.resolve(Model::DeepImpact, "dogs", &a).term_id(), None);
        // SPLADE: whole-word wordpiece only.
        assert_eq!(l.resolve(Model::Splade, "Dog", &a), found("dog", 1));
        for w in ["kangaroo", "##aroo"] {
            assert_eq!(
                l.resolve(Model::Splade, w, &a),
                Resolution::Absent {
                    reason: "not a single wordpiece"
                }
            );
        }
    }

    #[test]
    fn merge_intersection_matches_brute_force() {
        let mut x = 1234567u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..200 {
            let (pm, pl) = (next() % 100, next() % 100);
            let docs: Vec<u32> = (0..80).filter(|_| next() % 100 < pm).collect();
            let lexical: Vec<u32> = (0..80).filter(|_| next() % 100 < pl).collect();
            let ws: Vec<f32> = docs
                .iter()
                .map(|_| (next() % 40 + 1) as f32 / 4.0)
                .collect();
            let (s, lex, exp) = expansion_stats(&docs, &ws, &lexical);
            let pick = |inside: bool| {
                let mut v: Vec<f32> = docs
                    .iter()
                    .zip(&ws)
                    .filter(|(d, _)| lexical.contains(d) == inside)
                    .map(|(_, &w)| w)
                    .collect();
                v.sort_by(f32::total_cmp);
                v
            };
            assert_eq!(lex, pick(true));
            assert_eq!(exp, pick(false));
            assert_eq!(s.intersection as usize, lex.len());
            assert_eq!(s.expansion_postings as usize, exp.len());
            assert_eq!(s.bm25_df as usize, lexical.len());
            assert_eq!(
                s.expansion_factor,
                (!lexical.is_empty()).then(|| docs.len() as f64 / lexical.len() as f64)
            );
            let total: f32 = ws.iter().sum();
            if !docs.is_empty() {
                let exp_mass: f32 = exp.iter().sum();
                let got = s.expansion_mass_share.unwrap();
                assert!((got - (exp_mass / total) as f64).abs() < 1e-6);
                assert_eq!(
                    s.expansion_fraction,
                    Some(exp.len() as f64 / docs.len() as f64)
                );
            } else {
                assert!(s.expansion_mass_share.is_none() && s.lexical_weights.is_none());
            }
        }
    }

    #[test]
    fn top_docs_follow_rank_order() {
        let docs = [9, 10, 11, 12, 13];
        let ws = [1.0, 1.0, 3.0, 0.5, 1.0];
        let got: Vec<u32> = top_docs(&docs, &ws, 3).iter().map(|t| t.pid).collect();
        // Ties at 1.0 break by docno string descending: "9" > "13" > "10".
        assert_eq!(got, [11, 9, 13]);
        assert_eq!(top_docs(&docs, &ws, 10).len(), 5);
        assert!(top_docs(&docs, &ws, 0).is_empty());
    }

    #[test]
    fn sampling_is_deterministic_without_replacement() {
        let items: Vec<u32> = (0..100).collect();
        let a = sample(items.clone(), 10, 42);
        assert_eq!(a, sample(items.clone(), 10, 42));
        assert_ne!(a, sample(items.clone(), 10, 43));
        assert!(a.windows(2).all(|w| w[0] < w[1]) && a.len() == 10);
        assert_eq!(sample(items.clone(), 1000, 1), items);
        assert!(sample(Vec::new(), 3, 1).is_empty());
    }

    fn params(terms: &[&str]) -> Params {
        Params {
            terms: terms.iter().map(|s| s.to_string()).collect(),
            strata_sample: 5,
            seed: 42,
            hist_terms: vec!["kangaroo".into(), "dog".into()],
        }
    }

    #[test]
    fn case_studies_end_to_end() {
        let m = toy();
        let a = analyze(&m, &params(&["Dog", "the", "kangaroo", "dog"])).unwrap();
        assert_eq!(a.params.terms, ["dog", "the", "kangaroo"]);

        // Only "money" is a BM25 stem resolving everywhere that was not requested
        // ("run" is "running" in DeepImpact, "univers" is no SPLADE wordpiece).
        assert_eq!(a.strata_sample.len(), STRATA.len());
        assert_eq!(a.strata_sample[0].eligible, 1);
        assert_eq!(a.strata_sample[0].drawn, ["money"]);
        assert!(a.strata_sample[1..].iter().all(|s| s.drawn.is_empty()));
        let words: Vec<&str> = a.cases.iter().map(|c| c.word.as_str()).collect();
        assert_eq!(words, ["dog", "the", "kangaroo", "money"]);

        let dog = &a.cases[0];
        assert_eq!(dog.bm25_stratum, Some("[1,10)"));
        let own = dog.bm25.expansion.as_ref().unwrap();
        assert_eq!(
            (own.expansion_postings, own.expansion_factor),
            (0, Some(1.0))
        );
        assert!(own.expansion_mass_share.unwrap().is_sign_positive());
        // DeepImpact "dog": docs 0, 1, 4; BM25: docs 0, 1, 5.
        let e = dog.deepimpact.expansion.as_ref().unwrap();
        assert_eq!((e.intersection, e.expansion_postings), (2, 1));
        assert_eq!(e.expansion_mass_share, Some(7.0 / 147.0));
        assert_eq!(e.lexical_coverage, Some(2.0 / 3.0));
        assert_eq!(e.expansion_weights.unwrap().max, 7.0);
        assert_eq!(dog.deepimpact.df, Some(3));
        assert_eq!(
            dog.deepimpact.top_docs[0],
            TopDoc {
                pid: 0,
                weight: 90.0
            }
        );
        // SPLADE "dog": docs 0,1,2,4,5 -> factor 5/3.
        let e = dog.splade.expansion.as_ref().unwrap();
        assert_eq!(e.expansion_factor, Some(5.0 / 3.0));

        // Stopword: absent in BM25, so no model has a ground truth.
        let the = &a.cases[1];
        assert!(!the.bm25.resolved && the.bm25.reason.is_some());
        assert!(the.deepimpact.resolved && the.deepimpact.expansion.is_none());
        assert!(the.splade.resolved && the.splade.expansion.is_none());
        // Not a wordpiece: skipped for SPLADE only.
        let kang = &a.cases[2];
        assert!(!kang.splade.resolved && kang.deepimpact.resolved);
        assert_eq!(a.cases[3].source, "strata-sample");

        // Histograms: dog in all three, kangaroo in BM25 and DeepImpact.
        let files: Vec<&str> = a.histograms.iter().map(|h| h.file.as_str()).collect();
        assert_eq!(
            files,
            [
                "hist_dog_bm25.csv",
                "hist_dog_deepimpact.csv",
                "hist_dog_splade.csv",
                "hist_kangaroo_bm25.csv",
                "hist_kangaroo_deepimpact.csv",
            ]
        );
        let h = &a.histograms[1];
        assert_eq!(h.bins.len(), HIST_BINS);
        assert_eq!(h.bins.iter().map(|b| b.2).sum::<u64>(), 2);
        assert_eq!(h.bins.iter().map(|b| b.3).sum::<u64>(), 1);
        assert_eq!((h.bins[0].0, h.bins[HIST_BINS - 1].1), (7.0, 90.0));

        let dir = TempDir::new("cmp");
        write(&a, dir.path(), &Provenance::default()).unwrap();
        let out = dir.path().join("compare");
        let csv = std::fs::read_to_string(out.join("expansion.csv")).unwrap();
        assert_eq!(csv.lines().count(), 1 + 4 * 3);
        // No quoted commas in this toy, so every row has exactly the header's field count.
        assert!(csv.lines().all(|l| l.split(',').count() == 23), "{csv}");
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("case_studies.json")).unwrap())
                .unwrap();
        assert_eq!(json["terms"][0]["word"], "dog");
        assert_eq!(
            json["terms"][0]["splade"]["histogram_csv"],
            "hist_dog_splade.csv"
        );
        assert!(out.join("hist_kangaroo_deepimpact.csv").exists());
    }

    #[test]
    fn vocab_size_mismatch_is_rejected() {
        let mut m = toy();
        m.splade.vocab.terms.pop();
        assert!(analyze(&m, &params(&["dog"])).is_err());
    }
}
