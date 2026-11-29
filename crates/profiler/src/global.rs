//! `lsr profile global`: the impact distribution over all postings of one index.
//!
//! Memory: [`analyze`] consumes the index. Per-document statistics are taken first, then the
//! doc-id and offset arrays are freed and the weight array is sorted **in place**, so no copy of
//! the postings is ever made. Every exact statistic is then read off the sorted array.

use crate::output::{self, Provenance};
use crate::stats::{
    self, Bin, Closed, PERCENTILES, Percentile, PrefixSum, Summary, histogram_sorted, lin_edges,
    log_edges, percentiles, rank_index,
};
use anyhow::{Context, Result, bail, ensure};
use index::InvertedIndex;
use rayon::prelude::*;
use serde::Serialize;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// Absolute floor thresholds.
pub const ABSOLUTE_THRESHOLDS: [f64; 11] = [
    1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0,
];
/// Floor thresholds relative to the global maximum weight.
pub const RELATIVE_TAUS: [f64; 7] = [1e-4, 1e-3, 1e-2, 0.02, 0.05, 0.1, 0.2];
/// "Mass held by the lowest x of the postings".
pub const LOWEST_FRACTIONS: [f64; 3] = [0.01, 0.1, 0.5];
pub const LOG_BINS: usize = 200;
pub const LIN_BINS: usize = 256;
/// An exact value -> count table is written for at most this many distinct weights.
pub const MAX_DISTINCT_TABLE: u64 = 4096;

#[derive(Clone, Debug, Serialize)]
pub struct WeightStats {
    pub count: u64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    /// Population standard deviation.
    pub std: f64,
    pub sum: f64,
    /// Number of distinct `f32` values.
    pub distinct: u64,
    pub percentiles: Vec<Percentile>,
}

/// Postings with `w <= threshold`.
#[derive(Clone, Debug, Serialize)]
pub struct Threshold {
    /// Set for relative thresholds (`threshold = tau * global_max`).
    pub tau: Option<f64>,
    pub threshold: f64,
    pub count: u64,
    pub frac_postings: f64,
    pub frac_mass: f64,
}

/// The `postings` smallest postings.
#[derive(Clone, Debug, Serialize)]
pub struct Lowest {
    pub frac_postings: f64,
    pub postings: u64,
    /// Largest weight among them.
    pub max_weight: f64,
    pub frac_mass: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Floor {
    pub absolute: Vec<Threshold>,
    pub relative: Vec<Threshold>,
    /// Postings whose weight equals the global minimum.
    pub count_equal_min: u64,
    pub lowest: Vec<Lowest>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PerDoc {
    pub num_docs: u64,
    pub docs_without_postings: u64,
    /// Over all documents, empty ones included.
    pub postings: Option<Summary>,
    /// Over documents with at least one posting.
    pub max_weight: Option<Summary>,
}

/// One distinct weight value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueCount {
    pub value: f64,
    pub count: u64,
    pub weight_sum: f64,
}

/// Everything computed from one index.
#[derive(Clone, Debug)]
pub struct Analysis {
    pub num_docs: u32,
    pub num_terms: u32,
    pub weights: WeightStats,
    pub floor: Floor,
    pub per_doc: PerDoc,
    pub hist_log: Vec<Bin>,
    pub hist_lin: Vec<Bin>,
    pub values: Option<Vec<ValueCount>>,
}

fn per_doc(idx: &InvertedIndex) -> Result<PerDoc> {
    const CHUNK: usize = 1 << 20;
    let n = idx.num_docs as usize;
    let count: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    // Positive f32 values order like their bit patterns, so `fetch_max` works on the bits.
    let max: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    idx.docids
        .par_chunks(CHUNK)
        .zip(idx.weights.par_chunks(CHUNK))
        .try_for_each(|(docs, ws)| -> Result<()> {
            for (&d, &w) in docs.iter().zip(ws) {
                let Some(c) = count.get(d as usize) else {
                    bail!("doc id {d} >= num_docs {n}");
                };
                c.fetch_add(1, Ordering::Relaxed);
                max[d as usize].fetch_max(w.to_bits(), Ordering::Relaxed);
            }
            Ok(())
        })?;
    let counts: Vec<u32> = count.into_iter().map(AtomicU32::into_inner).collect();
    let maxima: Vec<f64> = max
        .into_iter()
        .zip(&counts)
        .filter(|&(_, &c)| c > 0)
        .map(|(m, _)| f32::from_bits(m.into_inner()) as f64)
        .collect();
    Ok(PerDoc {
        num_docs: n as u64,
        docs_without_postings: (n - maxima.len()) as u64,
        postings: stats::summarize(counts.iter().map(|&c| c as f64).collect(), &PERCENTILES),
        max_weight: stats::summarize(maxima, &PERCENTILES),
    })
}

fn threshold(sorted: &[f32], mass: &PrefixSum, tau: Option<f64>, thr: f64) -> Threshold {
    let count = sorted.partition_point(|&w| (w as f64) <= thr);
    Threshold {
        tau,
        threshold: thr,
        count: count as u64,
        frac_postings: count as f64 / sorted.len() as f64,
        frac_mass: mass.first(count) / mass.total(),
    }
}

/// Run-length encoding of an ascending slice.
fn value_counts(sorted: &[f32]) -> Vec<ValueCount> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let v = sorted[i];
        let n = sorted[i..].partition_point(|&x| x == v);
        out.push(ValueCount {
            value: v as f64,
            count: n as u64,
            weight_sum: v as f64 * n as f64,
        });
        i += n;
    }
    out
}

/// Computes every global statistic of `idx` (consumed, see module docs).
pub fn analyze(idx: InvertedIndex) -> Result<Analysis> {
    ensure!(idx.num_postings() > 0, "the index has no postings");
    let t0 = Instant::now();
    let (num_docs, num_terms) = (idx.num_docs, idx.num_terms());
    let per_doc = per_doc(&idx)?;
    eprintln!(
        "[global] per-doc statistics at {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    let InvertedIndex {
        offsets,
        docids,
        mut weights,
        ..
    } = idx;
    drop((offsets, docids));
    // Sorting the bit patterns sorts the values (all positive and finite, checked below).
    let bits: &mut [u32] = bytemuck::cast_slice_mut(&mut weights);
    bits.par_sort_unstable();
    ensure!(
        bits[0] > 0 && bits[bits.len() - 1] < f32::INFINITY.to_bits(),
        "index contains zero, negative or non-finite weights"
    );
    eprintln!(
        "[global] weights sorted at {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    let w: &[f32] = &weights;
    let n = w.len();
    let (min, max) = (w[0] as f64, w[n - 1] as f64);
    let mass = PrefixSum::new(w);
    let mean = mass.total() / n as f64;
    let var = stats::par_sum_by(w, |x| (x - mean) * (x - mean)) / n as f64;
    let distinct = 1 + w.par_windows(2).filter(|p| p[0] != p[1]).count() as u64;

    let weight_stats = WeightStats {
        count: n as u64,
        min,
        max,
        mean,
        std: var.sqrt(),
        sum: mass.total(),
        distinct,
        percentiles: percentiles(w, &PERCENTILES),
    };
    let floor = Floor {
        absolute: ABSOLUTE_THRESHOLDS
            .iter()
            .map(|&t| threshold(w, &mass, None, t))
            .collect(),
        relative: RELATIVE_TAUS
            .iter()
            .map(|&tau| threshold(w, &mass, Some(tau), tau * max))
            .collect(),
        count_equal_min: w.partition_point(|&x| x <= w[0]) as u64,
        lowest: LOWEST_FRACTIONS
            .iter()
            .map(|&f| {
                let k = rank_index(f * 100.0, n) + 1;
                Lowest {
                    frac_postings: f,
                    postings: k as u64,
                    max_weight: w[k - 1] as f64,
                    frac_mass: mass.first(k) / mass.total(),
                }
            })
            .collect(),
    };
    let hist_log = histogram_sorted(w, &log_edges(min, max, LOG_BINS), Closed::Left);
    let hist_lin = histogram_sorted(w, &lin_edges(max, LIN_BINS), Closed::Right);
    let values = (distinct <= MAX_DISTINCT_TABLE).then(|| value_counts(w));
    eprintln!("[global] done at {:.1}s", t0.elapsed().as_secs_f64());

    Ok(Analysis {
        num_docs,
        num_terms,
        weights: weight_stats,
        floor,
        per_doc,
        hist_log,
        hist_lin,
        values,
    })
}

#[derive(Serialize)]
struct HistogramFiles {
    log_csv: &'static str,
    log_bins: usize,
    log_convention: &'static str,
    lin_csv: &'static str,
    lin_bins: usize,
    lin_convention: &'static str,
    /// `null` if the index has more than [`MAX_DISTINCT_TABLE`] distinct weights.
    values_csv: Option<&'static str>,
}

#[derive(Serialize)]
struct Report<'a> {
    provenance: &'a Provenance,
    model: &'a str,
    percentile_method: &'static str,
    num_docs: u32,
    num_terms: u32,
    weights: &'a WeightStats,
    floor: &'a Floor,
    per_doc: &'a PerDoc,
    histograms: HistogramFiles,
}

/// Writes `global.json`, `hist_log.csv`, `hist_lin.csv` and (if applicable) `values.csv` to
/// `<results>/<model>/`.
pub fn write(a: &Analysis, results: &Path, model: &str, prov: &Provenance) -> Result<()> {
    let dir = output::model_dir(results, model)?;
    output::write_histogram(&dir.join("hist_log.csv"), &a.hist_log)?;
    output::write_histogram(&dir.join("hist_lin.csv"), &a.hist_lin)?;
    if let Some(values) = &a.values {
        let p = dir.join("values.csv");
        let mut w = output::create(&p)?;
        writeln!(w, "value,count,weight_sum")?;
        for v in values {
            writeln!(w, "{},{},{}", v.value, v.count, v.weight_sum)?;
        }
        w.flush().with_context(|| format!("write {p:?}"))?;
    }
    output::write_json(
        &dir.join("global.json"),
        &Report {
            provenance: prov,
            model,
            percentile_method: "nearest-rank",
            num_docs: a.num_docs,
            num_terms: a.num_terms,
            weights: &a.weights,
            floor: &a.floor,
            per_doc: &a.per_doc,
            histograms: HistogramFiles {
                log_csv: "hist_log.csv",
                log_bins: LOG_BINS,
                log_convention: "[lo, hi), last bin [lo, hi]",
                lin_csv: "hist_lin.csv",
                lin_bins: LIN_BINS,
                lin_convention: "(lo, hi]",
                values_csv: a.values.as_ref().map(|_| "values.csv"),
            },
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::tmp::TempDir;
    use index::{ForwardCsr, invert};

    /// 300 docs over 17 terms with skewed weights, ties, tiny values and some empty docs.
    fn toy() -> (InvertedIndex, Vec<Vec<(u32, f32)>>) {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let docs: Vec<Vec<(u32, f32)>> = (0..300)
            .map(|d| {
                if d % 29 == 0 {
                    return Vec::new();
                }
                (0..17u32)
                    .filter_map(|t| {
                        let r = next();
                        (r % 3 == 0).then(|| {
                            let w = match r % 11 {
                                0 => 6e-8,
                                1 => 1e-3,
                                2 => 0.5,
                                3 => 1.0,
                                _ => ((r >> 20) % 100_000) as f32 / 27_000.0 + 1e-6,
                            };
                            (t, w)
                        })
                    })
                    .collect()
            })
            .collect();
        (invert(&ForwardCsr::from_docs(&docs, 17)), docs)
    }

    #[test]
    fn exact_statistics_match_brute_force() {
        let (idx, docs) = toy();
        let mut all: Vec<f32> = idx.weights.clone();
        all.sort_by(f32::total_cmp);
        let n = all.len();
        let total: f64 = all.iter().map(|&w| w as f64).sum();
        let a = analyze(idx).unwrap();

        let s = &a.weights;
        assert_eq!(s.count, n as u64);
        assert_eq!(s.min, all[0] as f64);
        assert_eq!(s.max, all[n - 1] as f64);
        assert!((s.sum - total).abs() < 1e-8);
        let mean = total / n as f64;
        assert!((s.mean - mean).abs() < 1e-12);
        let var = all.iter().map(|&w| (w as f64 - mean).powi(2)).sum::<f64>() / n as f64;
        assert!((s.std - var.sqrt()).abs() < 1e-12);
        let mut uniq = all.clone();
        uniq.dedup();
        assert_eq!(s.distinct, uniq.len() as u64);
        for p in &s.percentiles {
            // Nearest rank: the smallest value covering at least p% of the postings.
            let need = ((p.p * 1e4).round() as u128 * n as u128).div_ceil(1_000_000);
            assert_eq!(p.value, all[(need.max(1) - 1) as usize] as f64, "p{}", p.p);
        }
        assert_eq!(s.percentiles.len(), PERCENTILES.len());

        // Floor fractions.
        let max = all[n - 1] as f64;
        let thresholds = a.floor.absolute.iter().chain(&a.floor.relative);
        for t in thresholds {
            let below: Vec<f64> = all
                .iter()
                .map(|&w| w as f64)
                .filter(|&w| w <= t.threshold)
                .collect();
            assert_eq!(t.count, below.len() as u64, "thr {}", t.threshold);
            assert!((t.frac_postings - below.len() as f64 / n as f64).abs() < 1e-12);
            assert!((t.frac_mass - below.iter().sum::<f64>() / total).abs() < 1e-12);
            if let Some(tau) = t.tau {
                assert_eq!(t.threshold, tau * max);
            }
        }
        assert_eq!(a.floor.absolute.len(), 11);
        assert_eq!(a.floor.relative.len(), 7);
        assert_eq!(
            a.floor.count_equal_min,
            all.iter().filter(|&&w| w == all[0]).count() as u64
        );
        for l in &a.floor.lowest {
            let k = (l.frac_postings * n as f64).ceil() as usize;
            assert_eq!(l.postings, k as u64);
            assert_eq!(l.max_weight, all[k - 1] as f64);
            let want: f64 = all[..k].iter().map(|&w| w as f64).sum::<f64>() / total;
            assert!((l.frac_mass - want).abs() < 1e-12);
        }

        // Per-document statistics from the original forward rows.
        let mut lens: Vec<f64> = docs.iter().map(|d| d.len() as f64).collect();
        lens.sort_by(f64::total_cmp);
        let mut maxima: Vec<f64> = docs
            .iter()
            .filter_map(|d| d.iter().map(|p| p.1).max_by(f32::total_cmp))
            .map(f64::from)
            .collect();
        maxima.sort_by(f64::total_cmp);
        assert_eq!(
            a.per_doc.docs_without_postings,
            (docs.len() - maxima.len()) as u64
        );
        let p = a.per_doc.postings.as_ref().unwrap();
        assert_eq!(p.percentiles, percentiles(&lens, &PERCENTILES));
        let m = a.per_doc.max_weight.as_ref().unwrap();
        assert_eq!(m.percentiles, percentiles(&maxima, &PERCENTILES));

        // Histograms and the value table account for every posting.
        for h in [&a.hist_log, &a.hist_lin] {
            assert_eq!(h.iter().map(|b| b.count).sum::<u64>(), n as u64);
            assert!((h.iter().map(|b| b.weight_sum).sum::<f64>() - total).abs() < 1e-8);
        }
        assert_eq!(a.hist_log.len(), LOG_BINS);
        assert_eq!(a.hist_lin.len(), LIN_BINS);
        assert_eq!(a.hist_log[0].lo, all[0] as f64);
        assert_eq!(a.hist_lin[0].lo, 0.0);
        assert_eq!(a.hist_lin[LIN_BINS - 1].hi, max);
        let values = a.values.as_ref().unwrap();
        assert_eq!(values.len(), uniq.len());
        assert_eq!(values.iter().map(|v| v.count).sum::<u64>(), n as u64);
    }

    #[test]
    fn independent_of_thread_count_and_writes_files() {
        let dir = TempDir::new("glob");
        let mut outputs = Vec::new();
        for threads in [1, 5] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let out = dir.path().join(format!("t{threads}"));
            pool.install(|| {
                let a = analyze(toy().0).unwrap();
                write(&a, &out, "toy", &Provenance::default()).unwrap();
            });
            let files = ["global.json", "hist_log.csv", "hist_lin.csv", "values.csv"];
            outputs.push(files.map(|f| std::fs::read_to_string(out.join("toy").join(f)).unwrap()));
        }
        assert_eq!(outputs[0], outputs[1]);
        let json: serde_json::Value = serde_json::from_str(&outputs[0][0]).unwrap();
        assert_eq!(json["histograms"]["values_csv"], "values.csv");
        assert!(json["provenance"]["cli_args"].is_array());
        assert!(outputs[0][1].starts_with("bin_lo,bin_hi,count,weight_sum\n"));
        assert_eq!(outputs[0][1].lines().count(), LOG_BINS + 1);
    }

    #[test]
    fn many_distinct_values_skip_the_table_and_bad_input_errors() {
        let docs: Vec<Vec<(u32, f32)>> = (0..5000).map(|d| vec![(0, 1.0 + d as f32)]).collect();
        let a = analyze(invert(&ForwardCsr::from_docs(&docs, 1))).unwrap();
        assert_eq!(a.weights.distinct, 5000);
        assert!(a.values.is_none());
        assert!(analyze(invert(&ForwardCsr::from_docs(&[], 1))).is_err());
        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let idx = InvertedIndex {
                num_docs: 2,
                offsets: vec![0, 2],
                docids: vec![0, 1],
                weights: vec![1.0, bad],
            };
            assert!(analyze(idx).is_err(), "{bad}");
        }
    }
}
