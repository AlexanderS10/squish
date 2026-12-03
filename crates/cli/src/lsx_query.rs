//! `lsr lsx search` and `lsr lsx bench`: fixed-point exhaustive / MaxScore queries over a
//! verified `.lsx` index (Phase 3 spec §5, §8).
//!
//! * `search` runs a query set in parallel (quality and equivalence runs). With
//!   `--check-against RUN` every query's result must equal the first `k` entries of that exact
//!   integer run (docs, order, scores), or the command fails after writing its report.
//! * `bench` is the single-thread latency protocol: page-touch prefault, an untimed warm-up,
//!   `--passes` timed passes with run-file I/O excluded, then (optionally) a separate counting
//!   pass whose results must equal the timed ones.

use crate::quant::git;
use crate::{QFormat, load_queries};
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, ValueEnum};
use common::{QuerySet, ScoredDoc, peak_rss_bytes, trec};
use index::lsx::{ClipMode, HiIndex, LsxIndex};
use query::lsx_clip::ClipOpts;
use query::lsx_engine::{Algo, QueryOutput, Searcher, check_prefix, prefault, search_all};
use query::lsx_search::Order;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Query algorithm on the command line.
#[derive(Clone, Copy, Debug, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AlgoArg {
    /// Exhaustive TAAT (oracle).
    Exhaustive,
    /// MaxScore DAAT.
    Maxscore,
}

/// MaxScore cursor order on the command line.
#[derive(Clone, Copy, Debug, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OrderArg {
    /// `(ub asc, df desc)`.
    Ub,
    /// `(df desc, ub asc)`.
    Df,
    /// `ub/df` ascending.
    Ubdf,
}

fn algo(a: AlgoArg, o: OrderArg) -> Algo {
    match a {
        AlgoArg::Exhaustive => Algo::Exhaustive,
        AlgoArg::Maxscore => Algo::MaxScore(match o {
            OrderArg::Ub => Order::Ub,
            OrderArg::Df => Order::Df,
            OrderArg::Ubdf => Order::UbDf,
        }),
    }
}

/// Index, query set and algorithm flags shared by `search` and `bench`.
#[derive(Args, Clone)]
pub struct QueryFlags {
    /// Verified `.lsx` index (its `.vocab` sidecar sits next to it).
    #[arg(long)]
    lsx: PathBuf,
    /// Verified clipping sidecar (`.hi`) of `--lsx`: queries run over the clipped layout
    /// (a low and a high cursor per clipped term).
    #[arg(long)]
    hi: Option<PathBuf>,
    /// Threshold priming of MaxScore (clipped layouts only; ignored by exhaustive).
    #[arg(long, requires = "hi")]
    prime: bool,
    /// Query file format.
    #[arg(long, value_enum)]
    format: QFormat,
    /// Query file.
    #[arg(long)]
    queries: PathBuf,
    /// `queries_ids.npy` (required for `splade-bin`).
    #[arg(long)]
    qids: Option<PathBuf>,
    /// Restrict to these qids (one per line; query-set order kept).
    #[arg(long)]
    qid_list: Option<PathBuf>,
    /// Algorithm.
    #[arg(long, value_enum)]
    algo: AlgoArg,
    /// MaxScore cursor order (ignored by exhaustive).
    #[arg(long, value_enum, default_value = "ub")]
    order: OrderArg,
    /// Results per query.
    #[arg(long, default_value_t = 1000)]
    k: usize,
    /// Run name (6th TREC column).
    #[arg(long)]
    run_name: String,
    /// Exact integer run this one must reproduce (first `k` entries per query).
    #[arg(long)]
    check_against: Option<PathBuf>,
    /// Output run file (integer scores).
    #[arg(long)]
    out_run: Option<PathBuf>,
    /// Per-query counters TSV.
    #[arg(long)]
    perquery: Option<PathBuf>,
    /// JSON report.
    #[arg(long)]
    report: Option<PathBuf>,
}

/// `lsr lsx search` flags.
#[derive(Args)]
pub struct SearchArgs {
    #[command(flatten)]
    q: QueryFlags,
    /// Collect algorithm and codec counters (slower; never for latency).
    #[arg(long)]
    count: bool,
}

/// `lsr lsx bench` flags (always one thread).
#[derive(Args)]
pub struct BenchArgs {
    #[command(flatten)]
    q: QueryFlags,
    /// Untimed warm-up queries (cycled from the start of the set).
    #[arg(long, default_value_t = 200)]
    warmup_queries: usize,
    /// Timed passes over the whole set.
    #[arg(long, default_value_t = 2)]
    passes: usize,
    /// Skip the page-touch prefault (not for reported timings).
    #[arg(long)]
    no_prefault: bool,
    /// Skip the separate counting pass.
    #[arg(long)]
    no_counters_pass: bool,
    /// Per-query timings TSV (`qid, pass, micros`).
    #[arg(long)]
    timings: Option<PathBuf>,
}

fn ensure_parent(p: &Path) -> Result<()> {
    if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).with_context(|| format!("create {d:?}"))?;
    }
    Ok(())
}

fn open(q: &QueryFlags) -> Result<(LsxIndex, Option<HiIndex>, QuerySet)> {
    let index = LsxIndex::open_verified(&q.lsx)?;
    let hi =
        q.hi.as_deref()
            .map(|p| HiIndex::open_verified(p, &index))
            .transpose()?;
    let (queries, st) = load_queries(
        q.format,
        &q.queries,
        q.qids.as_deref(),
        q.qid_list.as_deref(),
        &q.lsx,
        index.layout().num_terms,
    )?;
    eprintln!(
        "[lsx] {} queries ({} empty); unknown query terms {}/{}",
        queries.len(),
        queries.num_empty(),
        st.unknown_terms,
        st.total_terms
    );
    Ok((index, hi, queries))
}

/// Writes the run (integer scores) for `outs` in query order.
fn write_run(
    path: &Path,
    queries: &QuerySet,
    tops: &[&[ScoredDoc<u32>]],
    name: &str,
) -> Result<()> {
    ensure_parent(path)?;
    let mut w = BufWriter::new(File::create(path).with_context(|| format!("create {path:?}"))?);
    for (qid, top) in queries.qids.iter().zip(tops) {
        trec::write_trec_run_u32(&mut w, qid, top, name)?;
    }
    w.flush()?;
    Ok(())
}

/// `true` if `a` and `b` name the same file (same device and inode), or the same path after
/// canonicalizing the existing parts. A missing `b` is never the same as an existing `a`.
fn same_file(a: &Path, b: &Path) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(x), Ok(y)) => Ok(x.dev() == y.dev() && x.ino() == y.ino()),
        _ => {
            let canon = |p: &Path| -> Option<PathBuf> {
                let parent = p.parent().filter(|d| !d.as_os_str().is_empty())?;
                Some(std::fs::canonicalize(parent).ok()?.join(p.file_name()?))
            };
            Ok(canon(a).is_some() && canon(a) == canon(b))
        }
    }
}

/// Checks the equivalence-gate paths before any work: the reference must not be (or alias)
/// any output, and the query set must not be empty.
fn check_reference_paths(q: &QueryFlags, queries: &QuerySet) -> Result<()> {
    let Some(path) = &q.check_against else {
        return Ok(());
    };
    ensure!(
        !queries.is_empty(),
        "--check-against with an empty query set would check nothing"
    );
    for out in [&q.out_run, &q.perquery, &q.report].into_iter().flatten() {
        ensure!(
            !same_file(path, out)?,
            "output {out:?} is the --check-against reference {path:?}"
        );
    }
    Ok(())
}

/// The reference run of an equivalence check, read **before** any output is written (so an
/// output path can never overwrite it). Call [`check_reference_paths`] first.
fn load_reference(q: &QueryFlags, queries: &QuerySet) -> Result<Option<RefRun>> {
    check_reference_paths(q, queries)?;
    let Some(path) = &q.check_against else {
        return Ok(None);
    };
    let run = trec::read_trec_run_u32_strict(BufReader::new(
        File::open(path).with_context(|| format!("open {path:?}"))?,
    ))?;
    Ok(Some(RefRun {
        path: path.clone(),
        run: run.into_iter().collect(),
    }))
}

/// A loaded reference run.
struct RefRun {
    path: PathBuf,
    run: HashMap<String, Vec<ScoredDoc<u32>>>,
}

/// Equivalence check against the reference: every query's result must equal the first `k`
/// entries of the reference (a query absent from the run is expected to return nothing).
fn check(
    reference: &RefRun,
    queries: &QuerySet,
    tops: &[&[ScoredDoc<u32>]],
    k: usize,
) -> Equivalence {
    let empty: Vec<ScoredDoc<u32>> = Vec::new();
    let mut bad = 0;
    let mut first = Vec::new();
    for (qid, top) in queries.qids.iter().zip(tops) {
        let want = reference.run.get(qid).unwrap_or(&empty);
        if let Some(m) = check_prefix(top, want, k) {
            bad += 1;
            if first.len() < 10 {
                first.push(format!("qid {qid}: {m}"));
            }
        }
    }
    Equivalence {
        against: reference.path.display().to_string(),
        checked: queries.len(),
        mismatches: bad,
        first,
    }
}

const PERQUERY_HEADER: &str = "qid\tmicros\tcursors\tdropped_zero_ub\tanalytical_cost\torig_cost\t\
ess_postings\tnext_geq_calls\tcandidates\trejected\toffered\tfinal_ne\tdocid_blocks\t\
postings_decoded\tcode_lookups\tcode_blocks\tscale_exp\tlut_clamped\tskipped_terms\t\
clipped_terms\thigh_postings";

fn write_perquery(path: &Path, queries: &QuerySet, outs: &[QueryOutput]) -> Result<()> {
    ensure_parent(path)?;
    let mut w = BufWriter::new(File::create(path).with_context(|| format!("create {path:?}"))?);
    writeln!(w, "{PERQUERY_HEADER}")?;
    for (qid, o) in queries.qids.iter().zip(outs) {
        let s = &o.stats;
        writeln!(
            w,
            "{qid}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            o.micros,
            s.cursors,
            s.dropped_zero_ub,
            s.analytical_cost,
            s.orig_cost,
            s.ess_postings,
            s.next_geq_calls,
            s.candidates,
            s.rejected,
            s.offered,
            s.final_ne,
            s.codec.docid_blocks,
            s.codec.postings_decoded,
            s.codec.code_lookups,
            s.codec.code_blocks,
            o.scale_exp,
            o.lut_clamped,
            o.skipped_terms,
            o.clipped_terms,
            o.high_postings
        )?;
    }
    w.flush()?;
    Ok(())
}

/// Means of the per-query counters.
#[derive(Serialize, Default)]
struct CounterMeans {
    cursors: f64,
    analytical_cost: f64,
    orig_cost: f64,
    ess_postings: f64,
    next_geq_calls: f64,
    candidates: f64,
    rejected: f64,
    offered: f64,
    docid_blocks: f64,
    postings_decoded: f64,
    code_lookups: f64,
    code_blocks: f64,
    final_ne: f64,
    final_ne_share: f64,
    clipped_terms: f64,
    high_postings: f64,
    dropped_zero_ub_total: u64,
    lut_clamped_total: u64,
    skipped_terms_total: u64,
}

fn counter_means(outs: &[QueryOutput]) -> CounterMeans {
    let n = outs.len().max(1) as f64;
    let m = |f: &dyn Fn(&QueryOutput) -> u64| outs.iter().map(f).sum::<u64>() as f64 / n;
    CounterMeans {
        cursors: m(&|o| o.stats.cursors as u64),
        analytical_cost: m(&|o| o.stats.analytical_cost),
        orig_cost: m(&|o| o.stats.orig_cost),
        ess_postings: m(&|o| o.stats.ess_postings),
        next_geq_calls: m(&|o| o.stats.next_geq_calls),
        candidates: m(&|o| o.stats.candidates),
        rejected: m(&|o| o.stats.rejected),
        offered: m(&|o| o.stats.offered),
        docid_blocks: m(&|o| o.stats.codec.docid_blocks),
        postings_decoded: m(&|o| o.stats.codec.postings_decoded),
        code_lookups: m(&|o| o.stats.codec.code_lookups),
        code_blocks: m(&|o| o.stats.codec.code_blocks),
        final_ne: m(&|o| o.stats.final_ne as u64),
        final_ne_share: outs
            .iter()
            .filter(|o| o.stats.cursors > 0)
            .map(|o| o.stats.final_ne as f64 / o.stats.cursors as f64)
            .sum::<f64>()
            / outs.iter().filter(|o| o.stats.cursors > 0).count().max(1) as f64,
        clipped_terms: m(&|o| o.clipped_terms as u64),
        high_postings: m(&|o| o.high_postings),
        dropped_zero_ub_total: outs.iter().map(|o| o.stats.dropped_zero_ub as u64).sum(),
        lut_clamped_total: outs.iter().map(|o| o.lut_clamped as u64).sum(),
        skipped_terms_total: outs.iter().map(|o| o.skipped_terms as u64).sum(),
    }
}

/// Latency summary of one pass, in milliseconds.
#[derive(Serialize)]
struct Latency {
    queries: usize,
    total_s: f64,
    mean_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
}

fn latency(micros: &[u64]) -> Latency {
    let mut v: Vec<u64> = micros.to_vec();
    v.sort_unstable();
    let q = |p: f64| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        // Nearest-rank percentile.
        let r = ((p * v.len() as f64).ceil() as usize).clamp(1, v.len());
        v[r - 1] as f64 / 1e3
    };
    let total: u64 = v.iter().sum();
    Latency {
        queries: v.len(),
        total_s: total as f64 / 1e6,
        mean_ms: total as f64 / 1e3 / v.len().max(1) as f64,
        median_ms: q(0.5),
        p95_ms: q(0.95),
        p99_ms: q(0.99),
        max_ms: v.last().map_or(0.0, |&x| x as f64 / 1e3),
    }
}

#[derive(Serialize)]
struct Equivalence {
    against: String,
    checked: usize,
    mismatches: usize,
    first: Vec<String>,
}

#[derive(Serialize)]
struct Common<'a> {
    argv: Vec<String>,
    git_commit: Option<String>,
    git_dirty: Option<bool>,
    lsx: String,
    hi: Option<String>,
    prime: bool,
    clip: Option<ClipReport>,
    queries: String,
    qid_list: Option<String>,
    format: QFormat,
    algo: AlgoArg,
    order: Option<OrderArg>,
    k: usize,
    run_name: &'a str,
    num_queries: usize,
    peak_rss_bytes: u64,
}

fn common<'a>(q: &'a QueryFlags, n: usize, clip: Option<ClipReport>) -> Common<'a> {
    Common {
        argv: std::env::args().collect(),
        git_commit: git(&["rev-parse", "HEAD"]),
        git_dirty: git(&["status", "--porcelain"]).map(|s| !s.is_empty()),
        lsx: q.lsx.display().to_string(),
        hi: q.hi.as_ref().map(|p| p.display().to_string()),
        // Priming prunes MaxScore over a clipped layout only; exhaustive runs never read it.
        prime: q.prime && q.hi.is_some() && matches!(q.algo, AlgoArg::Maxscore),
        clip,
        queries: q.queries.display().to_string(),
        qid_list: q.qid_list.as_ref().map(|p| p.display().to_string()),
        format: q.format,
        algo: q.algo,
        order: matches!(q.algo, AlgoArg::Maxscore).then_some(q.order),
        k: q.k,
        run_name: &q.run_name,
        num_queries: n,
        peak_rss_bytes: peak_rss_bytes(),
    }
}

/// Sidecar facts and the `UB_low / UB_orig` distribution over this query set's clipped
/// query-term occurrences (spec §6), reported with every clipped run.
#[derive(Serialize)]
struct ClipReport {
    mode: ClipMode,
    clip_p: u32,
    l_min: u32,
    high_bits: u8,
    clipped_terms_in_index: u32,
    sidecar_bytes: u64,
    /// Query-term occurrences (repeats counted) whose term is clipped.
    clipped_occurrences: usize,
    /// Median `UB_low / UB_orig` over those occurrences (0 if none).
    ub_ratio_median: f64,
    /// Mean `UB_low / UB_orig` over those occurrences (0 if none).
    ub_ratio_mean: f64,
}

/// `UB_low / UB_orig` per clipped query-term occurrence: setting A, `cap / max` (both base
/// codebook points); setting B, the low list's reconstructed maximum over `cap + R`.
fn clip_report(index: &LsxIndex, hi: &HiIndex, queries: &QuerySet) -> ClipReport {
    let mut ratios = Vec::new();
    for terms in &queries.terms {
        for &(t, _) in terms {
            let (Some(h), Some(l)) = (hi.list(t), index.list(t)) else {
                continue;
            };
            let (cap, max) = (f64::from(h.cap_value), f64::from(h.max_value));
            ratios.push(match hi.mode() {
                ClipMode::A => cap / max,
                ClipMode::B => f64::from(l.max_value) / (cap + max),
            });
        }
    }
    ratios.sort_by(f64::total_cmp);
    ClipReport {
        mode: hi.mode(),
        clip_p: hi.clip_p(),
        l_min: hi.l_min(),
        high_bits: hi.b_high(),
        clipped_terms_in_index: hi.num_clipped(),
        sidecar_bytes: hi.component_bytes().file_len(),
        clipped_occurrences: ratios.len(),
        ub_ratio_median: median_sorted(&ratios),
        ub_ratio_mean: ratios.iter().sum::<f64>() / ratios.len().max(1) as f64,
    }
}

/// Median of an ascending sample: the middle value, or the mean of the two middle values for an
/// even count (0 if empty).
fn median_sorted(sorted: &[f64]) -> f64 {
    match sorted.len() {
        0 => 0.0,
        n if n % 2 == 1 => sorted[n / 2],
        n => (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0,
    }
}

fn write_report(path: Option<&Path>, value: &impl Serialize) -> Result<()> {
    let json = serde_json::to_string_pretty(value)?;
    println!("{json}");
    if let Some(p) = path {
        ensure_parent(p)?;
        std::fs::write(p, &json).with_context(|| format!("write {p:?}"))?;
    }
    Ok(())
}

/// Finishes a run: equivalence check (against the reference loaded before any output was
/// written), then the optional run file and per-query counters.
fn finish(
    q: &QueryFlags,
    queries: &QuerySet,
    outs: &[QueryOutput],
    reference: Option<&RefRun>,
) -> Result<Option<Equivalence>> {
    let tops: Vec<&[ScoredDoc<u32>]> = outs.iter().map(|o| o.top.as_slice()).collect();
    let eq = reference.map(|r| check(r, queries, &tops, q.k));
    if let Some(p) = &q.out_run {
        write_run(p, queries, &tops, &q.run_name)?;
    }
    if let Some(p) = &q.perquery {
        write_perquery(p, queries, outs)?;
    }
    Ok(eq)
}

fn fail_on_mismatch(eq: &Option<Equivalence>) -> Result<()> {
    if let Some(e) = eq
        && e.mismatches > 0
    {
        bail!(
            "equivalence FAILED: {} of {} queries differ from {} (first: {:?})",
            e.mismatches,
            e.checked,
            e.against,
            e.first
        );
    }
    Ok(())
}

/// `lsr lsx search`.
pub fn search(a: SearchArgs) -> Result<()> {
    let (index, hi, queries) = open(&a.q)?;
    let reference = load_reference(&a.q, &queries)?;
    // Threads: the global `lsr --threads N` flag configures rayon's global pool.
    let algo = algo(a.q.algo, a.q.order);
    let clip = hi.as_ref().map(|hi| ClipOpts {
        hi,
        prime: a.q.prime,
    });
    let t = Instant::now();
    let outs = if a.count {
        search_all::<true>(&index, &queries, algo, a.q.k, clip)
    } else {
        search_all::<false>(&index, &queries, algo, a.q.k, clip)
    }?;
    let wall_s = t.elapsed().as_secs_f64();
    let eq = finish(&a.q, &queries, &outs, reference.as_ref())?;
    #[derive(Serialize)]
    struct Report<'a> {
        #[serde(flatten)]
        common: Common<'a>,
        threads: usize,
        counted: bool,
        wall_s: f64,
        worker_latency: Latency,
        counters: CounterMeans,
        equivalence: &'a Option<Equivalence>,
    }
    let micros: Vec<u64> = outs.iter().map(|o| o.micros).collect();
    write_report(
        a.q.report.as_deref(),
        &Report {
            common: common(
                &a.q,
                queries.len(),
                hi.as_ref().map(|h| clip_report(&index, h, &queries)),
            ),
            threads: rayon::current_num_threads(),
            counted: a.count,
            wall_s,
            worker_latency: latency(&micros),
            counters: counter_means(&outs),
            equivalence: &eq,
        },
    )?;
    fail_on_mismatch(&eq)
}

/// `lsr lsx bench` (single thread).
pub fn bench(a: BenchArgs) -> Result<()> {
    ensure!(a.passes >= 1, "--passes must be >= 1");
    let (index, hi, queries) = open(&a.q)?;
    ensure!(!queries.is_empty(), "no queries");
    let clip = hi.as_ref().map(|hi| ClipOpts {
        hi,
        prime: a.q.prime,
    });
    check_reference_paths(&a.q, &queries)?;
    let algo = algo(a.q.algo, a.q.order);
    let t_pf = Instant::now();
    let checksum = if a.no_prefault {
        0
    } else {
        prefault(index.as_bytes()).wrapping_add(hi.as_ref().map_or(0, |h| prefault(h.as_bytes())))
    };
    let prefault_s = t_pf.elapsed().as_secs_f64();
    let mut searcher = Searcher::<false>::with_clip(&index, clip);
    for i in 0..a.warmup_queries {
        let terms = &queries.terms[i % queries.len()];
        std::hint::black_box(searcher.run(terms, algo, a.q.k)?);
    }
    let mut passes: Vec<Vec<u64>> = Vec::with_capacity(a.passes);
    let mut last: Vec<QueryOutput> = Vec::new();
    for _ in 0..a.passes {
        let mut outs = Vec::with_capacity(queries.len());
        for terms in &queries.terms {
            outs.push(searcher.run(terms, algo, a.q.k)?);
        }
        passes.push(outs.iter().map(|o| o.micros).collect());
        if let Some(prev) = (!last.is_empty()).then_some(&last) {
            for (x, y) in prev.iter().zip(&outs) {
                ensure!(x.top == y.top, "results differ between timed passes");
            }
        }
        last = outs;
    }
    // Serving footprint: sampled right after the timed passes, before the counting pass and the
    // reference run are loaded.
    let serving_peak_rss_bytes = peak_rss_bytes();
    drop(searcher);
    let reference = load_reference(&a.q, &queries)?;
    // Counting pass (separate, so that counters never perturb timings); results must agree.
    let counted = if a.no_counters_pass {
        None
    } else {
        let mut cs = Searcher::<true>::with_clip(&index, clip);
        let mut outs = Vec::with_capacity(queries.len());
        for (terms, timed) in queries.terms.iter().zip(&last) {
            let mut o = cs.run(terms, algo, a.q.k)?;
            ensure!(
                o.top == timed.top,
                "counting pass results differ from the timed pass"
            );
            // The per-query file reports the last *timed* pass's latency, never the
            // instrumented one (counters come from this pass, timings from the timed one).
            o.micros = timed.micros;
            outs.push(o);
        }
        Some(outs)
    };
    let for_files = counted.as_deref().unwrap_or(&last);
    let eq = finish(&a.q, &queries, for_files, reference.as_ref())?;
    if let Some(p) = &a.timings {
        ensure_parent(p)?;
        let mut w = BufWriter::new(File::create(p).with_context(|| format!("create {p:?}"))?);
        writeln!(w, "qid\tpass\tmicros")?;
        for (pi, pass) in passes.iter().enumerate() {
            for (qid, us) in queries.qids.iter().zip(pass) {
                writeln!(w, "{qid}\t{}\t{us}", pi + 1)?;
            }
        }
        w.flush()?;
    }
    let lats: Vec<Latency> = passes.iter().map(|p| latency(p)).collect();
    let means: Vec<f64> = lats.iter().map(|l| l.mean_ms).collect();
    let lo = means.iter().copied().fold(f64::INFINITY, f64::min);
    let top = means.iter().copied().fold(0.0, f64::max);
    let spread = if lo > 0.0 { (top - lo) / lo } else { 0.0 };
    if spread > 0.03 {
        eprintln!(
            "[bench] WARNING: pass means differ by {:.1}% (> 3%): timings may be unstable \
             (thermal throttling or background load); pass means {means:?} ms",
            spread * 100.0
        );
    }
    #[derive(Serialize)]
    struct Report<'a> {
        #[serde(flatten)]
        common: Common<'a>,
        threads: usize,
        prefault: bool,
        prefault_s: f64,
        prefault_checksum: u64,
        warmup_queries: usize,
        passes: Vec<Latency>,
        /// (max − min) / min of the passes' mean latencies.
        pass_mean_spread_rel: f64,
        /// Peak RSS sampled right after the timed passes (the reported `peak_rss_bytes` also
        /// covers the counting pass and the reference run).
        serving_peak_rss_bytes: u64,
        /// Coefficient of variation (population std / mean) of the passes' mean latencies.
        pass_mean_cv: f64,
        /// Median over queries of |t_pass2 − t_pass1| / t_pass1 (first two passes).
        per_query_rel_diff_median: Option<f64>,
        counters: Option<CounterMeans>,
        equivalence: &'a Option<Equivalence>,
        lut_scale_exps: BTreeMap<i32, usize>,
    }
    let mut exps: BTreeMap<i32, usize> = BTreeMap::new();
    for o in &last {
        *exps.entry(o.scale_exp).or_default() += 1;
    }
    write_report(
        a.q.report.as_deref(),
        &Report {
            common: common(
                &a.q,
                queries.len(),
                hi.as_ref().map(|h| clip_report(&index, h, &queries)),
            ),
            threads: 1,
            prefault: !a.no_prefault,
            prefault_s,
            prefault_checksum: checksum,
            warmup_queries: a.warmup_queries,
            passes: lats,
            pass_mean_spread_rel: spread,
            serving_peak_rss_bytes,
            pass_mean_cv: {
                let m = means.iter().sum::<f64>() / means.len() as f64;
                let var = means.iter().map(|x| (x - m).powi(2)).sum::<f64>() / means.len() as f64;
                if m > 0.0 { var.sqrt() / m } else { 0.0 }
            },
            per_query_rel_diff_median: (passes.len() >= 2).then(|| {
                let mut d: Vec<f64> = passes[0]
                    .iter()
                    .zip(&passes[1])
                    .map(|(&x, &y)| (y as f64 - x as f64).abs() / (x.max(1) as f64))
                    .collect();
                d.sort_by(f64::total_cmp);
                d[d.len() / 2]
            }),
            counters: counted.as_deref().map(counter_means),
            equivalence: &eq,
            lut_scale_exps: exps,
        },
    )?;
    fail_on_mismatch(&eq)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_an_even_sample_is_the_mean_of_the_middle_two() {
        assert_eq!(median_sorted(&[]), 0.0);
        assert_eq!(median_sorted(&[3.0]), 3.0);
        assert_eq!(median_sorted(&[1.0, 2.0, 9.0]), 2.0);
        assert_eq!(median_sorted(&[1.0, 2.0, 4.0, 9.0]), 3.0);
        assert_eq!(median_sorted(&[0.25, 0.75]), 0.5);
    }

    #[test]
    fn latency_uses_nearest_rank_percentiles() {
        let micros: Vec<u64> = (1..=100).map(|i| i * 1000).collect();
        let l = latency(&micros);
        assert_eq!(l.queries, 100);
        assert_eq!(l.median_ms, 50.0);
        assert_eq!(l.p95_ms, 95.0);
        assert_eq!(l.p99_ms, 99.0);
        assert_eq!(l.max_ms, 100.0);
        assert!((l.mean_ms - 50.5).abs() < 1e-12);
        let one = latency(&[7000]);
        assert_eq!((one.median_ms, one.p99_ms), (7.0, 7.0));
    }

    #[test]
    fn check_compares_prefixes_and_treats_missing_qids_as_empty() {
        let mut qs = QuerySet::new();
        qs.push("a", [(1, 1.0)]);
        qs.push("b", [(1, 1.0)]);
        let sd = |doc, score| ScoredDoc { doc, score };
        let mut run = HashMap::new();
        run.insert("a".to_string(), vec![sd(5, 9u32), sd(3, 8)]);
        let r = RefRun {
            path: PathBuf::from("ref"),
            run,
        };
        let a1 = [sd(5, 9u32)];
        let ok = check(&r, &qs, &[&a1, &[]], 1);
        assert_eq!((ok.checked, ok.mismatches), (2, 0));
        let bad = check(&r, &qs, &[&a1, &a1], 1);
        assert_eq!(bad.mismatches, 1);
        let deep = check(&r, &qs, &[&a1, &[]], 2);
        assert_eq!(deep.mismatches, 1, "k = 2 needs both reference entries");
    }

    #[test]
    fn same_file_detects_aliases() {
        let dir = common::tmp::TempDir::new("lsxq-alias");
        let a = dir.path().join("a.trec");
        std::fs::write(&a, "x").unwrap();
        let link = dir.path().join("link.trec");
        std::fs::hard_link(&a, &link).unwrap();
        assert!(same_file(&a, &a).unwrap());
        assert!(same_file(&a, &link).unwrap());
        assert!(same_file(&a, &dir.path().join(".").join("a.trec")).unwrap());
        assert!(!same_file(&a, &dir.path().join("b.trec")).unwrap());
    }
}
