# Phase 1 Spec: Three-Model Diagnostics Profiler

Project root: `/Users/Alex/Projects/Assignments/WSE_Assignments/Final_Project`. Read `AGENTS.md` (the "Cross-Model Diagnostics"
objective), `docs/phase0-spec.md` (existing code conventions), and `results/gate0.md` (index stats) first.

**Goal.** Prof. Suel asked for the experimental question to be answered *before* designing any quantizer:
how do **BM25**, **DeepImpact**, and **SPLADE-v3** differ structurally? This covers impact distributions, the lowest-value
floor, per-term list shape, document expansion, and term upper bounds (MaxScores). The answers drive the codebook
design in Phase 2 and explain why dynamic pruning degrades. This is measurement code: exact, deterministic, and fast
enough to run on the full indexes (1.5B SPLADE postings) in minutes.

## Inputs (already built, raw `f32`, docID = MS MARCO pid)

| Model | Index | Vocab sidecar | Dev Small queries / run |
|---|---|---|---|
| splade | `indexes/splade-v3.f32.rinv` | `.vocab` (wordpieces) | `--format splade-bin data/splade-v3/queries.bin --qids data/splade-v3/queries_ids.npy`, run `runs/splade-v3.f32.dev.trec` |
| deepimpact | `indexes/deepimpact.f32.rinv` | `.vocab` (words) | `--format pretokenized data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz`, run `runs/deepimpact.f32.dev.trec` |
| bm25 | `indexes/bm25-k1_0.82-b_0.68.f32.rinv` | `.vocab` (Porter2 stems) | `--format text data/msmarco/queries.dev.small.tsv`, run `runs/bm25-k1_0.82-b_0.68.dev.trec` |

Reuse the existing loaders: `index::rinv::load`, `Vocab`, the query readers in `ingest`, the BM25 analyzer, and
`common::read_trec_run`. Do not modify Phase 0 semantics. You may add small public helpers if needed. Loading the SPLADE index
takes about 7 s and 12 GB. Each subcommand handles one model at a time, except `compare`, which loads all three (about 19 GB, OK on 32 GB).

## New crate `crates/profiler` + `lsr profile <subcommand>`

Output convention: **small, tracked** summaries go to `results/phase1/<model>/…` (JSON + small CSVs, ≤ ~1 MB each).
**Large** tables go to `artifacts/phase1/<model>/…` (add `artifacts/` to `.gitignore`). Every output JSON records
the exact CLI args, the index path and the build meta, as `AGENTS.md` requires.

### 1. `lsr profile global --index <rinv> --model <name>`
Over **all postings** of the index:
- count, min, max, mean, std, and number of **distinct** weight values (exact; use a sort or a hash over `f32` bits)
- percentiles: 0.1, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9, 99.99, 100. These must be exact; select-nth over a copy is fine. Note that
  SPLADE has 1.5B weights, and 6 GB for a copy is acceptable. A histogram-refinement approach also works if it is exact.
- **Floor analysis**, for two threshold families:
  (a) absolute thresholds `{1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0}`, and
  (b) relative thresholds `τ · global_max` for `τ ∈ {1e-4, 1e-3, 1e-2, 0.02, 0.05, 0.1, 0.2}`.
  For each threshold report the **fraction of postings** with `w ≤ thr` and the **fraction of total weight mass**
  `Σ w` below it. Also report the count of postings equal to the minimum value, and the mass held by the lowest 1% / 10% / 50%
  of postings. Together these show "where the postings are" versus "where the score is".
- Histograms written as CSV `bin_lo,bin_hi,count,weight_sum`:
  (i) **log-spaced**: 200 bins from `min` to `max` (all models), and
  (ii) **linear**: 256 bins from 0 to `max` (all models). DeepImpact is integer-valued, so also write
  (iii) an exact value→count table for models with ≤ 4096 distinct values.
- **Per-doc**: distribution of postings per doc (percentiles) and of the per-doc max weight.
Outputs: `results/phase1/<model>/global.json` plus `hist_log.csv`, `hist_lin.csv` and (if applicable) `values.csv`.

### 2. `lsr profile terms --index <rinv> --model <name> [queries args] [--run <trec>]`
Per term with `df ≥ 1`: `term, df, min, p10, p50, p90, p99, max, mean, sum, max_over_p99, max_over_median, max_over_mean`,
plus **query statistics**: `qf` (number of Dev Small queries containing the term) and `mean_wq` (mean query weight when present).
- Full table → `artifacts/phase1/<model>/terms.csv` (DeepImpact has 3.5M terms; CSV is fine).
- **DF strata summary** → `results/phase1/<model>/df_strata.csv`. Strata are `[1,10), [10,100), [1e2,1e3), [1e3,1e4), [1e4,1e5),
  [1e5,1e6), [1e6,∞)`. For each: #terms, #postings, share of postings, share of query-term occurrences (Σ qf), and the
  median across terms of `max/p99`, `max/median` and `max`.
- **Upper-bound (MaxScore) distribution** → `results/phase1/<model>/maxscore.csv`: percentiles over terms of `max`,
  `max/p99`, `max/median`. Compute these twice: **unweighted** (all terms with df ≥ 100) and **query-weighted**
  (each term weighted by its `qf`). The query-weighted view is the one that matters for pruning.
- **Per-query UB tightness** (if `--run` given) → `results/phase1/<model>/ub_tightness.csv` + summary in JSON:
  for each query, `Σ_t w_q(t)·max_t` (the sum of upper bounds), `s1` (top-1 score from the oracle run), `s10`, `s1000`,
  and the ratios `s10/ΣUB` and `s1000/ΣUB`. Also report, per query, how many query terms have `w_q·max_t < s10`.
  Those are the "non-essential" lists MaxScore could skip if the threshold were known. Summarize with mean and percentiles.
  This is a direct analytical measure of why MaxScore helps less on learned sparse models.
- **Query cost**: per query `Σ_t |I_t|` (the analytical cost from `AGENTS.md`). Report percentiles, and the share of total cost
  contributed by the top-1% / top-10% longest lists touched.

### 3. `lsr profile compare --bm25 <rinv> --deepimpact <rinv> --splade <rinv> --terms kangaroo,dog,... [--strata-sample 5 --seed 42]`
Cross-model **term case studies**. For each requested surface word `w`:
- Resolve `w` per model. BM25 runs the BM25 analyzer (stemmed; a stopword means "absent"). DeepImpact uses an exact vocab
  lookup of the lowercase word. SPLADE uses an exact wordpiece lookup (a whole-word wordpiece if present; otherwise report
  "not a single wordpiece" and skip it).
- Per model: `df`, weight percentiles (min/p50/p90/p99/max), `max/p99`, and the top 10 docs (pid, weight).
- **Expansion analysis, with BM25 as lexical ground truth**: `|L_m|`, `|L_m ∩ L_bm25|`, and the expansion factor `|L_m| / |L_bm25|`.
  Also report the fraction of `L_m` postings in docs that do **not** lexically contain the term (`L_m \ L_bm25`) and the share of
  `L_m`'s weight mass in those expansion postings. Report the weight percentiles separately for lexical vs. expansion
  postings, because expansion postings are hypothesized to be the low-weight floor. Lists are sorted, so use merge
  intersections.
- Default terms: `kangaroo, dog, the, what, cancer, money, python, nyu`, plus `--strata-sample` terms drawn deterministically
  (`--seed`) from the BM25 vocab in each DF stratum among terms that resolve in all three models.
- Write a per-term weight histogram (log bins, separated lexical/expansion) for `kangaroo` and `dog`.
Outputs: `results/phase1/compare/case_studies.json`, `results/phase1/compare/expansion.csv`, and histograms
`results/phase1/compare/hist_<term>_<model>.csv`.

### 4. Plots: `scripts/plot_phase1.py`
Matplotlib, reading only `results/phase1/**`. Save PNGs to `results/phase1/figures/`. Use a consistent color per model
(bm25, deepimpact, splade) and log axes where appropriate.
1. Overlaid global weight distributions per model, as CDFs over the weight normalized by each model's global max (log-x), plus a
   separate panel of "fraction of postings" vs "fraction of weight mass" below a threshold. This is the floor figure.
2. Per-model log-histograms (postings and weight mass on twin axes).
3. Query-weighted MaxScore skew: CDF of `max/p99` and `max/median` across query terms, one line per model.
4. UB tightness: distribution of `s10/ΣUB` per model.
5. DF-strata bars: share of postings vs share of query-term occurrences per stratum per model.
6. Case studies for `kangaroo` / `dog`: lexical vs expansion weight histograms per model.
The script must run with `.venv/bin/python -I scripts/plot_phase1.py`. Add `matplotlib` to `.venv`
(`.venv/bin/pip install matplotlib`) and record the requirements in `scripts/requirements-analysis.txt`.

### 5. `scripts/phase1_profile.sh`
Runs all of the above for the three models and then the plotting script, using `target/release/lsr`. It must be idempotent.

## Engineering requirements
- Same workspace conventions as Phase 0: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`
  green; `#![forbid(unsafe_code)]` in `profiler`; rayon for parallel passes over lists/terms; no extra full copies of the
  index beyond what's stated; deterministic output (sorted keys, fixed seeds).
- Unit tests on a toy index: exact percentiles and floor fractions vs brute force, histogram bin edges, DF strata
  assignment, merge-intersection expansion stats, UB tightness math, and term resolution per model (stopword → absent).
- Do **not** run the full-scale profiling or `scripts/phase1_profile.sh`; the orchestrator will. Bounded smoke tests are OK.
- Do not touch `data/` or `indexes/`. Do not commit.

## Final report
Files created and changed, deviations from this spec and why, commands run with their pass/fail status, and any open questions.
