# Phase 2 Spec — Impact Quantization Sweep (b ∈ {8, 6, 5, 4, 3})

*Revision 2. It folds in the Sol (GPT-6.2) and Neon (Gemini 4) spec reviews; see §11 for the change log.*

Project root: `/Users/Alex/Projects/Assignments/WSE_Assignments/Final_Project`. Read `AGENTS.md`, `PLAN.md`,
`DATA.md`, `results/phase1.md`, `docs/phase0-spec.md` first. Branch `phase2-quantization`. Machine: 6 cores /
12 threads, 32 GB RAM. Rust edition 2024; same allowed dependencies as Phase 0 (no new crates).

**Goal.** For SPLADE-v3, DeepImpact and BM25 (k1=0.9, b=0.4), quantize each posting impact to a `b`-bit code with a
family of codebooks, score queries via a per-query `LUT[t][code] = w_q[t] * codebook[t][code]`, and record:
- quality: MRR@10 (Dev Small), nDCG@10 and MRR@10 (`-l 2`) on DL19/20, and R@1000;
- fidelity: Overlap@10/@1000 against the exact native-weight oracle;
- reconstruction error and clamp saturation;
- exact space in bits/posting, computed from 128-posting block statistics.

Every config is reported, including negative results. Hyperparameters (floor percentile `q`, k-means exponent `p`)
are selected **only on a Train tuning set** (§7).

---

## 1. Reference grids (Phase 1)

"Unquantized" means each model's **native grid**, not 32-bit floats:

| Model | Native distinct values | Native fixed width | Range |
|---|---:|---:|---|
| SPLADE-v3 | 20,700 (fp16 → `log1p`) | ⌈log₂ 20,700⌉ = 15 bits | 5.96e-8 (fp16 subnormal artifact) .. 3.70 |
| DeepImpact | 256 (integers 1..256) | 8 bits | 1 .. 256 |
| BM25 0.9/0.4 | computed at load (≈ 3.6M) | ⌈log₂ distinct⌉ (≈ 22) | 0.340 .. 14.81 |

- The **identity** slot (exact native value; this is *not* a `u8` codebook) is the oracle. Its runs must reproduce
  the stored f32 oracle runs exactly (§5.3).
- Native widths are always computed from the loaded global distinct count, never hard-coded.

## 2. Crate layout

- `crates/index/src/grid.rs` — `GridIndex` (§3).
- **New `crates/quantize`** (`#![forbid(unsafe_code)]`; depends on `common`, `index`, `serde`, `rayon`,
  `rustc-hash`, `anyhow`):
  - `hist.rs`: global histogram and per-term counts;
  - `codebook.rs`: `Codebook`, encoding, threshold rounding;
  - `fit.rs`: the families in §4;
  - `config.rs`: `QuantConfig`, `TermCodebooks`;
  - `error.rs`: reconstruction and saturation statistics;
  - `space.rs`: bits/posting accounting.
- `crates/query/src/topk.rs` — the existing heap top-k, moved out of `search.rs` and shared by **both** scorers
  (§5).
- `crates/query/src/batch.rs` — the K-slot batched LUT scorer, plus the reference scorer `score_codes` (§5).
- `crates/cli/src/quant.rs` — `lsr quant sweep` (§6). `lsr search` gains `--qid-list` (§6.2).

## 3. `GridIndex` (native-grid representation)

```rust
pub struct GridIndex {
    pub num_docs: u32,
    pub offsets: Vec<u64>,        // V+1, same as InvertedIndex
    pub docids: Vec<DocId>,
    pub levels: Vec<u16>,         // per posting: index into the term's local value table
    pub value_offsets: Vec<u64>,  // V+1; term t owns values[value_offsets[t]..value_offsets[t+1]]
    pub values: Vec<f32>,         // per term: sorted strictly ascending distinct weights of its list
}
```

- **Build** (`GridIndex::from_inverted(InvertedIndex) -> Result<GridIndex>`, consuming its input, parallel
  over terms):
  - copy the list's weights, sort them with `f32::total_cmp` and dedup by bit pattern;
  - each posting's level is a binary search into that table;
  - drop the f32 `weights` once the levels are built.
  - **Error** if any term has more than 65,536 distinct values (Sol checked all 818 BM25 lists that could exceed
    this; none do), or if any value is not finite and positive.
- **Accessors:** `list(t) -> (&[DocId], &[u16])` and `term_values(t) -> &[f32]`.
- **Invariant (tested):** `values_t[level] == original weight`, bit for bit, for every posting.
- **Per-term counts:** `term_counts: Vec<u32>`, parallel to `values`, holds each value's posting count within its
  term (df ≤ 8.84M < u32::MAX). It is built in `quantize::hist` from the levels and lives only through fitting and
  statistics (§6.1).

## 4. Codebooks

### 4.1 Representation and encoding (shared by every family)

```rust
pub struct Codebook { pub points: Vec<f32>, pub thresholds: Vec<f32> }
// 1 <= points.len() <= 2^b; points strictly increasing, finite, > 0;
// thresholds.len() == points.len() - 1, STRICTLY increasing, points[i] < thresholds[i] <= points[i+1].
pub fn encode(&self, w: f32) -> u8 { self.thresholds.partition_point(|&t| t <= w) as u8 }
pub fn decode(&self, c: u8) -> f32 { self.points[c as usize] }
```

- **Threshold rounding (fixes a real losslessness bug).** A threshold is the **smallest f32 `t` at or above the exact
  boundary of the two adjacent stored points `lo < hi`**: arithmetic `2t ≥ lo + hi`, geometric `t² ≥ lo·hi`.
  - The f64 midpoint (`let t = m as f32; if (t as f64) < m { t.next_up() } else { t }`) is only the starting guess.
  - It is then corrected with exact f64 tests: `2t − hi ≥ lo` (exact by Sterbenz when `t ≥ hi/2`) and
    `t·t ≥ lo·hi` (products of two f32s are exact in f64); `t` moves up while the test fails and down while the
    predecessor still passes.
  - Reason: for far-apart points the f64 midpoint loses `lo` (`(2^-60 + 2.0)/2 == 1.0`), which would send `1.0` to
    the upper code.
  - With encoding rule `t ≤ w` (ties go up), `encode` is then exact against the true boundary for every f32 `w`.
  - Under round-to-nearest, the midpoint of `1.0` and `1.0.next_up()` would round to `1.0` and send `1.0` to the
    upper code.
- **Point rounding.** Points are rounded to nearest f32. If two adjacent points collapse to the same f32, merge
  their cells, recompute the merged point and record `points_merged`.
- **All 2^b codes are strictly positive values.** Zero weights never appear in the lists.
- **The codebook may have fewer than 2^b points.** Record `points_used`.
- **Lossless cases:** only `kmeans` and `quantile` with `|H| ≤ n` (exact grid fallback: points are the distinct
  values), and `lin-raw` at b=8 on the integers 1..256. Every other family is lossy even when `|H| ≤ n`.
- `Codebook::validate()` checks every invariant, and every fitter calls it.
- **Quantile thresholds cannot be derived from its points.** Fitting artifacts store both points and thresholds.
  The search index needs only the points, because encoding happens offline (§8).

### 4.2 Families

`n = 2^b`. `H` is a sorted histogram `(v_i, c_i)`, `N = Σ c_i`. `max`/`min` are over `H`.

**Floor `f(q)`:**
- `q > 0` (in percent): `f(q) = v_k` for the smallest `k` with cumulative count ≥ `ceil(q·N/100)`, computed in
  integer arithmetic.
- `q = 0`: `f(0) = min`.

| id | Points | Thresholds (exact boundary `m`) | Notes |
|---|---|---|---|
| `lin-raw` | `r_i = (i+1)·max/n`, with `r_{n−1} := max` exactly | arithmetic midpoints | "lazy" scale-by-max. Error ≤ Δ/2 on `[Δ/2, max]`. |
| `lin-floor(q)` | `r_i = f + i·(max−f)/(n−1)`, `r_0 := f`, `r_{n−1} := max` | arithmetic midpoints | w < f saturates to code 0 |
| `log(q)` | `r_i = f·(max/f)^{i/(n−1)}`, `r_0 := f`, `r_{n−1} := max` | geometric midpoints `√(r_i r_{i+1})` | w < f saturates. `q=0` is the native min (negative control). |
| `kmeans(p)` | weighted Lloyd, weight `c·w^p` | arithmetic midpoints | p ∈ {0, 1, 2}; p=0 is plain Lloyd-Max (control) |
| `quantile` | count-weighted mean of each cell | first value of the next cell | equal-count cells (control) |

- `q ∈ {0, 0.1, 1, 5, 10, 25}` %. The SPLADE floors are then ≈ 5.96e-8, 7.2e-4, 7.2e-3, 0.037, 0.075 and 0.197.
  The DeepImpact floors are 1, 1, 6, 13, 18 and 30.
  - Configs that yield a bit-identical `TermCodebooks` to an earlier config are flagged `duplicate_of` and still run.
- **`f ≥ max`** (degenerate): a single point at `max`. Record it.
- **Subnormal `lin-raw`:** raw points that round to `0.0` in f32 are folded into the first positive point and counted
  in `points_merged`.

**Cell cutting (shared by quantile cells and the k-means init).** Given per-entry weights `u_i` with total `U`:
- for `j = 1..n−1`, let `e_j` be the smallest index with `(Σ_{i≤e_j} u_i) · n ≥ j · U`, compared exactly (u128
  for counts; for real-valued k-means weights, f64 with Neumaier-summed, monotone prefix sums);
- `e_j` is the **inclusive end** of cell `j−1`, and the next cell starts at `e_j + 1`;
- drop cuts with `e_j + 1 ≥ |H|`, then dedup;
- the cells are non-empty contiguous index ranges, and there are at most n of them.
- If `|H| ≤ n`: use the exact grid instead.

**k-means (deterministic, stored-codebook Lloyd):** the iteration runs on the representation that is stored, so
"converged" means a fixed point of the stored encoder.
- **Init:** cell cutting with `u_i = c_i v_i^p`, on **Neumaier-compensated prefix sums forced monotone
  non-decreasing** (Kahan prefix sums can decrease). If fewer than `min(n, |H|)` cells result, force `n' = min(n, |H|)`
  cells with starts `s_j`. Forward clamp `s_j = max(s_j, s_{j−1}+1)`, then backward clamp
  `s_j = min(s_j, s_{j+1}−1)`, with `s_0 = 0` and `s_{n'} = |H|`. This is the only use of prefix sums.
- **`p ∈ {0, 1, 2}`** (anything else is rejected by `fit` and `QuantConfig::validate`); the weights `c·v^p` must be
  finite and positive.
- **Lloyd step** (one iteration, cells = contiguous index ranges of `H`):
  1. point of each cell = its weighted centroid `Σ c v^{p+1} / Σ c v^p`, computed in f64 by **direct Neumaier
     (compensated) summation over the cell** (no prefix-sum differences, which cancel catastrophically), clamped into
     the cell's value range and rounded to the nearest f32. A cell whose `(lo, hi)` range is unchanged since the
     previous step reuses its point (bitwise identical to recomputing it);
  2. cells whose rounded points coincide are merged (defensive; counted in `points_merged`);
  3. codebook = `Codebook::from_points(points, arithmetic)`: thresholds are the exactly rounded-up midpoints of the
     **stored** points (§4.1);
  4. new cells = **encode `H` with that codebook** (`partition_point(v < t)`, so `v ≥ t` goes up).
- **Empty-cell repair** (applied to the new cells; `repairs` counts them): while any cell is empty:
  - delete that cell;
  - split the cell with the largest directly computed SSE `Σ c v^p (v − r)²` among cells with ≥ 2 entries
    (ties go to the lower index) at its weighted-median index, clamped so both halves are non-empty;
  - SSEs are cached per cell; only the two halves of a split are recomputed.
  - Repair steps are excluded from the monotone-distortion property, which is tested on plain f64 Lloyd steps
    (f64 centroids and midpoint reassignment) only, because the f32-rounded stored step may rise by rounding.
- **Stop** after a step in which the cells are unchanged **and no repair happened in that step**
  (`converged = true`); the returned codebook is then the one whose encoder reproduces the cells whose centroids are
  its points (tested: every stored point equals the f32-rounded centroid of its encoded cell). After 1,000 steps the
  codebook of the last step, validated like any other, is returned with `converged = false`. Record `iters`.
- **Recorded distortion** (`Σ c v^p (v − decode(encode(v)))²`) is computed by **encoding `H` with the stored
  codebook**, directly and not from prefix-sum expansions.

**Quantile:** cell cutting with `u_i = c_i`, points = count-weighted mean of each cell, threshold `m_j` = the first
value of cell `j` (stored exactly; it is already an f32). If `|H| ≤ n`, use the exact grid. Record `points_used`.

### 4.3 Scope: global vs per-term

- **`global`:** one codebook fitted to the global histogram.
- **`per-term` (`*-pt`), hybrid rule fixed in advance:** term `t` gets its own codebook, fitted to its list's
  histogram, iff `df_t ≥ 256·2^b`. Every other term uses the **global** codebook of the same family and params.
  - `lin-pt` is `lin-raw` with the per-term max `max_t` for eligible terms.
  - Why hybrid: DeepImpact has 3.5M terms, so pure per-term 4-bit codebooks would cost ≈ 2.9 bits/posting.
- **Eligibility depends on b,** from df ≥ 65,536 at b=8 to df ≥ 2,048 at b=3. So the hybrid curve varies precision
  *and* coverage together. To separate them:
  - **`kmeans-pt-p1-fx`** uses a **fixed** eligible set, `df_t ≥ 65,536`, at every b. p=1 is fixed a priori.
  - Record, per config:
    - `pt_codebooks`;
    - `pt_posting_coverage` (corpus share of postings in eligible lists);
    - `pt_query_coverage` (share of postings visited by Train-tune queries that fall in eligible lists; Train
      only, to stay leakage-safe).
- **Representation** (sparse; the dense `Vec<Option<Codebook>>` would cost about 4 GB on DeepImpact):

```rust
pub struct TermCodebooks { pub global: Codebook, pub local: FxHashMap<TermId, Codebook> }
impl TermCodebooks { pub fn get(&self, t: TermId) -> &Codebook } // local.get(&t).unwrap_or(&global)
```

### 4.4 Config grid (per model): 110 configs + identity

| Family | Variants | × b ∈ {8, 6, 5, 4, 3} |
|---|---|---:|
| `lin-raw` | 1 | 5 |
| `lin-floor-q{q}` | q ∈ {0.1, 1, 5, 10, 25} | 25 |
| `log-q{q}` | q ∈ {0, 0.1, 1, 5, 10, 25} | 30 |
| `kmeans-p{p}` | p ∈ {0, 1, 2} | 15 |
| `quantile` | 1 | 5 |
| `lin-pt` | 1 | 5 |
| `kmeans-pt-p{p}` | p ∈ {0, 1, 2} | 15 |
| `kmeans-pt-p1-fx` | fixed eligible set (df ≥ 65,536) | 5 |
| `quantile-pt` | 1 | 5 |

- Config ids look like `log-q1-b4` and `kmeans-pt-p2-b3`.
- The grid lives in a tracked JSON file, `scripts/phase2_configs.json`, generated by
  `scripts/phase2_make_configs.py`.
- Each config is `{"id", "family", "b", "q"?, "p"?, "scope", "pt_min_df"?}`. `pt_min_df` defaults to `256·2^b`;
  the `fx` family sets 65,536.

## 5. Scoring

### 5.0 Shared semantics (the oracle's, to be reproduced exactly)

- Query terms are processed in the stored `QuerySet` order (ascending TermId). Ids `≥ V` are skipped.
- Each contribution is a separately rounded f32 product `w_q * r`, added to an f32 accumulator.
- Only docs with final score `> 0` compete. `k = 0` returns empty but still resets state.
- A query with no visited postings returns empty.
- Top-k uses `query::topk`, the refactored heap from `search.rs` (unchanged logic). It ranks by `rank_cmp`, so
  equal scores at the cutoff resolve by descending docno string.
- The result is the k best docs under a strict total order, so it does not depend on the order in which candidate
  docs are offered.
- `exhaustive_search` must still reproduce the stored oracle runs (regression test on the toy data, plus a DL19
  pilot).

### 5.1 Reference scorer (tests and spot checks)

`score_codes(docids, codes: &[u8], offsets, cbs: &TermCodebooks, queries, k)`:
- materialize the codes;
- build `LUT[t][c] = w_q · cb_t.points[c]`;
- accumulate TAAT into a dense f32 accumulator;
- take the top-k via `topk`.

### 5.2 Batched native-grid scorer (sweeps)

`grid_batch_search::<K>(grid, slots: &[Slot; K], queries, k) -> Vec<[SearchResult; K]>` for K ∈ {2, 4, 8, 16}.
- `Slot` is `Identity`, `Quant(&TermCodebooks)` or `Inert`.
- **Slot 0 must be `Identity`.** Dispatch picks the smallest supported K ≥ the slot count and pads with `Inert`.

**Per worker:**
- accumulator `Vec<[f32; K]>` of length `num_docs` (SPLADE at K=16: 566 MB per worker);
- `touched: Vec<u32>`;
- LUT buffer `Vec<[f32; K]>`.

**Per query, for each query term t:**
- **Build the LUT** for `l in 0..|V_t|`, with `lut[l][j] = w_q * point_j(t, l)`:
  - **Quant slot:** `point_j = cb.decode(cb.encode(V_t[l]))`, computed by a monotone walk. The code pointer advances
    past **every** threshold `≤ V_t[l]`, duplicates included; that is equivalent to `encode`. O(|V_t| + n).
  - **Identity:** `point_j = V_t[l]`.
  - **Inert:** `0`.
  - The identity LUT must be strictly positive (`w_q * V_t[l] > 0`). Otherwise return an error, since the touched
    logic below relies on it.
- **Accumulate** every posting `(d, l)`: if `acc[d][0] == 0.0`, push `d` to `touched` (first touch; exact, because
  identity contributions are `> 0`). Then `acc[d][j] += lut[l][j]` for all j.

**Then, for each `d` in `touched`:**
- offer `(d, acc[d][j])` to slot j's top-k when `acc[d][j] > 0`;
- zero `acc[d]` and clear `touched`.
- Rows that were never touched are never read or written. This removes the full-accumulator scan that dominates
  BM25 and DeepImpact (`gate0.md`) and that would be 16× larger at K=16.
- `k = 0` still zeroes.

**Equivalence (tested bit for bit):** slot j's top-k equals `exhaustive_search` over an `InvertedIndex` whose
weights are `cb.decode(cb.encode(w))` (**LUT ≡ dequantize-then-score**). The identity slot equals
`exhaustive_search` on the raw index.

### 5.3 Self-check and overlap

- **Oracle check.** Parse each stored oracle run (`--set ...,oracle=PATH`) once with `trec::read_trec_run`.
  - The identity results must match it exactly: same qids, same docs in the same order, and
    `score.to_bits()` equal; the run-name column is ignored.
  - Otherwise the sweep aborts.
  - Train-tune has no stored oracle, so the identity results of batch 0 become its oracle. Every later batch's
    identity slot must equal batch 0's, compared in memory.
  - `identity.trec` and its overlap rows are written once, in batch 0.
- **Overlap.** Computed in-process against the oracle, per query:
  `ov_k(q) = |top_k(Q) ∩ top_k(O)| / |top_k(O)|`.
  - Queries with an empty oracle list are skipped and counted (`skipped_empty`).
  - Oracle lists shorter than k are counted (`short_oracle`).
  - Set overlap ignores reorderings inside the top k, and top_k uses the canonical `rank_cmp` cutoff.
- **Per-query output.** `artifacts/phase2/<m>/perquery/<set>.overlap.tsv` (`config, qid, ov10, ov1000`) holds the
  per-query overlaps. The aggregator uses it to report **DL overlap on the judged qids** (43 / 54), paired with
  quality, and the all-200-topic overlap as a separately labelled column.

## 6. CLI and scripts

### 6.1 `lsr quant sweep`

```
lsr quant sweep --index indexes/<m>.f32.rinv --model <m> --configs scripts/phase2_configs.json
   --set name=dev,format=splade-bin,queries=..,qids=..[,qid-list=..][,oracle=runs/..trec]  (repeatable)
   --k 1000 --batch 16 --out-runs runs/phase2/<m> --out-results results/phase2/<m>
   [--only id1,id2] [--fit-only] [--max-queries N]
```

`--max-queries N` uses the first N queries of each set; it exists for the pilot.

**Stages and memory:**

1. **Load and histogram.** Load the `.rinv` and build the `GridIndex`. Then build `term_counts` and the global
   histogram, by merging per-term (value, count) pairs into a sorted global histogram; SPLADE has 20.7K distinct
   values and BM25 ≈ 3.6M.
2. **Fit and measure.** Fit every config's `TermCodebooks` (parallel over configs or terms) and compute error stats
   (§6.3) and space (§8). Write:
   - `results/phase2/<m>/codebooks/<id>.json` (tracked): the global points and thresholds;
   - `artifacts/phase2/<m>/codebooks/<id>.json` (git-ignored): the local codebooks;
   - one line per config in `results/phase2/<m>/configs.jsonl`.

   Then **drop `term_counts` and the histograms.** Codebooks stay resident; they are sparse and small.
3. **Batches.** Unless `--fit-only`, run batches of `batch − 1` configs plus identity. For each set, call
   `grid_batch_search`, check the oracle, write the runs to `runs/phase2/<m>/<set>/<id>.trec` (run name = id) and
   free that set's results before the next set. Append to `results/phase2/<m>/overlap.tsv` the columns
   `config, set, queries, scored, skipped_empty, short_oracle, overlap10, overlap1000, identical10, mean_postings,
   batch_wall_s, batch_id`.
   - `identical10` counts queries whose top-10 set is identical.
4. **Provenance.** Write `results/phase2/<m>/sweep_meta.json`: exact argv, git commit plus dirty flag, threads,
   K, peak RSS and wall time per stage.

**Memory budget (SPLADE, K=16, 12 threads):**

| Item | Size |
|---|---:|
| Grid (docids + levels + values) | ≈ 10.5 GB |
| Accumulators | 6.8 GB |
| Touched lists | ≤ 0.4 GB |
| Results of one set (Dev: 6,980 × 16 × 1,000 × 8 B) | 0.9 GB |
| Codebooks | < 0.1 GB |
| **Total** | **≈ 19 GB** |

Stage 1 peaks transiently at ≈ 12 GB (rinv) + 3 GB (levels) before the weights are dropped. `--batch 8` halves the
accumulators.

### 6.2 `lsr search --qid-list FILE`

Restrict any query set to the qids listed (one per line). Keep the **query set's** order, and fail if a listed qid
is missing. The same option is available as `qid-list=` in `--set`.

### 6.3 Error and saturation statistics (exact, posting-weighted)

**Inputs:**
- For every config, statistics are summed over the **per-term** histograms, using the codebook `get(t)` actually
  used for each term.
  - A monotone walk over each term's sorted `V_t` keeps this O(Σ|V_t| + V·n) per config.
- `H(code)` and `H(code | term)` both come from the same per-term pass.

**Statistics:**
- `sat_low`: share of postings with `w < f`. `null` for families without a floor.
- `below_r0` and `above_rmax`: share of postings outside `[r_0, r_max]` of the codebook used.
- `rmse`.
- `rel_mae = E[|r−w| / w]`. It is dominated by sub-1e-3 SPLADE weights; `rel_mae_ge_f` restricts it to
  `w ≥ 1e-2·max`.
- `max_abs`.
- `mass_bias = (Σr − Σw)/Σw`.
- `impact_weighted_rmse = sqrt(E[w² (r−w)²] / E[w²])`.
- `H(code)` and `H(code | term)`, both in bits. These are **entropy references** for coders conditioned only on
  that information, not achievable bounds for block-aware coders.

### 6.4 Scripts

- `scripts/phase2_make_configs.py`: writes `scripts/phase2_configs.json`.
- `scripts/phase2_make_tune.py` (done): builds the Train tuning set (§7).
- `scripts/phase2_sweep.sh` runs everything **per model**:
  1. `lsr quant sweep` over the four sets;
  2. `trec_eval -q` on every run, 4 in parallel, with the exact flags below; per-query output goes to
     `artifacts/phase2/perquery/` (git-ignored);
  3. `phase2_select.py` for this model, on Train only;
  4. only after step 3 succeeds, delete unselected Dev/Train run files (DL runs are kept) unless `KEEP_RUNS=1`.
     SPLADE Dev runs are ≈ 350 MB each.

**trec_eval flags:**

| Set | MRR@10 | nDCG@10 | R@1000 |
|---|---|---|---|
| Dev Small | `-c -M 10 -m recip_rank` | (not reported) | `-c -m recall.1000` |
| Train-tune | `-c -M 10 -m recip_rank` | (not reported) | `-c -m recall.1000` |
| DL19 / DL20 | `-c -l 2 -M 10 -m recip_rank` | `-c -m ndcg_cut.10` | `-c -l 2 -m recall.1000` |

Train-tune uses `qrels.train.tune5k.tsv`.

**Other scripts:**
- `scripts/phase2_aggregate.py` → `results/phase2/sweep.tsv`. It also adds `unjudged@10` for DL (share of top-10
  docs with no qrel), and judged-qid DL overlap.
- `scripts/phase2_select.py`: Train-only selection (§7) → `results/phase2/selected.tsv`.
- `scripts/phase2_signif.py`: paired randomization test, 10,000 permutations, seed 13. It covers the selected
  4-bit configs vs the oracle and vs `lin-raw` at the same b, on Dev RR@10 and DL nDCG@10. DL is low-power
  (n = 43 / 54); state it.
- `scripts/plot_phase2.py`: draws the figures with `.venv`.

## 7. Train tuning set and selection (no leakage)

**Tune set** (built by `scripts/phase2_make_tune.py`, sha256 in `results/phase2/train_tune5k.meta.json`):
- The Phase 1 Train sample (50,000, seed 13) ∩ queries with a train qrel gives 31,216 queries (before the exclusions below).
- **Disjointness is enforced, not assumed (revision 3).** Any query whose qid or normalized text (lowercase
  `[0-9a-z]+` tokens joined by spaces) also occurs in MS MARCO Dev (full, ⊇ Dev Small), DL19 or DL20 is removed.
  That removes 31 queries, leaving 31,185.
  - The fresh Sonnet review found the near-duplicate pair Train 1029020 "who invented the first camera?" and Dev 1029016.
- A seeded (13) random **5,000** of the rest, sorted by qid, with 5,334 qrel rows.
  `results/phase2/train_tune5k.meta.json` lists the removed qids and the sha256.
- SPLADE uses `train_sample50k_seed13.bin` with `qid-list`. DeepImpact uses the DI preprocessing of the same texts.
  BM25 uses the raw text.

**Selection rule**, per (model, family, scope, b), over its free parameter (`q` for lin-floor and log; `p` for
kmeans and kmeans-pt):
1. `best = max Train-tune MRR@10` within the group.
2. Candidates: every config with `MRR@10 ≥ best − 0.0005`.
3. Among the candidates, pick the highest Train-tune Overlap@10. Exact ties go to the smallest `q` or `p`.

**Stability and order:**
- Report the selection stability: the share of 1,000 paired bootstrap resamples of the Train-tune queries (seed 13)
  in which the same parameter wins.
- `selected.tsv` (with the sha256 of its inputs) is **frozen before** `phase2_aggregate.py` joins any Dev or DL
  metric. `phase2_select.py` never opens Dev or DL files.

**Caveat (report it):** SPLADE-v3 and DeepImpact were trained on MS MARCO Train, so Train-tune effectiveness is
in-sample. Margins may be compressed at b = 6 and 8, which is why the Overlap@10 tie-break matters.

**Headline tables** show the selected config per family at each b. The full sweep is reported as an appendix
labelled "not used for selection".

## 8. Space accounting (exact, from block statistics; Phase 3 must match the bytes its writer emits)

**Block format.** Each list is cut into blocks of B = 128 postings (the last block is partial). Sizes 64 and 256 are
also reported for docIDs and the directory. The postings section holds the lists back to back. **Each list is
stored contiguously** as `[directory entries][block payloads]`:
- **List layout:** the payload base is `list_start + M · dir_entry_bytes`, where M is the block count.
- **DocID payload.** Gaps are `g_i = d_i − d_{i−1} − 1`, with `d_{−1}` the previous block's last docid; the first
  block of a list uses `d_{−1} = −1`. Width `w_d = bits(max g)` (0 if all zero). Size `ceil(n·w_d/8)` bytes.
- **Impact payload, fixed:** `ceil(n·b/8)` bytes, right after the docid payload of the same block.
- **Impact payload, adaptive variant:** width `w_c = bits(max code in block)`, size `ceil(n·w_c/8)`.
- **Directory entry, packed (no padding):** last docid (u32), payload offset relative to the payload base (u32) and
  `w_d` (u8), for **9 bytes**. The adaptive variant adds `w_c` (u8), for **10 bytes**. Widths are not repeated
  inside the payload.
- **Lexicon, flat array per term:** list start offset (u64), df (u32) and list max reconstructed value (f32), for 16
  bytes. M is derived from df.
- **Local-codebook map (per-term scopes only):** a bitmap of `ceil(V/8)` bytes plus a u32 rank sample every 512
  terms. A term's codebook index is the rank of its bit.
- **Codebooks:** `(1 + pt_codebooks) × n × 4` bytes, at a fixed stride of n f32 points per codebook, padded when
  fewer points are used. Thresholds are not stored, since encoding is offline and the query-time LUTs decode points
  only. `lin-pt` is charged the same as the other per-term scopes; this keeps the generic LUT decoder.
- **Native identity rows:** a global value dictionary, `global_distinct × 4` bytes, and codes at the native width.
  - DeepImpact's dictionary is implied (`code + 1`), so it costs 0 bytes, noted.
  - The adaptive variant is also computed on native codes.
- **File header:** a 64-byte header with magic, version, counts and section offsets, plus 8-byte alignment padding
  between sections. Both are counted.
- **Vocab strings:** the `.vocab` file size, reported separately and included in the total.

**What `configs.jsonl` records**, for each config, bytes and bits/posting for each component:
- `docids` and `impacts_fixed` / `impacts_adaptive`;
- `directory_fixed` / `directory_adaptive`;
- `lexicon`, `cb_map`, `codebooks`, `header`, `vocab`;
- `total_fixed` and `total_adaptive`, each the exact sum of its own components;
- the entropy references (§6.3).

DocID and directory figures don't depend on the config; compute them once per model. The adaptive total can exceed
the fixed total (the extra directory byte); report both. `space.rs` exposes the per-block arithmetic as a function
that Phase 3's writer will call in its own test.

## 9. Tests (all in `cargo test`)

1. **Codebook invariants** for every family on random and adversarial histograms:
   - a single value, two values, `|H| ≤ n`;
   - adjacent-ulp values (e.g. `1.0`, `1.0.next_up()`, `next_up` twice);
   - a huge dynamic range (1e-8 to 4), integer grids, `f ≥ max`;
   - heavy ties at the first and last entry.
2. **Threshold rounding.** For every pair of adjacent points, `encode(points[i]) == i`, including the 1-ulp cases.
   Thresholds are strictly increasing.
3. **Monotonicity:** `w1 ≤ w2 ⇒ encode(w1) ≤ encode(w2)`, and `decode` is strictly increasing.
4. **Floor clamping:** `decode(0) == f` and `decode(n−1) == max` exactly (lin-floor and log), and w < f encodes to
   code 0. Saturation counts match a brute-force count.
5. **Error bounds:**
   - lin-raw: `|w − r| ≤ Δ/2 (+ulp)` on `[Δ/2, max]`;
   - lin-floor: the same on `[f, max]`;
   - log: `r/w ∈ [ρ^{-1/2}, ρ^{1/2}]·(1 ± ulp)` on `[f, max]`;
   - nearest-point families: `decode(encode(w))` is a nearest point, checked by brute force (ties up).
6. **k-means:**
   - converged results are Lloyd fixed points;
   - distortion is non-increasing over plain Lloyd steps;
   - repair is tested separately: it produces non-empty cells and does not loop forever;
   - the `p` weighting matches a brute-force weighted Lloyd on tiny data;
   - the result is lossless when `|H| ≤ n`;
   - two runs are bitwise identical;
   - the stored distortion equals a direct recomputation.
7. **Quantile:** cells are non-empty; every cell count is ≤ N/n + the largest tie group; the cut convention is
   pinned by a hand example.
8. **Lossless cases:** `lin-raw` at b=8 on integers 1..256; `kmeans` and `quantile` with `|H| ≤ n`.
9. **GridIndex:** bit-exact round-trip; the >65,536-distinct-values error path; empty lists.
10. **Scorer equivalence:**
    - `grid_batch_search` with K ∈ {2, 3 (padded to 4), 16}, mixing identity (slot 0), global, per-term and inert
      slots, is **bit-identical** (docs, scores, order) to `exhaustive_search` on the dequantized index.
    - Inputs: toy indexes with many ties, random indexes, k ∈ {0, 1, 10, 1000}, and several consecutive queries,
      including an empty one and one with an OOV term, so the accumulator and touched list are reused.
    - `score_codes` is also bit-identical.
    - The identity slot is bit-identical to `exhaustive_search` on the raw index.
11. **Space:**
    - a hand-computed toy example covering gaps, widths, byte rounding, the partial last block, `d_{−1} = −1`,
      packed directories, lexicon, cb_map, codebook stride and header;
    - `bits(0) = 0`;
    - `impacts_adaptive ≤ impacts_fixed` (payload only).
12. **Error stats** match brute force over the postings on a toy index; both entropies are checked by brute force.
13. **`--qid-list` / `qid-list=`:** order is kept; a missing qid is an error.

Acceptance: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` are clean, and Sol and
Neon have reviewed the code with their findings fixed (§12).

## 10. Experiment matrix, pilot, and runtime estimate

| Model | Configs | Query sets (queries) | Batches (15 + identity) |
|---|---:|---|---:|
| SPLADE-v3 | 110 | Dev Small 6,980 · Train-tune 5,000 · DL19 200 · DL20 200 | 8 |
| DeepImpact | 110 | same sets (DeepImpact-tokenized) | 8 |
| BM25 0.9/0.4 | 110 | same sets (text) | 8 |

**Pilot (before the full sweep, after code review).** For each model:
- run the identity check on full DL19 and DL20 against the stored oracles;
- time K=8 and K=16 batches of **representative slots** (b=3/4 global and per-term, plus log and lin) on the first
  1,000 Dev and the first 1,000 Train-tune queries;
- run the full pipeline (runs, trec_eval, select, aggregate) on that slice;
- choose K per model from measured throughput and RSS.

**Estimate** (to be replaced by pilot numbers). Single-config f32 Dev runs take 203 / 55 / 44 s (SPLADE /
DeepImpact / BM25). Two things make a 15-config batch cost ≈ 3–5× a single run instead of 15×:
- the touched-doc list removes the full-accumulator scan that dominates DeepImpact and BM25;
- the accumulator misses are shared by all slots in one 64-byte row.

| Stage | Estimate |
|---|---|
| SPLADE (8 batches × 4 sets) | ≈ 2–3 h |
| DeepImpact | ≈ 30–45 min |
| BM25 | ≈ 30–45 min |
| trec_eval (≈ 1,320 evaluations) | ≈ 20–30 min |
| **Total** | **≈ 3.5–4.5 h unattended**, run per model |

Disk: SPLADE needs ≈ 110 × (0.35 + 0.25) GB ≈ 65 GB of transient run files, pruned after each model.

**Measured (full sweep, 2026-11-30; K = 16, 12 threads).** These figures replace the estimate above.

| Model | Sweep binary | Driver, end to end (incl. trec_eval, selection) | Peak RSS |
|---|---:|---:|---:|
| BM25 | 39 min | 53 min | 11.6 GB |
| DeepImpact | 1 h 33 min | 1 h 46 min | 13.0 GB |
| SPLADE-v3 | 4 h 06 min | 4 h 20 min | 19.95 GB |

- Aggregation and significance took 6 min, so the total is ≈ 7.0 h unattended. The pilot projected 6.3 h.
- A first SPLADE attempt was killed from outside and rerun, which cost about 4 h. Multi-hour drivers must run in their
  own session (`setsid`).
- After the sweep, `scripts/phase2_tieaware.py` took 13.8 min over 942 run files.

## 11. Change log (Revision 2)

- **Oracle check:** compares qid, docs and score bits after parsing, not bytes. Fixes the critical finding from Sol
  and Neon (run-name column).
- **Thresholds:** round up to the smallest f32 ≥ the boundary and are strictly increasing; points are pinned at
  their endpoints; collapsed points are merged. (Sol, Neon)
- **Cell cutting and k-means:** precise cut convention, init clamp, repair loop, direct SSE, final distortion from
  the stored codebook. (Sol, Neon)
- **Memory:** sparse `TermCodebooks`, flat `term_counts` dropped after fitting, a staged memory budget, and per-set
  results freed. (Sol, Neon)
- **Scorer:** touched-doc list instead of a full scan (from Neon's runtime finding and `gate0.md`); `k = 0` and
  reuse tests; the shared `topk` module. (Sol, Neon)
- **Hybrid scope:** added the fixed-eligibility `kmeans-pt-p1-fx` and the coverage columns. (Sol)
- **Selection:** band rule anchored at the Train max, bootstrap stability, frozen before Dev/DL; in-sample caveat.
  (Sol, Neon)
- **Space:** contiguous list layout, packed 9/10-byte directory, separate fixed/adaptive directories, bitmap+rank
  codebook map, header, and native dictionary charge; the adaptive test is on payload only. (Sol, Neon)
- **Metrics:**
  - overlap denominators, skipped/short counts, judged-qid DL overlap, `unjudged@10`;
  - `rel_mae` caveat; renamed `impact_weighted_rmse`; entropies labelled as references;
  - explicit R@1000 flags. (Sol, Neon)
- **BM25 0.9/0.4 range:** corrected; native widths computed, not hard-coded. (Neon)
- **Pilot and runtime:** a representative-slot pilot, a revised runtime estimate, and pruning only after selection
  succeeds. (Sol, Neon)

## 12. Review gate

1. Implementation in two chunks, each reviewed by Sol and Neon before the next step:
   - **A:** `index::grid`, `quantize` (hist, codebook, fit, config, error, space) and the tests;
   - **B:** `query::topk`, `query::batch`, `cli quant` and `--qid-list`, plus the scripts.
2. All findings are verified, fixed and recorded in `results/phase2.md` §Verification.
3. **Only then** run the pilot, and then the sweep.
