# Phase 4 Spec — Cost-Aware Static Pruning on 4-Bit Learned Sparse Indexes

*Revision 3. It folds in the Sol (GPT-6.2), Sonnet 5.5 and Neon (Gemini 4) spec reviews and a Gemini 4 Hydrogen
literature check (§14), and the code-review changes to the pruning CLI (§15). Writer: Opus.*

Project root: `/Users/Alex/Projects/Assignments/WSE_Assignments/Final_Project`. Read `AGENTS.md`, `results/phase2.md`,
`results/phase3.md` and `docs/phase3-index-maxscore-spec.md` (§2 format, §4 fixed point, §5 MaxScore, §8 protocol) first.
Branch `phase4-static-pruning` (from `phase3-maxscore-clipping`, HEAD dd49b42). Machine: 6 cores / 12 threads, 32 GB RAM,
macOS. Rust edition 2024; a new workspace crate `crates/prune`, **no new external dependencies**.

**Goal.** At **exactly matched retained-posting budgets** (and, for the headline, at matched expected query cost),
compare
1. **size-oriented** static pruning (global, lowest raw impact first), with
2. **cost-aware** static pruning that targets the analytical query cost `Cost(q) = Σ_{t∈q} |I_t|`, using term query
   probabilities `p_t` estimated **only** from MS MARCO Train queries,

on **4-bit** (`kmeans-pt-p2-b4`) DeepImpact and SPLADE-v3 `.lsx` indexes, with exact fixed-point MaxScore. Report
quality, fidelity, space, analytical and measured MaxScore work, latency and RSS, and keep every negative result.

**Out of scope (core):** BM25 (Phase 3 BM25 stays a control), document-centric / term-centric pruning (stretch, §11),
dynamic pruning other than the Phase 3 MaxScore, WAND/BMW, docID reordering.

## 0. Literature position (Hydrogen, primary sources, 2026-12-03)

- **Lassance, Déjean, Lupart, Clinchant & Tonellotto, SIGIR 2023** (arXiv 2304.12702): term-centric, document-centric
  and global ("agnostic") static pruning of SPLADE, DeepImpact and uniCOIL in PISA. Neural models reach ≈ 2× speedup at
  ≤ 2% loss and ≈ 4× at ≤ 8%. Term-centric pruning hurts DeepImpact most (−75%: DL19 nDCG@10 69.6 → 62.1). **No query-log
  statistics.**
- **Query-log-aware classic pruning:** Altingovde, Ozcan & Ulusoy (TOIS 2012) protect postings hit by logged queries
  ("query views") and prune whole lists by `popularity(t)/|I_t|`, at fixed **size** budgets. Chen & Lee (SIGIR 2013)
  rank postings by `p(t)·p(t|d)` at a fixed size budget — the same direction as our **α = −1** arm (multiply by `p_t`),
  the opposite of α = 1. Ntoulas & Cho (SIGIR 2007) and Skobeltsyn et al. (ResIn, SIGIR 2008) use `popularity/|I_t|`
  list selection for tiering/caching (verified only through Altingovde's TR BU-CE-1103).
- **No prior work found** that prunes individual postings by `w / p_t` to minimize the expected cost `Σ_t p_t |I_t|`.
- **FLOPS link:** Paria et al. (ICLR 2020) define expected FLOPs as `Σ_j p_j²` under identical query/document
  distributions; SPLADE's `ℓ_FLOPS` relaxes it. With decoupled query and document probabilities the unrelaxed expected
  work is `Σ_t p_t |I_t|` — exactly our expected cost.
- **Seismic** (Bruch et al., SIGIR 2024) prunes per list to the top λ postings (term-centric) behind an unpruned
  forward index; approximate retrieval. Nardini et al. (arXiv 2610.12300, 2026) add 4-bit k-means codes to Seismic's
  *forward* index. Song, Zhu & Yang (CIKM 2026) leave pruning × impact quantization to future work. **No primary
  source tests prune→quantize vs quantize→prune ordering.**
- **Position:** the posting-level `w·p_t^(−α)` family with Train-only `p_t`, its combination with 4-bit per-term
  codebooks inside a standalone inverted index, the ordering ablation, and rank-safe (exact) MaxScore evaluation are new.

---

## 1. Definitions

### 1.1 Cost model and `p_t`

- `Cost(q) = Σ_{t∈q} |I_t|` over the query's terms, computed **directly from each artifact's df table** (not from engine
  counters, which drop zero-bound cursors).
- Under a query distribution with `p_t = P(t ∈ q)`, `E[Cost] = Σ_t p_t |I_t|`; removing one posting of `t` lowers it by
  `p_t`.
- "`t ∈ q`" = `t` is in the query's normalized term set after the model's own pipeline (`common::QuerySet`: vocabulary
  mapping, dedup, positive weights). SPLADE: the `naver/splade-v3` encoding in
  `data/splade-v3/encoded/train_sample50k_seed13.bin` (same encoder as Dev, verified in Phase 1); every nonzero
  component counts. DeepImpact: `scripts/deepimpact_queries.py convert` (verified on Dev Small in Phase 1).
- **Estimation set `train-pt`** (`scripts/phase4_make_ptset.py`): the Phase 1 Train sample (50,000 qids, seed 13), minus
  `results/phase2/train_tune5k.qids`, minus every query whose qid or normalized text (Phase 2 rule) occurs in MS MARCO
  Dev (full), DL19 or DL20. `train_tune5k` is thereby disjoint from probability fitting; note it **was** used for Phase 2
  codebook selection and Phase 3 order selection, and in Phase 4 it is used only for the Train timing pilot (§10) and
  the order sensitivity check (§6.3).
  - Outputs: `results/phase4/train_pt.qids` (tracked, sorted, unique), `results/phase4/train_pt.meta.json` (manifest
    format `train-pt-manifest v2`: counts, every excluded qid with its reason, sha256 of the qid list and of every input
    file, the per-model query **payloads** (`format`, file and sha256, qid file and sha256) and the **exclusion sources**
    (Dev full, DL19, DL20 as `queries-tsv`, `train_tune5k.qids` as `qid-list`, each with sha256); all outputs are staged
    and published with the manifest last), `data/msmarco/queries.train.pt.tsv`,
    `data/deepimpact/queries/train_pt.deepimpact.tsv`. Expected ≈ 44,970 queries; the same qids for both models.
- `n_t` = number of `train-pt` queries containing `t`; `N` = number of `train-pt` queries (empty queries count).
- **Smoothed probability, frozen (no tuning):** `p̃_t = (n_t + 1) / (N + 1)`.
- **`pt_counts.tsv`** (tracked, per model, `results/phase4/<m>/pt_counts.tsv`): rows `term_id  n_t` with `n_t > 0`, sorted,
  unique, `term_id < V`, `n_t ≤ N`. Header binds: `model`, `N`, sha256 of the qid list, of the query payload file
  (`.bin` or `.tsv`) and of its qid file, of `train_pt.meta.json`, and of the index `.vocab`. Every consumer (`build`,
  `verify`) re-checks all of them against `--ptset-meta` and `<index>.vocab`; a cross-model swap fails on the vocab hash.
- `lsr prune pt` enforces the manifest: the `--set` payload must be the manifest's payload for `--model` (format and
  sha256, and its qid file), the roster must hash to the manifest's `qids_sha256` and have `n` unique qids, and the
  roster must not overlap any manifest exclusion source (each re-hashed first). Repeatable `--forbid-qids <file>` adds
  extra strict qid lists (one qid per line; a TSV is refused). Duplicate roster qids are refused (the current
  `restrict_to_qids` would silently dedup). The `qw` sums are accumulated in roster order. The file is written to a
  temporary path, read back through both the build and the verify parsers, and only then published.
- **Reported, never tuned:** share of Dev / DL query-term occurrences with `n_t ∈ {0, 1}` and the share of removed
  postings they carry; Spearman(`p̃_t`, `df_t`); Spearman between `train-pt` and Dev term frequencies.

### 1.2 Arms (priorities)

Every arm removes the postings with the **smallest** priority `π(t, d)` first. `w` is the raw f32 weight from the
`GridIndex` value table, widened exactly to f64. `π = w64 * f_t` with a **per-term factor `f_t` computed once in f64**
by exactly these expressions (one correctly rounded operation each; no `powf`):

| Arm | `f_t` | Name / role |
|---|---|---|
| `a0` | `1.0` | global impact-first, the size-oriented baseline |
| `a1` | `(N+1) / (n_t+1)` | cost-aware, `w/p̃_t` (AGENTS.md) |
| `a0p5` | `sqrt((N+1) / (n_t+1))` (the division rounded first, then `sqrt`) | interpolation |
| `am1` | `(n_t+1) / (N+1)` | query-view size pruning, `w·p̃_t` (Chen & Lee 2013 direction) |
| `df` | `P / df_t` (u64 → f64 exact for P < 2^53) | **no-query-log proxy**: the `a1` shape with `p̃_t` replaced by `df_t/P` |
| `qw` (SPLADE only, secondary) | `q̄_t`, the mean positive Train query weight of `t` given `t ∈ q` (f64 sum in roster order / `n_t`), global Train mean for `n_t = 0` | query-weight-aware contribution `w·q̄_t` |

- Integers enter f64 exactly (`N, n_t < 2^53`). `verify` re-implements these expressions in its own module (and the
  Python subset check in its own language) and must reproduce committed golden `f_t` / `π` bit vectors.
- **No arm or parameter is selected on any data.** All arms are pre-registered (§7).

### 1.3 Why this family (stated in the report)

Removing posting `(t, d)` saves 1 unit of size and `p_t` of expected cost. Under the **unweighted loss** (`w`), the
fractional-knapsack optimum at a cost target removes smallest `w/p_t` first (`a1`). Under the **p-weighted loss**
(`p_t·w`, a posting matters only when its term is queried), the optimum at a cost target is smallest `w` (`a0`, so
global impact-first is already cost-optimal under that loss), and at a size target smallest `p_t·w` (`am1`).

What is guaranteed at a **matched posting budget**: `a1` removes postings whose ratio `w/p̃` is no larger and whose
weight is at least as large as those it displaces relative to `a0`, so its **smoothed** `train-pt` expected cost is
**weakly** lower; strict improvement, and transfer to held-out Train and to Dev/DL queries, are empirical. Equally, `a0`
removes the least raw mass by construction. Retrieval metrics cannot identify a "true" loss model; the experiment
measures which arm gives the better quality–cost trade-off. Because the matched-postings contrast predicts both sides
by construction, the **headline** contrast is at **matched expected cost** (§1.5, §7).

### 1.4 Budgets and exact selection

- `ρ ∈ {75, 50, 30, 20, 10}` percent, plus `100` (identity control), as exact integers: `R = floor(P · ρ / 100)` in
  `u128`, `K = P − R` postings removed. Identical `R` for every arm at the same ρ. Fixed in advance; no extension rule.
- **Total order:** ascending key `(π, h, t, d)` with `h = splitmix64(13 ⊕ ((t as u64) << 32 | d as u64))` (wrapping u64
  arithmetic, constants and test vector in §9). The `K` smallest keys are removed. `K* =` the key of the `K`-th smallest
  (the last removed), `None` when `K = 0`; `K = P` removes everything (allowed, reported).
- **Why a hash, not docid:** Dev's relevant pids sit far above Train's (Phase 2: median 7.43 M vs 3.43 M), so a docid
  tie-break would prune them at different rates. DeepImpact's integer weights make the tie set large even before
  quantization. The hash removes PID order from **within-cutoff-tie** decisions only; correlations of pid with weight or
  term mix remain, so retention by pid decile is reported for every arm and for the cutoff tie set.
- **Algorithm (bounded memory, no global sort):**
  1. **Cells.** For every term the `GridIndex` holds sorted distinct values; `π` is non-decreasing in level within a
     term (`f_t > 0` constant; plateaus possible in `qp`, §2.3). Build per-term **cumulative** per-level counts once
     (`u64`, aligned with `value_offsets`; SPLADE `Σ_t |values_t|` is large — hundreds of millions, not 20.7 K, which is
     the *global* distinct count — so this costs ≈ 1–2 GB; the pilot prints the exact figure).
  2. **Threshold.** `τ = min { x : count(π ≤ x) ≥ K }`, found by binary search over the u64 bit patterns of non-negative
     f64 (monotone), where `count(π ≤ x) = Σ_t cum_t[partition_point(levels of t with π ≤ x)]`. This guarantees
     `τ = π_(K)` exactly and `1 ≤ m = K − count(π < τ) ≤ |{π = τ}|`. Each probe is `Σ_t O(log |values_t|)`; per-term
     brackets are kept across probes (DeepImpact has 3.5 M terms).
  3. **Tie cut without collecting ties.** Find the `m`-th smallest `(h, t, d)` among postings with `π = τ` by a 4-pass
     16-bit radix select on `h` (histograms over the tie cells' postings, streamed), then a final pass over the postings
     in the selected hash bucket ordered by `(t, d)`. Memory is O(2^16) regardless of tie mass.
  4. **Apply.** A posting is retained iff its key `> K*`. Compaction is **in place** per term (docids and levels move
     down; unused value-table entries are dropped and levels remapped, preserving the `GridIndex` invariant), then
     `validate()`. Terms whose list empties keep `df = 0`.
- **Nesting.** For a fixed arm the keep sets are nested over ρ (one total order). Builds therefore run one in-place
  chain per arm, `100 → 75 → 50 → 30 → 20 → 10`, each step selecting `K_ρ − K_prev` more from the current grid with the
  original `P`-relative `K_ρ` (equivalent to selecting from the original). Nesting is re-checked by `verify`.
- **Reported per artifact:** `τ` (bits), `K*`, the tie mass `|{π = τ}|/P`, `m` (postings decided by the hash), and the
  tie-set retention by pid decile.

### 1.5 Cost-matched budgets (headline)

- Integer expected cost: `C(index) = Σ_t (n_t + 1) · |I_t|` (`u128`) = `(N+1)·Σ_t p̃_t |I_t|`. It is exact.
- For `ρ ∈ {50, 30, 20}` and each model: `C* = C(a1 at ρ)`. The **cost-matched baseline `a0c-r<ρ>`** removes `a0`-ordered
  postings until the smallest prefix whose retained cost is `≤ C*`. Selection is the §1.4 algorithm with counts weighted
  by `n_t + 1` (threshold on cumulative removed cost; the tie cut weighted the same way). `a0c` retains **fewer**
  postings than `a1` at the same cost; its retained count and byte size are reported.

## 2. Pipelines

### 2.1 Primary: prune raw, then refit and quantize (`pq`)

`rinv → GridIndex → prune (raw π) → refit kmeans-pt-p2-b4 on the pruned grid → materialize .lsx (B128, fixed width)`.

- The refit uses the unchanged Phase 2 config, including the per-term hybrid rule (`df ≥ 256·2^b`). This is the
  deployable pipeline and the **primary** arm. Its confound (the per-term/global split moves with pruned df) is
  measured by §2.2.
- Per artifact: `pt_codebooks`, the share of retained postings coded by a per-term codebook, and the impact-weighted
  reconstruction RMSE.
- **Identity gate (once per model):** `ρ = 100` built through the new path reproduces Phase 3's
  `kmeans-pt-p2-b4.B128.fx.lsx` and `.vocab` **byte for byte**, and the fit fingerprint equals the Phase 2 record. That
  `K = 0` leaves the grid unchanged for **every** arm is a unit test (§9).

### 2.2 Frozen-codebook twin (`pf`)

Same keep set as `pq`, but encoded with the **unpruned** Phase 2 `kmeans-pt-p2-b4` fit (fingerprint-checked; no refit).
For arms `a0`, `a1` at every ρ. `pq − pf` isolates the codebook refit; `pf` vs `qp` isolates the selection order.

### 2.3 Ordering ablation: quantize, then prune (`qp`)

- `π` uses the reconstructed value `P_t[code(w)]` (unpruned fit) in place of `w`; ties inside the 4-bit cells go to the
  hash. Encoded with the unpruned fit (as `pf`).
- Arms `a0`, `a1` × `ρ ∈ {50, 20}` × both models = 8 artifacts. Reported against its `pf` twin: keep-set Jaccard,
  quality, fidelity. Pruned-f32 runs are **not** made for `qp` keep sets (marked unavailable); `qp` is not timed.

## 3. Artifacts

**Artifact id:** `prune-<pipeline>-<arm>-r<ρ>.kmeans-pt-p2-b4.B128.fx`, `pipeline ∈ {pq, pf, qp}`,
`arm ∈ {am1, a0, a0p5, a1, df, qw, a0c}`, `ρ ∈ {100, 075, 050, 030, 020, 010}` — e.g.
`prune-pq-a1-r030.kmeans-pt-p2-b4.B128.fx.lsx`. Directory `indexes/lsx/<m>/phase4/`. The Phase 3 base is the unpruned
arm `U` (reused, not rebuilt; the identity gate writes `r100` to a scratch directory, compares, deletes).

**`meta.json`** adds: pipeline, arm, ρ, seed, `P`, `R`, `K`, `K*`, `τ`, tie stats, `C` (cost), removed raw mass `Σw` and
`Σ(n_t+1)·w`, emptied lists and documents, per-DF-stratum retention (df < 1 K, 1 K–100 K, 100 K–1 M, ≥ 1 M), retention
by pid decile, `pt_codebooks`, RMSE, the fit fingerprint and codebook points hash, and sha256 of `pt_counts.tsv`,
`train_pt.meta.json`, the rinv (prefix) and vocab.

| Id | What | DeepImpact | SPLADE |
|---|---|---:|---:|
| P0 | `pt_counts.tsv` + coverage stats | 1 | 1 |
| P1 | `pq`: arms `am1, a0, a0p5, a1, df` × 5 ρ | 25 | 25 |
| P1c | `pq-a0c` cost-matched, ρ ∈ {50, 30, 20} | 3 | 3 |
| P1q | `pq-qw`, ρ ∈ {50, 20} (secondary) | – | 2 |
| P2 | `pf`: arms `a0, a1` × 5 ρ | 10 | 10 |
| P3 | `qp`: arms `a0, a1` × ρ ∈ {50, 20} | 4 | 4 |
| | **`.lsx` artifacts** | **42** | **44** |
| P4 | Pruned-f32 exhaustive (on the grid, §4.2) for every P1/P1c/P1q keep set; Dev, DL19, DL20 | 28 | 30 |
| P5 | Fixed-point exhaustive quality runs, every artifact, 3 sets | 42 | 44 |
| P6 | MaxScore (`ubdf`) equivalence + counters, k = 10 and 1000, 3 sets — P1 + P1c only (timed artifacts) | 28 | 28 |
| P7 | Latency sessions (§6) | 10 | 10 |

## 4. Implementation

### 4.1 Crate `crates/prune` (depends on `index`, `common`, `quantize`; no CLI code)

- `pt`: `PtCounts` (sparse `TermId → u32`, `N`, optional `q̄` sums for `qw`), built from a `QuerySet`; TSV read/write
  with the §1.1 header; validation.
- `arm`: `Arm` enum (no free floats) and `f_t` per §1.2.
- `rho`: exact `Rho(u8 percent)` and `R`, `K` in `u128`.
- `select`: §1.4 threshold + radix tie cut, count-weighted variant for §1.5; returns `Cut { tau, k_star, m, stats }`.
- `apply`: in-place `GridIndex` compaction by `key > K*`; `validate()`.
- `stats`: §3 meta statistics.
- `hash`: `splitmix64` (constants `0x9E3779B97F4A7C15`, `0xBF58476D1CE4E5B9`, `0x94D049BB133111EB`) with a test vector.
- `verify` (separate module, **imports nothing from `select`/`apply`/`arm`**): its own `f_t`, `π`, `h` and key order.

### 4.2 CLI `lsr prune …` (`crates/cli/src/prune.rs`)

```
lsr prune pt     --index <rinv> --model m --set name=train-pt,format=..,queries=..[,qids=..],qid-list=results/phase4/train_pt.qids
                 --ptset-meta results/phase4/train_pt.meta.json --forbid-qids <file> ... --out results/phase4/<m>/pt_counts.tsv
lsr prune build  --index <rinv> --model m --config kmeans-pt-p2-b4 --configs scripts/phase2_configs.json
                 --phase2-configs results/phase2/<m>/configs.jsonl --pt <pt_counts.tsv> --ptset-meta <meta>
                 --pipeline pq|pf|qp --arm <arm> --rho 100,75,50,30,20,10 [--cost-match-from <pq-a1 .lsx>...]
                 --seed 13 --block 128 --out indexes/lsx/<m>/phase4
                 [--f32-runs runs/phase4/<m>/f32 --set ... --k 1000]
lsr prune verify --lsx <artifact> --index <rinv> --pt <pt_counts.tsv> --ptset-meta <meta>
                 --configs .. --phase2-configs .. [--nested-with <artifact>] [--cost-match-from <pq-a1 .lsx>]
```

- **`build`** loads the rinv once per arm and converts to `GridIndex` (transient peak ≈ 16 GB on SPLADE, Phase 2
  measured), then walks the ρ chain in place: select → apply → fit (`pq`) or reuse the unpruned fit (`pf`, `qp`) →
  `Materialize::write` with the space-equality check against a fresh `space_report` of the pruned grid (`check_space`,
  not the Phase 2 `compare`, whose totals only describe unpruned grids) → staged atomic publish (Phase 3 `Staging`) →
  optional pruned-f32 runs **directly on the pruned grid** via the `batch.rs` `Slot::Identity` scorer (bit-exact with
  `exhaustive_search` per Phase 2), no `InvertedIndex` copy.
  - Before loading anything large it checks: every ρ in `1..=100`, strictly decreasing; `a0c` only in `pq` and only at
    ρ < 100; the config equal to its Phase 2 record; `--f32-runs` and `--out` disjoint; no staging path left over; each
    artifact either fully present (all three files) or absent.
  - **Resume:** a present artifact is kept only if its `PruneRecord` equals the one this chain step computes (its fit
    fingerprint taken from the file); otherwise the build stops. Missing run directories are rewritten through an
    exclusively created staging directory and one rename.
  - `a0c` targets come from `--cost-match-from <pq-a1 .lsx>` (one per ρ): each must carry a current
    `prune-verified.json` stamp and the same inputs and ρ; the record stores its artifact id, `.lsx` and `meta.json`
    hashes and retained cost (`cost_match`).
- **`verify`** (`crates/cli/src/prune_verify.rs`, sharing no selection or apply code with `build`) rebuilds the
  pruned grid **directly** from an mmapped rinv (two parallel passes through `RinvReader`; ≈ 6 bytes per retained
  posting, no 12 GB `InvertedIndex`), then checks:
  1. inputs: file name = artifact id, vocab equality, the full `pt_counts` header against the manifest (format, model,
     N, roster, payload and payload-qid hashes, manifest and vocab hashes), recorded hashes, P, the config equal to its
     Phase 2 record;
  2. **keep set:** every source posting with key `> K*` is kept, `K*` itself is a source posting, `|keep| = R`
     (`a0c`: the target equals the retained cost of the **stamped** `--cost-match-from` pq-a1 artifact at the same ρ
     and inputs, whose hashes must equal the record's `cost_match`; retained cost `≤ C*`, and keeping `K*` would exceed
     it); with `--nested-with` (which must carry a current stamp, same order and inputs, and for `pf`/`qp` the same fit),
     keep(ρ) ⊆ keep(ρ_prev);
  3. **codebooks:** `pq` refits the rebuilt pruned grid, `pf`/`qp` refit the unpruned grid; the fingerprint must equal
     the record (and the Phase 2 fit for identity and frozen fits);
  4. **bytes:** the expected fixed-width file is re-materialized to a temporary file, checked against the space model,
     and compared **byte for byte** with the artifact; then the Phase 3 decode round trip (fixed packing required);
  5. then writes `<lsx>.prune-verified.json` (verifier `lsr prune verify v2`: artifact id, model, `.lsx` and
     `meta.json` sha256, inputs, `nested_with`, `cost_match_from`) **after** the Phase 3 `lsx verify --decode` stamp.
     Scripts and later `--nested-with` / `--cost-match-from` uses refuse an artifact whose stamp is missing or stale.
- An independent **Python subset check** (`scripts/phase4_check_keep.py`, `python3 -I`, numpy memmap over the rinv,
  `allow_pickle=False`) recomputes `π`, `h` and the key for a seeded 2,000-term subset plus 100 terms without postings
  and the `K*` term per artifact (plus every DeepImpact term id for one artifact per arm, with the total retained count)
  and compares (term, docid) with the decoded `.lsx` (via `lsr lsx dump-terms`), streaming terms in batches of about
  2 M source postings. It requires the artifact's recorded `pt_counts` hash and reports `qp` artifacts as `SKIP`.
- Search, bench, equivalence and counters reuse `lsr lsx search | bench` unchanged.

### 4.3 Memory plan (SPLADE, worst case; measured in the pilot)

| Phase | Live | Peak |
|---|---|---:|
| rinv → grid (Phase 2 measured) | rinv 12 GB + levels 3 GB + values ≈ 1 GB | **16.1 GB** (transient) |
| grid + cumulative cell counts | 9 GB + values ≈ 1 GB + cells ≈ 1–2 GB | ≈ 12 GB |
| fit (`TermCounts` ≈ 1 GB + scratch) | grid + cells + counts | ≈ 13–14 GB |
| write (streamed) | as above | ≈ 14 GB |
| pruned-f32 runs on the grid (12 workers, 1,000-deep results) | grid + ≈ 2.5 GB | ≈ 15 GB |
| verify (mmap rinv, unmapped after the rebuild; grid ≈ 6 B/retained posting + value tables ≈ 1.1 GB, briefly twice while flattening; `TermCounts` and fit ≈ 1–2 GB; `pf`/`qp` first rebuild the unpruned grid for the frozen fit and drop it) | ≈ 12–13 GB anonymous at ρ = 100 (SPLADE) | ≈ 13 GB + page cache; measured in the pilot |

In-place chains remove the second grid copy of revision 1. Abort rule: pilot peak > 24 GB → stop and redesign.

## 5. Measurements (every artifact, negative results included)

- **Quality:** Dev MRR@10 (`trec_eval -c -M 10 -m recip_rank`), DL19/20 nDCG@10 (`-c -m ndcg_cut.10`) and RR@10
  (`-c -l 2 -M 10 -m recip_rank`); **tie-aware** MRR@10 / nDCG@10 (`phase2_tieaware.py`); unjudged@10 on DL;
  first-relevant-tied share; truncated tie groups. Topics with **no results** (all their postings pruned) are scored 0
  under `-c` and counted; a run's qid roster is validated against a sidecar roster file, never inferred from the run.
- **Fidelity:** Ov@10 / Ov@1000 against (a) the unpruned f32 oracle, (b) the unpruned 4-bit fixed-point run (Phase 3 E1),
  (c) the pruned-f32 run of the same keep set (unavailable for `qp`). Overlap with an empty reference list is undefined
  and excluded from the mean; the count of such topics is reported.
- **Space:** retained postings, file bytes, component breakdown (docids, impacts, directory, lexicon, cb_map, codebooks,
  header, vocab); bits per **retained** and per **original** posting. **Bytes are the primary x-axis of size plots**, and
  the byte ratio of each arm to `a0` at the same ρ is reported: equal postings are **not** equal bytes (docid gaps
  differ by arm), so the report calls ρ "posting-matched", never "size-matched".
- **Cost:** per-query `Σ_{t∈q} |I_t|` from df tables on Dev, DL19, DL20 (mean, median, p95); `C` under `train-pt`
  (in-sample, the optimized quantity) and under `train_tune5k` (held-out Train).
- **MaxScore work** (12-thread `--count` runs, all queries): essential-list postings, candidates scored, `next_geq`
  calls, docid blocks decoded, postings decoded, final `ne/n`, and the fixed-point scale exponent per query (it differs
  per artifact because list maxima change).
- **Diagnostics:** per-term upper-bound change (max before/after) for query terms; share of Dev-relevant passages
  (qrels) whose query-term postings were all retained, and the retained share of those postings (descriptive only;
  never used for any choice); emptied lists; emptied documents; Dev query terms whose list emptied.
- **Latency + RSS:** §6.

## 6. Latency protocol (Phase 3 §8, with the arm layout below)

### 6.1 Fixed parts (unchanged from Phase 3)

Single thread, `--release`, page-touch prefault, 200 warm-up queries, 2 timed passes, `--no-counters-pass` (counters
come from P6), run-file I/O outside timing, `caffeinate -i`, 60 s cooldown after any 12-thread work, nothing else
CPU-heavy (`pgrep -fl 'lsx bench'` before any reviewer or analysis command). Query sets: DeepImpact full Dev Small;
SPLADE `results/phase3/dev_latency1k.qids`. **Anchor:** `kmeans-pt-p2-b4.B128.fx`, `ub`, k = 10, at session start and
end; drift > 3% → the whole session is INVALID and rerun (≤ 3 attempts). The gate is not changed post hoc.

### 6.2 Phase 4 sessions

- One session per model × k × ρ (10 per model). Arms (all `ubdf`): `U` (unpruned base), `pq-a0`, `pq-a1`, `pq-df`,
  `pq-am1`, and at ρ ∈ {50, 30, 20} also `pq-a0c`. `a0p5`, `qw`, `pf`, `qp` are not timed (stated as unavailable).
- **Order:** a seeded (13, per session id) random permutation `X1 … Xn` of all arms including `U`, then mirrored:
  `X1 … Xn Xn … X1`. The permutation is recorded.
- **Thermal pre-run:** a discarded 90 s single-thread MaxScore run on `U` directly before the start anchor (Phase 3's
  named fix for the cold-start rejections; it measures nothing and is not used).
- **Atomicity:** a session counts only if all its arms ran in it and it is VALID; arms are never mixed across sessions.
- Reported: per arm the mean of its two run means, median, p95, p99; mirror agreement (first vs second run, flagged
  if > 3%; reported, not a gate); within-session ratios vs `a0` and vs `U`; peak serving RSS.

### 6.3 Order sensitivity (footnote)

`ubdf` is frozen (Phase 3, Train-selected). Sensitivity check: the Phase 3 Train order selection (`ub`, `df`, `ubdf`;
first 1,000 of `train_tune5k`; k = 10 and 1000) re-run on `pq-a1-r020` per model. Reported; changes nothing.

## 7. Statistics (pre-registered)

Paired randomization tests, two-sided, 10,000 permutations, seed 13, on tie-aware per-query values; roster validated
(§5). Effect sizes with paired bootstrap 95% CIs (10,000 resamples, seed 13) for every contrast.

- **Primary family (confirmatory; Holm within, α = 0.05):** Dev tie-aware RR@10, per model:
  1. `pq-a1` vs `pq-a0c` at ρ ∈ {50, 30, 20} (matched expected cost; **headline**) — 6 tests;
  2. `pq-a1` vs `pq-a0` at every ρ (matched postings; AGENTS.md's stated comparison) — 10 tests;
  3. `pq-a1` vs `pq-df` at every ρ (does the query log add anything over df?) — 10 tests.

  26 tests.
- **Secondary family (exploratory; Holm within, reported separately):** the same contrasts on DL19 and DL20 nDCG@10
  (52, low power); `pq-a0p5` and `pq-am1` vs `pq-a0` on Dev (20); `pq-qw` vs `pq-a0` (SPLADE, 2); `pq` vs `pf`
  (refit effect, 10 per model on Dev = 20); `qp` vs `pf` (order effect, 4 per model on Dev = 8). 102 tests.
- Unpruned-vs-pruned deltas are descriptive. A non-significant difference is not evidence of equality.
- Efficiency differences are deterministic (counters, df cost) or ABBA ratios; no tests attached.
- **Pareto views (descriptive):** Dev RR@10 vs mean Dev `Σ|I_t|`, vs ms/q (k = 10, 1000), vs bytes. Interpolation
  between adjacent ρ is shown only within a curve's own support and labeled as interpolation.

## 8. Scripts and outputs

- `scripts/phase4_make_ptset.py`; `scripts/phase4_check_keep.py` (§4.2).
- `scripts/phase4_run.sh <model> <stages>`: `ptset`, `pt`, `build`, `verify`, `f32`, `quality`, `equiv`, `bench`,
  `order`, `aggregate`, `signif`, `plots`. Detached launch (setsid + double fork + caffeinate, per memory); status log
  with `FAILED` lines; reruns skip only outputs that carry both verification records; session-scoped bench names with
  VALID / INVALID markers and the Phase 3 `session_done` logic made atomic per §6.2.
- `scripts/phase4_aggregate.py` → `results/phase4/<m>/{prune,space,quality,cost,equiv,latency,diag}.tsv`.
- `scripts/phase4_signif.py` → `results/phase4/significance.tsv` (family column, raw and Holm p, CI).
- `scripts/plot_phase4.py` → `results/phase4/figures/`.
- Per-query inputs to every test (tie-aware per-query values, rosters) are written to
  `results/phase4/<m>/perquery/*.tsv.gz` **before** any run cleanup. Dev fixed-point runs are deleted after aggregation
  except `pq-a0`, `pq-a1`, `pq-a0c`.
- Git-ignored: `runs/phase4/`, `artifacts/phase4/`, `indexes/lsx/<m>/phase4/`. Tracked: `results/phase4.md`,
  `results/phase4/**`, `train_pt.qids`, `pt_counts.tsv`.

## 9. Tests (`cargo test`)

1. `splitmix64` vector; golden `f_t` / `π` bits per arm (including `a0p5` division-then-sqrt and `df`); `p̃` for unseen
   terms; integer-to-f64 exactness bounds.
2. **Selection = brute force** on random grids (all-equal weights, DeepImpact-like integers, plateaued `qp` priorities,
   single term, empty terms, `K ∈ {0, 1, P−1, P}`): `τ = π_(K)`, `K*` and the keep set equal a full sort by
   `(π, h, t, d)`; `|keep| = R`; no phantom `τ` in a gap.
3. Radix tie cut = sort-based tie cut, including hash collisions and a tie set spanning several terms.
4. Cost-weighted selection (§1.5) = brute force; retained cost `≤ C*` and minimal.
5. `apply`: in place; `validate()`; values used ⊆ original; levels remapped; docids strictly ascending; emptied terms
   `df = 0`; `K = 0` is bitwise identity for **every** arm; the in-place chain equals independent selection from the
   original at each ρ (nesting).
6. `pt`: duplicates within a query count once; TSV round trip; refusals (wrong vocab hash, wrong ptset hash,
   duplicate qid, forbidden-qid overlap, `term_id ≥ V`, `n_t > N`).
7. `verify` (independent module) accepts every valid toy artifact and rejects: one docid changed, one posting added,
   one removed, a swapped codebook point, a wrong `K*`, a cross-model `pt_counts`, a broken nesting.
8. End to end on a toy rinv: `build` (pq, pf, qp, a0c) → `verify` → MaxScore ≡ exhaustive (Phase 3 harness);
   pruned-f32 on the grid = `exhaustive_search` on an equivalent `InvertedIndex`.
9. Determinism: keep sets bitwise identical under 1-, 3- and 12-thread pools.

Acceptance before any real run: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` clean, and
every review finding verified, fixed and recorded in `results/phase4.md` §Verification.

## 10. Runtime, disk, pilot

**Estimates** (from Phase 3 measurements; the pilot replaces them):

| Item | DeepImpact | SPLADE |
|---|---:|---:|
| `pt` | < 1 min | < 1 min |
| builds (per arm: load + 5 steps; pq 5 arms, a0c, qw, pf 2, qp) | ≈ 30 min | ≈ 1.2 h |
| verify (42 / 44 artifacts) + Python subset check | ≈ 30 min | ≈ 1 h |
| pruned-f32 on the grid, 3 sets | ≈ 20 min | ≈ 1.3 h |
| fixed-point exhaustive, 3 sets | ≈ 30 min | ≈ 2 h |
| MaxScore equiv + counters, 28 artifacts × 2 k × 3 sets | ≈ 15 min | ≈ 1.5 h |
| latency: 10 sessions (5–6 arms × 2 + anchors + pre-run) | ≈ 3 h | ≈ 5 h |
| retries (Phase 3 rejection rate) | ≈ 1 h | ≈ 1.5 h |
| **Total unattended** | **≈ 6–7 h** | **≈ 13–14 h** |

- **Disk:** ≈ Σρ × base per arm: DeepImpact ≈ 42 artifacts ≈ 30 GB, SPLADE ≈ 45 GB, before deleting `pf`/`qp` files
  after their runs. 314 GB free. Housekeeping first: delete the Phase 3 SPLADE f16/f256 setting-B ablation bases
  (disk only; listed and confirmed with the user).
- **Pilot** (after the code review), both models: `ptset`, `pt`; `pq-a0` and `pq-a1` chains `100 → 75 → 50 → 20`
  (identity gate at 100); `verify`; DL19 / DL20 and the first 1,000 Dev queries for exhaustive + MaxScore equivalence;
  pruned-f32 on DL; **one timing session on the first 1,000 `train_tune5k` queries** (k = 10, ρ = 50). Pilot outputs carry
  `-pilot` and never enter tables. Pre-set rules applied from **Train** timings only: if the projected SPLADE latency
  stage exceeds 7 h, `pq-am1` leaves the k = 1000 sessions.

## 11. Stretch (only after the core is complete and reported)

1. Document-centric baseline (Lassance et al. 2023 style) at ρ ∈ {50, 20}, from a per-document weight CSR (≈ 6 GB on
   SPLADE) with the same hash tie-break.
2. BEIR NQ out-of-domain check of the winning configurations (needs a download and a second-model safety check).

## 12. Order of work

1. Spec review → this revision → **user sign-off**.
2. Chunks, each reviewed and fixed before anything runs on real data (the writer never reviews its own chunk):

   | Chunk | Content | Writer | Reviewers |
   |---|---|---|---|
   | A | `crates/prune` (pt, arm, rho, select incl. cost-weighted, apply, stats, hash) + tests 1–6, 9 | Sol | Sonnet + Neon |
   | B | `verify` module, `RinvReader`, `lsr prune pt/build/verify`, `lsx dump-term`, pruned-f32 on grid, `phase4_make_ptset.py`, `phase4_check_keep.py`, tests 7–8 | Opus | Sol + Neon |
   | C | `phase4_run.sh`, aggregate, signif, plots | Sonnet | Sol + Neon |

3. Pilot → full run → Neon (data) + a code reviewer check every number and claim against the TSVs before it enters
   `results/phase4.md`.

## 13. Resolved questions

| Q | Decision |
|---|---|
| Q1 query-weight arm | `qw` added as a SPLADE-only **secondary** arm at ρ ∈ {50, 20}; quality only, not timed (Sonnet yes; Sol, Neon: not primary) |
| Q2 document-centric baseline | stretch only (§11) (Sol, Neon defer; Sonnet low priority) |
| Q3 budget grid | `{75, 50, 30, 20, 10}` for both models, exact integers; no Dev-driven extension (all three) |
| Q4 MaxScore order | frozen `ubdf`; Train sensitivity footnote (§6.3) (all three) |
| Q5 independent verify | O(P) streaming check with full `K*`, two passes, codebook checks, nesting, a separate verify module, plus a Python subset check (all three, with additions) |

## 14. Change log (revision 1 → 2)

- **Exact selection** (Sol 1, Neon F2, critical): `τ = min{x : count(π ≤ x) ≥ K}` with per-term `partition_point`
  (handles `qp` plateaus); exact `m`; full `K*`; `K ∈ {0, P}` handled; ρ as exact integers (Neon F8b).
- **Cell counts** (Neon F1, critical; Sol 1; Sonnet 9): SPLADE's `Σ_t |values_t|` is hundreds of millions, not 20.7 K;
  cumulative per-term counts and bracketed probes; memory added.
- **Bounded tie cut** (Sol 2): radix select on the hash instead of collecting tie records.
- **Pinned priority arithmetic** (Sol 2, Neon F3): one f64 expression per arm, golden bit vectors, re-implemented in
  verify.
- **Weak, smoothed inequality** in §1.3 (Sol 3).
- **Headline at matched expected cost** (Sonnet 3): integer cost `Σ(n_t+1)|I_t|` and `a0c` arms; matched-postings kept
  as AGENTS.md's comparison.
- **df-only proxy arm** (Sonnet 4).
- **Refit confound** (Sonnet 1, Sol 5): `pf` frozen-codebook twins; `qp` compared with `pf`; per-arm `pt_codebooks` and
  RMSE.
- **Bytes ≠ postings** (Sonnet 2): bytes as the size axis; "posting-matched".
- **Statistics** (Sonnet 5, Sol 9): 26-test primary Dev family, separate secondary family, bootstrap CIs, roster
  validation, empty-result topics, empty-reference overlap.
- **Provenance and leakage** (Sol 4, Neon F6, critical): payload, vocab and ptset hashes bound in `pt_counts.tsv` and
  re-checked; forbid lists; duplicate-qid refusal; `train_tune5k` described correctly; pilot timing decisions on Train.
- **Independent verify** (Sol 7, Neon F7, critical; Sonnet Q5): streaming `RinvReader`, two passes, full `K*`, codebook
  points, nesting, separate module, Python subset check, a pruning-specific verification record.
- **Memory** (Neon F4, Sonnet 8, Sol 8): in-place ρ chains per arm; pruned-f32 on the grid via `Slot::Identity`; table
  rebuilt from Phase 2 measurements.
- **Latency** (Neon F5, Sonnet 6): seeded mirrored permutations including `U`; thermal pre-run; atomic sessions; mirror
  agreement reported; anchor and 3% gate kept as specified by the user.
- **Runtime and counts** (Sonnet 7, Sol 8, Neon F8a): recomputed; untimed arms stated.
- **Cost from df tables** and scale exponent per artifact (Sol 10, Sonnet 10); pid-decile retention (Sol 2);
  diagnostics (Sonnet 10, 11); naming fix (Neon F8c); "no new external dependencies" (Sonnet 12).
- **Literature position** (§0) from the Hydrogen check.

## 15. Change log (revision 2 → 3, code review of chunk B)

- **Provenance** (Sol F1, Neon F4/F6): `train-pt-manifest v2` with per-model payloads and hashed exclusion sources;
  `pt` enforces it; the `pt_counts` header has exactly eight keys, checked in full by `build` and `verify`.
- **Stamped references** (Sol F2/F3, Neon F7): `--nested-with` and `--cost-match-from` need current
  `prune-verified.json` stamps; `a0c` records bind the pq-a1 artifact by hash; `--cost-match-from` takes the `.lsx`.
- **Verify memory and strength** (Sol F4/F5, Neon F1/F3): direct grid rebuild instead of an `InvertedIndex`; byte-for-
  byte re-materialization; fixed packing required; config checked against the Phase 2 record.
- **Build robustness** (Sol F6/F7, Neon F9): resume only on identical records, all-or-nothing artifacts, disjoint
  run and output trees, exclusive run staging, ρ ≥ 1, `a0c` ρ < 100.
- **Python check** (Sol F9, Neon F2): streaming batches, empty terms, explicit `SKIP` for `qp`, pt hash binding.
- **Declined** (Neon F5): caching the full-rinv sha256 across `verify` calls. Each call still hashes the whole rinv
  (≈ 33 min of SPLADE verify time in total, within the run budget) so that no verification depends on state left by
  another one.

### 15.1 Round 2 (Sol re-review)

- Manifest exclusions carry a required `role` (`train_tune5k`, `dev`, `dl19`, `dl20`, each exactly once), and relative
  paths resolve against the manifest's `root` (`../..`, the project root), not the caller's working directory.
- `PruneRecord.config_sha256` (sha256 of the resolved config) is checked by `verify` and is part of `same_inputs`
  (resume, nesting, cost match).
- `verify` recomputes every `meta.json` field the Phase 4 tables read and refuses any difference: removed counts and
  costs, removed raw and cost-weighted mass (relative 1e-9), emptied documents and lists, df strata, pid deciles, the
  `τ` bits, the factor hash, the tie set (count, removed, deciles), `fit.{pt_codebooks, pt_posting_share, error}`,
  `written` and `space_report`. The stamp binds the `meta.json` bytes it parsed and the `.lsx` bytes it compared;
  references also re-hash their `.vocab`.
- `build` resume: a present artifact without a current stamp has its fit recomputed before it is kept. Each pruned-f32
  run directory holds a `runs.json` binding (keep-set fields, `k`, every set's name, format and file hashes); a
  directory with another binding or a missing run is refused.
- Every budget must keep at least one posting (checked before loading and after each step).
- Round 2 (Neon): `--f32-runs` and `--out` are created before their canonical paths are compared (dangling symlinks,
  `..`); the partial-artifact preflight does not follow symlinks; `lsr lsx dump-terms --binary` emits `(u32 term,
  u32 doc)` pairs, which the Python keep-set check reads with `np.fromfile` (Neon measured the text parse at 70% of a
  ≈ 7.4 min DeepImpact all-terms check); the first mismatch is found in linear time; `--out` publishes the record
  atomically, only for OK or SKIP, with the `.lsx`, `meta.json` and pt hashes.
- `lsr prune stamp-check --lsx … [--phase3-only]`: the single current-stamp check for scripts (Phase 3 stamp plus
  `read_verified`), printing one JSON line per artifact.

### 15.2 Chunk C round 2 (Sol + Neon, real `lsr` on the synthetic toy)

- The verify stamp's `cost_match_from` is an object, `{artifact_id, lsx_sha256, meta_sha256, retained_cost}` (it was a
  path string). `stamp-check` refuses a stamp whose entry differs from the hash-bound `meta.json` `cost_match` record.
- A `stamp-check` success line also prints the stamp's `inputs` (`rinv_sha256_prefix`, `pt_counts_sha256`,
  `ptset_meta_sha256`, `vocab_sha256`), `config` and `config_sha256`. The driver compares them with the current inputs,
  hashing each shared input once per stage.
- `runs.json` also records `runs: {set: sha256 of <set>.trec}`. `build` resume refuses an edited run or another set
  count. The driver's `f32.done.json` checks the full `runs.json`.
- `lsr prune config-digest --configs F --phase2-configs R --config ID` prints `{config, config_sha256}` for the resolved
  config, after checking it against its Phase 2 record, using the same code path as `build`. The driver's per-stage
  inputs record carries this digest, so a changed config makes every stamp, identity-gate and keep-check record stale.
  Comparing sibling stamps would not catch this, since they all share the old digest.

### 15.3 Chunk C round 3 (Sol + Neon)

- `lsr prune build --recover-interrupted` removes abandoned staging directories and the side files of an artifact whose
  `.lsx` is absent. The `.lsx` is always renamed last, so it is the commit point. Only a caller holding the driver's
  kernel lock may pass it. A `.lsx` without its side files is still refused.
- `stamp-check --phase3-only` also prints `vocab_sha256` for the base `.lsx.vocab`.
- `verify` (`pf`/`qp`) unmaps the rinv while fitting the unpruned grid. The 24 GB abort rule (§4.3) applies to the
  macOS peak memory footprint. `/usr/bin/time -l` max RSS also counts clean mmapped file pages; both are recorded.
- The `a0c` cost-match reference must also share `config_sha256` at build time.

### 15.4 Chunk C round 4

- Every `lsr prune build` holds an exclusive kernel lock on `<out>/.prune-build.lock`, and on `<f32-runs>/.prune-build.lock`
  when runs are written. A second build on the same directory is refused.
- `--recover-interrupted` removes only regular files at sidecar paths, and staging directories whose entries are all
  files a build stages there. Anything else is refused and left for inspection.

### 15.5 Chunk C round 6

- `lsr prune verify --no-stamp` runs every check of `verify` and publishes nothing. If a `.prune-verified.json` exists,
  it must hold exactly the bytes this run would write. The driver uses it to repeat a missing pilot verify measurement
  without replacing published stamps.
- `session-finish` compares the session's start identities before refreshing any stamp. A changed file seals the
  attempt INVALID with cause `identity`; an identity drift found later in finish is sealed the same way before
  exit 5.
- A cached `pt_counts.tsv` must have 3 columns per row on SPLADE (term, count, qsum) and 2 on DeepImpact.
- A search input binding must have format `p4-search-bound v1` and cover exactly the search's query, qid,
  restriction-list and reference paths.
