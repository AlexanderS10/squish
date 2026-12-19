# Phase 1: Query Encoding & Three-Model Diagnostics (2026-11-29)

Reproduce:
1. `scripts/fetch_splade_model.py`
2. `scripts/encode_all_queries.sh`
3. `scripts/deepimpact_queries.py verify data/msmarco/queries.dev.small.tsv data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz`, then `convert` for each DL query file
4. `scripts/eval_learned_dl.sh`
5. `scripts/phase1_profile.sh`

Summaries are in `results/phase1/**`, figures in `results/phase1/figures/`, and per-term tables in `artifacts/phase1/` (git-ignored).
Diagnostics use the raw `f32` oracle indexes from Gate 0. Query-weighted views use **Dev Small**, for analysis only; nothing in this phase is tuned on it.

## 1. Query sets (all verified before use)

| Set | Model | How | Verification |
|---|---|---|---|
| DL19 / DL20 (200 + 200) | SPLADE-v3 | `naver/splade-v3`@`fdfeceb9`, CPU fp32, max-pool `log1p(relu(logits))` | see below |
| Train sample (50,000, seed 13) | SPLADE-v3 | same | for $p_t$ estimation only, never evaluation |
| DL19 / DL20 | DeepImpact | clean-room port of DI4IR `cleanQ` + dedup | **6,980 / 6,980** Dev Small term sets identical to Castorini's official file |

**SPLADE encoder gate.** CPU fp32 cannot reproduce the bundled vectors bit-for-bit (see §2.1), so there are two gates.
- **Vector-level gate (6,980 Dev Small queries):** minimum cosine **0.9999978**; nonzero terms identical on 97.0% of queries; every term that differs has weight ≤ 0.0046 (max 0.00451). Passed.
- **Retrieval-level gate:** re-encoded Dev Small gives MRR@10 **0.4028** vs 0.4027 with the bundled vectors. Overlap@10 is **0.9996**, with 6,954 / 6,980 queries having an identical top-10; Overlap@1000 is 0.9995.

**Learned models on TREC DL (new):**

| System | DL19 nDCG@10 | DL20 nDCG@10 | DL19 / DL20 MRR@10 (`-l 2`) | R@1000 (`-l 2`) |
|---|---:|---:|---:|---:|
| SPLADE-v3 | **0.7219** (paper ≈ 0.723) | **0.7512** (≈ 0.754) | 0.8547 / 0.8573 | 0.8797 / 0.9067 |
| DeepImpact | **0.6964** | **0.6524** | 0.8634 / 0.8226 | 0.8061 / 0.8336 |
| BM25 (0.9/0.4), from Gate 0 | 0.5011 | 0.4801 | 0.6911 / 0.6560 | 0.7598 / 0.7884 |

## 2. Findings

### 2.1 The "raw f32" SPLADE-v3 vectors are already a ~14.3-bit log-like code (new, verified)
- **Only 20,700 distinct values** across all 1.5B SPLADE postings. BM25 has 3.6M; DeepImpact has 256.
- **Every SPLADE document weight equals `log1p(x)` for an fp16 value `x`, to within 1 ulp** (19,948 bit-exact, 752 at 1 ulp).
- **The weights map one-to-one onto 20,700 of the 20,718 positive fp16 values in range.** The bundled vectors were therefore produced by a forward pass computed in fp16, followed by `log1p(relu(·))`.
- **Consequences:**
  - The real uncompressed baseline is a **20,718-level (log₂ ≈ 14.34-bit) non-uniform codebook**, not 32-bit floats.
  - The global minimum **5.96e-8 = log1p(2⁻²⁴), the smallest fp16 subnormal**. That floor is a numerical artifact, not learned behavior.
  - This also explains why a CPU fp32 encoder cannot match the bundled query weights exactly: the reference ran fp16 matmuls.
- **Negative result:** rounding our fp32 logits to fp16 does not close the gap. The gap comes from the fp16 network computation, not the final rounding.

### 2.2 The floor: where postings are vs. where score is
Lowest-k% postings and their share of total weight mass:

| Model | lowest 1% (mass) | lowest 10% (mass) | lowest 50% (mass) | share ≤ 5% of max (postings / mass) | share ≤ 10% of max |
|---|---|---|---|---|---|
| BM25 | 0.27% | 3.9% | 32.0% | 0.2% / 0.05% | 11.8% / 4.8% |
| DeepImpact | 0.07% | 2.1% | 25.9% | 4.7% / 0.7% | 18.6% / 5.5% |
| **SPLADE-v3** | **0.006%** | **0.6%** | **17.0%** | **23.6% / 3.5%** | **42.9% / 12.2%** |

- **SPLADE has a heavy low tail.** 23.6% of its postings sit below 5% of the global max but carry only 3.5% of the weight mass. Below an absolute weight of 0.1 are 13.3% of postings carrying 1.1% of the mass.
- **This is where static pruning and a floor clamp have room, and where equal-mass quantile or plain Lloyd-Max codebooks would waste their levels.**
- DeepImpact's floor is its 8-bit grid: integer values 1–256, with 742K postings at the minimum.

### 2.3 Term upper bounds are far more skewed in learned models (Fig. 3)
Median across query-term occurrences:
- **max/median of the term's list:** BM25 ≈ 1.6×, DeepImpact ≈ 2.5–4×, **SPLADE ≈ 6–7×**.
- **max/p99:** BM25 ≈ 1.15, SPLADE ≈ 1.5, DeepImpact ≈ 1.5 with a long tail to 3.5.

A list's MaxScore is set by a handful of outlier postings, so the bound is loose for almost every document.

### 2.4 Why MaxScore helps less on SPLADE: upper-bound tightness (Fig. 4)
We compute the fraction of postings that sit in lists MaxScore can skip at the **true** final threshold. This is an idealized oracle: a cumulative prefix of terms sorted by `w_q·max` whose summed bounds stay below the threshold. At the top-10 cut-off `s10`:

| Model | median skippable postings | p10 | min |
|---|---:|---:|---:|
| BM25 | 97.2% | 81.9% | 0% |
| DeepImpact | 96.2% | 44.0% | 0% |
| **SPLADE-v3** | **81.6%** | **65.9%** | **34.1%** |

- **SPLADE's queries are long (24.5 terms) and nearly every term is expanded and high-DF.** 79% of SPLADE query-term occurrences hit lists with df between 10⁵ and 10⁶, versus 48% for BM25.
- **So even with a perfect threshold, about 18% of SPLADE's postings remain essential.** At about 10.3M postings per query, that is ≈ 1.9M postings that must be decoded.
- **At the top-1000 cut-off the skippable share drops further:** SPLADE ≈ 64% (mean), DeepImpact ≈ 62%, BM25 ≈ 73%.

### 2.5 Document expansion: the same word, three very different lists (case studies, Fig. 6)
List size relative to BM25's lexical list (expansion factor), and the share of postings in documents that don't contain the word:

| Term | BM25 df | DeepImpact (×, expansion share) | SPLADE-v3 (×, expansion share) |
|---|---:|---|---|
| kangaroo | 1,783 | 0.97×, 8.7% | **14.1×, 92.9%** |
| python | 3,093 | 3.1×, 68.9% | **17.8×, 94.4%** |
| nyu | 622 | 2.1×, 52.8% | 7.7×, 87.0% |
| dog | 75,317 | 1.19×, 24.9% | 3.6×, 72.4% |
| cancer | 76,659 | 1.32×, 27.4% | 3.8×, 73.8% |
| money | 98,404 | 3.2×, 69.1% | 5.6×, 83.2% |

- **SPLADE keeps nearly every lexical posting.** "dog" covers 99.9% of BM25's list.
- **The rest of SPLADE's postings are many low-weight expansion postings.** For "kangaroo", 93% of postings are expansions but hold only 66.5% of the mass. Lexical postings have median 3.10 and minimum 0.75, while expansions extend down to the floor.
- **DeepImpact also expands, through its learned document expansion.** For "what" it has 8.5× more postings, all at low weight: expansion median 9 and p90 24 on a 1–256 scale, similar to its lexical postings (median 8).
- **Implication:** the low-weight floor in §2.2 is largely made of expansion postings. Low-impact-first static pruning on SPLADE is therefore mostly **un-expansion**.

## 3. What this means for Phase 2 (quantization)
1. **Baseline:** quantization must be reported relative to SPLADE's **~14.3-bit fp16-log grid** and DeepImpact's **8-bit** grid. "32-bit floats" is the wrong reference.
2. **Floor clamp:** the floor sweep should start well above 1e-4. Below a weight of 1e-3 are only 0.14% of postings and essentially no mass. Clamping at 0.01 affects 1.4% of postings and 0.01% of mass.
3. **Codebook design:** a 4-bit codebook must spend its 16 levels on the range from roughly the median to the per-term max. That range holds the mass, while about 40% of SPLADE's postings sit in the bottom 10% of the range. This supports weighted k-means with p ≥ 1, and per-term codebooks given the 6–7× max/median skew.
4. **Clipping:** a few outlier postings set each list's upper bound (§2.3). This motivates `high_t`/`low_t` clipping for both MaxScore and exception coding.

## 4. Verification of the measurement code
- **Design spec:** git history, commit `79227f6`; implemented by the Sonnet writer.
- **Terra reviews (GPT-6.1), in parts, while Neon was still blocked by account verification:**
  - Encoder/plot scripts: 2 findings, both fixed. The encoder verification now enforces pass/fail thresholds and runs before any downstream encoding. The floor CDF is labelled as binned, with exact points overlaid.
  - Comparison code, CLI, and plot field mapping: 1 minor finding, fixed (histogram filenames are now injective). Profiler tests: 32 passed.
  - Statistics, global, terms and UB code: 1 important + 1 minor finding, both fixed.
    - The run check only re-scored the run's own documents, so a correctly scored approximate run would have passed. `lsr profile terms` now
      **re-runs exhaustive top-1000 search on a deterministic sample of 64 queries and requires identical ranked lists.** All three
      oracle runs pass with 64 / 64 identical and score difference 0. A regression test covers a correctly scored non-top run.
    - The tie policy for the "top-x% longest lists" cost shares is now recorded in the output.
- **Independent recomputation by the orchestrator, from the raw `.rinv` files with NumPy:**
  - BM25 global percentiles (13 / 13), all floor fractions, and the distinct-value count: exact.
  - DeepImpact per-term df / p50 / p99 / max / mean: 300 / 300 sampled terms match.
  - UB tightness (ΣUB, s10, skippable terms and postings): 200 / 200 sampled queries match. The single apparent mismatch was a tie between equal upper bounds, which the profiler breaks deterministically by putting the longer list first (`ub.rs:72`).
- **Refactor check:** after `lsr search` was refactored, the text, pretokenized and splade-bin searches each reproduce earlier run files byte for byte.
- **Neon review (Gemini 4 Neon), whole of Phase 1:** statistics, case studies, encoders, eval flags and plot field mapping checked with no issues. 5 minor findings and 1 nit, all fixed:
  - **Rounding in the upper-bound analysis.** Upper bounds were computed in f64 but scores accumulate in f32, so a top-k document sitting exactly at a list's maximum could look skippable. Bounds now use the same f32 product as the scorer, and "below the threshold" needs a 1e-5 relative margin. This could not fire on Phase 1 data (max s10/ΣUB = 0.972). After the fix, all skippable term and posting counts are unchanged; only ΣUB moved, by ≤ 5e-8 relative.
  - **NaN / ±inf scores in run files** are now rejected when the file is read.
  - **DeepImpact `verify`** now requires every reference qid to appear exactly once and match, and fails on an empty reference. The CLI uses `argparse`. Re-verified: 6,980 / 6,980; DL query files byte-identical.
  - **`eval_learned_dl.sh`** fails if the re-encoded Dev Small vectors or either MRR@10 row are missing, instead of silently passing.
  - Two numbers in this write-up corrected.
- **Tests:** 81 pass; clippy and fmt are clean.
