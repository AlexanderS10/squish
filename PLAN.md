# Execution Plan: Impact Quantization, Postings Clipping & Cost-Aware Pruning (MS MARCO v1 Primary + Optional OOD/v2 Transfer)

*(Revised after engineering & IR-research reviews by GPT-6.2 Sol and Claude Sonnet 5.5.)*

## Why This Plan Changed from Full MS MARCO v2 → Full MS MARCO v1 Primary

1. **Iteration speed:** Full v2 SPLADE (`tuskanny/msmarcov2`, 138.36M docs, 17.69B postings) requires **970B posting visits** per Dev1 pass (1.4–18+ hours/run on this 6-core/12-thread laptop) and ~41 GB exceeds the 32 GB OS page cache. Full v1 (`tuskanny/sparse-msmarco-splade-v3`, 8.84M docs, 1.50B postings) compresses to **~2.5–3 GB**, fits completely in RAM, and runs sweeps in minutes.
2. **Complete three-model study (Prof. Suel's request):** Full v1 gives matched-corpus **BM25** (already local in `../Vector_Search/marco-data/collection.tsv`), **DeepImpact** (3.6 GB), and **SPLADE-v3** (12.0 GB raw `f32`). No public v2 DeepImpact dump exists.
3. **Complete query & qrel coverage:** `tuskanny/msmarcov2` only includes Dev1 SPLADE query vectors (no Dev2, DL21, DL22, or Train). `tuskanny/sparse-msmarco-splade-v3` explicitly documents its `naver/splade-v3` checkpoint, allowing exact verified CPU encoding of DL19, DL20, and MS MARCO Train queries.

---

## Core Experimental Matrix (Frozen Scope)

1. **Three-Model Diagnostics (MS MARCO v1, 8.84M passages):**
   - BM25 vs. DeepImpact vs. SPLADE-v3: global impact distributions, raw-float vs. integer floor analysis, concrete terms (`"kangaroo"`, `"dog"`, DF strata), and MaxScore skew (`max/p99`, `max/median`).
2. **Quantization Sweep ($b \in \{8, 6, 5, 4, 3\}$, focus on 4-bit):**
   - Uniform / linear (raw & floor-clamped)
   - Exponential / logarithmic (sweeping lower floor clamp on continuous raw SPLADE floats)
   - **Weighted 1D $k$-means** ($w^p$ with $p \in \{0, 1, 2\}$, global & per-term 4-bit codebooks)
   - Empirical quantiles (control)
   - Scored via per-query `LUT[t][code] = w_q[t] * codebook[t][code]` (zero inner-loop overhead).
3. **Postings Clipping (`high_t` / `low_t`, Mackenzie et al. EMNLP 2022):**
   - Exact control (`quantize → clip`): MaxScore speed on DeepImpact and **SPLADE-v3** (untested in original paper).
   - Exception-coding space study (`clip → quantize`): 3–4 bit capped `low_t` + 8-bit `high_t` residuals (~0.35 bits/posting overhead) vs. plain/per-term 4-bit codebooks.
4. **Static Pruning (Matched Retained-Posting Budgets, 4-bit):**
   - Global low-impact-first (size-oriented) vs. cost-aware pruning targeting $\sum_{t \in q} \lvert I_t \rvert$ with Train-only $p_t$.
5. **Metrics Logged on Every Run (Including Negative Results):**
   - Quality: `MRR@10` (Dev Small + DL19/20 `-l 2`), `NDCG@10` (DL19/20) via `/usr/local/bin/trec_eval`.
   - Fidelity: `Overlap@10` and `Overlap@1000` vs. raw `f32` exhaustive oracle.
   - Space: Retained postings, compressed MB, and **total bits/posting** (docIDs + impacts + 128-block metadata + lexicon/codebook).
   - Efficiency: Analytical $\sum_{t \in q} \lvert I_t \rvert$, actual MaxScore postings/chunks decoded, and warm-cache latency (ms/q).

---

## Phased Build Schedule (~3 Weeks Core + Buffer/Stretch)

| Days | Phase | Key Deliverables & Verification Gate |
| --- | --- | --- |
| **1–3** | **Phase 0: Bootstrap & Gate 0** | `.gitignore`, Rust workspace, Seismic `.bin` / DeepImpact JSONL / BM25 readers, 2-pass in-RAM counting inversion (~8.5 GB RAM), download v1 SPLADE-v3 (12 GB) + DeepImpact (3.6 GB) + DL19/20. **Gate 0:** `f32` SPLADE matches `groundtruth.tsv` top-10; DeepImpact ~0.325 MRR@10; BM25 ~0.187 MRR@10. |
| **4–6** | **Phase 1: Query Encoding & Diagnostics** | Encode DL19, DL20, and Train query sample via `naver/splade-v3` on CPU (verify exact match on Dev Small `queries.bin`). Run 3-model profiler (`"kangaroo"`, `"dog"`, floors, MaxScore skew plots). |
| **7–11** | **Phase 2: 4-Bit Quantization Sweep** | Implement `LUT[t][code]` scorer + linear, log (floor-clamp sweep), weighted 1D $k$-means (global & per-term), quantile control across 8/6/5/4/3 bits. Exact total bits/posting accounting validated against serialized blocks. |
| **12–16** | **Phase 3: Serialized Index, MaxScore & Clipping** | 128-posting chunk format (adapted from HW2 codec/directory), verified fixed-point **MaxScore** (100% score-equivalent to exhaustive search, `trec_eval`-safe tie-breaking), and Postings Clipping (`quantize→clip` exact control + `clip→quantize` exception coding). |
| **17–20** | **Phase 4: Cost-Aware Static Pruning** | Train-only $p_t$ estimation; matched-budget size-oriented vs. cost-aware pruning comparison on 4-bit indexes. |
| **21–24** | **Phase 5: Final Benchmarks, Stretch & Report** | Clean warm-cache `--release` sweeps, Pareto plots, full negative-result tables. **Optional Stretch (only if ahead of schedule):** (a) BEIR NQ (3.3 GB Wikipedia OOD transfer), (b) v2 scale-transfer slice (`documents.bin.part_00`, ~15M–40M docs) measuring space, MaxScore latency, and top-$k$ fidelity vs. local `f32` oracle. |

*(Explicitly cut from committed scope to protect the deadline: full v2 BM25, disk-based external TSV sort/merge, WAND / Block-Max WAND, redundancy/near-duplicate document pruning, hand-tuned piecewise formulas before seeing Phase 1 plots.)*
