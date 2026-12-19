# Gate 0 — Raw `f32` Exhaustive Oracle (2026-11-29) — **PASSED**

Reproduce: `scripts/gate0.sh` (raw numbers in `phase0/gate0.tsv`, per-run search stats in `phase0/*.search.json`).
Exhaustive TAAT search, k = 1000, 12 threads, `trec_eval` 10.0 with the flags listed in the README.

## Effectiveness vs. published references

| System | Query set | MRR@10 | nDCG@10 | R@1000 | Reference |
|---|---|---:|---:|---:|---|
| SPLADE-v3 (raw f32) | Dev Small (6,980) | **0.4027** | — | 0.9873 | 0.402 (SPLADE-v3 paper) |
| DeepImpact | Dev Small | **0.3274** | — | 0.9482 | 0.3252 (Pyserini) |
| BM25 k1=0.82 b=0.68 | Dev Small | **0.1870** | — | 0.8598 | 0.1874 (Anserini tuned) |
| BM25 k1=0.9 b=0.4 | Dev Small | **0.1833** | — | 0.8545 | 0.1840 (Anserini default) |
| BM25 k1=0.9 b=0.4 | DL19 (43) | 0.6911 | **0.5011** | 0.7598 | nDCG@10 0.5058 (Anserini) |
| BM25 k1=0.9 b=0.4 | DL20 (54) | 0.6560 | **0.4801** | 0.7884 | nDCG@10 0.4796 (Anserini) |
| BM25 k1=0.82 b=0.68 | DL19 | 0.6862 | 0.4895 | 0.7451 | 0.4973 |
| BM25 k1=0.82 b=0.68 | DL20 | 0.6476 | 0.4848 | 0.8072 | 0.4876 |

**SPLADE-v3 vs. bundled exact `groundtruth.tsv`:** 6,979 / 6,980 queries have the identical top-10 set, and 6,980 / 6,980 match
once ties are allowed for. Max |score diff| = 1.1e-5 (`f32` summation order).

The BM25 analyzer approximates Lucene's (Porter2 stemmer instead of Porter, and no accent folding). It still lands within 0.001 MRR@10 on Dev and
0.008 nDCG@10 on DL. DeepImpact comes in about 0.002 above Pyserini. Plausible causes are tie-breaking and exact `f32` accumulation.
Either way, it confirms the downloaded archive is the genuine DeepImpact corpus, despite the MD5 discrepancy noted in the README ("Data").

## Index statistics (same 8,841,823 passages, docID = MS MARCO pid)

| Model | Terms | Postings | Postings/doc | Max list | Weight min / max / mean | Dropped |
|---|---:|---:|---:|---:|---|---|
| SPLADE-v3 | 28,638 | 1,500,950,638 | 169.8 | 3,039,040 | **5.96e-8** / 3.70 / 0.609 | 0 |
| DeepImpact | 3,514,099 | 628,412,654 | 71.1 | 8,711,539 | 1 / **256** / 56.4 | 4,784,814 zero weights |
| BM25 (0.82/0.68) | 1,415,277 | 268,232,571 | 30.3 | 1,868,152 | 0.257 / 14.89 / 2.94 | 0 |

Early diagnostic notes for Phase 1:
- **SPLADE's raw floor reaches 6e-8**, so the lower clamp threshold is a real knob.
- **DeepImpact's maximum is 256, not 255.** It already uses integer codes, and 0.76% of its stored postings are exact zeros.
- **DeepImpact has 3.5M terms.** Its vocabulary is whole words, not wordpieces.

## Cost of exhaustive evaluation (oracle, not optimized)

| Run | Mean postings visited / query | Wall (all queries) | Mean ms/query (per worker) |
|---|---:|---:|---:|
| SPLADE-v3 Dev | 10.31 M | 203 s | 344 |
| DeepImpact Dev | 3.98 M | 55 s | 93 |
| BM25 Dev | 1.05 M | 44 s | 72 |

SPLADE visits about 72B postings per Dev pass. That is roughly 13× less than the ~970B estimated for MS MARCO v2 Dev1, and it confirms that v1 sweeps
are cheap enough to iterate on. Per-query time is currently dominated by the 35 MB accumulator scan and reset, not the postings themselves; blocked TAAT
would help if exhaustive sweeps become a bottleneck.

## Build cost

| Index | Build time | Peak RSS | `.rinv` size |
|---|---:|---:|---:|
| SPLADE-v3 | 55 s | 24.0 GB (incl. ~12 GB of evictable mmap page cache) | 12.0 GB |
| DeepImpact | 64 s | 17.3 GB | 5.1 GB |
| BM25 (each) | ~60 s | 7.6 GB | 2.2 GB |

## Review

Design spec: git history, commit `79227f6`. Implementation: Sonnet writer. Independent review: Gemini 4 Neon, with 0 critical findings and 2 important ones,
both fixed with regression tests:
1. SPLADE's dropped-posting counter was double-counted across the 2 inversion passes. The value was 0 anyway, so no results changed.
2. The ground-truth checker used the last score instead of the 10th score for lists shorter than 10. Every list had 10 entries, so no results changed.
Minor fixes: `.rinv` saves are now atomic, offsets are checked for monotonicity on load, SPLADE query-term stats are reported, `k1` must be finite,
empty queries short-circuit, and `cli` forbids `unsafe`. After the fixes, the DeepImpact run file is byte-identical to the one from before them.
