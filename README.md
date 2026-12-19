# SQUISH

**Sparse QUantized Index SHrinking for SPLADE and other learned sparse models.**

Final project for CS-GY 6913 Web Search Engines (NYU Tandon, Fall 2026) by Alexander Sanchez (fas6501).

The report is submitted as a separate PDF. In the GitHub repository it is [`report/main.pdf`](report/main.pdf),
with its LaTeX source.

SQUISH is a Rust search engine and a set of experiments that try to make learned sparse indexes smaller and faster.
Every experiment runs on the full 8,841,823-passage MS MARCO v1 corpus, with three models in the same engine:
BM25, DeepImpact and SPLADE-v3.

## Main results

- **The "raw" SPLADE-v3 weights are already coarse.** They are stored as 32-bit floats but take only 20,718
  distinct values (a log1p(fp16) grid, about 14.3 bits).
- **4 bits per impact is enough with the right codebook.** Per-term k-means codebooks, weighted by w², have
  the best or tied-best MRR@10 at 4 bits on every model, at 14.0 to 16.6 bits per posting in total.
- **The codebook affects speed too.** With exact MaxScore, these codebooks run up to 2.5× faster than linear ones on
  DeepImpact. Postings clipping speeds up DeepImpact by 1.5 to 3.9× but gives little or no gain on SPLADE.
- **Cost-aware static pruning did not work.** Removing postings by w/p (impact divided by how often the term
  shows up in queries) lost 0.021 to 0.034 MRR@10 to plain impact-first pruning at the same expected cost.
  It was significantly worse in all 26 pre-planned primary tests.
- **A tie-breaking trap.** `trec_eval` breaks score ties by document id. At low bit widths this changes MRR by
  enough to flip conclusions, so the results use tie-aware metrics.

## Where each part of the report lives

| Report section | Scripts | Results |
|---|---|---|
| Experimental setup (baseline check: exhaustive search reproduces published scores) | `scripts/gate0.sh` | [`results/phase0.md`](results/phase0.md), `results/phase0/` |
| How the three models differ | `scripts/phase1_profile.sh`, `scripts/eval_learned_dl.sh` | [`results/phase1.md`](results/phase1.md), `results/phase1/` |
| Impact quantization | `scripts/phase2_*` | [`results/phase2.md`](results/phase2.md), `results/phase2/` |
| MaxScore and postings clipping | `scripts/phase3_*` | [`results/phase3.md`](results/phase3.md), `results/phase3/` |
| Cost-aware static pruning | `scripts/phase4_*` | [`results/phase4.md`](results/phase4.md), `results/phase4/` |
| Report figures | `scripts/plot_report_figures.py` | `report/figures/` (created if missing) |

Each `results/*.md` file is a full write-up of that part, with more tables and checks than the report has room for.

## Repository layout

```
report/     the report: LaTeX source, PDF and figures (GitHub repository only)
crates/     the Rust engine (one crate per job)
  common      shared types and helpers
  ingest      readers for the SPLADE binary, DeepImpact JSONL and the BM25 text collection
  index       compressed 128-posting block index
  query       exhaustive search and fixed-point MaxScore
  profiler    weight and posting-list diagnostics
  quantize    codebooks (linear, log, quantile, weighted k-means), clipping, space accounting
  prune       static pruning
  cli         the `lsr` command-line tool
scripts/    data download, query encoding, experiment drivers, statistics and plots (Python tests in scripts/tests)
results/    small tracked result tables and figures
```

The datasets, indexes and raw run files are not included (they take about 350 GB). The scripts download and rebuild
them into `data/`, `indexes/`, `runs/`, `artifacts/` and `logs/`.

## Requirements

- Rust (edition 2024) and Cargo
- Python 3 with the packages in `scripts/requirements-analysis.txt` (for statistics and plots), in `.venv/`
- A separate `.venv-encode/` with PyTorch and `transformers`, only for encoding queries with `naver/splade-v3`
- `trec_eval` at `/usr/local/bin/trec_eval`
- About 32 GB of RAM. The indexes fit in memory. Everything was run on a 6-core Intel i9-8950HK MacBook.

## Building and running

### Quick check (no data needed)

```sh
cargo build --release -p cli      # builds target/release/lsr
cargo test                        # unit and equivalence tests on small built-in toy indexes
target/release/lsr --help
.venv/bin/python -I scripts/tests/test_phase4.py   # script tests on toy fixtures
```

### Full reproduction

This needs the full datasets, about 350 GB of free disk, and several days of compute on a laptop. Always run
experiments with release builds. Each driver script lists its stages and options in the comment at its top.
The rough order is:

1. `scripts/download_data.sh all` downloads and checks every dataset (see Data below).
2. `scripts/gate0.sh` builds the raw indexes and checks that exhaustive search reproduces the published scores.
3. `scripts/encode_all_queries.sh` encodes the TREC DL and Train queries with SPLADE-v3. It first re-encodes Dev
   Small and stops if the result does not match the bundled query vectors.
4. `scripts/phase1_profile.sh`, then `scripts/phase2_sweep.sh <model>`, `scripts/phase3_run.sh <model> <stages>`
   and `scripts/phase4_run.sh <model> <stages>` run the experiments for each report section.
5. `.venv/bin/python -I scripts/plot_report_figures.py` redraws the report figures from `results/`.

In the GitHub repository, the report is built with [Tectonic](https://tectonic-typesetting.github.io/): `cd report && tectonic main.tex`.

### Evaluation flags

```sh
trec_eval -c -M 10 -m recip_rank <qrels> <run>        # MRR@10, MS MARCO Dev (binary qrels)
trec_eval -c -l 2 -M 10 -m recip_rank <qrels> <run>   # MRR@10, TREC DL 2019/2020 (graded qrels)
trec_eval -c -m ndcg_cut.10 <qrels> <run>             # NDCG@10
```

## Data

All data lives in the git-ignored `data/` folder. `scripts/download_data.sh` fetches it from the official sources
and checks every file against a published checksum where one exists. Archives are only downloaded and checked by
the script. List their members before extracting, and extract with `--no-same-owner`.

| Data | Source | Check |
|---|---|---|
| MS MARCO v1 passages, Dev Small and Train queries, qrels | Microsoft (`msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking/`) | Published MD5 |
| TREC DL 2019 and 2020 queries and graded qrels | Microsoft and NIST (`trec.nist.gov/data/deep/`) | Published MD5 (2020 qrels: none published) |
| DeepImpact-encoded corpus and Dev Small queries | Castorini, University of Waterloo (`rgw.cs.uwaterloo.ca/JIMMYLIN-bucket0/data/`) | Server MD5 (see notes) |
| SPLADE-v3 document and Dev Small query vectors (raw f32) | Hugging Face `tuskanny/sparse-msmarco-splade-v3`, pinned to commit `234a3f87` | Hugging Face SHA-256 |
| SPLADE-v3 model, for query encoding | Hugging Face `naver/splade-v3` (gated, needs a token and license acceptance) | Pinned revision |

Notes:

- **DeepImpact checksum.** The archive matches the MD5 in the server metadata (`73843885b503af3c8b3ee62e5f5a9900`),
  not the one in the Pyserini docs. It reproduces the published Dev Small MRR@10 (0.3274 vs. 0.3252), so it is the
  genuine corpus.
- **DeepImpact weights are already 8-bit integers** (0 to 255) stored as JSON floats.
- **The SPLADE `doc_ids.npy` is not in passage-id order.** It is a permutation made of 60 shards in mixed order.
  Ingestion maps every row to its passage id so all three models share one docID space, and `groundtruth.tsv`
  rows are mapped the same way.
- **Safe loading.** `.npy` files are loaded with `allow_pickle=False`. The SPLADE model ships as `pytorch_model.bin`,
  so it is loaded with `weights_only=True`.
- **Licenses.** MS MARCO is for non-commercial research only. The `naver/splade-v3` model is CC BY-NC-SA 4.0.
