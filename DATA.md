# Data Sources & Provenance

All datasets live in the git-ignored `data/` directory and are fetched and verified by
[`scripts/download_data.sh`](scripts/download_data.sh). Sources were checked for
provenance and format safety on **2026-11-28** by an independent reviewer (Gemini 4
Hydrogen, with its own web research) before anything was downloaded.

| Local path | Content | Publisher / URL | Verification | Verdict |
|---|---|---|---|---|
| `data/bm25/collection.tsv` | 8,841,823 MS MARCO v1 passages (text) | Symlink → `../Search_Index/data/raw/collection.tsv` (Microsoft MS MARCO) | Cross-checked against `collection.tsv` inside the official bundle below | SAFE |
| `data/msmarco/collectionandqueries.tar.gz` | `queries.dev.small.tsv`, `qrels.dev.small.tsv`, `queries.train.tsv`, … | Microsoft: `msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking/` (linked from microsoft.github.io/msmarco) | MD5 `31644046b18952c1386cd4564ba2ae69` (published by Microsoft) | SAFE |
| `data/trec-dl/msmarco-test20{19,20}-queries.tsv.gz` | TREC DL 2019/2020 test queries (200 each; judged subsets 43/54) | Microsoft (same host) | MD5 `eda71ecc…368c` / `00a406fb…8600` (published) | SAFE |
| `data/trec-dl/20{19,20}qrels-pass.txt` | Graded qrels (0–3; use `-l 2`) | NIST: `trec.nist.gov/data/deep/` | 2019 MD5 `2f4be390…5ada14` (published by Microsoft); 2020 MD5 `0355ccee…cdd8d1` (observed, none published) | SAFE |
| `data/deepimpact/msmarco-passage-deepimpact.tar` | DeepImpact-encoded v1 corpus (JSONL in `.json.gz` shards) | Castorini / U. Waterloo: `rgw.cs.uwaterloo.ca/JIMMYLIN-bucket0/data/` (Pyserini `docs/experiments-deepimpact.md`) | Pyserini MD5 `fe827eb1…f550` vs. server-metadata MD5 `73843885…9900`; result recorded below | SAFE-WITH-CAVEATS |
| `data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz` | Pre-tokenized DeepImpact Dev Small queries | Castorini: `github.com/castorini/eval` (formerly `anserini-tools`) | none published | SAFE |
| `data/splade-v3/*` | Raw `f32` SPLADE-v3 vectors (Seismic binary), 8,841,823 docs + 6,980 Dev Small queries, exact top-10 ground truth | Hugging Face `tuskanny/sparse-msmarco-splade-v3` (tusKANNy = Seismic/kANNolo group, ISTI-CNR Pisa), pinned to commit `234a3f87` | Hugging Face LFS SHA-256 for `documents.bin`, `doc_ids.npy`, `queries.bin`, `queries_ids.npy` | SAFE-WITH-CAVEATS |

## Caveats & Handling Rules

- **`.npy` files:** headers are `'<U7'` (fixed-width strings), not pickled objects. Always load with
  `np.load(..., allow_pickle=False)`, or parse the raw UTF-32 bytes in Rust.
- **Archives:** list the members before extracting. Reject absolute paths, `..`, and symlinks, and extract with `--no-same-owner`.
- **SPLADE-v3:** this is not a Naver release. Naver publishes the model only. Castorini's
  `msmarco-passage-splade-v3.tar` is integer-quantized, so it can't serve as a raw-`f32` source, but it is a useful cross-check.
- **DeepImpact weights are already 8-bit integers (0–255) stored as JSON floats.** This affects the floor
  and quantization analysis: DeepImpact's "raw" values are themselves an 8-bit uniform code.
- **DeepImpact queries for DL19/DL20:** no pre-tokenized files exist. Use the DeepImpact preprocessing
  `list(set(cleanQ(q).strip().split()))` from `DI4IR/SIGIR2021/src/utils2.py`, and verify it reproduces the
  Dev Small file.
- **`naver/splade-v3` (query encoding, later):** the model is gated (`cc-by-nc-sa-4.0`), so you must accept the license on Hugging Face and
  supply an HF token. It ships `pytorch_model.bin`, not safetensors, so load it in a clean venv with `weights_only=True`.
- **Licensing:** MS MARCO terms restrict use to non-commercial research.

## Verification Log (2026-11-28)

- **Checksums:** all passed (`logs/dl_*.log`). DeepImpact matched the **server-metadata MD5 `73843885b503af3c8b3ee62e5f5a9900`**,
  not the Pyserini-docs MD5. The archive members are dated 2022-06-09, so it was likely re-packed after the docs were written.
  **Confirmed genuine by Gate 0:** Dev Small MRR@10 = 0.3274 vs. Pyserini's 0.3252 (`results/gate0.md`).
- **Archives:** every member is a regular file or folder with a relative path. Extracted with `--no-same-owner --no-same-permissions`.
- **`collection.tsv`:** the official bundle's copy is **byte-identical** to `../Search_Index/data/raw/collection.tsv`, so only the symlink is kept.
- **Counts:** Dev Small 6,980 queries / 7,437 qrels; Train 808,731 queries; DL19 9,260 qrels / 43 judged qids;
  DL20 11,386 qrels / 54 judged qids; DeepImpact 8,841,823 docs (18 shards, ids sequential 0..N−1);
  DeepImpact Dev Small topics 6,980 lines.
- **SPLADE-v3 binaries:** the full structural walk passes (no trailing bytes, component IDs strictly ascending in sampled rows, all
  weights finite). `documents.bin` has 8,841,823 vectors and 1,500,950,638 postings (avg 169.8); `queries.bin` has 6,980 vectors
  (avg 24.5). Vocab has 28,638 terms. Sampled raw weights range from about **6.6e-7** to 3.57.
- **`queries_ids.npy`** is exactly the Dev Small qid list **in the same order** as `queries.dev.small.tsv`.
- **⚠ `doc_ids.npy` is NOT in passage-ID order.** It is a complete permutation of 0..8,841,822, made of 60 contiguous
  ascending shards of about 147,363 docs each, concatenated out of order (row 0 = pid 5157705). Ingestion **must remap
  row → pid** so all three models share one docID space (pid = docID). `groundtruth.tsv` uses **row positions**, so
  map those through `doc_ids` too.
