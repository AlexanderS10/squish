#!/usr/bin/env bash
# Encode every query set the project needs with naver/splade-v3 (CPU, fp32), into data/splade-v3/encoded/.
# Dev Small is re-encoded only as a consistency check against the bundled queries.bin.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv-encode/bin/python -I scripts/encode_splade_queries.py"
M=(--model data/models/splade-v3 --mapping data/splade-v3/token_to_id_mapping.json)
O=data/splade-v3/encoded
mkdir -p "$O" results/phase1
# Gate first: abort before producing any downstream encodings if the encoder drifts.
$PY verify "${M[@]}" --queries data/msmarco/queries.dev.small.tsv --ref-bin data/splade-v3/queries.bin \
    --ref-ids data/splade-v3/queries_ids.npy --report results/phase1/splade_query_encoding_verify.json
$PY encode "${M[@]}" --queries data/trec-dl/msmarco-test2019-queries.tsv.gz --out $O/dl19
$PY encode "${M[@]}" --queries data/trec-dl/msmarco-test2020-queries.tsv.gz --out $O/dl20
$PY encode "${M[@]}" --queries data/msmarco/queries.dev.small.tsv --out $O/dev_small_reencoded
# Train sample for leakage-free p_t estimation (cost-aware pruning). Never Dev / DL.
$PY encode "${M[@]}" --queries data/msmarco/queries.train.tsv --sample 50000 --seed 13 --out $O/train_sample50k_seed13
