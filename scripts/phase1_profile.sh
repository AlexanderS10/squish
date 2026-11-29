#!/usr/bin/env bash
# Phase 1 runner: profile the BM25, DeepImpact and SPLADE-v3 raw f32 indexes and plot the
# results (docs/phase1-profiler-spec.md).
#
#   results/phase1/**     small tracked summaries and figures
#   artifacts/phase1/**   large per-term tables (git-ignored)
#
# Needs the Gate 0 indexes (scripts/gate0.sh). A missing Dev Small oracle run is regenerated.
# Safe to re-run: every output is deterministic and simply overwritten.
# Memory: up to ~12 GB per single-model step, ~20 GB for the three-index comparison.
#
# Usage (from anywhere):  scripts/phase1_profile.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LSR=target/release/lsr
PY=.venv/bin/python
D=data

SPLADE_IDX=indexes/splade-v3.f32.rinv
DI_IDX=indexes/deepimpact.f32.rinv
BM25_IDX=indexes/bm25-k1_0.82-b_0.68.f32.rinv

# Fail before the expensive steps if something is missing.
for idx in "$BM25_IDX" "$DI_IDX" "$SPLADE_IDX"; do
  for f in "$idx" "$idx.vocab" "$idx.meta.json"; do
    [[ -f $f ]] || { echo "missing $f (run scripts/gate0.sh first)" >&2; exit 1; }
  done
done
"$PY" -I -c 'import matplotlib' || {
  echo "matplotlib missing: .venv/bin/pip install -r scripts/requirements-analysis.txt" >&2
  exit 1
}

cargo build --release -p cli
mkdir -p logs runs results/phase1 artifacts/phase1

# profile <model> <index> <dev run name> <query format> <queries> [extra query args...]
profile() {
  local model=$1 idx=$2 name=$3 fmt=$4 queries=$5
  shift 5
  local run="runs/$name.trec"
  if [[ ! -f $run ]]; then
    echo "== $model: oracle run $run is missing; searching"
    # Write under a temporary name so an interrupted search is never mistaken for a full run.
    "$LSR" search --index "$idx" --format "$fmt" --queries "$queries" "$@" --k 1000 \
      --run-name "$name" --out "$run.tmp" >/dev/null
    mv "$run.tmp" "$run"
  fi
  echo "== $model: global"
  "$LSR" profile global --index "$idx" --model "$model" 2>&1 | tee "logs/phase1_global_$model.log"
  echo "== $model: terms"
  "$LSR" profile terms --index "$idx" --model "$model" \
    --format "$fmt" --queries "$queries" "$@" --run "$run" 2>&1 |
    tee "logs/phase1_terms_$model.log"
}

profile bm25 "$BM25_IDX" bm25-k1_0.82-b_0.68.dev text $D/msmarco/queries.dev.small.tsv
profile deepimpact "$DI_IDX" deepimpact.f32.dev pretokenized \
  $D/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz
profile splade "$SPLADE_IDX" splade-v3.f32.dev splade-bin $D/splade-v3/queries.bin \
  --qids $D/splade-v3/queries_ids.npy

echo "== compare"
"$LSR" profile compare --bm25 "$BM25_IDX" --deepimpact "$DI_IDX" --splade "$SPLADE_IDX" \
  --terms kangaroo,dog,the,what,cancer,money,python,nyu --strata-sample 5 --seed 42 \
  2>&1 | tee logs/phase1_compare.log

echo "== plots"
"$PY" -I scripts/plot_phase1.py --strict

echo
echo "Done: results/phase1/ (summaries, figures), artifacts/phase1/ (per-term tables)."
