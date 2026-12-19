#!/usr/bin/env bash
# Baseline check: build raw f32 indexes (if missing), run exhaustive search, evaluate with
# trec_eval, and write results/phase0/gate0.tsv (run <TAB> qrels <TAB> metric <TAB> value).
#
# Targets:
#   SPLADE-v3 vs groundtruth.tsv  ~100% tie-aware match;  Dev Small MRR@10 ~ 0.40
#   DeepImpact  Dev Small MRR@10 ~ 0.325
#   BM25 k1=0.82 b=0.68 Dev Small MRR@10 ~ 0.187 ; k1=0.9 b=0.4 ~ 0.184
#   BM25 DL19 / DL20 nDCG@10 ~ 0.50 / 0.49
#
# Usage (from anywhere):  scripts/gate0.sh
# Existing .rinv files are reused; delete them under indexes/ to force a rebuild.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TREC_EVAL=/usr/local/bin/trec_eval
LSR=target/release/lsr
D=data

cargo build --release -p cli
mkdir -p indexes runs results/phase0 logs

# ---------------------------------------------------------------- indexes
SPLADE_IDX=indexes/splade-v3.f32.rinv
DI_IDX=indexes/deepimpact.f32.rinv
BM25A_IDX=indexes/bm25-k1_0.82-b_0.68.f32.rinv
BM25B_IDX=indexes/bm25-k1_0.9-b_0.4.f32.rinv

if [[ ! -f $SPLADE_IDX ]]; then
  "$LSR" build splade --docs $D/splade-v3/documents.bin --doc-ids $D/splade-v3/doc_ids.npy \
    --vocab $D/splade-v3/token_to_id_mapping.json --out $SPLADE_IDX 2>&1 | tee logs/build_splade.log
fi
if [[ ! -f $DI_IDX ]]; then
  "$LSR" build deepimpact --dir $D/deepimpact/msmarco-passage-deepimpact --out $DI_IDX 2>&1 \
    | tee logs/build_deepimpact.log
fi
if [[ ! -f $BM25A_IDX ]]; then
  "$LSR" build bm25 --collection $D/bm25/collection.tsv --k1 0.82 --b 0.68 --out $BM25A_IDX 2>&1 \
    | tee logs/build_bm25_a.log
fi
if [[ ! -f $BM25B_IDX ]]; then
  "$LSR" build bm25 --collection $D/bm25/collection.tsv --k1 0.9 --b 0.4 --out $BM25B_IDX 2>&1 \
    | tee logs/build_bm25_b.log
fi

# ---------------------------------------------------------------- evaluation helpers
OUT=results/phase0/gate0.tsv
printf 'run\tqrels\tmetric\tvalue\n' > "$OUT"

# row <run> <qrels> <metric-label> <trec_eval args...>   (prints the value in column 3)
row() {
  local run=$1 qrels=$2 label=$3
  shift 3
  local val
  val=$("$TREC_EVAL" "$@" "$qrels" "runs/$run.trec" | awk 'NR==1 {print $3}')
  printf '%s\t%s\t%s\t%s\n' "$run" "$(basename "$qrels")" "$label" "$val" | tee -a "$OUT"
}

eval_dev() { # Dev Small: binary qrels
  local run=$1 q=$D/msmarco/qrels.dev.small.tsv
  row "$run" "$q" 'MRR@10' -c -M 10 -m recip_rank
  row "$run" "$q" 'recall@1000' -c -m recall.1000
}

eval_dl() { # TREC DL: graded qrels (relevant = grade >= 2 for the binary measures)
  local run=$1 q=$2
  row "$run" "$q" 'MRR@10' -c -l 2 -M 10 -m recip_rank
  row "$run" "$q" 'nDCG@10' -c -m ndcg_cut.10
  row "$run" "$q" 'recall@1000' -c -l 2 -m recall.1000
}

search() { # search <name> <index> <format> <queries> [extra args...]
  local name=$1 idx=$2 fmt=$3 q=$4
  shift 4
  "$LSR" search --index "$idx" --format "$fmt" --queries "$q" --k 1000 --run-name "$name" \
    --out "runs/$name.trec" --report "results/phase0/$name.search.json" "$@" > /dev/null
}

DEV=$D/msmarco/queries.dev.small.tsv
DL19=$D/trec-dl/msmarco-test2019-queries.tsv.gz
DL20=$D/trec-dl/msmarco-test2020-queries.tsv.gz
Q19=$D/trec-dl/2019qrels-pass.txt
Q20=$D/trec-dl/2020qrels-pass.txt

# ---------------------------------------------------------------- SPLADE-v3
search splade-v3.f32.dev $SPLADE_IDX splade-bin $D/splade-v3/queries.bin --qids $D/splade-v3/queries_ids.npy
"$LSR" check-gt --run runs/splade-v3.f32.dev.trec --groundtruth $D/splade-v3/groundtruth.tsv \
  --doc-ids $D/splade-v3/doc_ids.npy --qids $D/splade-v3/queries_ids.npy \
  --report results/phase0/splade-v3.f32.gt.json > /dev/null
eval_dev splade-v3.f32.dev

# ---------------------------------------------------------------- DeepImpact
search deepimpact.f32.dev $DI_IDX pretokenized $D/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz
eval_dev deepimpact.f32.dev

# ---------------------------------------------------------------- BM25 (two parameter settings)
for cfg in "bm25-k1_0.82-b_0.68:$BM25A_IDX" "bm25-k1_0.9-b_0.4:$BM25B_IDX"; do
  name=${cfg%%:*}
  idx=${cfg#*:}
  search "$name.dev"  "$idx" text "$DEV"
  search "$name.dl19" "$idx" text "$DL19"
  search "$name.dl20" "$idx" text "$DL20"
  eval_dev "$name.dev"
  eval_dl "$name.dl19" "$Q19"
  eval_dl "$name.dl20" "$Q20"
done

echo
echo "== Baseline results ($OUT) =="
column -t -s "$(printf '\t')" "$OUT"
echo
echo "SPLADE groundtruth check: results/phase0/splade-v3.f32.gt.json"
grep -E '"(num_queries|exact|tie_aware|exact_rate|tie_aware_rate|max_abs_score_diff)"' results/phase0/splade-v3.f32.gt.json
