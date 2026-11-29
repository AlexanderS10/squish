#!/usr/bin/env bash
# Phase 1: TREC DL 2019/2020 for the learned models (needs encoded / preprocessed queries) and the
# SPLADE re-encoding consistency check on Dev Small. Writes results/phase1/learned_eval.tsv.
set -euo pipefail
cd "$(dirname "$0")/.."
TE=/usr/local/bin/trec_eval; LSR=target/release/lsr; E=data/splade-v3/encoded
OUT=results/phase1/learned_eval.tsv
printf 'run\tqrels\tmetric\tvalue\n' > "$OUT"
row() { local run=$1 q=$2 label=$3; shift 3
  printf '%s\t%s\t%s\t%s\n' "$run" "$(basename "$q")" "$label" "$("$TE" "$@" "$q" "runs/$run.trec" | awk 'NR==1{print $3}')" | tee -a "$OUT"; }
dl() { row "$1" "$2" MRR@10 -c -l 2 -M 10 -m recip_rank; row "$1" "$2" nDCG@10 -c -m ndcg_cut.10; row "$1" "$2" recall@1000 -c -l 2 -m recall.1000; }
dev() { row "$1" data/msmarco/qrels.dev.small.tsv MRR@10 -c -M 10 -m recip_rank; row "$1" data/msmarco/qrels.dev.small.tsv recall@1000 -c -m recall.1000; }
s() { local name=$1 idx=$2; shift 2
  "$LSR" search --index "$idx" --k 1000 --run-name "$name" --out "runs/$name.trec" --report "results/phase1/$name.search.json" "$@" >/dev/null; }
for y in 19 20; do
  q=data/trec-dl/20${y}qrels-pass.txt
  s splade-v3.f32.dl$y indexes/splade-v3.f32.rinv --format splade-bin --queries $E/dl$y.bin --qids $E/dl${y}_ids.npy; dl splade-v3.f32.dl$y $q
  s deepimpact.f32.dl$y indexes/deepimpact.f32.rinv --format pretokenized --queries data/deepimpact/queries/dl$y.deepimpact.tsv; dl deepimpact.f32.dl$y $q
done
# The re-encoded Dev Small run is a required gate, not optional.
[[ -f $E/dev_small_reencoded.bin ]] || { echo "missing $E/dev_small_reencoded.bin (run scripts/encode_all_queries.sh)" >&2; exit 1; }
s splade-v3.f32.dev-reenc indexes/splade-v3.f32.rinv --format splade-bin --queries $E/dev_small_reencoded.bin --qids $E/dev_small_reencoded_ids.npy
dev splade-v3.f32.dev-reenc
# Retrieval-level encoder gate: our CPU fp32 re-encoding of Dev Small must retrieve (almost) the
# same top-10 as the bundled fp16-computed query vectors, and match MRR@10 within 0.003.
python3 -I scripts/run_overlap.py runs/splade-v3.f32.dev-reenc.trec runs/splade-v3.f32.dev.trec \
    --min-overlap10 0.95 > results/phase1/splade_reencoded_overlap.json
a=$(awk '$1=="splade-v3.f32.dev-reenc" && $3=="MRR@10"{print $4}' "$OUT")
b=$(awk '$1=="splade-v3.f32.dev" && $3=="MRR@10"{print $4}' results/gate0.tsv)
num='^[0-9]+(\.[0-9]+)?$'
[[ $a =~ $num && $b =~ $num ]] \
  || { echo "ENCODER GATE FAILED: MRR@10 row missing (re-encoded '$a', bundled '$b')" >&2; exit 1; }
awk -v a="$a" -v b="$b" 'BEGIN{d=a-b; if(d<0)d=-d; printf "re-encoded MRR@10 %s vs bundled %s (|diff| %.4f)\n", a, b, d; exit (d>0.003)}' \
  || { echo "ENCODER GATE FAILED: MRR@10 differs by more than 0.003" >&2; exit 1; }
