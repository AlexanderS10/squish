#!/usr/bin/env bash
# Phase 2 sweep for ONE model (spec docs/phase2-quantize-spec.md section 6.4):
#   1. lsr quant sweep over the four query sets (dev, train, dl19, dl20). lsr writes into
#      staging directories and swaps them in only on full success; it REFUSES to start if
#      results/phase2/<m>, runs/phase2/<m> or artifacts/phase2/<m> exist, unless the extra args
#      contain --overwrite.
#   2. trec_eval -q on every run (4 in parallel), against qrels restricted to each set's scored
#      roster; every expected (config x set x metric) output is verified before anything else
#      happens; writes eval.tsv, eval.train.tsv, overlap.train.tsv.
#   3. phase2_select.py <m>   (Train-tune only)
#   4. only if 1-3 succeeded: delete the unselected Dev/Train run files (DL runs and identity
#      are always kept) unless KEEP_RUNS=1
#
# Usage:   scripts/phase2_sweep.sh <splade|deepimpact|bm25> [extra `lsr quant sweep` args]
#          --only / --max-queries make a PARTIAL sweep: it is refused unless PHASE2_TAG is set.
# Pilot:   PHASE2_TAG=-pilot scripts/phase2_sweep.sh splade --max-queries 1000 --batch 8 \
#              --only lin-raw-b4,kmeans-p1-b4,kmeans-pt-p1-b4
#
# Environment:
#   PHASE2_TAG   tag, empty or -name (`pilot` is read as `-pilot`; ^-[A-Za-z0-9_]+$), appended to
#                every output directory (results/phase2/<m><TAG>,
#                runs/phase2/<m><TAG>, artifacts/phase2/<m><TAG>) and for selected / sweep /
#                significance (selected<TAG>.tsv, ...), so a pilot never mixes with or overwrites
#                the real sweep. The tagged name is what the other scripts take as <model>.
#   KEEP_RUNS=1  keep every run file
#   SKIP_SWEEP=1 skip step 1 and redo steps 2-4 from the sweep already on disk
#   SKIP_BUILD=1 do not run `cargo build --release -p cli` first
#   TREC_EVAL    trec_eval binary (default /usr/local/bin/trec_eval)
#
# Evaluation outputs live in artifacts/phase2/<m>/eval/<gen>/, where <gen> hashes the sweep's
# manifest.json and the original qrels: a cached per-query file can only be reused for the very
# same sweep and qrels.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${1:-}
case $MODEL in
  splade | deepimpact | bm25) ;;
  *) echo "usage: $0 <splade|deepimpact|bm25> [extra lsr args]  (got '${MODEL}')" >&2; exit 2 ;;
esac
shift
TAG=${PHASE2_TAG:-}
[[ -z $TAG || $TAG == -* ]] || TAG=-$TAG
if [[ ! $TAG =~ ^(-[A-Za-z0-9_]+)?$ ]]; then
  echo "PHASE2_TAG '${PHASE2_TAG:-}' must be empty or match ^-[A-Za-z0-9_]+$ (e.g. -pilot)" >&2
  exit 2
fi
MD=${MODEL}${TAG}
# Partial sweeps (a subset of configs or queries) must never produce untagged outputs.
for arg in "$@"; do
  case $arg in
    --only | --only=* | --max-queries | --max-queries=*)
      if [[ -z $TAG ]]; then
        echo "$arg makes a partial sweep: set PHASE2_TAG (e.g. PHASE2_TAG=-pilot)" >&2
        exit 2
      fi
      ;;
  esac
done

export TE=${TREC_EVAL:-/usr/local/bin/trec_eval}
LSR=target/release/lsr
R=results/phase2/$MD
A=artifacts/phase2/$MD
RUNS=runs/phase2/$MD
mkdir -p logs
exec > >(tee -a "logs/phase2_$MD.log") 2>&1
echo "== phase2_sweep $MD  $(date '+%Y-%m-%d %H:%M:%S')  args: $*"

TUNE=results/phase2/train_tune5k.qids

EXTRA=()
case $MODEL in
  splade)
    INDEX=indexes/splade-v3.f32.rinv
    E=data/splade-v3/encoded
    SETS=(
      --set "name=dev,format=splade-bin,queries=data/splade-v3/queries.bin,qids=data/splade-v3/queries_ids.npy,oracle=runs/splade-v3.f32.dev.trec"
      --set "name=train,format=splade-bin,queries=$E/train_sample50k_seed13.bin,qids=$E/train_sample50k_seed13_ids.npy,qid-list=$TUNE"
      --set "name=dl19,format=splade-bin,queries=$E/dl19.bin,qids=$E/dl19_ids.npy,oracle=runs/splade-v3.f32.dl19.trec"
      --set "name=dl20,format=splade-bin,queries=$E/dl20.bin,qids=$E/dl20_ids.npy,oracle=runs/splade-v3.f32.dl20.trec"
    )
    ;;
  deepimpact)
    INDEX=indexes/deepimpact.f32.rinv
    SETS=(
      --set "name=dev,format=pretokenized,queries=data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz,oracle=runs/deepimpact.f32.dev.trec"
      --set "name=train,format=pretokenized,queries=data/deepimpact/queries/train_tune5k.deepimpact.tsv"
      --set "name=dl19,format=pretokenized,queries=data/deepimpact/queries/dl19.deepimpact.tsv,oracle=runs/deepimpact.f32.dl19.trec"
      --set "name=dl20,format=pretokenized,queries=data/deepimpact/queries/dl20.deepimpact.tsv,oracle=runs/deepimpact.f32.dl20.trec"
    )
    EXTRA=(--native-dict-implied)
    ;;
  bm25)
    INDEX=indexes/bm25-k1_0.9-b_0.4.f32.rinv
    B=bm25-k1_0.9-b_0.4
    SETS=(
      --set "name=dev,format=text,queries=data/msmarco/queries.dev.small.tsv,oracle=runs/$B.dev.trec"
      --set "name=train,format=text,queries=data/msmarco/queries.train.tune5k.tsv"
      --set "name=dl19,format=text,queries=data/trec-dl/msmarco-test2019-queries.tsv.gz,oracle=runs/$B.dl19.trec"
      --set "name=dl20,format=text,queries=data/trec-dl/msmarco-test2020-queries.tsv.gz,oracle=runs/$B.dl20.trec"
    )
    ;;
  *) echo "unknown model '$MODEL' (splade|deepimpact|bm25)" >&2; exit 2 ;;
esac

FIT_ONLY=0
for arg in "$@"; do [[ $arg == --fit-only ]] && FIT_ONLY=1; done

# ------------------------------------------------------------------ 1. sweep
[[ ${SKIP_BUILD:-0} == 1 ]] || cargo build --release -p cli
if [[ ${SKIP_SWEEP:-0} != 1 ]]; then
  "$LSR" quant sweep --index "$INDEX" --model "$MD" --configs scripts/phase2_configs.json \
    "${SETS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --k 1000 \
    --out-runs "$RUNS" --out-results "$R" --out-artifacts "$A" "$@"
  # A new generation exists: whatever was derived from the old one is stale. Drop this model's
  # selection rows and the cross-model tables (aggregate / signif rebuild them from verified inputs).
  rm -f "results/phase2/sweep$TAG.tsv" "results/phase2/significance$TAG.tsv"
  python3 -I scripts/phase2_select.py --drop "$MD"
fi
if [[ $FIT_ONLY == 1 ]]; then
  echo "== --fit-only: nothing to evaluate"
  exit 0
fi

# ------------------------------------------------------------------ 2. trec_eval
GEN=$(python3 -I scripts/phase2_eval.py prep "$MD")
echo "== evaluation generation: $GEN"
export GEN RUNS

# eval_job <set> <config id> <metric>: per-query trec_eval output (including the `all` row),
# against the roster-filtered qrels of the generation. Any failure aborts the whole xargs.
eval_job() {
  local set=$1 id=$2 metric=$3 flags
  case $set:$metric in
    dev:rr10 | train:rr10) flags="-c -M 10 -m recip_rank" ;;
    dev:recall1000 | train:recall1000) flags="-c -m recall.1000" ;;
    dl19:rr10 | dl20:rr10) flags="-c -l 2 -M 10 -m recip_rank" ;;
    dl19:ndcg10 | dl20:ndcg10) flags="-c -m ndcg_cut.10" ;;
    dl19:recall1000 | dl20:recall1000) flags="-c -l 2 -m recall.1000" ;;
    *) echo "eval_job: bad $set:$metric" >&2; exit 255 ;;
  esac
  local out=$GEN/$set/$id.$metric.tsv nq
  nq=$(<"$GEN/qrels.$set.nq")
  mkdir -p "$GEN/$set"
  # The output is moved into place only if it is a complete `trec_eval -q` listing: exactly one
  # `all` row and one row per qrels topic (a truncated file with exit status 0 must not be cached).
  # shellcheck disable=SC2086
  { "$TE" -q $flags "$GEN/qrels.$set.tsv" "$RUNS/$set/$id.trec" > "$out.tmp" \
      && [[ $(awk '$2 == "all" {n++} END {print n + 0}' "$out.tmp") -eq 1 ]] \
      && [[ $(awk '$2 != "all" && NF >= 3 {n++} END {print n + 0}' "$out.tmp") -eq $nq ]] \
      && mv "$out.tmp" "$out"; } \
    || { echo "eval_job FAILED: $set $id $metric" >&2; rm -f "$out.tmp"; exit 255; }
}
export -f eval_job

JOBS=$(mktemp)
trap 'rm -f "$JOBS"' EXIT
python3 -I scripts/phase2_eval.py jobs "$MD" > "$JOBS"
echo "== trec_eval jobs: $(wc -l < "$JOBS" | tr -d ' ')"
xargs -r -P 4 -n 3 bash -euo pipefail -c 'eval_job "$@"' _ < "$JOBS"

# Verify every expected (config x set x metric) output, then write eval.tsv & friends.
python3 -I scripts/phase2_eval.py collect "$MD"
# The evaluation generation may have changed (new sweep, or SKIP_SWEEP=1 with changed qrels):
# everything derived from the previous one is stale, so drop it before re-selecting.
rm -f "results/phase2/sweep$TAG.tsv" "results/phase2/significance$TAG.tsv"
python3 -I scripts/phase2_select.py --drop "$MD"

# ------------------------------------------------------------------ 3. selection (Train only)
python3 -I scripts/phase2_select.py "$MD"

# ------------------------------------------------------------------ 4. prune unselected runs
if [[ ${KEEP_RUNS:-0} == 1 ]]; then
  echo "== KEEP_RUNS=1: keeping every run file"
else
  SEL=results/phase2/selected$TAG.tsv
  KEEP=$(awk -F'\t' -v m="$MODEL" 'NR==1 {for (i = 1; i <= NF; i++) h[$i] = i; next}
                                  $(h["model"]) == m {print $(h["config"])}' "$SEL")
  if [[ -z $KEEP ]]; then
    echo "== no selected configs recorded for $MD: not deleting any run" >&2
  else
    removed=0
    for set in dev train; do
      for run in "$RUNS/$set"/*.trec; do
        [[ -e $run ]] || continue
        id=$(basename "$run" .trec)
        [[ $id == identity ]] && continue
        if ! grep -Fxq -- "$id" <<< "$KEEP"; then
          rm -f "$run"
          removed=$((removed + 1))
        fi
      done
    done
    echo "== removed $removed unselected dev/train run files (DL runs and identity kept)"
  fi
fi
echo "== phase2_sweep $MD done  $(date '+%Y-%m-%d %H:%M:%S')"
