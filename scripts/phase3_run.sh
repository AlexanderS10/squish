#!/usr/bin/env bash
# Driver for the compressed index, MaxScore and clipping runs. Inputs: model and stages, existing quantization sweep indexes/query sets.
# Single-thread runs: BM25 29; DeepImpact/SPLADE 153 each (includes 6 Train order runs and session anchors).
# Outputs: indexes/lsx, runs/phase3, artifacts/phase3 and logs/phase3_<model>.status.
# Long runs: ( nohup /usr/bin/perl -MPOSIX -e 'POSIX::setsid() or die; exec @ARGV' /usr/bin/caffeinate -i bash scripts/phase3_run.sh MODEL STAGES > logs/phase3_MODEL.log 2>&1 < /dev/null & )
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --self-test ]]; then bash -n "$0"; echo "self-test passed"; exit; fi
model=${1:?usage: phase3_run.sh MODEL STAGE...}; shift
[[ $# -gt 0 ]] || { echo 'missing stages' >&2; exit 2; }
case $model in
 bm25) index=indexes/bm25-k1_0.9-b_0.4.f32.rinv; format=text ;;
 deepimpact) index=indexes/deepimpact.f32.rinv; format=pretokenized ;;
 splade) index=indexes/splade-v3.f32.rinv; format=splade-bin ;;
 *) echo "unknown model: $model" >&2; exit 2 ;;
esac
lsx_root=${LSX_ROOT:-indexes/lsx}
run_root=${RUN_ROOT:-runs/phase3}
art_root=${ART_ROOT:-artifacts/phase3}
results_root=${RESULTS_ROOT:-results/phase3}
status_root=${STATUS_ROOT:-logs}
mkdir -p "$status_root" "$lsx_root/$model" "$run_root/$model" "$art_root/$model"
status=$status_root/phase3_${model}.status
log() { printf '%s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$*" | tee -a "$status"; }
trap 'rc=$?; log "FAILED line=$LINENO status=$rc"; exit "$rc"' ERR
run() { { printf '%s argv:' "$(date '+%Y-%m-%dT%H:%M:%S%z')"; printf ' %q' "$@"; printf '\n'; } | tee -a "$status"; "$@"; }
lsr=target/release/lsr
configs=(lin-raw-b8 lin-raw-b4 lin-pt-b4 kmeans-pt-p2-b4)
if [[ $model != bm25 ]]; then configs+=(lin-pt-b3 kmeans-pt-p2-b3 lin-pt-b5 kmeans-pt-p2-b5); fi
if [[ -n ${CONFIGS:-} ]]; then read -r -a configs <<< "$CONFIGS"; fi
read -r -a sets <<< "${SETS:-dev dl19 dl20}"
read -r -a orders <<< "${ORDERS:-ub df ubdf}"
best=${ORDER:-${BEST_ORDER:-}}
[[ -n $best || ! -f $results_root/$model/order.txt ]] || read -r best < "$results_root/$model/order.txt"
query() {
 local set=$1
 qargs=(--format "$format")
 case $model:$set in
 splade:dev) qargs+=(--queries data/splade-v3/queries.bin --qids data/splade-v3/queries_ids.npy) ;;
 splade:dl19|splade:dl20) qargs+=(--queries "data/splade-v3/encoded/$set.bin" --qids "data/splade-v3/encoded/${set}_ids.npy") ;;
 splade:train) qargs+=(--queries data/splade-v3/encoded/train_sample50k_seed13.bin --qids data/splade-v3/encoded/train_sample50k_seed13_ids.npy) ;;
 deepimpact:dev) qargs+=(--queries data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz) ;;
 deepimpact:dl19|deepimpact:dl20) qargs+=(--queries "data/deepimpact/queries/$set.deepimpact.tsv") ;;
 deepimpact:train) qargs+=(--queries data/deepimpact/queries/train_tune5k.deepimpact.tsv) ;;
 bm25:dev) qargs+=(--queries data/msmarco/queries.dev.small.tsv) ;;
 bm25:dl19) qargs+=(--queries data/trec-dl/msmarco-test2019-queries.tsv.gz) ;;
 bm25:dl20) qargs+=(--queries data/trec-dl/msmarco-test2020-queries.tsv.gz) ;;
 bm25:train) qargs+=(--queries data/msmarco/queries.train.tune5k.tsv) ;;
 *) echo "unknown set $set" >&2; return 2 ;;
 esac
}
build_one() {
 local c=$1 block=$2 pack=$3 path="$lsx_root/$model/$1.B$2.$3"
 if [[ $pack == count-only ]]; then
  [[ -s $path.meta.json ]] || run "$lsr" --threads 12 lsx build --index "$index" --model "$model" --only "$c" --block "$block" --packing "$pack" --out "$lsx_root/$model"
 else
  [[ -s $path.lsx && -s $path.lsx.meta.json ]] || run "$lsr" --threads 12 lsx build --index "$index" --model "$model" --only "$c" --block "$block" --packing "$pack" --out "$lsx_root/$model"
  [[ -s $path.lsx.verified.json ]] || run "$lsr" --threads 12 lsx verify --lsx "$path.lsx" --decode --space --index "$index" --config "$c" --phase2-configs "results/phase2/$model/configs.jsonl"
 fi
}
build_batch() {
 local block=$1 pack=$2; shift 2
 local c path missing=()
 for c in "$@"; do
  path="$lsx_root/$model/$c.B$block.$pack"
  [[ -s $path.lsx && -s $path.lsx.meta.json ]] || missing+=("$c")
 done
 if (( ${#missing[@]} )); then
  local joined; joined=$(IFS=,; echo "${missing[*]}")
  run "$lsr" --threads 12 lsx build --index "$index" --model "$model" --only "$joined" --block "$block" --packing "$pack" --out "$lsx_root/$model"
 fi
 for c in "$@"; do build_one "$c" "$block" "$pack"; done
}
search_one() {
 local id=$1 set=$2 algo=$3 k=$4 order=$5 tag=${6:-} ref=${7:-} hi=${8:-} prime=${9:-0}
 local label="$id.$algo"; [[ $algo == maxscore ]] && label+=.$order
 [[ -n $hi && $id != clipB-* ]] && label+=.clip$(basename "$hi" .hi | sed -E "s/^.*\.clip/ /;s/^.* //")
 [[ $prime == 1 ]] && label+=.primed
 label+=".k$k$tag"
 local dir="$run_root/$model/$set" art="$art_root/$model" out
 mkdir -p "$dir" "$art/perquery" "$art/reports"
 out="$dir/$label.trec"
 if [[ -s $out && -s $art/reports/$set.$label.json && -s $art/perquery/$set.$label.tsv ]]; then
  if [[ $algo == maxscore ]]; then
   run python3 -I -c 'import json,sys; e=json.load(open(sys.argv[1])).get("equivalence"); assert e and e["checked"] > 0 and e["mismatches"] == 0, "invalid equivalence report"' "$art/reports/$set.$label.json"
  fi
  log "SKIP $out"; return
 fi
 query "$set"
 local args=(--lsx "$lsx_root/$model/$id.lsx" "${qargs[@]}" --algo "$algo" --k "$k" --run-name phase3 --out-run "$out" --report "$art/reports/$set.$label.json" --perquery "$art/perquery/$set.$label.tsv")
 [[ $algo == maxscore ]] && args+=(--order "$order" --count)
 [[ -n $ref ]] && args+=(--check-against "$ref")
 [[ -n $hi ]] && args+=(--hi "$hi")
 [[ $prime == 1 ]] && args+=(--prime)
 [[ -n ${QID_LIST:-} ]] && args+=(--qid-list "$QID_LIST")
 run "$lsr" --threads 12 lsx search "${args[@]}"
}
bench_one() {
 local id=$1 order=$2 k=$3 suffix=$4 hi=${5:-} prime=${6:-0} algo=${7:-maxscore} set=${8:-dev} passes=${9:-2}
 local art="$art_root/$model" label="$id.$order.k$k.$suffix"; mkdir -p "$art/bench"
 # Bench file names do not encode the Dev query set, so one ART_ROOT must never mix
 # FULL_DEV=0 (1k subset) and FULL_DEV=1 (all Dev) timings.
 # Only Dev timings are affected (Train order-selection runs always use the Train pilot qids).
 if [[ $set == dev ]]; then
  local devset="subset:${LATENCY_QIDS:-results/phase3/dev_latency1k.qids}"
  [[ $model != splade && ${FULL_DEV:-0} == 1 ]] && devset=full
  if [[ -f $art/bench/DEVSET ]]; then
   [[ $(cat "$art/bench/DEVSET") == "$devset" ]] || { log "FAILED bench Dev set $devset differs from $(cat "$art/bench/DEVSET")"; exit 1; }
  else echo "$devset" > "$art/bench/DEVSET"; fi
 fi
 # Completed runs count only when their entire session passed its end anchor.
 if [[ $suffix != *anchor-* && $suffix != *-a[12] && $suffix != *-b[12] ]]; then
  local f old
  for f in "$art/bench/$id.$order.k$k."*."${suffix#*.}".json; do
   [[ -f $f ]] || continue
   old=${f##*/}; old=${old#"$id.$order.k$k."}; old=${old%%.*}
   [[ ( -f $art/bench/$old.VALID || ( $suffix == *.order && -f $art/bench/$old.ORDER ) ) && -s ${f%.json}.tsv && -s ${f%.json}.timings.tsv ]] && { log "SKIP valid bench $f"; return; }
  done
 fi
 query "$set"
 local args=(--lsx "$lsx_root/$model/$id.lsx" "${qargs[@]}" --algo "$algo" --order "$order" --k "$k" --run-name phase3 --warmup-queries "${WARMUP_QUERIES:-200}" --passes "$passes" --no-counters-pass --report "$art/bench/$label.json" --perquery "$art/bench/$label.tsv" --timings "$art/bench/$label.timings.tsv")
 if [[ $set == train ]]; then args+=(--qid-list "$art_root/train-pilot.qids");
 elif [[ $model == splade || ${FULL_DEV:-0} == 0 ]]; then args+=(--qid-list "${LATENCY_QIDS:-results/phase3/dev_latency1k.qids}"); fi
 [[ -n $hi ]] && args+=(--hi "$hi")
 [[ $prime == 1 ]] && args+=(--prime)
 run "$lsr" --threads 1 lsx bench "${args[@]}"
}
# Bench runs use --no-counters-pass: per-query counters come from the 12-thread `equiv`
# runs (--count), which cover the same index x order x k on all queries; counters are
# deterministic and thread-independent, so timing runs never pay for instrumentation.
cooldown() { log 'cooldown 60s'; [[ ${NO_COOLDOWN:-0} == 1 ]] || sleep 60; }
anchor_start() {
 session="$1-$(date +%Y%m%dT%H%M%S)-$$"
 bench_one kmeans-pt-p2-b4.B128.fx ub 10 "$session.anchor-start"
}
anchor_end() {
 bench_one kmeans-pt-p2-b4.B128.fx ub 10 "$session.anchor-end"
 local dir="$art_root/$model/bench" prefix="$art_root/$model/bench/kmeans-pt-p2-b4.B128.fx.ub.k10.$session.anchor"
 if run python3 -I -c 'import json,sys; a,b=(json.load(open(p)) for p in sys.argv[1:]); x=sum(p["mean_ms"] for p in a["passes"])/len(a["passes"]); y=sum(p["mean_ms"] for p in b["passes"])/len(b["passes"]); d=abs(y-x)/x; print("anchor_drift",d); sys.exit(d>0.03)' "$prefix-start.json" "$prefix-end.json"; then
  touch "$dir/$session.VALID"
 else
  touch "$dir/$session.INVALID"; log "INVALID anchor drift exceeds 3% session=$session"; return 1
 fi
}
# Each pair has its own block identifier and four independently timed reports.
# Prints the VALID session that already holds all four arms of ABBA block $1 (status 1 if none).
abba_valid() {
 local block=$1 marker previous arm found
 for marker in "$art_root/$model/bench/"*.VALID; do
  [[ -f $marker ]] || continue; previous=${marker##*/}; previous=${previous%.VALID}; found=1
  for arm in a1 a2 b1 b2; do
   compgen -G "$art_root/$model/bench/*.$previous.$block-$arm.json" >/dev/null || found=0
  done
  if [[ $found == 1 ]]; then printf '%s\n' "$previous"; return 0; fi
 done
 return 1
}
# Status 0 when every listed ABBA block is already in a VALID session. A rerun then skips the
# whole session, anchors included: anchors with nothing between them would only test noise and
# could reject a session that measures nothing (DeepImpact clipA attempt 3, Dec 2).
session_done() {
 local block
 for block in "$@"; do abba_valid "$block" >/dev/null || return 1; done
}
bench_pair() {
 local block=$1 aid=$2 ao=$3 k=$4 bid=$5 bo=$6 ahi=${7:-} aprime=${8:-0} bhi=${9:-} bprime=${10:-0}
 local previous
 if previous=$(abba_valid "$block"); then log "SKIP valid ABBA $previous.$block"; return; fi
 bench_one "$aid" "$ao" "$k" "$session.$block-a1" "$ahi" "$aprime"
 bench_one "$bid" "$bo" "$k" "$session.$block-b1" "$bhi" "$bprime"
 bench_one "$bid" "$bo" "$k" "$session.$block-b2" "$bhi" "$bprime"
 bench_one "$aid" "$ao" "$k" "$session.$block-a2" "$ahi" "$aprime"
}
build_clip_a() {
 local c=$1 p=$2 id="$1.B128.fx" hi="$lsx_root/$model/$1.B128.fx.clipA-f$2.hi"
 [[ -s $hi && -s $hi.verified.json ]] || run "$lsr" --threads 12 lsx build --index "$index" --model "$model" --only "$c" --block 128 --packing fx --out "$lsx_root/$model" --clip a --clip-p "$p"
}
build_clip_a_batch() {
 local p=$1; shift
 local c hi joined missing=()
 for c in "$@"; do
  hi="$lsx_root/$model/$c.B128.fx.clipA-f$p.hi"
  [[ -s $hi && -s $hi.verified.json ]] || missing+=("$c")
 done
 if (( ${#missing[@]} )); then
  joined=$(IFS=,; echo "${missing[*]}")
  run "$lsr" --threads 12 lsx build --index "$index" --model "$model" --only "$joined" --block 128 --packing fx --out "$lsx_root/$model" --clip a --clip-p "$p"
 fi
}
build_clip_b() {
 local family=$1 low=$2 p=$3 id="clipB-$1-b$2-f$3.B128.fx"
 [[ -s $lsx_root/$model/$id.lsx && -s $lsx_root/$model/$id.lsx.verified.json && -s $lsx_root/$model/$id.hi && -s $lsx_root/$model/$id.hi.verified.json ]] || run /usr/bin/time -l "$lsr" --threads 12 lsx build --index "$index" --model "$model" --only "$family-b$low" --block 128 --packing fx --out "$lsx_root/$model" --clip b --low-b "$low" --clip-p "$p"
}
clip_a_set() {
 local id=$1 set=$2 tag=$3 hi="$lsx_root/$model/$1.clipA-f64.hi" ref="$run_root/$model/$2/$1.exhaustive.k1000$3.trec"
 [[ -s $ref ]] || search_one "$id" "$set" exhaustive 1000 ub "$tag"
 for k in 10 1000; do
  search_one "$id" "$set" maxscore "$k" "${best:-ub}" "$tag" "$ref" "$hi"
  search_one "$id" "$set" maxscore "$k" df "$tag" "$ref" "$hi" 1
 done
}
for stage in "$@"; do
 log "START $stage model=$model"
 case $stage in
 build)
  build_batch 128 fx "${configs[@]}"
  build_batch 128 ad lin-raw-b4 lin-pt-b4
  for b in 64 256; do build_one kmeans-pt-p2-b4 "$b" fx; done; cooldown ;;
 quality|equiv)
  ids=()
  for c in "${configs[@]}"; do
   ids+=("$c.B128.fx")
   if [[ $c == kmeans-pt-p2-b4 && -z ${CONFIGS:-} ]]; then ids+=("$c.B64.fx" "$c.B256.fx"); fi
  done
  # The adaptive files are timed in `bench`, so they must pass the same quality and
  # equivalence gates (and get their per-query counters from the --count equiv runs).
  if [[ -z ${CONFIGS:-} ]]; then
   for c in ${BENCH_AD_CONFIGS-lin-raw-b4 lin-pt-b4}; do ids+=("$c.B128.ad"); done
  fi
  for id in "${ids[@]}"; do for set in "${sets[@]}"; do
   if [[ $stage == quality ]]; then search_one "$id" "$set" exhaustive 1000 ub
   else
    ref="$run_root/$model/$set/$id.exhaustive.k1000.trec"; [[ -s $ref ]] || { log "missing $ref"; exit 1; }
    for order in "${orders[@]}"; do for k in 1000 10; do search_one "$id" "$set" maxscore "$k" "$order" '' "$ref"; done; done
   fi
  done; done
  if [[ $stage == equiv ]]; then
   id=kmeans-pt-p2-b4.B128.fx; ref="$run_root/$model/train/$id.exhaustive.k1000-pilot.trec"
   [[ -s $ref ]] || { log "missing $ref"; exit 1; }
   QID_LIST="$art_root/train-pilot.qids"
   for order in ub df ubdf; do for k in 10 1000; do search_one "$id" train maxscore "$k" "$order" -pilot "$ref"; done; done
   QID_LIST=
  fi
  cooldown ;;
 bench)
  [[ $best == ub || $best == df || $best == ubdf ]] || { log 'missing selected order'; exit 1; }
  # One anchored session per k (the E1 exhaustive run joins the k = 1000 session).
  for k in 10 1000; do
   anchor_start "bench-k$k"
   [[ $k == 1000 ]] && bench_one kmeans-pt-p2-b4.B128.fx ub 1000 "$session.exhaustive" '' 0 exhaustive dev 1
   for c in "${configs[@]}"; do
    if [[ $c == kmeans-pt-p2-b4 ]]; then
     for order in ub df ubdf; do bench_one "$c.B128.fx" "$order" "$k" "$session.e2"; done
    else bench_one "$c.B128.fx" "$best" "$k" "$session.e2"; fi
   done
   for c in ${BENCH_AD_CONFIGS-lin-raw-b4 lin-pt-b4}; do bench_one "$c.B128.ad" "$best" "$k" "$session.e2"; done
   for b in ${BENCH_BLOCKS-64 256}; do bench_one "kmeans-pt-p2-b4.B$b.fx" "$best" "$k" "$session.block"; done
   anchor_end
  done ;;
 pilot)
  build_one kmeans-pt-p2-b4 128 fx
  mkdir -p "$art_root"
  python3 -I - "$art_root/train-pilot.qids" <<'PYQ'
import pathlib, sys
ids=pathlib.Path('results/phase2/train_tune5k.qids').read_text().splitlines()[:1000]
if len(ids)!=1000 or len(set(ids))!=1000: raise ValueError('expected 1000 unique train qids')
p=pathlib.Path(sys.argv[1]); content='\n'.join(ids)+'\n'
if p.exists() and p.read_text()!=content: raise ValueError('existing train pilot roster differs')
if not p.exists(): p.write_text(content)
PYQ
  id=kmeans-pt-p2-b4.B128.fx
  for set in ${PILOT_SETS:-dl19 dl20 dev}; do
   QID_LIST=; [[ $set != dev ]] || QID_LIST="${LATENCY_QIDS:-results/phase3/dev_latency1k.qids}"
   search_one "$id" "$set" exhaustive 1000 ub -pilot
  done
  QID_LIST="$art_root/train-pilot.qids"
  search_one "$id" train exhaustive 1000 ub -pilot
  QID_LIST=
  # 60 s cooldown after 12-thread work before any single-thread timing.
  cooldown
  session="pilot-$(date +%Y%m%dT%H%M%S)-$$"
  for order in ub df ubdf; do for k in 10 1000; do bench_one "$id" "$order" "$k" "$session.order" '' 0 maxscore train; done; done
  # Order-selection timings are a separate Train-only protocol, not Dev sessions.
  touch "$art_root/$model/bench/$session.ORDER"
  if [[ $model != bm25 ]]; then
   if [[ $model == deepimpact ]]; then c=lin-raw-b8; build_one "$c" 128 fx; else c=kmeans-pt-p2-b4; fi
   id="$c.B128.fx"; build_clip_a "$c" 64
   for set in dl19 dl20; do clip_a_set "$id" "$set" -pilot; done
   if [[ $model == deepimpact ]]; then build_clip_b lin-pt 3 64; fi
  fi; cooldown ;;
 select-order)
  mkdir -p "$results_root/$model"
  python3 -I - "$art_root/$model/bench" "$results_root/$model" <<'PYO'
import csv,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]); valid=sorted(root.glob('pilot-*.ORDER'))
if not valid: raise ValueError('no completed pilot timing session')
session=valid[-1].name.removesuffix('.ORDER'); rows=[]; values={}
for order in ('ub','df','ubdf'):
 for k in (10,1000):
  p=root/f'kmeans-pt-p2-b4.B128.fx.{order}.k{k}.{session}.order.json'
  r=json.loads(p.read_text()); vals=[v['mean_ms'] for v in r['passes']]
  if len(vals)!=2: raise ValueError(f'expected two passes: {p}')
  rows.append((order,k,*vals,sum(vals)/2));
  if k==10: values[order]=sum(vals)/2
best=min(values,key=lambda x:(values[x],('ub','df','ubdf').index(x)))
with (out/'order_selection.tsv').open('w') as f:
 w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(('order','k','pass1_mean_ms','pass2_mean_ms','mean_ms')); w.writerows(rows)
(out/'order.txt').write_text(best+'\n'); print(values,'selected',best)
PYO
  read -r best < "$results_root/$model/order.txt" ;;
 clipA)
  [[ $best == ub || $best == df || $best == ubdf ]] || { log 'missing order: run select-order or set ORDER'; exit 1; }
  read -r -a acfg <<< "${CLIPA_CONFIGS:-lin-raw-b8 lin-pt-b4 kmeans-pt-p2-b4}"
  build_clip_a_batch 64 "${acfg[@]}"
  for c in "${acfg[@]}"; do
   id="$c.B128.fx"; build_clip_a "$c" 64
   for set in "${sets[@]}"; do clip_a_set "$id" "$set" ''; done
  done
  if [[ ${SKIP_BENCH:-0} != 1 ]]; then
   cooldown
   # One anchored session per config (16 runs), so an anchor-drift failure invalidates at
   # most one config's timings instead of the whole stage.
   for c in "${acfg[@]}"; do
    if session_done "clipA-unprimed-$c-k10" "clipA-primed-$c-k10" "clipA-unprimed-$c-k1000" "clipA-primed-$c-k1000"; then
     log "SKIP valid session clipA-$c (all ABBA blocks already VALID)"; continue
    fi
    anchor_start "clipA-$c"
    id="$c.B128.fx"; hi="$lsx_root/$model/$id.clipA-f64.hi"
    for k in 10 1000; do
     bench_pair "clipA-unprimed-$c-k$k" "$id" "$best" "$k" "$id" "$best" '' 0 "$hi"
     bench_pair "clipA-primed-$c-k$k" "$id" df "$k" "$id" df '' 0 "$hi" 1
    done
    anchor_end
   done
  fi ;;
 clipB)
  [[ $best == ub || $best == df || $best == ubdf ]] || { log 'missing order: run select-order or set ORDER'; exit 1; }
  created_b=()
  mkdir -p "$art_root/$model"
  pruned_log="$art_root/$model/pruned_b.txt"
  # Batch absent setting-B configurations with identical low width and clipping fraction.
  for low in 3 4; do for p in 16 64 256; do
   missing=()
   for family in lin-pt kmeans-pt-p2; do
    id="clipB-$family-b$low-f$p.B128.fx"
    if [[ -f $pruned_log ]] && grep -Fxq -- "$id" "$pruned_log"; then
     complete=1
     for set in "${sets[@]}"; do [[ -s $run_root/$model/$set/$id.exhaustive.k1000.trec && -s $art_root/$model/reports/$set.$id.exhaustive.k1000.json && -s $art_root/$model/perquery/$set.$id.exhaustive.k1000.tsv ]] || complete=0; done
     [[ $complete == 1 ]] && continue
    fi
    if [[ ! -e $lsx_root/$model/$id.lsx && ! -e $lsx_root/$model/$id.lsx.verified.json && ! -e $lsx_root/$model/$id.hi && ! -e $lsx_root/$model/$id.hi.verified.json ]]; then
     created_b+=("$id"); missing+=("$family-b$low")
    fi
   done
   if (( ${#missing[@]} )); then
    joined=$(IFS=,; echo "${missing[*]}")
    run /usr/bin/time -l "$lsr" --threads 12 lsx build --index "$index" --model "$model" --only "$joined" --block 128 --packing fx --out "$lsx_root/$model" --clip b --low-b "$low" --clip-p "$p"
   fi
  done; done
  for family in lin-pt kmeans-pt-p2; do for low in 3 4; do for p in 16 64 256; do
   id="clipB-$family-b$low-f$p.B128.fx"
   if [[ -f $pruned_log ]] && grep -Fxq -- "$id" "$pruned_log"; then
    complete=1
    for set in "${sets[@]}"; do [[ -s $run_root/$model/$set/$id.exhaustive.k1000.trec && -s $art_root/$model/reports/$set.$id.exhaustive.k1000.json && -s $art_root/$model/perquery/$set.$id.exhaustive.k1000.tsv ]] || complete=0; done
    if [[ $complete == 1 ]]; then log "SKIP previously pruned $id"; continue; fi
   fi
   build_clip_b "$family" "$low" "$p"; id="clipB-$family-b$low-f$p.B128.fx"; hi="$lsx_root/$model/$id.hi"
   for set in "${sets[@]}"; do
    search_one "$id" "$set" exhaustive 1000 ub '' '' "$hi"
    ref="$run_root/$model/$set/$id.exhaustive.k1000.trec"
    if [[ $p == 64 ]]; then for k in 10 1000; do search_one "$id" "$set" maxscore "$k" "$best" '' "$ref" "$hi"; done; fi
   done
  done; done; done
  if [[ ${SKIP_BENCH:-0} != 1 ]]; then
   cooldown
   # One anchored session per (family, b_low) (16 runs).
   for family in lin-pt kmeans-pt-p2; do for low in 3 4; do
    blocks=()
    for k in 10 1000; do for plain in "$low" "$((low+1))"; do blocks+=("clipB-$family-b$low-vs-b$plain-k$k"); done; done
    if session_done "${blocks[@]}"; then
     log "SKIP valid session clipB-$family-b$low (all ABBA blocks already VALID)"; continue
    fi
    anchor_start "clipB-$family-b$low"
    for k in 10 1000; do
     id="clipB-$family-b$low-f64.B128.fx"; hi="$lsx_root/$model/$id.hi"
     for plain in "$low" "$((low+1))"; do
      bench_pair "clipB-$family-b$low-vs-b$plain-k$k" "$id" "$best" "$k" "$family-b$plain.B128.fx" "$best" "$hi"
     done
    done
    anchor_end
   done; done
  fi
  run python3 -I scripts/phase3_aggregate.py --partial "$model"
  if [[ ${PRUNE_B:-0} == 1 ]]; then
   # Prune every f16/f256 ablation base whose exhaustive runs are complete, including ones built by
   # an earlier attempt (created_b is empty on a rerun, and "${created_b[@]}" on an empty array is
   # an unbound-variable error under set -u in bash 3.2).
   for family in lin-pt kmeans-pt-p2; do for low in 3 4; do for p in 16 256; do
    id="clipB-$family-b$low-f$p.B128.fx"
    [[ -e $lsx_root/$model/$id.lsx ]] || continue
    complete=1
    for set in "${sets[@]}"; do [[ -s $run_root/$model/$set/$id.exhaustive.k1000.trec && -s $art_root/$model/reports/$set.$id.exhaustive.k1000.json && -s $art_root/$model/perquery/$set.$id.exhaustive.k1000.tsv ]] || complete=0; done
    [[ $complete == 1 ]] || { log "KEEP incomplete ablation base $id"; continue; }
    { [[ -f $pruned_log ]] && grep -Fxq -- "$id" "$pruned_log"; } || printf '%s\n' "$id" >> "$pruned_log"
    rm -f -- "$lsx_root/$model/$id.lsx" "$lsx_root/$model/$id.lsx.vocab" "$lsx_root/$model/$id.lsx.verified.json"
   done; done; done
  fi ;;
 *) log "FAILED unknown stage $stage"; exit 2 ;;
 esac
 log "DONE $stage"
done
