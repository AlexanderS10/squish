#!/usr/bin/env bash
# Phase 4 driver (cost-aware static pruning on 4-bit learned sparse indexes). Spec: docs/phase4-static-pruning-spec.md.
#
#   scripts/phase4_run.sh [--detach] <deepimpact|splade> <stage>...
#
# Stages (spec §8), in dependency order:
#   ptset   train-pt qid list + query payloads (scripts/phase4_make_ptset.py); skipped only when the v2 manifest and EVERY
#           file it names (inputs, outputs, exclusions, payloads) match the disk
#   pt      `lsr prune pt` -> results/phase4/<m>/pt_counts.tsv (the manifest is enforced by lsr; --qsum on splade). A cached
#           file is reused only if its header equals the CURRENT manifest, qid list, model and `<rinv>.vocab`
#   build   prepares the rosters, runs the identity gate (r100 into an attempt-specific scratch dir, byte-compared with the
#           Phase 3 base, success record bound to the base hash, inputs and fit fingerprint), then ONE call per arm chain
#           with the FULL requested rho list (lsr resumes: kept steps must equal their record, a missing run directory is
#           rewritten, a partial artifact is refused here and there). The pq-a1 chain (r075..r020) is verified in order
#           before the cost-matched pq-a0c chain is built (it needs stamped references)
#   verify  `lsr prune verify` with --nested-with the previous rho (and --cost-match-from for a0c); the stamp-check of
#           `lsr` is THE currency test (no mtimes); the Python keep-set check (phase4_check_keep.py --out; every term for
#           the rho=50 artifacts on deepimpact), accepted on resume only if its record matches the current stamp
#   f32     pruned-f32 runs: runs.json must name exactly the sets of this mode (pilot: dl19 dl20; full: dev dl19 dl20); writes
#           the roster sidecars and `f32.done.json` per artifact
#   quality fixed-point exhaustive k=1000 on Dev/DL19/DL20 for every artifact (P5)
#   equiv   MaxScore ubdf --check-against the exhaustive run, --count, k=10 and 1000 (P6: pq P1 + P1c artifacts); no run files
#   timing  freezes results/phase4/<m>/timing_plan.json from the TRAIN pilot (projection, seven-hour rule, pilot RSS decision; only an OK plan is frozen)
#   bench   latency sessions (spec §6): per k x rho, arms from the frozen plan, seeded mirrored permutation, thermal pre-run,
#           anchors; unique attempt names; one atomic terminal record (VALID/INVALID + reason) per attempt
#   order   spec §6.3 order sensitivity on pq-a1-r020 (Train, first 1,000 of train_tune5k), same session machinery
#   aggregate | signif | plots   scripts/phase4_aggregate.py MODEL | phase4_signif.py (both models) | plot_phase4.py
#           (all refused with PILOT=1; signif/plots/cleanup need the aggregator's completion manifest)
#   cleanup lists (CONFIRM_CLEANUP=1 deletes) Dev runs that spec §8 drops after aggregation
# (The held-out train_tune5k cost is computed by the aggregator directly from the df tables: there is no `cost` stage.)
#
# Every search output group (run, report, perquery, roster) gets a `.done.json` written LAST (artifact hash from
# stamp-check, query / qid-list / roster / reference hashes, arguments, output hashes). A rerun skips a group only when its
# record matches now; an ENTIRE empty run is a loud failure (per-topic empty results are normal).
#
# Environment: PILOT=1 (pilot, spec §10: pq-a0/pq-a1 chains 75,50,20; pruned-f32 on DL19/DL20, quality on DL19/DL20 + first
#   1,000 Dev; one Train timing session; every output goes to a separate -pilot root so it never enters a table), DRY_RUN=1
#   (print every command to stderr, run nothing, write nothing), SETS="dev dl19 dl20", NO_COOLDOWN=1, PRERUN_SECONDS=90,
#   (LATENCY_QIDS is refused), PY=python, LSR=path/to/lsr, DETACH_WRAPPER="/usr/bin/caffeinate -i".
#
# Long runs: `--detach` creates logs/, starts the driver in a new session (perl setsid) and forks AGAIN after setsid, so the
# driver is not a session leader and cannot regain a controlling terminal; its output goes to an ATTEMPT-SPECIFIC log
# logs/phase4*_<model>.<timestamp>-<pid>.log (a second launch can never truncate the active log) and its status lines (with
# FAILED on errors) to logs/phase4*_<model>.status. The driver takes a KERNEL-managed exclusive lock (fcntl.flock on
# logs/.phase4.lock, inherited by the whole process tree and released by the kernel at exit: no stale locks, no rename window)
# BEFORE it touches any log. `--detach` returns 0 ONLY after the CHILD confirms it started: it holds the lock and reports `locked
# <pid>`; the parent writes `ack`; the child starts by renaming `ack` to `started` (claim and confirmation in one atomic step; it does
# nothing, not even the log pointer, before that); the parent returns 0 on `started`. A parent that gives up cancels by renaming `ack` to
# `ack.cancelled`. Exactly one rename succeeds and decides the outcome, so a late child never starts after "NOT STARTED"; a child that
# gets no ack within P4_ACK_TIMEOUT s exits without work. Exit 3 when the lock is refused (the refused attempt keeps its own log;
# the convenience symlink logs/phase4*_<model>.log is moved by the lock HOLDER only), 1 when the child died, never reported within
# P4_START_TIMEOUT s (default 30) or never confirmed within P4_STARTED_TIMEOUT s (default 10); 2 with DRY_RUN=1 (a dry run writes
# nothing, so `--detach` is refused before logs/ exists). (P4_TEST_PARENT_ACK_DELAY / P4_TEST_CHILD_ACK_DELAY / P4_TEST_PARENT_CANCEL_DELAY are test hooks.)
# Nothing else CPU-heavy may run during `bench`/`order`: the driver refuses to start when another lsr/cargo/rustc runs.
#
# The lock is also what makes the stage-level caches safe: while the driver runs, nothing else changes an artifact, so each
# artifact (and the Phase 3 base) is stamp-checked ONCE per stage and its record reused; the check still precedes every use.
#
# Peak RSS: every lsr command (build, verify, search, bench, order) and the aggregator run under `/usr/bin/time -l`; both
# `maximum resident set size` and `peak memory footprint` go to artifacts/<p4>/<m>/rss.jsonl and the 24 GB abort rule (spec §4.3)
# is enforced on the FOOTPRINT (macOS max RSS also counts clean mmapped file pages; max RSS is the fallback when no footprint is
# printed, and the row says so). A row above the limit aborts the stage whatever the command's exit status; only rc=0 rows
# count towards coverage. Every FULL stage first requires that the pilot measured build, verify, search and bench peaks below
# the limit (`rss-gate`); the timing plan and `rss-gate` share ONE decision (`rss_verdict`: the wrapped rows of rss.jsonl only; the
# engine's own meta.json / bench-report peaks are reported, never decided on), and a pilot stage whose row is missing on resume is
# measured again (`ensure_measured`). Every `lsr prune build` gets `--recover-interrupted` (safe: this driver holds the lock). The latency query set is fixed by the preregistration
# (SPLADE: results/phase3/dev_latency1k.qids): a LATENCY_QIDS override is refused.
# Written for macOS bash 3.2 (no associative arrays, no mapfile, guarded empty arrays under `set -u`).
set -Eeuo pipefail
# The driver's ABSOLUTE path, resolved BEFORE the cd: both re-execs (detach, lock) must work when started from scripts/.
self=$(cd "$(dirname "$0")" && pwd -P)/$(basename "$0")
cd "$(dirname "$self")/.."
ready_report() { # one-shot report to a `--detach` parent: locked / refused / failed (first writer wins)
 [[ -n ${P4_READY_FILE:-} && ! -s ${P4_READY_FILE:-/nonexistent} ]] || return 0
 printf '%s\n' "$1" > "$P4_READY_FILE.$$" && mv -f "$P4_READY_FILE.$$" "$P4_READY_FILE"
}
if [[ ${1:-} == --self-test ]]; then
 bash -n "$self"
 for m in deepimpact splade; do
  n=$(python3 -I scripts/phase4_common.py plan "$m" | wc -l | tr -d ' ')
  case $m in deepimpact) [[ $n == 42 ]] ;; splade) [[ $n == 44 ]] ;; esac || { echo "plan size $n for $m" >&2; exit 1; }
  python3 -I scripts/phase4_common.py session-arms "$m" 50 --default >/dev/null
 done
 echo "self-test passed"; exit 0
fi
if [[ ${1:-} == --detach ]]; then
 shift
 [[ $# -ge 2 ]] || { echo 'usage: phase4_run.sh --detach MODEL STAGE...' >&2; exit 2; }
 # A dry run writes nothing: it never creates logs/ and never forks a detached driver (R5-3).
 if [[ ${DRY_RUN:-0} == 1 ]]; then echo '--detach is refused with DRY_RUN=1 (a dry run writes nothing and starts no process): run it without --detach' >&2; exit 2; fi
 mkdir -p logs   # BEFORE redirecting into it
 dsuffix=''; if [[ ${PILOT:-0} == 1 ]]; then dsuffix=-pilot; fi   # (a `$( [[ ]] && echo )` word would trip `set -e` when false)
 dlog=logs/phase4${dsuffix}_$1.$(date +%Y%m%dT%H%M%S)-$$.log   # attempt-specific: never truncates the active log
 export P4_READY_FILE=logs/.ready.$$ P4_DETACH_LOG=$dlog
 ack=$P4_READY_FILE.ack started=$P4_READY_FILE.started
 rm -f "$P4_READY_FILE" "$ack" "$ack".* "$started" "$started".*
 # shellcheck disable=SC2086
 ( nohup /usr/bin/perl -MPOSIX -e 'POSIX::setsid() or die "setsid: $!"; my $pid = fork(); die "fork: $!" unless defined $pid; POSIX::_exit(0) if $pid; exec @ARGV or die "exec: $!"' \
     ${DETACH_WRAPPER:-/usr/bin/caffeinate -i} bash "$self" "$@" > "$dlog" 2>&1 < /dev/null & )
 # Success means "the CHILD started" (R5-06, R6-01), never merely "a process was started" or "the parent acked":
 #   1. the child holds the lock and writes `locked <pid>`;
 #   2. the parent writes `ack`;
 #   3. the child starts by renaming `ack` to `started` (one atomic step: claim and confirmation); it runs nothing before.
 # The parent cancels with the same primitive, renaming `ack` to `ack.cancelled`. Exactly one of the two renames succeeds, and it decides
 # the outcome: the child's rename means it runs and the parent reports "detached"; the parent's means the child finds no ack, exits
 # without work, and the parent reports "NOT STARTED". No timing window can make the two disagree.
 i=0; while [[ ! -s $P4_READY_FILE ]] && (( i < ${P4_START_TIMEOUT:-30} * 10 )); do sleep 0.1; i=$((i + 1)); done
 report=$(cat "$P4_READY_FILE" 2>/dev/null || true); rm -f "$P4_READY_FILE"
 case $report in
  locked*)
   cpid=${report#locked }
   sleep "${P4_TEST_PARENT_ACK_DELAY:-0}"      # (test hook: a slow parent)
   printf 'ack\n' > "$ack.tmp" && mv -f "$ack.tmp" "$ack"
   i=0
   while [[ ! -e $started ]] && (( i < ${P4_STARTED_TIMEOUT:-10} * 10 )); do
    kill -0 "$cpid" 2>/dev/null || break      # the child died before starting
    sleep 0.1; i=$((i + 1))
   done
   sleep "${P4_TEST_PARENT_CANCEL_DELAY:-0}"   # (test hook: the child may win the rename after the wait ran out)
   if [[ ! -e $started ]] && mv "$ack" "$ack.cancelled" 2>/dev/null; then   # the cancel won: the child never starts
    rm -f "$ack.cancelled" "$ack.tmp"
    echo "NOT STARTED: the detached driver (pid $cpid) did not start in time; the acknowledgement was withdrawn, nothing runs (log: $dlog)" >&2; exit 1
   fi
   if [[ ! -e $started ]]; then                # neither rename happened: the ack vanished without a start (not expected)
    echo "NOT STARTED: the acknowledgement disappeared without a start (pid $cpid; log: $dlog)" >&2; exit 1
   fi
   rm -f "$started" "$ack.tmp"
   echo "detached: log $dlog (status: logs/phase4*_$1.status; lock held by $cpid)"; exit 0 ;;
  refused*) echo "NOT STARTED: ${report#refused } (this attempt's own log: $dlog)" >&2; exit 3 ;;
  *) echo "NOT STARTED: the detached driver ${report:-did not report within ${P4_START_TIMEOUT:-30} s} (log: $dlog)" >&2; exit 1 ;;
 esac
fi
trap 'ready_report "failed before it held the lock (rc=$?)"' EXIT
model=${1:?usage: phase4_run.sh MODEL STAGE...}; shift
[[ $# -gt 0 ]] || { echo 'missing stages' >&2; exit 2; }
case $model in
 deepimpact) index=indexes/deepimpact.f32.rinv ;;
 splade) index=indexes/splade-v3.f32.rinv ;;
 *) echo "unknown model: $model (bm25 is out of scope for Phase 4)" >&2; exit 2 ;;
esac
PILOT=${PILOT:-0}; DRY_RUN=${DRY_RUN:-0}
if [[ -n ${PY:-} ]]; then :; elif [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
# Kernel-managed lock for the driver's whole lifetime (macOS has no flock(1)): re-exec under a Python fcntl.flock wrapper that
# holds the lock on an inherited descriptor. It is taken BEFORE any log or status file is touched; the kernel drops it when the
# last process of the tree exits, so there is no stale lock to take over.
lock=logs/.phase4.lock
if [[ ${P4_LOCKED:-0} != 1 && $DRY_RUN != 1 ]]; then
 mkdir -p logs
 export P4_LOCKED=1
 exec "$PY" -I -c 'import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o644)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    owner = os.pread(fd, 32, 0).decode().strip() or "?"
    msg = "another phase4 driver runs (pid " + owner + ")"
    sys.stderr.write(msg + "\n")
    rf = os.environ.get("P4_READY_FILE")
    if rf:
        open(rf + ".py", "w").write("refused " + msg + "\n")
        os.replace(rf + ".py", rf)
    sys.exit(3)
os.ftruncate(fd, 0)
os.write(fd, str(os.getpid()).encode())
os.set_inheritable(fd, True)
os.execvp(sys.argv[2], sys.argv[2:])' "$lock" bash "$self" "$model" "$@"
fi
if [[ -n ${LATENCY_QIDS:-} ]]; then echo "LATENCY_QIDS override refused: the latency query set is preregistered (results/phase3/dev_latency1k.qids)" >&2; exit 2; fi
P4=("$PY" -I scripts/phase4_common.py)
p4=phase4; tag=''; pilot_flag=()
if [[ $PILOT == 1 ]]; then p4=phase4-pilot; tag='-pilot'; pilot_flag=(--pilot); fi
# The lock is held from here on. Tell the `--detach` parent, then WAIT for its acknowledgement: nothing (no log pointer move, no status
# line, no stage) happens before the parent has acked. Without the ack (the parent gave up: NOT STARTED, or died) the lock is released
# by exiting, and no work was done.
if [[ -n ${P4_READY_FILE:-} && $DRY_RUN != 1 ]]; then
 ready_report "locked $$"
 trap - EXIT          # (the "failed before it held the lock" report is for the unlocked phase only)
 sleep "${P4_TEST_CHILD_ACK_DELAY:-0}"      # (test hook: a slow child)
 # START by renaming the acknowledgement to `started` (claim and confirmation in one atomic step): a parent that gave up renamed it
 # away first, so a late child finds nothing to rename and starts nothing.
 i=0
 while :; do
  if [[ -e $P4_READY_FILE.ack ]] && mv "$P4_READY_FILE.ack" "$P4_READY_FILE.started" 2>/dev/null; then break; fi
  if (( i >= ${P4_ACK_TIMEOUT:-10} * 10 )); then
   rm -f "$P4_READY_FILE" "$P4_READY_FILE.ack"      # our own late report (the parent is gone): no stray file (removed BEFORE the message: it is the signal)
   echo "NOT STARTED: the detaching parent did not acknowledge within ${P4_ACK_TIMEOUT:-10} s; releasing the lock without doing any work" >&2
   exit 1
  fi
  sleep 0.1; i=$((i + 1))
 done
fi
# The convenience pointer to the latest attempt moves ONLY in the (acknowledged) lock holder.
if [[ -n ${P4_DETACH_LOG:-} && $DRY_RUN != 1 ]]; then ln -sf "${P4_DETACH_LOG##*/}" "logs/${p4}_${model}.log"; fi
lsx_root=indexes/lsx/$model                 # Phase 3 base (U) lives here
p4dir=$lsx_root/$p4                         # pruned artifacts (git-ignored)
run_root=runs/$p4/$model
f32_root=$run_root/f32
art_root=artifacts/$p4/$model
bench_dir=$art_root/bench
res_root=results/phase4/$model              # pt_counts.tsv (P0) and timing_plan.json are the tracked outputs the driver writes
pt=$res_root/pt_counts.tsv
ptmeta=results/phase4/train_pt.meta.json
timing_plan=$res_root/timing_plan.json
p2cfg=results/phase2/$model/configs.jsonl
status=logs/${p4}_${model}.status
lsr=${LSR:-target/release/lsr}
export LSR=$lsr   # the Python helpers run the same binary
BASE=kmeans-pt-p2-b4.B128.fx
ORDER=ubdf
# quality/equivalence sets and pruned-f32 sets (spec §10: the pilot's pruned-f32 runs are on DL19 and DL20 only)
read -r -a sets <<< "${SETS:-$( [[ $PILOT == 1 ]] && echo 'dl19 dl20 dev' || echo 'dev dl19 dl20' )}"
if [[ $PILOT == 1 ]]; then fsets=(dl19 dl20); else fsets=("${sets[@]}"); fi
latency_qids=results/phase3/dev_latency1k.qids      # preregistered (spec §6): no override

# ------------------------------------------------------------------------------------------------- helpers
log() {
 if [[ $DRY_RUN == 1 ]]; then printf 'DRY %s\n' "$*"; return 0; fi
 printf '%s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$*" | tee -a "$status"
}
fail() { log "FAILED $*"; exit 1; }
mk() { if [[ $DRY_RUN == 1 ]]; then return 0; fi; mkdir -p "$@"; }
# The command trace goes to stderr and the status file, never to stdout (a command's own stdout stays machine readable).
run() {
 if [[ $DRY_RUN == 1 ]]; then { printf 'DRY argv:'; printf ' %q' "$@"; printf '\n'; } >&2; return 0; fi
 { printf '%s argv:' "$(date '+%Y-%m-%dT%H:%M:%S%z')"; printf ' %q' "$@"; printf '\n'; } >> "$status"
 { printf 'argv:'; printf ' %q' "$@"; printf '\n'; } >&2
 "$@" < /dev/null
}
cooldown() {
 log 'cooldown 60s'
 if [[ $DRY_RUN == 1 || ${NO_COOLDOWN:-0} == 1 ]]; then return 0; fi
 sleep 60
}
quiet_check() {
 [[ $DRY_RUN == 1 ]] && return 0
 local others
 others=$(pgrep -fl 'target/release/lsr|cargo|rustc|phase4_(aggregate|signif)|plot_phase' | grep -v "phase4_run.sh" || true)
 if [[ -n $others ]]; then fail "other CPU-heavy work is running: $others"; fi
}
# new_scratch PARENT NAME: a FRESH directory (mktemp -d, never a predictable shared path) under PARENT, registered as ours; its path
# is returned in $SCRATCH. drop_scratch DIR removes it, and ONLY a registered one: a directory another (older, crashed or still running)
# invocation left behind -- with its Rust build lock possibly held -- is never touched (R5-05). cleanup_scratch (the EXIT trap) drops
# whatever this invocation still owns.
SCRATCH=''
new_scratch() {
 SCRATCH=$(mktemp -d "$1/.remeasure-$2.XXXXXX")
 scratch_dirs+=("$SCRATCH")
}
drop_scratch() {
 local d x
 for d in "$@"; do
  for x in ${scratch_dirs[@]+"${scratch_dirs[@]}"}; do
   if [[ $x == "$d" && -n $d && -d $d ]]; then rm -rf "$d"; break; fi
  done
 done
}
cleanup_scratch() { drop_scratch ${scratch_dirs[@]+"${scratch_dirs[@]}"} || true; }
# ERR is inherited by $(...) subshells (-E): a probe such as `if why=$(... done check ...)` fails INSIDE the subshell without being
# an error of the driver, so only the top-level shell logs FAILED (a failed substitution still trips the top-level trap).
trap 'rc=$?; if (( BASH_SUBSHELL == 0 )); then log "FAILED line=$LINENO status=$rc cmd=$BASH_COMMAND"; fi; exit $rc' ERR
[[ -x $lsr || $DRY_RUN == 1 ]] || { echo "missing $lsr (cargo build --release first)" >&2; exit 2; }
mk logs "$p4dir" "$run_root" "$art_root" "$bench_dir" "$res_root"
rss_file=$art_root/rss.jsonl
pilot_rss_file=artifacts/phase4-pilot/$model/rss.jsonl
inputs_file=$art_root/.inputs.$$.json
base_rec_file=$art_root/.base-stamp.$$.json
memo_file=$art_root/.stamp-memo.$$.json     # per-STAGE memo of the artifacts `plan_consistent` already stamp-checked (see there)
inp=()
scratch_dirs=()     # scratch directories THIS invocation allocated (`new_scratch`): the only ones it ever removes
bind_file=''        # the pre-launch input binding of the search in flight (`search_one`), removed by the EXIT trap too (R6-2)
trap 'rm -f "$inputs_file" "$base_rec_file" "$memo_file" "$art_root/.stamps.$$.json" ${bind_file:+"$bind_file"}; cleanup_scratch' EXIT

# The shared source/config fingerprints (rinv sha256[:16], pt_counts, manifest, vocabulary) are hashed ONCE per stage (the SPLADE
# .rinv is ~12 GB, ~45 s): the first command of a stage that needs them writes $inputs_file, the stage loop removes it.
ensure_inputs() {
 [[ $DRY_RUN == 1 ]] && return 0
 if [[ ! -s $inputs_file ]]; then
  [[ -s $pt ]] || fail "missing $pt (run the pt stage)"
  "${P4[@]}" inputs --rinv "$index" --pt "$pt" --ptset-meta "$ptmeta" --out "$inputs_file" \
   --configs scripts/phase2_configs.json --phase2-configs "$p2cfg" > /dev/null
 fi
 inp=(--inputs "$inputs_file")
}
# run_rss stage label cmd...: the command under `/usr/bin/time -l`; BOTH its max RSS and its peak memory footprint are recorded in
# $rss_file (the 24 GB abort rule, spec §4.3, is enforced on the footprint). A peak above the limit aborts the stage WHATEVER the
# command's exit status (exit 4 of rss-record); otherwise the command's own exit status is returned.
run_rss() {
 local st=$1 lb=$2; shift 2
 if [[ $DRY_RUN == 1 ]]; then run "$@"; return 0; fi
 local tf rc=0 rrc=0; tf=$(mktemp "$art_root/.time.XXXXXX")
 run "${P4_TIME:-/usr/bin/time}" -l -o "$tf" "$@" || rc=$?   # (P4_TIME: tests substitute a fake `time`)
 # (the WORKLOAD of the row -- rho list, f32 sets, algorithm, k, set, passes, warm-up -- is derived from the command's own argv)
 "${P4[@]}" rss-record --file "$rss_file" --stage "$st" --label "$lb" --time-file "$tf" --rc "$rc" --enforce --model "$model" -- "$@" >&2 || rrc=$?
 rm -f "$tf"
 if (( rrc == 4 )); then fail "RSS ABORT in $st/$lb (command exit status $rc): peak above the 24 GB limit (spec §4.3)"; fi
 if (( rc != 0 )); then return "$rc"; fi
 if (( rrc != 0 )); then fail "peak-RSS record of $st/$lb failed"; fi
}
# run_build label cmd...: a build under run_rss with its stderr teed to a scratch file, so what `--recover-interrupted` removed
# (Rust: "[prune] removed interrupted-build leftover ...") is logged to the status file. The pipeline runs in a subshell: its
# failures are re-raised here (run_rss's own `fail` already logged them).
run_build() {
 local lb=$1; shift
 if [[ $DRY_RUN == 1 ]]; then run_rss build "$lb" "$@"; return 0; fi
 local errf rc=0; errf=$(mktemp "$art_root/.builderr.XXXXXX")
 { run_rss build "$lb" "$@" 2>&1 1>&3 3>&- | tee "$errf" >&2; } 3>&1 || rc=$?
 { grep -a 'removed interrupted-build leftover' "$errf" || true; } | while IFS= read -r l; do log "RECOVERED $lb: $l"; done
 rm -f "$errf"
 if (( rc != 0 )); then fail "lsr prune build $lb failed (status $rc)"; fi
}
# FULL stages first require the pilot's build/verify/search peaks (and the frozen plan's decision, when present) to be below the limit.
require_rss_gate() {
 [[ $PILOT == 1 || $DRY_RUN == 1 ]] && return 0
 local msg; if ! msg=$("${P4[@]}" rss-gate --model "$model" --pilot-file "$pilot_rss_file" --timing "$timing_plan" 2>&1); then fail "$msg"; fi
 log "$msg"
}

PLAN=$("${P4[@]}" plan "$model" ${pilot_flag[@]+"${pilot_flag[@]}"})
plan_rows() { printf '%s\n' "$PLAN"; }
chain_rows() { plan_rows | awk -F'\t' -v c="$1" '$6 == c'; }
lsx_path() { if [[ $1 == "$BASE" ]]; then echo "$lsx_root/$1.lsx"; else echo "$p4dir/$1.lsx"; fi; }
# The current-stamp test is `lsr prune stamp-check` (Phase 3 stamp bound to dev/inode/mtime/hash + the prune stamp bound to
# the .lsx, meta.json and .vocab hashes), never an mtime or an existence test.
# The Phase 3 BASE is stamp-checked ONCE per stage (its record, with vocab_sha256, goes to `stamps` / session / timing-plan calls
# via --base-record); every other artifact once per stage too (`require_stamps` memo, or the record `plan_consistent` already holds).
# Safe because this driver holds the kernel lock for hours: nothing else rebuilds or re-verifies an artifact meanwhile. The check
# still happens before the first use in each stage.
ensure_base_stamp() {
 [[ $DRY_RUN == 1 ]] && return 0
 if [[ ! -s $base_rec_file ]]; then
  ensure_inputs
  local line err; err=$(mktemp "$art_root/.stamperr.XXXXXX")
  if ! line=$("${P4[@]}" stamp-for --phase3-only --inputs "$inputs_file" "$lsx_root/$BASE.lsx" 2>"$err"); then
   local msg; msg=$(tail -c 400 "$err"); rm -f "$err"; fail "the Phase 3 base has no current stamp / vocabulary: $msg"
  fi
  rm -f "$err"; printf '%s\n' "$line" > "$base_rec_file"
 fi
 base_arg=(--base-record "$base_rec_file")
}
base_arg=()
stamp_json() { # id -> one JSON line (with lsx_sha256); fails unless the stamps are current AND were verified against the current inputs
 if [[ $1 == "$BASE" ]]; then ensure_base_stamp; cat "$base_rec_file"
 else ensure_inputs; "${P4[@]}" stamp-for ${inp[@]+"${inp[@]}"} "$(lsx_path "$1")"; fi
}
have_stamps() { stamp_json "$1" >/dev/null 2>&1; }
stamp=''; stamp_id=''
require_stamps() { # id -> sets $stamp (memoized for the stage: one stamp-check per artifact per stage)
 if [[ $DRY_RUN == 1 ]]; then log "WOULD REQUIRE a current stamp-check for $1"; stamp='{"ok":true,"lsx_sha256":"dry"}'; return 0; fi
 if [[ $stamp_id == "$1" ]]; then return 0; fi
 local err; err=$(mktemp)
 if ! stamp=$(stamp_json "$1" 2>"$err"); then local msg; msg=$(tail -c 400 "$err"); rm -f "$err"; stamp_id=''; fail "no current verification stamps for $1 (run the verify stage): $msg"; fi
 rm -f "$err"; stamp_id=$1
}
PLAN_WHY=''
plan_consistent() { # ids...: stamps equal the plan (nested_with / cost_match_from / meta hashes / inputs / config), against the CURRENT hashes.
 # On success $stamp / $stamp_id hold the record of the FIRST id (taken from this very check: no second stamp-check). Records of
 # earlier successful checks of THIS stage ($memo_file) are reused: the previous rho of a chain, a0c's pq-a1 reference. Same
 # lock argument as for the base: nothing else changes an artifact while the stage runs; a `prune verify` only ever follows a
 # FAILED check of that very id, which never memoizes it.
 ensure_inputs; ensure_base_stamp
 PLAN_WHY=''
 local rf=$art_root/.stamps.$$.json prc=0
 PLAN_WHY=$("${P4[@]}" stamps "$model" --base-dir "$lsx_root" --p4dir "$p4dir" ${pilot_flag[@]+"${pilot_flag[@]}"} \
   ${inp[@]+"${inp[@]}"} ${base_arg[@]+"${base_arg[@]}"} --records-out "$rf" --memo "$memo_file" --ids "$@" 2>&1) || prc=$?
 if (( prc == 0 )); then
  stamp=$("${P4[@]}" stamp-rec "$rf" "$1"); stamp_id=$1; rm -f "$rf"; return 0
 fi
 rm -f "$rf"; stamp_id=''
 # A file under a MEMOIZED stamp (lsx, vocab, meta, stamps) changed identity since the stamp-check hashed it: never "not current, so
 # verify again" (that would paper over the change), always an abort that names the file (R4-03).
 if (( prc == 5 )); then fail "$PLAN_WHY"; fi
 return 1
}
qargs_for() { read -r -a qargs < <("${P4[@]}" qargs "$model" "$1"); }
# Restriction list of a set (pilot Dev = first 1,000; Train = the tune5k roster).
qid_list_for() {
 case $1 in
  dev) if [[ $PILOT == 1 ]]; then echo "$art_root/pilot-dev1000.qids"; fi ;;
  train) echo results/phase2/train_tune5k.qids ;;
 esac
}
# The canonical restrictions are RECOMPUTED on every call and compared (content and order) with any existing file: `first-n`
# writes a missing file and refuses (exit 1) one that differs, so a stale or edited list is never reused.
prep_lists() {
 if [[ $PILOT == 1 ]]; then
  run "${P4[@]}" roster "$model" dev "$art_root/dev-full.roster"
  run "${P4[@]}" first-n "$art_root/dev-full.roster" 1000 "$art_root/pilot-dev1000.qids"
 fi
 run "${P4[@]}" first-n results/phase2/train_tune5k.qids 1000 "$art_root/train-first1000.qids"
 if [[ -f artifacts/phase3/train-pilot.qids && $DRY_RUN != 1 ]]; then
  cmp -s artifacts/phase3/train-pilot.qids "$art_root/train-first1000.qids" || fail 'Train timing roster differs from the Phase 3 order-selection roster'
 fi
}
write_roster() { # set out
 local ql; ql=$(qid_list_for "$1")
 if [[ -n $ql ]]; then run "${P4[@]}" roster "$model" "$1" "$2" --qid-list "$ql"; else run "${P4[@]}" roster "$model" "$1" "$2"; fi
}
pt_current() { # a cached pt_counts.tsv must be this manifest's, this model's, this vocabulary's; the manifest is re-hashed live
 [[ $DRY_RUN == 1 && ! -s $pt ]] && { log "WOULD REQUIRE $pt"; return 0; }
 [[ -s $pt ]] || fail "missing $pt (run the pt stage)"
 local msg; if ! msg=$("${P4[@]}" check-pt-counts "$model" "$pt" --vocab "$index.vocab" 2>&1); then fail "$msg"; fi
}

# search_paths id set algo k: sets label/out/rep/pq/ros/done for one output group
search_paths() {
 label=$1.$3; if [[ $3 == maxscore ]]; then label+=.$ORDER; fi
 label+=".k$4$tag"
 out=$run_root/$2/$label.trec; rep=$art_root/reports/$2.$label.json; pq=$art_root/perquery/$2.$label.tsv
 ros=$run_root/$2/$label.roster; done_rec=$art_root/reports/$2.$label.done.json
}
# search_dargs id set algo k ref norun -> array dargs (arguments of `phase4_common.py done`)
search_dargs() {
 local ql; ql=$(qid_list_for "$2")
 dargs=(--model "$model" --set "$2" --id "$1" --stamp "$stamp" --algo "$3" --k "$4" --done "$done_rec" --report "$rep" --perquery "$pq" --roster "$ros")
 if [[ -n $ql ]]; then dargs+=(--qid-list "$ql"); fi
 if [[ ${6:-0} != 1 ]]; then dargs+=(--run "$out"); fi
 if [[ $3 == maxscore ]]; then dargs+=(--order "$ORDER" --count); fi
 if [[ -n ${5:-} ]]; then dargs+=(--ref "$5"); fi
 if [[ $PILOT == 1 ]]; then dargs+=(--pilot); fi
}
# search_one id set algo k [ref] [norun]: fixed-point exhaustive or MaxScore(ubdf) 12-thread run. A group is complete only if its
# `.done.json` (written LAST) matches the current artifact hash, query / qid-list / roster / reference hashes, arguments and
# output hashes. The roster sidecar is written from the QUERY FILE before the run.
search_one() {
 local id=$1 set=$2 algo=$3 k=$4 ref=${5:-} norun=${6:-0} label out rep pq ros done_rec
 search_paths "$id" "$set" "$algo" "$k"
 require_stamps "$id"
 local dargs=(); search_dargs "$id" "$set" "$algo" "$k" "$ref" "$norun"
 if [[ $DRY_RUN != 1 ]]; then
  local why drc=0
  why=$("${P4[@]}" done check "${dargs[@]}" 2>&1 >/dev/null) || drc=$?
  if (( drc == 0 )); then log "SKIP $label ($set)"; return 0; fi
  if (( drc == 5 )); then fail "$why"; fi          # identity drift under the memoized stamp: abort, never rerun over it
  if [[ -e $done_rec ]]; then log "RERUN $label ($set): $why"; fi
  rm -f "$done_rec"
 fi
 mk "$run_root/$set" "$art_root/reports" "$art_root/perquery"
 # R5-03: the query payload, qid file, restriction list and exhaustive reference are hashed and their file identities captured BEFORE the
 # launch; `done write` records THESE hashes and seals only while every identity is still the bound one.
 # (bind_file is global so that the EXIT trap removes it when the search or the driver is killed in between)
 if [[ $DRY_RUN != 1 ]]; then
  bind_file=$(mktemp "$art_root/.bind.XXXXXX")
  local brc=0
  "${P4[@]}" done bind "${dargs[@]}" --out "$bind_file" || brc=$?
  if (( brc == 5 )); then fail "IDENTITY DRIFT while binding the inputs of $label ($set)"; fi
  if (( brc != 0 )); then fail "cannot bind the inputs of $label ($set)"; fi
 fi
 write_roster "$set" "$ros"
 qargs_for "$set"
 local args=(--lsx "$(lsx_path "$id")" "${qargs[@]}" --algo "$algo" --k "$k" --run-name "phase4$tag" --report "$rep" --perquery "$pq")
 if [[ $norun != 1 ]]; then args+=(--out-run "$out"); fi
 if [[ $algo == maxscore ]]; then args+=(--order "$ORDER" --count); fi
 if [[ -n $ref ]]; then args+=(--check-against "$ref"); fi
 local ql; ql=$(qid_list_for "$set")
 if [[ -n $ql ]]; then args+=(--qid-list "$ql"); fi
 run_rss search "$label.$set" "$lsr" --threads 12 lsx search "${args[@]}"
 if [[ $DRY_RUN == 1 ]]; then log "WOULD write $done_rec (last)"; return 0; fi
 local rc=0
 "${P4[@]}" done write "${dargs[@]}" --bound "$bind_file" -- "${args[@]}" || rc=$?
 rm -f "$bind_file"; bind_file=''
 if (( rc == 2 )); then fail "EMPTY RUN for $label ($set): see the message above (no result line for ANY query)"
 elif (( rc == 5 )); then fail "IDENTITY DRIFT while sealing $label ($set): a file under the stamp, or a query / reference input bound before the launch, changed (see above); not recorded"
 elif (( rc != 0 )); then fail "cannot record $label ($set) as complete"; fi
}
# search_done_ok id set algo k [ref] [norun]: succeeds when the group's done record matches now (sets $stamp, $run_path)
search_done_ok() {
 local label out rep pq ros done_rec
 search_paths "$1" "$2" "$3" "$4"
 run_path=$out
 [[ $DRY_RUN == 1 ]] && return 0
 require_stamps "$1"
 local dargs=(); search_dargs "$1" "$2" "$3" "$4" "${5:-}" "${6:-0}"
 local why drc=0
 why=$("${P4[@]}" done check "${dargs[@]}" 2>&1 >/dev/null) || drc=$?
 if (( drc == 5 )); then fail "$why"; fi              # identity drift under the memoized stamp: abort
 return "$drc"
}

# ------------------------------------------------------------------------------------------------- stages: build
identity_gate() {
 local gate=$art_root/identity-gate.json scratch=$p4dir/.identity-scratch-$$-$(date +%s) id
 id=prune-pq-a0-r100.kmeans-pt-p2-b4.B128.fx
 local cfgfiles=(--config-file scripts/phase2_configs.json --config-file "$p2cfg")
 if [[ $DRY_RUN != 1 ]]; then ensure_inputs; fi
 # A record is reused only against the CURRENT fingerprints: base, rinv sha256[:16] (once per stage), pt_counts, manifest, vocabulary,
 # the config files and the resolved config digest (`lsr prune config-digest`, in the inputs record).
 local gargs=(identity check --model "$model" --gate "$gate" --base-lsx "$lsx_root/$BASE.lsx" --pt "$pt" --ptset-meta "$ptmeta" --rinv-vocab "$index.vocab"
  ${inp[@]+"${inp[@]}"} "${cfgfiles[@]}")
 if [[ $DRY_RUN != 1 && -s $gate ]]; then
  local why
  if why=$("${P4[@]}" "${gargs[@]}" 2>&1); then log "SKIP identity gate (record $gate is current)"; return 0; fi
  log "identity gate record is stale: $why"
 fi
 [[ $DRY_RUN == 1 ]] || have_stamps "$BASE" || fail 'Phase 3 base lacks its current verification stamp'
 local leftovers; leftovers=$(ls -d "$p4dir"/.identity-scratch-* 2>/dev/null || true)
 if [[ -n $leftovers ]]; then log "NOTE earlier identity scratch dirs remain (a crashed gate; safe to delete): $(echo "$leftovers" | tr '\n' ' ')"; fi
 run_build identity-r100 "$lsr" --threads 12 prune build --index "$index" --model "$model" --config kmeans-pt-p2-b4 --configs scripts/phase2_configs.json \
  --phase2-configs "$p2cfg" --pt "$pt" --ptset-meta "$ptmeta" --pipeline pq --arm a0 --rho 100 --seed 13 --block 128 --out "$scratch" --recover-interrupted
 if [[ $DRY_RUN == 1 ]]; then
  log "WOULD cmp $scratch/$id.lsx $lsx_root/$BASE.lsx (and .vocab), publish $gate atomically, delete $scratch"; return 0
 fi
 cmp "$scratch/$id.lsx" "$lsx_root/$BASE.lsx" || fail 'identity gate: r100 .lsx differs from the Phase 3 base (scratch kept)'
 cmp "$scratch/$id.lsx.vocab" "$lsx_root/$BASE.lsx.vocab" || fail 'identity gate: r100 .vocab differs from the Phase 3 base (scratch kept)'
 "${P4[@]}" identity write --model "$model" --gate "$gate" --base-lsx "$lsx_root/$BASE.lsx" --pt "$pt" --ptset-meta "$ptmeta" \
  --rinv-vocab "$index.vocab" --scratch-lsx "$scratch/$id.lsx" --artifact "$id" ${inp[@]+"${inp[@]}"} "${cfgfiles[@]}"
 rm -rf "$scratch"
 log "identity gate passed ($gate); scratch removed"
}

f32_args() { # [root]: --f32-runs/--set args for pq chains into the array f32args: exactly the sets of $fsets
 f32args=(--f32-runs "${1:-$f32_root}" --k 1000)
 local s ql spec
 for s in "${fsets[@]}"; do
  spec="name=$s,$("${P4[@]}" set-spec "$model" "$s")"; ql=$(qid_list_for "$s")
  if [[ -n $ql ]]; then spec+=",qid-list=$ql"; fi
  f32args+=(--set "$spec")
 done
}

# build_chain pipeline arm: ONE lsr call with the FULL rho list of the chain; lsr keeps a present step only if its record
# equals the one this step computes, refuses a partial artifact or a run directory bound to something else, and rewrites a
# missing run directory. Only a partial (1-2 of 3 files) artifact stops the shell, and only when everything is present is
# the call skipped (nothing for lsr to resume).
f32_runs_ok() { # id: succeeds iff the pruned-f32 run directory of the artifact satisfies the full runs.json contract now
 "${P4[@]}" f32-runs-check --model "$model" --id "$1" --lsx "$(lsx_path "$1")" --dir "$f32_root/$1" --sets "${fsets[@]}" --k 1000 \
  --roster-dir "$art_root" ${pilot_flag[@]+"${pilot_flag[@]}"} > /dev/null 2>&1
}
build_chain() {
 local pipeline=$1 arm=$2 id pl a rho kind ch prev timed f32 files rhos='' n_present=0 n_all=0 want_f32=0 s missing_runs=0 cm=()
 while IFS=$'\t' read -r id pl a rho kind ch prev timed f32; do
  files=0; n_all=$((n_all+1))
  for suffix in .lsx .lsx.vocab .lsx.meta.json; do if [[ -e $p4dir/$id$suffix ]]; then files=$((files+1)); fi; done
  # The .lsx is published LAST: side files without it are an interrupted build (`--recover-interrupted` removes them, together
  # with abandoned staging directories); an .lsx WITHOUT its side files is a damaged artifact and stays refused.
  if (( files == 3 )); then n_present=$((n_present+1))
  elif (( files != 0 )) && [[ -e $p4dir/$id.lsx ]]; then fail "partial artifact $id in $p4dir (a published .lsx without its side files: inspect; no automatic replacement)"
  elif (( files != 0 )); then log "NOTE $id: side files without a published .lsx (an interrupted build): lsr --recover-interrupted removes them"; fi
  rhos+="${rhos:+,}$rho"; want_f32=$f32
  if [[ $f32 == 1 && $files == 3 ]]; then
   # the FULL runs.json contract (keep fields, query bindings, k, set list, run hashes), not a mere existence test; a directory
   # that fails it sends the chain to lsr, which resumes a matching one, rewrites a missing one and refuses a foreign one
   f32_runs_ok "$id" || missing_runs=$((missing_runs+1))
  fi
  if [[ $arm == a0c ]]; then cm+=(--cost-match-from "$p4dir/$(printf 'prune-pq-a1-r%03d.kmeans-pt-p2-b4.B128.fx' "$rho").lsx"); fi
 done < <(chain_rows "$pipeline-$arm")
 if (( n_present == n_all && missing_runs == 0 )) && [[ $DRY_RUN != 1 ]]; then log "SKIP chain $pipeline-$arm (all $n_all artifacts present; verify decides if they are current)"; return 0; fi
 local args=(prune build --index "$index" --model "$model" --config kmeans-pt-p2-b4 --configs scripts/phase2_configs.json
  --phase2-configs "$p2cfg" --pt "$pt" --ptset-meta "$ptmeta" --pipeline "$pipeline" --arm "$arm" --rho "$rhos"
  --seed 13 --block 128 --out "$p4dir" --recover-interrupted)
 if (( ${#cm[@]} )); then args+=("${cm[@]}"); fi
 if [[ $want_f32 == 1 ]]; then f32_args; args+=("${f32args[@]}"); mk "$f32_root"; fi
 run_build "$pipeline-$arm" "$lsr" --threads 12 "${args[@]}"
}

verify_one() { # id prev [force]: on return (not DRY) $stamp is the current record of $id, taken from plan_consistent's own check
 local id=$1 prev=$2 force=${3:-0} lsx need=("$1") a1
 lsx=$(lsx_path "$id")
 if [[ $prev != - ]]; then need+=("$prev"); fi
 case $id in prune-pq-a0c-r*) a1="prune-pq-a1-${id#prune-pq-a0c-}"; need+=("$a1") ;; *) a1='' ;; esac
 if [[ $DRY_RUN != 1 && $force != 1 ]] && plan_consistent "${need[@]}"; then log "SKIP verify $id (current stamps, consistent with the plan, inputs current)"; return 0; fi
 local args=(prune verify --lsx "$lsx" --index "$index" --pt "$pt" --ptset-meta "$ptmeta" --configs scripts/phase2_configs.json --phase2-configs "$p2cfg")
 if [[ $prev != - ]]; then args+=(--nested-with "$(lsx_path "$prev")"); fi
 # a0c is verified against the pq-a1 artifact at the same rho that its cost target comes from (itself stamped first).
 if [[ -n $a1 ]]; then args+=(--cost-match-from "$(lsx_path "$a1")"); fi
 if [[ $DRY_RUN != 1 ]]; then ensure_inputs; fi
 run_rss verify "$id" "$lsr" --threads 12 "${args[@]}"
 if [[ $DRY_RUN != 1 ]]; then
  plan_consistent "${need[@]}" || fail "stamps of $id (or its references) are not consistent with the plan after verify: $PLAN_WHY"
 fi
}

# Published artifacts are never silently rebuilt over: every one that exists must have been built (meta.json prune record) and
# verified (its stamp's inputs) against the CURRENT source / config fingerprints, else the stage fails naming it (R3-01).
check_published() {
 if [[ $DRY_RUN == 1 ]]; then log "WOULD CHECK every published artifact's meta.json / stamp inputs against the current inputs"; return 0; fi
 ensure_inputs
 local lsxs=() id rest msg
 while IFS=$'\t' read -r id rest; do
  if [[ -e $p4dir/$id.lsx ]]; then lsxs+=("$p4dir/$id.lsx"); fi   # (side files WITHOUT an .lsx are an interrupted build: lsr --recover-interrupted removes them)
 done < <(plan_rows)
 if (( ${#lsxs[@]} == 0 )); then return 0; fi
 if ! msg=$("${P4[@]}" check-built --inputs "$inputs_file" "${lsxs[@]}" 2>&1); then fail "$msg"; fi
 log "$msg"
}

stage_build() {
 require_rss_gate
 prep_lists          # the pilot rosters (pilot-dev1000, train-first1000) exist before any command names them
 pt_current
 check_published
 identity_gate
 local c arm pl
 # Everything except the cost-matched chain (it needs verified pq-a1 artifacts).
 for c in $(plan_rows | awk -F'\t' '{print $6}' | awk '!s[$0]++'); do
  pl=${c%%-*}; arm=${c#*-}
  if [[ $arm == a0c ]]; then continue; fi
  build_chain "$pl" "$arm"
 done
 if plan_rows | awk -F'\t' '$6 == "pq-a0c" {f=1} END {exit !f}'; then
  # The WHOLE pq-a1 chain (r075 -> r050 -> r030 -> r020), in order: each reference must already carry a current stamp
  # when the next step names it as --nested-with, and a0c needs the r050/r030/r020 stamps for --cost-match-from.
  local id pl2 a rho kind ch prev rest
  while IFS=$'\t' read -r id pl2 a rho kind ch prev rest; do
   (( rho >= 20 )) || continue
   verify_one "$id" "$prev"
  done < <(chain_rows pq-a1)
  build_chain pq a0c
 fi
 cooldown
}

# ------------------------------------------------------------------------------------------------- stages: verify
keepcheck() { # id outfile [--all-terms]
 local id=$1 out=$2 extra=${3:-} pipeline=${1#prune-}
 pipeline=${pipeline%%-*}
 local kargs=(--lsx "$(lsx_path "$id")" --rinv "$index" --pt "$pt" --lsr "$lsr" --out "$out")
 if [[ -n $extra ]]; then kargs+=("$extra"); fi
 if [[ $DRY_RUN != 1 && -s $out ]]; then
  # reused only if it matches the CURRENT stamp and carries the stamp's sealed source/config fingerprint (rinv, pt, vocab, config)
  local ck=(keepcheck-ok "$out" --stamp "$stamp" --pt "$pt" --pipeline "$pipeline" ${inp[@]+"${inp[@]}"})
  if [[ -n $extra ]]; then ck+=(--all-terms); fi
  local kwhy krc=0
  kwhy=$("${P4[@]}" "${ck[@]}" 2>&1) || krc=$?
  if (( krc == 0 )); then log "SKIP keep check $id ${extra}"; return 0; fi
  if (( krc == 5 )); then fail "$kwhy"; fi
  log "RERUN keep check $id ${extra}: the record does not match the current stamp, inputs or config"
  rm -f "$out"
 fi
 mk "$(dirname "$out")"
 run "$PY" -I scripts/phase4_check_keep.py "${kargs[@]}" >&2   # its JSON goes to --out (atomic, only OK/SKIP), never to a redirect
 if [[ $DRY_RUN != 1 ]]; then "${P4[@]}" keepcheck-seal "$out" --stamp "$stamp"; fi
}
stage_verify() {
 local id pl arm rho kind ch prev timed f32
 require_rss_gate
 pt_current
 mk "$art_root/keepcheck"
 while IFS=$'\t' read -r id pl arm rho kind ch prev timed f32; do
  verify_one "$id" "$prev"
  if [[ $DRY_RUN == 1 ]]; then require_stamps "$id"; fi    # (not DRY: verify_one already holds the record: no third stamp-check)
  keepcheck "$id" "$art_root/keepcheck/$id.json"
  # Every term of one artifact per chain (the rho=50 one) on deepimpact.
  if [[ $model == deepimpact && $rho == 50 ]]; then keepcheck "$id" "$art_root/keepcheck/$id.all-terms.json" --all-terms; fi
 done < <(plan_rows)
}

stage_f32() {
 local id pl arm rho kind ch prev timed f32 s rc
 require_rss_gate
 prep_lists
 while IFS=$'\t' read -r id pl arm rho kind ch prev timed f32; do
  [[ $f32 == 1 ]] || continue
  if [[ $DRY_RUN == 1 ]]; then log "WOULD REQUIRE runs.json at $f32_root/$id naming exactly: ${fsets[*]} (k=1000), keep fields = the stamped meta.json, query bindings = the current files, run hashes = the .trec files; then write rosters + f32.done.json"; continue; fi
  require_stamps "$id"
  [[ -s $f32_root/$id/runs.json ]] || fail "MISSING pruned-f32 runs for $id: rerun the build stage (lsr rewrites a missing run directory)"
  # A record that still validates is kept AS IS (rewriting it would change nothing but its date, and complete.json binds its hash). Exit
  # status 5 (identity drift under the memoized stamp) aborts: it is never "not done, so write it".
  rc=0
  "${P4[@]}" f32-done check --model "$model" --id "$id" --stamp "$stamp" --dir "$f32_root/$id" --sets "${fsets[@]}" --k 1000 \
   --roster-dir "$art_root" ${pilot_flag[@]+"${pilot_flag[@]}"} > /dev/null 2>"$art_root/.f32check.$$" || rc=$?
  if (( rc == 5 )); then local why5; why5=$(tail -c 400 "$art_root/.f32check.$$"); rm -f "$art_root/.f32check.$$"; fail "IDENTITY DRIFT while checking the f32 record of $id: $why5"; fi
  rm -f "$art_root/.f32check.$$"
  if (( rc == 0 )); then log "SKIP f32-done $id (record still validates)"; continue; fi
  for s in "${fsets[@]}"; do write_roster "$s" "$f32_root/$id/$s.roster"; done   # rewritten from the query file (atomic) when the record is missing/stale
  rc=0
  # `f32-done write` checks the FULL runs.json against the stamped meta.json and the current query bindings and refuses (never
  # stamps over) a directory that fails any of it
  "${P4[@]}" f32-done write --model "$model" --id "$id" --stamp "$stamp" --dir "$f32_root/$id" --sets "${fsets[@]}" --k 1000 \
   --roster-dir "$art_root" ${pilot_flag[@]+"${pilot_flag[@]}"} || rc=$?
  if (( rc == 2 )); then fail "EMPTY pruned-f32 run for $id"
  elif (( rc == 5 )); then fail "IDENTITY DRIFT while sealing the f32 record of $id: a file under the stamp changed (see above)"
  elif (( rc != 0 )); then fail "pruned-f32 runs of $id do not satisfy the runs.json contract (see above)"; fi
 done < <(plan_rows)
 log "f32 runs complete"
}

# ------------------------------------------------------------------------------------------------- stages: runs
stage_quality() {
 require_rss_gate
 prep_lists
 local id rest s
 while IFS=$'\t' read -r id rest; do
  require_stamps "$id"       # ONCE per artifact (outside the set loop); the sets reuse the record
  for s in "${sets[@]}"; do search_one "$id" "$s" exhaustive 1000; done
 done < <(plan_rows)
 cooldown
}
stage_equiv() {
 require_rss_gate
 prep_lists
 local order_file=results/phase3/$model/order.txt
 if [[ -f $order_file && $(cat "$order_file") != "$ORDER" ]]; then fail "Phase 3 selected order $(cat "$order_file"), Phase 4 freezes $ORDER"; fi
 local id pl arm rho kind rest s k ref run_path
 while IFS=$'\t' read -r id pl arm rho kind rest; do
  [[ $kind == p1 || $kind == p1c ]] || continue
  require_stamps "$id"       # ONCE per artifact (outside the set and k loops)
  for s in "${sets[@]}"; do
   search_paths "$id" "$s" exhaustive 1000; ref=$out
   if [[ $DRY_RUN != 1 ]] && ! search_done_ok "$id" "$s" exhaustive 1000; then fail "the exhaustive reference of $id/$s is not complete (run the quality stage)"; fi
   # norun=1: equivalence is checked against the reference inside lsr; no MaxScore run file is written
   for k in 1000 10; do search_one "$id" "$s" maxscore "$k" "$ref" 1; done
  done
 done < <(plan_rows)
 cooldown
}

# ------------------------------------------------------------------------------------------------- stages: latency
bench_set() { # sets bset (dev|train), bargs, bqlist, devset for the session's query set
 bargs=(); bqlist=''
 if [[ $PILOT == 1 ]]; then
  bset=train; bqlist="$art_root/train-first1000.qids"; bargs=(--qid-list "$bqlist"); devset='train-first1000'
 else
  bset=dev; devset=full
  if [[ $model == splade ]]; then bqlist=$latency_qids; bargs=(--qid-list "$bqlist"); devset="subset:$latency_qids"; fi
 fi
 if [[ $DRY_RUN != 1 ]]; then
  if [[ -f $bench_dir/DEVSET ]]; then
   [[ $(cat "$bench_dir/DEVSET") == "$devset" ]] || fail "latency query set $devset differs from $(cat "$bench_dir/DEVSET") (never mix sets in one artifact root)"
  else echo "$devset" > "$bench_dir/DEVSET"; fi
 fi
}
bench_roster() { # out: the session's query roster, from the query FILE
 if [[ -n $bqlist ]]; then run "${P4[@]}" roster "$model" "$bset" "$1" --qid-list "$bqlist"; else run "${P4[@]}" roster "$model" "$bset" "$1"; fi
}
bench_one() { # id order k suffix: one single-thread `lsx bench` run (200 warm-ups, 2 passes, no counters pass)
 local id=$1 order=$2 k=$3 suffix=$4 label
 label=$id.$order.k$k.$suffix
 qargs_for "$bset"
 local args=(--lsx "$(lsx_path "$id")" "${qargs[@]}" ${bargs[@]+"${bargs[@]}"} --algo maxscore --order "$order" --k "$k" --run-name "phase4$tag"
  --warmup-queries "${WARMUP_QUERIES:-200}" --passes 2 --no-counters-pass --report "$bench_dir/$label.json" --perquery "$bench_dir/$label.tsv" --timings "$bench_dir/$label.timings.tsv")
 run_rss bench "$label" "$lsr" --threads 1 lsx bench "${args[@]}"
}
thermal_prerun() { # discarded >= PRERUN_SECONDS single-thread MaxScore on U (spec §6.2): measures nothing, writes nothing
 qargs_for "$bset"
 local args=(--lsx "$(lsx_path "$BASE")" "${qargs[@]}" ${bargs[@]+"${bargs[@]}"} --algo maxscore --order "$ORDER" --k 10 --run-name "phase4$tag" --warmup-queries 0 --passes 1 --no-counters-pass)
 if [[ $DRY_RUN == 1 ]]; then
  run_rss bench thermal-prerun "$lsr" --threads 1 lsx bench "${args[@]}"; log "(DRY: repeated until ${PRERUN_SECONDS:-90} s have elapsed; its output is discarded)"; return 0
 fi
 local end=$((SECONDS + ${PRERUN_SECONDS:-90})) n=0
 while (( SECONDS < end )); do run_rss bench thermal-prerun "$lsr" --threads 1 lsx bench "${args[@]}" > /dev/null; n=$((n+1)); done
 log "thermal pre-run: $n pass(es), discarded"
}
anchor_bench() { bench_one "$BASE" ub 10 "$1"; }
# session_cmd subcommand [args]: the session helpers share these arguments
session_cmd() { local sub=$1; shift; ensure_inputs; ensure_base_stamp
 "${P4[@]}" "$sub" --model "$model" --bench-dir "$bench_dir" --base-dir "$lsx_root" --p4dir "$p4dir" ${pilot_flag[@]+"${pilot_flag[@]}"} ${inp[@]+"${inp[@]}"} \
  ${base_arg[@]+"${base_arg[@]}"} "$@"; }
session_arms_for() { # k rho
 if [[ $DRY_RUN == 1 ]]; then "${P4[@]}" session-arms "$model" "$2" --k "$1" ${pilot_flag[@]+"${pilot_flag[@]}"} --default
 else "${P4[@]}" session-arms "$model" "$2" --k "$1" ${pilot_flag[@]+"${pilot_flag[@]}"}; fi
}
# run_session kind k rho attempt sid arms... : one attempt (unique name: timestamp + attempt number). Sets $verdict to the
# validator's VALID / INVALID; any other outcome of the validator is a hard failure. (Called plainly, never under `||`, so
# `set -e` stays in force for every command inside.)
verdict=''
run_session() {
 local kind=$1 k=$2 rho=$3 attempt=$4 sid=$5; shift 5
 local arms=("$@") seed=$((13 + sid)) perm session rosterf n arm i pos_seen=' ' rc=0 label
 verdict=VALID
 read -r -a perm < <("${P4[@]}" permutation "$seed" "${arms[@]}")
 local kname=''; if [[ $kind == order ]]; then kname=-order; fi
 session=p4${kname}-k$k-r$(printf '%03d' "$rho")-$(date +%Y%m%dT%H%M%S)-a$attempt$tag
 [[ $kind == order ]] && label=order || label=latency
 log "SESSION $session kind=$kind k=$k rho=$rho seed=$seed attempt=$attempt order=${perm[*]}"
 rosterf=$bench_dir/$session.roster
 if [[ $DRY_RUN == 1 ]]; then log "WOULD session-start $session (writes session.json with roster/arm hashes from stamp-check)"
 else
  mk "$bench_dir"; bench_roster "$rosterf"
  session_cmd session-start --name "$session" --kind "$kind" --k "$k" --rho "$rho" --attempt "$attempt" --roster "$rosterf" \
   --set-label "$devset" --set "$bset" ${bqlist:+--qid-list "$bqlist"} > /dev/null
 fi
 cooldown
 if [[ $kind == latency ]]; then thermal_prerun; anchor_bench "$session.anchor-start"; fi
 i=0
 for arm in "${perm[@]}"; do
  i=$((i+1))
  local n_run=run1
  if [[ $pos_seen == *" $arm "* ]]; then n_run=run2; else pos_seen+="$arm "; fi
  if [[ $kind == order ]]; then bench_one "prune-pq-a1-r$(printf '%03d' "$ORDER_RHO").kmeans-pt-p2-b4.B128.fx" "$arm" "$k" "$session.$n_run"
  else bench_one "$("${P4[@]}" arm-artifact "$model" "$arm" "$rho")" "$ORDER" "$k" "$session.$n_run"; fi
 done
 if [[ $kind == latency ]]; then anchor_bench "$session.anchor-end"; fi
 if [[ $DRY_RUN == 1 ]]; then log "WOULD session-finish $session: validator, then ONE atomic terminal record (VALID/INVALID + reason)"; return 0; fi
 session_cmd session-finish --name "$session" --kind "$kind" --roster "$rosterf" > "$bench_dir/.finish.$$" || rc=$?
 log "$(cat "$bench_dir/.finish.$$") session=$session (attempt $attempt)"; rm -f "$bench_dir/.finish.$$"
 if (( rc == 1 )); then verdict=INVALID; elif (( rc != 0 )); then fail "session $session: validation could not run (exit $rc)"; fi
}
ORDER_RHO=20
bench_session() { # k rho
 local k=$1 rho=$2 sid arms cell st nm bad rc
 if [[ $PILOT == 1 ]]; then sid=0; else sid=$("${P4[@]}" session-id "$k" "$rho"); fi
 read -r -a arms < <(session_arms_for "$k" "$rho")
 bad=0
 if [[ $DRY_RUN != 1 ]]; then
  "${P4[@]}" session-abandon --bench-dir "$bench_dir" | while read -r l; do log "$l (crashed attempt closed INVALID, not counted)"; done
  cell=$("${P4[@]}" session-cell --bench-dir "$bench_dir" --k "$k" --rho "$rho"); read -r st nm bad <<< "$cell"
  if [[ $st == VALID ]]; then
   local rf=$bench_dir/.roster.$$; bench_roster "$rf"
   if session_cmd session-status --name "$nm" --roster "$rf" >/dev/null 2>&1; then log "SKIP valid session $nm (k=$k rho=$rho, revalidated)"; rm -f "$rf"; return 0; fi
   rm -f "$rf"; fail "VALID session $nm no longer validates (artifact or inputs changed): inspect it; sessions are never replaced silently"
  fi
 fi
 local attempt=$((bad + 1))
 while (( attempt <= 3 )); do
  run_session latency "$k" "$rho" "$attempt" "$sid" "${arms[@]}"
  if [[ $verdict == VALID ]]; then return 0; fi
  log "INVALID session k=$k rho=$rho (attempt $attempt of 3): see its terminal record"
  attempt=$((attempt+1))
 done
 fail "session k=$k rho=$rho invalid after 3 attempts (the gate is not changed post hoc)"
}
stage_bench() {
 quiet_check
 require_rss_gate
 prep_lists
 bench_set
 mk "$bench_dir"
 require_stamps "$BASE"
 local k rho
 if [[ $PILOT == 1 ]]; then bench_session 10 50; return 0; fi
 if [[ $DRY_RUN != 1 && ! -s $timing_plan ]]; then fail "missing the frozen timing plan $timing_plan (run the timing stage after the pilot)"; fi
 if [[ $DRY_RUN == 1 ]]; then "${P4[@]}" session-arms "$model" 50 --k 10 --default > /dev/null   # (the frozen plan does not exist in a dry run)
 else "${P4[@]}" session-arms "$model" 50 --k 10 > /dev/null || fail 'the timing plan is invalid or its pilot RSS decision is not OK'; fi
 for k in ${BENCH_K:-10 1000}; do for rho in ${BENCH_RHOS:-75 50 30 20 10}; do bench_session "$k" "$rho"; done; done
}
# The frozen timing plan (spec §10): reproducible projection from the TRAIN pilot; applies the seven-hour rule and records the
# pilot peak-RSS decision. Both this driver (arms per cell) and the aggregator (expected sessions) read it.
stage_timing() {
 [[ $PILOT != 1 ]] || fail 'the timing plan is written from the pilot outputs without PILOT=1'
 local pb=artifacts/phase4-pilot/$model/bench pl=indexes/lsx/$model/phase4-pilot nq
 if [[ $DRY_RUN == 1 ]]; then log "WOULD write $timing_plan from $pb and $pl (pilot revalidated against the canonical Train roster and the current stamps; peak RSS of build/verify/search from $pilot_rss_file)"; return 0; fi
 if [[ $model == splade ]]; then run "${P4[@]}" roster "$model" dev "$art_root/.plan-roster" --qid-list "$latency_qids"; else run "${P4[@]}" roster "$model" dev "$art_root/.plan-roster"; fi
 nq=$(wc -l < "$art_root/.plan-roster" | tr -d ' '); rm -f "$art_root/.plan-roster"
 ensure_inputs
 # Only an OK plan is frozen. Exit status != 0 on an RSS ABORT / INCOMPLETE decision (its projection goes to an attempt-specific
 # audit file in $art_root, NOT to $timing_plan), on a pilot that no longer validates, or on identity drift under a stamp.
 ensure_base_stamp
 run "${P4[@]}" timing-plan "$model" --pilot-bench-dir "$pb" --pilot-lsx-dir "$pl" --base-dir "$lsx_root" --nq "$nq" --out "$timing_plan" \
  --audit-dir "$art_root" --rss-file "$pilot_rss_file" ${inp[@]+"${inp[@]}"} ${base_arg[@]+"${base_arg[@]}"}
}
# Spec §6.3: order sensitivity (ub, df, ubdf) on pq-a1-r020, Train first 1,000 of train_tune5k, mirrored seeded order.
stage_order() {
 quiet_check
 require_rss_gate
 prep_lists
 bset=train; bqlist="$art_root/train-first1000.qids"; bargs=(--qid-list "$bqlist"); devset=train-first1000
 mk "$bench_dir"
 local k rc cell st nm bad rf
 for k in 10 1000; do
  bad=0
  if [[ $DRY_RUN != 1 ]]; then
   "${P4[@]}" session-abandon --bench-dir "$bench_dir" >/dev/null
   cell=$("${P4[@]}" session-cell --bench-dir "$bench_dir" --kind order --k "$k" --rho "$ORDER_RHO"); read -r st nm bad <<< "$cell"
   if [[ $st == VALID ]]; then
    # a VALID session is revalidated like a latency one (stamps, roster, every report and timing file, query bindings, terminal hashes)
    rf=$bench_dir/.roster.$$; bench_roster "$rf"
    if session_cmd session-status --name "$nm" --kind order --roster "$rf" >/dev/null 2>&1; then log "SKIP order k=$k ($nm, revalidated)"; rm -f "$rf"; continue; fi
    rm -f "$rf"; fail "VALID order session $nm no longer validates (artifact or inputs changed): inspect it; sessions are never replaced silently"
   fi
  fi
  run_session order "$k" "$ORDER_RHO" $((bad + 1)) "$("${P4[@]}" session-id "$k" "$ORDER_RHO")" ub df ubdf
  if [[ $verdict != VALID ]]; then fail "order sensitivity session k=$k is INVALID (see its terminal record)"; fi
 done
}

# ------------------------------------------------------------------------------------------------- stages: pt etc.
stage_ptset() {
 if "${P4[@]}" check-ptset >/dev/null 2>&1; then log 'SKIP ptset (v2 manifest and every file it names match the disk)'; return 0; fi
 run "$PY" -I scripts/phase4_make_ptset.py
}
stage_pt() {
 if [[ -s $pt ]]; then
  # Never reuse silently: the header must equal the current manifest, qid list, model and vocabulary.
  local msg; if ! msg=$("${P4[@]}" check-pt-counts "$model" "$pt" --vocab "$index.vocab" 2>&1); then fail "$msg"; fi
  log "SKIP pt ($pt header matches the current manifest and vocabulary)"; return 0
 fi
 if [[ $DRY_RUN != 1 ]]; then "${P4[@]}" check-ptset >/dev/null 2>&1 || fail 'train-pt outputs missing or stale (run the ptset stage)'; fi
 mk "$res_root"
 # `lsr prune pt` enforces the manifest itself (payload, roster, n, uniqueness, every exclusion source); no forbid lists.
 local args=(prune pt --index "$index" --model "$model" --set "name=train-pt,$("${P4[@]}" set-spec "$model" trainpt),qid-list=results/phase4/train_pt.qids" --ptset-meta "$ptmeta")
 if [[ $model == splade ]]; then args+=(--qsum); fi
 args+=(--out "$pt")
 run "$lsr" --threads 12 "${args[@]}"
}
refuse_pilot() { if [[ $PILOT == 1 ]]; then fail 'pilot outputs never enter tables: aggregate/signif/plots/cleanup are refused with PILOT=1'; fi; }
require_complete() { # the aggregator's completion manifest of both models (or $model for cleanup)
 local m msg
 for m in "$@"; do
  [[ $DRY_RUN == 1 ]] && { log "WOULD REQUIRE the completion manifest of $m"; continue; }
  if ! msg=$("${P4[@]}" check-complete "$m" 2>&1); then fail "$msg"; fi
 done
}
stage_cleanup() {
 refuse_pilot
 if [[ $DRY_RUN == 1 ]]; then log "WOULD REQUIRE the completion manifest of $model once, then list the Dev runs it records (CONFIRM_CLEANUP=1 deletes)"; return 0; fi
 local files=() f out del=()
 for f in "$run_root"/dev/*.trec; do if [[ -e $f ]]; then files+=("$f"); fi; done
 if [[ ${CONFIRM_CLEANUP:-0} == 1 ]]; then del=(--delete); fi
 # ONE python call: the manifest is validated once, then each target is re-hashed right before it is deleted. Which runs are
 # targets (every Dev run except the a0 / a1 / a0c chains') is decided there; only runs recorded in complete.json with their
 # recorded hash are removed, any other makes the whole call fail.
 if (( ${#files[@]} == 0 )); then require_complete "$model"; log "cleanup: no Dev runs on disk"; return 0; fi
 if ! out=$("${P4[@]}" cleanup-run "$model" ${del[@]+"${del[@]}"} "${files[@]}" 2>&1); then fail "$out"; fi
 printf '%s\n' "$out" | while IFS= read -r f; do log "$f"; done
}

# ------------------------------------------------------------------------------------------------- pilot RSS coverage (R4-02, R5-01)
# The pilot's rss.jsonl decides the full run (`rss-gate`, the timing plan). A kill AFTER a pilot stage published its output but BEFORE
# the wrapped command's row was recorded leaves a current output without a measurement, and a resumed stage would SKIP it: the
# coverage would never be completed (and must never be assumed). Coverage is defined by WORKLOAD and PARAMETERS, not by the stage name
# (`phase4_common.rss_workload_ok`; each row carries the params derived from its own argv): the identity r100 build, a k=10 search, the
# thermal pre-run do not count. So after every pilot stage that maps to a required RSS stage, a missing covering row makes the driver
# REPEAT exactly the missing workload, ALWAYS into fresh scratch (never over a published output group or its `.done.json`):
#   build   a pruned pq-a0 chain WITH its pruned-f32 runs (fresh `mktemp -d` out and runs directories, removed afterwards)
#   verify  a forced re-verification of the first (pruned) artifact (its stamp is rewritten with identical content; the memo is dropped)
#   search  the exhaustive k=1000 run of the first artifact on the Dev pilot set, into scratch (run, report, per-query, discarded)
#   bench   one discarded single-thread MaxScore run on the unpruned base with the TIMED protocol (2 passes, the production warm-up)
remeasure_build() {
 local sc rc id pl a rho rest rhos=''
 new_scratch "$p4dir" build; sc=$SCRATCH
 new_scratch "$run_root" build; rc=$SCRATCH
 while IFS=$'\t' read -r id pl a rho rest; do rhos+="${rhos:+,}$rho"; done < <(chain_rows pq-a0)
 f32_args "$rc"
 run_build remeasure-build "$lsr" --threads 12 prune build --index "$index" --model "$model" --config kmeans-pt-p2-b4 --configs scripts/phase2_configs.json \
  --phase2-configs "$p2cfg" --pt "$pt" --ptset-meta "$ptmeta" --pipeline pq --arm a0 --rho "$rhos" --seed 13 --block 128 --out "$sc" \
  --recover-interrupted "${f32args[@]}"
 drop_scratch "$sc" "$rc"
}
remeasure_verify() { # a full verify of the first plan artifact under the RSS wrapper; --no-stamp publishes nothing (stamps keep their inodes)
 local id prev rest
 read -r id prev rest < <(plan_rows | awk -F'\t' 'NR == 1 {print $1, $7}')
 require_stamps "$id"
 local args=(prune verify --no-stamp --lsx "$(lsx_path "$id")" --index "$index" --pt "$pt" --ptset-meta "$ptmeta" --configs scripts/phase2_configs.json --phase2-configs "$p2cfg")
 if [[ $prev != - ]]; then args+=(--nested-with "$(lsx_path "$prev")"); fi
 case $id in prune-pq-a0c-r*) args+=(--cost-match-from "$(lsx_path "prune-pq-a1-${id#prune-pq-a0c-}")") ;; esac
 ensure_inputs
 run_rss verify "$id" "$lsr" --threads 12 "${args[@]}"
}
remeasure_search() {
 local id sc ql
 id=$(plan_rows | awk -F'\t' 'NR == 1 {print $1}')
 require_stamps "$id"
 new_scratch "$art_root" search; sc=$SCRATCH
 qargs_for dev; ql=$(qid_list_for dev)
 local args=(--lsx "$(lsx_path "$id")" "${qargs[@]}" --algo exhaustive --k 1000 --run-name "phase4$tag" --report "$sc/report.json" --perquery "$sc/perquery.tsv" --out-run "$sc/run.trec")
 if [[ -n $ql ]]; then args+=(--qid-list "$ql"); fi
 run_rss search remeasure-search.dev "$lsr" --threads 12 lsx search "${args[@]}"
 drop_scratch "$sc"
}
remeasure_bench() {
 local sc
 new_scratch "$art_root" bench; sc=$SCRATCH
 qargs_for "$bset"
 local args=(--lsx "$(lsx_path "$BASE")" "${qargs[@]}" ${bargs[@]+"${bargs[@]}"} --algo maxscore --order "$ORDER" --k 10 --run-name "phase4$tag"
  --warmup-queries "${WARMUP_QUERIES:-200}" --passes 2 --no-counters-pass --report "$sc/report.json" --perquery "$sc/perquery.tsv" --timings "$sc/timings.tsv")
 run_rss bench remeasure-bench "$lsr" --threads 1 lsx bench "${args[@]}" > /dev/null
 drop_scratch "$sc"
}
ensure_measured() { # stage: PILOT=1 only; the pilot decision needs a successful wrapped row of the required WORKLOAD per required stage
 local st=$1 rs=''
 case $st in build) rs=build ;; verify) rs=verify ;; quality|equiv) rs=search ;; bench|order) rs=bench ;; *) return 0 ;; esac
 [[ $PILOT == 1 ]] || return 0
 if [[ $DRY_RUN == 1 ]]; then log "WOULD REPEAT the required $rs WORKLOAD into scratch if $rss_file holds no successful row of it (R5-01)"; return 0; fi
 if "${P4[@]}" rss-covered --file "$rss_file" --stage "$rs"; then return 0; fi
 log "RE-MEASURE $rs: the stage output is current but $rss_file holds no successful row of the required $rs workload (a kill between publishing and recording, or another workload only?); repeating exactly that workload into scratch"
 "remeasure_$rs"
 "${P4[@]}" rss-covered --file "$rss_file" --stage "$rs" || fail "no successful $rs row of the required workload after the re-measurement"
}

for stage in "$@"; do
 log "START $stage model=$model pilot=$PILOT"
 rm -f "$inputs_file" "$base_rec_file" "$memo_file"; inp=(); base_arg=(); stamp_id=''      # the shared input hashes and the base stamp are computed once PER STAGE; stamps are rechecked per stage
 case $stage in
  ptset) stage_ptset ;;
  pt) stage_pt ;;
  build) stage_build ;;
  verify) stage_verify ;;
  f32) stage_f32 ;;
  quality) stage_quality ;;
  equiv) stage_equiv ;;
  timing) stage_timing ;;
  bench) stage_bench ;;
  order) stage_order ;;
  aggregate) refuse_pilot; require_rss_gate; run_rss aggregate "$model" "$PY" -I scripts/phase4_aggregate.py "$model" ;;
  # signif / plots validate each model's completion manifest THEMSELVES (phase4_common.check_complete, once per model): no shell check
  # in front of it (that hashed every bound input twice). Both models: the Holm families pool them.
  signif) refuse_pilot; if [[ $DRY_RUN == 1 ]]; then log "WOULD REQUIRE the completion manifest of deepimpact and splade (checked by the script)"; fi; run "$PY" -I scripts/phase4_signif.py ;;
  plots) refuse_pilot; if [[ $DRY_RUN == 1 ]]; then log "WOULD REQUIRE the completion manifest of deepimpact and splade (checked by the script)"; fi; run "$PY" -I scripts/plot_phase4.py ;;
  cleanup) stage_cleanup ;;
  cost) fail 'the cost stage was removed: the aggregator computes Cost(q) from the df tables directly' ;;
  *) log "FAILED unknown stage $stage"; exit 2 ;;
 esac
 ensure_measured "$stage"
 rm -f "$inputs_file" "$base_rec_file" "$memo_file"; inp=(); base_arg=(); stamp_id=''
 log "DONE $stage"
done
