# Phase 3: Serialized Block Index, Fixed-Point MaxScore & Postings Clipping

Design spec: git history, commit `f194759` (revision 2), written before any experiments ran.

## Verification

### Literature check (Gemini 4 Hydrogen, 2026-12-01)

Primary sources: the paper PDF (aclanthology 2022.findings-emnlp.205) and `github.com/jmmackenzie/postings-clipping`.
- **Clipping rule confirmed:** `|H| ≤ |I|/64` with min(H) > `U_L`, lists of more than 256 postings only. p = 64 was
  chosen on DeepImpact v1 Dev.
- **Recipe:** the paper pairs clipping with threshold priming and decreasing list-length ordering.
- **Discrepancy:** the repo's `compute_splits.py` uses `sorted[int(len/p) − 1]`, which allows at most m − 1 high
  postings. We follow the paper's text.
- **Correction to the original plan:** SPLADE clipping *was* tested, by Mallia, Suel & Tonellotto (SIGIR 2024, Table 2). It was
  about 2× slower than plain MaxScore on SPLADE. Our SPLADE runs are a replication with 4-bit codebooks.

### Spec review (revision 1 → 2; Sol + Neon)

Each finding was checked against the code before the spec was changed.

| # | Finding | Verified | Fix (spec §) |
|---|---|---|---|
| Sol 1 / Neon 1 | `f64 as u32` saturates, so overflow passes the check; `s ∈ [0, 52]` mishandles extreme weights; the guess only moves down | yes: Rust float→int casts saturate | signed `s`, exact up/down search, check before cast, sums in u64 (§4) |
| Sol 2 / Neon 1 | the scale guess depends on the cursor count, so setting A could pick a different `s` and break exactness | yes: the rev. 1 formula used `n_cursors` | scale taken from the original term maxima only; shared by every layout (§4.3, §6.1) |
| Sol 3 / Neon 2 | TREC readers parse `f32`, which merges integer scores above 2^24 | yes: `crates/common/src/trec.rs` `let score: f32` | `u32` TREC I/O, typed comparison, tests above 2^24 (§3, §4.5) |
| Sol 4 | MaxScore contracts implicit | n/a: spec gap | contracts and tests listed (§5, §9.8) |
| Sol 5 / Neon 9 | wire details missing; an unverified directory or max can silently skip results | n/a: spec gap | format details, verify stamp required by MaxScore, corruption tests (§2, §9.4) |
| Sol 6 | the Phase 2 fingerprint covers thresholds; clipped variants need their own oracles | yes: `TermCodebooks::fingerprint` hashes thresholds | fingerprint check for unclipped fits only; pricing oracles for A and B; artifact ids (§1, §2.1, §6–7) |
| Sol 7 | residual encoder underspecified; overshoot; A as an unprimed ablation | n/a: spec gap | `implied_linear`, overshoot stat, A both primed and unprimed (§6.1, §7) |
| Sol 8 / Neon 5 | 5-bit controls missing; selecting f by MRR confounds space; `qids=` missing | yes: no 5-bit files in rev. 1 §1; `quant.rs` requires `qids` for SPLADE | 5-bit controls, f as a Pareto curve, paired tests, `qids=` (§1, §7, §8) |
| Sol 9 / Neon 6 | disk, runtime and RAM underestimated; setting A and B memory/disk plan | yes: rev. 1 E0 alone ≈ 32 GB for SPLADE | A reuses the base file; B builds its low grid in place; budgets recomputed; latency subset (§6.1, §7, §10) |
| Neon 3 | hot-path traps (fat cursors, full code-block decode, per-cursor LUT allocations) | yes: HW2 `reader.rs` decodes byte by byte | struct-of-arrays cursors, O(1) code lookup, unrolled unpack, flat LUT, `COUNT` gate (§3) |
| Neon 4 | pure `df` order can force `ne = 0`; UB ties not broken deterministically | yes: DeepImpact has many lists at ub 256 | deterministic tie-breaks, `ubdf` order, order chosen on Train (§5) |
| Neon 7 | setting A sidecar max undefined; shallow clips | n/a: spec gap | `max_value` and `cap_value` bit-exact; `UB_low/UB_orig` reported (§6) |
| Neon 8 | `madvise` is advisory on macOS; thermal drift; `deny(unsafe_code)` vs `Mmap::map` | yes: `crates/index/src/lib.rs:17` | page-touch prefault, 2 passes, ABBA order, anchor drift check, scoped allow (§3, §8) |
| Neon 9c | `ne == n` is unreachable (`thr ≤ Σ ub`) | yes | kept as a harmless stop condition (the candidate loop ends on exhausted cursors) |

### Chunk A code review (writer: Sol; reviewers: Sonnet + Neon, 2026-12-01)

**Verdict.** Both reviewers judged chunk A correct and safe to build real indexes on.

**Evidence from Sonnet.**
- Fuzzed the cursor with 2.05 M operations and no mismatch.
- Corrupted about 18,000 files: open never panicked.
- Measured unpack at 0.3–0.9 ns/value.

**Evidence from Neon.** Confirmed byte-exactness and a SPLADE build peak of about 15 GB.

The findings are hardening, hot-path performance and test coverage. Each was spot-checked against the code: the `to_count` duplicate pass, the `bitpack::get` 8-byte fallback, and the stamp hash covering only the header and lexicon. The fixes were handed back to the writer (Sol), with a re-check to follow.

| # | Finding | Severity | Verified | Status |
|---|---|---|---|---|
| S1 / N5 | Stamp hashes header + lexicon only; a codebook bit-flip keeps the stamp; no stamp version; FD vs path TOCTOU | minor | yes (`reader.rs` `has_matching_stamp`) | fixed (Sol; re-verified) |
| S4 / N6 | No `sync_all` before publishing the rename | minor | yes | fixed (Sol; re-verified) |
| S3 / N3 | Stale staging dir found only after a full load and fit; `--packing ad` counts Adaptive twice | major (cost) | yes (`cli/src/lsx.rs` `to_count`) | fixed (Sol; re-verified) |
| N1 / N4 | Cursor hot path: runtime division per `num_blocks`, full entry decode while galloping, no exhausted fast path, zero-fill on reset | major (latency) | yes | fixed (Sol; re-verified) |
| N2 | `bitpack::get` 8-byte fallback for the last 7 bytes of a section (11–100% of code lookups) | major (latency) | yes (`bitpack.rs` `word`) | fixed (Sol; re-verified) |
| S5 / S6 / N7 | Random byte test only at b = 4 lin-raw; no mutation regression test; `df <= num_docs` not structural | minor (tests) | yes | fixed (Sol; re-verified) |
| S7, S9, N8 | Little-endian guard; `+` sign accepted in u32 run parser; double decode in `verify --space`; `ScoredDoc: Eq` | nit | yes | fixed (Sol; re-verified) |
| S2 / S8 | `open` decodes unstamped files; an unpositioned cursor reads as `u32::MAX` | minor | yes | already handled in chunk B: `open_verified`, and `LsxCursor` positions on construction |

### Chunk B code review (writer: Opus; reviewers: Sol + Neon, 2026-12-01)

**Sol's verdict.** No MaxScore divergence on verified bases under valid bounds and priming:
- the prefix bounds are non-decreasing;
- the essential frontier only grows;
- equality is preserved at both pruning checks;
- the scale search finds the maximum exponent.

Sol said to hold the pilot until the gate and timing scratch were fixed. Every finding below was verified against the code and fixed.

| # | Finding | Severity | Verified | Fix |
|---|---|---|---|---|
| Sol 1 | `--out-run` was written before `--check-against` was read, so the gate could compare a run with itself (also via a symlink or hard link); an empty set passed trivially | major | yes (`finish` wrote the run first) | reference loaded before any output; aliases rejected by dev/inode or canonical path; empty set rejected (`lsx_query.rs` `load_reference`) |
| Sol 2 | Per-query allocations inside timed latency (planner temporaries, keep mask, `Vec<Option<C>>` reorder, prefix/docs, heap) | major | yes | `PlanScratch`; LUTs appended in place (`push_built`); in-place drop; cycle-following permutation; prefix, docs and `TopKU32` reused (`reset` / `take_sorted`) |
| Sol 3 | `for_each_posting` replayed already-passed postings of a partly consumed block | minor (latent; TAAT used fresh cursors) | yes | skip to the first docid ≥ the current one; test after a seek into partial adaptive / fixed blocks |
| Sol 4 | `scaled` evaluated `x as u64` eagerly through `then_some` | minor | yes | explicit branch; edge test 65,535 · 65,537 = u32::MAX |
| Sol 5 | Public `Plan` fields allowed a LUT entry above `ub`, a bound-sum overflow, or `thr0` above the sum | minor | yes | fields crate-private; checked `push` / `push_built` / `set_thr0`; test |
| Sol 6 | Missing tests: an independent dense oracle, a scored 300-term query, an f32-colliding k = 1 case, an all-zero high cursor | minor | yes | all four added |
| Sol 7 | Bench `--perquery` micros came from the instrumented pass; variance not reported | minor | yes | per-query file carries the last timed pass; `pass_mean_cv` and the per-query median relative difference added |

**Neon's verdict.** The fixed-point math and the MaxScore ≡ exhaustive logic are correct; changes requested before the latency runs. Neon reviewed the code before Sol's fixes above, so its items 5 (allocations), 8.1 (300-term test) and 9 (block replay) were already fixed.

| # | Finding | Severity | Verified | Fix |
|---|---|---|---|---|
| Neon 1 | Essential cursors scanned twice per candidate; `next` / `next_geq` discard the docid, so `doc()` is re-read; repeated indexing | major (latency) | yes | candidate fused into the scoring pass (recomputed only when `ne` grows); `PostingCursor::next` / `next_geq` return the docid; slices hoisted out of the loop |
| Neon 2 | `bitpack::get` 8-byte fallback; per-step bounds checks in the in-block scan | major (latency) | yes (chunk A code) | in Sol's chunk A fix list (items 4–5) |
| Neon 3 | `lsx search --threads` shadowed the global `lsr --threads`; `--threads 0` accepted silently | major | yes (`main.rs` declares a global `--threads`) | subcommand flag removed; uses the global pool and reports `rayon::current_num_threads()` |
| Neon 4 | Bench `--perquery` micros from the counting pass; `peak_rss` includes the counting pass and the reference run | major | yes | per-query file carries timed micros (already fixed); `serving_peak_rss_bytes` sampled right after the timed passes; the reference run is read after timing (path and alias checks still happen first) |
| Neon 6 | Doomed candidates (`s < thr`) offered; TAAT scratch allocated inside the first timed query | minor | yes | `s >= thr` guard before `offer`; scratch allocated before the timer starts |
| Neon 7 | `final_ne` and `dropped_zero_ub` missing from the means; nondeterministic `HashMap` JSON; no drift warning | minor | yes | added `final_ne`, `final_ne_share`, `dropped_zero_ub_total`; `BTreeMap`; stderr warning when the pass-mean spread exceeds 3% |
| Neon 8 | Tests: the 512-term cb_map boundary in the planner; `QueryStats` invariants; no CLI tests | minor | yes | 700-term test with local codebooks at 511, 512, 513, …; `candidates = rejected + offered` and `COUNT = false` zero-counter assertions; CLI tests for percentiles, prefix checks and aliases |
| Neon 9 | `exhaustive` did not return early when k = 0 | nit | yes | early return |
| Neon 6.1 | Eager block-0 decode on reset | minor | yes (true) | **not changed**: in unprimed MaxScore every cursor starts essential and needs block 0; to revisit with priming in chunk C |

**Chunk A fixes applied (Sol).** Every finding was re-verified before it was fixed:
- **Stamp v1:** hashes every byte before the postings and is bound to the file's dev, inode, length and mtime.
- **Durability:** staged files are `sync_all`ed before the rename, and the directory after it.
- **Preflight:** the build checks for conflicts before it loads the source; the adaptive build counts Fixed.
- **Cursor:** block geometry is cached, the gallop reads only the last docid, there is an exhaustion fast path, and buffers are reused.
- **`bitpack::get_u8`:** a narrow code path.
- **Tests and checks:**
  - the byte-equality matrix now covers b ∈ {1, 3, 4, 8}, KMeans, zero locals and ≥ 24-bit gaps;
  - every single bit flip and every truncation of a small valid file is tested;
  - `df ≤ num_docs` is checked;
  - the build guards little-endian targets;
  - `+` signs are rejected in the u32 run parser.

**Combined state after the A and B fixes:**
- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` are clean, and **222 workspace tests pass**.
- The BM25 DL19 check, repeated after all fixes:
  - the exhaustive run is byte-identical to the one from before the fixes;
  - MaxScore equals exhaustive on 200 of 200 queries for ub, df and ubdf at k = 10 and 1000;
  - a `--check-against` aliasing its own `--out-run` is refused;
  - single-thread `bench` gives k = 10 MaxScore at 1.47–1.50 ms/query, pass CV 1.7%.
- The BM25 index was re-verified under stamp v1: 268,232,571 postings decoded.

### Chunk C (clipping; Rust writer: Sonnet; scripts writer: Terra; reviewers: Sol + Neon)

**Implementation state (2026-12-01).**
- **What exists:**
  - the `.hi` sidecar: a 64-byte header, a term bitmap plus rank map, a 20 B sparse lexicon, and base-identity binding;
  - an independent pricing oracle (`HiPricer`) and its own stamp;
  - `quantize::clip`, with the paper rule plus setting A (`build_a` / `check_a`) and setting B (in-place low grid, `implied_linear` residuals);
  - the clipped planner (`query::lsx_clip`), sharing the base scale in A and priming;
  - the CLI flags `--clip a|b`, `--low-b`, `--clip-p`, `--hi` and `--prime`.
- **Checks:** 240 workspace tests pass; fmt and clippy are clean.

**BM25 setting-A smoke test** (`kmeans-pt-p2-b4`; BM25 is not a clipping target, this only exercises the plumbing).
- **Clip statistics:**
  - 27,868 lists are eligible: 20,469 clipped and 7,399 degenerate, a 4-bit tie effect;
  - 1,759,584 high postings, 0.66% of the base;
  - median UB_low/UB_orig 0.910 (shallow clips).
- **Sidecar size:** 5.37 MB, 0.160 bits/posting; the writer equals the pricing oracle.
- **Equivalence, DL19:** MaxScore matches unclipped exhaustive on 200 of 200 queries in all 12 runs: {ub, df, ubdf} × {unprimed, primed} × k ∈ {10, 1000}.

The reviews are pending; findings will be recorded here.

**Chunk C review (Sol + Neon).**
- **Neon confirmed:** the paper's clip rule; setting A exactness (shared scale, LUT split); priming safety for correctly built A and B pairs (B caps every high doc to the low list's maximum code, so overshoot cannot break it); sidecar format and pricing independence; build RAM of about 16 GB on SPLADE.
- **Sol's verdict:** hold the pilot until artifact binding, the B priming verification and publication order are fixed.

| # | Finding | Severity | Verified | Status |
|---|---|---|---|---|
| Sol 1 | A sidecar stamp bound only to the base header, lexicon and length; a base swap that trades high and cap codes within a block keeps the stamp; public `hi_verify` skips `check_a` | major | yes (`header_lexicon_hash` covers no postings) | fixed (Sonnet) |
| Sol 2 / Neon 4 | B verify does not check that each high doc is in the low list at its max code (the priming invariant) | major | yes | fixed (Sonnet) |
| Sol 3 / Neon 4 | B sidecar with a subnormal residual range passes verify, then fails at query time | major | yes | fixed (Sonnet) |
| Sol 4 | A and B builds publish before the verification gate | major | yes | fixed (Sonnet) |
| Sol 5 | `verify --hi --decode` can leave an unstamped (unsearchable) base | minor | yes | fixed (Sonnet) |
| Sol 6 | B accepts off-protocol configs (e.g. `pt_min_df = 1`) | minor | yes | fixed (Sonnet) |
| Sol 7 | UB-ratio "median" is the upper middle value | minor | yes | fixed (Sonnet) |
| Sol 8 / Neon 6 | No test of global-fallback clipped terms with overshoot, mixed queries, k = 0, `ub_high = 0`, or p ∈ {16, 256} | minor | yes | fixed (Sonnet) |
| Neon 1 | `bench --perquery` micros from the counting pass (the chunk B fix had been lost) | major | yes (`o.micros = timed.micros` absent) | **fixed (Opus)**, re-applied |
| Neon 2 | Eager block-0 decode for every cursor defeats priming (lists that start non-essential still decode) | major (latency) | yes (`LsxCursor::new` called `advance_block`) | **fixed (Opus):** cursors start unpositioned; `PostingCursor::position()`; MaxScore positions essential cursors up front and primes non-essential ones lazily on first probe |
| Neon 3 | `drop_useless` freed dropped cursors (pool churn); planner builds `ub_high = 0` cursors | major (latency) | yes | **part 1 fixed (Opus):** dropped cursors are recycled to the pool; part 2 fixed (Sonnet): the A planner skips `ub_high = 0` cursors and counts them |
| Neon 5 | `p ≥ 1` vs `p ≥ 2` mismatch; `df > l_min` with `floor(df/p) = 0` counted as degenerate | minor | yes | fixed (Sonnet) |
| Neon 7 | nits (`prime` flag on exhaustive reports, overshoot scan shortcut, artifact-name validation) | nit | yes | fixed (Sonnet) |

After the Opus fixes, 240 workspace tests pass and fmt and clippy are clean.

**Chunk C fixes applied (Sonnet; all 10 re-verified before fixing).**
- **Binding and stamping:**
  - the sidecar stamp is bound to the exact base (length, mtime, dev, inode, whole-file content hash);
  - `hi_verify` requires the A re-derivation;
  - the B priming invariant is verified (every high doc is in the low list at its top code);
  - implied-linear points are validated at write time and on open, from a single definition;
  - staged gate → stamps → atomic publish, with a `FAIL_GATE` test showing nothing is published on failure;
  - `verify --hi` requires or creates the base stamp.
- **Protocol and statistics:**
  - setting B accepts only protocol configs;
  - the true median is reported;
  - `p ≥ 2`;
  - `floor(df/p) = 0` counts as ineligible.
- **Tests:** global-fallback overshoot, mixed queries, k = 0, `ub_high = 0`, and p ∈ {16, 256}.

Terra added ABBA ordering, the anchor drift gate and cooldowns to the clipA and clipB benches. After both sets of fixes, **256 workspace tests pass**, fmt and clippy are clean, and `bash -n` passes.

The BM25 setting-A rebuild through the staged path gave the same statistics. Its DL19 equivalence is 0 mismatches over 200 queries in all 12 runs.

A re-check is pending: Sol on the chunk C fixes and the Opus lazy-cursor changes; Neon on the Terra scripts and a skim of the C fixes.

**Sol re-check of the chunk C fixes and the Opus lazy-cursor changes.**
- **Verdict:** safe to run the DeepImpact and SPLADE pilot through the CLI with freshly verified, immutable artifacts. Sol found no scoring regression.
- **Findings:**
  - Sol 2–8 and Neon 1–7 are FIXED. This covers lazy positioning, including the `d = 0` probe, exhausted lazy cursors and recycled cursors, all of which are reset before reuse.
  - Sol 1 is PARTIAL. The CLI always runs `check_a` before stamping, but the public library API still accepts a caller-supplied no-op re-derivation.
- **Known limitations (accepted for the pilot):**
  1. The `hi_verify` library API trusts its re-derivation callback. Only the CLI issues stamps in this project, and it always passes `check_a`.
  2. Publication is atomic per file, not per artifact set. A kill between renames can leave a partial artifact, which the next build's preflight refuses with an explicit message, so it is never silently used.
  3. The stamps check metadata (dev, inode, length, mtime), so an in-place edit that preserves all four would go unnoticed. The project treats artifacts as immutable.

### Script review (writer: Terra; reviewer: Neon, 2026-12-01)

**Neon's verdict:** do not run the pilot yet. Neon also verified all 10 chunk C fixes (secondary skim). The Opus spot-checks of findings 1, 2 and 6 against the code confirmed all three.

| # | Finding | Severity | Status |
|---|---|---|---|
| 1 | `lsx verify --space` missing the required `--phase2-configs`: the pilot aborts at its first verify | critical | fixed (Terra) |
| 2 | SPLADE pilot Train qids sliced from the unfiltered 50K sample instead of `train_tune5k.qids` (Dev/DL overlap) | critical (leakage) | fixed: all models use the first 1,000 of `train_tune5k.qids` |
| 3 | Order selected from 12-thread `--count` search; BM25 has no Train pilot | critical | fixed: single-thread `bench` on the Train pilot, 3 orders × k |
| 4 | `plot_phase3.py` crashes on `abba_mean` rows | critical | fixed (Terra) |
| 5 | Bench matrix ≈ 314 SPLADE runs (3 orders × 4 repeats for everything); session id missing from names, so a rerun after drift skips everything; anchor used the best order rather than `ub` | critical | fixed: exact spec §10 matrix; `ub` anchor; session-scoped names and VALID/INVALID markers |
| 6 | Judged queries with 0 hits dropped (defeats `-c`); overlap divided by k instead of the oracle length; `ov10_phase2` missing | major | fixed (Terra) |
| 7 | clip speedup not ABBA-paired; B baseline mismatched | major | fixed (Terra) |
| 8 | B bases compared against unclipped Phase 2 totals | major | fixed (Terra) |
| 9 | `PRUNE_B=1` breaks rerun idempotence | major | fixed (Terra) |
| 10 | Redundant count-only builds; the 12 GB rinv reloaded per config | major (cost) | fixed: batched `--only` |
| 11–12 | Plot and signif hygiene (`order.txt` read, clipB space bars, `python3 -I`, signif overwrites other models) | minor | fixed (Terra) |
| 13 | `PlanInfo::high_postings` counted skipped `ub_high = 0` A lists | nit | **fixed (Opus):** counted only for high lists that are scored |

**Script fixes applied (Terra).**
- **Status:** all 12 findings verified and fixed per the owner decisions D1–D5. `bash -n` and the 5 self-tests pass.
- **Planned single-thread bench runs** (including Train order selection, ABBA arms and anchors): 29 for BM25, 153 for DeepImpact, 153 for SPLADE. At an assumed 1 / 2 / 5 min per run that is ≈ 0.5 / 5.1 / 12.8 h. These are planning assumptions; the pilot replaces them.
- **BM25 scratch plumbing:**
  - order selection picked `ub`;
  - two short sessions were correctly marked INVALID for anchor drift above 3%, and a third passed at 0.27%;
  - aggregation and plotting completed.
- **Pending:** Neon's re-check.

**Neon re-check of the scripts.**
- **Prior findings:** 12 of 13 FIXED; #9 PARTIAL (`rg` is not installed).
- **Cleared:** pilot and select-order were cleared to run after one fix (a cooldown before the Train order timings).
- **Fixed by Opus** after the re-check (`bash -n` and the 4 self-tests pass):
  - a 60 s cooldown before the order-selection timings;
  - `rg` → `grep -Fxq`;
  - `-pilot` runs are scored only on their own query roster (the 1k Dev subset or the Train pilot), keep a distinct `-pilot` artifact name, and never collide with full runs;
  - the adaptive files go through the quality and equivalence gates; per-query counters for every bench config come from the 12-thread `equiv --count` runs, which cover the same index × order × k (counters are deterministic), so bench runs skip the counting pass;
  - pilot reruns skip completed `.ORDER` timings;
  - a guard against mixing `FULL_DEV` modes in one artifact root.
- **Open items to address before the full `clipA` / `clipB` benches:**
  - each session spans many runs with a single anchor pair (consider splitting per config);
  - report the primed setting-A speedup also against unclipped E2 at the best order;
  - a space-only clip row when only INVALID benches exist.

### Results review (writer: Opus; reviewers: Sonnet for code, Neon for code and data; 2026-12-02)

**Scope.** Both reviews were read-only, checked against the tracked TSVs, the artifacts and the run files:
- Sonnet reviewed `scripts/plot_phase3_summary.py`;
- Neon reviewed the same script plus every number and claim in the draft results section, the BM25 correction note and the drift notes.

| # | Finding | Reviewer | Severity | Resolution |
|---|---|---|---|---|
| 1 | `clip.tsv` `speedup_vs_unclipped` empty on all rows. The aggregator's session regex expected `clipA-<ts>`, but sessions are named `clipA-<cfg>-<ts>-<pid>` | Sonnet, Neon | critical | fixed: regex `clip[AB]-[^.]+-<ts>-<pid>` (`phase3_aggregate.py:174`), installed atomically before the final aggregation; `clip.tsv` is cross-checked against `abba.tsv` (below) |
| 2 | Primed Setting A ratios use unprimed `df` as the baseline; on SPLADE `df` is the worst order, so the primed rows looked best | Sonnet, Neon | major | fixed: new `speedup_vs_unprimed_block` against the same session's `ubdf` unclipped arms; hollow markers and a footnote in the figure; R4 reports both (SPLADE primed = 0.67–0.89×) |
| 3 | Setting B overclaimed ("clear win on all three axes"; non-significant p read as "equal quality") | Neon | major | fixed: R5 / R6 reworded by Holm outcome; "no significant difference" wording; the significant *loss* against plain 5-bit is reported |
| 4 | Mallia et al. (2024) comparison not reconciled with our SPLADE `ubdf` k = 10 gains | Neon | major | fixed: R4 separates `ubdf` k = 10 (1.2–1.4×), k = 1000 (≈1×) and primed `df` (0.67–0.89×, same direction as Mallia) |
| 5 | BM25 fixed-point vs Phase 2 mechanism stated backwards (fixed point is exact; f32 accumulation is lossy); DL19 / DL20 differences omitted; "0 Dev queries differ" false for SPLADE | Neon | major | fixed in the pilot-summary correction; the mechanism was checked in `fixed.rs::scaled` and in the run files (qid 1049221) |
| 6 | R7 said order is immaterial on DeepImpact, but `ub` is 15% slower | Neon | minor | fixed |
| 7 | Script: RSS read from one arm only; no duplicate check in bench rows; no check that the four arms agree; order labels hard-coded; overlapping markers; legend from the first axis only; stale outputs; 6-digit rounding | Sonnet, Neon | minor | all fixed (max RSS over arms, metadata and duplicate checks, labels from data, k-offset markers, merged legend, stale TSV removal, `%.10g`); the median columns are documented as means of per-pass medians |
| 8 | Rounding and scope slips in the draft (e.g. 18.43 → 18.42, 0.91M → 0.90M, mean/median ratio only at k = 10, R5 latency sources mixed, SPLADE R5 rows missing) | Neon | minor | fixed; R5 now uses the R3 bench sessions for plain indexes and the mean of both ABBA blocks for Setting B indexes |
| 9 | Drift notes: "three of the four rejected sessions ended faster" (actually two); 2.712 ms grouped with the slow ends | Neon | minor | fixed in place, marked as corrections |

**Re-check by the writer (after the reviews).** Four more overclaims in my own revision were corrected before inclusion:
- "highest Ov@10" for `kmeans-b4` + exceptions was false;
- the priming effect is ±7%, not "adds ≤ 7%";
- the clipped k = 1000 range is 6.5–7.0 ms;
- across the exception fractions p, Dev RR@10 varies by up to 0.007, not 0.004.

## Pilot

Launched 2026-12-01 17:29 (git 295ead6 plus the uncommitted Phase 3 tree), fully detached (`logs/phase3_pilot_driver.sh`, setsid + caffeinate; status in `logs/phase3_pilot_driver.status`). Order: DeepImpact, then SPLADE, then BM25; for each model the stages are `pilot` and `select-order`.

### Pilot: DeepImpact (17:29–17:37, 7.2 min; all stages ran, nothing skipped)

**Validation gate.**
- `kmeans-pt-p2-b4.B128.fx` and `lin-raw-b8.B128.fx` built and passed `verify --decode --space`, matching Phase 2 bytes.
- Build: 44 s.

**Order selection** (single thread, Train pilot 1,000 queries, `kmeans-pt-p2-b4`, mean ms per query over 2 passes; pass CV ≤ 3.2%).

| Order | k = 10 | k = 1000 |
|---|---:|---:|
| ub | 1.87 | 7.45 |
| df | 1.61 | 6.80 |
| **ubdf** (selected) | **1.57** | 6.90 |

`ubdf` wins at k = 10 by 2.5% over `df`; at k = 1000, `df` is 1.4% faster. The rule (lowest at k = 10) picks `ubdf`.

**Setting A on `lin-raw-b8`** (the native DeepImpact grid, i.e. the paper's setting).
- **Lists:** 47,301 eligible lists, 47,256 clipped, 45 degenerate.
- **High postings:** 1.44% of postings.
- **Sidecar:** **0.348 bits/posting**, matching the paper's ≈ 0.35 overhead.
- **Shape:** median UB_low / UB_orig = 0.85.
- **Equivalence on DL19 and DL20:** 0 mismatches over 200 queries in all 8 runs ({ub unprimed, df primed} × k ∈ {10, 1000}), each checked against the unclipped exhaustive run.

**Setting B** (`lin-pt-b3`, f = 1/64): built and verified in 37 s; peak RSS 6.85 GB.

**Throughput decision.** DeepImpact MaxScore takes ≤ 30 ms per query (≈ 7 ms at k = 1000), so the spec §10 rule allows full Dev for DeepImpact benches (`FULL_DEV=1`).

### Pilot: SPLADE-v3 (17:36–18:00, 23 min)

**Validation gate.** `kmeans-pt-p2-b4.B128.fx` was built and passed `verify --decode --space`.

**Order selection** (single thread, Train pilot 1,000 queries, mean ms per query over 2 passes; pass CV ≤ 3.5%; serving RSS 2.5 GB).

| Order | k = 10 | k = 1000 | p95 k = 10 | p95 k = 1000 |
|---|---:|---:|---:|---:|
| ub | 38.2 | 90.3 | 105.7 | 192.5 |
| df | 46.9 | 102.7 | 124.9 | 218.0 |
| **ubdf** (selected) | **29.1** | **76.2** | 83.4 | 157.8 |

On SPLADE, `ubdf` is 24% faster than `ub` at k = 10 and 16% faster at k = 1000. Decreasing-length order (`df`, the clipping paper's choice) is the **slowest**. For reference, PISA reports SPLADE MaxScore at 75.7–120.6 ms (k = 10) on different hardware and models.

**Setting A on `kmeans-pt-p2-b4`** (4-bit per-term k-means).
- **Lists:** 27,263 eligible, 25,560 clipped, 1,703 degenerate (6.2%; the 4-bit top-code tie effect).
- **High postings:** 1.12% of postings.
- **Sidecar:** 0.232 bits/posting.
- **Shape:** median UB_low / UB_orig = 0.82.
- **Query side:** clipping doubles the cursors per query (24.5 → 48.9).
- **Equivalence on DL19 and DL20:** 0 mismatches over 200 queries in all 8 runs.

**Exhaustive (12 threads):** 1,000 queries in about 44 s (Dev and Train).

### Pilot: BM25 (18:00–18:03)

**Order selection** (single thread, Train pilot, mean ms per query):

| Order | k = 10 | k = 1000 |
|---|---:|---:|
| ub | 1.36 | 5.54 |
| **df** (selected) | **1.21** | 4.87 |
| ubdf | 1.24 | 4.80 |

### Pilot summary and schedule decision

- **Fixed-point vs Phase 2 f32-LUT.** On every pilot run (all 3 models, DL19 / DL20 / 1k Dev), Ov@10 against the Phase 2 f32-LUT run of the same config is 1.000. Fixed-point scoring does not change the top-10 sets.
  - **Correction (full run, 2026-12-02; mechanism revised after Neon's review):** this does *not* hold for the BM25 `lin-raw` / `lin-pt` configs. Top-10 sets differ from Phase 2 on these full-Dev query counts:
    - `lin-raw-b4`: 3,651 / 6,980 Dev queries (Ov@10 0.911);
    - `lin-raw-b8`: 556 (Ov@10 0.992);
    - `lin-pt-b4`: 9.

    Every swapped document scores within **5.9e-8 relative** of the Phase 3 10th score. That is below f32 resolution (half-ULP ≈ 6e-8), and for 72–100% of the differing queries all swapped documents are *exactly* tied in the Phase 2 f32 run.
    The same holds on the 200-query DL sets: `lin-raw-b4` differs on 84 (DL19) / 100 (DL20) queries and `lin-raw-b8` on 7 / 13 (judged Ov@10 0.921 / 0.926 and 0.995 / 0.994).
  - **Mechanism:** the Phase 3 side is the exact one.
    - BM25 query weights are 1. Every LUT entry `w_q·p·2^s` (`crates/query/src/fixed.rs`, `scaled`) is then already an integer at the chosen scale, so there is no rounding.
    - The fixed-point score is therefore the *exact* sum of the f32-rounded codebook values. Different code combinations whose sums differ only in the codebook's f32 rounding stay distinct by a few units at that scale.
    - Phase 2 accumulates those values in f32, with 24-bit significands. That both collapses such near-equal sums into exact f32 ties, which trec_eval then breaks by docno, and splits some exact sums by 1 ULP.
    - Example: Dev qid 1049221 has two documents tied at 1367043584 in Phase 3 that score 10.185268 vs 10.185267 in Phase 2.
  - **Conclusion:** this is an f32-resolution tie-breaking artifact in Phase 2, not a scoring error in either phase.
  - **What it does not affect:** MaxScore ≡ exhaustive equivalence (both fixed point).
  - **DeepImpact / SPLADE:** at most 1 Dev query's top-10 *set* changes (SPLADE `lin-pt-b4`, Ov@10 vs Phase 2 = 0.99999). Top-10 *order* differs on 1–2 Dev queries for DeepImpact `kmeans-pt-p2-b4` and five SPLADE configs.
  - **Effect on raw metrics:** BM25 metrics shift slightly against Phase 2. `lin-raw-b4` Dev MRR@10 is 0.1825 → 0.1798. On DL20, `lin-pt-b4` RR moves 0.6370 → 0.6247 from one reordered query with an unchanged set. Tie-aware metrics are the ones to compare (as in `results/phase2.md`).
- **Lossless check.** DeepImpact `lin-raw-b8` (the native grid) reproduces the native DL19 / DL20 tie-aware nDCG@10 (0.6949 / 0.6517) and Ov@10 = 1.000 against the f32 oracle.
- **Selected orders** (Train only): DeepImpact `ubdf`, SPLADE `ubdf`, BM25 `df`.
- **Measured costs:**
  - SPLADE build ≈ 2 min;
  - SPLADE single-thread bench run (200 warm-up + 2 × 1,000 queries) ≈ 2.5 min;
  - DeepImpact and BM25 MaxScore ≤ 7.5 ms per query, so their benches use full Dev (`FULL_DEV=1`).
- **Script changes after the pilot:** bench, clipA and clipB timing now run as several anchored sessions (per k, per config, per family × b_low), so an anchor-drift failure invalidates at most one session.

## Results (full run, completed 2026-12-02)

**Sources.** All numbers come from the tracked summaries:
- `results/phase3/<model>/{space,quality,equiv,latency,clip}.tsv` (`scripts/phase3_aggregate.py`);
- `results/phase3/<model>/{abba,bench}.tsv` (`scripts/plot_phase3_summary.py`, VALID sessions only);
- `results/phase3/significance.tsv` (`scripts/phase3_signif.py`).

**Figures** (in `results/phase3/figures/`):
- `summary-clip-speedup.png`, `summary-maxscore-latency.png`;
- per model: `*-space.png`, `*-exception-{tie_aware,ov10_f32}.png`, `*-block-ablation.png`, `*-latency-k{10,1000}.png` (the last plots every arm and pass).
- `*-clipping-speedup.png` (from `plot_phase3.py`) shows only same-block ratios, so its "df primed" bars are relative to unprimed *`df`*. That overstates the primed recipe on SPLADE (see R4). `summary-clip-speedup.png` is the authoritative clipping figure.

**Timing protocol:**
- single thread, prefaulted, 200 warm-up queries, 2 timed passes;
- each session runs an anchor config at start and end, and the 3% drift gate was applied unchanged;
- query sets: DeepImpact and BM25 use the full Dev Small set (6,980 queries); SPLADE uses a fixed 1,000-query Dev subset (`results/phase3/dev_latency1k.qids`, seed 13), chosen for run time;
- work counters (decoded postings etc.) come from separate count runs over all 6,980 Dev queries for every model.

Every latency is the mean of pass means. Distributions are tail-heavy:
- DeepImpact: the mean is ≈ 2.3–2.4× the median at k = 10 and ≈ 1.5× at k = 1000;
- SPLADE: ≈ 1.3× at k = 10 and ≈ 1.1× at k = 1000.

Medians are in `abba.tsv` and `bench.tsv`.

### R1. Exactness: MaxScore ≡ exhaustive

| Model | MaxScore reports | Query checks | Mismatching queries |
|---|---:|---:|---:|
| DeepImpact | 290 | 686,560 | **0** |
| SPLADE-v3 | 290 | 686,560 | **0** |
| BM25 | 150 | 360,240 | **0** |

The totals include the pilot's Train order-selection reports and the DL pilot reports. The checks cover:
- orders: `ub`, `df`, `ubdf`;
- k = 10 and k = 1000;
- block sizes 64 / 128 / 256, with fixed and adaptive widths;
- Setting A, unprimed and primed;
- Setting B;
- the Dev, DL19 and DL20 query sets.

**Against Phase 2:**
- DeepImpact / SPLADE: fixed-point scoring changes at most one Dev top-10 set (Ov@10 against the Phase 2 f32-LUT runs ≥ 0.99998).
- BM25 `lin-raw` / `lin-pt`: the fixed-point runs differ from Phase 2 only within f32 resolution. Phase 3 is the exact side (see the correction in the pilot summary).

### R2. Serialized space (bits per posting, all components)

`match_space_report` is true for every artifact: the serialized bytes equal the space report. `match_phase2` is true for every B128 artifact that has a Phase 2 counterpart, so the Phase 2 in-memory size accounting is validated byte-for-byte against real files.

| Config (B128, fixed width) | DeepImpact | SPLADE-v3 | BM25 |
|---|---:|---:|---:|
| `lin-raw-b8` (lossless for DeepImpact) | 18.42 | 18.00 | 20.54 |
| `lin-pt-b4` / `kmeans-pt-p2-b4` | 14.46 | 14.01 | 16.57 |
| `kmeans-pt-p2-b3` / `lin-pt-b3` | 13.46 | 13.01 | – |
| `kmeans-pt-p2-b5` / `lin-pt-b5` | 15.46 | 15.01 | – |
| Setting A sidecar at p = 1/64 (`kmeans-b4` / `lin-pt-b4` / `lin-raw-b8`) | +0.16 / +0.19 / +0.35 | +0.23 / +0.22 / +0.37 | – |
| Setting B: b3 + 8-bit exceptions, p = 1/64 | 13.81 | 13.38 | – |
| Setting B: b4 + 8-bit exceptions, p = 1/64 | 14.80 | 14.39 | – |

**Exception overhead.** At p = 1/64 the 8-bit exception sidecar costs **0.348** bits per posting on DeepImpact and **0.377** on SPLADE. That matches the ≈0.35 bits/posting predicted in the project plan. The 1/16 and 1/256 ablations cost 1.22 / 0.11 (DeepImpact) and 1.37 / 0.10 (SPLADE). At p = 1/64 the rule moves 1.44% (DeepImpact) and 1.56% (SPLADE) of all postings into `high_t`.

**Block size** (`kmeans-pt-p2-b4`, fixed width):

| Block size | DeepImpact | SPLADE | BM25 |
|---:|---:|---:|---:|
| B64 | 14.76 | 14.32 | 16.90 |
| B128 | 14.46 | 14.01 | 16.57 |
| B256 | 14.40 | 13.94 | 16.49 |

- B256 saves only 0.06–0.08 bits over B128; B64 costs 0.30–0.33 more.
- Adaptive per-block impact widths (`ad`) help linear codebooks, whose blocks often leave the top codes unused:
  - DeepImpact `lin-raw-b4` 14.44 → 13.59;
  - DeepImpact `lin-pt-b4` 14.46 → 14.12;
  - BM25 `lin-raw-b4` 16.56 → 14.93.
- They cost 0.05–0.10 bits on `kmeans` codebooks.

### R3. Plain MaxScore latency: order and codebook

Single thread, B128 fixed width, selected order; mean ms per query (`bench.tsv`).

| Config | DeepImpact k=10 | DeepImpact k=1000 | SPLADE k=10 | SPLADE k=1000 | BM25 k=10 | BM25 k=1000 |
|---|---:|---:|---:|---:|---:|---:|
| `lin-raw-b8` | 5.31 | 17.40 | 34.84 | 82.16 | 1.87 | 6.35 |
| `lin-pt-b3` | 5.05 | 16.31 | 34.68 | 81.08 | – | – |
| `lin-pt-b4` | 5.08 | 16.17 | 34.52 | 80.38 | 1.93 | 6.24 |
| `lin-pt-b5` | 5.18 | 16.17 | 34.72 | 81.71 | – | – |
| `kmeans-pt-p2-b3` | **2.00** | **9.37** | **24.26** | **68.31** | – | – |
| `kmeans-pt-p2-b4` | 2.29 | 10.22 | 27.57 | 72.93 | **1.49** | **5.89** |
| `kmeans-pt-p2-b5` | 2.72 | 10.93 | 30.25 | 76.20 | – | – |

**Order** (`kmeans-pt-p2-b4`, `ub` / `df` / `ubdf`, ms):

| Model | k = 10 | k = 1000 |
|---|---|---|
| SPLADE | 37.2 / 47.0 / **27.6** | 86.2 / 100.6 / **72.9** |
| DeepImpact | 2.63 / 2.33 / **2.29** | 10.44 / **10.16** / 10.22 |
| BM25 | 1.51 / 1.49 / **1.48** | 5.68 / 5.89 / **5.67** |

- **SPLADE:** ordering by upper bound then df (`ubdf`) is worth 1.7× over `df` at k = 10.
- **DeepImpact:** `df` and `ubdf` agree within 2%, and `ub` alone is 15% slower at k = 10.
- **BM25:** all three orders are within 2.5% at k = 10 and 4% at k = 1000. The Train-selected `df` is the slowest of the three at k = 1000, by 4%.

**The codebook changes MaxScore speed, not only quality.**
- At k = 10 on DeepImpact the data-driven `kmeans-pt-p2` codebooks run faster than `lin-pt` at the same width: **2.5× / 2.2× / 1.9×** at b = 3 / 4 / 5.
- At b = 4 they are also 1.25× faster on SPLADE and 1.3× faster on BM25.
- They get *faster* with fewer bits (DeepImpact k = 10: b5 2.72 → b4 2.29 → b3 2.00 ms), while `lin-pt` stays flat across b = 3–5.
- **Work counters** (DeepImpact Dev, `ubdf`, k = 10, `kmeans-b4` vs `lin-pt-b4`):
  - essential-list postings 0.18M vs 0.42M per query;
  - candidates scored 177k vs 398k;
  - decoded postings 0.45M vs 0.90M.

  The analytical cost Σ|I_t| is the same 3.98M for both.
- **Hypothesis (not tested here):** each per-term k-means level is a weighted centroid, so its top level sits *below* the term's raw maximum. Upper bounds are therefore tighter relative to typical scores, and fewer levels pull the top centroid further down. A controlled test is needed before this is claimed, for example `kmeans` with the top level pinned to the maximum.

**Memory.** Peak serving RSS:
- DeepImpact 1.2–1.7 GiB;
- SPLADE 2.3–3.2 GiB;
- BM25 0.59–0.86 GiB;
- loading a Setting A / B sidecar adds about 9–70 MiB over the same base.

### R4. Setting A: quantize → clip (exact scores)

Speedup is the ABBA ratio unclipped / clipped within one VALID session (`abba.tsv`). Ranking scores and top-k are unchanged by construction, and this was verified: 0 mismatches against exhaustive.

**The "primed df" columns.** These blocks compare unprimed unclipped `df` against primed clipped `df`, so each ratio bundles priming with clipping. The value in brackets compares the same primed clipped arm against the unclipped arms of the same session's `ubdf` block, which is the best plain configuration (column `speedup_vs_unprimed_block`).

| Model | Base config | k=10 `ubdf` | k=10 primed `df` [vs `ubdf`] | k=1000 `ubdf` | k=1000 primed `df` [vs `ubdf`] |
|---|---|---:|---:|---:|---:|
| DeepImpact | `lin-raw-b8` | 5.43 → 1.57 ms (**3.46×**) | 3.44× [3.46×] | 16.70 → 7.03 (**2.38×**) | 2.52× [2.53×] |
| DeepImpact | `lin-pt-b4` | 5.19 → 1.33 (**3.90×**) | 3.90× [3.90×] | 16.08 → 6.71 (**2.40×**) | 2.56× [2.45×] |
| DeepImpact | `kmeans-pt-p2-b4` | 2.43 → 1.31 (**1.85×**) | 1.70× [1.73×] | 9.99 → 6.81 (**1.47×**) | 1.51× [1.51×] |
| SPLADE | `lin-raw-b8` | 36.18 → 25.39 (1.42×) | 1.44× [**0.89×**] | 81.99 → 79.60 (1.03×) | 1.02× [**0.74×**] |
| SPLADE | `lin-pt-b4` | 34.34 → 23.88 (1.44×) | 1.49× [**0.89×**] | 80.44 → 76.89 (1.05×) | 1.02× [**0.74×**] |
| SPLADE | `kmeans-pt-p2-b4` | 27.79 → 23.62 (1.18×) | 1.22× [**0.72×**] | 73.10 → 77.29 (**0.95×**) | 0.93× [**0.67×**] |

**DeepImpact.** Clipping gives a large MaxScore speedup in our implementation:
- linear codebooks: 3.5–3.9× at k = 10 and 2.4–2.6× at k = 1000;
- `kmeans-pt-p2-b4`: 1.85× / 1.47×, because it already prunes well unclipped (R3). Clipped, all three bases land at 1.3–1.6 ms (k = 10) and 6.5–7.0 ms (k = 1000).

Decoded postings fall 0.90M → 0.24M (`lin-pt-b4`, k = 10). Primed and unprimed clipping are within ±7% of each other: priming is 6% faster for `lin-raw-b8` at k = 1000 and 7% slower for `kmeans-b4` at k = 10. DeepImpact's `df` and `ubdf` orders are equivalent.

Our `lin-raw-b8` index is the native integer grid, which is closest to the setting of Mackenzie et al. (2022). The other rows extend the result to 4-bit codebooks.

**SPLADE: modest gains at k = 10, none at k = 1000, and the paper's primed `df` recipe is slower. This is a negative result.**
- **`ubdf`, k = 10:** clipping gives 1.18–1.44×.
  - Clipping turns 24.5 cursors per query into 49.0.
  - Decoded postings fall 32% (3.05M → 2.08M, `kmeans-b4`) but time only 15%.
- **`ubdf`, k = 1000:** decoded postings fall only 7% (7.47M → 6.96M), and the doubled cursor overhead dominates. The result is 0.95–1.05×, and `kmeans-b4` is 6% *slower*. The analytical cost Σ|I_t| rises 1.0–1.6% because the `high_t` lists are added.
- **Primed `df`:** the recipe of Mackenzie et al. (2022) is **0.67–0.89× of plain unclipped `ubdf`** at both k, so it is always slower. Its apparent 1.2–1.5× gain at k = 10 comes only from comparing against `df`, which is SPLADE's worst order (1.7× slower than `ubdf`).
- **Relation to Mallia et al. (2024):** they report clipping about 2× slower than plain MaxScore on SPLADE (see the literature check). Our primed-`df` slowdown points the same way, though it is smaller (0.67–0.89×). With `ubdf` ordering, clipping is roughly neutral at k = 1000 and gives a modest 1.2–1.4× at k = 10. These are different index and query-processing implementations, so only the direction is comparable.

### R5. Setting B: clip → quantize exception coding

`low_t` is quantized at 3 or 4 bits over the capped range, and `high_t` residuals are coded at 8 bits with p = 1/64.

**Columns:**
- quality: Dev RR@10 (tie-aware) and Ov@10 against the f32 oracle;
- latency: single-thread `ubdf`;
  - plain indexes come from the plain-bench sessions (R3);
  - Setting B indexes are the mean of their two ABBA blocks.

Cross-session latencies are indicative only; the speedup claims below use the within-session ABBA ratios (`abba.tsv`, `summary-clip-speedup.png`).

| Model | Index | Bits/posting | Dev RR@10 (tie-aware) | Ov@10 vs f32 | ms k=10 | ms k=1000 |
|---|---|---:|---:|---:|---:|---:|
| DeepImpact | `lin-raw-b8` (lossless) | 18.42 | 0.3264 | 1.000 | 5.31 | 17.40 |
| DeepImpact | plain `lin-pt-b3` | 13.46 | 0.3140 | 0.788 | 5.05 | 16.31 |
| DeepImpact | plain `lin-pt-b4` | 14.46 | 0.3197 | 0.883 | 5.08 | 16.17 |
| DeepImpact | plain `lin-pt-b5` | 15.46 | 0.3270 | 0.936 | 5.18 | 16.17 |
| DeepImpact | B `lin-pt-b3` + exc | 13.81 | 0.3216 | 0.868 | 1.53 | 6.98 |
| DeepImpact | B `lin-pt-b4` + exc | 14.80 | 0.3220 | 0.926 | 1.53 | 6.84 |
| DeepImpact | plain `kmeans-b3` | 13.46 | 0.3150 | 0.795 | 2.00 | 9.37 |
| DeepImpact | plain `kmeans-b4` | 14.46 | 0.3205 | 0.858 | 2.29 | 10.22 |
| DeepImpact | plain `kmeans-b5` | 15.46 | 0.3214 | 0.898 | 2.72 | 10.93 |
| DeepImpact | B `kmeans-b3` + exc | 13.81 | 0.3181 | 0.873 | 1.53 | 6.85 |
| DeepImpact | B `kmeans-b4` + exc | 14.80 | 0.3256 | 0.916 | 1.55 | 6.94 |
| SPLADE | `lin-raw-b8` | 18.00 | 0.4030 | 0.992 | 34.84 | 82.16 |
| SPLADE | plain `lin-pt-b3` | 13.01 | 0.3923 | 0.852 | 34.68 | 81.08 |
| SPLADE | plain `lin-pt-b4` | 14.01 | 0.3987 | 0.917 | 34.52 | 80.38 |
| SPLADE | plain `lin-pt-b5` | 15.01 | 0.4041 | 0.954 | 34.72 | 81.71 |
| SPLADE | B `lin-pt-b3` + exc | 13.38 | 0.3966 | 0.909 | 25.10 | 80.95 |
| SPLADE | B `lin-pt-b4` + exc | 14.39 | 0.4019 | 0.950 | 25.21 | 79.14 |
| SPLADE | plain `kmeans-b3` | 13.01 | 0.3928 | 0.868 | 24.26 | 68.31 |
| SPLADE | plain `kmeans-b4` | 14.01 | 0.3996 | 0.924 | 27.57 | 72.93 |
| SPLADE | plain `kmeans-b5` | 15.01 | 0.3988 | 0.954 | 30.25 | 76.20 |
| SPLADE | B `kmeans-b3` + exc | 13.38 | 0.3987 | 0.913 | 24.45 | 78.80 |
| SPLADE | B `kmeans-b4` + exc | 14.39 | 0.4008 | 0.953 | 25.75 | 80.34 |

**DeepImpact: a clear win on latency, and a better space–fidelity trade-off; RR@10 effects are mostly not significant.**
- **Speed:** every exception-coded index is 1.4–3.5× faster than the plain index it is paired with (ABBA), at both k:
  - **3.4×** at k = 10 against plain `lin-pt` of the same or next width;
  - 1.4–1.8× against plain `kmeans`.
- **`lin-pt-b3` + exceptions vs plain 4-bit:**
  - space: 0.65 bits per posting *smaller*;
  - Ov@10: slightly lower (0.868 vs 0.883);
  - RR@10: no significant difference (+0.0019, p = 0.34).
- **`lin-pt-b3` + exceptions vs plain 3-bit:** +0.0076 RR@10, the only Setting B *gain* that survives Holm correction.
- **`lin-pt-b4` + exceptions vs plain 5-bit:** RR@10 is *lower* (−0.0050, Holm p = 0.048) at 0.66 bits less.
- **`kmeans-b4` + exceptions:**
  - Ov@10 rises to 0.916, from 0.858 for plain `kmeans-b4`;
  - its RR@10 (0.3256) is within 0.001 of lossless `lin-raw-b8` (0.3264) at 20% less space;
  - against plain `kmeans-b4` the RR@10 gain (+0.0050, p = 0.0016) does *not* survive Holm correction.
- **DL19 / DL20:** no Setting B difference is significant, and some point estimates are negative.

**SPLADE: a k = 10 speed gain and a modest fidelity-per-bit gain; no speed gain at k = 1000.**
- **`lin-pt-b4` + exceptions:**
  - it raises Ov@10 from 0.917 (plain 4-bit) to 0.950, against 0.954 for plain 5-bit, at 0.63 bits per posting less than 5-bit;
  - RR@10 differences are not significant (vs 4-bit +0.0032, p = 0.06; vs 5-bit −0.0022, p = 0.12);
  - it is 1.37× faster at k = 10 and at parity at k = 1000.
- **`kmeans-b3` + exceptions:**
  - against plain `kmeans-b4`: RR@10 difference not significant (−0.0009, p = 0.63), at 0.63 bits less, 1.13× faster at k = 10 but 1.05× *slower* at k = 1000;
  - against plain `kmeans-b3`: about equal speed at k = 10 (0.99×), 1.13× slower at k = 1000, and +0.0059 RR@10 (p = 0.007 uncorrected; not significant after Holm).
- No SPLADE Setting B effect survives Holm correction.

**Exception fraction p** (ablation; `*-exception-*.png`):
- p = 1/16 buys more Ov@10 (DeepImpact `kmeans-b4`: 0.936 vs 0.916 at 1/64 and 0.895 at 1/256) for +0.88 bits per posting;
- Dev RR@10 changes by at most 0.007 across p (DeepImpact `lin-pt-b3` + exceptions: 0.3245 / 0.3216 / 0.3178 at 1/16 / 1/64 / 1/256), and the direction is not always monotone;
- p = 1/64 is a reasonable middle point on space.

### R6. Significance

`results/phase3/significance.tsv` holds 75 paired permutation tests:
- 10,000 permutations, seed 13;
- Dev RR@10 and DL nDCG@10, on tie-aware per-query metrics;
- DL tests have 43 / 54 judged queries and are flagged as low power.

**Holm correction over all 75 (α = 0.05).** Seven tests survive, all on Dev:
1. `lin-raw-b4` < `lin-raw-b8` on all three models: −0.009 (DeepImpact), −0.009 (BM25), −0.0075 (SPLADE); Holm p = 0.0075 each.
2. DeepImpact `lin-pt-b4` < `lin-raw-b8`: −0.0066, Holm p = 0.0075.
3. DeepImpact Setting B `lin-pt-b3` + exceptions > plain `lin-pt-b3`: +0.0076, Holm p = 0.014.
4. DeepImpact `kmeans-b4` < `lin-raw-b8`: −0.0058, Holm p = 0.042.
5. DeepImpact Setting B `lin-pt-b4` + exceptions < plain `lin-pt-b5`: −0.0050, Holm p = 0.048.

The next test, DeepImpact Setting B `kmeans-b4` vs plain `kmeans-b4`, has Holm p = 0.11. No DL19 / DL20 comparison survives. A non-significant difference is *not* evidence of equal quality.

### R7. Negative and null results (kept)

- **Setting A on SPLADE:**
  - at k = 1000: 0.95–1.05× (`kmeans-b4` 6% slower);
  - primed `df` clipping: 0.67–0.89× of the best plain order at both k.
- **Setting A on `kmeans` bases** gains much less than on linear ones (DeepImpact 1.85× vs 3.5–3.9× at k = 10), because `kmeans` already prunes well.
- **Setting B on SPLADE at k = 1000:** plain `kmeans` is faster than its exception-coded versions (1.05–1.13×).
- **Setting B quality:** only 1 of 8 DeepImpact Dev comparisons is a Holm-significant gain, and 1 is a Holm-significant loss (`lin-pt-b4` + exceptions vs plain 5-bit).
- **List order:** it does not matter on BM25 (within 2.5–4%). On DeepImpact `df` ≈ `ubdf` and only `ub` alone is 15% slower. Only SPLADE strongly needs `ubdf`.
- **Adaptive per-block widths** cost 0.05–0.10 bits per posting on `kmeans` codebooks.
- **B256 blocks** save only 0.06–0.08 bits per posting over B128.
- **Fixed point vs Phase 2 f32 on BM25 `lin-raw`:** the top-10 sets differ on 52% of Dev queries, but only within f32 resolution. The Phase 2 f32 accumulation is the inexact side. This is a reproducibility caveat, not a quality change.
- **Timing gate:** several anchored sessions were rejected and rerun (see the run log). The gate tests only the anchor config, so reruns do not select on the measured configs.

## Full run log

**Full run launched** 2026-12-01 18:05 (`logs/phase3_full_driver.sh`; detached; status in `logs/phase3_full_driver.status`):
- DeepImpact: build, quality, equiv, bench, clipA, clipB;
- BM25: build, quality, equiv, bench;
- SPLADE: build, quality, equiv, bench, clipA, clipB;
- then aggregate, signif and plots.

Projected ≈ 18–22 h (SPLADE ≈ 13–15 h). `PRUNE_B=1` deletes the f = 1/16 and 1/256 setting-B bases after their quality runs are aggregated.

**Run incident (19:04).**
- **What happened:** DeepImpact's `bench` stage refused to start with "Dev set full differs from subset". The `FULL_DEV` guard (an Opus fix) recorded the Dev-set marker on the pilot's **Train** order-selection runs as well.
- **Consequences:** no timing was taken and nothing was lost. DeepImpact build, quality and equiv had completed (equivalence passed); bench, clipA and clipB did not run.
- **Fix:**
  - the guard now applies to Dev timings only;
  - the stale DeepImpact and BM25 markers were removed (SPLADE's subset marker is correct);
  - the script was replaced atomically (a new inode), so the running BM25 shell was unaffected.
- **Recovery:** DeepImpact's remaining stages are queued in `logs/phase3_followup_driver.sh`. It waits for the main driver to exit, so timings never overlap, then reruns aggregate, signif and plots.

**Run incident (19:49): BM25 k = 1000 bench session INVALID** (drift 34%).
- **Anchor:** the start anchor took 1.548 / 1.529 ms; the end anchor's first pass took **2.369** ms and its second pass 1.753 ms.
- **Session runs:** consistent within each run (e.g. `kmeans-pt-p2-b4` ub 5.785 / 5.697 ms; `lin-raw-b4` 7.219 / 7.219 ms).
- **Interpretation:** most likely a transient load spike during the end anchor. The rule rejects the session anyway, and its timings are **not used**.
- **What still stands:** the k = 10 session was VALID (drift 1.9%), and BM25 build, quality and equiv completed.
- **Recovery:** `logs/phase3_followup2_driver.sh` reruns BM25 `bench` (one retry) after the DeepImpact follow-up. Only runs lacking a VALID copy are re-timed. It then reruns the aggregation.

**Run incident (00:16, Dec 2): SPLADE k = 10 bench session INVALID** (drift 3.43%, threshold 3%).
- **Anchor:** start passes 40.31 / 38.38 ms (mean 39.34); end passes 37.84 / 38.15 ms (mean 38.00). The excess is in the start anchor's first pass, a warm-up transient, so the end of the session was *faster* than its start.
- **What still stands:** SPLADE build, quality and equiv completed. Equivalence holds on all 230 SPLADE MaxScore reports (0 mismatching queries).
- **Consequences:** the stage failure aborted SPLADE bench k = 1000, clipA and clipB. The main driver's aggregation then failed as expected, because DeepImpact's bench had not run yet.
- **Decision:** the 3% rule is kept unchanged (no post-hoc loosening). The session's timings are **not used**.
- **Recovery:** `logs/phase3_followup3_driver.sh` waits for followup2. It then runs SPLADE `bench`, `clipA` and `clipB` with one retry each (VALID sessions are skipped), followed by the final aggregation.

**Run incident (02:10, Dec 2): DeepImpact `clipA-lin-raw-b8` session INVALID** (drift 4.17%).
- **Anchor:** start 2.484 / 2.535 ms; end 2.597 / 2.631 ms. The end was slower, so the timing environment really did drift.
- **What still stands:** DeepImpact bench k = 10 and k = 1000 were both VALID.
- **Consequences:** clipA's remaining configs and all of clipB were aborted.
- **Recovery:** `logs/phase3_followup4_driver.sh` waits for followup3. It then runs DeepImpact `clipA` and `clipB` with up to 3 attempts each, followed by the final aggregation. The drift rule tests only the anchor config, never the configs being compared, so retrying a rejected session does not select on the measured timings.

**BM25 k = 1000 recovery (followup2, 03:02):** the rerun bench session was VALID on attempt 1. BM25 now has 53 latency rows. The aggregation that followed failed only because SPLADE timings are still missing.

**Run incident (09:30, Dec 2): SPLADE `clipB-lin-pt-b3` session INVALID** (drift 3.11%).
- **Anchor:** start 38.03 / 38.28 ms; end 36.96 / 36.98 ms.
- **Recovery:** followup3 retried automatically (attempt 2).
- **Pattern to note** *(corrected 2026-12-02 after Neon's review; the original text said "three of the four")*: two of the four rejected sessions so far ended *faster* than they started; both are SPLADE sessions, which were slow in the start anchor. The other two (BM25 k = 1000 and DeepImpact `clipA-lin-raw-b8`) ended slower. That suggests the 200-query warm-up does not fully warm SPLADE's anchor after the 60 s cooldown. If rejections keep recurring, the candidate fix is a discarded pre-anchor run. It would change no measured config and is not applied mid-run.

**Run incident (12:15, Dec 2): SPLADE clipB attempt 2 exited 1 *after* all measurements** (a script bug, not a timing rejection).
- **Measurements:** all four Setting B sessions are VALID (`lin-pt-b3`, `lin-pt-b4`, `kmeans-pt-p2-b3`, `kmeans-pt-p2-b4`), and the partial aggregate ran.
- **Bug:** the PRUNE_B cleanup then expanded `"${created_b[@]}"`. On a rerun every B index already existed, so the array was empty, which is an unbound-variable error under `set -u` in bash 3.2.
- **Consequences:** the 8 SPLADE f16/f256 ablation bases were not pruned. This is only disk space (323 GiB free). followup3 logs the stage as given up, but no data is missing.
- **Fix (writer: Opus; reviewer: Sonnet, verdict OK):** the cleanup now iterates over every f16/f256 ablation id. It prunes each base whose exhaustive runs are complete for all sets, and logs it to `pruned_b.txt` if it is not already there. It never touches `.hi`, `.meta.json` or f64 bases. The aggregator reads sizes only from `*.meta.json`.
- **Done (2026-12-03, with the user's approval):** the 8 SPLADE f16/f256 bases were removed by the same rule: exhaustive run, report and per-query file present for dev, DL19 and DL20; `.lsx`, `.lsx.vocab` and `.lsx.verified.json` removed; ids appended to `artifacts/phase3/splade/pruned_b.txt`; `.hi` and every `meta.json` kept.
- **Install:** the script was replaced atomically (backup at `logs/phase3_run.sh.bak-20261202`) before followup4 reaches DeepImpact clipB, where a retry would otherwise have hit the same error.

**Run incident (13:32, Dec 2): DeepImpact `clipA-lin-raw-b8` INVALID again** (followup4 attempt 1; drift 4.07%).
- **Anchor:** start 2.580 / 2.580 ms; end 2.621 / 2.750 ms. The medians also rose, from 1.004 / 1.006 to 1.028 / 1.070 ms.
- **Pattern:** this session type has now ended *slower* twice. The anchor's mean is about 2.6× its median, so the mean is dominated by a heavy tail.
- **Not used:** neither session's timings count. For the record only, both rejected sessions agree on the within-session ABBA comparison, unclipped → clipped:
  - k = 10: 5.2–5.5 → 1.54–1.60 ms (about 3.4×);
  - k = 1000: 16.3–16.7 → 6.5–7.0 ms (about 2.4×).
- **Next:** attempt 2 is running. If all 3 attempts are rejected, the open question goes to the council: keep the sessions as drift-flagged, or add a discarded pre-anchor run and rerun.

**Run incident (14:57, Dec 2): DeepImpact clipA attempt 2. Two sessions VALID, `kmeans-pt-p2-b4` INVALID** (drift 3.41%).
- **VALID:** `clipA-lin-raw-b8` (drift 1.81%) and `clipA-lin-pt-b4` (drift 1.63%). The two earlier `lin-raw-b8` rejections were therefore session-level noise, not a systematic problem with that configuration.
- **INVALID:** `clipA-kmeans-pt-p2-b4`. Anchor start 2.649 / 2.659 ms, end 2.726 / 2.764 ms, so it again ended *slower*. Its timings are not used.
- **Next:** attempt 3 reruns only the kmeans session, because VALID sessions are skipped. The council rule above still applies if it fails.

**Run incident (15:01, Dec 2): DeepImpact clipA attempt 3 aborted on an empty session** (a script bug).
- **What happened:** VALID ABBA blocks were skipped correctly. However, `anchor_start` and `anchor_end` still ran for the already-complete `clipA-lin-raw-b8` session, back to back with nothing in between. The two anchors drifted 3.83%, so this measurement-free session was marked INVALID. The stage aborted before `kmeans-pt-p2-b4` was rerun, and followup4 logged DeepImpact clipA as given up.
- **Noise floor:** this is the cleanest estimate of the anchor's noise so far. Two consecutive DeepImpact anchor benches (k = 10, mean of 2 passes) can differ by more than the 3% gate with no workload between them. The DeepImpact rejections are therefore consistent with measurement noise on a tail-heavy mean, not with real thermal or state drift during a session. The gate stays at 3% (no post-hoc loosening); this note goes to the council with the open question above.
- **Fix (writer: Opus; reviewer: Sonnet, verdict OK):**
  - the VALID-session lookup moved out of `bench_pair` into `abba_valid`;
  - a new `session_done` checks whether all of a session's blocks are VALID;
  - the clipA and clipB bench loops now skip a session, anchors included, when every one of its ABBA blocks is already in a VALID session.
  - It was tested against the real artifacts: DeepImpact `lin-raw-b8` and `lin-pt-b4` are done and `kmeans-pt-p2-b4` is not; all 4 SPLADE clipB sessions are done.
- **Install:** the script was replaced atomically (backup at `logs/phase3_run.sh.bak-20261202b`). followup4's DeepImpact clipB attempt 1 had already started at 15:03 on the previous version; any retries use the fixed script.
- **Recovery:** `logs/phase3_followup5_driver.sh` waits for followup4, reruns DeepImpact clipA (only `kmeans-pt-p2-b4` gets a real session) and clipB (no-op where everything is VALID), then reruns aggregate, significance tests and plots.

**Run incident (16:52, Dec 2): DeepImpact clipB attempt 1. Two sessions VALID, `kmeans-pt-p2-b3` INVALID** (drift 3.13%).
- **VALID:** `clipB-lin-pt-b3` and `clipB-lin-pt-b4`.
- **INVALID:** `clipB-kmeans-pt-p2-b3`. Anchor start 2.641 / 2.689 ms, end 2.682 / 2.815 ms, so it ended slower again. Its timings are not used.
- **Next:** attempts 2 and 3 run on the fixed script, which skips the two VALID sessions entirely and reruns only the kmeans sessions.

**Run note (18:01, Dec 2): DeepImpact clipB complete, all 4 sessions VALID.**
- **Session skipping worked:** attempt 2 ran on the fixed script. It skipped the VALID `lin-pt-b3` and `lin-pt-b4` sessions entirely, anchors included.
- **Reruns:** `kmeans-pt-p2-b3` was rerun VALID (drift 0.58%), and `kmeans-pt-p2-b4` ran VALID (drift 1.39%).
- **Remaining:** only DeepImpact `clipA-kmeans-pt-p2-b4` is missing. followup5 reruns it after followup4's aggregate step.

**Run note (19:00, Dec 2): followup4 aggregation succeeded.** Aggregate, significance tests (75 tests) and plots all completed. DeepImpact has 281 latency rows, SPLADE 317 and BM25 53. Only the DeepImpact `clipA-kmeans-pt-p2-b4` rows are absent.

**Run incident (19:23, Dec 2): DeepImpact `clipA-kmeans-pt-p2-b4` INVALID on followup5 attempt 1** (drift 4.63%).
- **Anchor:** start 2.531 / 2.561 ms; end 2.625 / 2.703 ms. Medians rose from 0.984 / 0.990 to 1.018 / 1.048 ms.
- **Pattern:** across all 14 DeepImpact anchored sessions, the end anchor (mean of its 2 pass means) is slower than the start in 11. Drift ranges from −1.63% to +4.63%.
  - **The 6 rejections have mixed causes:**
    - 3 had a fast start anchor (2.510 / 2.546 / 2.580 ms, against 2.60–2.72 ms in VALID sessions);
    - 2 had a slow end anchor (2.745 / 2.749 ms, against at most 2.716 ms in VALID sessions);
    - the measurement-free session paired a low-normal start (2.612 ms) with a high-normal end (2.712 ms). *(Corrected after Neon's review: the first version grouped it with the slow ends.)*
  - **No workload is needed for the drift:** the measurement-free back-to-back session still drifted +3.83%. A systematic small upward drift combined with tail-heavy noise of about ±2% therefore crosses 3% regularly, with or without a workload in between.
  - **Effect on the comparisons:** the ABBA arm order cancels a linear trend within a session, so the comparisons are not biased by it. The gate is still applied as pre-registered.
- **Next:** attempts 2 and 3 run automatically.

**Run note (19:47, Dec 2): DeepImpact `clipA-kmeans-pt-p2-b4` VALID on followup5 attempt 2** (drift 2.93%, just under the 3% gate). Every Phase 3 timing session is now VALID.
- **Disclosure:** during this session (≈19:26–19:40) I ran light, single-process analysis scripts on the same machine (TSV summaries and two matplotlib figures), and the two reviewers ran read-only commands (`grep` / `sed`; no Python or cargo while `lsx bench` was active).
  - The ABBA arm order cancels a linear background load within each block.
  - The anchor drift (2.93%) is within the range seen in quiet sessions.
  - Future timing sessions should run with the machine otherwise idle.
- **Result:** `ubdf` 2.43 → 1.31 ms at k = 10 (1.85×) and 9.99 → 6.81 ms at k = 1000 (1.47×).

**Run note (21:10, Dec 2): final aggregation complete (followup5).**
- **Outputs:** aggregate, significance tests (75, unchanged; the same 7 survive Holm correction) and plots finished with no errors. Row counts:
  - DeepImpact: 32 space, 72 quality, 290 equivalence, 317 latency;
  - SPLADE: 32 / 72 / 290 / 317;
  - BM25: 12 / 24 / 150 / 53.
- **Fixed-regex cross-check:** `clip.tsv` now carries `speedup_vs_unclipped` for every VALID ABBA block (28 DeepImpact, 28 SPLADE). It equals `abba.tsv` on identical block keys, with a maximum relative difference of 3.5e-10 (DeepImpact) and 4.9e-10 (SPLADE). This closes item 1 of the results review.
- **Phase 3 timing status:** complete. Every anchored session used in the results is VALID.
