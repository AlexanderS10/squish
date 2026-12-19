# Phase 4: Cost-Aware Static Pruning on 4-Bit Learned Sparse Indexes

Design spec: git history, commit `3187d59` (revision 3), committed before any experiments ran. It fixes the primary tests in advance.

## Verification

### Literature check (Gemini 4 Hydrogen, 2026-12-03)

Primary sources (paper PDFs, arXiv, ACM DL); summarized in spec §0.
- **Lassance et al. (SIGIR 2023, arXiv 2304.12702):** term-, document-centric and global static pruning of SPLADE,
  DeepImpact and uniCOIL in PISA. About 2× speedup at ≤ 2% loss and 4× at ≤ 8%. Term-centric pruning hurts DeepImpact
  most (DL19 nDCG@10 69.6 → 62.1 at −75%). No query-log statistics.
- **Query-log-aware pruning:** Altingovde et al. (TOIS 2012) use query views and `popularity/|I_t|` list selection at
  fixed size budgets. Chen & Lee (SIGIR 2013) rank postings by `p(t)·p(t|d)` at a fixed size, the direction of our
  `am1` arm. Ntoulas & Cho (2007) and ResIn (2008) were verified only through Altingovde's technical report.
- **No prior work found** prunes postings by `w/p_t` to minimize the expected cost `Σ_t p_t |I_t|`.
- **FLOPS link:** Paria et al. (ICLR 2020) define the expected FLOPs as `Σ_j p_j²` under identical query and document
  distributions. With the two decoupled, the expected work is `Σ_t p_t |I_t|`.
- **Ordering:** no primary source tests prune→quantize against quantize→prune.

### Spec review (revision 1 → 2; Sol + Sonnet + Neon, 2026-12-03)

The reviews were read-only. Each finding was checked against the code or the recorded data before the spec changed.

| # | Finding | Severity | Verified | Fix (spec §) |
|---|---|---|---|---|
| Sol 1 / Neon F2 | The threshold condition admits a phantom `τ` in a gap between priorities. `K*`, `m` and the `K ∈ {0, P}` endpoints were undefined. `qp` priorities have plateaus. `floor(ρ·P)` in f64 can be off by one | critical | yes: any `x ∈ (π_(K), π_(K+1))` satisfies the rev. 1 inequalities | `τ = min{x : count(π ≤ x) ≥ K}` with per-term `partition_point`; exact `m` and `K*`; ρ as exact integers (§1.4) |
| Neon F1 / Sol 1 / Sonnet 9 | "20.7 K distinct values" is SPLADE's *global* count. The per-(term, level) cells number hundreds of millions | critical | yes: `results/phase1.md:36` is the global count; the Phase 2 grid stage peaked at 16.13 GB, ≈ 1 GB over rinv + levels | cumulative per-term counts, bracketed probes, memory added (§1.4, §4.3) |
| Sol 2 | Collecting `(h, t, d)` tie records can need 24 GB in the worst case | major | yes (16 B × up to 1.5 B) | 4-pass radix select on the hash, O(2^16) memory (§1.4) |
| Sol 2 / Neon F3 | `w/p̃` and `w·(1/p̃)` can differ by 1 ULP, so verify could disagree with select | major | yes (IEEE double rounding) | one pinned f64 expression per arm, golden bit vectors, re-implemented in verify (§1.2) |
| Sol 3 | The §1.3 claim must be the weak inequality on the *smoothed* objective; transfer to Dev is empirical | major | yes | reworded (§1.3) |
| Sonnet 3 | The matched-postings contrast predicts both outcomes by construction | major | yes | headline at matched expected cost: exact integer cost `Σ(n_t+1)|I_t|` and `a0c` arms (§1.5, §7) |
| Sonnet 4 | No arm without a query log, so any `a1` gain could come from df alone | major | n/a (design gap) | `df` arm, `P/df_t`; `a1` vs `df` in the primary family (§1.2, §7) |
| Sonnet 1 / Sol 5 | The codebook refit confounds the pruning effect, since the per-term/global split moves with pruned df. `qp` changed two things at once | major | yes (`config.rs` min_df rule) | `pf` frozen-codebook twins; `qp` compared with `pf`; per-arm `pt_codebooks` and RMSE (§2) |
| Sonnet 2 | Equal posting counts are not equal bytes (docid gaps) | major | yes | bytes as the size axis, byte ratios, "posting-matched" (§5) |
| Sonnet 5 / Sol 9 | 114 pooled tests dilute the headline. `phase3_signif.py` scores missing topics as 0 without a roster check. Empty-result topics and empty-reference overlap are undefined | major | yes (`phase3_signif.py:27`, `run.get(q, [])`) | 26-test primary Dev family, separate secondary family, bootstrap CIs, sidecar rosters, defined empty cases (§5, §7) |
| Sol 4 / Neon F6 | A roster hash cannot bind the query payload or vocabulary. A cross-model `pt_counts` swap passes. No forbid-list. The roster loader silently dedups qids. `train_tune5k` was already used in Phases 2–3, and the pilot timing decision was made on Dev | critical | yes (`main.rs` `restrict_to_qids`; `phase3_run.sh` order selection) | payload, vocab and ptset hashes bound and re-checked; `--forbid-qids`; duplicate refusal; `train_tune5k` described correctly; pilot timing on Train (§1.1, §10) |
| Sol 7 / Neon F7 | Verify lacked the full cut key, codebook-point checks, a streaming rinv reader and a pruning-specific record | critical | yes (`rinv.rs` has only `load`) | `RinvReader`, two passes, full `K*`, codebook points, nesting, a separate module, Python subset check, `prune-verified.json` (§4.2) |
| Neon F4 / Sonnet 8 / Sol 8 | The pruned-f32 `InvertedIndex` copy risks swap. The memory table did not add up and misattributed Phase 3's peak | major | yes (`batch.rs:87` `Slot::Identity` scores the grid exactly) | in-place ρ chains per arm (keep sets are nested); f32 runs on the grid; table rebuilt from measured peaks (§4.3) |
| Neon F5 / Sonnet 6 | Long mirrored sessions with a fixed `U` at the ends inherit Phase 3's cold-start rejections | major | yes (`phase3.md` drift notes) | seeded mirrored permutations including `U`; a discarded thermal pre-run; atomic sessions; mirror agreement reported. The anchor and the 3% gate stay as specified by the user (§6) |
| Sonnet 7 / Sol 8 / Neon F8a | Runtime underestimated; artifact counts inconsistent | major | yes (`phase3.md` SPLADE 2.5 min per bench run) | recomputed: ≈ 6–7 h DeepImpact, ≈ 13–14 h SPLADE (§10) |
| Sol 10 / Sonnet 10 | The CLI's `orig_cost` uses the current index's df, and the engine's analytical cost drops zero-bound cursors. The fixed-point scale differs per artifact | minor | yes (`lsx_engine.rs:208`) | cost computed from df tables; scale exponent reported (§5) |
| Sol 2 / Sonnet 10, 11 | Missing diagnostics: pid-decile retention, UB shift, retention of relevant passages, `n_t ∈ {0, 1}` mass | minor | n/a | added (§1.1, §3, §5) |
| Neon F8c / Sonnet 12 / Sonnet 13 | Naming template; "no new crates"; `qp` has no pruned-f32 reference | nit | yes | fixed (§3, header, §2.3) |

**Open questions, as resolved:** spec §13. In brief:
- `qw` is a SPLADE-only secondary arm.
- Document-centric pruning is a stretch goal.
- One budget grid for both models.
- `ubdf` is frozen, with a Train sensitivity footnote.
- The streaming verify was accepted, with the additions above.

### Code review, chunk A (`crates/prune`, writer Sol; reviewers Sonnet + Neon, 2026-12-03)

Both reviewers found **no correctness defect** in `select` or `apply`. Their probes:
- **Neon:** an independent sort-based oracle over DeepImpact-like integer grids, with `Count` and `Cost` chains and Raw and `qp` values, and 1/10-scale timing on real `num_docs`.
- **Sonnet:** 66,096 select + apply + chain checks against an independent brute force; 1/3/12-thread determinism; 80 M-posting deep radix collisions; P = 2.5e8 scale.

Every finding was checked against the code before it was fixed. The fixes were made by Opus, who did not review chunk A.

| # | Finding | Severity | Verified | Fix |
|---|---|---|---|---|
| Neon F1 | Tie statistics of a chained step describe only the remaining grid. A chain step with the same `τ`, or a zero-delta cost step, misreports the artifact's tie set | major | yes (`Cut.tie_count` counts the current grid) | Per-artifact `TieAcc` in `lsr prune build` (`meta.json` `cumulative.ties`): the same `τ` continues the tie set, a new `τ` restarts it, an empty step carries it |
| Neon F2 / F3 / F6, Sonnet F6 | `apply`, the radix tie cut and the threshold probes are serial | major (speed) | yes | **Declined.** Measured at ≈ 20–25 s per apply step and ≈ 1–12 s per select step, i.e. ≈ 1–2 min per SPLADE chain. That is under 2% of the ≈ 13 h budget. Parallel compaction would add risk to code that is verified bit-exact |
| Neon F4 / Sonnet F2 | `pt.rs` has no header or forbid-qid check. A read error was reported as "missing header". `from_str_radix` and `parse` accepted `+` and redundant zeros | minor | yes | Read errors now propagate. Term ids, `n_t` and qsum hex are canonical. The header, forbid and duplicate checks live in chunk B (`lsr prune pt`, `load_pt`, `verify`) and are tested end to end there |
| Neon F5 | `select(target = 0)` and `apply(K* = None)` skipped input validation, so NaN factors or a bad `pt` passed at ρ = 100 | minor | yes (probe: NaN factors accepted) | Validation now runs before both shortcuts; test `zero_targets_still_validate_their_inputs` |
| Neon F7 | `Arm::Df` did not check `Σ df = P` | minor | yes | Guard added; test `df_arm_needs_the_original_df_table` |
| Neon F8 | `StepStats::collect` did not check that its input iterators were exhausted | nit | yes | Exhaustion check, plus `Σ strata.before = postings_before` |
| Sonnet F1 | `apply_in_place` validates the grid only in debug and test builds unless asked | minor | yes | `lsr prune build` always passes `validate: true` (the `--validate` flag was removed) |
| Sonnet F3 | Factors must be identical across chain steps | minor | n/a (contract) | Factors are computed once per chain from the original df. `meta.json` records `factors_sha256_le_bits` |
| Sonnet F4 / F5 | No test forces non-zero digits in radix passes 2–4, or deep level tables, or `Cost` × `Reconstructed` × per-term factors in a chain | minor (tests) | yes | Tests `radix_digits_in_every_pass_and_deep_level_tables` and `cost_chain_with_reconstructed_values_and_factors` (includes a zero-delta step) |
| Sonnet F7 | The `qw` global fallback sums per-term sums in term order | nit | yes | Recorded as the pinned definition (golden vector) |
| Sonnet F8 | Report `τ` as bits | nit | yes | `meta.json` `cumulative.tau_bits` and `prune.k_star.pi_bits` (hex) |

After the fixes, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` are clean (prune: 10 + 8 tests).

### Code review, chunk B (`lsr prune pt | build | verify`, `prune_meta.rs`, Python checks; writer Opus; reviewers Sol + Neon, 2026-12-03)

Both reviewers confirmed the selection arithmetic. Their probes:
- **Sol:** brute force on synthetic fixtures across all seven arms, a lossy `qp` fixture, and `a0c` minimal-prefix checks.
- **Neon:** `build` → `verify` → Python agreement across every arm and pipeline, odd and even P, a same-τ three-step chain,
  a Δ = 0 cost step, and the real `train_pt` roster (44,966 qids, no overlap with Dev, DL19, DL20 or `train_tune5k`).

Their findings were about binding inputs to each other, memory, and failure handling. All were reproduced or checked
against the code before fixing. Sol's first attempt was stopped by the provider's content filter. It was rerun with a
neutrally worded brief.

| # | Finding | Severity | Verified | Fix |
|---|---|---|---|---|
| Sol F1, Neon F6 | `pt`, `build` and `verify` accepted a different query payload with the same roster, and a manifest with an unrelated forbid list. `verify` accepted a `pt_counts` header without `model`, `format_version` or the payload hashes | critical | reproduced by both | `train-pt-manifest v2` (`phase4_make_ptset.py`): per-model payload and payload-qid hashes, and hashed exclusion sources (Dev full, DL19, DL20 as query TSVs; `train_tune5k` as a qid list). `pt` enforces the payload, roster, `n`, uniqueness and every exclusion. The header has exactly eight keys, and `build` and `verify` check all of them (`Manifest::check_pt_header`) |
| Sol F2, Neon F7 | `--nested-with` trusted the reference's `meta.json` alone (no `.lsx`, another source) and ignored the frozen fit | major | reproduced by both | The reference must carry a current `prune-verified.json` stamp (file name, `.lsx` and `meta.json` sha256, verifier v2), the same inputs, and for `pf`/`qp` the same fit fingerprint |
| Sol F3 | An `a0c` target could come from a relabelled `a0` artifact or another ρ | major | reproduced (build and verify) | `--cost-match-from` takes the pq-a1 `.lsx`. It must be stamped, at the same ρ and inputs. The `a0c` record stores the artifact id, both hashes and the retained cost (`cost_match`), and `verify --cost-match-from` re-checks them |
| Sol F4, Neon F1 | `verify` built an `InvertedIndex` (8R B) and then a grid; `pf`/`qp` loaded the whole rinv. Estimated 24–28 GB on SPLADE | major | yes (static accounting) | `rebuild_grid` builds the grid directly from the mmapped rinv (≈ 6 B per retained posting, two parallel passes). The unpruned grid for the frozen fit is dropped before the pruned rebuild. Peak to be measured in the pilot (abort above 24 GB) |
| Sol F5, Neon F3 | `verify` accepted a changed `p` under the same config id, an adaptive file named `.fx`, and a changed unused global codebook row | major | reproduced by both | The config must equal its Phase 2 record (`build` and `verify`). `verify` re-materializes the expected file and compares it **byte for byte**, then requires fixed packing in the decode pass. Tests: adaptive packing and four modified artifacts are rejected |
| Sol F6, Neon F9 | A runs root overlapping the output could publish an artifact and then fail; a rerun refused the finished steps. Run staging used `create_dir_all` with no guard | major | reproduced | `--f32-runs` and `--out` must be disjoint. Each artifact is all-or-nothing. **Resume:** an existing step is kept only if its record equals the computed one, otherwise the build stops. Runs go through an exclusively created staging directory with a cleanup guard, `sync_all` and a rename. Tests: resume, other seed, partial artifact, nested trees |
| Sol F7, Neon F8 | `a0c` at ρ = 100 built with K* = None and then failed `verify`; `pq` with R = 0 cannot fit | minor | reproduced | ρ ∈ 1..=100, and `a0c` needs ρ < 100 (`build` and `PruneRecord::validate`). The plan never uses ρ = 0 or `a0c`-r100 |
| Sol F8 | `qw` sums followed payload order, not roster order; `build` took uppercase hex and `verify` did not | minor | reproduced | Queries are reordered to roster order before counting. Both parsers take only canonical lowercase hex |
| Sol F9, Neon F2 | `phase4_check_keep.py --all-terms` holds everything in memory (≈ 18–27 GB on DeepImpact), skips empty terms, and exits 0 on `qp` | minor (Neon: major) | yes (Neon measured 57 B per retained posting) | Terms are streamed in batches of about 2 M source postings. Every term id is covered, plus the total retained count. Status `SKIP` for `qp`. The artifact's `pt_counts` hash is required. Toy check: all 10 raw-priority artifacts OK, three modified ones FAIL |
| Neon F4 | `--forbid-qids` accepted a query TSV and matched nothing | major | reproduced | Qid lists are strict: one qid per line, no whitespace. Query TSVs are manifest exclusions of kind `queries-tsv`. Test: a TSV given as a qid list is rejected |
| Neon F5 | Every `verify` hashes the full rinv (≈ 45 s on SPLADE, ≈ 33 min in total) | major (time) | yes | **Declined.** Each verification stays self-contained; 33 min fits the run budget |
| Sol F10, Neon F10 | `RinvReader::docid(P)` could read past the docids; a NaN priority could panic; only retained postings were validated; `phase4_make_ptset.py` published the roster before conversion; temp files leaked on error | minor | yes | Bounds asserts. Source postings are validated (finite, > 0, ascending docids < N), and priorities must be finite and non-negative. `make_ptset` stages every output and publishes the manifest last (rerun: roster and outputs unchanged). Cleanup guards for temp files |
| Sol F11 | Spec §4.2 showed `meta.json` for `--cost-match-from`; per-qid exclusion reasons missing | nit | yes | Spec revision 3 (§1.1, §4.2, §4.3, §15). The manifest lists all 5,034 excluded qids with reasons |

After the fixes, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` are clean. The
end-to-end test covers 26 refusal cases and resume. Chunk C's driver now passes `--cost-match-from` to `verify` for `a0c`.

**Round 2 (Sol re-review of the fixes).** Sol confirmed F4, F5, F8, F9 and F11 fixed, and F1–F3, F6, F7 and F10 as
partial. Every remaining gap was reproduced on synthetic fixtures:

| # | Finding | Severity | Fix |
|---|---|---|---|
| R2-01 | The driver verifies pq-a1 r050 against r075 before r075 has a stamp, so a clean build stops before `a0c` | major | Driver (chunk C): verify the pq-a1 chain in order. To be fixed together with the chunk C review |
| R2-02 | A manifest with one unrelated exclusion list passed. Relative exclusion paths depended on the working directory. `check-ptset` checks output hashes only | major | Required exclusion roles (`train_tune5k`, `dev`, `dl19`, `dl20`). Paths resolve against the manifest's `root`. Manifest regenerated, with roster and outputs unchanged. The `check-ptset` input hashes go with the chunk C fixes. A stale `pt_counts` already fails `build` and `verify` on the manifest hash |
| R2-03 | Run reuse checked only that the directory exists (another set or `k` kept the old runs) | major | `runs.json` binding per run directory. A mismatch or a missing run is refused (tests: another `k`). The driver's handling of missing runs goes with the chunk C fixes |
| R2-04 | Stale stamps passed the driver and aggregator gates (they compared times and existence only). `verify` stamped `meta.json` report fields it never checked | major | `verify` recomputes every reported field (spec §15.1). Tests change raw mass, RMSE, emptied documents, the tie count, written bytes and the config digest. The stamp binds the parsed and compared bytes. The driver and aggregator digest checks go with the chunk C fixes |
| R2-05 | `same_inputs` compared only the config id, so `p=0` and `p=2` under one id passed as a cost-matched pair | major | `config_sha256` in the record, checked by `verify` and part of `same_inputs` |
| R2-06 | A stamped reference with a replaced `.vocab` was accepted | minor | `read_verified` hashes the `.vocab` against the record (test) |
| R2-07 | Resume copied the fit fingerprint from the file it was meant to check | minor | Without a current stamp the fit is recomputed before the artifact is kept (test: a wrong recorded fit is refused) |
| R2-08 | The §4.3 verify estimate omitted value tables, flattening and fit scratch | minor | The estimate is revised (≈ 12–13 GB at ρ = 100 on SPLADE). The rinv is unmapped after the rebuild. Measured in the pilot |
| R2-09 | A positive ρ can still keep zero postings on tiny inputs, and the `pq` fit then fails | minor | Each budget must keep ≥ 1 posting (before loading and after each step; also `PruneRecord::validate`) |
| R2-10 | Cleanup guards were armed before exclusive creation. The stamp temp used `fs::write`. The stamp re-hashed reopened files | minor | Guards are armed only after `create_new`. The stamp hashes the `meta.json` bytes parsed and the `.lsx` bytes compared |

**Round 2 (Neon re-review of the fixes).** Neon confirmed its F1–F4 and F6–F10 fixed, accepted the F5 decline, and
confirmed Sol's F1–F3, F5, F8, F10 and F11. Its real-scale estimates: `verify` peaks at ≈ 11.2 GB anonymous on SPLADE,
≈ 56 min for all 44 SPLADE artifacts and ≈ 20–23 min for all 42 DeepImpact ones. New findings:

| # | Finding | Severity | Fix |
|---|---|---|---|
| R2-F1 | Stale or incomplete run directories were kept on rebuild (another seed or `k` kept the old `dev.trec`; an added set was never written) | major | Same as Sol R2-03 (`runs.json` binding) |
| R2-F2 | The streamed all-terms check would take ≈ 7.4 min per DeepImpact ρ=50 artifact, 70% of it parsing text | major (time) | `lsr lsx dump-terms --binary` plus `np.fromfile`. Toy: all artifacts OK and modified ones FAIL at batch sizes 1, 5,000 and 2 M |
| R2-F3 | A dangling symlink defeated the disjoint `--f32-runs`/`--out` check, and `x/../y` was refused | minor | Both directories are created and then canonicalized |
| R2-F4 | Finding the mismatching term was quadratic in the batch (≈ 11 min on a DeepImpact tail batch) | minor | The first mismatch is found with one vectorized comparison |
| R2-F5 | A dangling symlink at a destination passed the partial-artifact preflight | minor | Existence is checked with `symlink_metadata` |
| R2-F6 | Exclusion paths resolved against the working directory; the rinv stayed mapped through materialization; stale revision headers | nit | Fixed: manifest `root`, `drop(reader)` after the diagnostics pass, revision 3 |

Real-data smoke test of `lsr prune pt` against the regenerated manifest (to scratch, not tracked):
- DeepImpact: N = 44,966, 28,972 terms with n_t > 0, 1.5 s, 0.38 GB.
- SPLADE: 20,697 terms with n_t > 0, 25.4 terms per query, 0.3 s.

### Code review, chunk C (driver `phase4_run.sh`, `phase4_common.py`, aggregate, significance, plots; writer Sonnet; reviewers Sol + Neon, 2026-12-03)

Both reviews ran on stub sandboxes and DRY_RUN only. Overlapping findings are merged below (Sol F1–F14, Neon F1–F10).
Sonnet fixed them. Its first attempt hit a usage limit before changing any file and was rerun.

| # | Finding | Severity | Fix |
|---|---|---|---|
| Sol F1, Neon F2 | The build never prepared the pilot rosters, so a fresh pilot build stopped | major | Rosters are prepared before the build. Pruned-f32 runs and quality/equivalence each have their own set list (pilot f32: DL19, DL20). The `f32` stage expects exactly the sets the build requested |
| Sol F2, Neon F1 (= chunk B R2-01) | pq-a1 r050 was verified against an unstamped r075, so `a0c` never ran | major | The pq-a1 chain is verified in order (r075 → r020) before the `a0c` build |
| Sol F3, Neon F4 | The shell aborted on a missing run directory instead of letting Rust resume | major | The full chain is passed to `lsr prune build`, which resumes or refuses (`runs.json`). Only a partial three-file artifact stops in the shell |
| Sol F4, Neon F10.1 (= R2-02) | `check_ptset` checked output hashes only; a cached `pt_counts.tsv` was reused without checks | major | `check_ptset` checks the v2 format, the four roles, and every input and output hash. A cached `pt_counts` header must match the manifest (`ptset_meta_sha256`, `qids_sha256`, `N`, `model`) and the base `.vocab` |
| Sol F5, Neon F8.3 (= R2-04) | Stale stamps and outputs passed (mtime and existence checks) | major | `lsr prune stamp-check` is the only current-stamp check, in the driver and the aggregator; its `nested_with` and `cost_match_from` are compared with the plan. Every search output group publishes a `.done.json` last. It binds the artifact's `lsx_sha256`, the query, qid-list and roster hashes, the arguments, the exhaustive reference and the output hashes. Posting-matched pairs assert exact retained counts; each a1/a0c pair reports its integer cost gap |
| Sol F6, Neon F3 | The keep-check JSON was corrupted by the `argv:` trace on stdout | major | The trace goes to stderr. `phase4_check_keep.py --out` writes the record. On resume a record is accepted only if its hashes match `stamp-check` and its status is OK (SKIP for `qp`) |
| Sol F7, Neon F8.1–8.2 | Latency sessions were neither validated nor uniquely named | major | One validator, used before publication, on resume and in the aggregator. It checks arms, the seeded permutation, roster and qid hashes, passes, warm-ups, prefault, threads, counters, artifact hashes and finite anchors. Each attempt is uniquely named and ends with one atomic VALID or INVALID record |
| Sol F8 | Completion was judged by file size | minor | Completion is judged by `.done.json`. A wholly empty run fails loudly (it cannot happen at the planned budgets) |
| Sol F9, Neon F5 | `stage_cost` was unbudgeted and duplicated engine work | major (time) | **Decision D4:** Cost(q) = Σ df_t from each artifact's `.lsx` lexicon, over every roster query (empty queries included). Reported: full-roster mean, median and p95, plus judged-only summaries labelled as such. Cross-checked per qid against the engine's `orig_cost`, and Σ (n_t+1)·df_t against `retained_cost`. `stage_cost` removed |
| Sol F10, Neon F9 | No reproducible timing plan; order-sensitivity sessions not aggregated | minor | A timing-plan manifest is frozen from the Train pilot timings (§10 seven-hour rule, with an assumed k=1000/k=10 latency factor of 2.5). Driver and aggregator read it. `order_sensitivity.tsv` is tracked |
| Sol F11 | Downstream stages could read a partial aggregate | major | A completion manifest (`complete.json`) is published only after every table, matrix and roster validates. It binds one generation and the qrels hashes, and `signif`, `plots` and `cleanup` require it. `--allow-single` writes to its own output. No-result flags and their zero cells are validated |
| Sol F12, Neon F6 | Diagnostics missing | minor | **Decision D2:** relevant-passage retention on Dev Small positive pairs (n/a for `qp`), streamed qp-vs-pf keep-set Jaccard, UB summaries that include emptied lists, `a0c` plotted at its actual retained %, vocab read from the base `.lsx`. A unit test covers `diagnostics()` |
| Sol F13 | Detached launch and lock were not robust | minor | `logs/` is created first. setsid plus a post-setsid fork. Atomic lock ownership. Session JSON goes through a serializer |
| Sol F14, Neon F10.3 | Presentation | nit | Fixed-10 unjudged rate for the main comparison, with the returned-hit rate labelled separately. U drawn as a standalone point. Segments labelled as linear interpolation. Legend order U, then MAIN. `RESULTS_ROOT` respected |
| Neon F7 | `stage_equiv` wrote MaxScore `.trec` files | minor | `norun=1` |
| Neon F10.2 | `StopIteration` in the aggregator under `--partial` | minor | Reported fixed, but round 2 found it still present (N-4 below) |

Further decisions:
- **D1:** only the significance inputs are tracked. A narrow `.gitignore` negation covers the six perquery matrices and the rosters; all other perquery files go to `artifacts/phase4/`.
- **D3:** the Holm families are pooled across both models (26 primary and 102 secondary tests). Each contrast is estimated within its model.
- **D5:** the identity gate keeps its scratch build and byte comparison, with an attempt-specific path. Its success record is atomic and bound to the base `.lsx` hash, the inputs and the fit fingerprint.
- **D6:** `read_lexicon` is tested on a Rust-generated toy and a synthetic large-V input with empty lists, and smoke-tested read-only on both Phase 3 base `.lsx` files.

Rust changes made for the driver:
- `lsr prune stamp-check` (`--phase3-only` also prints `lsx_sha256`).
- `lsr lsx dump-terms --binary`.
- `phase4_check_keep.py --out`.

Status after the fixes:
- 85 Python tests pass (one skipped).
- `bash -n` passes.
- A `PILOT=1` DRY_RUN of ptset → bench exits 0.
- fmt, clippy and `cargo test` (281 tests) are clean.
- `stamp-check --phase3-only` returns ok on the real DeepImpact base.

Still unverified:
- The driver has not yet run against the real `lsr`.
- The SPLADE paths have unit coverage only.
- The aggregator has not run on real artifacts.

**Round 2 (Sol + Neon re-review of the fixes).** Both reviewers ran the full driver against the real `lsr` on the
synthetic toy. The real binary built all 42 DeepImpact artifacts and verified the pq-a1 chain in order. The driver
then crashed on the first `a0c` stamp, which the stub had hidden.

First-round status:
- **Sol:** F6, F8, F9 and F14 fixed; the other ten partial.
- **Neon:** all fixed except F8 and F10, which are partial.

Hand-checked by Neon on synthetic fixtures (exact match): Cost(q), the integer retained cost, relevant-passage
retention, anchor drift and the latency ratios.

Neon's real-scale estimates for the new aggregation code (all well under 24 GB):
- relevant-passage retention: seconds;
- qp/pf Jaccard: about 2 min on DeepImpact and 4 min on SPLADE, under 1 GB;
- df-table cost: under 3.6 GB transient, under 20 s;
- a full aggregation: 1.5–5 GB and 8–14 min per model.

| # | Finding | Severity | Fix |
|---|---|---|---|
| Sol R2-01, Neon N-1 | The verify stamp stored `cost_match_from` as a path string; `check_stamp_plan` crashed on the first `a0c` artifact. The stub emitted an object | critical | **Rust (Opus):** the stamp holds `{artifact_id, lsx_sha256, meta_sha256, retained_cost}`. `stamp-check` refuses a stamp whose entry differs from the `meta.json` `cost_match` record. The e2e test checks real `stamp-check` output against pq-a1. **Python (Sonnet):** the stub emits the real schemas, plus a regression test on real stamp output |
| Sol R2-02, Neon N-3 | `f32.done.json` and the build fast path checked set names and `k` only; changed DL19 queries with the same qids passed | high | **Rust:** `runs.json` records the sha256 of each run, and resume refuses edited runs or another set count (test). **Python:** check the full `runs.json` (keep block, query hashes, run hashes) |
| Sol R2-03 | A cached `pt_counts` was reused without re-hashing the manifest's sources; the header check was looser than Rust's | high | Run the live `check_ptset` before reuse; mirror `check_pt_header` |
| Sol R2-04 | A VALID latency session did not bind its reports or timing files; zero medians from real µs timings were rejected | high | Hash every judged file in the terminal record; recompute on revalidation; allow zero percentiles |
| Sol R2-05 | Identity and verification records survived a changed `.rinv` or config | high | **Rust:** `stamp-check` prints the stamp's `inputs`, `config` and `config_sha256`. **Python:** compare them with the current inputs, hashed once per stage |
| Sol R2-06 | `complete.json` did not bind the runs behind the tables; cleanup could delete a newer run | high | Bind the Phase 3, oracle, `.done.json` and latency inputs; cleanup checks the hashes |
| Sol R2-07, Neon N-2 | The timing plan trusted the pilot without revalidation and missed the verify and search RSS peaks; `ABORT` exited 0; `stage_order` skipped VALID cells without revalidating, with attempt fixed at 1 | medium | Revalidate; capture every stage's peak and enforce the RSS decision before full work; non-zero exit; revalidate order sessions |
| Sol R2-08 | A full aggregation could publish with retention blank and the Jaccard table empty; `qp` retention marked n/a | medium | Require the raw input and all four Jaccard rows; compute `qp` retention from its decoded keep set |
| Sol R2-09 | Stale first-1,000 restrictions survived resume; a SPLADE `LATENCY_QIDS` override was not carried to aggregation | medium | Recompute and compare the restrictions; one consistent SPLADE restriction |
| Sol R2-10 | A second detached launch truncated the running log before seeing the lock | medium | Lock before logging; kernel-managed lock |
| Neon N-4 | The `StopIteration` under `--partial` was still present | minor | `cost_original` comes from the base lexicon |
| Neon N-5, N-6, N-7 | `roster()` resolved relative lists against the working directory; the order roster depended on an optional file; nits | minor, nit | Fixed as proposed |

Sonnet applied the Python fixes:
- The stub now emits the real schemas. A fixture captured from the real `stamp-check` feeds the regression test.
- `check_f32_runs` checks the full `runs.json` contract.
- Latency terminal records hash every file they judged.
- The driver lock is a kernel `fcntl.flock`, taken before any log is touched. Logs are per attempt.
- The `LATENCY_QIDS` override is refused.
- Retention for `qp` comes from its decoded keep set.

For R2-05, Sonnet asked for a Rust config digest. Comparing sibling stamps cannot detect a config change, because the
siblings all share the old digest. `lsr prune config-digest` (Opus) prints the digest of the resolved config, using
the same code path as `build`. The driver and the aggregator store it in the per-stage inputs record, so a changed
config makes every stamp, identity-gate and keep-check record stale (tests in Rust and Python).

Sonnet's other request was declined: keep-check `--out` records do not need extra input hashes. They already bind the
artifact's `meta.json` hash, and `meta.json` records the rinv, config and vocabulary hashes.

Status:
- 126 Python tests pass (2 opt-in skipped).
- Rust: fmt, clippy and 281 tests are clean.
- The new opt-in real-binary test (`P4_REAL_BINARY=1`) passed in 854 s. On the toy it ran the pilot ptset → bench, the
  full-mode timing plan, build → equiv on 42 artifacts, a resume with nothing recomputed, both order sessions, a full
  bench cell, `phase4_aggregate.py --partial` and `plot_phase4.py --partial`.
- On the toy, the 3% anchor-drift gate often rejects a first attempt: the cells take under a millisecond and drift
  measured 3.7%. Here a later attempt was VALID, at 1.3%. The gate is unchanged; the test accepts up to three attempts
  if only the last is VALID.

**Round 3 (Sol + Neon re-review).** Both reviewers drove the real `lsr` on synthetic toys:
- **Sol:** detached pilots, all 42 DeepImpact and 44 SPLADE builds and verifications, latency and order sessions on
  both models.
- **Neon:** a SPLADE stub sandbox with an empty query, the seven-hour rule, kill and resume, and read-only cross-checks
  on the real data. The df-table cost matched the Phase 3 `orig_cost` for every Dev, DL19 and DL20 query on both
  models. All 40 real Phase 3 timing files passed the timing check.

Round-2 status:
- **Sol:** R2-01..04 and R2-08..10 fixed; R2-05, R2-06 and R2-07 still failing (R3-01, R3-04, R3-03).
- **Neon:** N-1 and N-3..N-7 fixed; N-2 partial.

| # | Finding | Severity | Fix |
|---|---|---|---|
| Neon R3-1 | On macOS `/usr/bin/time -l` max RSS counts clean mmapped file pages. SPLADE `pf`/`qp` verify (12 GB rinv mapping plus a ≈ 10 GB unpruned grid) could false-abort at 24 GB. Its anonymous footprint is ≈ 12–13 GB | high | **Rust:** `verify` unmaps the rinv while it fits the unpruned grid. **Driver:** record max RSS and peak footprint; enforce the limit on the footprint |
| Sol R3-01 | The build fast path skipped finished chains without comparing them with the current inputs. A changed `pt_counts` row passed `build`; only `verify` caught it | high | Compare each artifact's recorded inputs and config with the current inputs record; refuse on a mismatch |
| Sol R3-02 | A kill during `build` left a staging directory or a half-published bundle that blocked resume | high | **Rust:** `prune build --recover-interrupted` (the `.lsx` is published last and is the commit point); test. **Driver:** passes the flag under its kernel lock |
| Sol R3-03, Neon R3-3 | The RSS gate counted failed commands (`rc != 0`) as coverage. Bench and order were not measured. Bench RSS was merged into `search` | high | `rc == 0` for coverage, any row over the limit aborts, bench and order captured, bench a separate stage |
| Sol R3-04 | `complete.json` bound the nested completion records, but not the timing files and runs behind them | high | Follow nested records to their sources and bind the Phase 3 equivalence TSVs. Batched cleanup: validate once, re-hash each target before deleting it |
| Neon R3-2 | Repeated `stamp-check` calls (≈ 300 MB/s hashing) and quadratic cleanup add ≈ 1.3 h on SPLADE and ≈ 0.7 h on DeepImpact | medium (time) | One stamp check per artifact per stage, the base once per stage, batched cleanup |
| Sol R3-05, Neon R3-6 | Re-running `f32` rewrote its records (new date), which invalidated `complete.json`; every `.trec` was hashed twice | medium | Check before writing, keep valid records, reuse verified hashes |
| Sol R3-06 | The base `.vocab` was not bound by any stamp check | medium | **Rust:** `stamp-check --phase3-only` prints `vocab_sha256`. **Driver:** compares it with the source vocabulary and binds it into sessions |
| Sol R3-07 | A refused `--detach` exited 0 and moved the log symlink | medium | Report success only after the lock is acquired |
| Neon R3-5 | The `a0c` cost target was matched on the config id, not its digest | minor | **Rust:** `cost_targets` also requires an equal `config_sha256` |
| Sol R3-08, Neon R3-4, R3-7 | Relative re-exec path; the `inputs` CLI dropped its cache key; nits | low | As proposed |

Neon's real-scale estimates for the round-2 additions:
- Hashing the rinv once per stage: ≈ 12 s on DeepImpact and ≈ 28 s on SPLADE per stage.
- `qp` retention: under 3 min, under 300 MB.
- Latency revalidation: seconds.
- Without the R3-2 fixes the added overhead is ≈ 0.7 h on DeepImpact and ≈ 1.3 h on SPLADE; with them, ≈ 15–20 min.
- No step's anonymous footprint exceeds 24 GB. The peak is SPLADE `build` at ≈ 16 GB.

The Rust changes pass fmt, clippy and all 281 tests. Sonnet is fixing the driver. The pilot waits for these fixes and
their review.

Sonnet's round-3 fixes:
- The first attempt stopped on the weekly Claude limit, leaving the tree half-edited and the suite failing. The resumed
  run finished all eleven items.
- 154 Python tests pass (2 opt-in skipped).
- The real-binary test passed in 835 s. It now also SIGKILLs a real `lsr prune build` as soon as a staging directory
  appears. The next build reported the leftover it removed and completed the chain.

**Round 4 (Sol + Neon).** Verdicts: Neon GO, Sol NO-GO.

Neon:
- Confirmed R3-1..R3-7 fixed.
- Parsed the real macOS `/usr/bin/time -l` output correctly and recomputed one footprint decision by hand. In a probe
  with a 200 MB clean mapping, max RSS was 261 MB and the footprint 56 MB.
- Recomputed one `check_complete` nested binding by hand.
- Ran a full SPLADE stub sandbox (empty query, `--qsum`, crash and resume) and checked all 454 real Phase 3 timing files
  (0 failures).
- Estimates:
  - hashing overhead ≈ 19 min on DeepImpact and ≈ 34 min on SPLADE, about 4% of the §10 budgets;
  - SPLADE `pf`/`qp` verify peaks at ≈ 12.5–13.5 GB footprint;
  - SPLADE `build` at ≈ 16 GB.

Sol:
- Confirmed R3-01, R3-02, R3-04, R3-05, R3-07 and R3-08 fixed.
- R3-03 and R3-06 still fail inside `timing` (R4-01, R4-04).

| # | Finding | Severity | Fix |
|---|---|---|---|
| Sol R4-01 | The timing plan mixed raw engine max RSS (build `meta.json`, bench reports) into the footprint gate. 3 GB footprints with a 30 GB build max RSS passed `rss-gate` but aborted `timing`; metadata alone could make it OK | high | One decision function over the wrapped-command rows; engine RSS kept for reporting only |
| Sol R4-02 | A failed `timing` froze its INCOMPLETE plan, so a later complete run was refused | high | Freeze only OK plans; failed projections go to audit files; missing measurements are repeated |
| Sol R4-03 | The per-stage stamp memo hid a vocabulary swap made outside the driver; the real DeepImpact top 10 changed | high | The memo stores file identity (dev, inode, size, mtime, ctime), re-checked on reuse and before sealing outputs |
| Sol R4-04, Neon R4-2 | `timing` revalidated the pilot session without the base vocabulary digest | medium | Pass it to `validate_session` |
| Sol R4-05 | `--recover-interrupted` recursively deleted a directory found at a sidecar path (a verified index in Sol's probe). A direct Rust build could write the same output without the driver's lock | medium | **Rust (Opus):** recovery removes only regular sidecar files and staging directories holding exactly the files a build stages; anything else is refused and left intact. Every `prune build` holds an exclusive lock on its output and runs directories. Tests: a directory at a sidecar path, a foreign file in staging, a held lock |
| Sol R4-06 | `complete.json` did not bind the query payloads, or the records of INVALID attempts reported in `latency_attempts.tsv` | medium | Bind both |
| Sol R4-07 | A delayed detached child could start after the launcher had reported NOT STARTED | medium | Parent acknowledgement before the child works |
| Sol R4-08 | Batched cleanup could delete some files before refusing an unrecorded one | low | Check the whole batch first, and re-check each hash before unlinking |
| Neon R4-1, R4-3 | The aggregator re-hashed every `.lsx` (≈ 47 GB on SPLADE); some files were hashed two or three times | low, nit | Hash once |

The Rust changes pass fmt, clippy and all 281 tests.

Sonnet fixed all round-4 findings:
- `rss_verdict` is the single RSS decision over the wrapped-command rows. Engine-reported RSS is kept for reporting only.
- Only OK timing plans are frozen. Failed projections go to `timing_plan.json.attempt-*` audit files.
- `ensure_measured` repeats any missing pilot measurement.
- Stamp records carry file identity `(dev, ino, size, mtime_ns, ctime_ns)`, re-checked on reuse and before every seal.
  Drift exits with status 5 and aborts the stage.
- `complete.json` binds the query inputs and the records of every reported attempt.
- The detach handshake waits for a parent acknowledgement.
- Cleanup batches are atomic.
- The stub mirrors the Rust build lock and the narrower recovery.

Checks:
- 167 Python tests pass (2 opt-in skipped).
- The real-binary test passed in 818 s.
- The `ensure_measured` repeat paths have run only against the stub.

**Round 5 (Sol + Neon).** Verdicts: Neon GO, Sol NO-GO.

Neon:
- Confirmed every round-4 fix.
- Tested macOS inode metadata: reading, mmap, copying, another process mapping the file, `xattr -l` and `mdls` leave
  `(dev, ino, size, mtime, ctime)` unchanged. Only metadata writes (`chmod`, `xattr -w`, `utime`, `link`) change ctime.
  So the identity checks do not false-abort in normal operation; the real Phase 3 bases have kept their ctime since
  Dec 1.
- Estimated the repeat paths on SPLADE: about 6 min and 16 GB for a build, 2 min and 11 GB for a verify, seconds for a
  search or bench.

Sol confirmed R4-01, R4-04 and R4-08 fixed; the others were partial. Its findings, with Neon's nits:

| # | Finding | Severity | Fix |
|---|---|---|---|
| Sol R5-01, Neon R5-2 | RSS coverage accepted any successful row for a stage. An identity-r100 build (no pruned-f32) let `timing` freeze OK. The repeat search used DL19 and the repeat bench one pass with no warm-up | high | Coverage by workload tag (chain build with f32 runs, Dev k=1000 search, timed bench protocol, pruned verify); the repeat runs exactly the missing workload |
| Sol R5-02 | The repeat search rewrote a published output group and removed its record first | medium | Scratch outputs only |
| Sol R5-03 | Search records hashed the query and reference after the search, so a payload replaced mid-search was sealed with the wrong hash (real top document changed) | high | Hash and identify the inputs before launch; re-check before sealing |
| Sol R5-04 | `session-finish` checked fresh identities only; a sidecar changed and restored mid-session passed (real top-k changed) | high | Check against the session-start identities; any change makes the attempt INVALID |
| Sol R5-05 | Repeat-build cleanup used a fixed scratch path and removed a directory under a held build lock | medium | Fresh `mktemp -d` per repeat |
| Sol R5-06 | A slow parent could report a detached launch as started after the child had timed out | medium | The child confirms its start; cancellation is synchronized |
| Sol R5-07 | `valid_now` of an INVALID attempt read files outside `complete.json` | low | Derive INVALID rows from the bound records |
| Neon R5-1, R5-3, R5-4 | `f32` swallowed identity-drift exit 5; `--detach` with `DRY_RUN=1`; `stamp-for` exited 1 on drift | low, nit | As proposed |

Sonnet fixed all of them, each with a test:
- `rss.jsonl` rows carry workload parameters derived from the wrapped argv, and coverage is checked by workload.
- Search inputs are bound before launch (`done bind`, `done write --bound`).
- Sessions record a `start_identity`, checked at finish.
- Repeat builds use `mktemp -d` scratch, and the repeat search writes to scratch only.
- In the detach protocol the child claims the acknowledgement by rename and the parent cancels by renaming it away.
- INVALID attempts are reported from bound records only.

Checks:
- 184 Python tests pass (2 opt-in skipped). I re-ran the suite to confirm.
- The real-binary test passed in 860 s; the full toy bench session ended VALID with start identities checked.
- The repeat paths have run only against the stub.

**Round 6 (Sol + Neon).** Verdicts: Sol GO ("GO for the default pilot under the driver lock"), Neon GO. Both
confirmed every round-5 fix. Neither found anything critical, high or medium beyond R6-01. Neon estimated:
- the round-5 additions cost under 1 min per model on a normal run;
- input hashing takes about 19 min on DeepImpact and 34 min on SPLADE;
- SPLADE verify peaks at about 12.5–13.5 GB footprint and build at about 16 GB;
- no false identity aborts are expected (ctime stays stable on read, mmap and Spotlight).

I fixed the remaining items myself (they were small, so no new delegate), each with a test:

| # | Finding | Severity | Fix |
|---|---|---|---|
| Sol R6-01 | Detach race: a child that renamed the acknowledgement after the parent's wait timed out could still start, while the parent reported "NOT STARTED" | medium | One rename decides. The child claims by `mv ack → started`, and the parent cancels by `mv ack → ack.cancelled`, so exactly one of them succeeds. The grace and kill logic is removed. A test delays the child past the timeout and the parent's cancel: the launch is reported as started |
| Sol R6-02 | The bench RSS workload predicate accepted any k, set, prefault or counters setting | low | Requires k ∈ {10, 1000}, set `train`, `train-first1000.qids`, prefault on, no counters pass. Negative cases: k=1, `--no-prefault`, counters on, Dev queries |
| Sol R6-03 | The repeat verify replaced the published stamps (same bytes, new inode). Resumes also rewrote a byte-identical `dev-full.roster` | low | New `lsr prune verify --no-stamp`: every check runs, nothing is published, and an existing stamp must equal this run's bytes. The repeat verify uses it under `run_rss verify`. A roster with identical bytes is left in place. The driver test asserts every stamp and the roster keep their inode and bytes across all four repeat paths. It fails with the old repeat verify |
| Sol R6-04 | The base `.lsx.vocab` changing during a bench made `session-finish` exit 5 before writing a terminal record, so a later run classified the attempt as abandoned | low | `session-finish` compares the start identities first and seals INVALID with cause `identity`. A drift found by the stamp refresh or the final recheck also seals INVALID(identity) before exiting 5. The driver test rewrites the base vocabulary mid-bench: every attempt has an INVALID(identity) terminal record and none is left open. Without the fix there is no terminal record |
| Neon R6-1 | `check_pt_counts` did not check the column count, so a 2-column SPLADE file would only fail at the full build | low | Every data row must have 3 columns on SPLADE (term, count, qsum) and 2 on DeepImpact. The stub writes qsum only with `--qsum`, like `lsr` |
| Neon R6-2 | The search input binding (`.bind.*`) was not in the EXIT trap, and `FORCE_SEARCH` was dead code | nit | The binding is global and removed by the trap; `FORCE_SEARCH` is removed. A failing `lsx search` leaves no `.bind.*`. Without the trap it does |
| Neon R6-3 | `check_bound_inputs` accepted any JSON with an `identity` map | nit | It requires format `p4-search-bound v1` and exactly this search's input paths (`bound_input_paths`); `done write` checks this first. Wrong-format, partial and other-search bindings are refused |

Checks after round 6:
- 281 Rust tests pass; fmt and clippy (`-D warnings`) are clean.
- `bash -n` and `--self-test` pass.
- 188 Python tests pass under `.venv` (2 opt-in skipped).
- The opt-in real-binary end-to-end test (`P4_REAL_BINARY=1`, `TestRealBinaryEndToEnd`) passes against a freshly rebuilt `target/release/lsr` in 974 s. Kill-and-resume removed the interrupted-build staging leftover; pilot bench round 0 exited 1 and round 1 exited 0; the full toy bench validated (anchor drift 0.0289 <= 0.03). The R6-03 step passed: after dropping the verify rows from `rss.jsonl`, the driver logged `RE-MEASURE verify`, `lsr prune verify --no-stamp` reported `no stamp written`, all six stamps kept their inode and bytes, and verify RSS coverage held. The first attempt failed only because the release binary predated `--no-stamp` (`cargo test` does not rebuild it); the pilot runs from a fresh `cargo build --release`.

### Results data review (Neon, 2026-12-06)

Before the results below were written in, Neon (`gemini-4-neon`, thought level high, read-only) checked the draft
against the tracked TSVs and the raw session files. It audited 1,242 table cells and every prose number, and
recomputed anchor drift from the raw `*.timings.tsv` for all four INVALID attempts and three VALID ones (all matched
`latency_attempts.tsv` and the terminal records).

- **Wrong value (fixed):** one missing mirror flag (DeepImpact k = 10, ρ = 10, `U`); the table generator did not flag
  `U` rows.
- **Scope (fixed):** R1 now says that the MaxScore check covers the 28 `pq` artifacts per model, not `pf` / `qp` /
  `pq-qw`.
- **Overstated or imprecise claims (fixed):** `df` / `a0p5` lying "between" `a0` and `a1` (not at ρ = 75); `am1`
  "barely" changing cost (true for DeepImpact only); bits-per-posting growth attributed to docid gaps alone (on
  DeepImpact, amortized vocabulary metadata is the larger part); the impact-bit range (excluded `a0c`); "the only"
  order effect (DeepImpact `a1` at ρ = 50 is also significant, though small); `df` "approximating" `a1` on SPLADE; the
  `a1` mechanism worded as "every … than any"; `a0` as best speed trade-off (only at Dev RR@10 ≥ 0.30); pid-decile
  flatness (now shown on the cutoff tie set, as the spec defines it); anchor wording in the Limitations.
- **Hypothesis replaced by evidence:** the upper-bound rise under `pq-a0` is attributed to the refit using `pf-a0`,
  which stays ≤ 1.
- Figure-label description and the R7 / R12 captions were made precise; run-log times now use one rounding rule.

## Pilot (spec §10, 2026-12-05)

Both pilots ran detached (`PILOT=1 scripts/phase4_run.sh --detach <model> ptset pt build verify f32 quality equiv bench`)
from a fresh `cargo build --release`, with no other `lsr`/`cargo`/`rustc` process running. Pilot outputs live under the
`-pilot` roots and never enter a table. The numbers below are sanity checks only.

| Stage (wall time) | DeepImpact | SPLADE |
|---|---:|---:|
| ptset + pt | 2 s | 1 s |
| build (pq-a0, pq-a1: 100 → 75 → 50 → 20, identity gate) | 4.7 min | 11.3 min |
| verify (+ keep-set check) | 9.7 min | 20.9 min |
| f32 (DL19, DL20) | 0.7 min | 2.0 min |
| quality (exhaustive k = 1000, DL19 / DL20 / first 1,000 Dev) | 2.6 min | 7.9 min |
| equiv (MaxScore ubdf vs exhaustive, k = 10 and 1000) | 2.9 min | 4.8 min |
| bench (one Train session, k = 10, ρ = 50, first 1,000 `train_tune5k`) | 3.6 min | 17.3 min |
| **Total** | **24 min** | **64 min** |

- **Peak memory (macOS peak footprint, the §4.3 rule):** DeepImpact 5.99 GiB (build), SPLADE 14.56 GiB (build; verify
  7.45 GiB footprint, 18.9 GiB max RSS including mapped index pages). Both are under the 24 GB abort limit. No wrapped
  command exited non-zero.
- **MaxScore equivalence:** 0 mismatches in every report (SPLADE: 36 reports, 16,800 queries checked).
- **Latency sessions:** both VALID on the first attempt; anchor drift 0.0017 (DeepImpact) and 0.0169 (SPLADE), limit 0.03.
- **Timing plans** (frozen by `timing` from the Train pilot): DeepImpact `c629b1e22f06`, projected latency stage 2.33 h,
  SPLADE rule not applied. SPLADE `0442bd72bd71`, projected 10.76 h > 7 h, so the pre-set rule applied (`pq-am1` leaves
  the k = 1000 sessions) → 9.58 h. Pilot RSS decision OK for both.

**Sanity quality (pilot only).** MRR@10 over the 1,000 pilot Dev queries (all judged; computed directly, not through the
aggregator). The unpruned 4-bit base (`kmeans-pt-p2-b4.B128`, Phase 3 run) is shown for reference.

| Model | Arm | ρ = 75 | ρ = 50 | ρ = 20 | base |
|---|---|---:|---:|---:|---:|
| DeepImpact | pq-a0 (size) | 0.2879 | 0.2795 | 0.2505 | 0.3066 |
| DeepImpact | pq-a1 (cost) | 0.2416 | 0.1334 | 0.0933 | |
| SPLADE | pq-a0 (size) | 0.3782 | 0.3801 | 0.3553 | 0.3806 |
| SPLADE | pq-a1 (cost) | 0.3688 | 0.3199 | 0.1812 | |

DL19 / DL20 nDCG@10 (`trec_eval -c -m ndcg_cut.10`) follow the same pattern: DeepImpact pq-a0 0.668 / 0.638 at ρ = 75
down to 0.634 / 0.551 at ρ = 20, pq-a1 0.589 / 0.551 down to 0.313 / 0.276; SPLADE pq-a0 0.726 / 0.739 down to
0.713 / 0.718, pq-a1 0.711 / 0.720 down to 0.449 / 0.381. The pure cost-aware priority `w / (p_t + ε)` removes postings
of the terms queries use most, and quality falls steeply below ρ = 75. This is an expected negative result for the
uncorrected arm; the full run's cost-matched (`a0c`) and mixed arms test whether the cost saving is worth it.

## Results (full run, completed 2026-12-06)

**Sources.** Every number below comes from the tracked summaries:
- `results/phase4/<model>/{prune,space,quality,cost,equiv,latency,latency_attempts,order_sensitivity,diag,coverage,keepset_jaccard}.tsv` (`scripts/phase4_aggregate.py`);
- `results/phase4/significance.tsv` (`scripts/phase4_signif.py`, 26 primary + 102 secondary tests);
- per-query inputs to every test: `results/phase4/<model>/perquery/`.

**Figures** (in `results/phase4/figures/`, `scripts/plot_phase4.py`):
- `pareto-cost.png`, `pareto-bytes.png`, `pareto-latency-k10.png`, `pareto-latency-k1000.png`: Dev tie-aware RR@10
  against mean Dev Σ|I_t|, serialized bytes (MiB) and ms/query. On the cost and bytes plots, the deepest cut of each
  curve is labelled with its actual retained share; line segments are interpolation between measured points only.
- `ub-shift.png`: mean ratio of a term's quantized upper bound after vs before pruning (Train-pt weighted; an emptied
  list counts as 0).
- `retention-df.png`, `retention-pid.png`: retained share by original list length and by passage-id decile.

**Conventions.**
- Quality is tie-aware (expected value over random order within score ties; see the Phase 2 tie-break finding).
  `trec_eval` values are in `quality.tsv` (`trec_rr10`, `trec_ndcg10`).
- All arms are the primary `pq` pipeline (prune raw f32 impacts, refit `kmeans-pt-p2-b4`, B128 fixed width) unless
  marked `pf` (frozen unpruned codebook) or `qp` (quantize, then prune).
- ρ is the share of postings retained, **posting-matched**, not size-matched: equal postings are not equal bytes.
- `a0c` is the `a0` order cut until its Train-pt expected cost equals `a1`'s at the same ρ. It is the same ordering as
  `a0` at a deeper cut, so it retains far fewer postings (R5, R9b).
- "Topics with no results" are queries whose every query term list was emptied; they score 0 under `-c`.

### R1. Exactness: MaxScore ≡ exhaustive

| Model | MaxScore reports | Query checks | Mismatching queries |
|---|---:|---:|---:|
| DeepImpact | 168 | 413,280 | **0** |
| SPLADE-v3 | 168 | 413,280 | **0** |

All 28 `pq` artifacts per model (arms `a0`, `a1`, `df`, `a0p5`, `am1` at five ρ, `a0c` at three), on Dev and the full
200-topic DL19 / DL20 files, at k = 10 and 1000, under the frozen `ubdf` order. The `pf`, `qp` and `pq-qw` artifacts
are evaluated exhaustively only: the pre-registered MaxScore check (spec §3, P6) covers P1 + P1c. The per-query
fixed-point scale exponent differs per artifact (list maxima change with pruning); it is in `equiv.tsv`.

### R2. Retrieval quality

*Dev tie-aware RR@10 (pq pipeline; topics with no results in parentheses when > 0)*

**DeepImpact** (unpruned U = 0.3205)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 0.3115 | 0.3039 | 0.2851 | 0.2595 | 0.2045 |
| `pq-a0c` | – | 0.1665 | 0.1277 | 0.1145 | – |
| `pq-a1` | 0.2463 (4) | 0.1325 (539) | 0.0942 (1872) | 0.0847 (2356) | 0.0789 (2896) |
| `pq-df` | 0.3126 | 0.2810 (3) | 0.2162 (11) | 0.1629 (213) | 0.1014 (1537) |
| `pq-a0p5` | 0.2626 (3) | 0.1813 (20) | 0.1282 (283) | 0.1145 (613) | 0.0965 (1263) |
| `pq-am1` | 0.3202 | 0.1634 (15) | 0.0516 (59) | 0.0212 (114) | 0.0026 (299) |

**SPLADE-v3** (unpruned U = 0.3996)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 0.4004 | 0.3969 | 0.3918 | 0.3803 | 0.3532 |
| `pq-a0c` | – | 0.3505 | 0.2685 | 0.2055 | – |
| `pq-a1` | 0.3802 | 0.3208 | 0.2390 | 0.1843 (20) | 0.0969 (371) |
| `pq-df` | 0.3931 | 0.3585 | 0.2982 | 0.2345 | 0.1476 (34) |
| `pq-a0p5` | 0.3971 | 0.3706 | 0.3103 | 0.2575 | 0.1736 (5) |
| `pq-am1` | 0.3878 | 0.3444 | 0.2644 | 0.1910 | 0.0919 |
| `pq-qw` | – | 0.3944 | – | 0.3630 | – |

*DL19 tie-aware nDCG@10 (pq pipeline; topics with no results in parentheses when > 0)*

**DeepImpact** (unpruned U = 0.6868)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 0.6705 | 0.6708 | 0.6532 | 0.6325 | 0.5379 |
| `pq-a0c` | – | 0.5163 | 0.4002 | 0.3754 | – |
| `pq-a1` | 0.5830 | 0.3434 | 0.3112 (4) | 0.3027 (11) | 0.2864 (16) |
| `pq-df` | 0.6733 | 0.6438 | 0.5314 | 0.4036 | 0.3152 (4) |
| `pq-a0p5` | 0.6218 | 0.4802 | 0.3553 | 0.3381 | 0.3236 |
| `pq-am1` | 0.6832 | 0.3577 | 0.1079 | 0.0194 | 0.0033 |

**SPLADE-v3** (unpruned U = 0.7272)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 0.7263 | 0.7182 | 0.7123 | 0.7131 | 0.6953 |
| `pq-a0c` | – | 0.6951 | 0.6140 | 0.5046 | – |
| `pq-a1` | 0.7111 | 0.6355 | 0.5580 | 0.4463 | 0.1784 |
| `pq-df` | 0.7162 | 0.6884 | 0.6077 | 0.5150 | 0.3272 |
| `pq-a0p5` | 0.7183 | 0.6796 | 0.6486 | 0.5753 | 0.4205 |
| `pq-am1` | 0.7234 | 0.6678 | 0.5242 | 0.3498 | 0.1502 |
| `pq-qw` | – | 0.7346 | – | 0.7012 | – |

*DL20 tie-aware nDCG@10 (pq pipeline; topics with no results in parentheses when > 0)*

**DeepImpact** (unpruned U = 0.6450)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 0.6349 | 0.6274 | 0.5855 | 0.5511 | 0.4553 |
| `pq-a0c` | – | 0.4069 | 0.3226 | 0.2781 | – |
| `pq-a1` | 0.5446 | 0.2978 (1) | 0.2676 (11) | 0.2657 (14) | 0.2430 (19) |
| `pq-df` | 0.6372 | 0.5711 | 0.4869 | 0.3737 | 0.2620 (7) |
| `pq-a0p5` | 0.5524 | 0.4127 | 0.3089 | 0.3006 (2) | 0.2649 (6) |
| `pq-am1` | 0.6449 | 0.3519 | 0.1776 | 0.0530 | 0.0230 (3) |

**SPLADE-v3** (unpruned U = 0.7477)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 0.7392 | 0.7422 | 0.7380 | 0.7179 | 0.6748 |
| `pq-a0c` | – | 0.6743 | 0.5362 | 0.4178 | – |
| `pq-a1` | 0.7206 | 0.6025 | 0.5051 | 0.3730 (1) | 0.2110 (3) |
| `pq-df` | 0.7426 | 0.6978 | 0.5967 | 0.4788 | 0.2797 |
| `pq-a0p5` | 0.7470 | 0.7057 | 0.5943 | 0.5309 | 0.3395 |
| `pq-am1` | 0.7139 | 0.6109 | 0.5458 | 0.4065 | 0.2530 |
| `pq-qw` | – | 0.7486 | – | 0.6506 | – |

- **Size-oriented `a0` degrades gracefully.** SPLADE `pq-a0` keeps Dev RR@10 within 0.008 of unpruned down to ρ = 30
  (0.3918 vs 0.3996) and loses 0.046 at ρ = 10. DeepImpact `pq-a0` loses 0.009 at ρ = 75 and 0.116 at ρ = 10.
- **The cost-aware `a1` collapses fast.** Dev RR@10 at ρ = 50: DeepImpact 0.1325 (539 Dev queries with no results),
  SPLADE 0.3208. At ρ = 10: 0.0789 (2,896 empty) and 0.0969 (371 empty).
- **The df proxy and `a0p5` (w/√p̃) sit between `a0` and `a1`** for ρ ≤ 50 (and on SPLADE Dev at every ρ). At ρ = 75
  they can tie or slightly exceed `a0`: DeepImpact `pq-df` 0.3126 vs 0.3115 on Dev.
- **`am1` (w·p̃) is near-lossless at ρ = 75 on DeepImpact (0.3202 vs 0.3205)** because it first removes postings of
  terms no Train query uses, then falls apart below (0.1634 at ρ = 50).
- **`qw` (SPLADE only)** is close to `a0` at ρ = 50 (0.3944 vs 0.3969) and below it at ρ = 20 (0.3630 vs 0.3803).

### R3. Pre-registered tests

| Model | Contrast | ρ | `pq-a1` | other | Δ (a1 − other) | 95% CI | Holm p |
|---|---|---:|---:|---:|---:|---|---:|
| DeepImpact | matched expected cost (headline) vs `pq-a0c` | 50 | 0.1325 | 0.1665 | -0.0339 | [-0.0402, -0.0278] | 0.0026 |
| DeepImpact | matched expected cost (headline) vs `pq-a0c` | 30 | 0.0942 | 0.1277 | -0.0335 | [-0.0387, -0.0284] | 0.0026 |
| DeepImpact | matched expected cost (headline) vs `pq-a0c` | 20 | 0.0847 | 0.1145 | -0.0298 | [-0.0347, -0.0250] | 0.0026 |
| DeepImpact | matched postings vs `pq-a0` | 75 | 0.2463 | 0.3115 | -0.0652 | [-0.0712, -0.0593] | 0.0026 |
| DeepImpact | matched postings vs `pq-a0` | 50 | 0.1325 | 0.3039 | -0.1714 | [-0.1793, -0.1634] | 0.0026 |
| DeepImpact | matched postings vs `pq-a0` | 30 | 0.0942 | 0.2851 | -0.1908 | [-0.1990, -0.1828] | 0.0026 |
| DeepImpact | matched postings vs `pq-a0` | 20 | 0.0847 | 0.2595 | -0.1748 | [-0.1825, -0.1669] | 0.0026 |
| DeepImpact | matched postings vs `pq-a0` | 10 | 0.0789 | 0.2045 | -0.1256 | [-0.1326, -0.1186] | 0.0026 |
| DeepImpact | query log vs df proxy vs `pq-df` | 75 | 0.2463 | 0.3126 | -0.0663 | [-0.0721, -0.0608] | 0.0026 |
| DeepImpact | query log vs df proxy vs `pq-df` | 50 | 0.1325 | 0.2810 | -0.1484 | [-0.1559, -0.1412] | 0.0026 |
| DeepImpact | query log vs df proxy vs `pq-df` | 30 | 0.0942 | 0.2162 | -0.1219 | [-0.1286, -0.1152] | 0.0026 |
| DeepImpact | query log vs df proxy vs `pq-df` | 20 | 0.0847 | 0.1629 | -0.0782 | [-0.0837, -0.0727] | 0.0026 |
| DeepImpact | query log vs df proxy vs `pq-df` | 10 | 0.0789 | 0.1014 | -0.0226 | [-0.0261, -0.0191] | 0.0026 |
| SPLADE-v3 | matched expected cost (headline) vs `pq-a0c` | 50 | 0.3208 | 0.3505 | -0.0297 | [-0.0370, -0.0226] | 0.0026 |
| SPLADE-v3 | matched expected cost (headline) vs `pq-a0c` | 30 | 0.2390 | 0.2685 | -0.0295 | [-0.0372, -0.0218] | 0.0026 |
| SPLADE-v3 | matched expected cost (headline) vs `pq-a0c` | 20 | 0.1843 | 0.2055 | -0.0212 | [-0.0289, -0.0134] | 0.0026 |
| SPLADE-v3 | matched postings vs `pq-a0` | 75 | 0.3802 | 0.4004 | -0.0202 | [-0.0250, -0.0155] | 0.0026 |
| SPLADE-v3 | matched postings vs `pq-a0` | 50 | 0.3208 | 0.3969 | -0.0761 | [-0.0828, -0.0695] | 0.0026 |
| SPLADE-v3 | matched postings vs `pq-a0` | 30 | 0.2390 | 0.3918 | -0.1528 | [-0.1608, -0.1449] | 0.0026 |
| SPLADE-v3 | matched postings vs `pq-a0` | 20 | 0.1843 | 0.3803 | -0.1960 | [-0.2047, -0.1873] | 0.0026 |
| SPLADE-v3 | matched postings vs `pq-a0` | 10 | 0.0969 | 0.3532 | -0.2564 | [-0.2655, -0.2474] | 0.0026 |
| SPLADE-v3 | query log vs df proxy vs `pq-df` | 75 | 0.3802 | 0.3931 | -0.0130 | [-0.0176, -0.0084] | 0.0026 |
| SPLADE-v3 | query log vs df proxy vs `pq-df` | 50 | 0.3208 | 0.3585 | -0.0377 | [-0.0440, -0.0315] | 0.0026 |
| SPLADE-v3 | query log vs df proxy vs `pq-df` | 30 | 0.2390 | 0.2982 | -0.0592 | [-0.0656, -0.0526] | 0.0026 |
| SPLADE-v3 | query log vs df proxy vs `pq-df` | 20 | 0.1843 | 0.2345 | -0.0502 | [-0.0564, -0.0439] | 0.0026 |
| SPLADE-v3 | query log vs df proxy vs `pq-df` | 10 | 0.0969 | 0.1476 | -0.0508 | [-0.0562, -0.0454] | 0.0026 |

**All 26 primary tests reject in favour of the comparator: `pq-a1` is significantly worse in every contrast.** The
Holm p of 0.0026 is the floor for 10,000 permutations over 26 tests (raw p = 1/10,001 for every test). The headline
contrast (matched Train-pt expected cost) costs `a1` 0.030–0.034 Dev RR@10 on DeepImpact and 0.021–0.030 on SPLADE,
although `a0c` retains only 8–19% as many postings as `a1` (R9b).

Secondary family (exploratory), summarized; every row is in `significance.tsv`:

| Model | Label | Set | Tests | Rejected (Holm 0.05) | Δ range |
|---|---|---|---:|---:|---|
| DeepImpact | matched expected cost (headline) (DL) | dl19 | 3 | 1 | -0.1729 … -0.0727 |
| DeepImpact | matched expected cost (headline) (DL) | dl20 | 3 | 0 | -0.1091 … -0.0123 |
| DeepImpact | matched postings (DL) | dl19 | 5 | 4 | -0.3419 … -0.0876 |
| DeepImpact | matched postings (DL) | dl20 | 5 | 5 | -0.3296 … -0.0904 |
| DeepImpact | query log vs df proxy (DL) | dl19 | 5 | 2 | -0.3004 … -0.0288 |
| DeepImpact | query log vs df proxy (DL) | dl20 | 5 | 3 | -0.2733 … -0.0190 |
| DeepImpact | a0p5 vs a0 | dev | 5 | 5 | -0.1569 … -0.0489 |
| DeepImpact | am1 vs a0 | dev | 5 | 5 | -0.2383 … +0.0087 |
| DeepImpact | refit effect (a0) | dev | 5 | 1 | -0.0019 … +0.0050 |
| DeepImpact | order effect (a0) | dev | 2 | 0 | -0.0013 … +0.0000 |
| DeepImpact | refit effect (a1) | dev | 5 | 3 | -0.0007 … +0.0074 |
| DeepImpact | order effect (a1) | dev | 2 | 1 | -0.0046 … -0.0002 |
| SPLADE-v3 | matched expected cost (headline) (DL) | dl19 | 3 | 0 | -0.0596 … -0.0560 |
| SPLADE-v3 | matched expected cost (headline) (DL) | dl20 | 3 | 0 | -0.0718 … -0.0311 |
| SPLADE-v3 | matched postings (DL) | dl19 | 5 | 3 | -0.5169 … -0.0152 |
| SPLADE-v3 | matched postings (DL) | dl20 | 5 | 4 | -0.4638 … -0.0185 |
| SPLADE-v3 | query log vs df proxy (DL) | dl19 | 5 | 1 | -0.1488 … -0.0051 |
| SPLADE-v3 | query log vs df proxy (DL) | dl20 | 5 | 2 | -0.1058 … -0.0220 |
| SPLADE-v3 | a0p5 vs a0 | dev | 5 | 4 | -0.1796 … -0.0033 |
| SPLADE-v3 | am1 vs a0 | dev | 5 | 5 | -0.2613 … -0.0126 |
| SPLADE-v3 | qw vs a0 | dev | 2 | 1 | -0.0174 … -0.0025 |
| SPLADE-v3 | refit effect (a0) | dev | 5 | 0 | -0.0011 … +0.0022 |
| SPLADE-v3 | order effect (a0) | dev | 2 | 0 | -0.0009 … +0.0002 |
| SPLADE-v3 | refit effect (a1) | dev | 5 | 0 | -0.0005 … +0.0019 |
| SPLADE-v3 | order effect (a1) | dev | 2 | 2 | -0.0160 … -0.0141 |

- **DL19 / DL20** (43 / 54 judged queries) point the same way: every `a1` − comparator difference on DL is negative.
  Fewer survive Holm because of low power.
- **Refit (`pq` vs `pf`)** changes Dev RR@10 by at most 0.0074. On SPLADE no refit test rejects. On DeepImpact the refit
  helps `a1` at ρ ≤ 30 (+0.0045 to +0.0074) and `a0` at ρ = 10 (+0.0050).
- **Order (`qp` vs `pf`)**: selecting on quantized values barely changes `a0` (|Δ| ≤ 0.0013, no rejection). For `a1` it
  hurts SPLADE (−0.0160 at ρ = 50, −0.0141 at ρ = 20) and DeepImpact at ρ = 50 (−0.0046). See R8 for keep-set overlap.
- **`am1`, `a0p5`, `qw` vs `a0`**: the only contrast where an alternative arm beats `a0` significantly is DeepImpact
  `am1` at ρ = 75 (+0.0087); every other one is negative.

### R4. Query cost Σ|I_t|

Mean over queries of Σ_{t∈q} |I_t|, as a ratio to the unpruned index. Cells: Dev (all 6,980 queries) / held-out Train
(`train_tune5k`, never used to estimate p̃).

**DeepImpact** (unpruned mean Σ|I_t|: Dev 3,975,346, held-out Train 4,005,106)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 0.2207 / 0.2244 | 0.1068 / 0.1099 | 0.0459 / 0.0486 | 0.0211 / 0.0231 | 0.0060 / 0.0067 |
| `pq-a0c` | – | 0.0029 / 0.0032 | 0.0010 / 0.0011 | 0.0006 / 0.0007 | – |
| `pq-a1` | 0.0221 / 0.0212 | 0.0021 / 0.0015 | 0.0003 / 0.0003 | 0.0002 / 0.0002 | 0.0001 / 0.0001 |
| `pq-df` | 0.2498 / 0.2502 | 0.0467 / 0.0477 | 0.0090 / 0.0090 | 0.0027 / 0.0027 | 0.0004 / 0.0004 |
| `pq-a0p5` | 0.0266 / 0.0257 | 0.0042 / 0.0036 | 0.0012 / 0.0009 | 0.0006 / 0.0005 | 0.0002 / 0.0002 |
| `pq-am1` | 1.0000 / 1.0000 | 0.9980 / 0.9984 | 0.9826 / 0.9837 | 0.9571 / 0.9588 | 0.8689 / 0.8695 |

**SPLADE-v3** (unpruned mean Σ|I_t|: Dev 10,310,869, held-out Train 10,222,296)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 0.7890 / 0.7903 | 0.5512 / 0.5537 | 0.3296 / 0.3324 | 0.2058 / 0.2084 | 0.0844 / 0.0861 |
| `pq-a0c` | – | 0.0805 / 0.0822 | 0.0208 / 0.0213 | 0.0083 / 0.0085 | – |
| `pq-a1` | 0.3124 / 0.3131 | 0.0787 / 0.0790 | 0.0202 / 0.0202 | 0.0080 / 0.0080 | 0.0019 / 0.0019 |
| `pq-df` | 0.4665 / 0.4684 | 0.1546 / 0.1575 | 0.0397 / 0.0406 | 0.0150 / 0.0155 | 0.0034 / 0.0035 |
| `pq-a0p5` | 0.4968 / 0.4985 | 0.1552 / 0.1563 | 0.0415 / 0.0418 | 0.0165 / 0.0165 | 0.0040 / 0.0040 |
| `pq-am1` | 0.9745 / 0.9747 | 0.8985 / 0.8991 | 0.7596 / 0.7610 | 0.6369 / 0.6389 | 0.4463 / 0.4491 |
| `pq-qw` | – | 0.4694 / 0.4750 | – | 0.1418 / 0.1445 | – |

- **The optimized quantity transfers.** Dev and held-out Train ratios agree to within 0.006 for every arm and ρ, so the
  Train-pt cost model is not overfitted to its own queries.
- **DeepImpact's `a0` already cuts cost by 78% at ρ = 75** (ratio 0.2207): its most frequent query terms carry low
  impacts, so impact-first pruning strips most postings from their long lists (it empties no Dev query term list down
  to ρ = 30). On SPLADE the same cut saves 21% (0.7890).
- **`a1` cuts cost far more at the same posting budget** (DeepImpact 0.0221, SPLADE 0.3124 at ρ = 75), which is what it
  optimizes; R2–R3 show what that costs.
- **`am1` barely changes cost on DeepImpact** (≥ 0.869): it first prunes terms no Train query uses. On SPLADE, where
  almost every term occurs in some Train query, it soon thins query-term lists too (0.446 at ρ = 10).

### R5. Serialized size

Cells: MiB · bits per **original** posting · byte ratio to `pq-a0` at the same ρ. `match_space_report` is true for every
artifact (serialized bytes equal the space report).

**DeepImpact** (unpruned: 1082.9 MiB, 14.46 bits/posting, 628,412,654 postings)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 917.9 · 12.25 · ×1.000 | 715.1 · 9.55 · ×1.000 | 517.4 · 6.91 · ×1.000 | 402.5 · 5.37 · ×1.000 | 273.6 · 3.65 · ×1.000 |
| `pq-a0c` | – | 226.8 · 3.03 · ×0.317 | 186.1 · 2.48 · ×0.360 | 171.6 · 2.29 · ×0.426 | – |
| `pq-a1` | 871.9 · 11.64 · ×0.950 | 597.9 · 7.98 · ×0.836 | 428.4 · 5.72 · ×0.828 | 351.6 · 4.69 · ×0.874 | 267.1 · 3.57 · ×0.976 |
| `pq-df` | 946.3 · 12.63 · ×1.031 | 741.0 · 9.89 · ×1.036 | 532.4 · 7.11 · ×1.029 | 413.9 · 5.52 · ×1.028 | 281.9 · 3.76 · ×1.030 |
| `pq-am1` | 931.6 · 12.44 · ×1.015 | 590.8 · 7.89 · ×0.826 | 364.9 · 4.87 · ×0.705 | 262.5 · 3.50 · ×0.652 | 169.4 · 2.26 · ×0.619 |

**SPLADE-v3** (unpruned: 2506.8 MiB, 14.01 bits/posting, 1,500,950,638 postings)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 1929.2 · 10.78 · ×1.000 | 1332.9 · 7.45 · ×1.000 | 837.1 · 4.68 · ×1.000 | 579.9 · 3.24 · ×1.000 | 310.4 · 1.73 · ×1.000 |
| `pq-a0c` | – | 300.5 · 1.68 · ×0.225 | 115.4 · 0.65 · ×0.138 | 61.2 · 0.34 · ×0.105 | – |
| `pq-a1` | 1979.3 · 11.06 · ×1.026 | 1386.7 · 7.75 · ×1.040 | 877.1 · 4.90 · ×1.048 | 606.6 · 3.39 · ×1.046 | 320.3 · 1.79 · ×1.032 |
| `pq-df` | 1978.9 · 11.06 · ×1.026 | 1396.2 · 7.80 · ×1.047 | 886.6 · 4.96 · ×1.059 | 614.4 · 3.43 · ×1.059 | 325.4 · 1.82 · ×1.048 |
| `pq-am1` | 1833.8 · 10.25 · ×0.951 | 1199.3 · 6.70 · ×0.900 | 710.6 · 3.97 · ×0.849 | 472.2 · 2.64 · ×0.814 | 235.7 · 1.32 · ×0.759 |

- **Equal postings are not equal bytes.** Docid gaps differ by arm: at ρ = 50, DeepImpact `a1` is 16% smaller than
  `a0` (×0.836) while SPLADE `a1` is 4% larger (×1.040).
- **Bits per retained posting rise as lists thin**: DeepImpact `pq-a0` goes from 14.46 (unpruned) to 36.52 at ρ = 10,
  SPLADE `pq-a0` from 14.01 to 17.35. On SPLADE almost all of it is docid gaps (+3.27 bits). On DeepImpact docid gaps add
  +8.28, but fixed metadata over its 3.5 M-term vocabulary (lexicon, vocab, codebook map) amortized over fewer postings
  adds +10.48 and the chunk directory +3.16. Impact bits stay at 4.00–4.17 for the posting-matched arms and reach 4.34
  for DeepImpact `a0c`. Values are in `space.tsv`.
- **At matched expected cost, `a0c` is much smaller than `a1`**: `a1` takes 2.05–2.64× the bytes of `a0c` on
  DeepImpact and 4.61–9.92× on SPLADE (ρ = 50, 30, 20).

### R6. Latency

Single thread, B128 fixed width, `ubdf`, mean of the two mirrored run means; ratio to the unpruned base `U` timed in
the same session. DeepImpact uses the full Dev Small set; SPLADE the fixed 1,000-query Dev subset of Phase 3. Medians,
p95 and p99 are in `latency.tsv`. SPLADE `pq-am1` is not timed at k = 1000: the timing plan frozen from the pilot
projected the SPLADE latency stage at 10.76 h > 7 h, so the pre-set rule dropped it.

**DeepImpact, k = 10** (full, 6980 queries)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `U` | 2.255 | 2.248 | 2.239 | 2.232 | 2.370 † |
| `pq-a0` | 1.640 (0.727) | 1.061 (0.472) | 0.618 (0.276) | 0.355 (0.159) † | 0.138 (0.058) † |
| `pq-a0c` | – | 0.068 (0.030) † | 0.035 (0.016) † | 0.025 (0.011) † | – |
| `pq-a1` | 0.387 (0.172) | 0.041 (0.018) | 0.013 (0.006) † | 0.007 (0.003) † | 0.006 (0.003) † |
| `pq-df` | 1.638 (0.726) | 0.700 (0.311) | 0.194 (0.087) | 0.070 (0.031) † | 0.015 (0.006) † |
| `pq-am1` | 2.256 (1.001) | 3.496 (1.555) | 5.035 (2.249) | 6.245 (2.798) | 9.116 (3.846) † |

**DeepImpact, k = 1000** (full, 6980 queries)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `U` | 9.550 | 9.565 | 9.509 | 9.992 | 9.877 |
| `pq-a0` | 5.301 (0.555) | 3.175 (0.332) | 1.758 (0.185) | 1.113 (0.111) † | 0.436 (0.044) |
| `pq-a0c` | – | 0.263 (0.028) | 0.141 (0.015) † | 0.111 (0.011) | – |
| `pq-a1` | 1.057 (0.111) | 0.181 (0.019) | 0.055 (0.006) | 0.037 (0.004) | 0.024 (0.002) † |
| `pq-df` | 5.531 (0.579) | 1.903 (0.199) | 0.567 (0.060) | 0.252 (0.025) † | 0.068 (0.007) |
| `pq-am1` | 9.705 (1.016) † | 9.979 (1.043) | 10.840 (1.140) | 12.238 (1.225) | 14.141 (1.432) |

**SPLADE-v3, k = 10** (subset, 1000 queries)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `U` | 27.733 | 27.414 | 27.552 | 27.560 | 27.487 |
| `pq-a0` | 22.566 (0.814) | 16.578 (0.605) | 11.466 (0.416) | 8.403 (0.305) | 4.569 (0.166) |
| `pq-a0c` | – | 4.433 (0.162) | 1.526 (0.055) | 0.717 (0.026) | – |
| `pq-a1` | 14.299 (0.516) | 3.907 (0.143) | 0.991 (0.036) | 0.383 (0.014) | 0.100 (0.004) |
| `pq-df` | 19.124 (0.690) | 8.206 (0.299) | 2.359 (0.086) | 0.869 (0.032) | 0.196 (0.007) |
| `pq-am1` | 26.884 (0.969) | 25.722 (0.938) | 23.827 (0.865) | 21.335 (0.774) | 14.720 (0.536) |

**SPLADE-v3, k = 1000** (subset, 1000 queries)

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `U` | 72.066 | 72.216 | 72.296 | 72.018 | 72.005 |
| `pq-a0` | 59.231 (0.822) | 44.938 (0.622) † | 29.732 (0.411) | 20.605 (0.286) | 10.266 (0.143) |
| `pq-a0c` | – | 9.934 (0.138) | 3.249 (0.045) | 1.667 (0.023) | – |
| `pq-a1` | 31.747 (0.441) | 8.851 (0.123) | 2.381 (0.033) | 1.080 (0.015) | 0.381 (0.005) |
| `pq-df` | 44.413 (0.616) | 17.554 (0.243) | 5.192 (0.072) | 2.088 (0.029) | 0.605 (0.008) |
| `pq-am1` | – | – | – | – | – |

† mirror flag: the two runs of the arm differ by more than 3% (reported, not a gate).

- **Latency follows Σ|I_t|.** `a1` is the fastest arm at every ρ (DeepImpact k = 10: 0.172× U at ρ = 75; SPLADE:
  0.516×), and `a0c` is close to `a1` at matched cost (SPLADE k = 10, ρ = 50: 4.433 vs 3.907 ms).
- **On SPLADE, `a0` at a deeper cut comes close to `a1`'s speed with higher quality.** `pq-a0` at ρ = 10 runs in
  4.569 ms (k = 10) at Dev RR@10 0.3532; `pq-a1` at ρ = 50 runs in 3.907 ms at 0.3208. At matched expected cost `a0c`
  is 1.13–1.87× slower than `a1` on SPLADE (k = 10) and 1.66–3.52× on DeepImpact, where both run in under 0.07 ms.
- **`am1` makes MaxScore slower than the unpruned index on DeepImpact**: 3.846× U at ρ = 10, k = 10 (9.116 ms), and
  1.432× at k = 1000. See R7.
- **Mirror flags (†)**: 17 of 56 DeepImpact rows and 1 of 51 SPLADE rows. 13 of the 17 DeepImpact flags are on arms
  below 0.4 ms/query, where 3% is a few microseconds; the largest above that is `pq-a0` at k = 1000, ρ = 20 (18.7%).

### R7. Why `am1` is slower on DeepImpact: MaxScore work

Per-query means over all 6,980 Dev queries at k = 10, from the 12-thread `--count` runs (not the timed sessions).

| Model | Artifact | Σ|I_t| | essential postings | candidates scored | docid blocks | final ne/n |
|---|---|---:|---:|---:|---:|---:|
| DeepImpact | `U` | 3,975,346 | 180,429 | 177,168 | 3,551 | 0.549 |
| DeepImpact | `pq-a0-r050` | 424,570 | 68,746 | 67,481 | 1,424 | 0.472 |
| DeepImpact | `pq-a0-r010` | 23,879 | 7,256 | 7,204 | 150 | 0.260 |
| DeepImpact | `pq-a1-r050` | 8,329 | 3,342 | 3,332 | 45 | 0.153 |
| DeepImpact | `pq-a1-r010` | 479 | 418 | 418 | 4 | 0.038 |
| DeepImpact | `pq-am1-r050` | 3,967,201 | 377,388 | 373,891 | 5,566 | 0.499 |
| DeepImpact | `pq-am1-r010` | 3,454,200 | 1,282,717 | 1,281,228 | 13,472 | 0.302 |
| SPLADE-v3 | `U` | 10,310,869 | 1,294,166 | 946,850 | 23,868 | 0.761 |
| SPLADE-v3 | `pq-a0-r050` | 5,683,723 | 717,188 | 556,896 | 14,377 | 0.747 |
| SPLADE-v3 | `pq-a0-r010` | 870,288 | 169,792 | 149,495 | 3,452 | 0.628 |
| SPLADE-v3 | `pq-a1-r050` | 811,692 | 176,194 | 157,715 | 3,296 | 0.596 |
| SPLADE-v3 | `pq-a1-r010` | 19,962 | 7,300 | 7,213 | 130 | 0.421 |
| SPLADE-v3 | `pq-am1-r050` | 9,264,332 | 1,194,451 | 888,980 | 23,009 | 0.712 |
| SPLADE-v3 | `pq-am1-r010` | 4,601,510 | 647,090 | 550,045 | 13,765 | 0.542 |

On DeepImpact, `pq-am1-r010` scores 7.2× as many candidates per query as the unpruned index (1,281,228 vs 177,168)
while Σ|I_t| falls only 13%. `am1` removes the postings of rarely queried terms first. Those are the selective,
high-impact postings that let MaxScore raise its top-k threshold early, so more of the long, low-impact lists of
frequent terms stay essential (final ne/n 0.302). On SPLADE the same arm still removes work from frequent terms
(Σ|I_t| −55% at ρ = 10), so it remains faster than U.

### R8. Ordering ablation: keep-set overlap of `qp` vs `pf`

| Model | Arm | ρ | Jaccard |
|---|---|---:|---:|
| DeepImpact | `a0` | 50 | 0.9658 |
| DeepImpact | `a0` | 20 | 0.9560 |
| DeepImpact | `a1` | 50 | 0.9695 |
| DeepImpact | `a1` | 20 | 0.9678 |
| SPLADE-v3 | `a0` | 50 | 0.9347 |
| SPLADE-v3 | `a0` | 20 | 0.9439 |
| SPLADE-v3 | `a1` | 50 | 0.8522 |
| SPLADE-v3 | `a1` | 20 | 0.8256 |

Selecting on 4-bit reconstructed values instead of raw f32 gives a Jaccard distance of 0.03–0.07 to the f32 keep set
for `a0` and DeepImpact `a1`, and 0.15–0.17 for SPLADE `a1`. SPLADE `a1` is also the only case with a large order effect on quality (−0.014 to −0.016; DeepImpact `a1` at ρ = 50
is −0.0046, R3).

### R9. Pruning diagnostics

Cells: emptied lists / emptied documents / share of postings tied at the cutoff priority / share of retained postings
coded by a per-term codebook.

**DeepImpact**

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 4,384 / 0 / 1.34% / 0.881 | 10,089 / 0 / 1.40% / 0.821 | 35,168 / 0 / 0.80% / 0.701 | 86,110 / 101 / 0.56% / 0.565 | 292,706 / 28,983 / 0.28% / 0.284 |
| `pq-a0c` | – | 506,261 / 189,433 / 0.18% / 0.160 | 859,864 / 837,033 / 0.12% / 0.066 | 1,049,577 / 1,349,850 / 0.09% / 0.043 | – |
| `pq-a1` | 77 / 0 / 0.00% / 0.881 | 1,551 / 0 / 0.03% / 0.814 | 8,557 / 113 / 0.04% / 0.711 | 12,667 / 3,268 / 0.79% / 0.609 | 27,107 / 122,104 / 0.34% / 0.327 |
| `pq-df` | 0 / 0 / 0.01% / 0.881 | 60 / 0 / 0.00% / 0.822 | 354 / 8 / 0.00% / 0.702 | 1,209 / 1,226 / 0.00% / 0.548 | 4,826 / 133,202 / 0.00% / 0.021 |
| `pq-am1` | 11,367 / 0 / 0.56% / 0.882 | 3,490,609 / 13 / 0.05% / 0.976 | 3,510,924 / 80 / 0.01% / 0.994 | 3,512,636 / 485 / 0.01% / 0.996 | 3,513,701 / 8,174 / 0.00% / 0.999 |

**SPLADE-v3**

| Arm | ρ = 75 | ρ = 50 | ρ = 30 | ρ = 20 | ρ = 10 |
|---|---:|---:|---:|---:|---:|
| `pq-a0` | 26 / 0 / 0.01% / 0.987 | 70 / 0 / 0.03% / 0.977 | 144 / 0 / 0.02% / 0.955 | 232 / 0 / 0.01% / 0.927 | 507 / 65 / 0.01% / 0.847 |
| `pq-a0c` | – | 528 / 92 / 0.01% / 0.842 | 1,491 / 34,082 / 0.00% / 0.583 | 2,817 / 509,483 / 0.00% / 0.350 | – |
| `pq-a1` | 11 / 0 / 0.00% / 0.989 | 234 / 0 / 0.00% / 0.983 | 1,120 / 13 / 0.00% / 0.970 | 2,077 / 229 / 0.00% / 0.952 | 4,161 / 13,501 / 0.00% / 0.875 |
| `pq-df` | 0 / 0 / 0.00% / 0.989 | 25 / 0 / 0.00% / 0.983 | 220 / 3 / 0.00% / 0.970 | 827 / 86 / 0.00% / 0.952 | 2,692 / 7,637 / 0.00% / 0.883 |
| `pq-am1` | 11,632 / 0 / 0.00% / 0.994 | 20,105 / 0 / 0.00% / 0.996 | 24,258 / 0 / 0.00% / 0.997 | 25,836 / 0 / 0.00% / 0.997 | 27,058 / 21 / 0.00% / 0.996 |

*Cost-matched baseline vs `a1`: retained postings and Train-pt retained-cost ratio*

| Model | ρ | `pq-a1` retained postings | `pq-a0c` retained postings | `a0c`/`a1` postings | train-pt cost ratio a1 / a0c |
|---|---:|---:|---:|---:|---|
| DeepImpact | 50 | 314,206,327 | 42,825,587 | 0.136 | 0.00334 / 0.00334 |
| DeepImpact | 30 | 188,523,796 | 27,225,358 | 0.144 | 0.00123 / 0.00123 |
| DeepImpact | 20 | 125,682,530 | 22,191,886 | 0.177 | 0.00077 / 0.00077 |
| SPLADE-v3 | 50 | 750,475,319 | 144,802,157 | 0.193 | 0.08376 / 0.08376 |
| SPLADE-v3 | 30 | 450,285,191 | 50,523,953 | 0.112 | 0.02179 / 0.02179 |
| SPLADE-v3 | 20 | 300,190,127 | 25,242,029 | 0.084 | 0.00865 / 0.00865 |

- **`a1` empties the lists of frequently queried terms.** On SPLADE at ρ = 50, 6,955 of 6,980 Dev queries lose at
  least one query term's entire list (6,980 at ρ ≤ 30); on DeepImpact, 6,233 already at ρ = 75 (`diag.tsv`,
  `dev_queries_with_newly_empty`). Under `a0`, SPLADE loses no Dev query term list until ρ = 10 (7 queries).
- **Train-pt weighted upper bounds** (`ub-shift.png`): `a1` cuts them to 0.14 (DeepImpact) and 0.13 (SPLADE) of their
  unpruned value at ρ = 10. Under `pq-a0` and `pq-a0c` they rise slightly (1.00–1.14). The refit causes this: with the
  frozen codebook, `pf-a0` stays at or below 1 (DeepImpact 0.914–1.000, SPLADE 1.000), so the refit codebook places its
  top level higher once the low values are gone.
- **The hash tie-break matters mostly for DeepImpact's integer weights** (tie share up to 1.40% for `a0`). Where the
  cutoff tie set is large, its retention by pid decile is flat, which is what the hash is for: DeepImpact `pq-a0` at
  ρ = 50 (8.81 M tied postings) 0.0659–0.0669, SPLADE `pq-a0` at ρ = 10 (138,735) 0.2535–0.2624
  (`tie_pid_decile*` in `prune.tsv`). Overall retention by pid decile stays within 0.017 of ρ/100 for these arms
  (`retention-pid.png` shows ρ = 50).
- **Per-term codebooks recede as lists shrink** (the hybrid rule `df ≥ 256·2^b`): DeepImpact `pq-df` at ρ = 10 codes
  only 2.1% of retained postings with per-term codebooks.

### R10. Query-log coverage

| Model | Set | term occurrences | share with n_t = 0 | share with n_t ≤ 1 |
|---|---|---:|---:|---:|
| DeepImpact | dev | 29,144 | 8.84% | 12.97% |
| DeepImpact | dl19 | 821 | 9.26% | 12.30% |
| DeepImpact | dl20 | 832 | 7.81% | 12.38% |
| SPLADE-v3 | dev | 170,951 | 0.32% | 0.73% |
| SPLADE-v3 | dl19 | 4,892 | 0.31% | 0.57% |
| SPLADE-v3 | dl20 | 4,889 | 0.39% | 0.78% |

DeepImpact: Spearman(p̃_t, df_t) = 0.172; Spearman(train-pt n_t, Dev term frequency) = 0.262.

SPLADE-v3: Spearman(p̃_t, df_t) = 0.905; Spearman(train-pt n_t, Dev term frequency) = 0.804.

DeepImpact's p̃_t is almost unrelated to df (Spearman 0.172), and 8.8% of Dev query term occurrences never appear in
the Train-pt sample (44,966 Train queries: 50,000 drawn, minus the 5,000 held-out
`train_tune5k` queries and 34 whose text matches an evaluation query); SPLADE's expanded query vocabulary is covered almost completely and tracks df closely (0.905).
That is why `df` is much closer to `a1` on SPLADE than on DeepImpact, though not close: at ρ = 50 SPLADE `pq-df`
still has 2.0× `a1`'s Dev Σ|I_t| and 2.1× its k = 10 latency.

### R11. Latency validity and the thin-chassis laptop

| Model | kind | k | ρ | attempt | status | anchor drift |
|---|---|---:|---:|---:|---|---:|
| DeepImpact | latency | 10 | 10 | 1 | VALID | 0.76% |
| DeepImpact | latency | 10 | 20 | 1 | VALID | 0.66% |
| DeepImpact | latency | 10 | 30 | 1 | VALID | 1.69% |
| DeepImpact | latency | 10 | 50 | 1 | VALID | 0.26% |
| DeepImpact | latency | 10 | 75 | 1 | VALID | 0.39% |
| DeepImpact | latency | 1000 | 10 | 1 | VALID | 0.13% |
| DeepImpact | latency | 1000 | 20 | 1 | VALID | 0.51% |
| DeepImpact | latency | 1000 | 30 | 1 | VALID | 0.35% |
| DeepImpact | latency | 1000 | 50 | 1 | INVALID | 5.66% |
| DeepImpact | latency | 1000 | 50 | 2 | VALID | 0.10% |
| DeepImpact | latency | 1000 | 75 | 1 | INVALID | 4.63% |
| DeepImpact | latency | 1000 | 75 | 2 | VALID | 0.53% |
| DeepImpact | order | 10 | 20 | 1 | VALID | – |
| DeepImpact | order | 1000 | 20 | 1 | VALID | – |
| SPLADE-v3 | latency | 10 | 10 | 1 | VALID | 0.00% |
| SPLADE-v3 | latency | 10 | 20 | 1 | INVALID | 10.45% |
| SPLADE-v3 | latency | 10 | 20 | 2 | INVALID | 4.51% |
| SPLADE-v3 | latency | 10 | 20 | 3 | VALID | 0.22% |
| SPLADE-v3 | latency | 10 | 30 | 1 | VALID | 0.09% |
| SPLADE-v3 | latency | 10 | 50 | 1 | VALID | 0.71% |
| SPLADE-v3 | latency | 10 | 75 | 1 | VALID | 0.14% |
| SPLADE-v3 | latency | 1000 | 10 | 1 | VALID | 0.88% |
| SPLADE-v3 | latency | 1000 | 20 | 1 | VALID | 0.53% |
| SPLADE-v3 | latency | 1000 | 30 | 1 | VALID | 0.70% |
| SPLADE-v3 | latency | 1000 | 50 | 1 | VALID | 1.52% |
| SPLADE-v3 | latency | 1000 | 75 | 1 | VALID | 2.31% |
| SPLADE-v3 | order | 10 | 20 | 1 | VALID | – |
| SPLADE-v3 | order | 1000 | 20 | 1 | VALID | – |

Order sensitivity (spec §6.3, footnote; changes nothing): `pq-a1-r020`, first 1,000 `train_tune5k` queries, so the
ms/query differ from R6's Dev values.

| Model | k | `ub` | `df` | `ubdf` (frozen) |
|---|---:|---:|---:|---:|
| DeepImpact | 10 | 0.0078 (1.053) | 0.0072 (0.972) | 0.0074 (1.000) |
| DeepImpact | 1000 | 0.0337 (0.963) | 0.0345 (0.984) | 0.0350 (1.000) |
| SPLADE-v3 | 10 | 0.4433 (1.208) | 0.4948 (1.348) | 0.3670 (1.000) |
| SPLADE-v3 | 1000 | 1.0862 (1.053) | 1.1614 (1.126) | 1.0315 (1.000) |

### Findings

1. **Negative headline: cost-aware static pruning (`w / p̃_t`) does not pay off.** At matched Train-pt expected cost it
   loses 0.021–0.034 Dev RR@10 to plain impact-first pruning on both models (6/6 primary tests, Holm p = 0.0026). The
   impact-first index at that cost is also 2.05–9.92× smaller in bytes; it is 1.13–3.52× slower at k = 10, at
   absolute latencies of 0.025–4.4 ms.
2. **Why:** the `1/p̃_t` factor penalizes popular query terms so heavily that even their high-impact postings become
   cheaper to remove than moderate postings of rare terms, so `a1` empties the lists that queries need (R9) instead of
   thinning all lists.
3. **The query log adds nothing over df either**: `a1` loses to the df proxy in 10/10 primary tests.
4. **Impact-first `a0` (with `a0c` as its deeper cuts) is the best size trade-off everywhere and the best speed
   trade-off at usable quality** (SPLADE Dev RR@10 ≥ 0.30): ρ = 30 keeps Dev RR@10 within 0.008 of unpruned at 33% of
   the bytes and 0.42× the k = 10 latency. Below RR@10 0.30, `pq-df` and `pq-a1` sit slightly above the `a0c` latency
   curve.
5. **Negative result for `am1` (w·p̃)**: size pruning that spares popular terms slows MaxScore on DeepImpact by up to
   3.8×, because it strips the selective postings that drive dynamic pruning (R7).
6. **Pipeline details are second-order**: refit vs frozen codebook moves RR@10 by < 0.008; pruning before vs after
   quantization has a large effect only for SPLADE `a1` (−0.014 to −0.016).

### Limitations

- **Thermal behaviour of the test machine.** All timings come from a 15-inch MacBook Pro (2018/2019, Intel i9-8950HK,
  6 cores, 96 W adapter), run in clamshell mode with two external displays (which likely keep the discrete GPU powered; it
  shares the CPU's cooling). This chassis throttles under sustained load. The protocol controls for it rather than removing it:
  every session times all arms back to back in a seeded mirrored order, brackets them with the same anchor, and is
  rejected if the anchor drifts by more than 3%. Steady throttling therefore slows all arms of a session alike and
  cancels in the within-session ratios, which are the reported comparisons. Four of the 24 full-run latency attempts were
  rejected (R11). In each, mainly the first pass of one anchor was slow, in bursts (e.g. SPLADE k = 10, ρ = 20, attempt 1: end-anchor pass 1
  at 43.0 ms against 36.2–36.6 ms for the start anchor, with stretches up to 54 ms, back to normal in pass 2). The timed
  arms did not move with the anchor: across the six runs of that session's three attempts (two rejected, one valid)
  every arm slower than 0.7 ms/query agrees within 0.6–2.6%, and the 0.39 ms `pq-a1` within 6.0%. Prefault time and
  resident memory were nearly identical on every anchor of a session, so paging is ruled out; the cause (thermal cycling or background work) cannot be separated with the recorded data.
  **Absolute ms/query are specific to this laptop; ratios between arms and the analytical cost Σ|I_t| are the
  transferable results.**
- The earlier three DeepImpact attempts that ran while the laptop was in use were voided (see Full run log) and are
  not part of the 24.
- p̃_t comes from a 44,966-query Train sample; DL19/DL20 have 43/54 judged queries, so DL contrasts are low-power.
- SPLADE latency uses a 1,000-query Dev subset; quality uses all 6,980 queries.

## Full run log

**DeepImpact, 2026-12-05 08:52 – 11:16.** ptset, pt, build (30 min), verify (46 min), f32 (3 min), quality (22 min) and
equiv (15 min) completed. The first latency session (k = 10, ρ = 75) was INVALID in all three attempts: anchor drift
0.0873, 0.0393 and 0.0650 against the 3% gate. The driver stopped as specified (`invalid after 3 attempts`).

- **Pattern:** in every attempt the end anchor was slower than the start anchor (mean 2.62–2.68 ms at the start,
  2.73–2.88 ms at the end). The timed arms were stable (two-pass agreement about 1%).
- **Cause, as far as it can be judged:** the precondition of spec §6.1 ("nothing else CPU-heavy") was not met. The laptop
  was in interactive use during the sessions (browser active; 15-minute load average 3.2 with a single-thread bench).
  These full-Dev sessions run about 9 minutes, against about 3 minutes for the pilot session, which passed at 0.17%.
- **Deviation (decided by the author, 2026-12-05):** the three attempts are voided because the idle-machine precondition
  was not met. They are not deleted: all 117 files are kept in `artifacts/phase4/deepimpact/bench-voided-20261205/` and
  are excluded from the attempt count. The 3% gate, the three-attempt limit and the session layout are unchanged. Every
  latency session for both models is rerun detached with the laptop left idle.

**SPLADE stages that need no idle machine, 2026-12-05 11:18 – 17:54.** ptset, pt, build (2.2 h, including the ordered
pq-a1 verification before `a0c`), verify (1.9 h, 44 artifacts), f32 (5 min), quality (1.6 h) and equiv (48 min) all
completed with no failed command.

- **Peak footprint over all full-run commands:** DeepImpact 6.41 GB, SPLADE 15.73 GB, both under 24 GB.
- **MaxScore equivalence:** 0 mismatches in all 168 reports per model (413,280 query checks each).
- **Latency, order and aggregate stages:** deferred to an idle window chosen by the author (the 23:00 automatic start
  was cancelled); run below.

**Latency, order, aggregate, signif and plots, 2026-12-05 22:29 – 2026-12-06 06:23.** Started on the author's go-ahead
with the laptop idle (AC power, clamshell mode, only mail, terminal, PDF viewer and the agent app open), from a release
build newer than every source file. A detached chain (`logs/phase4_latency_chain.sh`) ran `bench order aggregate` for
DeepImpact and started SPLADE only after DeepImpact reported `DONE aggregate` with no `FAILED` line.

| Stage | DeepImpact | SPLADE |
|---|---|---|
| bench (10 sessions) | 22:29 – 01:14 | 02:07 – 04:48 |
| order (2 sessions) | 01:14 – 01:17 | 04:48 – 04:51 |
| aggregate | 01:17 – 02:07 | 04:51 – 06:17 |

`signif` (06:18 – 06:21, 128 tests) and `plots` (06:21 – 06:23) followed. No command failed.

- **Rejected attempts:** four, each rerun automatically by the driver with the gate unchanged: DeepImpact k = 1000,
  ρ = 75 and ρ = 50, attempt 1 (drift 4.63% and 5.66%); SPLADE k = 10, ρ = 20, attempts 1 and 2 (10.45% and 4.51%). All
  their files stay in `artifacts/phase4/<model>/bench/` with INVALID terminal records. In each, mainly the first pass of one
  anchor was slow (see Limitations).
- **The SPLADE latency stage took 2.7 h**, against 9.58 h projected by the frozen timing plan.
