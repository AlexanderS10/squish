# Phase 2: Impact Quantization Sweep

Spec: `docs/phase2-quantize-spec.md` (revision 2). Config grid: `scripts/phase2_configs.json`, 110 configs per
model plus identity. Train tuning set: `results/phase2/train_tune5k.qids`; see `train_tune5k.meta.json` for its sha256.

Per the review gate (spec §12), Sol and Neon reviewed the code, and every finding was fixed, before the pilot and the sweep
ran. The fresh Neon + Sonnet review is under §Verification. The full sweep ran on 2026-11-30 for all three models,
330 configs in all, each evaluated on Dev Small, Train-tune, DL19 and DL20. Commands and provenance are in §Provenance.

**Summary (4 bits, Train-selected configs)**
- **Space.** 4-bit impacts cut the index to 16.6 / 14.5 / 14.0 bits/posting (BM25 / DeepImpact / SPLADE), from 35.0 /
  18.4 / 25.0 natively. DocIDs are then 58–67% of the index.
- **Measurement finding: the tie artifact.**
  - Coarse codebooks, global linear above all, give many documents exactly equal scores.
  - trec_eval orders equal scores by descending docno, and Dev's relevant passages sit at much higher pids than
    Train's.
  - So trec_eval-order MRR@10 *inflates* tie-heavy configs on Dev and *deflates* them on Train.
  - All MRR@10 / nDCG@10 numbers below are tie-aware unless marked (te); see §Tie artifact.
  - The effect is large on BM25 and DeepImpact and negligible on SPLADE.
- **With tie-aware metrics, the picture is consistent across models.** Per-term w²-weighted k-means (`kmeans-pt-p2-b4`)
  is the best or tied-best 4-bit codebook on every model, on both Overlap@10 and Dev MRR@10.

  | Model | `kmeans-pt-p2-b4` vs native grid (Dev MRR@10) | vs `lin-raw-b4` (Dev MRR@10) |
  |---|---:|---:|
  | BM25 | −0.0010 (p = 0.25) | +0.0080 (p = 0.0001) |
  | DeepImpact | −0.0058 (p = 0.0006) | +0.0032 (p = 0.098) |
  | SPLADE | −0.0031 (p = 0.050) | +0.0041 (p = 0.034) |

  - Global linear (`lin-raw-b4`) is the weakest non-control codebook on BM25.
  - On DeepImpact, global k-means and log are no better than it.
  - BM25 and DeepImpact selections are the tie-aware Train re-selection; see §Tie artifact.
- **Per-term vs global matters more than the codebook shape.** Per-term linear is close behind per-term k-means
  everywhere, and on DeepImpact it ties: Dev MRR@10 0.3197 vs 0.3205, Ov@10 0.883 vs 0.858.
- **Controls.** Equal-mass quantiles and unfloored log are the worst on every model. The w^p weighting matters most on
  SPLADE, whose small-value mass is largest.

## Pilot (spec §10)

**Command:** `PHASE2_TAG=-pilot KEEP_RUNS=1 bash scripts/phase2_sweep.sh <m> --max-queries 1000 --batch <K> --only <15 configs>`,
then `phase2_aggregate.py` and `phase2_signif.py` with `--tag=-pilot`.

**Configs (15):**
- `lin-raw-b8`, `lin-raw-b4`, `lin-raw-b3`
- `lin-floor-q1-b4`, `log-q1-b4`, `log-q0-b3`
- `kmeans-p0-b4`, `kmeans-p1-b4`, `kmeans-p2-b3`, `quantile-b4`
- `lin-pt-b4`, `kmeans-pt-p1-b4`, `kmeans-pt-p2-b3`, `kmeans-pt-p1-fx-b4`, `quantile-pt-b3`

Dev and Train-tune use their first 1,000 queries; DL19 and DL20 run in full. Pilot outputs live only under `*-pilot` names.
**Pilot metric values are plumbing checks, not results.**

| Model | K | Identity vs stored oracle | Load + fit | Dev 1,000 q | Train 1,000 q | DL19 / DL20 | Peak RSS | End to end |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| BM25 0.9/0.4 | 16 | exact (Dev 1,000 q, DL19 200, DL20 200) | 17.5 s | 23.7 s | 21.6 s | 5.6 / 5.9 s | 10.2 GB | 98 s (160 evaluations verified, select, aggregate, signif) |
| DeepImpact | 16 | exact (same sets) | 17.5 s | 59.6 s | 32.6 s | 11.7 / 12.0 s | 12.1 GB | 157 s |
| SPLADE-v3 | 16 | exact (same sets) | 65 s | 154.2 s | 150.5 s | 31.1 / 31.7 s | 18.8 GB | 457 s |
| SPLADE-v3 | 8 | exact (same sets) | 63 s | 105 s per 7 configs | 104 s per 7 configs | 21 / 21 s | 16.2 GB | 735 s |

**Measured throughput and K choice.** SPLADE costs 0.0103 s per query·config at K=16 against 0.015 s at K=8, so K=16 is
used for every model. A single-config exhaustive f32 run costs 0.029 s per query, which makes the 16-slot batch 2.8× cheaper
per config.

**Full-sweep projection** (8 batches of 15 configs plus identity, over Dev 6,980 + Train-tune 5,000 + DL 400 queries):

| Model | Projection |
|---|---:|
| SPLADE | ≈ 3.9 h |
| DeepImpact | ≈ 1.3 h |
| BM25 | ≈ 0.6 h |
| **Total, with evaluation** | **≈ 6.3 h** |

The spec estimated 3.5–4.5 h. The synthetic benchmark predicted 6.5 h for SPLADE alone; the real lists have better locality.

**Pilot sanity checks.** These hold for every model:
- The identity DL19 and DL20 nDCG@10 equal the Phase 1 / Gate 0 values (SPLADE 0.7219 / 0.7512, BM25 0.5011 / 0.4801).
- `lin-raw-b8` is near-lossless (SPLADE Overlap@10 0.992).
- The negative controls (`log-q0`, `quantile`) degrade as expected.

- **BM25 check:** the identity row reproduces the Gate 0 DL19 and DL20 nDCG@10 exactly (0.5011 / 0.4801).
- **BM25 cost:** a 16-slot Dev batch costs about 3.7× a single-config exhaustive run (165 s projected for the full Dev
  set, against 45 s for one config).

## Results

The full per-config tables are in `results/phase2/tables.md`, generated by `scripts/plot_phase2.py`. The 111 × 3 rows are in
`results/phase2/sweep.tsv`.

**Rules for reading these results**
- Selection used only Train-tune MRR@10 and Overlap@10 (spec §7). Dev and DL numbers below never fed back into a choice.
- "Ov@10" is Dev Overlap@10 against the model's own f32 oracle.
- "Fixed" space packs every block at b bits. "Adaptive" packs each 128-posting block at the width of its largest code
  (spec §8).
- **MRR@10 and nDCG@10 are tie-aware** (`results/phase2/tieaware.tsv`) unless marked **(te)**, which means trec_eval
  order. Tie-aware values exist only for runs that were kept: Dev and Train for selected configs and identity, and DL
  for every config. Unselected configs therefore have only (te) Dev values.

### Tie artifact (found after the sweep; affects BM25 and DeepImpact)

**Symptom.** Train-tune and Dev disagreed sharply for global linear codes, while Overlap@10 agreed on the two sets:
- DeepImpact `lin-raw-b4` (te): Train MRR@10 −0.018 vs native, Dev +0.0025.
- BM25 (te): Train −0.0155, Dev −0.0008.

**Cause**
- A 4-bit global linear code puts many documents on exactly the same score. For DeepImpact `lin-raw-b4`, the first
  relevant document shares its score with another retrieved document in 39% of Dev topics. For the native grid it is
  7%.
- trec_eval ignores the rank column and orders equal scores by descending docno (strcmp).
- The query sets' relevant passages sit in different pid ranges: Dev Small's qrels have a median pid of 7.43 M, while
  Train-tune's have 3.43 M. MS MARCO passages were collected per query, so pid ranges follow the query split.
- So every tie systematically lifts Dev's relevant passages and sinks Train's.

**Fix: tie-aware metrics** (`scripts/phase2_tieaware.py`; McSherry & Najork, ECIR 2008). Each RR@10 / nDCG@10 is
replaced by its exact expectation over a uniformly random order within every group of equal scores.
- **Self-check.** The script also recomputes the trec_eval-order value. It matches trec_eval's per-query output on
  every topic of all 942 run files: max |diff| 4.3e-5, which is trec_eval's 4-decimal rounding.
- **Effect (Dev MRR@10, te → tie-aware):**

  | Config | te | tie-aware | change |
  |---|---:|---:|---:|
  | DeepImpact `lin-raw-b4` | 0.3299 | 0.3173 | −0.0126 |
  | DeepImpact `lin-raw-b3` | 0.3231 | 0.3014 | −0.0217 (51% of topics tied) |
  | BM25 `lin-raw-b4` | 0.1825 | 0.1743 | −0.0082 |
  | DeepImpact native | | | −0.0011 |
  | BM25 native | | | +0.0001 |
  | Every SPLADE config | | | within ±0.0003 (SPLADE ties ≤ 1.3% of topics) |

- On Train, the corrections have the opposite sign. Afterwards, Dev and Train agree.

**What it changes**
- These earlier claims were artifacts and are withdrawn:
  - "linear wins on DeepImpact";
  - "`lin-raw-b4` / `lin-raw-b5` above native on Dev";
  - "Dev MRR@10 does not separate the BM25 families".
- SPLADE conclusions stand.
- The trec_eval-order tables and tests are kept for the record: `significance.tsv`, and the (te) column in
  `tables.md`.

**Caveats**
- **Selection: redone tie-aware for BM25 and DeepImpact.** The original selection used te Train MRR@10, which biased
  it against tie-heavy configs.
  - **Procedure.** A Train-only re-run regenerated the pruned Train runs of all 110 configs per model
    (`logs/phase2_tatrain_driver.sh`, 57 min). `scripts/phase2_reselect_tieaware.py` then repeated the spec §7 rule
    with tie-aware Train RR@10: same band, overlap tie-break, bootstrap and seed. It reads only Train files.
  - **The re-run reproduces the sweep.** These checks are all fatal if they fail:
    - `configs.jsonl`, with all fits, is identical;
    - the Train overlap summaries and per-query overlap file are identical;
    - all 46 kept Train runs per model are byte-identical;
    - every config's trec_eval-order Train RR@10 matches the original trec_eval output on every topic.
  - **Result:** 8 of 90 selections changed, all of them the floor q of a global floor family.

    | Model | b | Family | Old → new choice | Bootstrap stability |
    |---|---:|---|---|---:|
    | BM25 | 4 | lin-floor | q5 → q10 | 0.65 |
    | BM25 | 5 | lin-floor | q1 → q10 | 0.59 |
    | BM25 | 5 | log | q5 → q1 | 0.56 |
    | BM25 | 6 | log | q10 → q0.1 | 0.39 |
    | DeepImpact | 4 | lin-floor | q1 → q0.1 | 0.37 |
    | DeepImpact | 6 | lin-floor | q1 → q0.1 | 0.39 |
    | DeepImpact | 3 | log | q25 → q10 | 0.52 |
    | DeepImpact | 4 | log | q10 → q25 | 0.69 |

    Every k-means, per-term and single-member choice is unchanged. All 8 were low-stability choices, among nearly
    interchangeable floors.
  - **Restored runs.** The newly chosen configs' Dev runs had been pruned. A Dev + Train re-run of just those configs
    (`logs/phase2_tadev_driver.sh`) restored them:
    - its identity slot reproduced the stored Dev oracles exactly;
    - its `lin-raw-b4` control and identity runs were byte-identical to the originals;
    - its Train runs matched the Train-only re-run.

    `phase2_tieaware.py` then checked the restored runs topic by topic against the original sweep's trec_eval output.
  - **Effect on Dev.** The new choices change tie-aware Dev MRR@10 by at most 0.003:
    - BM25 `lin-floor` at 4 bits: 0.1791 → 0.1761;
    - DeepImpact `log` at 4 bits: 0.3155 → 0.3181.

    No conclusion changes.
  - **SPLADE was not re-selected.** Its ties are negligible: ≤ 1.3% of topics, with te vs tie-aware Train differences
    ≤ 0.0007.
  - Both selections stay on disk: `selected.tsv` (te) and `selected_tieaware.tsv`. The figures, tables and the tests
    below use the tie-aware one for BM25 and DeepImpact.
- **Overlap@10 uses the scorer's deterministic docno tie-break.** That tie-break is not linked to relevance, and Train
  and Dev Ov@10 agree within 0.01. Still, it is a single tie order, not an expectation.
- **Truncated ties.** In some topics, a tie group starting at rank ≤ 10 runs to the 1000-document depth, so unseen
  documents may share its score.
  - At most 27 of 6,980 topics per run are affected, mostly 3-bit quantile and linear configs. Those topics are
    approximate, and for RR@10 only from below.
  - The effect on any mean is ≤ 27 × 0.003 / 6,980 ≈ 1e-5.
  - An undercount of these topics was fixed after Neon's review (§Verification).
- **Phases 3–4.** Low-bit quantized and pruned runs should report tie-aware metrics, or break ties on a key unrelated
  to the qrels.

### BM25 (k1 0.9, b 0.4)

The native grid takes **34.99 bits/posting** (fixed). Impacts are 22.0 of those, and docIDs 10.57.

**Space at 4 bits.** Every 4-bit config takes 16.56–16.57 bits/posting fixed, 2.1× smaller than native. DocIDs
(10.57 bits/posting) are now 64% of the index.

**Quality and fidelity at 4 bits.** Selected configs at b = 4. Native Dev MRR@10 is 0.1834.

| Codebook | Dev Ov@10 | Dev MRR@10 | (te) | first relevant doc tied |
|---|---:|---:|---:|---:|
| quantile (control) | 0.717 | 0.1727 | 0.1755 | 17% |
| linear raw | 0.748 | 0.1743 | 0.1825 | 28% |
| quantile per-term | 0.754 | 0.1812 | 0.1826 | 13% |
| linear + floor (q10) | 0.768 | 0.1761 | 0.1824 | 25% |
| log + floor (q10) | 0.824 | 0.1804 | 0.1826 | 15% |
| global k-means (p1) | 0.852 | 0.1802 | 0.1811 | 13% |
| per-term k-means, fixed set (p1) | 0.875 | 0.1809 | 0.1815 | 10% |
| per-term linear | 0.881 | 0.1810 | 0.1820 | 10% |
| **per-term k-means (p2)** | **0.905** | **0.1823** | 0.1831 | 7% |

- Tie-aware MRR@10 broadly follows Overlap@10. The exception is per-term quantiles, which do better on MRR than their
  overlap suggests.
- Under trec_eval order, the ties hid the losses: eight of the nine configs looked within 0.0025 of native.
- Two choices differ from the original te selection. Linear + floor at 4 bits was q5 (Ov@10 0.768, MRR@10 0.1791) and
  is now q10 (§Tie artifact).
- At 3 bits the gap widens:
  - linear raw: Ov@10 0.591, MRR@10 0.1594 (te 0.1725);
  - per-term k-means p1: 0.831 / 0.1807.

**Weighting barely matters for global BM25 k-means.** At 4 bits, p = 0, 1 and 2 give Ov@10 of 0.847, 0.852 and 0.848.
This is consistent with BM25 having no large mass of tiny values for an unweighted fit to waste levels on.

**Fixed vs adaptive trade-off.** Under adaptive packing, the global codebooks pay less:
- `lin-raw-b4` impacts drop from 4.02 to 2.29 bits/posting, for 14.93 total. Most blocks hold only small codes.
- Per-term k-means stays at 4.02 (16.68 total), because each term's codes span all 16 levels.

So the most faithful codebook costs about 1.75 bits/posting more once blocks are packed adaptively.

### DeepImpact

The native grid is integers 1..256, an implicit 8-bit linear code, and takes **18.42 bits/posting** fixed. DocIDs are
8.32 of those.

**Space at 4 bits.** 14.44–14.46 bits/posting fixed, 22% smaller than native. DocIDs are 58% of the index.

**Quality and fidelity at 4 bits.** Selected configs at b = 4. Native Dev MRR@10 is 0.3264 (te 0.3274).

| Codebook | Dev Ov@10 | Dev MRR@10 | (te) | first relevant doc tied |
|---|---:|---:|---:|---:|
| quantile (control) | 0.610 | 0.2796 | 0.2845 | 23% |
| quantile per-term | 0.664 | 0.2880 | 0.2937 | 16% |
| log + floor (q25) | 0.804 | 0.3181 | 0.3224 | 18% |
| global k-means (p2) | 0.813 | 0.3153 | 0.3189 | 17% |
| per-term k-means, fixed set (p1) | 0.814 | 0.3151 | 0.3165 | 11% |
| linear raw | 0.835 | 0.3173 | **0.3299** | 39% |
| linear + floor (q0.1) | 0.836 | 0.3185 | 0.3286 | 34% |
| per-term k-means (p2) | 0.858 | **0.3205** | 0.3216 | 8% |
| **per-term linear** | **0.883** | 0.3197 | 0.3204 | 10% |

**Per-term beats global. Within each scope, linear holds its own against k-means.**
- **Global:** the global families are statistically indistinguishable on Dev MRR@10.
  - Linear raw and linear + floor beat global k-means p2 on Ov@10 (0.835 / 0.836 vs 0.813) and on MRR@10 (0.3173 /
    0.3185 vs 0.3153).
  - Log q25 is 0.3181.
  - Every global family is within 0.0022 of linear raw, with p ≥ 0.27.
- **Per-term:** linear has the higher Ov@10 (0.883 vs 0.858), and the two tie on MRR@10.
- **Native grid:** every 4-bit config is significantly below native (p ≤ 0.0006), by 0.006–0.011 outside the
  controls.

**k-means minimizes error but not ranking drift (global).** Global k-means p2 has lower impact-weighted RMSE than linear
raw (4.46 vs 4.64), yet its top 10 drifts further. DeepImpact's native values already sit on a linear integer grid, so a
coarser linear grid keeps their spacing. Lower reconstruction error does not imply higher ranking fidelity here.

**The "above native" result was an artifact.** Under trec_eval order, `lin-raw-b4` (0.3299) and `lin-raw-b5` (0.3334)
looked better than native. That was the tie artifact: 39% of topics have a tied first relevant doc at 4 bits. Tie-aware,
`lin-raw-b4` is 0.3173, −0.0090 vs native (p = 0.0001).

**The tail-starvation prediction holds here.**
- Global k-means at 4 bits gives Ov@10 0.756 for p0 (unweighted), 0.805 for p1 and 0.813 for p2. Dev MRR@10 (te; these
  are unselected, so no tie-aware value exists) is 0.3102 / 0.3175 / 0.3189.
- The equal-mass quantile control is the worst family at every width from 3 to 6 bits. At 4 bits it reaches Ov@10 0.610
  and MRR 0.2796 (−0.047). At 3 bits it reaches 0.508 and 0.2502. At 8 bits it is lossless: 256 levels cover all 256
  native values.

**Adaptive packing.** `lin-raw-b4` drops to 13.59 bits/posting total, `lin-pt-b4` to 14.12, and per-term k-means
stays at 14.56.

### SPLADE-v3

The native grid is log1p(fp16) values, 15 bits, and takes **25.00 bits/posting** fixed. Impacts are 15.00 of those,
docIDs 9.44 and the block directory 0.56. The identity slot reproduced the stored f32 runs exactly on Dev (6,980
queries), DL19 and DL20. Native Dev MRR@10 is 0.4027.

**Space at 4 bits.** 14.00–14.01 bits/posting fixed, 44% smaller than native (1.79×). DocIDs are 67% of the index. At
8 bits it is 18.00 (28% smaller), and `lin-raw-b8` is near-lossless there: Ov@10 0.992, Ov@1000 0.996, MRR@10 0.4031.

**Data-driven codebooks win on this model.** SPLADE scores almost never tie: at most 1.3% of topics have a tied first
relevant doc. So trec_eval-order and tie-aware values agree within 0.0003, and the table shows trec_eval order.
Selected configs at b = 4, by Dev Ov@10:

| Codebook | Dev Ov@10 | Dev MRR@10 | impact-weighted RMSE |
|---|---:|---:|---:|
| quantile (control) | 0.711 | 0.3593 | 0.282 |
| quantile per-term | 0.767 | 0.3720 | 0.225 |
| log + floor (q25) | 0.851 | 0.3907 | 0.093 |
| linear + floor (q10) | 0.901 | 0.3967 | 0.070 |
| linear raw | 0.902 | 0.3952 | 0.067 |
| per-term k-means, fixed set (p1) | 0.903 | 0.3965 | 0.057 |
| global k-means (p2) | 0.908 | 0.3974 | 0.055 |
| per-term linear | 0.917 | 0.3985 | 0.056 |
| **per-term k-means (p2)** | **0.924** | **0.3995** | **0.047** |

The gap is widest at 3 bits: 0.825 / 0.3875 for linear raw against 0.868 / 0.3926 for per-term k-means p2. From 6 bits
up, linear is as good or slightly better: at 6 bits per-term linear reaches 0.976 against 0.969, and at 8 bits linear raw
0.992 against 0.986. Unlike on DeepImpact, lower reconstruction error here does go with higher ranking fidelity.

**The w^p weighting matters most on SPLADE.** At 4 bits, global k-means with p = 0 / 1 / 2 gives Ov@10 0.870 / 0.895 /
0.908 and MRR@10 0.3908 / 0.3959 / 0.3974. Per-term gives 0.885 / 0.909 / 0.924. The unweighted fit (p = 0) spends levels
on SPLADE's mass of small weights and starves the high-impact tail. That is the behaviour the project set out to test.

**Floors behave differently for linear and log.**
- **Linear.** The floor barely matters. At 4 bits, every floor from q0.1 to q25 lands at Ov@10 0.898–0.902 and MRR@10
  0.3960–0.3967. The lowest linear level, max/16, already covers the small values.
- **Log.** The floor is the whole story. At 4 bits, Ov@10 climbs monotonically with the floor:

  | Floor | none (q0) | q0.1 | q1 | q5 | q10 | q25 |
  |---|---:|---:|---:|---:|---:|---:|
  | Dev Ov@10 | 0.577 | 0.693 | 0.748 | 0.796 | 0.817 | 0.851 |

  Without a floor, log spends most of its levels on weights down near 10⁻⁶.
  - Train chose q25, which clamps 25% of postings to the floor. That is the edge of the grid, so a larger floor might
    do better.
  - Even at q25, log stays below linear raw at every width up to 6 bits.

**Adaptive packing narrows the space gap less than on BM25.**
- At 4 bits, `lin-raw-b4` drops to 13.68 bits/posting (3.62 for impacts).
- Per-term k-means stays at 14.06, and global k-means p2 is at 13.94.
- So the most faithful codebook costs about 0.4 bits/posting more under adaptive packing, against 1.75 on BM25. SPLADE
  blocks usually contain a large code, so they rarely shrink.

**Run note.** The first SPLADE run (03:04–07:05 on 2026-11-30) was killed from outside during batch 8 of 8.
- The driver wrote no `FAILED` line, and there was no jetsam event or crash report.
- The likely cause is cleanup of processes left from my shell session, since the driver was started with plain `nohup`.
- Nothing from it was committed: a generation is swapped in only after full success. Its log is
  `logs/phase2_full_splade.killed.log`.
- The rerun used the same command and configs, in a new detached session (`logs/phase2_splade_rerun_driver.sh`). It
  ran 08:19–12:38, then aggregate and significance finished at 12:44.

### Significance

The tests are paired randomization tests, two-sided, with 10,000 permutations and seed 13. Each model has 9 selected
4-bit configs. Each is tested against the native grid (identity) and against `lin-raw-b4`, on Dev MRR@10 (n = 6,980)
and on DL19 / DL20 nDCG@10 (n = 43 / 54).
- **Primary:** tie-aware per-query values, in `results/phase2/significance_tieaware.tsv`. Its `note` column records
  which selection chose each config.
  - The numbers below use the tie-aware selection for BM25 and DeepImpact: 153 tests.
  - The file also keeps 18 tests of the configs that only the te selection chose.
- **For the record:** the trec_eval-order tests of the original selection, in `significance.tsv`. They are biased for
  tie-heavy configs.

**Caveats**
- There is no multiple-comparison correction. At α = 0.05, about 7–8 of the 153 tests would reach p < 0.05 by chance.
- The DL tests have low power (n < 60), and every DL row carries a note saying so.

**Dev MRR@10 vs the native grid (4 bits)**
- **BM25:**
  - Only per-term k-means p2 (−0.0010, p = 0.25) and per-term quantiles (−0.0021, p = 0.25) are indistinguishable
    from native.
  - Every other config is significantly below, from −0.0024 (per-term linear, p = 0.025) to −0.0073 (linear + floor),
    −0.0090 (linear raw) and −0.0106 (quantile).
- **DeepImpact:** every config is significantly below native (p ≤ 0.0006).
  - Smallest losses: per-term k-means p2 (−0.0058) and per-term linear (−0.0066).
  - Linear + floor and log are −0.0079 and −0.0083, and linear raw is −0.0090.
  - Quantile: −0.047.
- **SPLADE:** every config is significantly below native (p ≤ 0.05).
  - Smallest loss: per-term k-means p2, −0.0031 (p = 0.050).
  - Per-term linear: −0.0041 (p = 0.010).
  - Linear raw: −0.0073 (p = 0.0001).
  - Quantile: −0.043.

**Dev MRR@10 vs `lin-raw-b4`**
- **BM25:**
  - Significantly better (p ≤ 0.001): global k-means (+0.0059), log (+0.0061), per-term linear (+0.0067), per-term
    quantiles (+0.0069), the fixed per-term set (+0.0066) and per-term k-means p2 (+0.0080).
  - Not significant: linear + floor q10 (+0.0018, p = 0.29) and quantile (−0.0016, p = 0.43).
- **DeepImpact:** no config is significantly better.
  - Per-term k-means p2: +0.0032 (p = 0.098). Per-term linear: +0.0024 (p = 0.12).
  - Linear + floor and log: +0.0011 and +0.0007. Global k-means and the fixed per-term set: −0.0021 and −0.0022.
    All four have p ≥ 0.27.
  - Only the quantile controls are significantly worse.
- **SPLADE:**
  - Per-term k-means p2 is +0.0041 (p = 0.034).
  - Per-term linear is +0.0032 (p = 0.12) and global k-means p2 +0.0021 (p = 0.33).
  - Log q25 is −0.0048 (p = 0.043).

**TREC DL.** Of the 102 tie-aware DL tests, 17 have p < 0.05.
- **Quantile losses (6):** DeepImpact on both sets, SPLADE on DL19. These are the only effects consistent across
  sets.
- **BM25 (6):**
  - On DL20, three configs beat `lin-raw-b4` (log, per-term linear, per-term k-means p2), and `lin-raw-b4` is below
    native.
  - On DL19, per-term quantiles beat linear raw, and linear + floor is below native.
  - All six fit the Dev finding that BM25's global linear codes are the weakest non-control codebooks.
- **DeepImpact (4):** single-set losses vs native (`kmeans-p2`, `lin-floor`, `lin-raw`, `log`), in line with Dev.
- **SPLADE (1):** `lin-raw-b4` *above* native on DL19 (+0.0096, p = 0.017), which is consistent with chance.

Apart from the controls and BM25's global linear codes, DL does not distinguish the 4-bit codebooks.

### Native-grid comparison

| Model | Native grid | Native bits/posting (fixed) | Best 4-bit (Train-selected) | 4-bit bits/posting (fixed / adaptive) | Saving | DocID share at 4 bits | Dev MRR@10 native → 4-bit | Dev Ov@10 |
|---|---|---:|---|---:|---:|---:|---|---:|
| BM25 0.9/0.4 | 3.6 M distinct f32, 22 bits | 34.99 | `kmeans-pt-p2-b4` | 16.57 / 16.68 | 2.11× | 64% | 0.1834 → 0.1823 | 0.905 |
| DeepImpact | integers 1..256, 8 bits | 18.42 | `lin-pt-b4` | 14.46 / 14.12 | 1.27× | 58% | 0.3264 → 0.3197 | 0.883 |
| SPLADE-v3 | log1p(fp16), 15 bits | 25.00 | `kmeans-pt-p2-b4` | 14.01 / 14.06 | 1.79× | 67% | 0.4027 → 0.3996 | 0.924 |

"Best 4-bit" is the selected 4-bit config with the highest tie-aware Train MRR@10, which is also what fig5 shows.
- On DeepImpact, `lin-pt-b4` edges out `kmeans-pt-p2-b4` on Train by 0.00003, a tie.
- On Dev, `kmeans-pt-p2-b4` is 0.3205 at 14.46 / 14.56 bits/posting.

**The docID floor.** Below 4 bits the impacts stop dominating. Going from 4 to 3 bits saves exactly 1 bit/posting
(about 6–7% of the index) and costs real fidelity on every model. Further space savings have to come from docIDs and
pruning (Phases 3–4), not from fewer impact bits.

### Negative results (kept, as AGENTS.md requires)

Dev MRR@10 is tie-aware where the run was kept, and marked (te) otherwise.

| Model | Config | Dev MRR@10 | Dev Ov@10 | Note |
|---|---|---:|---:|---|
| BM25 | `log-q0-b4` | 0.1759 (te) | 0.745 | log with no floor spends levels on the extreme low tail |
| BM25 | `quantile-b4` | 0.1727 | 0.717 | equal-mass control; Ov@1000 0.850 but the top 10 suffers |
| BM25 | `lin-raw-b4` | 0.1743 | 0.748 | weakest non-control at 4 bits; −0.0090 vs native |
| DeepImpact | `log-q0-b4` | 0.2939 (te) | 0.678 | |
| DeepImpact | `quantile-b4` | 0.2796 | 0.610 | |
| DeepImpact | `kmeans-p0-b4` | 0.3102 (te) | 0.756 | unweighted Lloyd-Max |
| SPLADE-v3 | `log-q0-b4` | 0.3252 (te) | 0.577 | unfloored log; `log-q0-b3` (0.2895 / 0.531) is the worst config in the sweep |
| SPLADE-v3 | `quantile-b4` | 0.3594 | 0.711 | equal-mass control, −0.043 vs native |
| SPLADE-v3 | `quantile-pt-b4` | 0.3719 | 0.767 | per-term quantiles only partly recover |
| SPLADE-v3 | `kmeans-p0-b4` | 0.3908 (te) | 0.870 | unweighted Lloyd-Max; p2 reaches 0.908 |

**Withdrawn as artifacts** (see §Tie artifact):
- DeepImpact `lin-raw-b4` / `lin-raw-b5` "above native" on Dev;
- "linear wins on DeepImpact";
- "Dev MRR@10 does not separate the BM25 families".

### Fit notes

**BM25 k-means at b ≥ 5.** Every BM25 k-means fit at b ≥ 5 stopped at the 1,000-step cap (21 configs; `*` in the
tables). These fits are still valid codebooks, but they are not Lloyd fixed points. BM25's 3.6 M distinct values make
Lloyd converge slowly. Every DeepImpact fit converged.

**SPLADE fits that hit the cap**
- **Global:** only `kmeans-p0-b6` stopped at the cap. It was not selected.
- **Per-term:** some term codebooks stopped at the cap:
  - `kmeans-pt-p0-b6`: 1,275 of 13,383;
  - `kmeans-pt-p0-b5`: 99 of 17,172;
  - `kmeans-pt-p1-b6` and `kmeans-pt-p1-fx-b6`: 1 each.
- `kmeans-pt-p1-fx-b6` was selected, as the only member of its family; its stability of 1.000 is trivial. Selection
  flags it `[NON-CONVERGED]`.

**Exact duplicates.** These configs encode identically, as flagged by `duplicate_of`:
- **DeepImpact at 8 bits:** global k-means and `lin-floor-q0p1` equal `lin-raw-b8`, because 256 levels cover the
  native grid.
- **DeepImpact `log-q0p1` at every width:** equals `log-q0`, because the 0.1% floor sits at the minimum value 1.
- **`kmeans-pt-p1-fx-b8` equals `kmeans-pt-p1-b8`** on both BM25 and SPLADE.

**Selection stability** is the bootstrap share in `selected.tsv`.
- It is low where the candidates tie on Train. One example is SPLADE `lin-floor` at 4 bits, 0.63: all five floors are
  within 0.0007 Dev MRR@10.
- Low stability there signals interchangeable candidates, not a fragile result.

### Appendix: full sweep (not used for selection)

The selected configs' Dev, DL and space numbers are in `results/phase2/tables.md`. They are tie-aware, with a (te)
column; `*` marks non-converged fits. Tie-aware values for every kept run are in `results/phase2/tieaware.tsv`, which
covers every config on DL. The raw data is in `results/phase2/sweep.tsv` (333 rows × 88 columns, including saturation,
reconstruction error and per-component bits/posting). **Dev and DL numbers in these tables were never used to choose
anything.** The choices come from `results/phase2/selected.tsv`, which reads only Train-tune metrics.

Figures, all in `results/phase2/figures/`:

| Figure | Shows |
|---|---|
| `fig1_overlap10_vs_bits.png` | Dev Overlap@10 vs b |
| `fig2_devmrr_vs_bits.png` | tie-aware Dev MRR@10 vs b; the dotted line is the native grid |
| `fig3_dl_ndcg_vs_bits.png` | tie-aware DL19 / DL20 nDCG@10 vs b |
| `fig4_pareto_space.png` | index size vs Dev Overlap@10 for every config |
| `fig5_space_breakdown.png` | bits/posting by component |
| `fig6_pt_coverage.png` | per-term eligibility rule vs fixed set |

### Provenance

**Exact sweep command, from `results/phase2/splade/sweep_meta.json`.** BM25 and DeepImpact differ only in `--index`,
`--model` and the query formats, and DeepImpact adds `--native-dict-implied`. Their exact argv is in their own
`sweep_meta.json`.

```
target/release/lsr quant sweep --index indexes/splade-v3.f32.rinv --model splade --configs scripts/phase2_configs.json \
  --set name=dev,format=splade-bin,queries=data/splade-v3/queries.bin,qids=data/splade-v3/queries_ids.npy,oracle=runs/splade-v3.f32.dev.trec \
  --set name=train,format=splade-bin,queries=data/splade-v3/encoded/train_sample50k_seed13.bin,qids=data/splade-v3/encoded/train_sample50k_seed13_ids.npy,qid-list=results/phase2/train_tune5k.qids \
  --set name=dl19,format=splade-bin,queries=data/splade-v3/encoded/dl19.bin,qids=data/splade-v3/encoded/dl19_ids.npy,oracle=runs/splade-v3.f32.dl19.trec \
  --set name=dl20,format=splade-bin,queries=data/splade-v3/encoded/dl20.bin,qids=data/splade-v3/encoded/dl20_ids.npy,oracle=runs/splade-v3.f32.dl20.trec \
  --k 1000 --out-runs runs/phase2/splade --out-results results/phase2/splade --out-artifacts artifacts/phase2/splade --batch 16
```

**Wrappers.** Each model ran through `bash scripts/phase2_sweep.sh <model> --batch 16`, then `python3 -I
scripts/phase2_aggregate.py` and `python3 -I scripts/phase2_signif.py`. After the sweep, `.venv/bin/python -I
scripts/phase2_tieaware.py` ran over the kept runs (13.8 min, 10 workers), then `.venv/bin/python -I
scripts/plot_phase2.py`. The drivers are `logs/phase2_full_driver.sh`
(BM25, DeepImpact) and `logs/phase2_splade_rerun_driver.sh` (SPLADE).

**Build provenance**
- Machine: 12 threads. All runs used the release build.
- `sweep_meta.json` records `git_commit` 79227f6 with **`git_dirty: true`**. The Phase 2 code was not yet committed.
- To pin it, `target/release/lsr` was built at 2026-11-29 23:57 with sha256 `9e83a990…4b4800`.
- No Rust logic, `Cargo.toml` or `Cargo.lock` changed after that build. sha256 over the 51 crate source files plus
  `Cargo.toml` and `Cargo.lock` at sweep time: `bfae7fc8…f5082`. (Comment-only `///` docstrings were added to
  `crates/cli/src/quant.rs`, `crates/quantize/src/fit.rs`, and `crates/quantize/src/config.rs` right before commit.)
- Scripts changed after the sweep, none of which touches retrieval:
  - `scripts/plot_phase2.py`: figure layout, plus tie-aware metrics and selection in the figures and tables;
  - new: `scripts/phase2_tieaware.py` and `scripts/phase2_reselect_tieaware.py`. Both were reviewed by Neon and
    fixed (§Verification).
- **Post-hoc runs** used the same binary, with no rebuild:
  - `logs/phase2_tatrain_driver.sh`: Train only, all configs, BM25 and DeepImpact, 13:54–14:51;
  - `logs/phase2_tadev_driver.sh`: Dev + Train for the 8 newly selected configs plus a control, 15:05–15:16.
- **Restored runs.** The 8 newly selected configs' Dev and Train runs were copied into `runs/phase2/<model>/{dev,train}/`
  after the checks in §Tie artifact.
- **Order of the post-hoc steps:**
  1. `phase2_reselect_tieaware.py` (12 min);
  2. `phase2_tieaware.py` (19 min, 958 run files);
  3. `plot_phase2.py`.
- The commit that lands this work fixes the source.

**Measured runtime** (12 threads, K = 16):

| Model | Sweep wall time | Of which evaluation | Peak RSS |
|---|---:|---:|---:|
| BM25 | 39 min | 37 min | 11.6 GB |
| DeepImpact | 1 h 33 min | 1 h 30 min | 13.0 GB |
| SPLADE-v3 | 4 h 06 min | 4 h 00 min | 19.95 GB |

The figures above are the sweep binary alone. Driver end-to-end time, including trec_eval and selection, was BM25
53 min, DeepImpact 1 h 46 min and SPLADE 4 h 20 min. Aggregation and significance took 6 min. Unattended, that is
≈ 7.0 h in all, excluding the killed first SPLADE attempt; the pilot projected 6.3 h.

## Verification

### Spec review (revision 1 → 2)
Sol (GPT-6.2) reported 13 findings and Neon (Gemini 4) 13; they overlapped heavily. Every finding was checked against the
code or data before it went into revision 2. The full list is the spec's §11 change log. The ones that would have changed results:
- **Critical, both reviewers.** The identity self-check compared run files byte for byte, but the run-name column differs.
  It now parses both runs and compares qid, document order and `f32` score bits.
- **Losslessness, both reviewers.** Under round-to-nearest, a threshold could round down onto a point (for example the
  midpoint of `1.0` and its next float), which sent that value to the code above. Thresholds now round up to the smallest
  `f32` ≥ the exact boundary.
- **Memory.** A dense `Vec<Option<Codebook>>` over DeepImpact's 3.5M terms would waste about 4 GB, so per-term codebooks
  are now sparse. A one-set result buffer and a staged memory budget were added.
- **Runtime (Neon, confirmed by `gate0.md`).** The full-accumulator scan dominates per-query cost and would grow 16× at
  K=16. The scorer now tracks touched documents, using slot 0 (identity, always > 0) to detect the first touch.
- **Methodology.**
  - The selection tie band is anchored at the Train maximum.
  - Selection is frozen before any Dev or DL metric is joined.
  - A fixed-eligibility per-term family (`kmeans-pt-p1-fx`) separates bit width from per-term coverage.
  - Overlap denominators and judged-only DL overlap are reported.
- **Space format.** Contiguous per-list `[directory][payloads]`, packed 9/10-byte directory entries, separate fixed and
  adaptive directory sizes, a bitmap+rank codebook map, a header, and the native dictionary charge.
- **Factual fix.** The BM25 0.9/0.4 range is 0.340–14.81. The 0.257 floor quoted earlier came from the 0.82/0.68 index.
- **Confirmed sound.** Sol checked that the Train-tune set shares no qid and no normalized query text with Dev Small, DL19 or
  DL20. Sol also checked that no BM25 list exceeds 65,536 distinct values.

### Chunk A code review (grid, quantize)
Sol (two file-scoped passes) and Neon together found 17 distinct issues, all verified and fixed. Sol reproduced findings
1–7 of its first pass with concrete inputs.

| # | Issue | Source | Fix |
|---|---|---|---|
| A1 | k-means checked convergence on f64 cells before f32 rounding, so a stored point could differ from its encoded cell's centroid. Fixture: b=3, p=0, `[0.375, 1, …, 4.5]`. | Sol | Lloyd runs on the stored codebook (f32 points, rounded-up thresholds, cells re-derived by `encode`). A step counts as converged only if the cells are unchanged and it made no repair. |
| A2 | Prefix-sum cancellation produced finite but wrong centroids, e.g. `[1, 2, 3]` with counts `[1e16, 1, 1]` gave 2.0 instead of 2.5. Kahan prefix sums could even decrease. | Sol, Neon | Centroids are summed directly with Neumaier compensation. The init prefix sums use Neumaier and are forced monotone. Regression tests for every fixture. |
| A3 | A repair that restored the previous cells was reported as converged. | Neon | `converged` requires that the step made no repair. |
| A4 | Repair re-scanned the SSE of every cell. | Sol | SSE is cached per cell; only the two halves of a split are recomputed. |
| A5 | Adaptive-width accounting scanned every posting per config, about 165B lookups for SPLADE. | Sol, Neon | Per-block max levels (`BlockMaxLevels`) are computed once per model. Encoding is monotone, so the block's max code is the encoding of its max level. Checked against the per-posting reference. |
| A6 | `sat_low` used the global floor for per-term floored fits. | Sol, Neon | Per-term `lin-floor` / `log` are rejected (the grid never uses them). |
| A7 | `p` was unbounded: `u32::MAX` wrapped to −1, and p=1000 gave NaN distortion. | Sol, Neon | `p ∈ {0, 1, 2}` is enforced in `fit` and in config validation. Zero or non-finite Lloyd weights are rejected. |
| A8 | `mass_bias` subtracted two large sums and lost real biases. | Sol, Neon | Accumulates `count·(r−w)` directly; Sol's fixture now gives 5.55e-17. |
| A9 | `GridIndex::from_inverted` accepted out-of-range docids. | Sol | Bounds and strict order are checked during conversion. |
| A10 | Grid validation accepted unreferenced value-table entries. | Sol | Rejected. |
| A11 | Floor percentile lost decimal precision (q = 0.10001%). | Sol | Exact decimal rank in u128. q with more than 9 decimals is rejected. |
| A12 | `lin-raw` failed on subnormal histograms (points rounded to 0). | Sol, Neon | Such points fold into the first positive point and are counted as merges. |
| A13 | `impact_space` accepted codebooks with more than 2^b points, or native counts beyond the width. | Sol, Neon | Rejected with an error. |
| A14 | `error_stats` re-scanned all values for the global max on every config. | Neon | The max is computed once (`error_stats_with_max`), and `df(t)` is used directly. |
| A15 | The determinism test stayed inside one term group and one pool. | Sol | 140k-term fixture under 1-, 3- and 7-thread pools, compared bit for bit. |
| A16 | The space fixture never exercised local codebooks, and one stub assertion was dead. | Sol, Neon | Term 1 gets the local codebook `[4.0]`. Hand-computed adaptive total 320 B, fixed total 319 B. |
| A17 | Loose tests: monotone tolerance 1e-6, fixed-point test on mild data only, no geometric nearest-point check for log, `values` not preallocated. | Neon | Monotone tolerance is now 1e-12 on f64 Lloyd steps. Fixed-point test over the whole corpus for p ∈ {0, 1, 2}. Log brute force with log-spaced probes. Exact preallocation. |

### Chunk A re-check (Sol + Neon, round 2)
Of the 17 fixes, 15 were confirmed. The two partial fixes and four new low or medium findings were then fixed:
- `Hist` count overflow: the sum is now checked, and `floor_value` uses u128.
- `BlockMaxLevels` is now bound to its grid with a fingerprint, so a cache from one grid cannot price another.
- **Exact midpoint thresholds.** The threshold is the smallest f32 `t` with `2t ≥ lo+hi`, or `t² ≥ lo·hi` for geometric midpoints. Example: `[2^-60, 2.0]` used to encode `1.0` to the upper point.
- Grid offsets are validated before slicing.
- **Fit time.** Centroids of unchanged cells are reused, and each distinct global fit runs once and is shared (`fit_configs`). Both are shown bit-identical to the old path.
- The spec's §4.2 k-means text now matches the implementation.

Full-scale fit-time estimates (Neon, measured on synthetic data on this CPU): SPLADE per-term k-means takes about 2 min
typical and about 8 min worst case. BM25 global k-means takes about 1 min worst case.

### Chunk B code review (scorer, CLI, scripts)
Sol reviewed in three scoped passes and Neon reviewed the whole chunk: 28 distinct issues, all verified and fixed.

| # | Issue | Severity | Fix |
|---|---|---|---|
| B1 | A failed `trec_eval` inside the `xargs` workers still exited 0 (no errexit; the trailing `mv` succeeded). Selection then dropped the config silently and cleanup deleted its runs. Reproduced by both reviewers. | critical | Workers run with `-euo pipefail`. Every expected config × set × metric is verified before selection or cleanup. An injected failure now deletes nothing. |
| B2 | A rerun appended to the overlap tables but replaced everything else, mixing generations; a stale run file survived. | critical | Each sweep writes to staging directories and publishes them through a manifest and an atomic swap. An existing output is refused without `--overwrite`. Eval outputs are keyed by the manifest and qrels hashes. |
| B3 | Per-query RR is printed with 4 decimals, so the 0.0005 band could flip a winner. There was also a float boundary error. | important | RR@10 maps back to the exact 1/r and overlap to m/d. Band, tie-break and bootstrap use exact integer arithmetic. |
| B4 | The pilot (`--max-queries`) averaged over all 5,000 Train topics. | important | Every set is evaluated against qrels filtered to its scored roster. Full runs assert that no topic is dropped. |
| B5 | Filters weakened the oracle qid check: a foreign qid passed, and an empty selection passed. Duplicate qids also passed. | important | Oracle qids are checked against the unfiltered universe. Empty selections and duplicate qids are rejected. A strict 6-column oracle reader was added. |
| B6 | A config named `identity` could overwrite the oracle run. | important | `identity` is reserved and ids must be safe, unique file names. |
| B7 | `--k` below 1000 changed what the oracle check and Overlap@1000 mean. | important | `--k 1000` is required. |
| B8 | `--coverage-set dev` would compute coverage from evaluation queries (leakage). | important | Coverage comes only from the `train` set. |
| B9 | The selector opened files that also held Dev and DL rows. `selected.tsv` was not bound to its inputs. Missing configs were dropped silently or treated as 0. | important | The selector reads only Train-only files. Selected rows carry the sha256 of every input. Aggregation recomputes the hashes and refuses on mismatch. Missing data is an error. |
| B10 | `PHASE2_TAG` could contain path components. A pilot would have overwritten the main summary tables. | important | Tag and model are validated. Every summary file name is tag-aware. |
| B11 | Ties at the top-k cutoff recomputed decimal docnos, about 15× slower on all-tied data, which is likely for low-bit DeepImpact. | minor | `docno_lex_key` gives an integer key in the same order as the decimal docno strings, and the heap stores it. Its order is proven against `docno_lex_cmp`. |
| B12 | Inert slots kept full top-k buffers (≈ 391 MB on Dev). `score_codes` could panic on bad offsets. The identity LUT allowed `+inf`. | minor | Inert and untouched slots get zero-capacity buffers. Inputs are validated. The identity LUT rejects non-finite values. |
| B13 | `--native-dict-implied` was not verified. Overlap was written with 6 decimals. Stage-2 buffers stayed alive. There was a SIGPIPE hazard in cleanup. Significance silently dropped missing topics. | minor | The implied dictionary is verified (value = code + 1). Values are written at round-trip precision. Buffers are dropped. The cleanup uses a here-string. Significance checks the exact topic set. |

### Fresh independent review (requested after the fix rounds)
The owner did not trust that the back-and-forth had converged, so the whole current code base is being re-audited from scratch
by Neon and by a fresh Sonnet reviewer that wrote none of the code. Sonnet runs two scoped passes, numeric core and pipeline.
Each reviewer writes its own adversarial tests.

**Numeric core: no correctness bugs.** Both reviewers' own oracles confirmed four properties:
- **Scoring is exact.** Each quantized slot scores bit-identically to dequantize-then-`exhaustive_search`, and the identity
  slot equals the raw oracle.
  - Sonnet: about 37K slot × query comparisons, f32 underflow and overflow, docids up to `u32::MAX`, and the real
    `trec_eval` tie order.
  - Neon: k from 0 to 5000, subnormal values, and 256-point codebooks.
- **Codebooks are exact.** Sonnet ran 104K edge-case fits against a Python `Fraction` verifier: thresholds are exactly the
  smallest f32 at or above the boundary, floors are exact percentiles, converged k-means fits are fixed points of the stored
  encoder, and the quantile cuts are correct.
- **Space accounting is exact.** Neon wrote an independent byte-emitting writer for the spec §8 format, and it matched
  `space_report` byte for byte across V, block size, b, scope and native rows.
- **Memory fits.** SPLADE peaks at about 19 GB at K=16 on 12 threads.

**Pipeline: 17 findings, all verified and fixed.**

| # | Issue | Source | Fix |
|---|---|---|---|
| F1 | `phase2_signif.py` ran on a stale selection and on modified qrels (rc 0). | Neon | `verify_generation` checks the manifest mode, the rosters and the gen key against the current manifest and qrels. `verify_selection` re-runs the deterministic Train-only selection and requires an exact match. Every row records the manifest sha, gen and partial flag. |
| F2 | `phase2_aggregate.py` emitted blank cells for missing Dev/DL rows or files and read the live DL qrels. | Neon | It rejects missing or duplicate rows, missing per-query overlap entries and missing DL runs. It reads judged topics from the generation's filtered qrels copy and applies the same two verifications as F1. |
| F3 | The selector did not compare per-query overlap counts with `scored`, so deleting one row under-counted a config by 2,520 units. | Neon | Per config, the count must equal `scored`, and every config must cover the same scored-qid set. Only the Train roster is opened. |
| F4 | A truncated per-query file with exit 0 poisoned the eval cache, so every later rerun aborted. | Sonnet | A file is moved into place (or reused from cache) only with exactly one `all` row and one row per qrels topic. Invalid files are deleted. |
| F5 | Partial sweeps (`--only` / `--max-queries`) were accepted without a tag and would land in the main tables. | Sonnet | The manifest carries `partial`. Every stage refuses untagged partial outputs. |
| F6 | Failed or killed sweeps left staging directories behind, which for SPLADE could be tens of GB. Output roots could be nested in each other or overlap the inputs. | Sonnet, Neon | A drop guard removes the staging directories on error, and stale ones are cleaned up. Nested roots and roots overlapping an input are refused, for example `--out-runs runs` with the oracle runs. |
| F7 | Downstream tables survived a new generation without provenance. | Sonnet | A new sweep deletes that tag's `sweep` and `significance` tables and drops the model's selection rows. All tables carry the manifest sha, gen and partial flag. |
| F8 | `--tag -pilot` failed in argparse. | Sonnet, Neon | `--tag=-pilot`, `--tag -pilot`, `--tag pilot` and `PHASE2_TAG` all work, normalized to `-pilot`. |
| F9 | The strict oracle reader ignored the rank column, and the oracle was hashed and parsed in separate reads. | Sonnet | The rank must equal its position. One read is both hashed and parsed. |
| F10 | `Codebook::from_points` panicked on `[1, NaN]` and looped on `[-inf, 1]`; these are only reachable by direct calls. | Neon | Points are validated before any threshold arithmetic. |
| F11 | `docno_lex_key` was computed for every touched doc (about 5% at K=16), and the `touched` capacity could double. | Sonnet, Neon | The key is computed only when some slot would consider the score (`TopK::would_consider`). `touched` is pre-reserved. Results are bit-identical. |
| F12 | Non-converged k-means fits (at the 1,000-step cap, mostly BM25 p=0 at b ≥ 5) looked converged downstream. | Sonnet | `converged` and `local_nonconverged` are carried into `selected` and `sweep`. Such codebooks stay eligible but are flagged. |
| F13 | **Tune set: one near-duplicate of a Dev Small query.** Train 1029020 "who invented the first camera?" matches Dev 1029016. | Sonnet | `phase2_make_tune.py` enforces disjointness from all of MS MARCO Dev, DL19 and DL20 under punctuation- and case-insensitive normalization. It excludes 31 queries (listed in the meta file), and the set was regenerated (5,000 queries, 5,334 qrels). Nothing had used the old set. |
| F14 | Minor items. | Sonnet, Neon | `min_df` saturates for any b. `rel_mae_ge_f` is `null` rather than 0 when no posting qualifies. `write_atomic` uses a pid temp name, and `selected` updates take an `flock`. Blank lines in runs are skipped. Stale Kahan comments are corrected. |

**Runtime risk (Sonnet, synthetic benchmark):**
- At K=16 a posting costs about 125 ns on one thread, and 12 threads give only 3.9× the throughput. Cache and TLB misses in
  the 566 MB accumulator dominate.
- Extrapolated, the SPLADE sweep takes about 8 h, not the 2–3 h in the spec.
- No scorer rewrite was made on a synthetic estimate. The pilot measures real throughput at K=8 and K=16 before the sweep
  starts.

**Re-check of these fixes.** Neon and both Sonnet reviewers re-ran their own probes.

- **Numeric core (Sonnet): clean.** All earlier probes pass again bit for bit. A new heavy-tie probe with docids at every
  decimal-digit boundary up to 10M also passes.
  - Throughput on the same synthetic query at 12 threads is 0.027 s per query·config at K=16 (0.033 before the lazy key).
  - The projected SPLADE sweep is ≈ 6.5 h, which the pilot must confirm or correct.
- **Pipeline (Sonnet): every attack from round 1 is refused again, and all 10 findings are fixed.** It found one important
  regression, now fixed:
  - With `--overwrite`, a commit that failed partway had already deleted the old generation, and then the guard deleted the
    new one. Reproduced with an undeletable subdirectory.
  - Now old outputs are *renamed* aside to `<dest>.old-<pid>`, staging is renamed into place, and only then are the parked
    directories removed, best effort.
  - A failure in either rename phase rolls every rename back and keeps staging. The guard is disarmed before the commit.
  - A run refuses to start while a parked `.old-<pid>` directory exists, because after an interrupted swap the matching
    staging directory may hold the only finished copy.
  - Verified: undeletable old directory → new generation in place, with a warning. Failing rename → all three outputs
    byte-identical and staging kept.
  - Also fixed: `eval.tsv` Dev/DL values are recomputed from the per-query `all` rows, malformed TSV rows give a clean error,
    and `.gitignore` covers staging, parked directories and locks.
- **Neon:** all 16 earlier findings are confirmed fixed and P1–P6 hold. Its own probe ran 10,845 slot × query comparisons,
  bit-identical after the lazy-key change. Six new edge cases were fixed:
  - `NaN` / `inf` in a per-query file was accepted, which left a poisoned cache and gave a bogus p-value. Such values are now
    rejected.
  - `SKIP_SWEEP=1` with changed qrels left stale downstream tables. They are now dropped after every `collect`.
  - Direct `lsr` partial sweeps into an untagged output directory were possible. They are now refused, and
    `manifest.model` must equal the directory name.
  - The guard is now armed before the staging directories are created.
  - `partial` is written as 0/1.
  - A duplicate field list was removed.

**Gate status:** both independent reviewers (Neon and Sonnet) report every property holding on the current code, and every
finding is fixed. Checks: fmt, clippy `-D warnings`, 184 tests, the release build, and script syntax all pass.

### Neon review of the post-hoc tie-aware scripts (2026-11-30)

Neon (Gemini 4, read-only, with probes) reviewed `scripts/phase2_tieaware.py` and `scripts/phase2_reselect_tieaware.py`
before the re-selection ran. It also probed `/usr/local/bin/trec_eval` directly.

**Confirmed correct**
- trec_eval parses scores as doubles and orders ties by descending strcmp docno; `-M 10` applies after sorting.
- The tie-aware RR@10 and nDCG@10 formulas match brute-force permutation enumeration to < 3e-14, including groups
  that straddle rank 10 and groups where r = n.
- nDCG gains, discounts, the ideal vector and `-c` handling match trec_eval.
- The significance pairing matches `phase2_signif.py`.

**Findings (all verified and fixed)**

1. **Critical:** the re-run overlap check compared the non-deterministic `batch_wall_s` column, so it would always fail.
   It now compares only the deterministic columns and rejects duplicate rows.
2. **Critical:** the worker pool could not pickle `TA.evaluate` under `python3 -I` (spawn), because the module was
   loaded from a file path. A top-level `_eval_job` wrapper fixes it.
3. **Major:** `rr_metrics` did not flag a truncated tie group when it held no seen relevant document, so truncated
   topics were undercounted. Example: BM25 Train `lin-raw-b3` was 1, actually 22.
   - The flag is now set before the relevance test.
   - The effect on means is ≤ 1e-5. `tieaware.tsv` was regenerated.
4. **Minor:** re-selection opened Dev/DL rosters through `verify_generation`. It now uses the Train-only checks of
   `phase2_select.py`, plus `verify_selection`.
5. **Minor:** band comparison of float tie-aware sums could drop an exact-boundary candidate. A local `pick` now uses
   `fsum` and a 1e-9 tolerance (RR_SCALE·n units).
6. **Minor:** missing guards for `--resamples 0` and n < 2. Restored.
7. **Minor:** `read_run` crashed on blank lines and accepted duplicate docnos. It now skips blank lines, as trec_eval
   does, and aborts on duplicates. The qrels reader also rejects duplicates.

**Nits, applied**
- The docstring definition of `tied` was tightened.
- Added: a kept identity run is required, per-query overlap must cover the identity's qids, and the overlap mean is
  cross-checked.
