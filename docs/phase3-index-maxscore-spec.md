# Phase 3 Spec — Serialized Block Index, Fixed-Point MaxScore & Postings Clipping

*Revision 2. It folds in the Sol (GPT-6.2) and Neon (Gemini 4) spec reviews and a Gemini 4 Hydrogen literature check;
see §13 for the change log.*

Project root: `/Users/Alex/Projects/Assignments/WSE_Assignments/Final_Project`. Read `AGENTS.md`, `PLAN.md`, `DATA.md`,
`results/phase2.md` and `docs/phase2-quantize-spec.md` (§5 scoring, §8 space format) first. Branch
`phase3-maxscore-clipping`. Machine: 6 cores / 12 threads, 32 GB RAM, macOS. Rust edition 2024; no new crates
(`memmap2` is already a workspace dependency).

**Goal.**
1. Write the Phase 2 §8 layout to disk as a real, memory-mapped, block-compressed index (`.lsx`) and prove that its byte
   counts equal `quantize::space` exactly.
2. Query it with exhaustive search and with **MaxScore**, both in **fixed-point integer** arithmetic, so that MaxScore is
   provably and empirically **identical** (docs, order, scores) to exhaustive search.
3. Measure **postings clipping** (Mackenzie, Mallia, Moffat & Petri, Findings of EMNLP 2022) on DeepImpact and SPLADE-v3
   in two settings: exact speed control (A) and exception coding (B).

**Literature position (verified 2026-12-01, primary sources).** The paper evaluated BM25, DocT5Query, DeepImpact and
uniCOIL in PISA, not SPLADE. Mallia, Suel & Tonellotto (SIGIR 2024, arXiv 2405.01117, Table 2) later ran the authors'
clipping code on SPLADE (CoCondenser-EnsembleDistil) and found it **≈ 2× slower** than plain MaxScore (245.9 vs 120.6 ms
at k = 10; 504.1 vs 193.8 ms at k = 1000), because of SPLADE's long expanded queries. Our SPLADE-v3 clipping runs are
therefore a **replication with 4-bit codebooks and exact fixed-point scoring**, not a first test. The new parts are setting
B (clip → quantize exception coding) and clipping on per-term non-linear 4-bit codebooks.
Reference single-thread PISA MaxScore latencies on MS MARCO v1 Dev for SPLADE-family models: 75.7–120.6 ms (k = 10) and
124–220 ms (k = 1000) (Mallia et al. 2024; Mackenzie, Trotman & Lin, TOIS 2023; Carlson et al. SIGIR 2025).

**Out of scope:** WAND / BMW / block-max metadata, SIMD codecs, docID reordering (BP), splitting (disjoint partition with
"smart bounds"), static pruning (Phase 4), BM25 clipping (BM25 is a control in E0–E3 only).

---

## 1. What gets materialized

Codebooks are **re-fitted** with the Phase 2 code (`quantize::fit_configs`, bitwise deterministic) from the f32 `.rinv`
indexes. Each unclipped fit's `TermCodebooks::fingerprint()` (points **and** thresholds) must equal `fit.fingerprint` in
`results/phase2/<m>/configs.jsonl`, or the build aborts. Thresholds are used for encoding only; the file stores points.

| Config | Why | Models |
|---|---|---|
| `lin-raw-b8` | near-lossless baseline; on DeepImpact it **is** the native grid (integers 1..256, lossless) | all 3 |
| `lin-raw-b4` | "lazy" 4-bit baseline | all 3 |
| `lin-pt-b4` | per-term linear (ties `kmeans-pt-p2-b4` on DeepImpact) | all 3 |
| `kmeans-pt-p2-b4` | Phase 2 winner | all 3 |
| `lin-pt-b3`, `kmeans-pt-p2-b3`, `lin-pt-b5`, `kmeans-pt-p2-b5` | 3- and 5-bit controls for setting B (§7) | DeepImpact, SPLADE |

Native grids wider than 8 bits (SPLADE 15-bit, BM25 22-bit) are **not** materialized. Their sizes are already exact in
Phase 2, and their LUTs would have 20.7 K–3.6 M entries per query term. Codes are at most 8 bits.

**Artifact id** (one per file): `<config>.B<block>.<fx|ad>` for base indexes, for example `kmeans-pt-p2-b4.B128.fx`.
Setting B bases are `clipB-<family>-b<low>-f<1/f>.B128.fx`. Setting A sidecars are `<base id>.clipA-f64.hi`.

## 2. On-disk format `.lsx` (byte-identical to Phase 2 §8)

All integers are little-endian and read with `from_le_bytes` from unaligned slices. Sidecars:
- `<path>.vocab`, a copy of the `.rinv.vocab`, counted once;
- `<path>.meta.json`, with provenance: source rinv size and sha256 prefix, config JSON, fit fingerprint, argv, git
  commit and dirty flag, and the writer's per-component byte counts.

```text
offset 0       Header (64 bytes)
               [0..8)  magic b"LSRLSX01"
               u16 version = 1     u16 flags (bit0 adaptive, bit1 per-term scope; other bits 0)
               u16 block           u8 b (1..=8)          u8 reserved = 0
               u32 num_docs        u32 num_terms V
               u64 num_postings    u32 pt_codebooks
               u64 off_cb_map      u64 off_codebooks     u64 off_postings
               u32 reserved = 0                                            -> 64 bytes
64             Lexicon, V × 16 B: { u64 list_offset (relative to off_postings), u32 df, f32 max_value }
               [zero pad to 8]
off_cb_map     (per-term scope only; else off_cb_map == off_codebooks)
               bitmap ceil(V/8) B: term t ↔ byte t>>3, bit (t & 7), LSB first; 1 = has a local codebook
               u32 rank[ceil(V/512)]: rank[i] = number of set bits for terms < 512·i (exclusive)
               [zero pad to 8]
off_codebooks  (1 + pt_codebooks) rows × 2^b f32. Row 0 = global; a term with its bit set uses row 1 + rank(t).
               Points are strictly increasing and > 0. Unused trailing slots are 0.0; points_used = index of
               the first 0.0 (or 2^b).                                   [zero pad to 8]
off_postings   Lists back to back, in term order, each contiguous:
               [M directory entries][M block payloads], M = ceil(df / block)
               Entry (packed): u32 last_docid, u32 payload_offset (relative to the list's payload base
               = list_start + M·entry_bytes), u8 w_d [, u8 w_c if adaptive]  -> 9 / 10 bytes
               Payload: n docid gaps at w_d bits, then n codes at b bits (or w_c if adaptive).
               Gaps g_i = d_i − d_{i−1} − 1, d_{−1} = previous block's last docid, or −1 for the first block.
               Packing: one LSB-first bit stream per section (value i occupies bits [i·w, (i+1)·w)),
               padded with zero bits to a whole byte: ceil(n·w/8) bytes. No width bytes in the payload.
```

- `n` of a block is derived from df: `block`, except the last block, which holds `df − (M−1)·block`.
- **Empty list** (`df = 0`): `M = 0`, zero bytes, `list_offset` = current position, `max_value = 0.0`.
- `max_value` is `codebook_t.points[max code in list]`, bit-exact. Padding bytes are zero and are counted in `header`,
  exactly as in `space::header_bytes(&[lexicon, cb_map, codebooks])`.
- **Open checks (cheap):**
  - magic, version and reserved fields;
  - flags are known;
  - section offsets equal the recomputed ones;
  - file length equals `off_postings` plus the sum of list bytes;
  - every codebook row is strictly increasing over its used prefix, followed only by 0.0;
  - the rank samples agree with the bitmap.
- **Full verification (`lsr lsx verify --decode`)** decodes every block and checks:
  - docids are strictly increasing and `< num_docs`;
  - each directory `last_docid` equals the decoded last docid;
  - each `payload_offset` equals the running sum;
  - codes are `< points_used`;
  - `max_value` equals the point of the largest decoded code;
  - for adaptive files, `w_c = bits(max code)`.

  On success it writes `<path>.verified.json` with the file length, mtime and a hash of the header + lexicon.
- **Exact MaxScore refuses to run** on a file without a matching stamp. A wrong `last_docid` or an understated maximum
  would silently skip results.

### 2.1 Validation gate (must pass before any query experiment)

- **Bytes.** For every file, the bytes the writer counts per component (docids, impacts, directory, lexicon, cb_map,
  codebooks, header, vocab, total) must equal `quantize::space::space_report` for the same grid, codebooks, block and
  packing.
- **Phase 2 totals.** For unclipped block-128 files, the totals must also equal the `space.bytes` that Phase 2 recorded
  in `configs.jsonl`. For example, SPLADE `kmeans-pt-p2-b4.B128.fx` must be 2,628,584,494 bytes.
- **Adaptive coverage.** Adaptive byte counts of every config are checked with a **counting writer** (same code, a
  null sink). Only the timed adaptive files (§10) are written to disk.
- **Round trip.** Decoding a file reproduces `(docids, encode(levels))` of every list exactly.
- **Clipped variants** have their own oracle (§6.2, §7): an independent pricing function computed from the source grid
  and clip parameters, never Phase 2's numbers.

## 3. Crate layout and hot-path design

- `index::bitpack`:
  - `pack(values, width, out)`;
  - `unpack::<W>(src, n, out)`, const-generic per width 0..=32, unrolled by 8 values with `u64` little-endian loads;
  - `unpack_gaps::<W>`, which fuses the `+1` delta prefix sum;
  - `get(src, i, width)`, an O(1) single-value extraction.

  Adapted from HW2 `codec.rs` (`pack_into`) and `reader.rs` (`decode_section`), without the width byte.
- `index::lsx`:
  - format constants;
  - `LsxWriter<Sink>`, which streams term by term and counts bytes per component (file or counting sink);
  - `LsxIndex` (mmap plus validated sections);
  - `ListCursor`;
  - `verify`.

  `Mmap::map` gets a scoped `#[allow(unsafe_code)]` with a `SAFETY:` comment: the files are immutable once written. The
  crate stays `deny(unsafe_code)`.
- `quantize::materialize`: turns `GridIndex + TermCodebooks` into an `LsxWriter`, encoding levels to codes once per term
  through `encode_sorted`, and runs the space-equality check. `quantize` depends on `index`, which avoids a cycle.
- `quantize::clip`: thresholds, the setting A sidecar and the setting B construction (§6–7), plus their pricing.
- `quantize::codebook::implied_linear(R, b)`: the shared function that the writer and the reader both use for setting B
  residual codebooks.
- `query::fixed`: the per-query scale and integer LUTs (§4).
- `query::lsx_search`: exhaustive TAAT, MaxScore DAAT, counters.
- `query::topk`: generic over the score type (`f32` as today, plus `u32`), with the same `rank_cmp` tie rule
  (score descending, then decimal docno descending).
- `common::trec`: adds `write_trec_run_u32` and `read_trec_run_u32_strict`, which parse integer scores exactly. The `f32`
  readers stay for the f32 oracle runs.
- `cli`: `lsr lsx build | verify | search | bench` (§8).

**Cursor and query state (no format change; from Neon):**
- **Hot / cold split.**
  - Hot state is struct-of-arrays: `cur_doc: Vec<u32>` (sentinel `u32::MAX` once exhausted), `ub: Vec<u32>`, and a
    `lut_base` index.
  - Cold state per cursor: block index, decoded docid buffer, position, list slices.
  - The min-doc scan over the essential cursors reads only `cur_doc`.
- **Codes are read on demand** with `get(code_section, pos, width)`. The fixed width makes this O(1), so no block of
  codes is decoded for a single non-essential hit. Exhaustive TAAT decodes whole code blocks instead.
- **`next_geq`:**
  - if the target is ≤ the loaded block's last docid, scan forward from the current position;
  - otherwise gallop over the directory's `last_docid`, binary-search it, decode that block's docids (unrolled), then
    binary-search inside the block.
  - Forward-only: a target below the current doc returns the current doc.
- **Buffers.** One flat `Vec<u32>` LUT with stride `2^b` per query, plus per-thread scratch (cursors, buffers, heap) that
  is reused across queries. No per-query allocation in the steady state.
- **Counters** are gated by `const COUNT: bool`. Timed passes run with `COUNT = false`; a separate pass collects the
  counters (§8).

## 4. Fixed-point scoring (exact equivalence by construction)

Per query, for each query term `t` with weight `w_t` (f32 > 0), take the **original, unclipped** list's upper-bound
value `U_t` (its `max_value`) and codebook points `P_t[c]`.

1. **Exact reals.** `x = (w_t as f64) * (P_t[c] as f64)` is exact (24 + 24 mantissa bits < 53).
2. **Scale.** `S = 2^s` with a **signed** integer `s ∈ [−60, 60]`, chosen as the **largest** `s` such that:
   - each `ub_t = round_half_even(w_t · U_t · 2^s)`, computed in f64 and **checked ≤ u32::MAX before any cast**;
   - the sum `Σ_t max(1, ub_t)`, computed in `u64`, is ≤ u32::MAX.

   Search: start at `floor(log2(u32::MAX / Σ_t w_t U_t))`, move **up** while the next `s` is valid and **down** while
   the current one is invalid. Validity is monotone in `s`, so this finds the maximum exactly. `2^s` is built from
   exponent bits, so it is exact. If no `s` in range is valid, the query is a reported error (never silent).
3. **The scale depends only on the query and the original term maxima.** Every layout of the same base (unclipped,
   clipped A, any traversal) therefore uses the **same `S`** and the same `lut_t`.
4. **LUT.** `lut_t[c] = max(1, round_half_even(x · S)) as u32`, built only for `c ≤ maxcode_t`. Codes above the list's
   maximum are unreachable once the file is verified. The LUT is monotone non-decreasing in `c`, and every entry is
   ≤ `ub_t`. `max(1, ·)` keeps a touched document's score > 0; it is counted as `lut_clamped_to_1`.
5. **Scores and ranking.**
   - A document's score is a sum of `u32` contributions. The sum of the bounds is ≤ u32::MAX, so no sum overflows, and
     integer addition is associative: TAAT, DAAT and MaxScore with any pruning give the **same integer** for a document.
   - Ranking uses `TopK<u32>` under `rank_cmp`; only scores > 0 compete.
   - Run files print the integer score, which is ≤ 4.3e9 and exact as a double for `trec_eval` and
     `phase2_tieaware.py`.
   - Equivalence checks compare **typed `u32` results in memory**. `--check-against` uses the exact `u32` reader. Tests
     cover adjacent scores above 2^24 (for example 16,777,216 vs 16,777,217) and exact ties broken by docno.
6. **Precision vs f32.** For SPLADE, `s ≈ 25`, a resolution of about 3e-8, finer than an f32 ulp at typical top scores
   (≈ 2e-6). This is **measured**, not assumed: E1 reports identical@10, Overlap@10/@1000 and the tie shares of
   fixed-point exhaustive runs against the Phase 2 f32-LUT runs of the same config. DL runs exist for every config; Dev
   runs exist for the selected ones.

## 5. Query algorithms

**Exhaustive (the oracle):**
- TAAT over every query cursor, decoding every block, into a `u32` accumulator per worker.
- Touched list: push `d` when an addition with a value > 0 meets `acc[d] == 0`. Zero-valued high contributions in
  setting A never push.
- Then `TopK<u32>`.
- A second, independent **in-memory reference** (`GridIndex` plus codebooks, no codec, with the same `fixed` LUTs) must
  give identical results in tests. It validates the codec.

**MaxScore (DAAT; Turtle & Flood 1995, as in PISA):**

```text
cursors with ub == 0 are dropped (cannot change any score)
order cursors by the chosen key (below); prefix[i] = Σ_{j ≤ i} ub_j (u64)
thr = max(thr0, heap full ? worst kept score : 0)             // thr0 = priming bound, 0 unless enabled
ne  = #leading cursors with prefix[i] < thr                    // non-essential (strict <)
loop:
  d = min cur_doc over essential cursors ne..n                 // exhausted = u32::MAX
  if d == u32::MAX: stop
  s = Σ lut of essential cursors at d; advance each of them (next)
  for i in (0..ne).rev():
     if s + prefix[i] < thr: reject d; continue loop           // explicit rejection, strict <
     cursor[i].next_geq(d); if cur_doc[i] == d: s += lut
  offer (d, s) once                                            // TopK applies rank_cmp
  if thr rose: recompute ne (non-decreasing)
```

**Contracts (each one tested):**
- seeks are forward-only;
- exhausted cursors take no part in candidate selection;
- each document is offered at most once;
- the threshold is 0 while the heap is not full, and is recomputed only when it rises;
- every prune uses **strict `<`**. A document whose bound *equals* `thr` may still enter by the docno tie rule, so it is
  never pruned.

With integer scores, MaxScore's top-k is therefore **identical** to exhaustive search for any `k`, ordering and threshold
history.

**Orderings.** All are exact; only the amount of work differs. Ties are broken deterministically, last by term id.
- `ub`: `(ub asc, df desc)`, the classic order.
- `df`: `(df desc, ub asc)`, the decreasing list-length order the clipping paper pairs with MaxScore. If the longest list
  has a high bound it can keep `ne = 0`; we measure that rather than assume it.
- `ubdf`: `ub/df` ascending, compared exactly as `ub_i·df_j < ub_j·df_i` in `u128`. This is Neon's knapsack-style
  relaxation.

**Ordering is chosen on Train-tune latency, never on Dev.** All three run in the pilot (§10), which fixes the
per-model best order for the remaining experiments. `ub` and `df` are always reported for `kmeans-pt-p2-b4`.

**Priming (clipping paper, Eq. 2), clipped layouts only.**
- `thr0 = max{ lut_low_ub(t) : t clipped, |H(t)| ≥ k }`.
- Why it is safe: each of the ≥ k documents in `H(t)` has score ≥ `lut_low_ub(t)` = `thr0`. A document with bound
  `< thr0` therefore has fewer than k documents below it and cannot enter.
- Used only for pruning: the heap still decides admission.
- Tested: primed results equal unprimed results.

**Counters per query:**
- analytical cost as the sum of physical cursor list lengths, plus the original `Σ_t |I_t|` for comparison;
- postings iterated in essential lists;
- `next_geq` calls;
- docid blocks decoded and postings decoded (the sum of `n` over decoded blocks);
- single-code lookups and whole code blocks decoded;
- candidates scored and candidates rejected early;
- the final `ne / n`.

`k = 0` returns empty, and an empty query returns empty.

**Equivalence gate (real data).**
- Every MaxScore run (any order, primed or not, clipped or not) must equal the **unclipped** exhaustive run on the same
  base, query by query (docs, order, integer scores), at k = 1000.
- At k = 10 it must equal the first 10 entries of that list, which is valid because `rank_cmp` is a strict total order.
- Any mismatch aborts the run.

## 6. Clipping semantics (shared by A and B)

**Rule (paper, §3, verified against the PDF and `github.com/jmmackenzie/postings-clipping`):**
- `|H(t)|` is maximized subject to `|H(t)| ≤ |I_t|/64`, and the smallest impact in `H(t)` must be greater than
  `U_L(t)`.
- Only lists with **more than 256** postings are clipped.
- p = 64 was picked from {8, …, 256} on DeepImpact v1 Dev, and it is **frozen** here.

Concretely, for `df > 256`:
- `m = floor(df/64)`. With values sorted `v_(1) ≥ v_(2) ≥ …`, the cap is `c = v_(m+1)`.
- `H` = postings with `v > c`, at most `m` of them. Ties at `c` stay in low only.
- `L` = **every** posting, at value `min(v, c)`. So `low + high = v` for every posting.
- If `H` is empty (the top `m+1` values are tied), the term is **degenerate** and not clipped. Degenerate terms are
  counted.
- The repo's `compute_splits.py` indexes `sorted[int(len/p) − 1]`, which keeps at most `m − 1` postings high. We follow
  the paper's text and note the difference.

**Sidecar `<base>.<clip id>.hi`** (all little-endian):
- header, 64 B:
  - magic `b"LSRHIX01"`, version, mode (A or B), `b_high`, block and packing;
  - the clip parameters (`p = 64`, `L_min = 256`);
  - V and the clipped-term count;
  - section offsets;
  - the **base identity**: base file length and FxHash64 of its header + lexicon. A mismatch is an error.
- term bitmap plus rank samples, with the same layout and cost as cb_map;
- a **sparse lexicon** of 20 B per clipped term: `{u64 list_offset, u32 df, f32 max_value, f32 cap_value}`;
- no codebook section;
- postings in the §2 list layout (packing as the base);
- zero padding to 8 between sections.

The sidecar's bits/posting are normalized by the **unclipped** posting count, so they add to the base figure. A full
V-entry lexicon would cost 0.7 bits/posting on DeepImpact, which is why the lexicon is sparse.

**Query side.**
- A clipped term contributes two cursors, `low` and `high`. MaxScore treats them as independent lists with their own
  bounds.
- Reported:
  - cursors per query;
  - high-list postings;
  - `UB_low / UB_orig` (median and mean over clipped lists and over query-term occurrences), to separate shallow
    clips (for example 4-bit code 15 → 14) from degenerate ones;
  - sidecar bytes and bits/posting.

### 6.1 Setting A — exact control (quantize, then clip)

- Values are **codes**, so the cap `cc` is the `(m+1)`-th largest code. **The base `.lsx` is reused unchanged.**
- The low cursor reads the base list with `lut_low[c] = lut[min(c, cc)]`: the cap is applied in the LUT, not stored.
- The high list, in the sidecar, stores the original code (> `cc`) at the base width:
  - `lut_high[c] = lut[c] − lut[cc]` for `c > cc` (≥ 0, no clamp; zero entries allowed, and a high cursor with
    `ub = 0` is dropped);
  - `max_value = P[max code]` and `cap_value = P[cc]`, both bit-exact; `cc` and the max code are found by exact match
    in the codebook row.
- Bounds: `ub_low = lut[cc]` and `ub_high = lut[max] − lut[cc]`, so they sum to `lut[max]`. With the shared scale (§4),
  every document's `low + high` equals `lut[code]` **as an integer**.
- So **scores and rankings are identical** to the unclipped base, and only MaxScore's work changes. Space added = the
  sidecar.
- **Runs per config:**
  - `(best order, unprimed)`: the ablation;
  - `(df order, primed)`: the paper's full recipe.
- **Configs:** `lin-raw-b8` (DeepImpact native, the paper's setting), `lin-pt-b4` and `kmeans-pt-p2-b4`.
- **The 4-bit degeneracy risk is reported, not hidden:** clipped, degenerate and shallow terms per config.
- **Pricing oracle:** sidecar bytes = 64 + `cb_map_bytes(V)` + 20·C + padding + the sum over clipped lists of the §8
  block arithmetic on (docids, codes).

## 7. Setting B — exception coding (clip, then quantize)

- **Values are native values.** For clipped terms (same rule, §6), `c_t` is the `(m+1)`-th largest native value.
- **No second grid.**
  - The low grid is built **in place** from the base `GridIndex`: each clipped term's value table is truncated at `c_t`
    and its levels are remapped with `min(level, level(c_t))`.
  - DocIDs are moved, not copied.
  - The high lists (at most 1/64 of long lists) are collected first, as `(docid, w − c_t)` with the residual computed
    in f64, rounded to the nearest f32, and required to be > 0.
- **Low codebooks** are the Phase 2 config re-fitted on the low grid, with the same family and hybrid rule
  (`df ≥ 256·2^b`):
  - families `lin-pt` and `kmeans-pt-p2`, `b_low ∈ {3, 4}`;
  - reported: **overshoot**, the share of postings whose reconstruction exceeds `c_t`, since the global fallback
    codebook can reconstruct above a term's cap.
- **High codes:** an implied per-term linear 8-bit code from `quantize::codebook::implied_linear(R_t, 8)`.
  - Points: `r_i = round_to_nearest_f32((i+1)·R_t/256)` computed in f64, with `r_255 := R_t`.
  - Thresholds: Phase 2 arithmetic rounded-up midpoints (§4.1 there).
  - If points collapse or a point is 0, the build fails with an error (not expected for `R_t ≥ 1e-6`).
  - `R_t` is the sidecar lexicon's `max_value`, so the code costs **0 codebook bytes**; `cap_value = c_t`.
- **Fixed-point scoring.** The scale comes from the sum of `w_t · (U_low,t + R_t)`, using the same §4 search. The low
  and high LUTs are rounded separately. MaxScore ≡ exhaustive on the same clipped layout still holds exactly.
- **Quality is measured,** because B is lossy. Report:
  - tie-aware and trec_eval Dev MRR@10 and DL19/20 nDCG@10;
  - Ov@10/@1000 against the f32 oracle;
  - total bits/posting (base + sidecar);
  - MaxScore latency.

  Compare against plain `b_low`, `b_low + 1` and `b_low + 2` per-term configs of the same family.
- **No fraction is selected.** The headline row uses the paper's `1/64`, fixed in advance. `1/16` and `1/256` are reported
  as a **space-quality Pareto curve**, labelled "not used for selection" (on SPLADE, `f = 1/16` adds ≈ 1.4 bits/posting).
- **Significance:** paired randomization tests (10,000 permutations, seed 13, two-sided), headline B against plain
  `b_low` and `b_low + 1`, on Dev RR@10 and DL nDCG@10 (low power on DL, stated).
- **Pricing oracle:** base = `space_report` on the low grid with the refitted codebooks; sidecar as in §6.1 with
  `b_high = 8`.

## 8. CLI, outputs, scripts and measurement protocol

```
lsr lsx build  --index indexes/<m>.f32.rinv --model <m> --configs scripts/phase2_configs.json --only id1,id2
               --phase2-configs results/phase2/<m>/configs.jsonl --block 128 --packing fx|ad|count-only
               --out indexes/lsx/<m> [--clip A|B --low-b 3 --clip-p 64]
lsr lsx verify --lsx PATH [--hi PATH] --decode [--space --index <rinv> --config <id> --phase2-configs ..]
lsr lsx search --lsx PATH [--hi PATH] --set name=..,format=..,queries=..[,qids=..][,qid-list=..]
               --algo exhaustive|maxscore [--order ub|df|ubdf] [--prime] --k 1000 --threads 12
               --out-run runs/phase3/.. [--check-against RUN]
lsr lsx bench  (as search; single thread; --prefault --warmup-queries 200 --passes 2 --counters-pass)
```

**Outputs.**
- Runs: `runs/phase3/<m>/<set>/<artifact id>.<algo>[.<order>][.primed].k<k>.trec` (git-ignored).
- Per-query counters and timings: `artifacts/phase3/<m>/perquery/*.tsv` (git-ignored).
- Tracked: `results/phase3/<m>/{space,quality,equiv,latency,clip}.tsv`, `results/phase3.md` and
  `results/phase3/figures/`.

**Evaluation** (per run):
- the trec_eval flags of Phase 2 §6.4;
- tie-aware MRR@10 and nDCG@10 (`phase2_tieaware.py`);
- `unjudged@10` on DL;
- first relevant document tied, and top-10 tie groups truncated at rank 1000;
- Ov@10/@1000 against the f32 oracle;
- paired tests where §7 says so.

**Scripts:**
- `scripts/phase3_run.sh`: per-model driver. It runs fully detached (setsid), appends to a status log and writes
  `FAILED` lines.
- `scripts/phase3_aggregate.py`.
- `scripts/phase3_signif.py`.
- `scripts/plot_phase3.py`.
- `scripts/phase3_latency_subset.py`: a seeded (13) sample of 1,000 Dev qids, sorted and tracked.

**Latency protocol:**
- single thread, `--release`;
- the file is mmapped and **pre-faulted by an explicit 4 KB-stride page-touch loop** (`black_box`), because
  `madvise(WILLNEED)` is advisory on macOS;
- an untimed warm-up of 200 queries, then **2 timed passes**, with run-file I/O excluded (results are kept in memory and
  written after timing);
- per query, µs from `Instant`; mean, median, p95 and p99 ms per pass, and the variance between passes;
- a separate `COUNT = true` pass collects the counters;
- configs that are compared are timed in **counterbalanced order (ABBA)**;
- an **anchor config** (`kmeans-pt-p2-b4.B128.fx`, `ub` order, k = 10) is timed at the start and end of each session.
  Drift above 3% invalidates the session's timings, which are rerun.
- A 60 s cooldown after any 12-thread run; `caffeinate -i`, AC power, no other heavy processes.
- Recorded: peak RSS and the exact argv and git commit, in `*.meta.json`.

## 9. Tests (`cargo test`)

1. **bitpack:** round trip for every width 0..=32 and n ∈ {0, 1, 7, 8, 127, 128, 256}; `get` equals `unpack`; the fused
   gap decoding equals the naive version; `ceil(n·w/8)` bytes; padding bits are zero.
2. **Writer and reader on a hand-computed toy file**, **byte-for-byte** equal to a literal. It covers:
   - gaps from −1 and from the previous block, and a partial last block;
   - packed 9- and 10-byte entries;
   - a cb_map rank across a 512 boundary, with unaligned rank samples;
   - codebook padding, section padding, and an empty list.

   Its component sizes equal `space_report`.
3. **Random grids** × {global, per-term} × {fx, ad} × block {64, 128, 256}: the counting writer equals the file size,
   which equals `space_report`; a full decode equals the grid codes; `verify` passes.
4. **Corruption cases** (open and verify must reject each): a wrong `last_docid`, an understated `max_value`, a bad
   offset, a non-zero reserved field, a non-monotone codebook, and a sidecar whose base identity does not match.
5. **Cursor:** `next_geq` against a naive scan on random lists. Targets fall before, inside, between and after blocks,
   repeat, and go backwards (forward-only contract).
6. **Fixed point:**
   - adversarial weights (1e-30 to 1e30), 1 to 300 cursors, one cursor at the u32 edge;
   - `s` is the exact maximum (brute force over `[−60, 60]`);
   - no saturating cast is reachable;
   - the LUT is monotone; the clamp is counted;
   - setting A uses the same `S` as its base.
7. **Exhaustive (compressed)** equals the in-memory reference, bitwise.
8. **MaxScore equals exhaustive** on random and tie-heavy indexes:
   - k ∈ {0, 1, 10, 1000}, every ordering, primed and unprimed;
   - OOV, empty, single-term and 300-term queries;
   - cursor reuse across queries;
   - a later candidate at exactly `thr` that wins by docno;
   - a heap that never fills;
   - scores above 2^24 that differ by 1.
9. **Clipping:**
   - thresholds against brute force, including ties at `c`;
   - at most `m` high postings; degenerate detection;
   - A: MaxScore (any order, primed) on the clipped layout equals the unclipped exhaustive search, bitwise;
   - B: residuals > 0; `implied_linear` is identical for writer and reader; the in-place low grid equals a freshly built
     capped grid; sidecar and base bytes equal their pricing oracles.
10. **`TopK<u32>`** order equals `rank_cmp`; the `u32` TREC round trip is exact above 2^24.

Acceptance: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` are clean, and Sol + Neon
code-review findings are verified and fixed (§11).

## 10. Experiment matrix, runtime, disk and RAM

**Query sets.**
- Quality and equivalence: Dev Small (6,980), DL19 and DL20 (200 each; judged 43 / 54), all queries, 12 threads,
  **k = 1000**.
- Latency, at **k = 10 and k = 1000**, single thread:
  - BM25 and DeepImpact: full Dev Small if the pilot shows ≤ 30 ms per query, otherwise the 1,000-query subset;
  - SPLADE: the seeded 1,000-query Dev subset.
- Train-tune (first 1,000 queries): used **only** for the pilot ordering choice.

| Id | Experiment | Models | Files / runs |
|---|---|---|---|
| E0 | Build and validation gate (§2.1). Adaptive counted for every config; adaptive files written for `lin-raw-b4` and `lin-pt-b4` (the configs adaptive actually shrinks); `kmeans-pt-p2-b4` also at B64 / B256 | 3 | SPLADE 8 fx + 2 ad + 2 block files; DeepImpact the same; BM25 4 fx + 2 ad + 2 block files |
| E1 | Fixed-point exhaustive quality and fidelity; agreement with Phase 2 f32 runs; exhaustive latency (1 config per model, subset, one timed pass) | 3 | every fx file × 3 sets |
| E2 | MaxScore equivalence (all queries) + latency. `kmeans-pt-p2-b4`: orders {ub, df, ubdf} × k {10, 1000}; the other configs: best order × k | 3 | ≈ 16 latency runs per model |
| E3 | Block-size ablation (space + MaxScore latency, best order) | 3 | B64 / B256 × 2 k |
| E4 | Setting A: equivalence, MaxScore latency, cursors, degeneracy, sidecar bits/posting | DeepImpact, SPLADE | 3 configs × {best order unprimed, df primed} × 2 k = 12 |
| E5 | Setting B: quality, space, latency against plain 3-, 4- and 5-bit; f ∈ {1/16, 1/64, 1/256} Pareto (quality + space; latency at 1/64 only) | DeepImpact, SPLADE | 2 families × 2 b_low × 3 f = 12 builds; latency 4 B + 4 controls × 2 k = 16 |

**Estimates** (the pilot replaces them; a per-model driver runs each model as one detached session):

| Item | Estimate |
|---|---|
| Builds | SPLADE: ≈ 10 min per process for the 8 base configs (rinv load ≈ 1 min, fits as in Phase 2, writes ≈ 22 GB), ≈ 40 min for the 12 setting-B builds. DeepImpact ≈ 1/3 of that, BM25 ≈ 1/6 |
| Exhaustive, 12 threads | SPLADE ≈ 4–6 min per Dev run (Phase 2 f32: 203 s, plus decoding) → ≈ 2 h over E1 and E5. DeepImpact ≈ 1.5 min, BM25 ≈ 1 min per run |
| MaxScore, 12 threads (equivalence + quality) | ≈ 1/3–1/2 of the exhaustive time per run → SPLADE ≈ 2 h, the others < 1 h |
| Latency, single thread | SPLADE ≈ 100–300 ms per query (scalar codec, laptop; PISA reports 75–220 ms). A run is a 200-query warm-up plus 2 × 1,000 timed queries plus a counter pass, ≈ 6–15 min; ≈ 48 runs → **≈ 5–12 h**. DeepImpact (paper: 8.1 ms MaxScore at k = 10 in PISA) and BM25 ≈ 1–2 h each |
| **Total unattended** | **≈ 12–20 h**, across three per-model sessions; SPLADE latency dominates. If the pilot projects SPLADE latency above 8 h, E3 and the `ubdf` order drop to DeepImpact and BM25 only |
| Disk | Retained `.lsx`: SPLADE ≈ 33 GB, DeepImpact ≈ 14 GB, BM25 ≈ 5 GB. Setting B adds ≈ 30 GB (SPLADE) + 13 GB (DeepImpact) transiently; f ≠ 1/64 bases are deleted after evaluation. Runs ≈ 0.35 GB per SPLADE Dev run, deleted after aggregation except DL and headline runs. Peak ≈ 100 GB of 457 GB free |
| RAM | Build: rinv + grid ≈ 15–20 GB peak (Phase 2 stage 1); setting B in place adds < 1 GB. Search: mmap ≤ 3.4 GB plus 35 MB per thread of accumulator, plus 1.5 GB of in-memory results for a 12-thread Dev run at k = 1000 |

**Pilot** (after the code review, before the full matrix):
- **SPLADE and DeepImpact.**
  - Build `kmeans-pt-p2-b4` (fx, plus the adaptive count), run the §2.1 gate, and run E1 on DL19 / DL20 and the first
    1,000 Dev queries.
  - Run MaxScore in all 3 orders at k = 10 and 1000 on Train-tune (first 1,000), with the equivalence check. This
    **picks the order**.
  - Run setting A on SPLADE `kmeans-pt-p2-b4` and on DeepImpact `lin-raw-b8`, unprimed and primed.
  - Build one setting-B variant on DeepImpact, to measure RSS and build time.
- **BM25:** only the gate and E1 on DL.

Measured throughput then fixes the latency query sets and the schedule (the rules above).

## 11. Review gate

1. Spec: Sol + Neon review → this revision → **user sign-off**.
2. Implementation is in chunks. Sol and Neon review each chunk (effort high, scoped file by file) before anything runs on
   real data:
   - **A:** `bitpack`, `lsx` writer / reader / cursor / verify, `materialize`, the counting writer, `u32` TREC I/O, and
     tests 1–5 and 10;
   - **B:** `fixed`, the generic `TopK`, exhaustive + MaxScore + priming, `search` / `bench`, and tests 6–8;
   - **C:** `clip` (A and B), the sidecar, pricing, the scripts, and test 9.
3. Every finding is verified, fixed and recorded in `results/phase3.md` §Verification. **Only then** do the pilot and
   the full runs start.

## 12. Decisions (resolved for revision 2)

| Question | Decision |
|---|---|
| Clipping rule | Paper default, **frozen**: `|H| ≤ |I|/64`, lists with > 256 postings, strict `v > c` |
| Latency headline | **Both k = 10 and k = 1000**, as the cited papers report |
| Setting B residuals | Implied per-term linear 8-bit (0 codebook bytes) |
| BM25 `lin-raw-b8` | Built (≈ 0.7 GB) |
| Setting B fraction | 1/64 headline; 1/16 and 1/256 as an unselected Pareto curve |
| MaxScore order | Chosen per model on Train-tune pilot latency; `ub` and `df` always reported for `kmeans-pt-p2-b4` |

## 13. Change log (revision 1 → 2)

- **Fixed-point scale** (Sol 1, Neon 1; critical):
  - signed exponent and an exact up/down search;
  - every bound checked before any cast; sums in `u64`;
  - LUT built only up to the reachable max code.
- **Setting A shares the base's scale** (Sol 2, Neon 1; critical). The high LUT is `lut[c] − lut[cc]` with zeros
  allowed; cursors with `ub = 0` are dropped; the touch rule handles zero-valued additions.
- **Exact integer verification** (Sol 3, Neon 2): `u32` TREC I/O, typed in-memory comparison, tests above 2^24.
- **MaxScore contracts and explicit rejection** (Sol 4), with tests for a tie at `thr` and a heap that never fills.
- **Wire format details** (Sol 5, Neon 9): bit order, exclusive rank, unaligned rank samples, empty lists, zero padding,
  `points_used`, the base–sidecar identity binding, and the verify stamp that exact MaxScore requires.
- **Separate accounting oracles** (Sol 6) for unclipped, A and B; distinct artifact ids.
- **Residual encoder** defined (Sol 7); overshoot reported; A frozen at 1/64 and run both unprimed and primed with df
  order, as in the paper (Hydrogen, Sol 7).
- **Setting B fraction** reported as a Pareto curve, not selected (Neon 5); 5-bit controls added (Sol 8, Neon 5); paired
  tests added.
- **Hot-path design** (Neon 3): struct-of-arrays cursors, O(1) code lookup, unrolled unpack, flat LUT, scratch reuse,
  `COUNT` gating.
- **Orderings** (Neon 4): deterministic tie-breaks, the `ubdf` order, and the order chosen on Train only.
- **Setting A reuses the base file** (the cap lives in the LUT), and setting B builds its low grid in place (Neon 6,
  Sol 9).
- **Budgets recomputed** (Sol 9, Neon 6): the latency subset rule; the latency protocol with page-touch prefaulting, 2
  passes, ABBA order, an anchor-drift check, cooldowns and I/O excluded from timing (Sol 9, Neon 8).
- **Evaluation** (Sol 8): trec_eval and tie-aware metrics, unjudged rate, truncated tie groups; analytical cost over
  physical cursors; `qids=` in the CLI.
- **Scoped `allow(unsafe_code)`** for `Mmap::map` (Neon 8).
- **Literature position** updated: SPLADE clipping was already tested by Mallia et al. (SIGIR 2024).
