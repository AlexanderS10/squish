# Phase 0 Implementation Spec — Ingestion, In-RAM Inversion, Exhaustive Oracle, Gate 0

Project root: `/Users/Alex/Projects/Assignments/WSE_Assignments/Final_Project` (read `AGENTS.md`, `PLAN.md`, `DATA.md` there).
Machine: macOS, Intel i9-8950HK, 6 cores / 12 threads, 32 GB RAM, x86_64 little-endian. Rust 1.99 (edition 2024).

Goal of Phase 0: build **raw (unquantized `f32`) inverted indexes** for SPLADE-v3, DeepImpact and BM25 over the same
8,841,823 MS MARCO v1 passages (docID == MS MARCO passage id, 0..8,841,822), run **exhaustive** (exact) retrieval, emit
TREC run files, and pass **Gate 0**:

| Check | Target |
|---|---|
| SPLADE-v3 exhaustive top-10 vs bundled `groundtruth.tsv` | ~100% tie-aware match |
| SPLADE-v3 Dev Small MRR@10 | ≈ 0.40 (paper: 40.2) |
| DeepImpact Dev Small MRR@10 | ≈ 0.325 (Pyserini: 0.3252) |
| BM25 (k1=0.82, b=0.68) Dev Small MRR@10 | ≈ 0.187 (Anserini: 0.1874); BM25 (k1=0.9,b=0.4) ≈ 0.184 |
| BM25 DL19 / DL20 (bonus) | nDCG@10 ≈ 0.50 / 0.49 (Anserini BM25 default) |

Everything in this phase is the *oracle* that later quantization / pruning / MaxScore work is measured against, so
**correctness and determinism beat cleverness**.

---

## 1. Workspace layout

```
Cargo.toml                 # [workspace], members below, default-members = ["crates/cli"]
.cargo/config.toml         # [build] rustflags = ["-C", "target-cpu=native"]
crates/common/             # shared types, ranking order, TREC writer, vocab, npy reader, gz-aware open, rss
crates/ingest/             # source readers: SPLADE Seismic .bin, DeepImpact JSONL.gz, BM25 collection.tsv + analyzer; query readers
crates/index/              # ForwardSource trait, ForwardCsr, parallel 2-pass counting inversion, .rinv file format, stats
crates/query/              # exhaustive TAAT search, top-k, ground-truth check
crates/cli/                # binary `lsr` (clap derive) wiring everything together
scripts/gate0.sh           # end-to-end Gate 0 runner (build → search → trec_eval → results/gate0.tsv)
```

Workspace settings: `edition = "2024"`, `[workspace.lints.clippy] all = "warn"`. `[profile.release]`: `opt-level = 3`,
`lto = "thin"`, `codegen-units = 1`, `debug = "line-tables-only"`. Unsafe code is allowed **only** in `ingest` (mmap
reinterpretation) and `index` (disjoint parallel scatter); every `unsafe` block needs a `// SAFETY:` comment. Other
crates: `#![forbid(unsafe_code)]`.

Allowed dependencies (pin to current stable major versions): `rayon`, `memmap2`, `flate2`, `serde` (derive),
`serde_json`, `clap` (derive), `anyhow`, `bytemuck`, `rustc-hash`, `rust-stemmers`, `libc`. Ask nothing else in.

`.gitignore` already ignores `target/ data/ indexes/ logs/ runs/ *.bin *.npy *.tar *.gz`. Do **not** touch `data/`.

---

## 2. `common`

- `pub type DocId = u32; pub type TermId = u32;`
- `pub struct ScoredDoc { pub doc: DocId, pub score: f32 }`
- **Ranking order (must match `trec_eval`)**: `trec_eval` re-sorts each query's results by score descending and breaks
  exact score ties by **docno string, descending, `strcmp` order** (it ignores the rank column). Implement
  `pub fn docno_lex_cmp(a: u32, b: u32) -> Ordering` comparing the *decimal strings* of `a` and `b` (e.g. "9" > "10")
  without heap allocation, and `pub fn rank_cmp(a: &ScoredDoc, b: &ScoredDoc) -> Ordering` where `Less` = ranks
  earlier: `b.score.total_cmp(&a.score)` then `docno_lex_cmp(b.doc, a.doc)`. This is a strict total order.
- `pub fn write_trec_run(w: &mut impl Write, qid: &str, results: &[ScoredDoc], run_name: &str)` — lines
  `qid Q0 doc rank score run_name`, rank 1-based, score printed with Rust `{}` Display for `f32` (shortest
  round-trip repr, so distinct f32 scores never print equal). `results` must already be sorted by `rank_cmp`.
- `pub struct QuerySet { pub qids: Vec<String>, pub terms: Vec<Vec<(TermId, f32)>> }` — one entry per query, terms
  deduplicated (sum weights of duplicates), sorted by TermId, weights > 0.
- `Vocab`: `Vec<String>` id→term with `save(path)` / `load(path)` as UTF-8 text, one term per line in id order; refuse
  terms containing `\n` or `\t`. Plus `fn lookup_map(&self) -> FxHashMap<&str, TermId>`.
- `npy`: `pub fn read_npy_unicode_1d(path) -> Result<Vec<String>>` supporting **only** dtype `'<U{n}'`,
  `fortran_order: False`, 1-D shape, npy versions 1.0/2.0/3.0. Parse the header dict textually; **reject everything
  else (especially any `'O'`/object dtype — never unpickle)**. Each element is `n` little-endian UTF-32 code units,
  NUL-padded on the right. Also a convenience `read_npy_u32_ids(path) -> Vec<u32>` that parses each string as `u32`.
- `open_maybe_gz(path) -> Box<dyn BufRead>` (flate2 `MultiGzDecoder` if path ends in `.gz`, 1 MiB buffers).
- `read_tsv_lines`: helpers must strip a trailing `\r` (the TREC DL query files use CRLF line endings!).
- `peak_rss_bytes()` via `libc::getrusage(RUSAGE_SELF)`; on macOS `ru_maxrss` is in **bytes** (on Linux KiB — handle with `cfg`).

---

## 3. `index`

### ForwardSource
```rust
pub trait ForwardSource: Sync {
    /// Exclusive upper bound on doc ids (num_docs = max_doc_id + 1).
    fn num_docs(&self) -> u32;
    fn num_terms(&self) -> u32;
    /// Visit every doc in `range` in strictly ascending doc-id order. Docs with no postings may be skipped.
    /// `terms`/`weights` have equal length; weights are finite and > 0; no duplicate terms within a doc.
    fn visit_range(&self, range: Range<u32>, f: &mut dyn FnMut(DocId, &[TermId], &[f32]));
}
```
`ForwardCsr { doc_offsets: Vec<u64> /* len num_docs+1 */, terms: Vec<TermId>, weights: Vec<f32>, num_terms: u32 }`
implements it (doc `d` owns `[doc_offsets[d], doc_offsets[d+1])`).

### InvertedIndex
```rust
pub struct InvertedIndex { pub num_docs: u32, pub offsets: Vec<u64> /* len V+1 */, pub docids: Vec<DocId>, pub weights: Vec<f32> }
impl InvertedIndex { pub fn num_terms(&self)->u32; pub fn num_postings(&self)->u64; pub fn list(&self, t: TermId) -> (&[DocId], &[f32]); }
```
Invariant: each list has strictly ascending docids, every weight finite and > 0.

### Parallel two-pass counting inversion — `pub fn invert(src: &impl ForwardSource) -> InvertedIndex`
1. Split `0..num_docs` into `C` contiguous doc chunks (`C ≈ 4 × rayon threads`).
2. Pass 1 (parallel over chunks): per-chunk term counts `counts[c][t]` (use `u32`; store chunk counts as one flat
   `Vec<u32>` of `C × V` — note BM25's V may be ~3M, so `C × V × 4` bytes must stay well under 1 GB: cap `C` accordingly).
3. Global `offsets[t]` = prefix sum of df; per-chunk write cursors `cursor[c][t] = offsets[t] + Σ_{c'<c} counts[c'][t]`.
4. Allocate `docids`/`weights` of exact total length **once** (no growth, no second copy).
5. Pass 2 (parallel over chunks): scatter each posting to `cursor[c][t]++`. Chunks write disjoint index ranges, so use a
   `Send + Sync` raw-pointer wrapper with documented SAFETY. Because chunks are ascending doc ranges and each chunk visits
   docs ascending, every list ends up sorted with no sort step.
6. Debug-assert invariants; in release run an O(P) validation pass (sortedness, weights > 0, counts) — it's cheap.

Log progress + elapsed time to stderr.

### `.rinv` file (raw inverted index), all little-endian
```
[0..8)   magic b"LSRINV01"
u64 num_docs, u64 num_terms, u64 num_postings
u64 offsets[num_terms + 1]
u32 docids[num_postings]
u32-pad to 8-byte boundary if needed
f32 weights[num_postings]
```
`save(path)` (BufWriter 8 MiB, `bytemuck::cast_slice`), `load(path)` (read straight into pre-sized Vecs via
`bytemuck::cast_slice_mut`; validate exact file length and `offsets[V] == num_postings`). Sidecars: `<path>.vocab`
(Vocab text) and `<path>.meta.json` (model name, source paths, build params like k1/b, build seconds, peak RSS, and
`IndexStats`).

`IndexStats` (serde): num_docs, num_terms, non-empty terms, num_postings, avg postings/doc, avg/max list length,
weight min/max/mean, and dropped-posting counts reported by the source (zeros / non-finite).

---

## 4. `ingest`

### SPLADE-v3 (Seismic binary), `data/splade-v3/`
Format: `u32 n_vectors`, then per vector `u32 nnz`, `nnz × u32` component ids (ascending), `nnz × f32` values.
- **`documents.bin` rows are NOT in passage-id order.** `doc_ids.npy` (`<U7`, len 8,841,823) gives the pid of row *i*;
  it is a permutation of 0..8,841,822 (60 shuffled contiguous shards). Verify it is a permutation (error otherwise).
- `SpladeDocs::open(docs_bin, doc_ids_npy, num_terms)`: `memmap2` the file (read-only), walk it once to record each
  row's byte offset (`Vec<u64>`), verifying bounds and that the walk ends exactly at EOF; build `pid_to_row: Vec<u32>`.
- `ForwardSource::visit_range` walks **pids** ascending, maps pid→row→offset and reinterprets the mmap bytes as
  `&[u32]`/`&[f32]` (offsets are multiples of 4 and the mapping is page-aligned → `bytemuck::try_cast_slice` works;
  fall back to an error, never UB). Validate: component ids `< num_terms` and strictly ascending; weights finite.
  **Drop** postings with weight `<= 0` and count them (report, don't fail). Do **not** copy the 12 GB file into RAM.
- Vocab from `token_to_id_mapping.json` (`{"term": id}`, 28,638 entries, ids dense 0..28,637 — verify).
- Queries: `read_seismic_queries(queries_bin, queries_ids_npy) -> QuerySet` (6,980 Dev Small queries; ids order
  matches `data/msmarco/queries.dev.small.tsv`).

### DeepImpact, `data/deepimpact/msmarco-passage-deepimpact/docs00..docs17.json.gz`
One JSON object per line: `{"id": 0, "contents": "...", "vector": {"term": 65.0, ...}}`. `id` is a JSON integer
(accept a numeric string too). Weights are integer-valued floats (8-bit impacts 0..255).
- Parse shards in parallel (rayon, one task per shard). Use serde with borrowed keys
  (`#[serde(borrow)] vector: HashMap<Cow<'a, str>, f32>`, and **do not declare `contents`** so it is skipped).
- Each shard builds a local vocab + local forward arrays; then merge: final vocab = all terms **sorted
  lexicographically** (deterministic regardless of thread timing), remap local ids → global ids.
- **Drop zero weights** (they exist, e.g. `"how": 0.0`) and count them; count non-integral weights too (expect 0).
- Docs must cover each id in 0..8,841,822 exactly once (shards are contiguous id ranges; sort shards by first id,
  verify consecutive). Produce a `ForwardCsr` in pid order. Free it after inversion.
- Queries: `read_pretokenized_queries(path, vocab) -> QuerySet` for
  `data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz` (`qid \t space-separated terms`): weight 1.0
  per occurrence, unknown terms dropped and counted (report).

### BM25, `data/bm25/collection.tsv` (`pid \t passage`, 8,841,823 lines, 3.06 GB)
**Analyzer** (approximate Anserini `DefaultEnglishAnalyzer`; same function for docs and queries):
1. Lowercase (Unicode `to_lowercase`).
2. Tokens = maximal runs of Unicode alphanumeric chars, where an apostrophe (`'` or `’`) **between two alphanumerics**
   stays inside the token.
3. Strip a trailing possessive `'s` / `’s`; then remove any remaining apostrophes inside the token.
4. Drop Lucene's English stopwords (exactly): a an and are as at be but by for if in into is it no not of on or such
   that the their then there these they this to was will with.
5. Stem with `rust_stemmers::Stemmer::create(Algorithm::English)`.

Ingestion: mmap or read the file, split into ~`4 × threads` byte ranges aligned to `\n`, tokenize in parallel with local
vocab maps + per-doc term-frequency counts (FxHashMap, reuse buffers), merge vocabs (sorted lexicographically), remap.
Record doc length `dl` = number of analyzed tokens (after stopword removal). Verify pids cover 0..N-1 exactly once.

**Impacts (Lucene BM25)**: `N` docs, `df_t`, `avgdl = Σ dl / N`;
`idf_t = ln(1 + (N − df_t + 0.5) / (df_t + 0.5))`, `w(t,d) = idf_t · tf / (tf + k1 · (1 − b + b · dl / avgdl))`,
computed in `f64`, stored `f32`. `k1`, `b` are build parameters (defaults 0.82 / 0.68) recorded in meta.json.
Query weights = term count in the analyzed query. Expect vocab ~2–3M, postings ~300–400M.

### Text queries
`read_text_queries(path, vocab, analyzer) -> QuerySet` for `qid \t text` files, `.gz` allowed, CRLF-safe:
`data/msmarco/queries.dev.small.tsv`, `data/trec-dl/msmarco-test2019-queries.tsv.gz`, `...2020...`.

---

## 5. `query`

`pub fn exhaustive_search(index: &InvertedIndex, queries: &QuerySet, k: usize) -> Vec<SearchResult>` with
`SearchResult { top: Vec<ScoredDoc> /* sorted by rank_cmp, len ≤ k */, postings_visited: u64, micros: u64 }`.
- Parallel over queries with rayon `map_init` giving each worker its own dense `Vec<f32>` accumulator of length
  `num_docs` (reused; re-zero only after use).
- Term-at-a-time: for each query term in **TermId order**, for each posting `acc[d] += w_q * w_d` (`f32`).
  Deterministic accumulation order (same order every run).
- Top-k: scan `acc`, consider docs with `acc[d] > 0`, maintain a size-k binary heap keyed by `rank_cmp` (the heap root
  = currently worst kept doc), then sort the survivors by `rank_cmp`. Re-zero the accumulator (`fill(0.0)` is fine).
- Output order must be exactly `rank_cmp` order so TREC rank == trec_eval rank.

`pub fn check_groundtruth(...)` for SPLADE: `groundtruth.tsv` = `query_pos \t doc_row \t rank \t score` (0-based rows of
`queries.bin` / `documents.bin`; exact top-10 by inner product). Map `doc_row → pid` via `doc_ids.npy` and
`query_pos → qid` via `queries_ids.npy`. Per query compare our top-10 to theirs:
- `exact`: identical pid sets;
- `tie_aware`: every pid in the symmetric difference has a score within `1e-4 · max(1, |s10|)` of the respective 10th
  score (use our own top-k list to get our score; theirs from the file);
- `max_abs_score_diff` over pids present in both; list up to 20 failing qids with details.
Return a serde report (JSON) and print a summary.

---

## 6. `cli` — binary `lsr`
```
lsr build splade     --docs data/splade-v3/documents.bin --doc-ids data/splade-v3/doc_ids.npy \
                     --vocab data/splade-v3/token_to_id_mapping.json --out indexes/splade-v3.f32.rinv
lsr build deepimpact --dir data/deepimpact/msmarco-passage-deepimpact --out indexes/deepimpact.f32.rinv
lsr build bm25       --collection data/bm25/collection.tsv [--k1 0.82 --b 0.68] --out indexes/bm25-k1_0.82-b_0.68.f32.rinv
lsr search --index <rinv> --format splade-bin|pretokenized|text --queries <path> [--qids <npy, splade only>] \
           [--k 1000] --run-name <name> --out runs/<name>.trec [--report results/<name>.search.json]
lsr check-gt --run runs/<name>.trec --groundtruth data/splade-v3/groundtruth.tsv \
             --doc-ids data/splade-v3/doc_ids.npy --qids data/splade-v3/queries_ids.npy [--report <json>]
lsr stats --index <rinv>
```
`search --format text` needs the analyzer (it reads the `.vocab` sidecar); `pretokenized` maps whitespace tokens through
the vocab; `splade-bin` uses component ids directly. The search report has: #queries, #empty queries, total & mean
postings visited, wall seconds, mean/median/p99 per-query micros, threads, peak RSS. Note for the run file: `check-gt`
needs our scores, so it reads them from the run file (top-k ≥ 10).

---

## 7. `scripts/gate0.sh`
Bash, `set -euo pipefail`, run from project root, uses `cargo run --release -p cli --` (or the built
`target/release/lsr`). Builds the indexes that are missing (skip if `.rinv` exists), runs the searches, runs
`/usr/local/bin/trec_eval` and appends rows to `results/gate0.tsv` (`run \t qrels \t metric \t value`). Exact flags:
- Dev Small (`data/msmarco/qrels.dev.small.tsv`, binary): `trec_eval -c -M 10 -m recip_rank` and `trec_eval -c -m recall.1000`
- DL19/DL20 (`data/trec-dl/2019qrels-pass.txt`, `2020qrels-pass.txt`, graded): `trec_eval -c -l 2 -M 10 -m recip_rank`,
  `trec_eval -c -m ndcg_cut.10`, `trec_eval -c -l 2 -m recall.1000`
Runs: `splade-v3.f32` (Dev Small + check-gt), `deepimpact.f32` (Dev Small), `bm25-k1_0.82-b_0.68` (Dev Small, DL19,
DL20), `bm25-k1_0.9-b_0.4` (Dev Small, DL19, DL20). Also copies each `*.search.json` / gt report into `results/`.

---

## 8. Tests (`cargo test`, must be fast — no real data)
- `docno_lex_cmp` / `rank_cmp`: "9" vs "10", equal scores, total order properties (sort is stable & matches a
  reference implementation using `to_string()`), NaN never appears (assert).
- TREC writer formatting.
- npy reader: hand-built `<U7` file bytes round-trip; rejects `'|O'`, fortran order, 2-D shapes.
- Seismic parser on a tiny synthetic file with a shuffled row→pid permutation; rejects truncated files / non-ascending ids.
- `invert` on random small forward data == naive reference inversion; lists sorted; run with several chunk counts.
- `.rinv` save/load round-trip (tempdir under `std::env::temp_dir()`).
- Analyzer: "What is Paula Deen's brother?" → `["what","paula","deen","brother"]` (stems as rust-stemmers outputs);
  stopwords removed; "don't" → "dont"; CRLF stripped.
- DeepImpact line parsing incl. zero-weight drop and vocab merge determinism (two shard orders → same vocab/ids).
- `exhaustive_search` on a toy index == brute force scoring + `rank_cmp` sort, including ties.
- `check_groundtruth` on a toy example with a tie at rank 10.

## 9. Acceptance (writer must report)
`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` clean, `cargo test` green, `cargo build --release`
succeeds. Do **not** run the full 8.8M-doc builds (the orchestrator will). A quick smoke run on the real data is OK only
if bounded (e.g. `lsr search` is not possible without an index; skip it).
