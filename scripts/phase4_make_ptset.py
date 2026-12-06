"""Phase 4 `train-pt` set: the Train queries used ONLY to estimate term query probabilities p_t (spec §1.1).

train-pt = Phase 1 Train sample (50,000 qids, seed 13)
           minus the Phase 2 tuning set results/phase2/train_tune5k.qids (kept disjoint from p_t fitting)
           minus every query whose qid or normalized text (Phase 2 rule: lowercase [0-9a-z]+ tokens joined by
           one space) occurs in MS MARCO Dev (full, a superset of Dev Small), TREC DL 2019 or TREC DL 2020.
No qrels restriction (p_t needs queries, not judgments). Sorted by integer qid.

Writes:
  results/phase4/train_pt.qids                      (tracked; one qid per line, ascending, unique)
  results/phase4/train_pt.meta.json                 (manifest: counts, every excluded qid with its reason, the
                                                     per-model payloads with sha256, the exclusion sources)
  data/msmarco/queries.train.pt.tsv                 (qid \t text, for DeepImpact)
  data/deepimpact/queries/train_pt.deepimpact.tsv   (via scripts/deepimpact_queries.py convert)

SPLADE uses the existing encoding data/splade-v3/encoded/train_sample50k_seed13.bin filtered by the qid list.

Usage: .venv/bin/python -I scripts/phase4_make_ptset.py
"""

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SAMPLE = "data/splade-v3/encoded/train_sample50k_seed13_ids.npy"
SPLADE_BIN = "data/splade-v3/encoded/train_sample50k_seed13.bin"
TUNE = "results/phase2/train_tune5k.qids"
TRAIN_QUERIES = "data/msmarco/queries.train.tsv"
EVAL_QUERY_FILES = [
    "data/msmarco/queries.dev.tsv",
    "data/trec-dl/msmarco-test2019-queries.tsv.gz",
    "data/trec-dl/msmarco-test2020-queries.tsv.gz",
]
# Exclusion role of each source (`lsr prune pt` requires exactly these four roles).
EVAL_ROLES = dict(zip(EVAL_QUERY_FILES, ["dev", "dl19", "dl20"]))
OUT_QIDS = "results/phase4/train_pt.qids"
OUT_META = "results/phase4/train_pt.meta.json"
OUT_TSV = "data/msmarco/queries.train.pt.tsv"
OUT_DI = "data/deepimpact/queries/train_pt.deepimpact.tsv"


def norm(text):
    return " ".join(re.findall(r"[0-9a-z]+", text.lower()))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_queries(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                qid, text = line.split("\t", 1)
                yield qid, text


def main():
    ids = np.load(ROOT / SAMPLE, allow_pickle=False)
    sample = [str(x) for x in ids.tolist()]
    assert len(sample) == len(set(sample)) == 50000, "unexpected Train sample"

    tune = (ROOT / TUNE).read_text(encoding="utf-8").split()
    assert len(tune) == len(set(tune)) == 5000, "unexpected tune set"
    tune_set = set(tune)
    assert tune_set <= set(sample), "tune set is not a subset of the sample"

    texts = {}
    for qid, text in read_queries(ROOT / TRAIN_QUERIES):
        assert qid not in texts, f"duplicate train qid {qid}"
        texts[qid] = text

    eval_qids, eval_norm = set(), set()
    for rel in EVAL_QUERY_FILES:
        for qid, text in read_queries(ROOT / rel):
            eval_qids.add(qid)
            eval_norm.add(norm(text))

    excluded = []
    kept = []
    for q in sample:
        assert q in texts, f"sample qid {q} has no Train text"
        if q in tune_set:
            reason = "train_tune5k"
        elif q in eval_qids:
            reason = "eval_qid"
        elif norm(texts[q]) in eval_norm:
            reason = "eval_text"
        else:
            kept.append(q)
            continue
        excluded.append((q, reason))
    kept.sort(key=int)
    assert len(kept) == len(set(kept))
    assert not (set(kept) & eval_qids) and not (set(kept) & tune_set)

    (ROOT / "results/phase4").mkdir(parents=True, exist_ok=True)
    # Stage every output next to its destination; publish them only after all succeeded, the
    # manifest last (chunk B review, Sol F10).
    pid = os.getpid()
    tmp = {p: ROOT / f"{p}.tmp-{pid}" for p in (OUT_QIDS, OUT_TSV, OUT_DI, OUT_META)}
    try:
        qid_blob = "".join(q + "\n" for q in kept)
        tmp[OUT_QIDS].write_text(qid_blob, encoding="utf-8")
        with open(tmp[OUT_TSV], "w", encoding="utf-8") as f:
            for q in kept:
                f.write(f"{q}\t{texts[q]}\n")
        subprocess.run(
            [sys.executable, "-I", str(ROOT / "scripts/deepimpact_queries.py"), "convert", str(tmp[OUT_TSV]),
             str(tmp[OUT_DI])],
            check=True,
        )
        di_qids = [line.split("\t", 1)[0]
                   for line in tmp[OUT_DI].read_text(encoding="utf-8").splitlines() if line]
        assert di_qids == kept, "DeepImpact conversion changed the qid roster"

        reasons = {}
        for _, r in excluded:
            reasons[r] = reasons.get(r, 0) + 1
        meta = {
            "format": "train-pt-manifest v2",
            # Relative paths below resolve against the project root, given relative to this file.
            "root": "../..",
            "sample": SAMPLE,
            "sample_size": len(sample),
            "n": len(kept),
            "excluded_counts": reasons,
            # Every excluded qid with its reason (spec §1.1; chunk B review, Sol F11).
            "excluded": [{"qid": q, "reason": r} for q, r in sorted(excluded, key=lambda x: int(x[0]))],
            "eval_query_files": EVAL_QUERY_FILES,
            "normalization": "lowercase alphanumeric tokens ([0-9a-z]+) joined by one space",
            # The per-model query payloads p_t is counted from (chunk B review, Sol F1).
            "payloads": {
                "deepimpact": {
                    "format": "pretokenized",
                    "queries": OUT_DI,
                    "queries_sha256": sha256_file(tmp[OUT_DI]),
                    "qids": None,
                    "qids_sha256": None,
                },
                "splade": {
                    "format": "splade-bin",
                    "queries": SPLADE_BIN,
                    "queries_sha256": sha256_file(ROOT / SPLADE_BIN),
                    "qids": SAMPLE,
                    "qids_sha256": sha256_file(ROOT / SAMPLE),
                },
            },
            # Qid sources `lsr prune pt` must refuse; their hashes bind the exact files.
            "exclusions": [
                {"role": "train_tune5k", "path": TUNE, "kind": "qid-list", "sha256": sha256_file(ROOT / TUNE)},
                *({"role": EVAL_ROLES[p], "path": p, "kind": "queries-tsv", "sha256": sha256_file(ROOT / p)}
                  for p in EVAL_QUERY_FILES),
            ],
            "inputs_sha256": {p: sha256_file(ROOT / p)
                              for p in [SAMPLE, SPLADE_BIN, TUNE, TRAIN_QUERIES, *EVAL_QUERY_FILES]},
            "outputs_sha256": {OUT_TSV: sha256_file(tmp[OUT_TSV]), OUT_DI: sha256_file(tmp[OUT_DI])},
            "qids_sha256": hashlib.sha256(qid_blob.encode()).hexdigest(),
        }
        tmp[OUT_META].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        for p in (OUT_QIDS, OUT_TSV, OUT_DI, OUT_META):
            os.replace(tmp[p], ROOT / p)
    finally:
        for t in tmp.values():
            t.unlink(missing_ok=True)
    print(json.dumps({k: meta[k] for k in ("n", "excluded_counts", "qids_sha256")}, indent=2))

if __name__ == "__main__":
    main()
