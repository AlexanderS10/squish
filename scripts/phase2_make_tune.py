"""Phase 2 Train tuning set (leakage-free hyperparameter selection; spec §7).

Pool = Phase 1 SPLADE Train sample (50,000 qids, seed 13) ∩ qids with >= 1 train qrel, minus any
query whose qid or punctuation/case-normalized text also occurs in MS MARCO Dev (full, ⊇ Dev Small),
TREC DL 2019 or TREC DL 2020.
Tune set = seeded (13) random 5,000 of the pool, sorted by integer qid.

Writes:
  results/phase2/train_tune5k.qids             (tracked; one qid per line, ascending)
  data/msmarco/queries.train.tune5k.tsv         (qid \t text, for BM25 and DeepImpact)
  data/msmarco/qrels.train.tune5k.tsv           (train qrels restricted to the tune qids)
  results/phase2/train_tune5k.meta.json         (counts + sha256 of the qid list)

Then convert for DeepImpact with:
  python3 -I scripts/deepimpact_queries.py convert data/msmarco/queries.train.tune5k.tsv \
      data/deepimpact/queries/train_tune5k.deepimpact.tsv

Usage: .venv/bin/python -I scripts/phase2_make_tune.py [--n 5000 --seed 13]
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Evaluation query files whose texts must not appear in the tune set (spec §7, no leakage).
EVAL_QUERY_FILES = [
    "data/msmarco/queries.dev.tsv",  # superset of Dev Small
    "data/trec-dl/msmarco-test2019-queries.tsv.gz",
    "data/trec-dl/msmarco-test2020-queries.tsv.gz",
]


def norm(text):
    """Punctuation- and case-insensitive form: lowercase alphanumeric tokens joined by one space."""
    return " ".join(re.findall(r"[0-9a-z]+", text.lower()))


def read_queries(path):
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                qid, text = line.split("\t", 1)
                yield qid, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    ids = np.load(ROOT / "data/splade-v3/encoded/train_sample50k_seed13_ids.npy", allow_pickle=False)
    sample = [str(x) for x in ids.tolist()]
    assert len(sample) == len(set(sample)) == 50000, "unexpected Train sample"

    qrels_lines = {}
    with open(ROOT / "data/msmarco/qrels.train.tsv", encoding="utf-8") as f:
        for line in f:
            qid = line.split("\t", 1)[0].strip()
            if qid:
                qrels_lines.setdefault(qid, []).append(line if line.endswith("\n") else line + "\n")

    train_rows = list(read_queries(ROOT / "data/msmarco/queries.train.tsv"))
    texts = dict(train_rows)
    assert len(texts) == len(train_rows), "duplicate qids in queries.train.tsv"
    eval_qids, eval_norm = set(), set()
    for rel in EVAL_QUERY_FILES:
        for qid, text in read_queries(ROOT / rel):
            eval_qids.add(qid)
            eval_norm.add(norm(text))
    excluded = sorted(
        (q for q in sample if q in qrels_lines and (q in eval_qids or norm(texts[q]) in eval_norm)),
        key=int,
    )
    pool = sorted((q for q in sample if q in qrels_lines and q not in set(excluded)), key=int)
    assert len(pool) >= a.n, f"pool {len(pool)} < {a.n}"
    rng = random.Random(a.seed)
    tune = sorted(rng.sample(pool, a.n), key=int)
    tune_set = set(tune)

    missing = tune_set - texts.keys()
    assert not missing, f"{len(missing)} tune qids missing text"

    out_res = ROOT / "results/phase2"
    out_res.mkdir(parents=True, exist_ok=True)
    qid_blob = "".join(q + "\n" for q in tune)
    (out_res / "train_tune5k.qids").write_text(qid_blob, encoding="utf-8")
    with open(ROOT / "data/msmarco/queries.train.tune5k.tsv", "w", encoding="utf-8") as f:
        for q in tune:
            f.write(f"{q}\t{texts[q]}\n")
    n_qrels = 0
    with open(ROOT / "data/msmarco/qrels.train.tune5k.tsv", "w", encoding="utf-8") as f:
        for q in tune:
            for line in qrels_lines[q]:
                f.write(line)
                n_qrels += 1

    meta = {
        "sample": "data/splade-v3/encoded/train_sample50k_seed13_ids.npy",
        "sample_size": len(sample),
        "excluded_eval_overlap": excluded,
        "eval_query_files": EVAL_QUERY_FILES,
        "normalization": "lowercase alphanumeric tokens ([0-9a-z]+) joined by one space",
        "pool_with_train_qrels": len(pool),
        "n": a.n,
        "seed": a.seed,
        "qrels_rows": n_qrels,
        "qids_sha256": hashlib.sha256(qid_blob.encode()).hexdigest(),
    }
    (out_res / "train_tune5k.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
