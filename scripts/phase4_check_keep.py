"""Independent (second-language) keep-set check of a Phase 4 pruned artifact (spec §4.2).

Re-derives, in numpy, the removal key (pi, h, t, d) of every posting of the checked terms straight from the raw
.rinv, keeps exactly the postings with key > K*, and compares (term, docid) with the postings decoded from the .lsx
by `lsr lsx dump-terms`. Shares no code with the Rust selection or verifier.

Terms are processed in batches of about --batch-postings source postings, so memory stays bounded even with
--all-terms. The sample (default) covers --terms terms with postings, up to --empty-terms terms without any, and the
K* term; --all-terms covers every term id, and also checks the total retained count.

Not covered here (the Rust `lsr prune verify` covers them): the `qp` pipeline (its priority needs the codebook
thresholds; reported as status SKIP), the global budget and the codebooks.

Output: one JSON object with status OK, FAIL or SKIP (also written atomically to --out, if given, binding the
artifact's .lsx/meta.json hashes and the pt hash); the exit status is 1 on FAIL.

Usage: .venv/bin/python -I scripts/phase4_check_keep.py --lsx A.lsx --rinv X.rinv --pt pt_counts.tsv
       [--terms 2000] [--empty-terms 100] [--all-terms] [--seed 13] [--batch-postings 2000000]
       [--lsr target/release/lsr] [--out keepcheck.json]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rinv_arrays(path):
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    assert bytes(raw[:8]) == b"LSRINV01", "bad magic"
    nd, nt, npost = (int(x) for x in np.frombuffer(raw[8:32], dtype="<u8"))
    off_end = 32 + 8 * (nt + 1)
    offsets = np.frombuffer(raw[32:off_end], dtype="<u8").astype(np.int64)
    d0 = off_end
    w0 = d0 + 4 * npost + 4 * (npost % 2)
    assert len(raw) == w0 + 4 * npost, "bad length"
    assert offsets[0] == 0 and offsets[-1] == npost and np.all(np.diff(offsets) >= 0), "bad offsets"
    docids = np.frombuffer(raw[d0:d0 + 4 * npost], dtype="<u4")
    weights = np.frombuffer(raw[w0:w0 + 4 * npost], dtype="<f4")
    return nd, nt, npost, offsets, docids, weights


def read_pt(path, nt):
    header, counts, qsum = {}, np.zeros(nt, dtype=np.uint64), None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                k, v = line[1:].strip().split("=", 1)
                header[k.strip()] = v.strip()
            elif line:
                parts = line.split("\t")
                t, n = int(parts[0]), int(parts[1])
                counts[t] = n
                if len(parts) == 3:
                    if qsum is None:
                        qsum = np.zeros(nt, dtype=np.float64)
                    qsum[t] = np.frombuffer(int(parts[2].removeprefix("0x"), 16).to_bytes(8, "little"),
                                            dtype="<f8")[0]
    return header, int(header["N"]), counts, qsum


def factors(arm, n_big, counts, qsum, df, total):
    """Per-term factor f_t for every term id (spec §1.2)."""
    n = counts.astype(np.float64)
    big = np.float64(n_big + 1)
    if arm in ("a0", "a0c"):
        return np.ones(len(n))
    if arm == "a1":
        return big / (n + 1.0)
    if arm == "a0p5":
        return np.sqrt(big / (n + 1.0))
    if arm == "am1":
        return (n + 1.0) / big
    if arm == "df":
        d = df.astype(np.float64)
        return np.where(d > 0, np.float64(total) / np.where(d > 0, d, 1.0), 1.0)
    if arm == "qw":
        acc = 0.0
        for x in qsum.tolist():  # left-to-right, like Rust's Iterator::sum (no compensation)
            acc += x
        mean = acc / float(int(counts.sum()))
        return np.where(n > 0, qsum / np.where(n > 0, n, 1.0), mean)
    raise SystemExit(f"unknown arm {arm}")


def mix64(x):
    x = x.astype(np.uint64)
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def batches(terms, df, limit):
    """Consecutive runs of `terms` holding about `limit` source postings each."""
    out, cur, size = [], [], 0
    for t in terms.tolist():
        cur.append(t)
        size += int(df[t])
        if size >= limit:
            out.append(np.asarray(cur, dtype=np.int64))
            cur, size = [], 0
    if cur:
        out.append(np.asarray(cur, dtype=np.int64))
    return out


def expected_batch(batch, offsets, df, docids, weights, f_all, seed, ks):
    """(term, docid) of the kept postings of `batch`, in dump order (terms as listed, docids ascending)."""
    lens = df[batch]
    if len(batch) > 1 and np.all(np.diff(batch) == 1):
        idx = np.arange(offsets[batch[0]], offsets[batch[-1] + 1], dtype=np.int64)
    elif lens.sum() > 0:
        idx = np.concatenate([np.arange(offsets[t], offsets[t + 1], dtype=np.int64) for t in batch.tolist()])
    else:
        idx = np.zeros(0, dtype=np.int64)
    t = np.repeat(batch, lens).astype(np.uint64)
    d = docids[idx].astype(np.uint64)
    if ks is None:
        return t, d
    ks_pi, ks_h, ks_t, ks_d = ks
    pi = weights[idx].astype(np.float64) * f_all[t.astype(np.int64)]
    h = mix64(np.uint64(seed) ^ ((t << np.uint64(32)) | d))
    keep = (pi > ks_pi) | ((pi == ks_pi) & (
        (h > ks_h) | ((h == ks_h) & ((t > ks_t) | ((t == ks_t) & (d > ks_d))))))
    return t[keep], d[keep]


def dumped_batch(lsr, lsx, batch, tmp):
    """(term, docid) of the decoded postings of `batch`, via the binary `(u32, u32)` dump."""
    tfile = os.path.join(tmp, "terms.txt")
    out = os.path.join(tmp, "dump.bin")
    Path(tfile).write_text("".join(f"{t}\n" for t in batch.tolist()))
    subprocess.run([lsr, "lsx", "dump-terms", "--binary", "--lsx", lsx, "--terms", tfile, "--out", out],
                   check=True, stdout=subprocess.DEVNULL)
    pairs = np.fromfile(out, dtype="<u4")
    os.unlink(out)
    assert len(pairs) % 2 == 0, "truncated dump"
    pairs = pairs.reshape(-1, 2).astype(np.uint64)
    return pairs[:, 0].copy(), pairs[:, 1].copy()


def first_mismatch(et, ed, gt, gd):
    """The term of the first differing (term, docid) row, or None if the batches are equal."""
    m = min(len(et), len(gt))
    diff = np.flatnonzero((et[:m] != gt[:m]) | (ed[:m] != gd[:m]))
    if len(diff):
        i = int(diff[0])
        return int(min(et[i], gt[i]))
    if len(et) != len(gt):
        return int(et[m]) if len(et) > m else int(gt[m])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lsx", required=True)
    ap.add_argument("--rinv", required=True)
    ap.add_argument("--pt", required=True)
    ap.add_argument("--terms", type=int, default=2000)
    ap.add_argument("--empty-terms", type=int, default=100)
    ap.add_argument("--all-terms", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--batch-postings", type=int, default=2_000_000)
    ap.add_argument("--lsr", default="target/release/lsr")
    ap.add_argument("--out", help="also write the JSON record here atomically (only status OK or SKIP)")
    a = ap.parse_args()

    meta = json.loads(Path(a.lsx + ".meta.json").read_text())["prune"]
    if meta["pipeline"] == "qp":
        emit({"artifact": meta["artifact_id"], "status": "SKIP", "all_terms": a.all_terms,
              "reason": "qp priorities need the codebook thresholds; covered by lsr prune verify"}, a, meta)
        return
    pt_sha = sha256_file(a.pt)
    assert pt_sha == meta["pt_counts_sha256"], f"{a.pt} is not the pt_counts this artifact was built with"
    nd, nt, npost, offsets, docids, weights = rinv_arrays(a.rinv)
    assert npost == meta["total_postings"], "rinv posting count differs from the record"
    _, n_big, counts, qsum = read_pt(a.pt, nt)
    df = np.diff(offsets)
    f_all = factors(meta["arm"], n_big, counts, qsum, df, npost)

    ks = meta["k_star"]
    if ks is not None:
        ks_key = (np.frombuffer(int(ks["pi_bits"], 16).to_bytes(8, "little"), dtype="<f8")[0],
                  np.uint64(int(ks["h"], 16)), np.uint64(ks["t"]), np.uint64(ks["d"]))
    else:
        ks_key = None

    if a.all_terms:
        terms = np.arange(nt, dtype=np.int64)
    else:
        rng = np.random.default_rng(a.seed)
        nonempty, empty = np.flatnonzero(df > 0), np.flatnonzero(df == 0)
        picked = [rng.choice(nonempty, size=min(a.terms, len(nonempty)), replace=False),
                  rng.choice(empty, size=min(a.empty_terms, len(empty)), replace=False)]
        if ks is not None:
            picked.append(np.array([ks["t"]]))
        terms = np.unique(np.concatenate(picked).astype(np.int64))

    bad, checked, kept = [], 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for batch in batches(terms, df, a.batch_postings):
            et, ed = expected_batch(batch, offsets, df, docids, weights, f_all, meta["seed"], ks_key)
            gt, gd = dumped_batch(a.lsr, a.lsx, batch, tmp)
            checked += int(df[batch].sum())
            kept += len(gt)
            t = first_mismatch(et, ed, gt, gd)
            if t is not None:
                bad.append(t)
                break
    out = {"artifact": meta["artifact_id"], "terms": len(terms), "all_terms": a.all_terms,
           "postings_checked": checked, "postings_kept": kept, "first_bad": bad}
    if a.all_terms and not bad and kept != meta["retained"]:
        bad.append("retained-total")
    out["status"] = "FAIL" if bad else "OK"
    emit(out, a, meta)
    if bad:
        sys.exit(1)


def emit(out, a, meta):
    """Prints the record; with --out, also publishes it atomically with the hashes it covers."""
    print(json.dumps(out))
    if a.out and out["status"] != "FAIL":
        out = {**out, "lsx_sha256": sha256_file(a.lsx), "meta_sha256": sha256_file(a.lsx + ".meta.json"),
               "pt_sha256": sha256_file(a.pt), "artifact_id": meta["artifact_id"]}
        tmp = f"{a.out}.tmp-{os.getpid()}"
        try:
            with open(tmp, "x", encoding="utf-8") as f:
                f.write(json.dumps(out) + "\n")
            json.loads(Path(tmp).read_text(encoding="utf-8"))
            os.replace(tmp, a.out)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


if __name__ == "__main__":
    main()
