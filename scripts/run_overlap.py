"""Overlap@k between two TREC run files (mean over queries of |top-k(A) ∩ top-k(B)| / k).

Usage: python3 -I scripts/run_overlap.py RUN_A RUN_B [--k 10 --k 1000] [--min-overlap10 X]
Exits nonzero if --min-overlap10 is given and mean Overlap@10 is below it.
"""
import json
import sys


def top(path, k):
    runs = {}
    for line in open(path):
        q, _, d, r, _s, _n = line.split()
        if int(r) <= k:
            runs.setdefault(q, set()).add(d)
    return runs


def overlap(a, b, k):
    A, B = top(a, k), top(b, k)
    qs = sorted(set(A) | set(B))
    vals = [len(A.get(q, set()) & B.get(q, set())) / k for q in qs]
    return {"k": k, "queries": len(qs), "mean": sum(vals) / len(vals), "min": min(vals),
            "identical_queries": sum(v == 1.0 for v in vals)}


if __name__ == "__main__":
    args = sys.argv[1:]
    a, b = args[0], args[1]
    ks = [int(args[i + 1]) for i, x in enumerate(args) if x == "--k"] or [10, 1000]
    thr = float(args[args.index("--min-overlap10") + 1]) if "--min-overlap10" in args else None
    rep = {"run_a": a, "run_b": b, "overlap": [overlap(a, b, k) for k in ks]}
    print(json.dumps(rep, indent=2))
    o10 = next((o["mean"] for o in rep["overlap"] if o["k"] == 10), None)
    if thr is not None and (o10 is None or o10 < thr):
        sys.exit(f"OVERLAP GATE FAILED: Overlap@10 {o10} < {thr}")
