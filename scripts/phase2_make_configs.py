"""Writes the Phase 2 quantization config grid (spec §4.4, rev. 2) to scripts/phase2_configs.json.

Usage: python3 -I scripts/phase2_make_configs.py
"""

import json
from pathlib import Path

BITS = [8, 6, 5, 4, 3]
FLOOR_Q = [0.1, 1, 5, 10, 25]  # posting percentiles (%), lin-floor
LOG_Q = [0, 0.1, 1, 5, 10, 25]  # q = 0 -> native min (negative control)
P = [0, 1, 2]


def qtag(q):
    return str(q).replace(".", "p") if q != int(q) else str(int(q))


def grid():
    out = []
    for b in BITS:
        out.append({"id": f"lin-raw-b{b}", "family": "lin-raw", "b": b, "scope": "global"})
        for q in FLOOR_Q:
            out.append({"id": f"lin-floor-q{qtag(q)}-b{b}", "family": "lin-floor", "b": b, "q": q, "scope": "global"})
        for q in LOG_Q:
            out.append({"id": f"log-q{qtag(q)}-b{b}", "family": "log", "b": b, "q": q, "scope": "global"})
        for p in P:
            out.append({"id": f"kmeans-p{p}-b{b}", "family": "kmeans", "b": b, "p": p, "scope": "global"})
        out.append({"id": f"quantile-b{b}", "family": "quantile", "b": b, "scope": "global"})
        out.append({"id": f"lin-pt-b{b}", "family": "lin-raw", "b": b, "scope": "per-term"})
        for p in P:
            out.append({"id": f"kmeans-pt-p{p}-b{b}", "family": "kmeans", "b": b, "p": p, "scope": "per-term"})
        out.append({"id": f"kmeans-pt-p1-fx-b{b}", "family": "kmeans", "b": b, "p": 1, "scope": "per-term",
                    "pt_min_df": 65536})
        out.append({"id": f"quantile-pt-b{b}", "family": "quantile", "b": b, "scope": "per-term"})
    ids = [c["id"] for c in out]
    assert len(ids) == len(set(ids)) == 110, len(ids)
    return out


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "phase2_configs.json"
    path.write_text(json.dumps(grid(), indent=1) + "\n")
    print(f"wrote {path} ({len(grid())} configs)")
