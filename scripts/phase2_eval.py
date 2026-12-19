"""Evaluation bookkeeping of one quantization sweep (called by scripts/phase2_sweep.sh).

Usage: python3 -I scripts/phase2_eval.py prep    <md>   # filtered qrels + generation dir; prints the dir
       python3 -I scripts/phase2_eval.py jobs    <md>   # `set id metric` lines still to evaluate
       python3 -I scripts/phase2_eval.py collect <md>   # verify EVERYTHING, write eval.tsv & friends

<md> is the model plus PHASE2_TAG (e.g. `splade`, `bm25-pilot`).

prep:     reads results/phase2/<md>/manifest.json, checks the roster files against its hashes, and
          writes one qrels file per set restricted to that set's scored roster (so a pilot or a
          --max-queries run never averages over unswept topics) into the generation directory
          artifacts/phase2/<md>/eval/<gen>/, where <gen> hashes the manifest and the original
          qrels. For a full (non --max-queries) sweep it asserts that no qrels topic was dropped.
jobs:     the per-query trec_eval outputs missing from the generation directory. A cached file is
          kept only if it is a complete trec_eval -q output (exactly one `all` row, no duplicate
          qid, exactly the filtered qrels topics); an incomplete one is deleted and listed again.
collect:  checks that every expected (config x set x metric) per-query file exists, has its `all`
          row and covers exactly the filtered qrels topics, and that overlap.tsv has a row for every
          (config x set) over the full roster; then writes
            results/phase2/<md>/eval.tsv          config set metric value   (all sets)
            results/phase2/<md>/eval.train.tsv    the same, train rows only
            results/phase2/<md>/overlap.train.tsv overlap.tsv header + train rows only
            results/phase2/<md>/eval_gen.json     which generation these came from
          Any problem aborts before anything is written.
"""

import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "phase2_common", Path(__file__).resolve().parent / "phase2_common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


def sweep_manifest(md):
    m = C.load_manifest(md)
    if m["mode"] != "sweep":
        C.die(f"{md}: manifest mode is {m['mode']!r}, nothing to evaluate")
    names = [s["name"] for s in m["sets"]]
    if sorted(names) != sorted(C.SETS):
        C.die(f"{md}: the manifest has sets {names}; the pipeline needs exactly {list(C.SETS)}")
    C.check_rosters(md, m)
    return m


def expected_ids(m):
    return ["identity"] + list(m["configs"])


def prep(md):
    m = sweep_manifest(md)
    gd = C.gen_dir(md)
    gd.mkdir(parents=True, exist_ok=True)
    for s in m["sets"]:
        name = s["name"]
        roster = set(C.read_qids(C.results_dir(md) / s["roster_file"]))
        lines, orig = [], set()
        with open(C.QRELS[name], encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) < 4:
                    continue
                orig.add(p[0])
                if p[0] in roster:
                    lines.append(line if line.endswith("\n") else line + "\n")
        kept = {l.split()[0] for l in lines}
        if not kept:
            C.die(f"{md}/{name}: no qrels topic is in the scored roster")
        if m["max_queries"] is None and kept != orig:
            C.die(f"{md}/{name}: a full sweep must score every qrels topic, but "
                  f"{len(orig - kept)} of {len(orig)} are not in the roster")
        C.write_atomic(gd / f"qrels.{name}.tsv", "".join(lines))
        C.write_atomic(gd / f"qrels.{name}.nq", f"{len(kept)}\n")  # topics, for the worker's check
        print(f"{md}/{name}: {len(kept)} of {len(orig)} qrels topics in the roster", file=sys.stderr)
    print(gd)


def jobs(md):
    m = sweep_manifest(md)
    gd = C.gen_dir(md)
    if not (gd / "qrels.dev.tsv").exists():
        C.die(f"{gd}: run `prep` first")
    for s in C.SETS:
        want = C.read_qrels_qids(gd / f"qrels.{s}.tsv")
        for cid in expected_ids(m):
            for met in C.EVAL_METRICS[s]:
                out = gd / s / f"{cid}.{met}.tsv"
                if out.exists():
                    if C.valid_perquery(out, want):
                        continue
                    print(f"{out}: incomplete cached evaluation, deleting", file=sys.stderr)
                    out.unlink()
                run = C.RUNS / md / s / f"{cid}.trec"
                if not run.exists():
                    C.die(f"run file {run} is missing and so is its evaluation {out}")
                print(s, cid, met)


def collect(md):
    m = sweep_manifest(md)
    res = C.results_dir(md)
    gd = C.gen_dir(md)
    ids = expected_ids(m)
    roster_n = {s["name"]: s["queries"] for s in m["sets"]}

    overlap = {}
    with open(res / "overlap.tsv", encoding="utf-8") as f:
        ov_header = f.readline().rstrip("\n")
    for r in C.read_tsv(res / "overlap.tsv"):
        if (r["config"], r["set"]) in overlap:
            C.die(f"overlap.tsv: duplicate row ({r['config']}, {r['set']})")
        overlap[(r["config"], r["set"])] = r
    for s in C.SETS:
        for cid in ids:
            r = overlap.get((cid, s))
            if r is None:
                C.die(f"overlap.tsv has no row for ({cid}, {s})")
            if int(r["queries"]) != roster_n[s]:
                C.die(f"overlap.tsv ({cid}, {s}): {r['queries']} queries != roster {roster_n[s]}")
        if not (C.artifacts_dir(md) / "perquery" / f"{s}.overlap.tsv").exists():
            C.die(f"missing per-query overlap file for set {s}")

    rows = []
    for s in C.SETS:
        qrels_path = gd / f"qrels.{s}.tsv"
        if not qrels_path.exists():
            C.die(f"{qrels_path} is missing: run `prep` first")
        want = C.read_qrels_qids(qrels_path)
        for cid in ids:
            for met in C.EVAL_METRICS[s]:
                p = gd / s / f"{cid}.{met}.tsv"
                if not p.exists() or p.stat().st_size == 0:
                    C.die(f"missing evaluation {p}")
                per, allv = C.read_perquery(p)
                if set(per) != want:
                    C.die(f"{p}: covers {len(per)} topics, the filtered qrels have {len(want)}")
                rows.append((cid, s, met, f"{allv:.4f}"))

    header = "config\tset\tmetric\tvalue\n"
    C.write_atomic(res / "eval.tsv", header + "".join("\t".join(r) + "\n" for r in rows))
    C.write_atomic(res / "eval.train.tsv",
                   header + "".join("\t".join(r) + "\n" for r in rows if r[1] == "train"))
    with open(res / "overlap.tsv", encoding="utf-8") as f:
        f.readline()
        body = [l for l in f if l.rstrip("\n").split("\t")[1:2] == ["train"]]
    C.write_atomic(res / "overlap.train.tsv", ov_header + "\n" + "".join(body))
    C.write_atomic(res / "eval_gen.json", json.dumps({
        "gen": gd.name,
        "manifest_sha256": C.manifest_sha(md),
        "configs": len(ids) - 1,
        "rows": len(rows),
    }, indent=1) + "\n")
    print(f"{md}: verified {len(rows)} evaluations ({len(ids)} configs x {len(C.SETS)} sets); "
          f"wrote eval.tsv, eval.train.tsv, overlap.train.tsv", file=sys.stderr)


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("prep", "jobs", "collect"):
        sys.exit(__doc__)
    md = sys.argv[2]
    C.split_model(md)
    {"prep": prep, "jobs": jobs, "collect": collect}[sys.argv[1]](md)


if __name__ == "__main__":
    main()
