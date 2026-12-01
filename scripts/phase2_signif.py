"""Paired two-sided randomization tests for the selected 4-bit configs (spec section 6.4).

Usage: python3 -I scripts/phase2_signif.py [--tag=TAG | --tag TAG] [model ...]   (default: splade deepimpact bm25)
           [--permutations 10000] [--seed 13]

`--tag` is the PHASE2_TAG of the run: model directories are `<model><TAG>`, the selection is read
from selected<TAG>.tsv and the output is significance<TAG>.tsv (a pilot never writes the real file).

For every selected config with b == 4 of each model (results/phase2/selected.tsv) the script tests
  <config> vs identity (the exact native-weight oracle)   and   <config> vs lin-raw-b4
on  Dev Small RR@10  (all 6,980 queries),  DL19 nDCG@10 (43 judged topics)  and
DL20 nDCG@10 (54 judged topics), using the per-query trec_eval files of the evaluation generation
(artifacts/phase2/<md>/eval/<gen>/<set>/<id>.<metric>.tsv). Output: results/phase2/significance<TAG>.tsv
(written atomically). Before testing, each model must pass `verify_generation` (finished sweep, rosters,
current evaluation generation for these manifest + qrels files) and `verify_selection` (selected<TAG>.tsv
equals the selection recomputed from the current Train inputs); every row records the manifest sha256,
generation and partial flag.

Test: sign-flip randomization of the per-query differences d_i = a_i - b_i; the statistic is
|mean(d)|; p = (1 + #{perm : |mean_perm| >= |mean_obs|}) / (1 + N); seeded with `random.Random(seed)`
afresh for every test, so each row is reproducible on its own.

Per-query files: `trec_eval -q -c` prints one row per qrels topic (0 for a topic without retrieved
documents). Each file must cover EXACTLY the topics of the generation's filtered qrels
(roster x qrels) or the script aborts; n == 0 is an error. Queries with d_i == 0 do not change any permuted mean and are dropped from the loop (`n_nonzero`).

DL is low-powered (n = 43 / 54): treat DL p-values as indicative only.
"""

import argparse
import importlib.util
import random
import sys
from operator import mul
from pathlib import Path

_dir = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("phase2_common")
SEL = _load("phase2_select")

RESULTS = C.RESULTS
TESTS = [("dev", "rr10"), ("dl19", "ndcg10"), ("dl20", "ndcg10")]
BASELINE = "lin-raw-b4"
HEADER = [
    "model", "config", "vs", "set", "metric", "n", "n_nonzero", "mean_config", "mean_vs",
    "mean_diff", "p_value", "permutations", "note", "manifest_sha256", "gen", "partial",
]


def randomization_p(diffs, permutations, seed):
    """Two-sided sign-flip p-value for mean(diffs) == 0."""
    nz = [d for d in diffs if d != 0.0]
    obs = abs(sum(nz))
    if not nz:
        return 1.0, 0
    rng = random.Random(seed)
    eps = 1e-12 * max(1.0, len(nz))
    ge = 0
    pm = (1.0, -1.0)
    for _ in range(permutations):
        s = abs(sum(map(mul, rng.choices(pm, k=len(nz)), nz)))
        if s >= obs - eps:
            ge += 1
    return (1 + ge) / (1 + permutations), len(nz)


def main():
    sys.argv[1:] = C.fix_argv(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=list(C.MODELS))
    C.add_tag_arg(ap)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    a.tag = C.resolve_tag(a)
    for m in a.models:
        if m not in C.MODELS:
            sys.exit(f"unknown model {m!r}")

    sel_path = RESULTS / f"selected{a.tag}.tsv"
    if not sel_path.exists():
        sys.exit(f"{sel_path} is missing: run phase2_select.py first")
    sel = list(C.read_tsv(sel_path))
    provenance = {}  # model -> (manifest sha256, generation, partial)

    rows = []
    for model in a.models:
        md = model + a.tag
        # Finished sweep, matching rosters, current evaluation generation (manifest + qrels), and a
        # selection that equals the one recomputed from the current Train inputs; else abort.
        manifest, g, gd = C.verify_generation(md)
        SEL.verify_selection(md, sel_path)
        provenance[model] = (C.manifest_sha(md), g["gen"], int(C.is_partial(manifest)))
        configs = sorted({r["config"] for r in sel if r["model"] == model and r["b"] == "4"})
        if not configs:
            sys.exit(f"{model}: no selected b=4 configs in {sel_path}")
        want = {s: C.read_qrels_qids(gd / f"qrels.{s}.tsv") for s, _ in TESTS}
        cache = {}

        def pq(set_, cid, metric):
            key = (set_, cid, metric)
            if key not in cache:
                p = gd / set_ / f"{cid}.{metric}.tsv"
                if not p.exists():
                    sys.exit(f"missing per-query file {p}")
                per, _all = C.read_perquery(p)
                if set(per) != want[set_]:
                    sys.exit(f"{p}: covers {len(per)} topics, expected exactly the {len(want[set_])} "
                             "topics of the generation's filtered qrels")
                cache[key] = per
            return cache[key]

        for cid in configs:
            for vs in ("identity", BASELINE):
                if cid == vs:
                    continue
                for set_, metric in TESTS:
                    x, y = pq(set_, cid, metric), pq(set_, vs, metric)
                    qids = sorted(x)
                    n = len(qids)
                    if n == 0:
                        sys.exit(f"{md}/{cid}/{set_}: no queries to test")
                    diffs = [x[q] - y[q] for q in qids]
                    p, nz = randomization_p(diffs, a.permutations, a.seed)
                    mx = sum(x[q] for q in qids) / n
                    my = sum(y[q] for q in qids) / n
                    note = "low power (DL n<60)" if set_ in ("dl19", "dl20") else ""
                    rows.append([model, cid, vs, set_, metric, n, nz, f"{mx:.6f}", f"{my:.6f}",
                                 f"{mx - my:.6f}", f"{p:.5f}", a.permutations, note,
                                 *provenance[model]])
            print(f"{md}: {cid} done", file=sys.stderr)

    path = RESULTS / f"significance{a.tag}.tsv"
    C.write_atomic(path, "\t".join(HEADER) + "\n" + "".join("\t".join(str(v) for v in r) + "\n" for r in rows))
    print(f"wrote {path} ({len(rows)} tests)")


if __name__ == "__main__":
    main()
