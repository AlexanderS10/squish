"""Tie-aware re-evaluation of the quantization sweep runs (post-hoc analysis; no new retrieval).

Usage: python3 -I scripts/phase2_tieaware.py [model ...]  [--jobs 10] [--permutations 10000] [--seed 13]

Why: coarse codebooks (global linear at b <= 4 especially) give many documents EXACTLY equal scores.
trec_eval orders equal scores by descending docno (strcmp), and the relevant passages of the
query sets sit in different docno ranges: Dev Small's qrels have a median pid of 7.43 M, the
Train-tune qrels 3.43 M. So the docno tie-break systematically lifts Dev's relevant passages and
sinks Train's, which biases RR@10 / nDCG@10 of tie-heavy configs in opposite directions on the two sets.

What it computes, for every kept run file runs/phase2/<model>/<set>/<config>.trec (Dev / Train:
selected configs + identity; DL19 / DL20: all configs):
  te   the metric under trec_eval's own order (score desc, docno desc). Recomputed here and checked
       per query against trec_eval's per-query output of the evaluation generation (|diff| <= 1e-4,
       trec_eval prints 4 decimals) -- a self-check of this script.
  ta   the tie-aware metric: its exact expectation over a uniformly random order within every group
       of equal scores (McSherry & Najork, ECIR 2008).
         RR@10:   the group holding the first relevant document (n docs, r relevant, after `pos`
                  docs) gives E = sum_k C(n-k, r-1) / C(n, r) / (pos + k) over pos + k <= 10.
         nDCG@10: E[DCG@10] = sum over groups of mean(gain in group) * sum of the discounts
                  1 / log2(rank + 1) of the group's ranks that are <= 10; IDCG as trec_eval
                  (gain = qrels level, -c: topics without retrieved docs count 0).
  tied       share of topics with a tie group of >= 2 docs that starts at rank <= 10 and decides the
             metric (Dev / Train: the group holding the first relevant doc; DL: any such group).
  truncated  topics where a tie group starting at rank <= 10 runs to the end of a 1000-doc run (and,
             for RR@10, no earlier group holds a relevant doc), so unseen documents may share that
             score (ta is then approximate for that topic; for RR@10 it can only be an underestimate).

Outputs (atomic): results/phase2/tieaware.tsv (one row per model x set x config) and
results/phase2/significance_tieaware.tsv (the tests of phase2_signif.py, same pairs, permutations
and seed, on the per-query ta values).
"""

import argparse
import importlib.util
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_dir = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("phase2_common")
SIG = _load("phase2_signif")

SETS = {"dev": "rr10", "train": "rr10", "dl19": "ndcg10", "dl20": "ndcg10"}
CUT = 10
DEPTH = 1000
TOL = 1e-4 + 1e-9


def read_qrels(path):
    q = {}
    for line in open(path, encoding="utf-8"):
        a = line.split()
        if len(a) < 4:
            continue
        if a[2] in q.setdefault(a[0], {}):
            sys.exit(f"{path}: duplicate qrels entry ({a[0]}, {a[2]})")
        q[a[0]][a[2]] = int(a[3])
    return q


def read_run(path):
    """{qid: [(score, docno)]} in trec_eval order. Blank lines are skipped (as trec_eval does); a
    malformed line or a repeated (qid, docno) aborts (trec_eval rejects duplicate docs too)."""
    run, seen = {}, set()
    for line in open(path, encoding="utf-8"):
        a = line.split()
        if not a:
            continue
        if len(a) < 6:
            sys.exit(f"{path}: malformed run line {line!r}")
        if (a[0], a[2]) in seen:
            sys.exit(f"{path}: duplicate document ({a[0]}, {a[2]})")
        seen.add((a[0], a[2]))
        run.setdefault(a[0], []).append((float(a[4]), a[2]))
    for lst in run.values():
        lst.sort(key=lambda x: x[1], reverse=True)  # docno desc (byte order == strcmp for ASCII)
        lst.sort(key=lambda x: -x[0])  # stable: score desc, ties keep docno desc
    return run


def groups(lst):
    """(start rank 0-based, docs) for each maximal run of equal scores, in order."""
    out, i = [], 0
    while i < len(lst):
        j = i
        while j < len(lst) and lst[j][0] == lst[i][0]:
            j += 1
        out.append((i, [d for _, d in lst[i:j]]))
        i = j
    return out


def rr_metrics(lst, rel):
    """(te, ta, tied, truncated) RR@10 for one topic; rel = set of relevant docnos."""
    te = 0.0
    for i, (_, d) in enumerate(lst[:CUT]):
        if d in rel:
            te = 1.0 / (i + 1)
            break
    ta, tied, trunc = 0.0, 0, 0
    for start, docs in groups(lst):
        if start >= CUT:
            break
        n = len(docs)
        # A group running to the end of a full-depth run may continue beyond it (unseen documents,
        # possibly relevant, with the same score): flag it even if it holds no seen relevant doc.
        if n > 1 and start + n == len(lst) and len(lst) >= DEPTH:
            trunc = 1
        r = sum(1 for d in docs if d in rel)
        if r == 0:
            continue
        tied = int(n > 1)
        tot = math.comb(n, r)
        for k in range(1, min(n - r + 1, CUT - start) + 1):
            ta += math.comb(n - k, r - 1) / tot / (start + k)
        break
    return te, ta, tied, trunc


def ndcg_metrics(lst, judged):
    """(te, ta, tied, truncated) nDCG@10 for one topic; judged = {docno: level}."""
    ideal = sorted((g for g in judged.values() if g > 0), reverse=True)[:CUT]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    if idcg == 0:
        return 0.0, 0.0, 0, 0
    te = sum(max(judged.get(d, 0), 0) / math.log2(i + 2) for i, (_, d) in enumerate(lst[:CUT]))
    ta, tied, trunc = 0.0, 0, 0
    for start, docs in groups(lst):
        if start >= CUT:
            break
        n = len(docs)
        if n > 1:
            tied = 1
            if start + n == len(lst) and len(lst) >= DEPTH:
                trunc = 1
        mean_gain = sum(max(judged.get(d, 0), 0) for d in docs) / n
        disc = sum(1 / math.log2(rk + 2) for rk in range(start, min(start + n, CUT)))
        ta += mean_gain * disc
    return te / idcg, ta / idcg, tied, trunc


def evaluate(job):
    """One run file -> per-topic (te, ta) plus counters."""
    model, set_, cid, run_path, qrels_path = job
    qrels = read_qrels(qrels_path)
    run = read_run(run_path)
    metric = SETS[set_]
    per = {}
    tied = trunc = 0
    for qid, judged in qrels.items():
        lst = run.get(qid, [])
        if metric == "rr10":
            rel = {d for d, g in judged.items() if g > 0}
            te, ta, t, u = rr_metrics(lst, rel)
        else:
            te, ta, t, u = ndcg_metrics(lst, judged)
        per[qid] = (te, ta)
        tied += t
        trunc += u
    return model, set_, cid, per, tied, trunc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=list(C.MODELS))
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    jobs, gds, prov = [], {}, {}
    for model in a.models:
        if model not in C.MODELS:
            sys.exit(f"unknown model {model!r}")
        manifest, g, gd = C.verify_generation(model)
        gds[model] = gd
        prov[model] = (C.manifest_sha(model), g["gen"], int(C.is_partial(manifest)))
        for set_ in SETS:
            for run_path in sorted((Path("runs/phase2") / model / set_).glob("*.trec")):
                jobs.append((model, set_, run_path.stem, str(run_path), str(gd / f"qrels.{set_}.tsv")))
    print(f"{len(jobs)} run files", file=sys.stderr)

    res = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for model, set_, cid, per, tied, trunc in ex.map(evaluate, jobs, chunksize=1):
            res[(model, set_, cid)] = (per, tied, trunc)

    rows, bad = [], []
    for (model, set_, cid), (per, tied, trunc) in sorted(res.items()):
        metric = SETS[set_]
        ref_path = gds[model] / set_ / f"{cid}.{metric}.tsv"
        ref, _all = C.read_perquery(ref_path)
        if set(ref) != set(per):
            sys.exit(f"{ref_path}: topic set differs from the qrels ({len(ref)} vs {len(per)})")
        maxdiff = max(abs(per[q][0] - ref[q]) for q in per)
        if maxdiff > TOL:
            bad.append(f"{model}/{set_}/{cid}: te differs from trec_eval by {maxdiff:.6f}")
        n = len(per)
        te = sum(v[0] for v in per.values()) / n
        ta = sum(v[1] for v in per.values()) / n
        rows.append([model, cid, set_, metric, n, f"{te:.6f}", f"{ta:.6f}", f"{ta - te:+.6f}",
                     f"{tied / n:.4f}", trunc, f"{maxdiff:.6f}", *prov[model]])
    if bad:
        sys.exit("self-check against trec_eval FAILED:\n  " + "\n  ".join(bad))

    header = ["model", "config", "set", "metric", "n", "te_trec_eval_order", "ta_tie_aware",
              "ta_minus_te", "tied_share", "truncated_ties", "te_check_maxdiff",
              "manifest_sha256", "gen", "partial"]
    C.write_atomic(C.RESULTS / "tieaware.tsv",
                   "\t".join(header) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    print(f"wrote {C.RESULTS / 'tieaware.tsv'} ({len(rows)} rows; te matches trec_eval on every topic)")

    # Significance on ta, mirroring phase2_signif.py (same pairs, sets, permutations, seed), for the
    # union of the original (trec_eval-order) and the tie-aware (phase2_reselect_tieaware.py) Train
    # selections of 4-bit configs; the note column says which selection(s) chose each config.
    te_sel = {(r["model"], r["config"]) for r in C.read_tsv(C.RESULTS / "selected.tsv") if r["b"] == "4"}
    ta_path = C.RESULTS / "selected_tieaware.tsv"
    ta_rows = list(C.read_tsv(ta_path)) if ta_path.exists() else []
    ta_models = {r["model"] for r in ta_rows}
    ta_sel = {(r["model"], r["config"]) for r in ta_rows if r["b"] == "4"}
    srows = []
    for model in a.models:
        configs = sorted({c for m, c in te_sel | ta_sel if m == model})
        for cid in configs:
            if model in ta_models:
                which = {(True, True): "both", (True, False): "te-selection only",
                         (False, True): "tie-aware selection only"}[((model, cid) in te_sel, (model, cid) in ta_sel)]
            else:
                which = "te-selection (no tie-aware re-selection)"
            for vs in ("identity", SIG.BASELINE):
                if cid == vs:
                    continue
                for set_, metric in SIG.TESTS:
                    for key in ((model, set_, cid), (model, set_, vs)):
                        if key not in res:
                            sys.exit(f"no kept run for {key} (restore it before testing)")
                    x, y = res[(model, set_, cid)][0], res[(model, set_, vs)][0]
                    qids = sorted(x)
                    n = len(qids)
                    diffs = [x[q][1] - y[q][1] for q in qids]
                    p, nz = SIG.randomization_p(diffs, a.permutations, a.seed)
                    mx = sum(x[q][1] for q in qids) / n
                    my = sum(y[q][1] for q in qids) / n
                    note = which + ("; low power (DL n<60)" if set_ in ("dl19", "dl20") else "")
                    srows.append([model, cid, vs, set_, metric + "_tie_aware", n, nz, f"{mx:.6f}",
                                  f"{my:.6f}", f"{mx - my:.6f}", f"{p:.5f}", a.permutations, note,
                                  *prov[model]])
    C.write_atomic(C.RESULTS / "significance_tieaware.tsv",
                   "\t".join(SIG.HEADER) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in srows))
    print(f"wrote {C.RESULTS / 'significance_tieaware.tsv'} ({len(srows)} tests)")


if __name__ == "__main__":
    main()
