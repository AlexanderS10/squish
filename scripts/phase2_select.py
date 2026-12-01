"""Train-only hyperparameter selection for one model (spec docs/phase2-quantize-spec.md section 7).

Usage: python3 -I scripts/phase2_select.py <md> [--band 0.0005] [--resamples 1000] [--seed 13]
       python3 -I scripts/phase2_select.py --drop <md>     # forget this model's rows (stale sweep)

<md> is the model plus PHASE2_TAG (`splade`, `bm25-pilot`, ...). Output goes to
results/phase2/selected<TAG>.tsv, so a pilot never touches the real selection.

Inputs. The selector opens ONLY these files (none of them holds a Dev or DL row):
  results/phase2/<md>/configs.jsonl            config grid, one JSON object per line
  results/phase2/<md>/manifest.json            generation identity (rosters, config roster)
  results/phase2/<md>/roster.train.qids        the scored Train-tune queries (the ONLY roster opened)
  results/phase2/<md>/eval.train.tsv           trec_eval summaries, train rows only
  results/phase2/<md>/overlap.train.tsv        overlap summaries, train rows only
  results/phase2/<md>/eval_gen.json            which evaluation generation to read
  artifacts/phase2/<md>/eval/<gen>/qrels.train.tsv, <gen>/train/<id>.rr10.tsv    per-query RR@10
  artifacts/phase2/<md>/perquery/train.overlap.tsv                               per-query overlap

Rule, per group (family, scope, b, pt_min_df) over its free parameter (q for lin-floor / log,
p for kmeans):
  1. best = max Train-tune MRR@10 in the group;
  2. candidates = configs with MRR@10 >= best - band (band = 0.0005);
  3. pick the candidate with the highest Train-tune Overlap@10; exact ties go to the smallest
     parameter.
Groups with one member (lin-raw, quantile, lin-pt, quantile-pt, kmeans-pt-p1-fx) pass through.
Stability = share of `resamples` paired bootstrap resamples (seed 13) of the Train-tune queries in
which the same config wins.

Exact arithmetic. A per-query RR@10 is 1/r (r = 1..10) or 0, but trec_eval prints it with 4
decimals: each value is mapped back to its exact fraction (an error if it is not within 5e-5 of
1/r). A per-query Overlap@10 is m/d with d <= 10. Both are stored as integers over the common
denominator 2520, so sums, the band comparison, the overlap tie-break and every bootstrap
resample are exact integer arithmetic. The float MRR / overlap means are cross-checked against
trec_eval's `all` row (2e-4) and overlap.train.tsv (1e-9).

Every config of configs.jsonl must have train evaluation rows and per-query data; anything missing
aborts, as do duplicate rows, and per-query overlap files that do not cover the same scored qids
(= the `scored` count of overlap.train.tsv) for every config. Non-converged k-means fits are valid
codebooks: they stay eligible, but `converged` / `local_nonconverged` are recorded in every row.

selected<TAG>.tsv rows carry the sha256 of every Train input used, the manifest sha256, the
evaluation generation and the partial flag. The selection is a pure function of those inputs
(`compute_selection`), which aggregate and signif re-run and require to match the file.
"""

import argparse
import importlib.util
import json
import random
import sys
from fractions import Fraction
from operator import itemgetter
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "phase2_common", Path(__file__).resolve().parent / "phase2_common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

TRAIN = "train"
HEADER = [
    "model", "family", "scope", "b", "pt_min_df", "param_name", "param", "config",
    "train_rr10", "train_ov10", "n_members", "n_candidates", "stability", "n_train_queries",
    "converged", "local_nonconverged", "partial", "gen",
    "sha_configs", "sha_manifest", "sha_eval_train", "sha_overlap_train", "sha_train_pq_eval",
    "sha_train_pq_overlap",
]


def pick(members, rr_sum, ov_sum, n, band):
    """members: [(param, id)] in ascending-parameter order; rr_sum / ov_sum: id -> exact integer
    sums over RR_SCALE. Returns (winner index, number of candidates), all in exact arithmetic."""
    best = max(rr_sum[c] for _, c in members)
    floor = best - band * n * C.RR_SCALE  # Fraction
    cands = [i for i, (_, c) in enumerate(members) if rr_sum[c] >= floor]
    win = max(cands, key=lambda i: (ov_sum[members[i][1]], -i))  # exact ties -> smallest parameter
    return win, len(cands)


def read_unique_rows(path, key_cols, what):
    """TSV rows keyed by `key_cols`; a repeated key is an error (a fresh generation has none)."""
    out = {}
    for r in C.read_tsv(path):
        k = tuple(r[c] for c in key_cols)
        if k in out:
            C.die(f"{path}: duplicate {what} row {k}")
        out[k] = r
    return out


def compute_selection(md, band="0.0005", resamples=1000, seed=13):
    """The Train-only selection of model directory `md` as a list of rows (dicts of strings, one
    per HEADER column). Deterministic in its inputs; opens no Dev / DL file."""
    band = Fraction(band)
    base, tag = C.split_model(md)
    res = C.results_dir(md)
    manifest = C.load_manifest(md)
    if manifest["mode"] != "sweep":
        C.die(f"{md}: manifest mode {manifest['mode']!r}")
    if not any(s["name"] == TRAIN for s in manifest["sets"]):
        C.die(f"{md}: the manifest has no train set")
    C.check_rosters(md, manifest, names=[TRAIN])
    gen, gd = C.read_eval_gen(md)

    # -- config grid --------------------------------------------------------------------------
    cfg, fitrep = {}, {}
    for line in open(res / "configs.jsonl", encoding="utf-8"):
        row = json.loads(line)
        if row["kind"] == "quant":
            cfg[row["id"]] = row["config"]
            fitrep[row["id"]] = row["fit"]
    ids = list(cfg)
    if ids != manifest["configs"]:
        C.die("configs.jsonl and manifest.json disagree on the config roster")

    # -- train summaries (trec_eval and overlap) -------------------------------------------------
    eval_rows = read_unique_rows(res / "eval.train.tsv", ("config", "set", "metric"), "eval")
    eval_rr = {}
    for (c, st, met), r in eval_rows.items():
        if st != TRAIN:
            C.die("eval.train.tsv contains a non-train row")
        if met == "rr10":
            eval_rr[c] = float(r["value"])
    ov_rows = read_unique_rows(res / "overlap.train.tsv", ("config", "set"), "overlap")
    ov_summary, scored = {}, {}
    for (c, st), r in ov_rows.items():
        if st != TRAIN:
            C.die("overlap.train.tsv contains a non-train row")
        ov_summary[c] = float(r["overlap10"])
        scored[c] = int(r["scored"])
    miss = [c for c in ids if c not in eval_rr]
    if miss:
        C.die(f"{len(miss)} config(s) have no train rr10 row in eval.train.tsv, e.g. {miss[:5]}")
    miss = [c for c in ids + ["identity"] if c not in ov_summary]
    if miss:
        C.die(f"{len(miss)} config(s) have no train row in overlap.train.tsv, e.g. {miss[:5]}")

    # -- per-query train data (exact integers) --------------------------------------------------
    qids = sorted(C.read_qrels_qids(gd / "qrels.train.tsv"), key=lambda q: (len(q), q))
    n = len(qids)
    if n < 2:
        C.die("need at least 2 train queries")
    pos = {q: i for i, q in enumerate(qids)}
    rr_vec, rr_mean = {}, {}
    for c in ids:
        p = gd / TRAIN / f"{c}.rr10.tsv"
        if not p.exists():
            C.die(f"missing per-query train evaluation {p}")
        per, _ = C.read_perquery(p)
        if set(per) != set(qids):
            C.die(f"{p}: does not cover exactly the {n} train qrels topics")
        v = [0] * n
        for q, x in per.items():
            v[pos[q]] = C.exact_rr(x, f"{p} qid {q}")
        rr_vec[c] = v
        rr_mean[c] = sum(v) / C.RR_SCALE / n
        if abs(rr_mean[c] - eval_rr[c]) > 2e-4:
            C.die(f"{c}: exact per-query MRR@10 {rr_mean[c]:.6f} != eval.train.tsv {eval_rr[c]:.4f}")
    ov_vec = {c: [0] * n for c in ids}
    ov_qids = {c: set() for c in ids + ["identity"]}
    ov_path = C.artifacts_dir(md) / "perquery" / "train.overlap.tsv"
    for r in C.read_tsv(ov_path):
        c, q = r["config"], r["qid"]
        if c not in ov_qids:
            C.die(f"{ov_path}: unknown config {c!r}")
        if q in ov_qids[c]:
            C.die(f"{ov_path}: duplicate row ({c}, {q})")
        if q not in pos:
            C.die(f"{ov_path}: qid {q} is not a train qrels topic")
        ov_qids[c].add(q)
        if c != "identity":
            ov_vec[c][pos[q]] = C.exact_ov(r["ov10"], f"{ov_path} ({c}, {q})")
    ref = ov_qids["identity"]
    for c, got in ov_qids.items():
        if len(got) != scored[c]:
            C.die(f"{c}: {len(got)} per-query overlap rows but overlap.train.tsv says "
                  f"scored={scored[c]} (rows deleted or added?)")
        if got != ref:
            C.die(f"{c}: its per-query overlap rows do not cover the same scored qids as identity")
    ov_mean = {}
    for c in ids:
        ov_mean[c] = sum(ov_vec[c]) / C.RR_SCALE / scored[c]
        if abs(ov_mean[c] - ov_summary[c]) > 1e-9:
            C.die(f"{c}: exact per-query Overlap@10 {ov_mean[c]!r} != overlap.train.tsv {ov_summary[c]!r}")
    rr_tot = {c: sum(rr_vec[c]) for c in ids}
    ov_tot = {c: sum(ov_vec[c]) for c in ids}

    # -- groups ---------------------------------------------------------------------------------
    groups = {}
    for c in ids:
        k = cfg[c]
        key = (k["family"], k["scope"], k["b"], k.get("pt_min_df"))
        pname = "q" if "q" in k else ("p" if "p" in k else "")
        groups.setdefault(key, []).append((k.get(pname) if pname else None, c, pname))
    for g in groups.values():
        g.sort(key=lambda m: (m[0] is None, m[0] if m[0] is not None else 0.0, m[1]))

    # -- bootstrap resamples (shared by all groups; seed 13) ----------------------------------
    getters = []
    if any(len(g) > 1 for g in groups.values()) and resamples > 0:
        rng = random.Random(seed)
        pool = range(n)
        getters = [itemgetter(*rng.choices(pool, k=n)) for _ in range(resamples)]

    hashes = C.train_input_hashes(md, ids)
    rows = []
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3] or 0)):
        g = groups[key]
        members = [(m[0], m[1]) for m in g]
        win, ncand = pick(members, rr_tot, ov_tot, n, band)
        chosen = members[win][1]
        if len(members) == 1:
            stab = 1.0
        elif not getters:
            stab = float("nan")
        else:
            rr_s = {c: [sum(gt(rr_vec[c])) for gt in getters] for _, c in members}
            ov_s = {c: [sum(gt(ov_vec[c])) for gt in getters] for _, c in members}
            wins = 0
            for r in range(len(getters)):
                w, _ = pick(members, {c: rr_s[c][r] for _, c in members},
                            {c: ov_s[c][r] for _, c in members}, n, band)
                wins += members[w][1] == chosen
            stab = wins / len(getters)
        fr = fitrep[chosen]
        row = {
            "model": base, "family": key[0], "scope": key[1], "b": key[2],
            "pt_min_df": "" if key[3] is None else key[3],
            "param_name": g[0][2], "param": "" if members[win][0] is None else members[win][0],
            "config": chosen, "train_rr10": f"{rr_mean[chosen]:.6f}", "train_ov10": f"{ov_mean[chosen]:.6f}",
            "n_members": len(members), "n_candidates": ncand,
            "stability": "" if stab != stab else f"{stab:.3f}", "n_train_queries": n,
            "converged": int(bool(fr["global"]["converged"])),
            "local_nonconverged": fr["local_nonconverged"],
            "partial": int(C.is_partial(manifest)), "gen": gen["gen"],
        }
        row.update(hashes)
        rows.append({h: str(row[h]) for h in HEADER})
    return rows


def load_selected_rows(path, base):
    """This model's rows of a selected<TAG>.tsv, as dicts of strings."""
    return [r for r in C.read_tsv(path) if r["model"] == base]


def verify_selection(md, path):
    """Re-runs the deterministic selection and requires `path` to hold exactly those rows for this
    model (guards against a stale, hand-edited or foreign selected<TAG>.tsv)."""
    base, _ = C.split_model(md)
    if not Path(path).exists():
        C.die(f"{path} is missing: run phase2_select.py {md}")
    have = load_selected_rows(path, base)
    want = compute_selection(md)
    if have != want:
        C.die(f"{path} does not match the selection recomputed from the current Train inputs of "
              f"{md} (stale or modified); re-run phase2_select.py {md}")
    return have


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--drop", action="store_true",
                    help="only remove this model's rows from selected<TAG>.tsv (stale sweep)")
    ap.add_argument("--band", default="0.0005", help="MRR@10 band, parsed exactly (default 0.0005)")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    md = a.model
    base, tag = C.split_model(md)
    sel_path = C.RESULTS / f"selected{tag}.tsv"

    def write(rows_for_model):
        with C.locked(sel_path):  # read-modify-write under an exclusive lock
            keep = [r for r in C.read_tsv(sel_path) if r["model"] != base] if sel_path.exists() else []
            text = "\t".join(HEADER) + "\n" + "".join(
                "\t".join(str(r.get(h, "")) for h in HEADER) + "\n" for r in keep + rows_for_model)
            C.write_atomic(sel_path, text)

    if a.drop:
        if sel_path.exists():
            write([])
        print(f"{md}: dropped stale rows from {sel_path}")
        return
    rows = compute_selection(md, a.band, a.resamples, a.seed)
    write(rows)
    ids = {r["config"] for r in rows}
    print(f"{md}: selected {len(rows)} configs (n_train_queries={rows[0]['n_train_queries']}) -> {sel_path}")
    for r in rows:
        flag = "" if r["converged"] == "1" and r["local_nonconverged"] == "0" else "  [NON-CONVERGED]"
        if int(r["n_members"]) > 1 or flag:
            print(f"  {r['family']:9s} {r['scope']:8s} b={r['b']} {r['param_name']}={r['param']:5s} "
                  f"{r['config']:22s} rr10={r['train_rr10']} ov10={r['train_ov10']} "
                  f"cands={r['n_candidates']}/{r['n_members']} stability={r['stability']}{flag}")
    assert len(ids) == len(rows)


if __name__ == "__main__":
    main()
