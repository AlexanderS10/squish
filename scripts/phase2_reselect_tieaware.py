"""Tie-aware Train-only re-selection for BM25 / DeepImpact (post-hoc; see results/phase2.md, "Tie artifact").

Usage: python3 -I scripts/phase2_reselect_tieaware.py [model ...]   (default: bm25 deepimpact)
           [--jobs 10] [--band 0.0005] [--resamples 1000] [--seed 13]

The original selection (phase2_select.py) ranks candidates by trec_eval-order Train MRR@10, which
the docno tie-break biases against tie-heavy configs. This script repeats the SAME rule, with the
same band, bootstrap and seed, and the same Train Overlap@10 tie-break, but with tie-aware Train
RR@10 (phase2_tieaware.py). It needs the Train runs of EVERY config, which the sweep pruned, so they
come from a Train-only re-run with the same binary, config grid and query set
(logs/phase2_tatrain_driver.sh -> runs/phase2/<model>-tatrain/train/<config>.trec).

Inputs (Train only; no Dev or DL file is opened, as in phase2_select.py):
  results/phase2/<m>/configs.jsonl, manifest.json, eval.train.tsv, overlap.train.tsv
  artifacts/phase2/<m>/eval/<gen>/qrels.train.tsv, <gen>/train/<id>.rr10.tsv   (trec_eval per query)
  artifacts/phase2/<m>/perquery/train.overlap.tsv                              (per-query Overlap@10)
  results/phase2/<m>-tatrain/{configs.jsonl,overlap.tsv}, artifacts/phase2/<m>-tatrain/perquery/train.overlap.tsv,
  runs/phase2/<m>-tatrain/train/*.trec

Reproduction checks, all fatal (the re-run must BE the original sweep's Train side):
  - the re-run's configs.jsonl equals the original line for line (config grid and fit reports,
    i.e. identical codebook fits);
  - its overlap.tsv (Train rows) equals the original overlap.train.tsv for every config, and its
    per-query Train overlap file is byte-identical to the original;
  - every Train run still kept from the original sweep (selected configs + identity) is
    byte-identical to the re-run's file;
  - for EVERY config, the trec_eval-order RR@10 recomputed from the re-run matches the original
    sweep's trec_eval per-query output on every topic (|diff| <= 1e-4).

Band comparison: tie-aware RR values are rationals that float64 cannot always hold exactly, so the
band test allows EPS (1e-9 in RR_SCALE * n units, i.e. ~1e-16 MRR), far below any real difference.

Output (atomic): results/phase2/selected_tieaware.tsv, one row per (model, group) with the
tie-aware choice, its Train metrics, the original (trec_eval-order) choice and a `changed` flag.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from operator import itemgetter
from pathlib import Path

_dir = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("phase2_common")
SEL = _load("phase2_select")
TA = _load("phase2_tieaware")

TRAIN = "train"
EPS = 1e-9
OV_COLS = ("config", "set", "queries", "scored", "skipped_empty", "short_oracle", "overlap10",
           "overlap1000", "identical10", "mean_postings")  # deterministic columns (not batch timing)
HEADER = [
    "model", "family", "scope", "b", "pt_min_df", "param_name", "param", "config",
    "train_rr10_ta", "train_rr10_te", "train_ov10", "n_members", "n_candidates", "stability",
    "n_train_queries", "orig_config", "changed", "manifest_sha256", "gen",
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ov_summary(path, train_only):
    """{(config, set): deterministic overlap columns}; a repeated key is an error."""
    out = {}
    for r in C.read_tsv(path):
        if train_only and r["set"] != TRAIN:
            continue
        k = (r["config"], r["set"])
        if k in out:
            sys.exit(f"{path}: duplicate overlap row {k}")
        out[k] = tuple(r[c] for c in OV_COLS)
    return out


def pick(members, rr_sum, ov_sum, n, band):
    """phase2_select.pick with a float tolerance on the band test (rr sums are floats here)."""
    best = max(rr_sum[c] for _, c in members)
    floor = best - float(band * n * C.RR_SCALE) - EPS
    cands = [i for i, (_, c) in enumerate(members) if rr_sum[c] >= floor]
    win = max(cands, key=lambda i: (ov_sum[members[i][1]], -i))  # exact ties -> smallest parameter
    return win, len(cands)


def _eval_job(job):
    # Top-level wrapper: TA is loaded from a file path, so TA.evaluate itself cannot be pickled
    # for the (spawn) worker processes; this function can, and workers re-load TA on import.
    return TA.evaluate(job)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=["bm25", "deepimpact"])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--band", default="0.0005")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    band = Fraction(a.band)
    sel_path = C.RESULTS / "selected.tsv"
    orig_sel = {(r["model"], r["family"], r["scope"], r["b"], r["pt_min_df"]): r["config"]
                for r in C.read_tsv(sel_path)}

    out_rows = []
    for model in a.models:
        if model not in C.MODELS:
            sys.exit(f"unknown model {model!r}")
        # Train-only generation checks, exactly as phase2_select.compute_selection (no Dev/DL file).
        manifest = C.load_manifest(model)
        if manifest["mode"] != "sweep" or not any(st["name"] == TRAIN for st in manifest["sets"]):
            sys.exit(f"{model}: not a sweep manifest with a train set")
        C.check_rosters(model, manifest, names=[TRAIN])
        g, gd = C.read_eval_gen(model)
        SEL.verify_selection(model, sel_path)  # selected.tsv is current for this generation
        res, rres = C.results_dir(model), C.RESULTS / f"{model}-tatrain"
        runs_old, runs_new = Path("runs/phase2") / model / TRAIN, Path("runs/phase2") / f"{model}-tatrain" / TRAIN

        # -- reproduction checks ------------------------------------------------------------------
        old_cfg = (res / "configs.jsonl").read_text(encoding="utf-8").splitlines()
        new_cfg = (rres / "configs.jsonl").read_text(encoding="utf-8").splitlines()
        if old_cfg != new_cfg:
            sys.exit(f"{model}: re-run configs.jsonl differs from the original (config grid / fits)")
        old_ov = ov_summary(res / "overlap.train.tsv", train_only=False)
        new_ov = ov_summary(rres / "overlap.tsv", train_only=True)
        if old_ov != new_ov:
            sys.exit(f"{model}: re-run Train overlap summary differs from the original")
        pq_old = C.artifacts_dir(model) / "perquery" / "train.overlap.tsv"
        pq_new = Path("artifacts/phase2") / f"{model}-tatrain" / "perquery" / "train.overlap.tsv"
        if sha(pq_old) != sha(pq_new):
            sys.exit(f"{model}: re-run per-query Train overlap differs from the original")
        cfg, ids = {}, []
        for line in old_cfg:
            row = json.loads(line)
            if row["kind"] == "quant":
                cfg[row["id"]] = row["config"]
                ids.append(row["id"])
        if ids != manifest["configs"]:
            sys.exit(f"{model}: configs.jsonl and manifest.json disagree on the config roster")
        kept = sorted(p.name for p in runs_old.glob("*.trec"))
        if "identity.trec" not in kept:
            sys.exit(f"{model}: no kept original identity Train run to compare against")
        for name in kept:
            if sha(runs_old / name) != sha(runs_new / name):
                sys.exit(f"{model}: re-run {name} is not byte-identical to the kept original")
        print(f"{model}: configs/fits and Train overlap identical; {len(kept)} kept Train runs "
              "byte-identical", file=sys.stderr)

        # -- tie-aware Train RR@10 for every config ----------------------------------------------
        qrels_path = str(gd / "qrels.train.tsv")
        jobs = [(model, TRAIN, c, str(runs_new / f"{c}.trec"), qrels_path) for c in ids]
        for _, _, c, p, _ in jobs:
            if not Path(p).exists():
                sys.exit(f"missing re-run Train run {p}")
        per = {}
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            for _, _, c, pq, _, _ in ex.map(_eval_job, jobs, chunksize=1):
                per[c] = pq
        qids = sorted(C.read_qrels_qids(gd / "qrels.train.tsv"), key=lambda q: (len(q), q))
        n = len(qids)
        if n < 2:
            sys.exit(f"{model}: need at least 2 train queries")
        pos = {q: i for i, q in enumerate(qids)}
        worst = 0.0
        for c in ids:
            ref, _ = C.read_perquery(gd / TRAIN / f"{c}.rr10.tsv")
            if set(ref) != set(per[c]) or set(ref) != set(qids):
                sys.exit(f"{model}/{c}: topic sets differ between trec_eval, the re-run and the qrels")
            d = max(abs(per[c][q][0] - ref[q]) for q in qids)
            worst = max(worst, d)
            if d > TA.TOL:
                sys.exit(f"{model}/{c}: re-run trec_eval-order RR@10 differs from the original "
                         f"trec_eval output by {d:.6f}")
        print(f"{model}: trec_eval-order Train RR@10 of all {len(ids)} configs reproduces the "
              f"original trec_eval output (max |diff| {worst:.6f})", file=sys.stderr)
        rr_vec = {c: [per[c][q][1] * C.RR_SCALE for q in qids] for c in ids}  # tie-aware, RR_SCALE units
        te_mean = {c: sum(per[c][q][0] for q in qids) / n for c in ids}

        # -- per-query Train overlap (exact), as phase2_select.py --------------------------------
        ov_vec = {c: [0] * n for c in ids}
        seen = {c: set() for c in ids + ["identity"]}
        for r in C.read_tsv(C.artifacts_dir(model) / "perquery" / "train.overlap.tsv"):
            c, q = r["config"], r["qid"]
            if c not in seen:
                sys.exit(f"{model}: unknown config {c!r} in per-query overlap")
            if q in seen[c]:
                sys.exit(f"{model}: duplicate per-query overlap row ({c}, {q})")
            if q not in pos:
                sys.exit(f"{model}: per-query overlap qid {q} is not a train qrels topic")
            seen[c].add(q)
            if c != "identity":
                ov_vec[c][pos[q]] = C.exact_ov(r["ov10"], f"({c}, {q})")
        oi = OV_COLS.index("scored"), OV_COLS.index("overlap10")
        scored = {c: int(old_ov[(c, TRAIN)][oi[0]]) for c in ids}
        for c in ids:
            if len(seen[c]) != scored[c] or seen[c] != seen["identity"]:
                sys.exit(f"{model}/{c}: per-query overlap rows do not cover the identity's "
                         f"{len(seen['identity'])} scored qids (got {len(seen[c])}, expected {scored[c]})")
            ov_mean = sum(ov_vec[c]) / C.RR_SCALE / scored[c]
            if abs(ov_mean - float(old_ov[(c, TRAIN)][oi[1]])) > 1e-9:
                sys.exit(f"{model}/{c}: per-query Overlap@10 mean {ov_mean!r} != overlap.train.tsv")
        rr_tot = {c: math.fsum(rr_vec[c]) for c in ids}
        ov_tot = {c: sum(ov_vec[c]) for c in ids}

        # -- groups, pick, bootstrap (identical rule / seed to phase2_select.py) ------------------
        groups = {}
        for c in ids:
            k = cfg[c]
            key = (k["family"], k["scope"], k["b"], k.get("pt_min_df"))
            pname = "q" if "q" in k else ("p" if "p" in k else "")
            groups.setdefault(key, []).append((k.get(pname) if pname else None, c, pname))
        for grp in groups.values():
            grp.sort(key=lambda m: (m[0] is None, m[0] if m[0] is not None else 0.0, m[1]))
        getters = []
        if any(len(grp) > 1 for grp in groups.values()) and a.resamples > 0:
            rng = random.Random(a.seed)
            getters = [itemgetter(*rng.choices(range(n), k=n)) for _ in range(a.resamples)]
        for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3] or 0)):
            grp = groups[key]
            members = [(m[0], m[1]) for m in grp]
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
            okey = (model, key[0], key[1], str(key[2]), "" if key[3] is None else str(key[3]))
            orig = orig_sel.get(okey)
            if orig is None:
                sys.exit(f"{model}: group {key} has no row in selected.tsv")
            out_rows.append([
                model, key[0], key[1], key[2], "" if key[3] is None else key[3], grp[0][2],
                "" if members[win][0] is None else members[win][0], chosen,
                f"{rr_tot[chosen] / C.RR_SCALE / n:.6f}", f"{te_mean[chosen]:.6f}",
                f"{ov_tot[chosen] / C.RR_SCALE / scored[chosen]:.6f}", len(members), ncand,
                "" if stab != stab else f"{stab:.3f}", n, orig, int(orig != chosen),
                C.manifest_sha(model), g["gen"],
            ])
            flag = "  CHANGED (was " + orig + ")" if orig != chosen else ""
            print(f"  {model:10s} {key[0]:9s} {key[1]:8s} b={key[2]} {chosen:22s} "
                  f"ta={rr_tot[chosen] / C.RR_SCALE / n:.6f} cands={ncand}/{len(members)} "
                  f"stability={stab:.3f}{flag}", file=sys.stderr)

    C.write_atomic(C.RESULTS / "selected_tieaware.tsv",
                   "\t".join(HEADER) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in out_rows))
    ch = sum(r[16] for r in out_rows)
    print(f"wrote {C.RESULTS / 'selected_tieaware.tsv'} ({len(out_rows)} groups, {ch} changed)")


if __name__ == "__main__":
    main()
