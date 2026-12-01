"""Merge the Phase 2 sweep outputs of every model into results/phase2/sweep<TAG>.tsv.

Usage: python3 -I scripts/phase2_aggregate.py [--tag TAG] [model ...]   (default: splade deepimpact bm25)

`--tag` is the PHASE2_TAG of the run (default: $PHASE2_TAG, else none; write `--tag=-pilot` or
`--tag pilot`): the model directories are `<model><TAG>`, the selection is read from
`selected<TAG>.tsv` and the output is `sweep<TAG>.tsv`, so a pilot never writes the real files.

One row per model x config (including the `identity` oracle row), joining
  results/phase2/<m>/configs.jsonl   config, fit report, error stats, space, duplicate_of, coverage
  results/phase2/<m>/eval.tsv        trec_eval summaries for dev / train / dl19 / dl20
  results/phase2/<m>/overlap.tsv     Overlap@10 / @1000
  artifacts/phase2/<m>/perquery/<set>.overlap.tsv   per-query overlap -> judged-qid DL overlap
  artifacts/phase2/<m>/eval/<gen>/qrels.<set>.tsv   the judged DL topics (roster x qrels)
  runs/phase2/<m>/dl19|dl20/<id>.trec               DL runs -> unjudged@10

Nothing is joined unless it is verified first: the manifest is a finished (non-fit-only) sweep, the
rosters match their hashes, the evaluation generation is the one the manifest and the qrels hash
to, and the Train-only selection RE-COMPUTED from the current Train inputs equals
selected<TAG>.tsv row for row (a stale or edited selection aborts). eval.tsv / overlap.tsv must
hold every expected row exactly once, every config's per-query overlap file must cover the same
scored qids as identity (and have `scored` rows), and every DL run file must exist. Every output
row carries the manifest sha256, the generation and the `partial` flag.

Column conventions:
  <set>_rr10, <set>_ndcg10, <set>_recall1000   trec_eval values (see spec section 6.4 for flags)
  <set>_ov10, <set>_ov1000, <set>_identical10    Overlap vs the exact oracle, over ALL queries of the set
  dl19_ov10_judged, ...                          the same over the judged DL topics only (43 / 54)
  dl19_unjudged10, dl20_unjudged10               share of top-10 docs of the judged topics without a qrel
  bpp_*                                          bits per posting (space.bits_per_posting)
  bytes_total_fixed, bytes_total_adaptive        exact bytes
  fit_converged, fit_local_nonconverged          Lloyd convergence (null cells = not applicable)
  err_*                                          reconstruction error; a null (e.g. rel_mae_ge_f
                                                 with no qualifying posting) is an EMPTY cell
"""

import argparse
import importlib.util
import json
import sys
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
ARTIFACTS = C.ARTIFACTS
RUNS = C.RUNS
SETS = list(C.SETS)
EVAL_METRICS = {s: list(v) for s, v in C.EVAL_METRICS.items()}

SPACE_COMPONENTS = [
    "docids", "impacts_fixed", "impacts_adaptive", "directory_fixed", "directory_adaptive",
    "lexicon", "cb_map", "codebooks", "header", "vocab", "total_fixed", "total_adaptive",
]
ERROR_FIELDS = [
    "sat_low", "below_r0", "above_rmax", "rmse", "rel_mae", "rel_mae_ge_f", "max_abs",
    "mass_bias", "impact_weighted_rmse", "h_code", "h_code_given_term",
]
FIT_FIELDS = [
    "iters", "converged", "repairs", "points_used", "points_merged", "distortion", "degenerate",
]
REPORT_FIELDS = [
    "pt_codebooks", "pt_posting_coverage", "local_nonconverged", "local_repairs",
    "local_points_merged", "local_degenerate",
]

read_tsv = C.read_tsv


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def read_qrels(path):
    """TREC qrels -> {qid: set(docids judged)}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                out.setdefault(p[0], set()).add(p[2])
    return out


def unjudged_at_10(run_path, judged):
    """Share of the top-10 docs of the judged topics that have no qrel (rows are rank ordered)."""
    seen, total, unj = {}, 0, 0
    with open(run_path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 3:  # blank line
                continue
            q = p[0]
            if q not in judged:
                continue
            c = seen.get(q, 0)
            if c >= 10:
                continue
            seen[q] = c + 1
            total += 1
            unj += p[2] not in judged[q]
    return None if total == 0 else unj / total


def unique_rows(path, key_cols, what):
    out = {}
    for r in read_tsv(path):
        k = tuple(r[c] for c in key_cols)
        if k in out:
            sys.exit(f"{path}: duplicate {what} row {k}")
        out[k] = r
    return out


def main():
    sys.argv[1:] = C.fix_argv(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_tag_arg(ap)
    ap.add_argument("models", nargs="*", default=list(C.MODELS))
    args = ap.parse_args()
    tag = C.resolve_tag(args)
    models = args.models
    for m in models:
        if m not in C.MODELS:
            sys.exit(f"unknown model {m!r}")
    sel_path = RESULTS / f"selected{tag}.tsv"
    if not sel_path.exists():
        sys.exit(f"{sel_path} is missing: run scripts/phase2_select.py for every model first "
                 "(selection is frozen from Train data before Dev / DL metrics are joined)")

    columns = ["model", "config", "kind", "family", "scope", "b", "q", "p", "pt_min_df",
               "duplicate_of", "selected", "pt_query_coverage"]
    for s in SETS:
        columns += [f"{s}_{m}" for m in EVAL_METRICS[s]]
    for s in SETS:
        columns += [f"{s}_ov10", f"{s}_ov1000", f"{s}_identical10", f"{s}_scored"]
    for s in ("dl19", "dl20"):
        columns += [f"{s}_ov10_judged", f"{s}_ov1000_judged", f"{s}_judged_queries", f"{s}_unjudged10"]
    columns += [f"bpp_{c}" for c in SPACE_COMPONENTS] + ["bytes_total_fixed", "bytes_total_adaptive"]
    columns += [f"err_{c}" for c in ERROR_FIELDS]
    columns += [f"fit_{c}" for c in FIT_FIELDS] + [f"fit_{c}" for c in REPORT_FIELDS]
    columns += ["floor", "manifest_sha256", "gen", "partial"]

    out_rows = []
    for model in models:
        m = model + tag  # directory name
        res = RESULTS / m
        manifest, g, gd = C.verify_generation(m)
        selected_rows = SEL.verify_selection(m, sel_path)  # re-run + exact match, or abort
        selected = {r["config"] for r in selected_rows}
        msha = C.manifest_sha(m)
        partial = C.is_partial(manifest)
        cfgs = [json.loads(l) for l in open(res / "configs.jsonl", encoding="utf-8")]
        ids = [r["id"] for r in cfgs]
        if ids != ["identity"] + list(manifest["configs"]):
            sys.exit(f"{m}: configs.jsonl and manifest.json disagree on the config roster")

        # -- complete, duplicate-free summary tables ------------------------------------------
        ev = unique_rows(res / "eval.tsv", ("config", "set", "metric"), "eval")
        ovr = unique_rows(res / "overlap.tsv", ("config", "set"), "overlap")
        for cid in ids:
            for s in SETS:
                if (cid, s) not in ovr:
                    sys.exit(f"{m}: overlap.tsv has no row for ({cid}, {s})")
                for met in EVAL_METRICS[s]:
                    if (cid, s, met) not in ev:
                        sys.exit(f"{m}: eval.tsv has no row for ({cid}, {s}, {met})")
        # eval.tsv must equal the `all` rows of the generation's per-query files (it is derived
        # from them by phase2_eval.py collect; a hand-edited Dev/DL value is caught here).
        for (cid, s_, met), r in ev.items():
            pq = gd / s_ / f"{cid}.{met}.tsv"
            if not pq.exists():
                sys.exit(f"{m}: per-query file {pq} is missing")
            _per, allv = C.read_perquery(pq)
            if r["value"] != f"{allv:.4f}":
                sys.exit(f"{m}: eval.tsv ({cid}, {s_}, {met}) = {r['value']} but {pq} says "
                         f"{allv:.4f} (eval.tsv modified or stale)")
        extra = {k[0] for k in list(ev) + list(ovr)} - set(ids)
        if extra:
            sys.exit(f"{m}: eval/overlap rows for unknown configs {sorted(extra)[:5]}")

        # -- per-query overlap: every config must cover the identical scored qids ----------------
        dl_judged = {s: read_qrels(gd / f"qrels.{s}.tsv") for s in ("dl19", "dl20")}
        judged_ov = {}  # (set, config) -> (mean ov10, mean ov1000, n) over judged topics
        for s in SETS:
            p = ARTIFACTS / m / "perquery" / f"{s}.overlap.tsv"
            per = {}
            for r in read_tsv(p):
                k = (r["config"], r["qid"])
                if k in per:
                    sys.exit(f"{p}: duplicate row {k}")
                per[k] = (float(r["ov10"]), float(r["ov1000"]))
            by_cfg = {}
            for (c, q), v in per.items():
                by_cfg.setdefault(c, {})[q] = v
            ref = set(by_cfg.get("identity", {}))
            for cid in ids:
                got = by_cfg.get(cid, {})
                if len(got) != int(ovr[(cid, s)]["scored"]) or set(got) != ref:
                    sys.exit(f"{p}: {cid} has {len(got)} rows (scored={ovr[(cid, s)]['scored']}) "
                             "or a qid set different from identity's")
            if s in dl_judged:
                for cid in ids:
                    acc = [(a, b) for q, (a, b) in by_cfg[cid].items() if q in dl_judged[s]]
                    if acc:
                        judged_ov[(s, cid)] = (sum(a for a, _ in acc) / len(acc),
                                               sum(b for _, b in acc) / len(acc), len(acc))
        for s in ("dl19", "dl20"):
            for cid in ids:
                if not (RUNS / m / s / f"{cid}.trec").exists():
                    sys.exit(f"{m}: DL run {RUNS / m / s / (cid + '.trec')} is missing")

        for row in cfgs:
            cid = row["id"]
            conf = row.get("config") or {}
            fit = row.get("fit") or {}
            gfit = fit.get("global") or {}
            err = row.get("error") or {}
            d = {
                "model": model, "config": cid, "kind": row["kind"], "family": conf.get("family"),
                "scope": conf.get("scope"), "b": conf.get("b"), "q": conf.get("q"), "p": conf.get("p"),
                "pt_min_df": conf.get("pt_min_df"), "duplicate_of": row.get("duplicate_of"),
                "selected": cid in selected, "pt_query_coverage": row.get("pt_query_coverage"),
                "floor": fit.get("floor"), "manifest_sha256": msha, "gen": g["gen"],
                "partial": partial,
            }
            if row["kind"] == "identity":
                d["family"] = "identity"
                d["b"] = (row.get("native") or {}).get("width")
            for s in SETS:
                for met in EVAL_METRICS[s]:
                    d[f"{s}_{met}"] = ev[(cid, s, met)]["value"]
                o = ovr[(cid, s)]
                d[f"{s}_ov10"] = o["overlap10"]
                d[f"{s}_ov1000"] = o["overlap1000"]
                d[f"{s}_identical10"] = o["identical10"]
                d[f"{s}_scored"] = o["scored"]
            for s in ("dl19", "dl20"):
                j = judged_ov.get((s, cid))
                if j:
                    d[f"{s}_ov10_judged"], d[f"{s}_ov1000_judged"], d[f"{s}_judged_queries"] = j
                d[f"{s}_unjudged10"] = unjudged_at_10(RUNS / m / s / f"{cid}.trec", dl_judged[s])
            bpp = row["space"]["bits_per_posting"]
            for c in SPACE_COMPONENTS:
                d[f"bpp_{c}"] = bpp[c]
            d["bytes_total_fixed"] = row["space"]["bytes"]["total_fixed"]
            d["bytes_total_adaptive"] = row["space"]["bytes"]["total_adaptive"]
            for c in ERROR_FIELDS:
                d[f"err_{c}"] = err.get(c)  # null -> empty cell
            for c in FIT_FIELDS:
                d[f"fit_{c}"] = gfit.get(c)
            for c in REPORT_FIELDS:
                d[f"fit_{c}"] = fit.get(c)
            out_rows.append(d)
        print(f"{m}: {len(cfgs)} configs, {sum(1 for r in out_rows if r['model'] == model and r['selected'])} selected")

    path = RESULTS / f"sweep{tag}.tsv"
    C.write_atomic(path, "\t".join(columns) + "\n" + "".join(
        "\t".join(fmt(d.get(c)) for c in columns) + "\n" for d in out_rows))
    print(f"wrote {path} ({len(out_rows)} rows, {len(columns)} columns)")


if __name__ == "__main__":
    main()
