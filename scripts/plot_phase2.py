"""Quantization sweep figures and headline tables from results/phase2/sweep<TAG>.tsv (+ significance<TAG>.tsv).

Usage: .venv/bin/python -I scripts/plot_phase2.py [--tag=TAG] [--out results/phase2/figures]

Reads only the aggregated, provenance-checked tables written by phase2_aggregate.py /
phase2_signif.py (which verify generation + Train-only selection). "Selected" rows are the
Train-tune choice of q (floors) / p (k-means exponent) per (model, family, scope, b); Dev / DL
numbers below never influenced that choice.

Writes:
  figures/fig1_overlap10_vs_bits.png   Dev Overlap@10 vs b, selected configs, one panel per model
  figures/fig2_devmrr_vs_bits.png      tie-aware Dev MRR@10 vs b (dotted line = native-grid oracle)
  figures/fig3_dl_ndcg_vs_bits.png     tie-aware DL19 / DL20 nDCG@10 vs b
  figures/fig4_pareto_space.png        total bits/posting vs Dev Overlap@10 (all configs; selected highlighted)
  figures/fig5_space_breakdown.png     bits/posting components: native grid vs best 4-bit config

Relevance metrics are the tie-aware ones of results/phase2/tieaware.tsv (scripts/phase2_tieaware.py):
trec_eval's docno tie-break biases tie-heavy configs (see results/phase2.md, "Tie artifact").
tieaware.tsv only covers runs that were kept (Dev / Train: selected configs + identity; DL: all), so
fig4 plots Overlap@10, which exists for every config and does not depend on qrels.
  figures/fig6_pt_coverage.png         per-term k-means: b-dependent eligibility vs fixed set vs global
  tables.md                            headline markdown tables (selected configs; full sweep is sweep.tsv)
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MODELS = ("bm25", "deepimpact", "splade")
LABEL = {"bm25": "BM25", "deepimpact": "DeepImpact", "splade": "SPLADE-v3"}
BITS = (3, 4, 5, 6, 8)
NATIVE_BITS = {"bm25": "22-bit grid", "deepimpact": "8-bit grid", "splade": "15-bit grid"}

# Families in a FIXED order -> fixed categorical slots (validated reference palette, light mode;
# adjacent-pair CVD dE >= 11.8). Per-term families are dashed (secondary encoding: identity is
# never color-alone) and every panel carries a legend.
FAMILIES = [
    # key,                 label,                        color,     dashed
    ("lin-raw/global",     "linear (scale-by-max)",      "#257de0", False),
    ("lin-floor/global",   "linear + floor (q*)",        "#f47230", False),
    ("log/global",         "log + floor (q*)",           "#00b894", False),
    ("kmeans/global",      "k-means w^p (p*)",           "#f2a600", False),
    ("quantile/global",    "quantile (control)",         "#ee7fac", False),
    ("lin-raw/per-term",   "linear per-term",            "#008a17", True),
    ("kmeans/per-term",    "k-means per-term (p*)",      "#6a4ce2", True),
    ("quantile/per-term",  "quantile per-term",          "#ec4647", True),
]
FX_KEY = "kmeans/per-term-fx"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MUTED = "#c9c9c9"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK,
    "lines.linewidth": 2.0, "lines.markersize": 6.5, "savefig.dpi": 160,
})


def die(msg):
    sys.exit(f"ERROR: {msg}")


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def family_key(r):
    k = f"{r['family']}/{r['scope']}"
    if r["scope"] == "per-term" and r.get("pt_min_df") == "65536":
        return FX_KEY
    return k


def load(tag):
    p = Path("results/phase2") / f"sweep{tag}.tsv"
    if not p.exists():
        die(f"{p} missing: run phase2_aggregate.py first")
    rows = list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"))
    for r in rows:
        if r["partial"] not in ("0", "False") and not tag:
            die("partial sweep rows in the untagged table")
    return rows


def join_tieaware(rows):
    """Add ta_<set>_<metric> columns from results/phase2/tieaware.tsv (dies if it is missing)."""
    p = Path("results/phase2") / "tieaware.tsv"
    if not p.exists():
        die(f"{p} missing: run scripts/phase2_tieaware.py first")
    ta = {(r["model"], r["config"], r["set"], r["metric"]): r["ta_tie_aware"]
          for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")}
    for r in rows:
        for s, met in (("dev", "rr10"), ("train", "rr10"), ("dl19", "ndcg10"), ("dl20", "ndcg10")):
            r[f"ta_{s}_{met}"] = ta.get((r["model"], r["config"], s, met), "")
        if r["selected"] in ("1", "True") or r["kind"] == "identity":
            if not r["ta_dev_rr10"] or not r["ta_train_rr10"]:
                die(f"{r['model']}/{r['config']}: selected but not in tieaware.tsv")


def selected_by(rows):
    """{model: {family_key: {b: row}}} of Train-selected configs; plus identity rows."""
    sel, ident = defaultdict(lambda: defaultdict(dict)), {}
    for r in rows:
        if r["kind"] == "identity":
            ident[r["model"]] = r
            continue
        if r["selected"] not in ("1", "True"):
            continue
        b = int(r["b"])
        fk = family_key(r)
        if b in sel[r["model"]][fk]:
            die(f"two selected rows for {r['model']} {fk} b={b}")
        sel[r["model"]][fk][b] = r
    return sel, ident


def panels(models, title, ylabel, h=3.4):
    fig, axes = plt.subplots(1, len(models), figsize=(4.3 * len(models), h), squeeze=False)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    for ax, m in zip(axes[0], models):
        ax.set_title(LABEL[m], loc="left")
        ax.set_xlabel("bits per impact (b)")
        ax.set_xticks(BITS)
    axes[0][0].set_ylabel(ylabel)
    return fig, axes[0]


def family_lines(ax, fam_rows, col, keys=None):
    for key, label, color, dashed in FAMILIES:
        if keys is not None and key not in keys:
            continue
        pts = [(b, fnum(fam_rows.get(key, {}).get(b, {}).get(col))) for b in BITS]
        pts = [(b, y) for b, y in pts if y is not None]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, ls="--" if dashed else "-", marker="o",
                markeredgecolor="white", markeredgewidth=1.2, label=label)


def legend_below(fig, ncol=4, oracle=False):
    handles = [Line2D([], [], color=c, ls="--" if d else "-", marker="o", markeredgecolor="white",
                      label=lab) for _, lab, c, d in FAMILIES]
    if oracle:
        handles.append(Line2D([], [], color=INK_2, ls=":", lw=1.4, label="native-grid oracle"))
        ncol += 1
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))


def save(fig, out, name, bottom=0.2):
    fig.tight_layout(rect=(0, bottom, 1, 0.94))
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {path}")


def oracle_line(ax, y):
    # Identified via the legend entry (legend_below(..., oracle=True)); an in-plot text label
    # collided with the family lines, which converge on the oracle at high b.
    if y is None:
        return
    ax.axhline(y, color=INK_2, ls=":", lw=1.4, zorder=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/phase2/figures")
    a = ap.parse_args()
    out = Path(a.out)
    rows = load(a.tag)
    if a.tag:
        die("tie-aware metrics exist only for the untagged sweep")
    # Train-selection stability (bootstrap share) lives in selected<TAG>.tsv; join it by config.
    sp = Path("results/phase2") / f"selected{a.tag}.tsv"
    stab = {}
    if sp.exists():
        for r in csv.DictReader(open(sp, encoding="utf-8"), delimiter="\t"):
            stab[(r["model"], r["config"])] = r["stability"]
    for r in rows:
        r["stability"] = stab.get((r["model"], r["config"]), "")
    # Models re-selected on tie-aware Train MRR@10 (phase2_reselect_tieaware.py): that selection
    # (and its stability) replaces the trec_eval-order one; `selected_te` keeps the original flag.
    tp = Path("results/phase2") / "selected_tieaware.tsv"
    if tp.exists():
        tsel = list(csv.DictReader(open(tp, encoding="utf-8"), delimiter="\t"))
        tmodels = {r["model"] for r in tsel}
        tstab = {(r["model"], r["config"]): r["stability"] for r in tsel}
        for r in rows:
            r["selected_te"] = r["selected"]
            if r["model"] in tmodels and r["kind"] != "identity":
                key = (r["model"], r["config"])
                r["selected"] = "1" if key in tstab else "0"
                r["stability"] = tstab.get(key, "")
    join_tieaware(rows)  # after the selection override: every selected row needs tie-aware values
    sel, ident = selected_by(rows)
    models = [m for m in MODELS if m in sel]
    if not models:
        die("no selected rows")

    # fig1 / fig2: Dev fidelity and quality vs b
    for col, name, title, ylabel, ocol in [
        ("dev_ov10", "fig1_overlap10_vs_bits.png",
         "Dev Small Overlap@10 with the native-grid oracle (Train-selected configs)", "Overlap@10", None),
        ("ta_dev_rr10", "fig2_devmrr_vs_bits.png",
         "Dev Small MRR@10 (tie-aware) vs bits per impact (Train-selected configs)", "MRR@10", "ta_dev_rr10"),
    ]:
        fig, axes = panels(models, title, ylabel)
        for ax, m in zip(axes, models):
            family_lines(ax, sel[m], col)
            if ocol:
                oracle_line(ax, fnum(ident.get(m, {}).get(ocol)))
                ax.set_title(f"{LABEL[m]} · oracle on {NATIVE_BITS[m]}", loc="left")
        legend_below(fig, oracle=bool(ocol))
        save(fig, out, name)

    # fig3: DL19 / DL20 nDCG@10 (2 rows)
    fig, axes2 = plt.subplots(2, len(models), figsize=(4.3 * len(models), 6.2), squeeze=False)
    fig.suptitle("TREC DL nDCG@10 (tie-aware) vs bits per impact (Train-selected configs; n = 43 / 54 topics)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    for i, s in enumerate(("dl19", "dl20")):
        for ax, m in zip(axes2[i], models):
            ax.set_title(f"{LABEL[m]} · {s.upper()}", loc="left")
            ax.set_xticks(BITS)
            family_lines(ax, sel[m], f"ta_{s}_ndcg10")
            oracle_line(ax, fnum(ident.get(m, {}).get(f"ta_{s}_ndcg10")))
            if i == 1:
                ax.set_xlabel("bits per impact (b)")
        axes2[i][0].set_ylabel("nDCG@10")
    legend_below(fig, oracle=True)
    save(fig, out, "fig3_dl_ndcg_vs_bits.png", bottom=0.17)

    # fig4: Pareto, all configs muted, selected colored by scope, identity marked
    fig, axes = plt.subplots(1, len(models), figsize=(4.3 * len(models), 3.6), squeeze=False)
    fig.suptitle("Index size vs Dev Overlap@10 (every config; Train-selected highlighted)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    for ax, m in zip(axes[0], models):
        ax.set_title(LABEL[m], loc="left")
        ax.set_xlabel("total bits / posting (fixed-width impacts)")
        allr = [r for r in rows if r["model"] == m and r["kind"] != "identity"]
        xs = [fnum(r["bpp_total_fixed"]) for r in allr]
        ys = [fnum(r["dev_ov10"]) for r in allr]
        ax.scatter(xs, ys, s=14, color=MUTED, edgecolors="none", label="all configs", zorder=2)
        for scope, color, mk in (("global", "#257de0", "o"), ("per-term", "#f47230", "s")):
            pr = [r for r in allr if r["selected"] in ("1", "True") and r["scope"] == scope]
            ax.scatter([fnum(r["bpp_total_fixed"]) for r in pr], [fnum(r["dev_ov10"]) for r in pr],
                       s=40, color=color, marker=mk, edgecolors="white", linewidths=1.2,
                       label=f"selected, {scope}", zorder=3)
        idr = ident.get(m)
        if idr:
            ax.scatter([fnum(idr["bpp_total_fixed"])], [fnum(idr["dev_ov10"])], s=90, marker="*",
                       color=INK, edgecolors="white", linewidths=1.0, label="native grid", zorder=4)
    axes[0][0].set_ylabel("Dev Overlap@10")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    save(fig, out, "fig4_pareto_space.png", bottom=0.16)

    # fig5: space breakdown, native vs best selected 4-bit (highest tie-aware Train MRR@10 among
    # selected b=4; Train only, so still leakage-free)
    comps = [("docids", "docIDs (d-gaps)", "#257de0"), ("impacts_fixed", "impacts", "#f47230"),
             ("directory_fixed", "block directory", "#00b894"),
             ("meta", "lexicon + codebooks + header + vocab", "#f2a600")]
    bars = []
    for m in models:
        cands = [r for fam in sel[m].values() for b, r in fam.items() if b == 4]
        best = max(cands, key=lambda r: (fnum(r["ta_train_rr10"]) or -1, r["config"])) if cands else None
        for lab, r in ((f"{LABEL[m]} · native", ident.get(m)), (f"{LABEL[m]} · {best['config']}" if best else None, best)):
            if r is None or lab is None:
                continue
            v = {c: fnum(r[f"bpp_{c}"]) or 0.0 for c in ("docids", "impacts_fixed", "directory_fixed",
                                                         "lexicon", "cb_map", "codebooks", "header", "vocab")}
            v["meta"] = v["lexicon"] + v["cb_map"] + v["codebooks"] + v["header"] + v["vocab"]
            bars.append((lab, v, fnum(r["bpp_total_fixed"])))
    fig, ax = plt.subplots(figsize=(9.0, 0.55 * len(bars) + 1.8))
    fig.suptitle("Bits per posting by component: native grid vs best Train-selected 4-bit config",
                 color=INK, fontsize=12, x=0.01, ha="left")
    for i, (lab, v, tot) in enumerate(reversed(bars)):
        left = 0.0
        for key, name, color in comps:
            w = v[key]
            ax.barh(i, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=2,
                    label=name if i == 0 else None)
            left += w
        ax.annotate(f"{tot:.2f}", (left, i), xytext=(4, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=8.5)
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([b[0] for b in reversed(bars)], color=INK, fontsize=8.5)
    ax.set_xlabel("bits / posting")
    ax.grid(axis="y", visible=False)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    save(fig, out, "fig5_space_breakdown.png", bottom=0.12)

    # fig6: per-term coverage decomposition (k-means): b-dependent eligibility vs fixed set vs global
    fig, axes = panels(models, "Per-term k-means: b-dependent eligibility vs fixed eligible set (df ≥ 65,536)",
                       "Dev Overlap@10")
    series6 = [("kmeans/global", "global k-means (p*)", "#257de0", "-"),
               ("kmeans/per-term", "per-term, df ≥ 256·2^b (p*)", "#f47230", "--"),
               (FX_KEY, "per-term, fixed df ≥ 65,536 (p=1)", "#00b894", "-.")]
    for ax, m in zip(axes, models):
        for key, lab, color, ls in series6:
            pts = [(b, fnum(sel[m].get(key, {}).get(b, {}).get("dev_ov10"))) for b in BITS]
            pts = [(b, y) for b, y in pts if y is not None]
            if pts:
                ax.plot(*zip(*pts), color=color, ls=ls, marker="o", markeredgecolor="white",
                        markeredgewidth=1.2, label=lab)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    save(fig, out, "fig6_pt_coverage.png", bottom=0.18)

    # tables.md: headline tables (selected configs per family x b)
    md = ["# Quantization sweep headline tables (generated by scripts/plot_phase2.py)\n",
          "Selected = Train-tune choice of q / p (Train-only selection); Dev/DL values never entered selection. "
          "BM25 and DeepImpact use the tie-aware re-selection (results/phase2/selected_tieaware.tsv); "
          "SPLADE the original one (its scores almost never tie). "
          "`*` marks a non-converged k-means fit (1,000-step cap).\n",
          "MRR@10 / nDCG@10 are tie-aware (expected value over random orders within equal scores, "
          "`results/phase2/tieaware.tsv`); `te` is the trec_eval-order value, biased by its docno tie-break "
          "for tie-heavy configs (results/phase2.md, \"Tie artifact\").\n"]
    for m in models:
        idr = ident.get(m, {})
        md.append(f"\n## {LABEL[m]}\n")
        md.append(f"Native grid ({NATIVE_BITS[m]}): Dev MRR@10 {fnum(idr.get('ta_dev_rr10')):.4f} "
                  f"(te {idr.get('dev_rr10')}), DL19 nDCG@10 {fnum(idr.get('ta_dl19_ndcg10')):.4f}, "
                  f"DL20 nDCG@10 {fnum(idr.get('ta_dl20_ndcg10')):.4f}, "
                  f"total {fnum(idr.get('bpp_total_fixed')) or 0:.2f} bits/posting.\n")
        md.append("| b | family | config | Dev MRR@10 | Dev MRR@10 (te) | Dev Ov@10 | Dev Ov@1000 | "
                  "DL19 nDCG@10 | DL20 nDCG@10 | DL19 / DL20 Ov@10 (judged) | "
                  "bits/posting (fixed / adaptive) | H(code|term) | Train stability |")
        md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|")
        keys = [k for k, *_ in FAMILIES] + [FX_KEY]
        names = {k: lab for k, lab, *_ in FAMILIES}
        names[FX_KEY] = "k-means per-term, fixed set"
        for b in BITS:
            for k in keys:
                r = sel[m].get(k, {}).get(b)
                if not r:
                    continue
                star = "*" if r.get("fit_converged") in ("0", "False") or (fnum(r.get("fit_local_nonconverged")) or 0) > 0 else ""
                g = lambda c, d=4: (f"{fnum(r.get(c)):.{d}f}" if fnum(r.get(c)) is not None else "–")  # noqa: E731
                md.append(f"| {b} | {names[k]} | `{r['config']}`{star} | {g('ta_dev_rr10')} | {g('dev_rr10')} | "
                          f"{g('dev_ov10', 3)} | {g('dev_ov1000', 3)} | {g('ta_dl19_ndcg10')} | {g('ta_dl20_ndcg10')} | "
                          f"{g('dl19_ov10_judged', 3)} / {g('dl20_ov10_judged', 3)} | "
                          f"{g('bpp_total_fixed', 2)} / {g('bpp_total_adaptive', 2)} | "
                          f"{g('err_h_code_given_term', 2)} | {r.get('stability', '') or '–'} |")
    for fname, title in ((f"significance_tieaware{a.tag}.tsv",
                          "Paired randomization tests, tie-aware metrics (selected 4-bit configs)"),
                         (f"significance{a.tag}.tsv",
                          "Paired randomization tests, trec_eval order (biased for tie-heavy configs; kept for the record)")):
        sig = Path("results/phase2") / fname
        if not sig.exists():
            continue
        md.append(f"\n## {title}\n")
        md.append("| model | config | vs | set | metric | n | mean config | mean vs | diff | p |")
        md.append("|---|---|---|---|---|---:|---:|---:|---:|---:|")
        for r in csv.DictReader(open(sig, encoding="utf-8"), delimiter="\t"):
            md.append(f"| {LABEL.get(r['model'], r['model'])} | `{r['config']}` | `{r['vs']}` | {r['set']} | "
                      f"{r['metric']} | {r['n']} | {r['mean_config']} | {r['mean_vs']} | {r['mean_diff']} | {r['p_value']} |")
    (Path("results/phase2") / f"tables{a.tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote results/phase2/tables{a.tag}.md")


if __name__ == "__main__":
    main()
