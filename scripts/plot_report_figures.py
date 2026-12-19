#!/usr/bin/env python3
"""Figures for the report (report/figures/*.pdf), drawn at print size from the committed summaries.

Same data as the figures under results/phase*/figures/, but sized for a 6.5 in text block with 7-8 pt
text and plain-language labels. Reads only results/; writes only report/figures/.

    .venv/bin/python -I scripts/plot_report_figures.py
"""
import csv
import json
import math
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "report" / "figures"
WIDTH = 6.5
NAME = {"bm25": "BM25", "deepimpact": "DeepImpact", "splade": "SPLADE-v3"}
# Colors match results/phase*/figures: hue follows the model, the family or the arm, never its rank.
MODEL_COLOR = {"bm25": "#257de0", "deepimpact": "#f47230", "splade": "#00b894"}
INK, INK_2, GRID, AXIS = "#191919", "#555555", "#e7e7e7", "#c2c2c2"
DASH = (0, (4, 2))

plt.rcParams.update({
    "pdf.fonttype": 42, "font.size": 7.5,
    "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7.5, "legend.frameon": False, "legend.labelcolor": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
})


def table(path, delimiter="\t"):
    with open(RES / path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def load_json(path):
    return json.loads((RES / path).read_text(encoding="utf-8"))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    print("wrote", OUT / name)


def floor():
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout="constrained")
    for m in NAME:
        info = load_json(f"phase1/{m}/global.json")
        hist = info["histograms"]
        src, col = (hist["values_csv"], "value") if hist["values_csv"] else (hist["log_csv"], "bin_hi")
        rows = table(f"phase1/{m}/{src}", ",")
        count, top = [float(r["count"]) for r in rows], info["weights"]["max"]
        a.step([info["weights"]["min"] / top] + [float(r[col]) / top for r in rows],
               [0.0] + [c / sum(count) for c in accumulate(count)], where="post", color=MODEL_COLOR[m])
        rel = info["floor"]["relative"]
        taus = [t["tau"] for t in rel]
        b.plot(taus, [t["frac_postings"] for t in rel], color=MODEL_COLOR[m], marker="o")
        b.plot(taus, [t["frac_mass"] for t in rel], color=MODEL_COLOR[m], marker="o", ls=DASH, markerfacecolor="white")
    for ax, title, xl, yl in ((a, "All posting weights", "weight / model maximum (log)", "share of postings at or below"),
                              (b, "Postings and weight below a threshold", "threshold / model maximum (log)", "share below the threshold")):
        ax.set(xscale="log", ylim=(0, 1.02), title=title, xlabel=xl, ylabel=yl)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    a.legend(handles=[Line2D([], [], color=MODEL_COLOR[m], label=NAME[m]) for m in NAME], loc="upper left")
    b.legend(handles=[Line2D([], [], color=INK_2, marker="o", label="postings"),
                      Line2D([], [], color=INK_2, marker="o", ls=DASH, markerfacecolor="white", label="total weight")], loc="upper left")
    save(fig, "p1-floor.pdf")


def ub_tightness():
    fig, ax = plt.subplots(figsize=(5.4, 2.1), layout="constrained")
    for m in NAME:
        name = load_json(f"phase1/{m}/terms.json")["ub_tightness_csv"]
        r = sorted(float(x["s10_over_sum_ub"]) for x in table(f"phase1/{m}/{name}", ",") if x["s10_over_sum_ub"])
        med = r[(len(r) + 1) // 2 - 1]
        ax.step([r[0]] + r, [i / len(r) for i in range(len(r) + 1)], where="post", color=MODEL_COLOR[m],
                label=f"{NAME[m]} (median {med:.2f})")
        ax.plot([med], [0.5], "o", color=MODEL_COLOR[m], markersize=6, markeredgecolor="white")
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="10th-best score / sum of term upper bounds", ylabel="share of queries at or below")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "p1-ub-tightness.pdf")


FAMILIES = [  # key, label, color, dashed (per term)
    ("lin-raw/global", "linear", "#257de0", False),
    ("lin-floor/global", "linear + floor", "#f47230", False),
    ("log/global", "log + floor", "#00b894", False),
    ("kmeans/global", "$k$-means", "#f2a600", False),
    ("quantile/global", "quantile", "#ee7fac", False),
    ("lin-raw/per-term", "linear, per term", "#008a17", True),
    ("kmeans/per-term", "$k$-means, per term", "#6a4ce2", True),
    ("quantile/per-term", "quantile, per term", "#ec4647", True),
]


def overlap():
    # As in plot_phase2.py, the tie-aware Train selection replaces the trec_eval-order one where it exists.
    tie_aware = {(r["model"], r["config"]) for r in table("phase2/selected_tieaware.tsv")}
    redone = {m for m, _ in tie_aware}
    rows = [r for r in table("phase2/sweep.tsv") if r["kind"] != "identity"
            and ((r["model"], r["config"]) in tie_aware if r["model"] in redone else r["selected"] in ("1", "True"))
            and not (r["scope"] == "per-term" and r["pt_min_df"] == "65536")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75), sharey=True)
    for ax, m in zip(axes, NAME):
        for key, _, color, dashed in FAMILIES:
            pts = sorted((int(r["b"]), float(r["dev_ov10"])) for r in rows if r["model"] == m and f"{r['family']}/{r['scope']}" == key)
            assert [p[0] for p in pts] == [3, 4, 5, 6, 8], (m, key, pts)
            ax.plot(*zip(*pts), color=color, ls="--" if dashed else "-", marker="o", markeredgecolor="white", markeredgewidth=0.7)
        ax.set(title=NAME[m], xlabel="bits per impact", xticks=(3, 4, 5, 6, 8))
    axes[0].set_ylabel("Dev Overlap@10")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.legend(handles=[Line2D([], [], color=c, ls="--" if d else "-", marker="o", markeredgecolor="white", label=lab) for _, lab, c, d in FAMILIES],
               loc="lower center", ncol=4, columnspacing=1.6)
    save(fig, "p2-overlap-vs-bits.pdf")


CONFIGS = [(f"kmeans-pt-p2-b{b}", f"$k$-means per term, {b} bits") for b in (3, 4, 5)] + \
          [(f"lin-pt-b{b}", f"linear per term, {b} bits") for b in (3, 4, 5)] + \
          [(f"lin-raw-b{b}", f"linear global, {b} bits") for b in (4, 8)]
K_STYLE = {"10": ("#257de0", "o", 0.0), "1000": ("#f47230", "s", 0.0)}
TICKS = {"deepimpact": (2, 3, 5, 10, 15), "splade": (25, 35, 50, 80), "bm25": (1.5, 2, 3, 5, 7)}


def latency():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True)
    for ax, m in zip(axes, ("deepimpact", "splade", "bm25")):
        order = (RES / f"phase3/{m}/order.txt").read_text().strip()
        rows = {(r["config"], r["k"]): float(r["mean_ms"]) for r in table(f"phase3/{m}/bench.tsv") if r["order"] == order}
        for k, (color, marker, off) in K_STYLE.items():
            pts = [(rows[(f"{c}.B128.fx", k)], len(CONFIGS) - 1 - i + off) for i, (c, _) in enumerate(CONFIGS) if (f"{c}.B128.fx", k) in rows]
            assert pts, (m, k)
            ax.plot(*zip(*pts), color=color, marker=marker, ls="none", markersize=5, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(TICKS[m]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(min(rows.values()) / 1.2, max(rows.values()) * 1.2)
        ax.set(title=NAME[m], xlabel="mean ms per query (log)")
    axes[0].set_yticks([len(CONFIGS) - 1 - i for i in range(len(CONFIGS))], [lab for _, lab in CONFIGS], color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, ls="none", label=f"$k={k}$") for k, (c, mk, _) in K_STYLE.items()],
               loc="upper right", ncol=2, borderaxespad=0.1)
    save(fig, "p3-maxscore-latency.pdf")


ARMS = [("a0", "a0: impact-first", "#0072B2", "o"), ("a0c", "a0c: a0 at a1's cost", "#009E73", "D"),
        ("a1", "a1: cost-aware", "#D55E00", "s"), ("df", "df: list length instead of query log", "#CC79A7", "^"),
        ("am1", "am1: spares popular terms", "#E69F00", "v")]


def pareto():
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.1), sharey="col")
    for j, m in enumerate(("deepimpact", "splade")):
        mrr = {r["artifact"]: float(r["rr10_ta"]) for r in table(f"phase4/{m}/quality.tsv") if r["set"] == "dev"}
        cost = {r["artifact"]: float(r["dev_mean_full"]) / 1e6 for r in table(f"phase4/{m}/cost.tsv") if r["dev_mean_full"]}
        prune = [r for r in table(f"phase4/{m}/prune.tsv") if r["pipeline"] == "pq" or r["arm"] == "U"]
        lat = [r for r in table(f"phase4/{m}/latency.tsv") if r["valid"] == "1" and r["k"] == "10"]
        base = next(r["artifact"] for r in lat if r["arm"] == "U")
        top, bottom = axes[0][j], axes[1][j]
        for arm, _, color, marker in ARMS:
            kw = dict(color=color, marker=marker, markeredgecolor="white", markeredgewidth=0.5)
            pts = sorted((-float(r["retained"]), cost[r["artifact"]], mrr[r["artifact"]]) for r in prune if r["arm"] == arm)
            top.plot([p[1] for p in pts], [p[2] for p in pts], **kw)
            pts = sorted((-int(r["rho"]), float(r["mean_ms"]), mrr[r["artifact"]]) for r in lat if r["arm"] == f"pq-{arm}")
            assert pts, (m, arm)
            bottom.plot([p[1] for p in pts], [p[2] for p in pts], **kw)
        star = dict(marker="*", color="black", markersize=9, ls="none", markeredgecolor="white", markeredgewidth=0.4, zorder=4)
        top.plot([cost[base]], [mrr[base]], **star)
        unpruned = [float(r["mean_ms"]) for r in lat if r["arm"] == "U"]
        bottom.plot([math.fsum(unpruned) / len(unpruned)], [mrr[base]], **star)
        top.set(title=NAME[m], xlabel="mean query cost on Dev (million postings)")
        bottom.set(xlabel="MaxScore latency at $k=10$ (ms per query)")
    for row in axes:
        row[0].set_ylabel("Dev MRR@10")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles=[Line2D([], [], marker="*", color="black", ls="none", markersize=8, label="unpruned")]
               + [Line2D([], [], color=c, marker=mk, label=lab) for _, lab, c, mk in ARMS], loc="lower center", ncol=3)
    save(fig, "p4-pareto.pdf")


if __name__ == "__main__":
    floor()
    ub_tightness()
    overlap()
    latency()
    pareto()
