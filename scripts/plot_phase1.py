#!/usr/bin/env python3
"""Diagnostic figures: BM25 vs. DeepImpact vs. SPLADE-v3.

Reads only the summaries under results/phase1/ (written by `lsr profile ...`) and saves PNGs to
results/phase1/figures/. Every plotted number is also in those CSV / JSON files.

    .venv/bin/python -I scripts/plot_phase1.py [--results DIR] [--strict]

A figure whose inputs are missing is skipped with a warning; --strict turns any warning into a
non-zero exit status.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FuncFormatter,
    LogLocator,
    NullFormatter,
    PercentFormatter,
)

MODELS = ("bm25", "deepimpact", "splade")
LABEL = {"bm25": "BM25", "deepimpact": "DeepImpact", "splade": "SPLADE-v3"}
# Color follows the model in every figure. The three hues are colorblind-safe in all pairs.
COLOR = {"bm25": "#257de0", "deepimpact": "#f47230", "splade": "#00b894"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK,
        "lines.linewidth": 2.0,
        "savefig.dpi": 160,
    }
)

WARNINGS: list[str] = []
SAVED: list[Path] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"[plot] warning: {msg}", file=sys.stderr)


def read_json(path: Path):
    if not path.is_file():
        warn(f"missing {path}")
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: Path):
    if not path.is_file():
        warn(f"missing {path}")
        return None
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def column(rows, name: str) -> list[float]:
    """Non-empty values of a numeric CSV column."""
    return [float(r[name]) for r in rows if r[name] != ""]


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    # No timestamps or version strings, so unchanged inputs give unchanged files.
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    SAVED.append(path)
    print(f"[plot] wrote {path}")


def plain_log_ticks(ax, lo: float, hi: float) -> None:
    """On a log x-axis spanning under three decades, label ticks as plain numbers."""
    if lo <= 0 or hi / lo >= 1000:
        return
    if hi / lo < 3:
        subs = (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    elif hi / lo < 30:
        subs = (1.0, 1.5, 2.0, 3.0, 5.0, 7.0)
    else:
        subs = (1.0, 2.0, 5.0)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=subs, numticks=20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def distribution(results: Path, model: str, info: dict):
    """(x, count, weight_sum) of the weight distribution; x = the value, or the bin's upper edge."""
    hist = info["histograms"]
    if hist["values_csv"]:
        rows = read_csv(results / model / hist["values_csv"])
        x = "value"
    else:
        rows = read_csv(results / model / hist["log_csv"])
        x = "bin_hi"
    if not rows:
        return None
    return column(rows, x), column(rows, "count"), column(rows, "weight_sum")


def fig_floor(results: Path, out: Path, globals_: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    plotted = []
    for m, info in globals_.items():
        dist = distribution(results, m, info)
        if dist is None:
            continue
        x, count, _ = dist
        top = info["weights"]["max"]
        total = sum(count)
        xs = [info["weights"]["min"] / top] + [v / top for v in x]
        ys = [0.0] + [c / total for c in accumulate(count)]
        a.step(xs, ys, where="post", color=COLOR[m], label=LABEL[m])
        rel = info["floor"]["relative"]
        taus = [t["tau"] for t in rel]
        # The step curve comes from 200 log bins (exact only for models with an exact value table),
        # so overlay the exact floor fractions computed by the profiler at the tau thresholds.
        a.plot(taus, [t["frac_postings"] for t in rel], linestyle="none", marker="o",
               markersize=4.5, color=COLOR[m])
        b.plot(
            taus,
            [t["frac_postings"] for t in rel],
            color=COLOR[m],
            marker="o",
            markersize=5.5,
        )
        b.plot(
            taus,
            [t["frac_mass"] for t in rel],
            color=COLOR[m],
            linestyle=(0, (4, 2)),
            marker="o",
            markersize=5.5,
            markerfacecolor="white",
        )
        plotted.append(m)
    if not plotted:
        plt.close(fig)
        return
    a.set_xscale("log")
    a.set_title("Cumulative distribution of posting weights", loc="left")
    a.text(0.99, 0.02, "curve: binned (200 log bins; exact for integer-valued models)\n"
           "dots: exact share at τ·max", transform=a.transAxes, ha="right", va="bottom",
           fontsize=8, color=INK_2)
    a.set_xlabel("weight / global max of the model (log)")
    a.set_ylabel("share of postings at or below")
    a.set_ylim(0, 1.02)
    a.yaxis.set_major_formatter(PercentFormatter(1.0))
    a.legend(loc="upper left")

    b.set_xscale("log")
    b.set_title("Below τ · max: where postings are vs. where score is", loc="left")
    b.set_xlabel("threshold τ, relative to the global max (log)")
    b.set_ylabel("share below the threshold")
    b.set_ylim(0, 1.02)
    b.yaxis.set_major_formatter(PercentFormatter(1.0))
    handles = [Line2D([], [], color=COLOR[m], label=LABEL[m]) for m in plotted]
    handles += [
        Line2D([], [], color=INK_2, marker="o", label="postings"),
        Line2D(
            [],
            [],
            color=INK_2,
            linestyle=(0, (4, 2)),
            marker="o",
            markerfacecolor="white",
            label="weight mass",
        ),
    ]
    b.legend(handles=handles, loc="upper left")
    save(fig, out, "fig1_floor.png")


def fig_log_hist(results: Path, out: Path, globals_: dict) -> None:
    data = {}
    for m, info in globals_.items():
        rows = read_csv(results / m / info["histograms"]["log_csv"])
        if not rows:
            continue
        edges = [float(rows[0]["bin_lo"])] + column(rows, "bin_hi")
        if edges[0] >= edges[-1]:
            warn(f"{m}: all weights equal, no log histogram")
            continue
        data[m] = (edges, column(rows, "count"), column(rows, "weight_sum"))
    if not data:
        return
    fig, axes = plt.subplots(
        len(data), 1, figsize=(9.5, 2.9 * len(data)), layout="constrained", squeeze=False
    )
    for ax, (m, (edges, count, mass)) in zip(axes[:, 0], data.items()):
        post = [c / sum(count) for c in count]
        share = [w / sum(mass) for w in mass]
        ax.stairs(post, edges, fill=True, color=COLOR[m], alpha=0.45)
        ax.set_xscale("log")
        plain_log_ticks(ax, edges[0], edges[-1])
        twin = ax.twinx()
        twin.stairs(share, edges, color=INK, linewidth=1.2)
        # Both axes are shares of a total on the *same* limits, so the two curves compare
        # directly and no scale alignment is implied.
        top = 1.08 * max(max(post), max(share))
        ax.set_ylim(0, top)
        twin.set_ylim(0, top)
        twin.grid(False)
        twin.spines["right"].set_visible(True)
        for axis in (ax.yaxis, twin.yaxis):
            axis.set_major_formatter(PercentFormatter(1.0, decimals=1))
        ax.set_ylabel("share of postings per bin")
        twin.set_ylabel("share of weight mass per bin", color=INK_2)
        ax.set_title(LABEL[m], loc="left")
        ax.legend(
            handles=[
                Patch(color=COLOR[m], alpha=0.45, label="postings"),
                Line2D([], [], color=INK, linewidth=1.2, label="weight mass"),
            ],
            loc="upper left",
        )
    axes[-1, 0].set_xlabel("posting weight (log; 200 log-spaced bins from min to max)")
    save(fig, out, "fig2_log_hist.png")


def fig_maxscore(results: Path, out: Path, models) -> None:
    tables = {}
    for m in models:
        rows = read_csv(results / m / "maxscore.csv")
        if rows is None:
            continue
        if not any(r["view"] == "query_weighted" for r in rows):
            warn(f"{m}: maxscore.csv has no query-weighted view (profiled without queries)")
            continue
        tables[m] = rows
    if not tables:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained", sharey=True)
    panels = (("max_over_p99", "max / p99"), ("max_over_median", "max / median"))
    for ax, (metric, title) in zip(axes, panels):
        drawn: list[float] = []
        for m, rows in tables.items():
            sel = [r for r in rows if r["view"] == "query_weighted" and r["metric"] == metric]
            drawn += column(sel, "value")
            ax.plot(
                column(sel, "value"),
                [p / 100 for p in column(sel, "percentile")],
                color=COLOR[m],
                label=LABEL[m],
            )
        ax.set_xscale("log")
        plain_log_ticks(ax, min(drawn), max(drawn))
        ax.set_title(f"Term upper-bound skew: {title}", loc="left")
        ax.set_xlabel(f"{title} of the term's list (log)")
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_ylabel("share of query-term occurrences at or below")
    # Above the panels, where it can never cover a curve.
    fig.legend(
        handles=[Line2D([], [], color=COLOR[m], label=LABEL[m]) for m in tables],
        loc="outside upper center",
        ncols=len(tables),
    )
    save(fig, out, "fig3_maxscore_skew.png")


def fig_ub(results: Path, out: Path, models) -> None:
    series = {}
    for m in models:
        info = read_json(results / m / "terms.json")
        if info is None:
            continue
        if not info["ub_tightness_csv"]:
            warn(f"{m}: terms profiled without --run, no UB tightness")
            continue
        rows = read_csv(results / m / info["ub_tightness_csv"])
        if not rows:
            continue
        ratios = sorted(column(rows, "s10_over_sum_ub"))
        if ratios:
            series[m] = ratios
        else:
            warn(f"{m}: no query has 10 results")
    if not series:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    for m, r in series.items():
        n = len(r)
        median = r[(n + 1) // 2 - 1]  # nearest rank, as in the profiler
        ax.step(
            [r[0]] + r,
            [i / n for i in range(n + 1)],
            where="post",
            color=COLOR[m],
            label=f"{LABEL[m]}  (median {median:.2f}, {n:,} queries)",
        )
        ax.plot([median], [0.5], "o", color=COLOR[m], markersize=8, markeredgecolor="white")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Upper-bound tightness: s10 / Σ UB per query", loc="left")
    ax.set_xlabel("10th-best score / sum of term upper bounds (higher = tighter bounds)")
    ax.set_ylabel("share of queries at or below")
    ax.legend(loc="upper left")
    save(fig, out, "fig4_ub_tightness.png")


def fig_strata(results: Path, out: Path, models) -> None:
    tables = {m: rows for m in models if (rows := read_csv(results / m / "df_strata.csv"))}
    if not tables:
        return
    fig, axes = plt.subplots(
        len(tables),
        1,
        figsize=(9.5, 2.5 * len(tables)),
        layout="constrained",
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    width = 0.36
    for ax, (m, rows) in zip(axes[:, 0], tables.items()):
        x = range(len(rows))
        post = [float(r["share_postings"]) for r in rows]
        occ = [float(r["share_query_occurrences"] or 0) for r in rows]
        if all(r["share_query_occurrences"] == "" for r in rows):
            warn(f"{m}: df_strata.csv has no query statistics")
        # The white edge leaves a small surface gap between the paired bars.
        ax.bar([i - width / 2 for i in x], post, width, color=COLOR[m], edgecolor="white")
        ax.bar(
            [i + width / 2 for i in x],
            occ,
            width,
            color=COLOR[m],
            alpha=0.4,
            edgecolor="white",
        )
        ax.set_title(LABEL[m], loc="left")
        ax.set_xticks(list(x), [r["stratum"] for r in rows])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
        ax.legend(
            handles=[
                Patch(color=COLOR[m], label="share of postings"),
                Patch(color=COLOR[m], alpha=0.4, label="share of query-term occurrences"),
            ],
            loc="upper left",
        )
    axes[-1, 0].set_xlabel("document-frequency stratum of the term")
    save(fig, out, "fig5_df_strata.png")


def fig_cases(results: Path, out: Path) -> None:
    study = read_json(results / "compare" / "case_studies.json")
    if study is None:
        return
    by_word = {c["word"]: c for c in study["terms"]}
    words = [w for w in study["params"]["hist_terms"] if w in by_word]
    if not words:
        warn("case_studies.json lists no histogram terms")
        return
    fig, axes = plt.subplots(
        len(words),
        len(MODELS),
        figsize=(12.5, 3.0 * len(words) + 0.5),
        layout="constrained",
        squeeze=False,
    )
    for row, word in zip(axes, words):
        for ax, m in zip(row, MODELS):
            case = by_word[word][m]
            ax.set_title(f"“{word}” · {LABEL[m]}", loc="left")
            name = case["histogram_csv"]
            rows = read_csv(results / "compare" / name) if name else None
            edges = None
            if rows:
                edges = [float(rows[0]["bin_lo"])] + column(rows, "bin_hi")
            if not edges or edges[0] >= edges[-1]:
                reason = case["reason"] or "no histogram"
                if not case["resolved"]:
                    print(f"[plot] note: {word!r} absent in {LABEL[m]}: {reason}")
                ax.text(0.5, 0.5, reason, transform=ax.transAxes, ha="center", color=INK_2)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                continue
            ax.stairs(
                column(rows, "lexical_count"), edges, fill=True, color=COLOR[m], alpha=0.45
            )
            ax.stairs(column(rows, "expansion_count"), edges, color=INK, linewidth=1.3)
            ax.set_xscale("log")
            plain_log_ticks(ax, edges[0], edges[-1])
            ax.set_ylim(bottom=0)
            exp = case["expansion"]
            note = f"df {case['df']:,}"
            if exp and exp["expansion_fraction"] is not None:
                note += f" · {exp['expansion_fraction']:.0%} expansion postings"
                note += f" · {exp['expansion_mass_share']:.0%} of mass"
            ax.set_xlabel(f"weight (log)\n{note}")
            ax.set_ylabel("postings per bin")
    fig.legend(
        handles=[
            Patch(color=INK_2, alpha=0.45, label="lexical postings (filled, model color)"),
            Line2D([], [], color=INK, linewidth=1.3, label="expansion postings (outline)"),
        ],
        loc="outside upper center",
        ncols=2,
    )
    save(fig, out, "fig6_case_studies.png")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=root / "results" / "phase1")
    ap.add_argument("--strict", action="store_true", help="fail on any missing input")
    args = ap.parse_args()
    results: Path = args.results
    if not results.is_dir():
        print(f"[plot] error: {results} does not exist", file=sys.stderr)
        return 1
    out = results / "figures"

    globals_ = {}
    for m in MODELS:
        info = read_json(results / m / "global.json")
        if info is not None:
            globals_[m] = info

    fig_floor(results, out, globals_)
    fig_log_hist(results, out, globals_)
    fig_maxscore(results, out, MODELS)
    fig_ub(results, out, MODELS)
    fig_strata(results, out, MODELS)
    fig_cases(results, out)

    if not SAVED:
        print("[plot] error: nothing could be plotted", file=sys.stderr)
        return 1
    if WARNINGS and args.strict:
        print(f"[plot] error: {len(WARNINGS)} warning(s) with --strict", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
