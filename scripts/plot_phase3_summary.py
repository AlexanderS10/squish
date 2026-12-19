#!/usr/bin/env python3
"""Compressed-index summary tables and figures from VALID anchored bench sessions only.

Writes, per model, results/phase3/<model>/abba.tsv (one row per complete ABBA block)
and results/phase3/<model>/bench.tsv (plain MaxScore timings), plus two figures:
results/phase3/figures/summary-clip-speedup.png and summary-maxscore-latency.png.

Speedup = mean(unclipped arms) / mean(clipped arms), each arm = mean of its pass means.
Setting A blocks put the clipped index in the B arms; Setting B blocks in the A arms.
Median columns are the mean over arms of the mean of per-pass medians (not a pooled median).
RSS columns are the max serving peak RSS over the two arms of each side.
Primed Setting A blocks compare unprimed unclipped `df` against primed clipped `df`; for them
`speedup_vs_unprimed_block` also divides by the unclipped arms of the same session's unprimed
block (the selected order), so the primed recipe is compared with the best plain configuration.
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ART = Path("artifacts/phase3")
OUT = Path("results/phase3")
MODELS = ["bm25", "deepimpact", "splade"]
SERIES = {"10": "#257de0", "1000": "#f47230"}  # validated categorical slots 1-2 (light)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
NAMES = {"deepimpact": "DeepImpact", "splade": "SPLADE-v3", "bm25": "BM25"}
NICE = [0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 150, 200]
K_OFFSET = {"10": 0.14, "1000": -0.14}  # keep k=10 / k=1000 markers from hiding each other


def log_ticks(ax, lo, hi):
    ticks = [t for t in NICE if lo / 1.05 <= t <= hi * 1.05]
    if len(ticks) < 3:
        raise ValueError(f"too few ticks for range {lo:g}..{hi:g}; extend NICE")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(lo / 1.12, hi * 1.12)

ARM = re.compile(r"^(?P<cfg>.+?)\.(?P<order>ub|df|ubdf)\.k(?P<k>\d+)\.(?P<session>[^.]+-\d{8}T\d{6}-\d+)\.(?P<block>clip[AB]-.+)-(?P<arm>[ab][12])\.json$")
E2 = re.compile(r"^(?P<cfg>.+)\.(?P<order>ub|df|ubdf)\.k(?P<k>\d+)\.(?P<session>bench-k\d+-\d{8}T\d{6}-\d+)\.e2\.json$")


def mean_of_passes(report):
    return sum(p["mean_ms"] for p in report["passes"]) / len(report["passes"])


def median_of_passes(report):
    return sum(p["median_ms"] for p in report["passes"]) / len(report["passes"])


def valid_sessions(bench):
    return {p.stem for p in bench.glob("*.VALID")}


def abba_rows(model):
    bench = ART / model / "bench"
    valid = valid_sessions(bench)
    blocks = {}
    for path in sorted(bench.glob("*.json")):
        m = ARM.match(path.name)
        if not m or m["session"] not in valid:
            continue
        blocks.setdefault((m["session"], m["block"]), {})[m["arm"]] = (m, json.loads(path.read_text()))
    seen = {}
    for session, block in blocks:
        if block in seen:
            raise ValueError(f"{model}: ABBA block {block} appears in two VALID sessions: {seen[block]}, {session}")
        seen[block] = session
    rows = []
    for (session, block), arms in sorted(blocks.items(), key=lambda kv: kv[0][1]):
        if set(arms) != {"a1", "a2", "b1", "b2"}:
            raise ValueError(f"{model}: incomplete ABBA block {session}/{block}: {sorted(arms)}")
        setting = block[4]  # clipA-... / clipB-...
        a = [mean_of_passes(arms[x][1]) for x in ("a1", "a2")]
        b = [mean_of_passes(arms[x][1]) for x in ("b1", "b2")]
        unclipped, clipped = (a, b) if setting == "A" else (b, a)
        ua, ca = ("a1", "b1") if setting == "A" else ("b1", "a1")
        u_rep, c_rep = arms[ua][1], arms[ca][1]
        for x in (ua, ua[0] + "2"):
            if arms[x][1].get("hi"):
                raise ValueError(f"{model}: unclipped arm {x} has a .hi sidecar in {session}/{block}")
        for x in (ca, ca[0] + "2"):
            if not arms[x][1].get("hi"):
                raise ValueError(f"{model}: clipped arm {x} lacks a .hi sidecar in {session}/{block}")
        for side in (("a1", "a2"), ("b1", "b2")):
            m1, m2 = arms[side[0]][0], arms[side[1]][0]
            r1, r2 = arms[side[0]][1], arms[side[1]][1]
            if (m1["cfg"], m1["order"], r1.get("prime"), r1.get("hi")) != (m2["cfg"], m2["order"], r2.get("prime"), r2.get("hi")):
                raise ValueError(f"{model}: arms {side} differ in config in {session}/{block}")
        if len({arms[x][0]["k"] for x in arms}) != 1 or len({arms[x][1]["num_queries"] for x in arms}) != 1:
            raise ValueError(f"{model}: arms differ in k or query count in {session}/{block}")
        rows.append({
            "model": model, "session": session, "block": block, "setting": setting,
            "k": arms["a1"][0]["k"], "unclipped": f"{arms[ua][0]['cfg']}.{arms[ua][0]['order']}" + (".primed" if u_rep.get("prime") else ""),
            "clipped": f"{arms[ca][0]['cfg']}.{arms[ca][0]['order']}" + (".primed" if c_rep.get("prime") else "") + (f" +{Path(c_rep['hi']).name}" if c_rep.get("hi") else ""),
            "queries": u_rep["num_queries"],
            "unclipped_mean_ms": sum(unclipped) / 2, "clipped_mean_ms": sum(clipped) / 2,
            "unclipped_median_ms": sum(median_of_passes(arms[x][1]) for x in (ua, ua[0] + "2")) / 2,
            "clipped_median_ms": sum(median_of_passes(arms[x][1]) for x in (ca, ca[0] + "2")) / 2,
            "speedup": (sum(unclipped) / 2) / (sum(clipped) / 2),
            "unclipped_rss_mib": max(arms[x][1]["serving_peak_rss_bytes"] for x in (ua, ua[0] + "2")) / 2**20,
            "clipped_rss_mib": max(arms[x][1]["serving_peak_rss_bytes"] for x in (ca, ca[0] + "2")) / 2**20,
            "speedup_vs_unprimed_block": "",
        })
    by_block = {(r["session"], r["block"]): r for r in rows}
    for r in rows:
        if r["block"].startswith("clipA-primed-"):
            partner = by_block.get((r["session"], r["block"].replace("clipA-primed-", "clipA-unprimed-", 1)))
            if partner is None:
                raise ValueError(f"{model}: primed block {r['block']} has no unprimed partner in {r['session']}")
            r["speedup_vs_unprimed_block"] = partner["unclipped_mean_ms"] / r["clipped_mean_ms"]
    return rows


def bench_rows(model):
    bench = ART / model / "bench"
    valid = valid_sessions(bench)
    rows = []
    for path in sorted(bench.glob("*.e2.json")):
        m = E2.match(path.name)
        if not m or m["session"] not in valid:
            continue
        rep = json.loads(path.read_text())
        if any((r["config"], r["order"], r["k"]) == (m["cfg"], m["order"], m["k"]) for r in rows):
            raise ValueError(f"{model}: {m['cfg']} {m['order']} k={m['k']} timed in two VALID bench sessions")
        rows.append({"model": model, "session": m["session"], "config": m["cfg"], "order": m["order"], "k": m["k"],
                     "queries": rep["num_queries"], "mean_ms": mean_of_passes(rep), "median_ms": median_of_passes(rep),
                     "pass_mean_spread_rel": rep["pass_mean_spread_rel"], "serving_rss_mib": rep["serving_peak_rss_bytes"] / 2**20})
    return rows


def write(path, rows):
    if not rows:
        path.unlink(missing_ok=True)  # never leave a stale summary behind
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


def label(row):
    b = row["block"]
    order = row["unclipped"].removesuffix(".primed").rsplit(".", 1)[-1]
    if b.startswith("clipA-unprimed-"):
        return "A  " + b.removeprefix("clipA-unprimed-").rsplit("-k", 1)[0] + f"  ({order})"
    if b.startswith("clipA-primed-"):
        return "A  " + b.removeprefix("clipA-primed-").rsplit("-k", 1)[0] + f"  ({order}; clipped arm primed)*"
    if b.startswith("clipB-") and "-vs-" in b:
        cfg, vs = b.removeprefix("clipB-").rsplit("-k", 1)[0].split("-vs-")
        return f"B  {cfg}+exc  vs plain {vs}  ({order})"
    raise ValueError(f"unknown ABBA block name {b}")


def legend_items(axes):
    seen = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    return list(seen.values()), list(seen.keys())


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def speedup_figure(abba):
    models = [m for m in MODELS if any(r["model"] == m for r in abba)]
    if not models:
        return
    heights = [len({label(r) for r in abba if r["model"] == m}) for m in models]
    fig, axes = plt.subplots(len(models), 1, figsize=(8.5, 0.32 * sum(heights) + 1.6 * len(models)),
                             gridspec_kw={"height_ratios": heights}, sharex=True)
    axes = [axes] if len(models) == 1 else axes
    for ax, model in zip(axes, models):
        rows = [r for r in abba if r["model"] == model]
        labels = sorted({label(r) for r in rows}, key=lambda s: (s[0], s))
        y = {lab: i for i, lab in enumerate(reversed(labels))}
        ax.axvline(1.0, color=TEXT2, linewidth=1)
        for k, color in SERIES.items():
            pts = [(r["speedup"], y[label(r)] + K_OFFSET[k]) for r in rows if r["k"] == k]
            if pts:
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=42, color=color, edgecolor="white",
                           linewidth=1.5, zorder=3, label=f"k = {k}")
            alt = [(r["speedup_vs_unprimed_block"], y[label(r)] + K_OFFSET[k]) for r in rows
                   if r["k"] == k and r["speedup_vs_unprimed_block"] != ""]
            if alt:
                ax.scatter([p[0] for p in alt], [p[1] for p in alt], s=42, facecolor="white", edgecolor=color,
                           linewidth=1.5, zorder=3, label=f"k = {k}, primed vs unclipped selected order")
        ax.set_yticks(list(y.values()), list(y.keys()), fontsize=8, color=TEXT)
        ax.set_title(f"{NAMES[model]}  ({rows[0]['queries']:,} Dev q)", loc="left", fontsize=10, color=TEXT)
        ax.set_xscale("log")
        style(ax)
    axes[-1].set_xlabel("speedup vs unclipped / plain index (×, log scale; >1 = faster)", color=TEXT2, fontsize=9)
    vals = [r["speedup"] for r in abba] + [r["speedup_vs_unprimed_block"] for r in abba if r["speedup_vs_unprimed_block"] != ""]
    for ax in axes:
        log_ticks(ax, min(min(vals), 0.9), max(vals))
    handles, labels = legend_items(axes)
    fig.suptitle("Postings clipping: single-thread MaxScore speedup (VALID ABBA blocks)", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    fig.text(0.01, 0.004, "Each ratio = unclipped / clipped mean latency within one ABBA block (same anchored session).\n"
             "A = quantize-then-clip (identical scores); B = clip-then-quantize index vs a plain index of the given width.\n"
             "* Primed A rows: filled = vs unprimed unclipped df in the same block (includes priming);\n"
             "  hollow = vs the unclipped arms of the same session's unprimed block (selected order).",
             fontsize=7, color=TEXT2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=2, fontsize=7, frameon=False)
    fig.savefig(OUT / "figures" / "summary-clip-speedup.png", dpi=180)
    plt.close(fig)


def latency_figure(bench):
    models = [m for m in ("deepimpact", "splade", "bm25") if any(r["model"] == m for r in bench)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.4))
    axes = [axes] if len(models) == 1 else axes
    for ax, model in zip(axes, models):
        order = (Path(OUT / model / "order.txt").read_text().strip() if (OUT / model / "order.txt").exists() else "ubdf")
        rows = [r for r in bench if r["model"] == model and r["order"] == order and r["config"].endswith(".B128.fx")]
        if not rows:
            raise ValueError(f"{model}: no VALID bench rows for selected order {order}")
        configs = sorted({r["config"] for r in rows}, key=lambda c: (c.split("-b")[0], c))
        y = {c: i for i, c in enumerate(reversed(configs))}
        for k, color in SERIES.items():
            pts = [(r["mean_ms"], y[r["config"]] + K_OFFSET[k]) for r in rows if r["k"] == k]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=42, color=color, edgecolor="white", linewidth=1.5,
                       zorder=3, label=f"k = {k}")
        ax.set_yticks(list(y.values()), [c.removesuffix(".B128.fx") for c in y], fontsize=8, color=TEXT)
        ax.set_xscale("log")
        log_ticks(ax, min(r["mean_ms"] for r in rows), max(r["mean_ms"] for r in rows))
        n = rows[0]["queries"]
        ax.set_title(f"{NAMES[model]}  (order {order}, {n:,} Dev q)", loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("mean ms / query (log)", color=TEXT2, fontsize=9)
        style(ax)
    handles, labels = legend_items(axes)
    fig.suptitle("Plain MaxScore latency by codebook (fixed-width 128-blocks, VALID sessions)", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    fig.text(0.01, 0.005, "k = 10 and k = 1000 come from separate anchored sessions; SPLADE uses a 1,000-query Dev subset, "
             "so absolute latencies are not comparable across models.", fontsize=7, color=TEXT2, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=8, frameon=False)
    fig.savefig(OUT / "figures" / "summary-maxscore-latency.png", dpi=180)
    plt.close(fig)


def main():
    abba, bench = [], []
    for model in MODELS:
        if not (ART / model / "bench").is_dir():
            continue
        a, b = abba_rows(model), bench_rows(model)
        write(OUT / model / "abba.tsv", a)
        write(OUT / model / "bench.tsv", b)
        abba += a
        bench += b
        print(f"{model}: {len(a)} ABBA blocks, {len(b)} bench rows")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    speedup_figure(abba)
    latency_figure(bench)
    print("wrote summary figures", file=sys.stderr)


if __name__ == "__main__":
    main()
