#!/usr/bin/env python3
"""Static-pruning figures from results/phase4/<m>/*.tsv -> results/phase4/figures/*.png (one panel per model).

Usage: .venv/bin/python -I scripts/plot_phase4.py [deepimpact splade] [--partial]

Figures (descriptive Pareto views):
  pareto-cost.png        Dev tie-aware RR@10 vs mean Dev Σ|I_t| over the FULL Dev roster (from each artifact's df table)
  pareto-bytes.png       Dev tie-aware RR@10 vs index bytes (bytes, not postings, are the size axis)
  pareto-latency-k10.png / pareto-latency-k1000.png   Dev RR@10 vs ms/query of VALID sessions (single thread)
  retention-df.png       retained share by original-df stratum at rho = 50 and 20
  retention-pid.png      retained share by passage-id decile at rho = 50
  ub-shift.png           mean change of the per-term upper bound (weighted by Train-pt query-term counts; emptied lists count
                         as 0) vs the ACTUAL retained percentage
Conventions: the unpruned index U is a standalone point (never an end of a curve) and comes first in every legend; the
segments between the measured points of one arm are LINEAR INTERPOLATION (stated on every figure), never a measurement; the
cost-matched a0c arm is drawn at its actual retained percentage, not at its nominal rho. Colors: Okabe-Ito (colorblind-safe);
arms also differ by marker and are labeled, so identity never rests on color alone.
Inputs come from a COMPLETE aggregate generation (complete.json is verified: every table hash and the qrels). `--partial`
reads results/phase4/<m>/partial/ and writes results/phase4/figures-partial/. RESULTS_ROOT is respected.
"""
import argparse
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load('phase4_common')
NAMES = {'deepimpact': 'DeepImpact', 'splade': 'SPLADE-v3'}
# arm key -> (label, color, marker); Okabe-Ito order is fixed per arm, never cycled
STYLE = {
    'pq-a0': ('a0 (size: lowest impact first)', '#0072B2', 'o'),
    'pq-a1': ('a1 (cost-aware w/p)', '#D55E00', 's'),
    'pq-a0c': ('a0c (a0 at a1\'s cost)', '#009E73', 'D'),
    'pq-df': ('df proxy (w/df)', '#CC79A7', '^'),
    'pq-am1': ('am1 (w·p)', '#E69F00', 'v'),
    'pq-a0p5': ('a0p5 (w/√p)', '#56B4E9', 'P'),
    'pq-qw': ('qw (w·q̄)', '#555555', 'X'),
    'pf-a0': ('pf-a0 (frozen codebook)', '#0072B2', '1'),
    'pf-a1': ('pf-a1 (frozen codebook)', '#D55E00', '2'),
    'qp-a0': ('qp-a0 (prune after quantizing)', '#0072B2', '4'),
    'qp-a1': ('qp-a1 (prune after quantizing)', '#D55E00', '3'),
}
MAIN = ('pq-a0', 'pq-a1', 'pq-a0c', 'pq-df', 'pq-am1', 'pq-a0p5', 'pq-qw')
INK, GRID = '#222222', '#e4e4e4'
INTERP = 'segments: linear interpolation between measured points'
STATE = {'partial': False}


def res_root():
    return C.results_root()


def model_dir(model):
    return res_root() / model / ('partial' if STATE['partial'] else '')


def rd(model, name):
    return C.read_tsv(model_dir(model) / f'{name}.tsv')


def fnum(x):
    return float(x) if x not in ('', None) else None


def setup(plt, n):
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 4.8), squeeze=False, facecolor='white')
    return fig, axes[0]


def style_ax(ax, title, xl, yl):
    ax.set_facecolor('white')
    ax.set_title(title, color=INK, fontsize=11)
    ax.set_xlabel(xl, color=INK)
    ax.set_ylabel(yl, color=INK)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)


def retained_pct(prune):
    """artifact -> the ACTUAL retained percentage of the original postings (a0c is cost-matched, not posting-matched)."""
    return {r['artifact']: 100.0 * float(r['retained']) / float(r['total_postings']) for r in prune if r['arm'] != 'U'}


def points(model, tables, arm, xfun, pct):
    """[(actual retained %, x, y)] of one arm, highest retention first, with Dev tie-aware RR@10 as y. The unpruned base is
    NOT part of any arm."""
    q = {r['artifact']: r for r in tables['quality'] if r['set'] == 'dev'}
    out = []
    for r in C.plan(model):
        if f'{r["pipeline"]}-{r["arm"]}' != arm or r['id'] not in q or r['id'] not in pct:
            continue
        x = xfun(r['id'])
        if x is not None:
            out.append((pct[r['id']], x, float(q[r['id']]['rr10_ta'])))
    return sorted(out, reverse=True)


def legend(ax, plt, handles_first):
    h, l = ax.get_legend_handles_labels()
    pairs = list(zip(h, l))
    first = [p for p in pairs if p[1] in handles_first]
    rest = [p for p in pairs if p[1] not in handles_first]
    ax.legend([p[0] for p in first + rest], [p[1] for p in first + rest], fontsize=7, frameon=False, title=INTERP, title_fontsize=6)


def pareto(plt, models, out, xlabel, xfun_for, arms=MAIN):
    fig, axes = setup(plt, len(models))
    for ax, model in zip(axes, models):
        t = {n: rd(model, n) for n in ('quality', 'cost', 'space', 'prune')}
        xfun = xfun_for(model, t)
        pct = retained_pct(t['prune'])
        base_y = next(float(r['rr10_ta']) for r in t['quality'] if r['artifact'] == C.BASE_ID and r['set'] == 'dev')
        bx = xfun(C.BASE_ID)
        if bx is not None:
            ax.plot([bx], [base_y], marker='*', color='black', markersize=11, linestyle='none', label='unpruned (U)')
        for arm in arms:
            pts = points(model, t, arm, xfun, pct)
            if not pts:
                continue
            label, color, marker = STYLE[arm]
            ax.plot([p[1] for p in pts], [p[2] for p in pts], color=color, marker=marker, markersize=6, linewidth=1.4, label=label,
                    markeredgecolor='white', markeredgewidth=0.6)
            ax.annotate(f'{pts[-1][0]:.0f}%', (pts[-1][1], pts[-1][2]), textcoords='offset points', xytext=(4, -9), fontsize=7, color=INK)
        style_ax(ax, NAMES[model], xlabel, 'Dev RR@10 (tie-aware)')
        legend(ax, plt, ('unpruned (U)',))
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def cost_x(model, t):
    cm = {r['artifact']: fnum(r.get('dev_mean_full')) for r in t['cost']}
    return lambda a: cm.get(a)


def bytes_x(model, t):
    sm = {r['artifact']: fnum(r['total']) for r in t['space']}
    return lambda a: sm[a] / 2 ** 20 if a in sm else None


def latency_pareto(plt, models, k, out):
    fig, axes = setup(plt, len(models))
    for ax, model in zip(axes, models):
        lat = [r for r in rd(model, 'latency') if r['valid'] == '1' and int(r['k']) == k]
        quality = {r['artifact']: float(r['rr10_ta']) for r in rd(model, 'quality') if r['set'] == 'dev'}
        by = {}
        for r in lat:
            by.setdefault(r['arm'], []).append((int(r['rho']), float(r['mean_ms']), quality.get(r['artifact'])))
        if 'U' in by:
            pts = [p for p in by['U'] if p[2] is not None]
            ax.plot([p[1] for p in pts], [p[2] for p in pts], marker='*', color='black', markersize=11, linestyle='none', label='unpruned (U)')
        for arm in [a for a in MAIN if a in by]:
            pts = sorted((p for p in by[arm] if p[2] is not None), reverse=True)
            label, color, marker = STYLE[arm]
            ax.plot([p[1] for p in pts], [p[2] for p in pts], color=color, marker=marker, markersize=6, linewidth=1.4, label=label,
                    markeredgecolor='white', markeredgewidth=0.6)
        style_ax(ax, f'{NAMES[model]}, k={k}', 'ms/query (single thread, VALID sessions; U varies slightly per session)', 'Dev RR@10 (tie-aware)')
        legend(ax, plt, ('unpruned (U)',))
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def retention_df(plt, models, out):
    import numpy as np
    labels = ['df < 1K', '1K–100K', '100K–1M', '≥ 1M']
    fig, axes = plt.subplots(2, len(models), figsize=(6.2 * len(models), 7.4), squeeze=False, facecolor='white')
    for j, model in enumerate(models):
        prune = {r['artifact']: r for r in rd(model, 'prune')}
        for i, rho in enumerate((50, 20)):
            ax = axes[i][j]
            arms = [a for a in MAIN if C.artifact_id(*a.split('-', 1), rho) in prune]
            w = 0.8 / max(1, len(arms))
            for n, arm in enumerate(arms):
                r = prune[C.artifact_id(*arm.split('-', 1), rho)]
                vals = [fnum(r.get(f'df_stratum{s}_share')) or 0 for s in range(4)]
                lab = STYLE[arm][0] + (f' [actual {100 * float(r["retained"]) / float(r["total_postings"]):.1f}%]' if arm == 'pq-a0c' else '')
                ax.bar(np.arange(4) + n * w, vals, w * 0.9, color=STYLE[arm][1], label=lab, edgecolor='white', linewidth=0.8, hatch='' if n % 2 == 0 else '//')
            ax.set_xticks(np.arange(4) + 0.4 - w / 2, labels)
            style_ax(ax, f'{NAMES[model]}, nominal rho = {rho}%', 'original list length', 'share of postings retained')
            ax.axhline(rho / 100, color='black', linewidth=0.8, linestyle=':')
            if i == 0:
                ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def retention_pid(plt, models, out):
    fig, axes = setup(plt, len(models))
    for ax, model in zip(axes, models):
        prune = {r['artifact']: r for r in rd(model, 'prune')}
        for arm in MAIN:
            r = prune.get(C.artifact_id(*arm.split('-', 1), 50))
            if not r:
                continue
            ys = [fnum(r.get(f'pid_decile{d}_retention')) for d in range(10)]
            lab = STYLE[arm][0] + (f' [actual {100 * float(r["retained"]) / float(r["total_postings"]):.1f}%]' if arm == 'pq-a0c' else '')
            ax.plot(range(1, 11), ys, color=STYLE[arm][1], marker=STYLE[arm][2], markersize=5, linewidth=1.3, label=lab)
        ax.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
        style_ax(ax, f'{NAMES[model]}, nominal rho = 50%', 'passage-id decile', 'share of postings retained')
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


UB_COL = 'ub_ratio_weighted_by_train_pt_nt_all_terms_emptied_as_0'


def ub_shift(plt, models, out):
    fig, axes = setup(plt, len(models))
    for ax, model in zip(axes, models):
        diag = {r['artifact']: r for r in rd(model, 'diag')}
        pct = retained_pct(rd(model, 'prune'))
        ax.plot([100], [1.0], marker='*', color='black', markersize=11, linestyle='none', label='unpruned (U)')
        for arm in MAIN:
            pts = []
            for r in C.plan(model):
                if f'{r["pipeline"]}-{r["arm"]}' == arm and r['id'] in diag and diag[r['id']].get(UB_COL) and r['id'] in pct:
                    pts.append((pct[r['id']], float(diag[r['id']][UB_COL])))   # ACTUAL retained % (a0c is cost-matched)
            pts.sort(reverse=True)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=STYLE[arm][1], marker=STYLE[arm][2], markersize=5, linewidth=1.3, label=STYLE[arm][0])
        ax.axhline(1.0, color='black', linewidth=0.8, linestyle=':')
        ax.invert_xaxis()
        style_ax(ax, NAMES[model], 'retained postings (%, actual)', 'mean ub_after / ub_before (Train-pt weighted; emptied lists = 0)')
        legend(ax, plt, ('unpruned (U)',))
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models', nargs='*', choices=C.MODELS)
    ap.add_argument('--partial', action='store_true')
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args()
    if a.self_test:
        assert STYLE['pq-a1'][1] != STYLE['pq-a0'][1]
        print('self-test passed')
        return
    models = a.models or list(C.MODELS)
    STATE['partial'] = a.partial
    if not a.partial:
        for m in models:
            C.check_complete(m)          # a complete, unchanged aggregate generation (tables, qrels) or nothing
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for m in models:
        for name in ('prune', 'space', 'quality', 'cost', 'latency', 'diag'):
            rows = rd(m, name)
            if not a.partial and any(r.get('partial') == '1' for r in rows):
                raise ValueError(f'{m}/{name}: partial tables cannot be plotted as final')
    out = res_root() / ('figures-partial' if a.partial else 'figures')
    out.mkdir(parents=True, exist_ok=True)
    pareto(plt, models, out / 'pareto-cost.png', 'mean Σ|I_t| per Dev query (full roster)', cost_x)
    pareto(plt, models, out / 'pareto-bytes.png', 'index size (MiB, bytes not postings)', bytes_x)
    for k in (10, 1000):
        latency_pareto(plt, models, k, out / f'pareto-latency-k{k}.png')
    retention_df(plt, models, out / 'retention-df.png')
    retention_pid(plt, models, out / 'retention-pid.png')
    ub_shift(plt, models, out / 'ub-shift.png')
    print(f'wrote figures to {out}')


if __name__ == '__main__':
    main()
