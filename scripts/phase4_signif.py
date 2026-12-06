#!/usr/bin/env python3
"""Pre-registered Phase 4 significance tests (spec §7) -> results/phase4/significance.tsv.

Usage: .venv/bin/python -I scripts/phase4_signif.py [deepimpact splade] [--allow-single]

Inputs: results/phase4/<m>/perquery/<set>.{rr10_ta,ndcg10_ta,noresult}.tsv.gz written by phase4_aggregate.py (tie-aware
per-query values, one column per artifact; rows = the judged topics). Nothing is read from run files. Each model's
completion manifest (`complete.json`: every table and matrix validated, one generation, the qrels hashes) is REQUIRED and
re-verified here; the generations used are recorded in significance.meta.json. `--allow-single` (plumbing check, one model:
the Holm families would NOT be the pre-registered 26 / 102) writes to significance.single-<model>.tsv, never to
significance.tsv.

Tests: paired two-sided sign-flip randomization on per-query tie-aware values, 10,000 permutations, seed 13 (a fresh
generator per test); effect size = mean difference with a paired percentile bootstrap 95% CI (10,000 resamples, seed 13);
Holm step-down within each family (both models pooled, as the spec counts 26 and 102 tests).

Families (counts are asserted when both models are present):
  primary    Dev tie-aware RR@10, per model: pq-a1 vs pq-a0c at rho in {50,30,20} (headline, 3), pq-a1 vs pq-a0 at every
             rho (5), pq-a1 vs pq-df at every rho (5)                                              = 13 x 2 = 26
  secondary  the same 26 contrasts on DL19 and DL20 nDCG@10 (52); pq-a0p5 and pq-am1 vs pq-a0 on Dev (20);
             pq-qw vs pq-a0, SPLADE, rho in {50,20} (2); pq vs pf on Dev (a0, a1 x 5 rho, 20); qp vs pf on Dev
             (a0, a1 x rho in {50,20}, 8)                                                          = 102
Roster validation: the perquery file's qids must equal the judged qids of the qrels (re-read here), every cell must be a
finite number (a topic without results is a 0 written by the aggregator, never a missing cell), and the no-result flag
matrix must exist, cover the same topics and artifacts, hold only 0/1, and every flagged topic must have a metric cell of
exactly 0.
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load('phase4_common')
PERMS = 10000
BOOT = 10000
SEED = 13
ALPHA = 0.05
CHUNK = 250  # part of the definition of the bootstrap stream (bounded draws are buffered per call)


def randomization_p(diffs, permutations=PERMS, seed=SEED, chunk=500):
    """Two-sided sign-flip p-value for mean(diffs) == 0: p = (1 + #{perm: |sum| >= |obs|}) / (1 + N). Zero
    differences never change a permuted sum and are dropped (returned count `n_nonzero`). Signs come from raw 64-bit
    words of numpy's PCG64 stream, so the result does not depend on `chunk`."""
    import numpy as np
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[d != 0.0]
    if nz.size == 0:
        return 1.0, 0
    obs = abs(float(nz.sum()))
    eps = 1e-12 * max(1.0, nz.size)
    rng = np.random.default_rng(seed)
    words = (nz.size + 63) // 64
    ge, done = 0, 0
    while done < permutations:
        c = min(chunk, permutations - done)
        w = rng.integers(0, 2 ** 64, size=(c, words), dtype=np.uint64)
        bits = np.unpackbits(w.view(np.uint8), axis=1, bitorder='little')[:, :nz.size]
        s = np.abs((1.0 - 2.0 * bits) @ nz)
        ge += int((s >= obs - eps).sum())
        done += c
    return (1 + ge) / (1 + permutations), int(nz.size)


def bootstrap_ci(diffs, resamples=BOOT, seed=SEED, level=0.95):
    """Paired percentile bootstrap CI of the mean difference (resample topics with replacement)."""
    import numpy as np
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    done = 0
    while done < resamples:
        c = min(CHUNK, resamples - done)
        idx = rng.integers(0, n, size=(c, n))
        means[done:done + c] = d[idx].mean(axis=1)
        done += c
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def holm(pvals):
    """Holm step-down adjusted p-values (monotone, capped at 1), in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def contrasts(models):
    """Pre-registered contrast list: dicts {family, model, set, metric, a, b, rho, label}."""
    out = []

    def add(family, model, set_, a, b, rho, label):
        out.append({'family': family, 'model': model, 'set': set_, 'metric': 'rr10_ta' if set_ == 'dev' else 'ndcg10_ta',
                    'a': C.artifact_id(*a.split('-', 1), rho), 'b': C.artifact_id(*b.split('-', 1), rho), 'rho': rho,
                    'label': label, 'a_arm': a, 'b_arm': b})

    for m in models:
        main = []
        for r in C.COST_RHOS:
            main.append(('pq-a1', 'pq-a0c', r, 'matched expected cost (headline)'))
        for r in C.RHOS:
            main.append(('pq-a1', 'pq-a0', r, 'matched postings'))
        for r in C.RHOS:
            main.append(('pq-a1', 'pq-df', r, 'query log vs df proxy'))
        for a, b, r, label in main:
            add('primary', m, 'dev', a, b, r, label)
            for s in ('dl19', 'dl20'):
                add('secondary', m, s, a, b, r, label + ' (DL)')
        for arm in ('pq-a0p5', 'pq-am1'):
            for r in C.RHOS:
                add('secondary', m, 'dev', arm, 'pq-a0', r, f'{arm.split("-")[1]} vs a0')
        if m == 'splade':
            for r in (50, 20):
                add('secondary', m, 'dev', 'pq-qw', 'pq-a0', r, 'qw vs a0')
        for arm in ('a0', 'a1'):
            for r in C.RHOS:
                add('secondary', m, 'dev', f'pq-{arm}', f'pf-{arm}', r, f'refit effect ({arm})')
            for r in (50, 20):
                add('secondary', m, 'dev', f'qp-{arm}', f'pf-{arm}', r, f'order effect ({arm})')
    return out


def read_noresult_flags(path, judged_qids):
    """{artifact: {qid: 0|1}}; the same roster as the metric matrix, only 0/1 cells."""
    rows = C.read_tsv(path)
    qids = [r['qid'] for r in rows]
    if len(set(qids)) != len(qids) or set(qids) != set(judged_qids) or len(qids) != len(judged_qids):
        raise ValueError(f'{path}: roster differs from the judged topics')
    out = {}
    for c in [c for c in rows[0] if c != 'qid']:
        col = {}
        for r in rows:
            if r[c] not in ('0', '1'):
                raise ValueError(f'{path}: no-result flag {r[c]!r} for {c}/{r["qid"]} is not 0/1')
            col[r['qid']] = int(r[c])
        out[c] = col
    return out


def check_noresult_matrix(flags, mat, judged_qids, label):
    """Same artifacts as the metric matrix; every flagged topic scores exactly 0."""
    if set(flags) != set(mat):
        raise ValueError(f'{label}: no-result matrix artifacts differ from the metric matrix')
    pos = {q: i for i, q in enumerate(judged_qids)}      # O(1) lookups (a list .index per cell is quadratic)
    for a, col in flags.items():
        for q, f in col.items():
            if f == 1 and mat[a][pos[q]] != 0.0:
                raise ValueError(f'{label}: {a}/{q} has no results but a nonzero metric cell {mat[a][pos[q]]}')


def read_perquery_matrix(path, judged_qids):
    """{artifact: [values in judged order]}; validates the roster and that every cell is finite."""
    rows = C.read_tsv(path)
    qids = [r['qid'] for r in rows]
    if len(set(qids)) != len(qids):
        raise ValueError(f'{path}: duplicate qids')
    if set(qids) != set(judged_qids) or len(qids) != len(judged_qids):
        raise ValueError(f'{path}: qids differ from the judged topics ({len(qids)} vs {len(judged_qids)})')
    cols = [c for c in rows[0] if c != 'qid']
    out = {}
    for c in cols:
        by = {}
        for r in rows:
            v = r[c]
            if v == '':
                raise ValueError(f'{path}: empty cell for {c}/{r["qid"]} (no-result topics must be written as 0)')
            x = float(v)
            if not math.isfinite(x):
                raise ValueError(f'{path}: non-finite value for {c}/{r["qid"]}')
            by[r['qid']] = x
        out[c] = [by[q] for q in judged_qids]
    return out


def run_tests(models, res_root=None, qrels=None, root=None, permutations=PERMS, boot=BOOT, allow_single=False,
              require_complete=True):
    base = Path(root) if root else C.ROOT
    res_root = res_root or C.results_root()
    qrels = qrels or {s: base / p for s, p in C.QRELS.items()}
    generations = {}
    if require_complete:
        for m in models:
            generations[m] = C.check_complete(m, res_root, root)['generation']
    tests = contrasts(models)
    judged = {s: list(C.qrels_judged(qrels[s])) for s in C.SETS}
    mats = {}
    for m in models:
        for s, metric in (('dev', 'rr10_ta'), ('dl19', 'ndcg10_ta'), ('dl20', 'ndcg10_ta')):
            mats[(m, s)] = read_perquery_matrix(Path(res_root) / m / 'perquery' / f'{s}.{metric}.tsv.gz', judged[s])
            nr = Path(res_root) / m / 'perquery' / f'{s}.noresult.tsv.gz'
            if not nr.is_file():
                raise FileNotFoundError(f'{nr}: the no-result flag matrix is required')
            check_noresult_matrix(read_noresult_flags(nr, judged[s]), mats[(m, s)], judged[s], f'{m}/{s}')
    rows = []
    for t in tests:
        mat = mats[(t['model'], t['set'])]
        for k in ('a', 'b'):
            if t[k] not in mat:
                raise KeyError(f'{t["model"]}/{t["set"]}: artifact {t[k]} missing from the perquery matrix')
        x, y = mat[t['a']], mat[t['b']]
        diffs = [p - q for p, q in zip(x, y)]
        p, nz = randomization_p(diffs, permutations)
        lo, hi = bootstrap_ci(diffs, boot)
        n = len(diffs)
        rows.append({**t, 'n': n, 'n_nonzero': nz, 'mean_a': sum(x) / n, 'mean_b': sum(y) / n, 'mean_diff': sum(diffs) / n,
                     'ci_lo': lo, 'ci_hi': hi, 'p_raw': p, 'permutations': permutations, 'bootstrap': boot, 'seed': SEED,
                     'note': 'low power (DL n<60)' if t['set'] != 'dev' else ''})
    counts = {f: sum(1 for r in rows if r['family'] == f) for f in ('primary', 'secondary')}
    if set(models) == set(C.MODELS) and counts != {'primary': 26, 'secondary': 102}:
        raise ValueError(f'family sizes {counts} differ from the pre-registered 26 / 102')
    if len(models) < len(C.MODELS) and not allow_single:
        raise ValueError('Holm families pool both models: pass both (or --allow-single for a plumbing check)')
    for fam in ('primary', 'secondary'):
        idx = [i for i, r in enumerate(rows) if r['family'] == fam]
        adj = holm([rows[i]['p_raw'] for i in idx])
        for i, a in zip(idx, adj):
            rows[i]['p_holm'] = a
            rows[i]['reject_holm_05'] = int(a < ALPHA)
    run_tests.generations = generations
    return rows


FIELDS = ['family', 'model', 'set', 'metric', 'label', 'a_arm', 'b_arm', 'rho', 'a', 'b', 'n', 'n_nonzero', 'mean_a', 'mean_b',
          'mean_diff', 'ci_lo', 'ci_hi', 'p_raw', 'p_holm', 'reject_holm_05', 'permutations', 'bootstrap', 'seed', 'note']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models', nargs='*', choices=C.MODELS)
    ap.add_argument('--allow-single', action='store_true')
    a = ap.parse_args()
    models = a.models or list(C.MODELS)
    rows = run_tests(models, allow_single=a.allow_single)
    single = len(models) < len(C.MODELS)
    name = f'significance.single-{"-".join(models)}.tsv' if single else 'significance.tsv'
    out = C.results_root() / name
    C.write_tsv(out, FIELDS, [{k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    C.atomic_write_json(out.with_suffix('.meta.json'), {'models': models, 'generations': run_tests.generations, 'tests': len(rows),
                                                         'pooled_holm_families': not single, 'seed': SEED, 'permutations': PERMS, 'bootstrap': BOOT})
    print(f'wrote {out}: {len(rows)} tests ({sum(r["family"] == "primary" for r in rows)} primary)')


if __name__ == '__main__':
    main()
