"""Static-pruning result tables: regenerate the markdown tables of results/phase4.md (R1–R12) from the tracked TSVs.

Usage (from the repository root):
    .venv/bin/python -I scripts/phase4_report_tables.py > /tmp/phase4_tables.md

Reads results/phase4/{deepimpact,splade}/*.tsv and results/phase4/significance.tsv; writes only to stdout.
Each table is printed under a '### R<n> table: ...' heading; results/phase4.md embeds the table bodies.
"""
import csv
import sys

R = 'results/phase4/'
M = {'deepimpact': 'DeepImpact', 'splade': 'SPLADE-v3'}
RHOS = ['75', '50', '30', '20', '10']


def rd(p):
    return list(csv.DictReader((l for l in open(R + p) if not l.startswith('#')), delimiter='\t'))


def fl(x):
    return float(x) if x not in ('', None) else None


def f(x, n=4):
    v = fl(x)
    return '–' if v is None else '%.*f' % (n, v)


out = []
P = out.append

# ---------- R1 exactness
P('### R1 table: exactness')
P('| Model | MaxScore reports | Query checks | Mismatching queries |')
P('|---|---:|---:|---:|')
for m in M:
    e = rd(m + '/equiv.tsv')
    e4 = [r for r in e if r['source'] == 'phase4']
    P('| %s | %d | %s | **%d** |' % (M[m], len(e4), format(sum(int(r['checked']) for r in e4), ','),
                                    sum(int(r['mismatches']) for r in e4)))
P('')

# ---------- R2 quality per arm x rho
for st, met, lab in [('dev', 'rr10_ta', 'Dev tie-aware RR@10'), ('dl19', 'ndcg10_ta', 'DL19 tie-aware nDCG@10'),
                     ('dl20', 'ndcg10_ta', 'DL20 tie-aware nDCG@10')]:
    P('### R2 table: %s (pq pipeline; topics with no results in parentheses when > 0)' % lab)
    for m in M:
        q = rd(m + '/quality.tsv')
        U = [r for r in q if r['pipeline'] == 'u' and r['set'] == st][0]
        arms = [a for a in ['a0', 'a0c', 'a1', 'df', 'a0p5', 'am1', 'qw'] if any(r['arm'] == a and r['pipeline'] == 'pq' for r in q)]
        P('')
        P('**%s** (unpruned U = %s)' % (M[m], f(U[met])))
        P('')
        P('| Arm | ' + ' | '.join('ρ = %s' % r for r in RHOS) + ' |')
        P('|---|' + '---:|' * len(RHOS))
        for a in arms:
            cells = []
            for rho in RHOS:
                x = [r for r in q if r['pipeline'] == 'pq' and r['arm'] == a and r['rho'] == rho and r['set'] == st]
                if not x:
                    cells.append('–')
                else:
                    n0 = int(x[0]['n_no_results'])
                    cells.append(f(x[0][met]) + (' (%d)' % n0 if n0 else ''))
            P('| `pq-%s` | ' % a + ' | '.join(cells) + ' |')
    P('')

# ---------- R3 primary tests
P('### R3 table: primary family (Dev tie-aware RR@10, Holm over 26 tests)')
P('| Model | Contrast | ρ | `pq-a1` | other | Δ (a1 − other) | 95% CI | Holm p |')
P('|---|---|---:|---:|---:|---:|---|---:|')
S = list(csv.DictReader(open(R + 'significance.tsv'), delimiter='\t'))
for r in S:
    if r['family'] == 'primary':
        P('| %s | %s vs `%s` | %s | %s | %s | %+.4f | [%+.4f, %+.4f] | %s |' % (
            M[r['model']], r['label'], r['b_arm'], r['rho'], f(r['mean_a']), f(r['mean_b']), float(r['mean_diff']),
            float(r['ci_lo']), float(r['ci_hi']), f(r['p_holm'], 4)))
P('')
P('### R3b table: secondary family (Holm over 102 tests): rejections per label and model')
P('| Model | Label | Set | Tests | Rejected (Holm 0.05) | Δ range |')
P('|---|---|---|---:|---:|---|')
from collections import OrderedDict
g = OrderedDict()
for r in S:
    if r['family'] == 'secondary':
        g.setdefault((r['model'], r['label'], r['set']), []).append(r)
for (m, lab, st), rs in g.items():
    d = [float(r['mean_diff']) for r in rs]
    P('| %s | %s | %s | %d | %d | %+.4f … %+.4f |' % (M[m], lab, st, len(rs), sum(r['reject_holm_05'] == '1' for r in rs), min(d), max(d)))
P('')

# ---------- R4 cost
P('### R4 table: query cost Σ|I_t|, ratio of the mean to unpruned (Dev full roster / held-out Train)')
for m in M:
    c = rd(m + '/cost.tsv')
    U = [r for r in c if r['pipeline'] == 'u']
    P('')
    P('**%s** (unpruned mean Σ|I_t|: Dev %s, held-out Train %s)' % (M[m], format(round(float(U[0]['dev_mean_full'])), ','),
                                                                  format(round(float(U[0]['train_mean_full'])), ',')) if U else '**%s**' % M[m])
    P('')
    P('| Arm | ' + ' | '.join('ρ = %s' % r for r in RHOS) + ' |')
    P('|---|' + '---:|' * len(RHOS))
    for a in ['a0', 'a0c', 'a1', 'df', 'a0p5', 'am1', 'qw']:
        cells = []
        any_ = False
        for rho in RHOS:
            x = [r for r in c if r['pipeline'] == 'pq' and r['arm'] == a and r['rho'] == rho]
            if x:
                any_ = True
                cells.append('%s / %s' % (f(x[0]['dev_mean_ratio_to_unpruned'], 4), f(x[0]['train_mean_ratio_to_unpruned'], 4)))
            else:
                cells.append('–')
        if any_:
            P('| `pq-%s` | ' % a + ' | '.join(cells) + ' |')
P('')

# ---------- R5 space
P('### R5 table: serialized size (MiB) and bits per original posting; byte ratio to `pq-a0` at the same ρ')
for m in M:
    s = rd(m + '/space.tsv')
    base = [r for r in s if r['artifact'].startswith('kmeans')][0]
    P('')
    P('**%s** (unpruned: %.1f MiB, %s bits/posting, %s postings)' % (M[m], int(base['total']) / 2**20, f(base['bits_per_original_posting'], 2), format(int(base['retained']), ',')))
    P('')
    P('| Arm | ' + ' | '.join('ρ = %s' % r for r in RHOS) + ' |')
    P('|---|' + '---:|' * len(RHOS))
    for a in ['a0', 'a0c', 'a1', 'df', 'am1']:
        cells = []
        for rho in RHOS:
            x = [r for r in s if r['artifact'].startswith('prune-pq-%s-r%03d.' % (a, int(rho)))]
            if x:
                r = x[0]
                cells.append('%.1f · %s · ×%s' % (int(r['total']) / 2**20, f(r['bits_per_original_posting'], 2), f(r['bytes_ratio_to_a0_same_rho'], 3)))
            else:
                cells.append('–')
        P('| `pq-%s` | ' % a + ' | '.join(cells) + ' |')
P('')

# ---------- R6 latency
P('### R6 table: latency, mean ms/query (ratio to U in the same session)')
for m in M:
    L = rd(m + '/latency.tsv')
    for k in ['10', '1000']:
        P('')
        P('**%s, k = %s** (%s)' % (M[m], k, L[0]['query_set'].split(':')[0] + ', %s queries' % L[0]['num_queries']))
        P('')
        P('| Arm | ' + ' | '.join('ρ = %s' % r for r in RHOS) + ' |')
        P('|---|' + '---:|' * len(RHOS))
        for a in ['U', 'pq-a0', 'pq-a0c', 'pq-a1', 'pq-df', 'pq-am1']:
            cells = []
            for rho in RHOS:
                x = [r for r in L if r['k'] == k and r['rho'] == rho and r['arm'] == a and r['valid'] == '1']
                if not x:
                    cells.append('–')
                elif a == 'U':
                    cells.append('%.3f%s' % (float(x[0]['mean_ms']), ' †' if x[0]['mirror_flag'] == '1' else ''))
                else:
                    cells.append('%.3f (%.3f)%s' % (float(x[0]['mean_ms']), float(x[0]['ratio_vs_U']), ' †' if x[0]['mirror_flag'] == '1' else ''))
            P('| `%s` | ' % a + ' | '.join(cells) + ' |')
P('')
P('† mirror flag: the two runs of the arm differ by more than 3% (reported, not a gate).')
P('')

# ---------- R7 MaxScore work (Dev, k=10)
P('### R7 table: MaxScore work per Dev query, k = 10 (12-thread count runs, all 6,980 queries)')
P('| Model | Artifact | Σ|I_t| | essential postings | candidates scored | docid blocks | final ne/n |')
P('|---|---|---:|---:|---:|---:|---:|')
for m in M:
    e = rd(m + '/equiv.tsv')
    want = ['kmeans-pt-p2-b4.B128.fx'] + ['prune-pq-%s-r%s.kmeans-pt-p2-b4.B128.fx' % (a, rho) for a in ('a0', 'a1', 'am1') for rho in ('050', '010')]
    for w in want:
        x = [r for r in e if r['artifact'] == w and r['set'] == 'dev' and r['k'] == '10']
        if x:
            r = x[0]
            P('| %s | `%s` | %s | %s | %s | %s | %s |' % (M[m], 'U' if w.startswith('kmeans') else w.split('.')[0].replace('prune-', ''),
                                                       format(round(float(r['counter_analytical_cost'])), ','), format(round(float(r['counter_ess_postings'])), ','),
                                                       format(round(float(r['counter_candidates'])), ','), format(round(float(r['counter_docid_blocks'])), ','),
                                                       f(r['counter_final_ne_share'], 3)))
P('')

# ---------- R8 refit / order ablation
P('### R8 table: keep-set Jaccard, `qp` vs `pf`')
P('| Model | Arm | ρ | Jaccard |')
P('|---|---|---:|---:|')
for m in M:
    for r in rd(m + '/keepset_jaccard.tsv'):
        P('| %s | `%s` | %s | %s |' % (M[m], r['arm'], r['rho'], f(r['jaccard'], 4)))
P('')

# ---------- R9 diagnostics
P('### R9 table: pruning diagnostics (pq; emptied lists / emptied documents / tie share / pt-codebook posting share)')
for m in M:
    p = rd(m + '/prune.tsv')
    P('')
    P('**%s**' % M[m])
    P('')
    P('| Arm | ' + ' | '.join('ρ = %s' % r for r in RHOS) + ' |')
    P('|---|' + '---:|' * len(RHOS))
    for a in ['a0', 'a0c', 'a1', 'df', 'am1']:
        cells = []
        for rho in RHOS:
            x = [r for r in p if r['pipeline'] == 'pq' and r['arm'] == a and r['rho'] == rho]
            if x:
                r = x[0]
                cells.append('%s / %s / %.2f%% / %s' % (format(int(r['emptied_lists']), ','), format(int(r['emptied_documents']), ','), 100 * float(r['tie_share']), f(r['pt_posting_share'], 3)))
            else:
                cells.append('–')
        P('| `pq-%s` | ' % a + ' | '.join(cells) + ' |')
P('')
P('### R9b table: retained cost and postings of the cost-matched baseline')
P('| Model | ρ | `pq-a1` retained postings | `pq-a0c` retained postings | `a0c`/`a1` postings | train-pt cost ratio a1 / a0c |')
P('|---|---:|---:|---:|---:|---|')
for m in M:
    p = rd(m + '/prune.tsv')
    for rho in ['50', '30', '20']:
        a1 = [r for r in p if r['pipeline'] == 'pq' and r['arm'] == 'a1' and r['rho'] == rho][0]
        a0c = [r for r in p if r['pipeline'] == 'pq' and r['arm'] == 'a0c' and r['rho'] == rho][0]
        P('| %s | %s | %s | %s | %.3f | %s / %s |' % (M[m], rho, format(int(a1['retained']), ','), format(int(a0c['retained']), ','),
                                                      int(a0c['retained']) / int(a1['retained']), f(a1['retained_cost_ratio'], 5), f(a0c['retained_cost_ratio'], 5)))
P('')

# ---------- coverage
P('### R10 table: query-log coverage of evaluation query terms')
P('| Model | Set | term occurrences | share with n_t = 0 | share with n_t ≤ 1 |')
P('|---|---|---:|---:|---:|')
for m in M:
    for r in rd(m + '/coverage.tsv'):
        if r['set'] != 'model':
            P('| %s | %s | %s | %.2f%% | %.2f%% |' % (M[m], r['set'], format(int(r['term_occurrences']), ','), 100 * float(r['share_nt_0']), 100 * float(r['share_nt_le_1'])))
for m in M:
    r = [r for r in rd(m + '/coverage.tsv') if r['set'] == 'model'][0]
    P('')
    P('%s: Spearman(p̃_t, df_t) = %s; Spearman(train-pt n_t, Dev term frequency) = %s.' % (M[m], f(r['spearman_ptilde_df'], 3), f(r['spearman_trainpt_vs_dev_term_freq'], 3)))
P('')

# ---------- latency attempts + order sensitivity
P('### R11 table: latency session attempts')
P('| Model | kind | k | ρ | attempt | status | anchor drift |')
P('|---|---|---:|---:|---:|---|---:|')
for m in M:
    for r in rd(m + '/latency_attempts.tsv'):
        P('| %s | %s | %s | %s | %s | %s | %s |' % (M[m], r['kind'], r['k'], r['rho'], r['attempt'], r['status'], ('%.2f%%' % (100 * float(r['anchor_drift']))) if r['anchor_drift'] else '–'))
P('')
P('### R12 table: order sensitivity on `pq-a1-r020` (mean ms/query; ratio to the frozen `ubdf`)')
P('| Model | k | `ub` | `df` | `ubdf` (frozen) |')
P('|---|---:|---:|---:|---:|')
for m in M:
    o = rd(m + '/order_sensitivity.tsv')
    for k in ['10', '1000']:
        d = {r['order']: r for r in o if r['k'] == k}
        P('| %s | %s | %s | %s | %s |' % (M[m], k, *['%.4f (%.3f)' % (float(d[x]['mean_ms']), float(d[x]['ratio_vs_ubdf'])) for x in ('ub', 'df', 'ubdf')]))
P('')

sys.stdout.write('\n'.join(out) + '\n')
