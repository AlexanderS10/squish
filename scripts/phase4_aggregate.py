#!/usr/bin/env python3
"""Aggregate Phase 4 artifacts, runs and bench sessions into atomic TSV summaries (spec §5, §8).

Usage: .venv/bin/python -I scripts/phase4_aggregate.py MODEL [--partial] [--no-diag]

Inputs : indexes/lsx/<m>/phase4/*.meta.json (+ both stamps via `lsr prune stamp-check`), runs/phase4/<m>/**,
         artifacts/phase4/<m>/** (reports, perquery counters, `.done.json` records, bench sessions), the Phase 3 base U
         (indexes/lsx/<m>/kmeans-pt-p2-b4.B128.fx.* and runs/phase3/<m>/<set>/...exhaustive.k1000.trec), the unpruned f32
         oracle runs (runs/<oracle>.f32.<set>.trec), qrels, results/phase4/<m>/{pt_counts.tsv,timing_plan.json}.
Outputs (final): results/phase4/<m>/{prune,space,quality,cost,equiv,latency,latency_attempts,order_sensitivity,diag,
         coverage,keepset_jaccard}.tsv, perquery/<set>.{rr10_ta|ndcg10_ta,noresult}.tsv.gz (the ONLY tracked per-query files:
         the significance inputs, with the full query rosters perquery/roster.<set>.qids), complete.json (the completion
         manifest, written LAST, only after every table, matrix and roster validated; signif/plots/cleanup require it).
         The other per-query matrices go to artifacts/phase4/<m>/perquery-agg/. `--partial` writes ONLY to
         results/phase4/<m>/partial/ (tables carry partial=1) and never a manifest.
Environment overrides (tests): LSX_ROOT, RUN_ROOT, ART_ROOT, RESULTS_ROOT, P3_RUN_ROOT, P3_ART_ROOT, ORACLE_ROOT, TREC_EVAL, LSR.

Rules implemented here:
* An artifact counts only if `lsr prune stamp-check` says its stamps are current and its recorded references (nested_with,
  cost_match_from) are the plan's; its `meta.json` must be the bytes the stamp binds.
* Every search output group (quality runs, equivalence reports, perquery files, pruned-f32 runs) is accepted only through its
  `.done.json` (artifact hash, query / qid-list / roster / reference hashes, arguments, output hashes); an ENTIRE empty run is
  an error (per-topic empty results are scored 0 and counted).
* Rosters are validated against the SIDECAR roster written from the query file and the recomputed canonical roster. Judged
  topics with no results are scored 0 (`n_no_results`); their flags and zero-valued metric cells are validated.
* trec_eval flags exactly as AGENTS.md; tie-aware values from phase2_tieaware.py (te twin cross-checked, |diff| <= 1e-4).
* Overlap@k is |A_k ∩ R_k| / |R_k| over the JUDGED topics; topics with an empty reference list are excluded and counted.
* Cost(q) = Σ_{t∈q} df_t from each artifact's own .lsx lexicon, for EVERY query of each roster (empty queries cost 0);
  full-roster mean/median/p95 plus judged-only summaries labeled as such. Cross-checked per qid against the engine's
  `orig_cost` and, per artifact, Σ_t (n_t+1)·df_t against the record's `retained_cost`. The held-out train_tune5k cost is
  computed the same way (no engine run).
* Posting-matched pairs must retain exactly floor(P·ρ/100) postings; every stamped a1/a0c pair reports its integer cost gap.
* Latency: only sessions that pass `phase4_common.validate_session` with a VALID terminal record; the frozen timing plan
  says which cells and arms are expected. Order-sensitivity sessions (§6.3) go to order_sensitivity.tsv.
* Pilot outputs never enter: the script refuses PILOT=1 and any `-pilot` path.
"""
import argparse
import gzip
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load('phase4_common')
T = _load('phase2_tieaware')
COMP = ('docids', 'impacts', 'directory', 'lexicon', 'cb_map', 'codebooks', 'header', 'vocab', 'total')
CUT = 10
TOL = 1e-4 + 1e-9
COUNTERS = ('cursors', 'analytical_cost', 'orig_cost', 'ess_postings', 'next_geq_calls', 'candidates', 'rejected',
            'offered', 'docid_blocks', 'postings_decoded', 'code_lookups', 'code_blocks', 'final_ne', 'final_ne_share')
TOTALS = ('dropped_zero_ub_total', 'lut_clamped_total', 'skipped_terms_total')
TRACKED = set(C.TRACKED_PERQUERY)
EXACT_COUNT_ARMS = ('am1', 'a0', 'a0p5', 'a1', 'df', 'qw')  # posting-matched: exactly floor(P * rho / 100) retained


class Cfg:
    """Paths of one model; env-overridable so tests can point it at synthetic trees."""

    def __init__(self, model, root=None):
        self.model = model
        self.root = Path(root) if root else C.ROOT
        e = os.environ.get
        self.lsx_root = Path(e('LSX_ROOT', self.root / 'indexes/lsx')) / model
        self.p4dir = self.lsx_root / 'phase4'
        self.run_root = Path(e('RUN_ROOT', self.root / 'runs/phase4')) / model
        self.art_root = Path(e('ART_ROOT', self.root / 'artifacts/phase4')) / model
        self.res_root = Path(e('RESULTS_ROOT', self.root / 'results/phase4')) / model
        self.out_root = self.res_root           # `--partial` redirects this to res_root/partial
        self.p3_run = Path(e('P3_RUN_ROOT', self.root / 'runs/phase3')) / model
        self.p3_art = Path(e('P3_ART_ROOT', self.root / 'artifacts/phase3')) / model
        self.oracle_root = Path(e('ORACLE_ROOT', self.root / 'runs'))
        self.trec_eval = e('TREC_EVAL', '/usr/local/bin/trec_eval')
        self.qrels = {s: self.root / p for s, p in C.QRELS.items()}
        self.pt = self.res_root / 'pt_counts.tsv'
        self.query_root = None  # None: repository data/
        self.lsr = C.default_lsr()
        self.stamper = None     # tests may inject callable(paths, phase3_only) -> [records]
        self.rinv = self.root / 'indexes' / ('deepimpact.f32.rinv' if model == 'deepimpact' else 'splade-v3.f32.rinv')
        self.timing_path = self.res_root / 'timing_plan.json'
        self.latency_qids = self.root / C.DEV_LATENCY_QIDS
        self.latency_label = 'full' if model == 'deepimpact' else f'subset:{C.DEV_LATENCY_QIDS}'
        self.jaccard_batch = 10_000_000

    @property
    def agg_pq(self):
        return self.art_root / 'perquery-agg'

    @property
    def vocab(self):
        return Path(str(self.lsx(C.BASE_ID)) + '.vocab')

    def lsx(self, art_id):
        return (self.lsx_root if art_id == C.BASE_ID else self.p4dir) / f'{art_id}.lsx'

    def oracle_run(self, set_):
        return self.oracle_root / f'{C.ORACLE[self.model]}.f32.{set_}.trec'

    def u_run(self, set_):
        return self.p3_run / set_ / f'{C.BASE_ID}.exhaustive.k1000.trec'

    def f32_dir(self, art_id):
        return self.run_root / 'f32' / art_id

    def search_group(self, art_id, set_, algo, k):
        """Paths of one search output group (the driver's naming)."""
        label = f'{art_id}.{algo}' + (f'.{C.ORDER}' if algo == 'maxscore' else '') + f'.k{k}'
        g = {'report': self.art_root / 'reports' / f'{set_}.{label}.json', 'perquery': self.art_root / 'perquery' / f'{set_}.{label}.tsv',
             'roster': self.run_root / set_ / f'{label}.roster', 'done': self.art_root / 'reports' / f'{set_}.{label}.done.json'}
        if algo == 'exhaustive':
            g['run'] = self.run_root / set_ / f'{label}.trec'
        return g

    def quality_run(self, art_id, set_):
        return self.u_run(set_) if art_id == C.BASE_ID else self.search_group(art_id, set_, 'exhaustive', 1000)['run']

    def quality_perquery(self, art_id, set_):
        if art_id == C.BASE_ID:
            return self.p3_art / 'perquery' / f'{set_}.{art_id}.exhaustive.k1000.tsv'
        return self.search_group(art_id, set_, 'exhaustive', 1000)['perquery']

    def stamp(self, paths, phase3_only=False):
        if self.stamper:
            return self.stamper([str(p) for p in paths], phase3_only)
        return C.stamp_check(paths, phase3_only=phase3_only, lsr=self.lsr)


def refuse_pilot(cfg):
    if os.environ.get('PILOT') == '1' or any('pilot' in str(p) for p in (cfg.p4dir, cfg.run_root, cfg.art_root)):
        raise SystemExit('pilot outputs never enter tables')


# ------------------------------------------------------------------------------------------------ small utils
def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float('nan')


def percentile(x, q):
    """Linear-interpolated percentile (q in [0, 100]) of a sequence."""
    s = sorted(x)
    if not s:
        return float('nan')
    pos = (len(s) - 1) * q / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def fmt(v):
    if v is None:
        return ''
    if isinstance(v, float):
        return '' if math.isnan(v) else repr(v)
    return v


def tau_from_bits(h):
    return struct.unpack('<d', struct.pack('<Q', int(h, 16)))[0]


read_json = C.read_json
read_pt_header = C.read_pt_header
read_lexicon = C.read_lexicon


# ------------------------------------------------------------------------------------------------ prune / space
def prune_row(meta, spec):
    """One prune.tsv row from an artifact's meta.json (keys: prune, cumulative, fit, steps ...)."""
    p, cum, fit = meta['prune'], meta['cumulative'], meta['fit']
    total = p['total_postings']
    ties = cum.get('ties') or {}
    ks = p['k_star']
    err = (fit or {}).get('error') or {}
    row = {'artifact': p['artifact_id'], 'pipeline': p['pipeline'], 'arm': p['arm'], 'rho': p['rho'], 'kind': spec.get('kind', ''),
           'total_postings': total, 'retained': p['retained'], 'removed': total - p['retained'],
           'retained_expected_count': (total * p['rho'] // 100) if p['arm'] != 'a0c' else '',
           'budget': p['budget']['kind'], 'target_retained_cost': p['budget'].get('target_retained_cost', ''),
           'retained_cost': p['retained_cost'], 'cost_original': cum['cost_original'],
           'retained_cost_ratio': int(p['retained_cost']) / int(cum['cost_original']),
           'removed_raw_mass': cum['removed_raw_mass'], 'removed_cost_weighted_mass': cum['removed_cost_weighted_mass'],
           'emptied_documents': cum['emptied_documents'], 'emptied_lists': cum['emptied_lists'],
           'k_star_pi': tau_from_bits(ks['pi_bits']) if ks else '', 'k_star_pi_bits': ks['pi_bits'] if ks else '',
           'k_star_h': ks['h'] if ks else '', 'k_star_t': ks['t'] if ks else '', 'k_star_d': ks['d'] if ks else '',
           'tie_count': ties.get('count', ''), 'tie_share': (ties['count'] / total) if ties.get('count') is not None else '',
           'tie_removed_by_hash': ties.get('removed', ''),
           'pt_codebooks': fit.get('pt_codebooks', ''), 'pt_posting_share': fit.get('pt_posting_share', ''),
           'rmse': err.get('rmse', ''), 'impact_weighted_rmse': err.get('impact_weighted_rmse', ''),
           'fit_fingerprint': p['fit_fingerprint'], 'factors_sha256': cum.get('factors_sha256_le_bits', ''),
           'pt_counts_sha256': p['pt_counts_sha256'], 'step_seconds': meta.get('step_seconds', ''),
           'peak_rss_bytes': meta.get('peak_rss_bytes', '')}
    for i, s in enumerate(cum.get('df_strata', [])):
        row[f'df_stratum{i}_original'] = s['original']
        row[f'df_stratum{i}_retained'] = s['retained']
        row[f'df_stratum{i}_share'] = s['retained'] / s['original'] if s['original'] else ''
    for i, d in enumerate(cum.get('docid_deciles', [])):
        row[f'pid_decile{i}_retention'] = d['retained'] / d['before'] if d['before'] else ''
    for i, d in enumerate(ties.get('docid_deciles', [])):
        row[f'tie_pid_decile{i}_retention'] = d['retained'] / d['before'] if d['before'] else ''
    return row


def space_row(meta, art_id, kind='', posting_total=None):
    w = meta['written']
    m = w['measured']
    if not all(c in m for c in COMP):
        raise ValueError(f'{art_id}: written.measured lacks components {[c for c in COMP if c not in m]}')
    if m['total'] != sum(m[c] for c in COMP if c != 'total'):
        raise ValueError(f'{art_id}: component bytes do not add up to the total')
    retained = meta['prune']['retained'] if 'prune' in meta else meta['space_report']['postings']
    orig = meta['prune']['total_postings'] if 'prune' in meta else retained
    row = {'artifact': art_id, 'kind': kind, 'retained': retained, 'total_postings': orig, **{c: m[c] for c in COMP},
           'bits_per_retained_posting': 8 * m['total'] / retained if retained else '',
           'bits_per_original_posting': 8 * m['total'] / orig,
           'docid_bits_per_retained': 8 * m['docids'] / retained if retained else '',
           'impact_bits_per_retained': 8 * m['impacts'] / retained if retained else '',
           'match_space_report': (m == w['space_report']) if w.get('space_report') else ''}
    return row


def add_byte_ratios(rows, specs):
    """bytes ratio to a0 at the same rho (same pipeline), to a1 at the same rho, and to the unpruned base."""
    by = {r['artifact']: r for r in rows}
    base = by.get(C.BASE_ID)
    for r in rows:
        s = specs[r['artifact']]
        r['bytes_ratio_to_unpruned'] = r['total'] / base['total'] if base else ''
        for arm in ('a0', 'a1'):
            pipe = 'pq' if s['pipeline'] == 'u' else s['pipeline']
            other = by.get(C.artifact_id(pipe, arm, s['rho'])) if s['pipeline'] != 'u' else None
            r[f'bytes_ratio_to_{arm}_same_rho'] = r['total'] / other['total'] if other else ''


def check_exact_counts(prune_rows):
    """Posting-matched pairs retain exactly floor(P·ρ/100) postings (same P for every artifact); stamped a1/a0c pairs get
    their integer cost gap: a1's retained cost minus a0c's (≥ 0 and minimal by the build/verify contract)."""
    by = {r['artifact']: r for r in prune_rows if r['arm'] != 'U'}
    totals = {int(r['total_postings']) for r in by.values()}
    if len(totals) > 1:
        raise ValueError(f'artifacts disagree on the total posting count: {sorted(totals)}')
    for r in by.values():
        if r['arm'] in EXACT_COUNT_ARMS or r['pipeline'] in ('pf', 'qp'):
            want = int(r['total_postings']) * int(r['rho']) // 100
            if int(r['retained']) != want:
                raise ValueError(f'{r["artifact"]}: retained {r["retained"]} != floor(P*rho/100) = {want} (posting-matched pairs must be exact)')
    for r in by.values():
        if r['arm'] != 'a0c':
            continue
        a1 = by.get(C.artifact_id('pq', 'a1', int(r['rho'])))
        if a1 is None:
            r['cost_gap_to_a1'] = ''
            continue
        gap = int(a1['retained_cost']) - int(r['retained_cost'])
        if gap < 0:
            raise ValueError(f'{r["artifact"]}: retained cost {r["retained_cost"]} exceeds the a1 target {a1["retained_cost"]}')
        r['a1_retained_cost'] = int(a1['retained_cost'])
        r['cost_gap_to_a1'] = gap                                   # integer; the minimal-prefix rule leaves < one tie group
        r['retained_vs_a1'] = int(r['retained']) / int(a1['retained'])


# ------------------------------------------------------------------------------------------------ evaluation
def read_run_checked(path, roster_set, judged_qids, label):
    """Read a run and validate its qids against the roster. Returns (run, no_result_qids)."""
    run = T.read_run(path)
    extra = set(run) - roster_set
    if extra:
        raise ValueError(f'{label}: {len(extra)} run qids are outside the roster (first {sorted(extra)[:3]})')
    outside = set(judged_qids) - roster_set
    if outside:
        raise ValueError(f'{label}: {len(outside)} judged qids are outside the roster (first {sorted(outside)[:3]})')
    return run, [q for q in judged_qids if q not in run]


def trec_eval_value(binary, qrels, run, flags):
    p = subprocess.run([binary, *flags, str(qrels), str(run)], check=True, text=True, capture_output=True)
    rows = [line.split() for line in p.stdout.splitlines() if line.split() and line.split()[1] == 'all']
    if len(rows) != 1:
        raise ValueError(f'{run}: trec_eval printed no unique `all` row for {flags}')
    return float(rows[0][2])


def trec_flags(set_):
    rr = ['-c', '-M', '10', '-m', 'recip_rank']
    rec = ['-c', '-m', 'recall.1000']
    if set_ != 'dev':
        rr[1:1] = ['-l', '2']
        rec[1:1] = ['-l', '2']
    return rr, ['-c', '-m', 'ndcg_cut.10'], rec


def eval_run(run, judged, set_):
    """Per-judged-topic metrics of one run: dict qid -> dict (te/ta RR@10 and nDCG@10, tie flags, unjudged@10)."""
    thr = 1 if set_ == 'dev' else 2
    out = {}
    for q, rel in judged.items():
        lst = run.get(q, [])
        r_te, r_ta, r_tied, r_trunc = T.rr_metrics(lst, {d for d, g in rel.items() if g >= thr})
        n_te, n_ta, n_tied, n_trunc = T.ndcg_metrics(lst, rel)
        top = lst[:CUT]
        out[q] = {'rr_te': r_te, 'rr_ta': r_ta, 'rr_tied': r_tied, 'rr_trunc': r_trunc,
                  'nd_te': n_te, 'nd_ta': n_ta, 'nd_tied': n_tied, 'nd_trunc': n_trunc,
                  'ret10': len(top), 'unj10': sum(d not in rel for _, d in top), 'no_result': int(not lst)}
    return out


def summarize_quality(per, set_, trec=None):
    """`unjudged10` uses the fixed-10 convention (unjudged hits in the top 10 / 10: the main comparison); the rate among
    RETURNED hits is `unjudged10_returned_rate` (topics with results only), labeled separately."""
    n = len(per)
    unj = [v['unj10'] / v['ret10'] for v in per.values() if v['ret10']]
    dl = set_ != 'dev'
    row = {'n_judged': n, 'n_no_results': sum(v['no_result'] for v in per.values()),
           'rr10_te': mean(v['rr_te'] for v in per.values()), 'rr10_ta': mean(v['rr_ta'] for v in per.values()),
           'ndcg10_te': mean(v['nd_te'] for v in per.values()), 'ndcg10_ta': mean(v['nd_ta'] for v in per.values()),
           'rr10_tied_share': mean(v['rr_tied'] for v in per.values()), 'rr10_truncated': sum(v['rr_trunc'] for v in per.values()),
           'ndcg10_tied_share': mean(v['nd_tied'] for v in per.values()), 'ndcg10_truncated': sum(v['nd_trunc'] for v in per.values()),
           'unjudged10': mean(v['unj10'] / 10 for v in per.values()) if dl else '',
           'unjudged10_returned_rate': mean(unj) if dl else '', 'unjudged10_returned_topics': len(unj) if dl else ''}
    if trec:
        row.update(trec)
        for mine, theirs in (('rr10_te', 'trec_rr10'), ('ndcg10_te', 'trec_ndcg10')):
            if abs(row[mine] - row[theirs]) > TOL:
                raise ValueError(f'tie-aware script te {mine}={row[mine]} differs from trec_eval {row[theirs]}')
    return row


def overlap_at(run_lists, ref_lists, qids, k):
    """Per-qid overlap |A_k ∩ R_k| / |R_k|; None where the reference list is empty. Reference lists define the denominator."""
    out = {}
    for q in qids:
        ref = ref_lists.get(q, [])[:k]
        if not ref:
            out[q] = None
            continue
        out[q] = len(set(run_lists.get(q, [])[:k]) & set(ref)) / len(ref)
    return out


def doc_lists(run):
    """{qid: [docno,...]} in trec_eval order (score desc, docno desc), docnos interned to save memory."""
    return {q: [sys.intern(d) for _, d in lst] for q, lst in run.items()}


def overlap_summary(ov):
    vals = [v for v in ov.values() if v is not None]
    return (mean(vals) if vals else float('nan')), sum(v is None for v in ov.values())


def check_noresult_cells(store, a, set_):
    """The no-result flag and the zero-valued metric cells of a topic must agree, for every metric matrix."""
    nr = store['noresult'][a]
    for name in ('rr10_ta', 'rr10_te', 'ndcg10_ta', 'ndcg10_te'):
        for q, flag in nr.items():
            if flag not in (0, 1):
                raise ValueError(f'{a}/{set_}: no-result flag {flag!r} for {q}')
            if flag == 1 and store[name][a][q] != 0.0:
                raise ValueError(f'{a}/{set_}: topic {q} has no results but {name} = {store[name][a][q]} (must be 0)')


# ------------------------------------------------------------------------------------------------ perquery counters
def read_perquery(path):
    rows = C.read_tsv(path)
    qids = [r['qid'] for r in rows]
    if len(set(qids)) != len(qids):
        raise ValueError(f'{path}: duplicate qids')
    return rows


def equiv_row(report, rows, art_id, set_, k, source):
    e = report.get('equivalence')
    if not e or e.get('mismatches', 1) != 0 or e.get('checked', 0) <= 0:
        raise ValueError(f'{art_id}/{set_}/k{k}: equivalence missing or failing: {e}')
    c = report.get('counters') or {}
    se = [int(r['scale_exp']) for r in rows if r.get('scale_exp') not in (None, '')]
    out = {'artifact': art_id, 'set': set_, 'k': k, 'source': source, 'checked': e['checked'], 'mismatches': e['mismatches'],
           'num_queries': report.get('num_queries'), 'peak_rss_bytes': report.get('peak_rss_bytes'),
           'scale_exp_mean': mean(se), 'scale_exp_min': min(se) if se else '', 'scale_exp_max': max(se) if se else '',
           'worker_mean_ms_12thr': (report.get('worker_latency') or {}).get('mean_ms')}
    if e['checked'] != report.get('num_queries'):
        raise ValueError(f'{art_id}/{set_}/k{k}: equivalence checked {e["checked"]} of {report.get("num_queries")} queries')
    for k2 in COUNTERS:
        out[f'counter_{k2}'] = c.get(k2, '')
    for k2 in TOTALS:
        out[k2] = c.get(k2, '')
    return out


# ------------------------------------------------------------------------------------------------ latency
def run_mean(rep, key='mean_ms'):
    return mean(p[key] for p in rep['passes'])


def bind_query_inputs(cfg, bound):
    """The query payloads, qid files and restriction lists the aggregation reads, into `bound` (hashed into complete.json: R4-06).
    Sets: Dev / DL19 / DL20 (the quality, cost and latency rosters) and Train (the order-sensitivity roster and the held-out
    cost); lists: the tune5k restriction, the SPLADE latency subset and (when present) the driver's train-first1000 roster."""
    base = Path(cfg.query_root or cfg.root)
    for s_ in list(C.SETS) + ['train']:
        fmt, queries, qids = C.QUERY_SETS[cfg.model][s_]
        bound[f'query:{s_}'] = base / queries
        if qids:
            bound[f'qids:{s_}'] = base / qids
    bound['qidlist:train_tune5k'] = base / C.TUNE_QIDS
    if cfg.model == 'splade':
        bound['qidlist:dev_latency'] = Path(cfg.latency_qids)
    first1000 = cfg.art_root / 'train-first1000.qids'
    if first1000.is_file():
        bound['qidlist:train_first1000'] = first1000


def latency_roster(cfg):
    """The canonical roster of the full-run latency sessions (Dev Small; SPLADE: the Phase 3 1,000-query subset)."""
    if cfg.model == 'splade':
        return C.roster(cfg.model, 'dev', qid_list=str(cfg.latency_qids), root=cfg.query_root)
    return C.roster(cfg.model, 'dev', root=cfg.query_root)


def session_rows(bench_dir, name, info, model):
    """One row per arm of a validated session (means of its two runs; ratios within the session)."""
    s = info['session']
    bd = Path(bench_dir)
    k, rho = s['k'], s['rho']
    anchor = info['anchor']
    per_arm = {}
    for arm in s['arms']:
        art = C.arm_artifact(arm, rho)
        r1 = C.read_json(C.bench_file(bd, art, C.ORDER, k, name, 'run1'))
        r2 = C.read_json(C.bench_file(bd, art, C.ORDER, k, name, 'run2'))
        m1, m2 = run_mean(r1), run_mean(r2)
        per_arm[arm] = {'artifact': art, 'run1_mean_ms': m1, 'run2_mean_ms': m2, 'mean_ms': (m1 + m2) / 2,
                        'median_ms': mean(run_mean(r, 'median_ms') for r in (r1, r2)),
                        'p95_ms': mean(run_mean(r, 'p95_ms') for r in (r1, r2)),
                        'p99_ms': mean(run_mean(r, 'p99_ms') for r in (r1, r2)),
                        'mirror_rel_diff': abs(m1 - m2) / ((m1 + m2) / 2) if m1 + m2 > 0 else '',
                        'rss_mib': max(r['serving_peak_rss_bytes'] for r in (r1, r2)) / 2 ** 20, 'num_queries': r1.get('num_queries')}
    rows = []
    for arm, v in per_arm.items():
        v.update({'session': name, 'k': k, 'rho': rho, 'arm': arm, 'valid': 1, 'attempt': s.get('attempt', ''), 'seed': s['seed'],
                  'session_id': s['session_id'], 'order': ' '.join(s['order']), 'query_set': s.get('set', ''),
                  'anchor_start_ms': anchor['anchor-start'], 'anchor_end_ms': anchor['anchor-end'], 'anchor_drift': info['drift'],
                  'mirror_flag': int(v['mirror_rel_diff'] > 0.03) if v['mirror_rel_diff'] != '' else '',
                  # a mean is a divisor here: a ratio against a zero mean is undefined, never a division error
                  'ratio_vs_a0': v['mean_ms'] / per_arm['pq-a0']['mean_ms'] if per_arm.get('pq-a0', {}).get('mean_ms', 0) > 0 else '',
                  'ratio_vs_U': v['mean_ms'] / per_arm['U']['mean_ms'] if per_arm.get('U', {}).get('mean_ms', 0) > 0 else ''})
        rows.append(v)
    return rows


def latency_tables(cfg, stamps, partial, bound=None):
    """(latency rows, attempt rows, order-sensitivity rows). Every session is validated by `validate_session`; a VALID
    terminal record that no longer validates is an error even under --partial."""
    bench_dir = cfg.art_root / 'bench'
    timing = C.load_timing_plan(cfg.model, cfg.timing_path, required=not partial)
    hashes = {i: r['lsx_sha256'] for i, r in stamps.items()}
    base_vocab = (stamps.get(C.BASE_ID) or {}).get('vocab_sha256')      # `stamp-check --phase3-only`: a session must have run on THIS vocabulary
    # The order-sensitivity roster is DERIVED from the query file and the tune5k list (first 1,000, query-file order); the
    # driver's train-first1000.qids is only cross-checked when it exists.
    first1000 = cfg.art_root / 'train-first1000.qids'
    tune = C.read_qid_list(cfg.root / C.TUNE_QIDS)
    keep1000 = set(tune[:1000])
    rosters = {'latency': latency_roster(cfg),
               'order': [q for q in C.roster(cfg.model, 'train', root=cfg.query_root) if q in keep1000]}
    if first1000.is_file() and C.read_qid_list(first1000) != tune[:1000]:
        raise ValueError(f'{first1000} is not the first 1,000 qids of train_tune5k')
    lat_rows, attempts, order_rows = [], [], []
    valid_cells, valid_order = {}, {}
    names = C.list_sessions(bench_dir)
    for name in names:
        s = C.read_json(bench_dir / f'{name}.session.json')
        kind = s.get('kind', 'latency')
        label = cfg.latency_label if kind == 'latency' else 'train-first1000'
        # The verdict of an attempt comes from the BOUND records only (its session.json and its terminal record: R5-07). Only a VALID
        # attempt is re-validated against the reports / timing files it judged (those are bound through `session:` / `terminal:`
        # and the terminal's own input hashes); an INVALID or unfinished one is reported from its terminal record without reading any
        # unbound report or timing file, so removing such a file cannot change this table silently.
        tpath = bench_dir / f'{name}.terminal.json'
        term = C.read_json(tpath) if tpath.is_file() else None
        status = term['status'] if term else 'UNFINISHED'
        if status == 'VALID':
            ok, problems, info = C.validate_session(bench_dir, name, cfg.model, False, timing, rosters[kind], hashes, expected_set=label,
                                                    root=cfg.query_root, base_vocab=base_vocab)
        else:
            ok, problems, info = False, [], {}
        if bound is not None and status != 'VALID':      # EVERY attempt reported in latency_attempts.tsv is bound, INVALID ones included (R4-06)
            bound[f'attempt-session:{name}'] = bench_dir / f'{name}.session.json'
            if term:
                bound[f'attempt-terminal:{name}'] = bench_dir / f'{name}.terminal.json'
        attempts.append({'session': name, 'kind': kind, 'k': s.get('k'), 'rho': s.get('rho'), 'attempt': s.get('attempt'),
                         'status': status, 'cause': (term or {}).get('cause', ''), 'anchor_drift': (term or {}).get('anchor_drift'),
                         'reason': (term or {}).get('reason', 'no terminal record'), 'valid_now': int(ok)})
        if status == 'VALID':
            if not ok:
                raise ValueError(f'{name}: VALID terminal record, but validation fails now: {problems}')
            key = (s['k'], s['rho'])
            tab = valid_cells if kind == 'latency' else valid_order
            if key in tab:
                raise ValueError(f'{cfg.model}: two VALID {kind} sessions for k={s["k"]} rho={s["rho"]}: {tab[key]} and {name}')
            tab[key] = name
            if bound is not None:        # the verdict rests on these: the completion manifest binds them
                bound[f'session:{name}'] = bench_dir / f'{name}.session.json'
                bound[f'terminal:{name}'] = bench_dir / f'{name}.terminal.json'
            if kind == 'latency':
                lat_rows += session_rows(bench_dir, name, info, cfg.model)
            else:
                order_rows += order_session_rows(bench_dir, name, info)
        elif status == 'UNFINISHED' and not partial:
            raise ValueError(f'{name}: session without a terminal record (run the bench stage again: it closes crashed attempts)')
    if not partial:
        if timing is None:
            raise FileNotFoundError(f'{cfg.timing_path}: the frozen timing plan is required')
        want = {tuple(int(x[1:]) for x in cell.split('-')): cell for cell in timing['cells']}
        missing = sorted(set(want) - set(valid_cells))
        if missing:
            raise ValueError(f'{cfg.model}: VALID latency sessions missing for (k, rho) {missing}')
        extra = sorted(set(valid_cells) - set(want))
        if extra:
            raise ValueError(f'{cfg.model}: VALID latency sessions outside the timing plan: {extra}')
        if sorted(valid_order) != [(10, 20), (1000, 20)]:
            raise ValueError(f'{cfg.model}: VALID order-sensitivity sessions missing (have {sorted(valid_order)})')
    return lat_rows, attempts, order_rows


def order_session_rows(bench_dir, name, info):
    s = info['session']
    bd, k = Path(bench_dir), s['k']
    art = C.artifact_id('pq', 'a1', C.ORDER_ARTIFACT_RHO)
    rows, base = [], None
    for order in C.ORDER_ARMS:
        r1 = C.read_json(C.bench_file(bd, art, order, k, name, 'run1'))
        r2 = C.read_json(C.bench_file(bd, art, order, k, name, 'run2'))
        m1, m2 = run_mean(r1), run_mean(r2)
        rows.append({'session': name, 'k': k, 'artifact': art, 'order': order, 'run1_mean_ms': m1, 'run2_mean_ms': m2,
                     'mean_ms': (m1 + m2) / 2, 'median_ms': mean(run_mean(r, 'median_ms') for r in (r1, r2)),
                     'p95_ms': mean(run_mean(r, 'p95_ms') for r in (r1, r2)),
                     'mirror_rel_diff': abs(m1 - m2) / ((m1 + m2) / 2) if m1 + m2 > 0 else '',
                     'seed': s['seed'], 'permutation': ' '.join(s['order']), 'frozen': int(order == C.ORDER)})
    base = next(r for r in rows if r['order'] == C.ORDER)['mean_ms']
    for r in rows:
        r['ratio_vs_ubdf'] = r['mean_ms'] / base if base > 0 else ''
    return rows


# ------------------------------------------------------------------------------------------------ query terms / cost
def ranks(x):
    """Average ranks (ties share the mean rank)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    i = 0
    xs = x[order]
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    import numpy as np
    ra, rb = ranks(a), ranks(b)
    if len(ra) < 2 or ra.std() == 0 or rb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def read_pt_counts(path, num_terms):
    import numpy as np
    n = np.zeros(num_terms, dtype=np.int64)
    header = read_pt_header(path)
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            a = line.split('\t')
            n[int(a[0])] = int(a[1])
    return int(header['N']), n


def query_term_sets(cfg, set_):
    """Normalized query term-id sets (vocabulary mapping, dedup, positive weights) of a query file, in file order.
    The vocabulary is the base index's own `.vocab`; query files come from `cfg.query_root` (default: the repository)."""
    import numpy as np
    fmt, queries, qids = C.QUERY_SETS[cfg.model][set_]
    base = Path(cfg.query_root or cfg.root)
    if fmt == 'splade-bin':
        raw = (base / queries).read_bytes()
        ids = C.query_file_qids(cfg.model, set_, cfg.query_root)
        n = struct.unpack_from('<I', raw, 0)[0]
        if n != len(ids):
            raise ValueError(f'{queries}: {n} vectors for {len(ids)} qids')
        pos, out = 4, []
        for i in range(n):
            nnz = struct.unpack_from('<I', raw, pos)[0]
            comps = np.frombuffer(raw, dtype='<u4', count=nnz, offset=pos + 4)
            w = np.frombuffer(raw, dtype='<f4', count=nnz, offset=pos + 4 + 4 * nnz)
            out.append((ids[i], sorted(set(int(c) for c, x in zip(comps, w) if x > 0))))
            pos += 4 + 8 * nnz
        return out
    vocab = {t: i for i, t in enumerate(cfg.vocab.read_text(encoding='utf-8').split('\n')[:-1])}
    p = base / queries
    opener = gzip.open if p.suffix == '.gz' else open
    out = []
    with opener(p, 'rt', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            q, _, text = line.rstrip('\n').partition('\t')
            out.append((q, sorted({vocab[t] for t in text.split() if t in vocab})))
    return out


class QueryTerms:
    """A roster's normalized term sets as CSR arrays: Cost(q) = Σ_{t∈q} df_t for EVERY query, empty queries included."""

    def __init__(self, term_sets, roster_ids):
        import numpy as np
        by = dict(term_sets)
        missing = [q for q in roster_ids if q not in by]
        if missing:
            raise ValueError(f'{len(missing)} roster qids have no query vector (first {missing[:3]})')
        self.qids = list(roster_ids)
        lens = [len(by[q]) for q in self.qids]
        self.ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.terms = np.fromiter((t for q in self.qids for t in by[q]), dtype=np.int64, count=int(self.ptr[-1]))

    def cost(self, df):
        import numpy as np
        cs = np.concatenate([[0], np.cumsum(np.asarray(df)[self.terms], dtype=np.int64)])
        return cs[self.ptr[1:]] - cs[self.ptr[:-1]]


def cost_summary(vals):
    vals = [int(v) for v in vals]
    return {'n': len(vals), 'mean': mean(vals), 'median': percentile(vals, 50), 'p95': percentile(vals, 95)}


def cost_tables(cfg, arts, specs, metas, lex, n_t, qterms, judged, partial, cost_original=None):
    """cost.tsv rows: Cost(q) from every artifact's df table over each full roster (+ judged-only, labeled), the held-out
    train_tune5k cost, cross-checks against the engine's `orig_cost` (per qid) and the recorded retained cost."""
    rows = []
    for a in arts:
        df = lex[a][0]
        cexp = C.expected_cost_integer(df, n_t)
        rec = metas[a]['prune']['retained_cost'] if a != C.BASE_ID else metas[a].get('cumulative', {}).get('cost_original')
        if a != C.BASE_ID and int(rec) != cexp:
            raise ValueError(f'{a}: Σ_t (n_t+1)·df_t = {cexp} differs from the record retained_cost {rec}')
        if a == C.BASE_ID and cost_original is not None and int(cost_original) != cexp:
            raise ValueError(f'the base: Σ_t (n_t+1)·df_t = {cexp} differs from the artifacts\' recorded cost_original {cost_original}')
        row = {'artifact': a, 'pipeline': specs[a]['pipeline'], 'arm': specs[a]['arm'], 'rho': specs[a]['rho'],
               'C_train_pt': cexp, 'expected_cost_train_pt_smoothed': cexp / (cfg.n_train + 1)}
        for s in list(C.SETS) + ['train']:
            qt = qterms[s]
            cost = qt.cost(df)
            full = cost_summary(cost)
            for k2, v in full.items():
                row[f'{s}_{k2}_full'] = v
            if s in judged:
                idx = {q: i for i, q in enumerate(qt.qids)}
                jc = [cost[idx[q]] for q in judged[s] if q in idx]
                for k2, v in cost_summary(jc).items():
                    row[f'{s}_{k2}_judged_only'] = v
            if s != 'train':
                eng = cfg.quality_perquery(a, s)
                if eng.is_file():
                    orig = {r['qid']: int(r['orig_cost']) for r in read_perquery(eng)}
                    bad = [q for i, q in enumerate(qt.qids) if orig.get(q) != int(cost[i])]
                    if bad or set(orig) != set(qt.qids):
                        raise ValueError(f'{a}/{s}: df-table cost differs from the engine orig_cost for {len(bad)} qids (first {bad[:3]})')
                    row[f'{s}_engine_cost_checked'] = len(orig)
        rows.append(row)
    base = next(r for r in rows if r['artifact'] == C.BASE_ID)
    for r in rows:
        for s in list(C.SETS) + ['train']:
            r[f'{s}_mean_ratio_to_unpruned'] = r[f'{s}_mean_full'] / base[f'{s}_mean_full'] if base[f'{s}_mean_full'] else ''
    return rows


# ------------------------------------------------------------------------------------------------ diagnostics
def keep_mask(pi, h, t, d, ks):
    """Postings with key (pi, h, t, d) above K* (the exact comparison of scripts/phase4_check_keep.py)."""
    import numpy as np
    if ks is None:
        return np.ones(len(pi), dtype=bool)
    ks_pi, ks_h, ks_t, ks_d = ks
    return (pi > ks_pi) | ((pi == ks_pi) & ((h > ks_h) | ((h == ks_h) & ((t > ks_t) | ((t == ks_t) & (d > ks_d))))))


def relevant_candidates(rinv, qt_dev, positives):
    """Dev Small positive (qid, pid) pairs -> their query-term postings in the UNPRUNED rinv: arrays (pair index, term, pid,
    f32 weight) of the matching postings, found by binary search in each term's ascending docid list."""
    import numpy as np
    K = _load('phase4_check_keep')
    nd, nt, npost, offsets, docids, weights = K.rinv_arrays(rinv)
    terms_of = dict(qt_dev)
    pairs = [(q, int(p)) for q, ps in positives.items() if q in terms_of for p in ps]
    pi_l, t_l, p_l = [], [], []
    for i, (q, p) in enumerate(pairs):
        ts = terms_of[q]
        pi_l.extend([i] * len(ts))
        t_l.extend(ts)
        p_l.extend([p] * len(ts))
    pi_a, t_a, p_a = (np.asarray(x, dtype=np.int64) for x in (pi_l, t_l, p_l))
    order = np.argsort(t_a, kind='stable')
    pi_a, t_a, p_a = pi_a[order], t_a[order], p_a[order]
    keep_i, keep_w = [], []
    bounds = np.flatnonzero(np.diff(t_a)) + 1 if len(t_a) else np.zeros(0, dtype=np.int64)
    for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(t_a)]])):
        if hi <= lo:
            continue
        t = int(t_a[lo])
        a0, a1 = int(offsets[t]), int(offsets[t + 1])
        ds = docids[a0:a1]
        if a1 == a0:
            continue
        pos = np.searchsorted(ds, p_a[lo:hi])
        ok = pos < (a1 - a0)
        ok[ok] = ds[pos[ok]] == p_a[lo:hi][ok]
        sel = np.flatnonzero(ok)
        keep_i.append(lo + sel)
        keep_w.append(weights[a0 + pos[sel]])
    idx = np.concatenate(keep_i) if keep_i else np.zeros(0, dtype=np.int64)
    w = np.concatenate(keep_w) if keep_w else np.zeros(0, dtype=np.float32)
    return {'n_pairs': len(pairs), 'pair': pi_a[idx], 't': t_a[idx].astype(np.uint64), 'd': p_a[idx].astype(np.uint64), 'w': w,
            'offsets': offsets, 'npost': npost, 'nt': nt}


def retention_from_keep(cand, keep):
    """Retention of the relevant pairs under a keep mask over `cand`'s query-term postings. The denominators are named:
    positive pairs (every Dev Small positive (qid, pid)), matched pairs (those with >= 1 query-term posting in the unpruned
    index) and query-term postings (the postings the pairs match)."""
    import numpy as np
    n_pairs = cand['n_pairs']
    matched = np.bincount(cand['pair'], minlength=n_pairs)
    kept = np.bincount(cand['pair'], weights=keep.astype(np.float64), minlength=n_pairs)
    with_match = matched > 0
    return {'rel_pairs': n_pairs, 'rel_pairs_no_match': int((~with_match).sum()), 'rel_pairs_with_match': int(with_match.sum()),
            'rel_den_positive_pairs': n_pairs, 'rel_den_matched_pairs': int(with_match.sum()),
            'rel_den_query_term_postings': int(matched.sum()),
            'rel_pairs_all_retained_share': float((kept[with_match] == matched[with_match]).mean()) if with_match.any() else '',
            'rel_posting_retained_share': float(kept.sum() / matched.sum()) if matched.sum() else ''}


def retention_stats(cand, f_all, seed, ks):
    """Share of relevant pairs with every original query-term posting retained, and the retained share of the postings."""
    import numpy as np
    K = _load('phase4_check_keep')
    pi = cand['w'].astype(np.float64) * f_all[cand['t'].astype(np.int64)]
    h = K.mix64(np.uint64(seed) ^ ((cand['t'] << np.uint64(32)) | cand['d']))
    return retention_from_keep(cand, keep_mask(pi, h, cand['t'], cand['d'], ks))


def decoded_keep(lsr, lsx, cand, df_src, batch_postings=10_000_000):
    """Keep mask over `cand`'s query-term postings read from the DECODED artifact (`lsr lsx dump-terms --binary`), restricted
    to the terms the relevant pairs need: used where no closed-form keep rule exists (the `qp` quantize-then-prune pipeline: its
    priorities are computed on the quantized impacts, so the keep set is read from the artifact itself)."""
    import numpy as np
    K = _load('phase4_check_keep')
    need = (cand['t'] << np.uint64(32)) | cand['d']
    kept = np.zeros(len(need), dtype=bool)
    terms = np.unique(cand['t']).astype(np.int64)
    with tempfile.TemporaryDirectory() as tmp:
        for batch in K.batches(terms, df_src, batch_postings):
            at, ad = K.dumped_batch(lsr, str(lsx), batch, tmp)
            sel = np.isin(cand['t'].astype(np.int64), batch)
            kept[sel] = np.isin(need[sel], (at << np.uint64(32)) | ad)
    return kept


def keepset_jaccard(lsr, lsx_a, lsx_b, df_src, batch_postings=10_000_000):
    """|A ∩ B|, |A|, |B| and the Jaccard index of the (term, docid) keep sets of two artifacts, streamed in term batches
    through `lsr lsx dump-terms --binary`."""
    import numpy as np
    K = _load('phase4_check_keep')
    terms = np.flatnonzero(np.asarray(df_src) > 0).astype(np.int64)
    inter = na = nb = 0
    with tempfile.TemporaryDirectory() as tmp:
        for batch in K.batches(terms, df_src, batch_postings):
            at, ad = K.dumped_batch(lsr, str(lsx_a), batch, tmp)
            bt, bd = K.dumped_batch(lsr, str(lsx_b), batch, tmp)
            ka, kb = (at << np.uint64(32)) | ad, (bt << np.uint64(32)) | bd
            inter += int(len(np.intersect1d(ka, kb, assume_unique=True)))
            na += len(ka)
            nb += len(kb)
    union = na + nb - inter
    return {'inter': inter, 'size_a': na, 'size_b': nb, 'jaccard': inter / union if union else float('nan')}


def ub_summary(df_u, mx_u, df, mx, n_t):
    """Upper-bound change per artifact. Emptied lists count as ratio 0 in the `all` columns (their bound disappears);
    the `survivors` columns are the ratio over lists that still have postings (survivor-only: labeled as such)."""
    import numpy as np
    nz = df_u > 0
    ratio_all = np.where(df[nz] > 0, mx[nz] / np.where(mx_u[nz] > 0, mx_u[nz], 1.0), 0.0)
    surv = (df > 0) & nz
    ratio_surv = mx[surv] / mx_u[surv]
    w_all, w_surv = n_t[nz].astype(np.float64), n_t[surv].astype(np.float64)
    out = {'terms_nonempty_unpruned': int(nz.sum()), 'terms_nonempty': int((df > 0).sum()), 'terms_emptied': int((nz & (df == 0)).sum()),
           'emptied_train_pt_nt_share': float(n_t[nz & (df == 0)].sum() / n_t[nz].sum()) if n_t[nz].sum() else ''}
    for tag, r, w in (('all_terms_emptied_as_0', ratio_all, w_all), ('survivors_only', ratio_surv, w_surv)):
        out[f'ub_ratio_{tag}_median'] = float(np.median(r)) if r.size else ''
        out[f'ub_ratio_{tag}_mean'] = float(r.mean()) if r.size else ''
        out[f'ub_ratio_{tag}_p05'] = float(np.percentile(r, 5)) if r.size else ''
        out[f'ub_ratio_{tag}_p95'] = float(np.percentile(r, 95)) if r.size else ''
        out[f'ub_decreased_share_{tag}'] = float((r < 1).mean()) if r.size else ''
        out[f'ub_ratio_weighted_by_train_pt_nt_{tag}'] = float((w * r).sum() / w.sum()) if w.sum() > 0 else ''
    mx_w = n_t.astype(np.float64)
    out['ub_mass_ratio_train_pt_all_terms_emptied_as_0'] = float((mx_w[nz] * mx[nz]).sum() / (mx_w[nz] * mx_u[nz]).sum()) if (mx_w[nz] * mx_u[nz]).sum() > 0 else ''
    return out


def diagnostics(cfg, arts, specs, metas, lex, n_t, qterms_all, partial, positives):
    """diag.tsv (per artifact), coverage.tsv (model level) and keepset_jaccard.tsv (qp vs pf); never used for any choice."""
    import numpy as np
    model = cfg.model
    df_u, mx_u = lex[C.BASE_ID]
    V = len(df_u)
    K = _load('phase4_check_keep')
    qt_dev = [(q, list(map(int, qterms_all['dev'].terms[qterms_all['dev'].ptr[i]:qterms_all['dev'].ptr[i + 1]])))
              for i, q in enumerate(qterms_all['dev'].qids)]
    if not cfg.rinv.is_file() and not partial:
        raise FileNotFoundError(f'{cfg.rinv}: the verified raw .rinv is required for a complete generation (retention and '
                                'Jaccard diagnostics); only --partial may skip them')
    cand = relevant_candidates(cfg.rinv, qt_dev, positives) if cfg.rinv.is_file() else None
    if cand is not None:
        if cand['nt'] != V:
            raise ValueError(f'{cfg.rinv}: {cand["nt"]} terms, the base lexicon has {V}')
        _, n_big, counts, qsum = K.read_pt(cfg.pt, V)
        df_src = np.diff(cand['offsets'])
        if int(df_src.sum()) != int(np.asarray(df_u).sum()):
            raise ValueError('rinv and base lexicon disagree on the posting count')
    rows = []
    sets_terms = {s: qterms_all[s] for s in C.SETS}
    for a in arts:
        df, mx = lex[a]
        df, mx = np.asarray(df, dtype=np.int64), np.asarray(mx, dtype=np.float64)
        if a != C.BASE_ID and int(df.sum()) != metas[a]['prune']['retained']:
            raise ValueError(f'{a}: lexicon posting total differs from the meta record')
        removed = df_u - df
        row = {'artifact': a, 'pipeline': specs[a]['pipeline'], 'arm': specs[a]['arm'], 'rho': specs[a]['rho'],
               **ub_summary(np.asarray(df_u), np.asarray(mx_u, dtype=np.float64), df, mx, n_t),
               'removed_share_nt_le1': float(removed[n_t <= 1].sum() / removed.sum()) if removed.sum() > 0 else ''}
        for s, qt in sets_terms.items():
            newly = (np.asarray(df_u)[qt.terms] > 0) & (df[qt.terms] == 0)
            row[f'{s}_query_terms_newly_empty'] = int(newly.sum())
            cs = np.concatenate([[0], np.cumsum(newly, dtype=np.int64)])
            row[f'{s}_queries_with_newly_empty'] = int(((cs[qt.ptr[1:]] - cs[qt.ptr[:-1]]) > 0).sum())
        if cand is None:
            pass
        elif a == C.BASE_ID:
            row.update(retention_from_keep(cand, np.ones(len(cand['pair']), dtype=bool)))     # nothing removed: share 1
        elif specs[a]['pipeline'] == 'qp':
            # no closed-form keep rule: read the keep set from the DECODED artifact (needed (t, pid) postings only)
            row.update(retention_from_keep(cand, decoded_keep(cfg.lsr, cfg.lsx(a), cand, df_src, cfg.jaccard_batch)))
        else:
            meta = metas[a]['prune']
            ks = meta['k_star']
            ks_key = None if ks is None else (np.frombuffer(int(ks['pi_bits'], 16).to_bytes(8, 'little'), dtype='<f8')[0],
                                              np.uint64(int(ks['h'], 16)), np.uint64(ks['t']), np.uint64(ks['d']))
            f_all = K.factors(meta['arm'], n_big, counts, qsum, df_src, cand['npost'])
            row.update(retention_stats(cand, f_all, meta['seed'], ks_key))
        if cand is not None and not partial and row.get('rel_pairs_with_match') and row.get('rel_pairs_all_retained_share') in ('', None):
            raise ValueError(f'{a}: blank retention diagnostics in a complete generation')
        rows.append(row)
    dfields = list(dict.fromkeys(k for r in rows for k in r))
    P = lambda r: dict(r, partial=int(partial))
    C.write_tsv(cfg.out_root / 'diag.tsv', dfields + ['partial'], [{k: fmt(v) for k, v in P(r).items()} for r in rows])

    cov = []
    dev_counts = np.bincount(qterms_all['dev'].terms, minlength=V)
    for s in C.SETS:
        occ = qterms_all[s].terms
        n_occ = len(occ)
        cov.append({'set': s, 'queries': len(qterms_all[s].qids), 'term_occurrences': n_occ,
                    'share_nt_le_1': float((n_t[occ] <= 1).sum() / n_occ) if n_occ else '',
                    'share_nt_0': float((n_t[occ] == 0).sum() / n_occ) if n_occ else ''})
    nz = np.asarray(df_u) > 0
    p_tilde = (n_t + 1) / (cfg.n_train + 1)
    sel = (n_t > 0) | (dev_counts > 0)
    cov.append({'set': 'model', 'spearman_ptilde_df': spearman(p_tilde[nz], np.asarray(df_u)[nz]),
                'spearman_trainpt_vs_dev_term_freq': spearman(n_t[sel], dev_counts[sel])})
    cfields = list(dict.fromkeys(k for r in cov for k in r))
    C.write_tsv(cfg.out_root / 'coverage.tsv', cfields + ['partial'], [{k: fmt(v) for k, v in P(r).items()} for r in cov])

    jrows = []
    for arm in ('a0', 'a1'):
        for rho in (50, 20):
            qa, pa = C.artifact_id('qp', arm, rho), C.artifact_id('pf', arm, rho)
            if qa in arts and pa in arts and cand is not None:
                j = keepset_jaccard(cfg.lsr, cfg.lsx(qa), cfg.lsx(pa), df_src, cfg.jaccard_batch)
                jrows.append({'arm': arm, 'rho': rho, 'qp': qa, 'pf': pa, **j})
    if not partial and len(jrows) != 4:
        raise ValueError(f'{model}: a complete generation needs all four keep-set Jaccard rows (a0/a1 x rho 50/20 qp vs pf), have {len(jrows)}')
    C.write_tsv(cfg.out_root / 'keepset_jaccard.tsv', ['arm', 'rho', 'qp', 'pf', 'inter', 'size_a', 'size_b', 'jaccard', 'partial'],
                [{k: fmt(v) for k, v in dict(r, partial=int(partial)).items()} for r in jrows])
    return [str(cfg.out_root / n) for n in ('diag.tsv', 'coverage.tsv', 'keepset_jaccard.tsv')]


# ------------------------------------------------------------------------------------------------ main
def load_stamped_artifacts(cfg, partial, inputs=None):
    """{id: (stamp record, meta)} of every artifact whose stamps are current and consistent with the plan; the base needs
    only its Phase 3 stamp. Missing/stale artifacts are returned in `missing` (an error unless --partial)."""
    plan = C.plan(cfg.model)
    specs = {C.BASE_ID: {'id': C.BASE_ID, 'pipeline': 'u', 'arm': 'U', 'rho': 100, 'kind': 'u', 'prev': None}}
    specs.update({p['id']: p for p in plan})
    order = [C.BASE_ID] + [p['id'] for p in plan]
    stamps, metas, missing = {}, {}, []
    for a in order:
        mp = Path(str(cfg.lsx(a)) + '.meta.json')
        if not mp.is_file() or not cfg.lsx(a).is_file():
            missing.append((a, 'no .lsx/.meta.json'))
            continue
        try:
            rec = cfg.stamp([cfg.lsx(a)], phase3_only=(a == C.BASE_ID))[0]
        except C.StampError as e:
            missing.append((a, f'stamp-check: {e}'))
            continue
        if 'lsx_sha256' not in rec:      # (stamp_check adds it for the base): hash ONLY when the key is missing, never every .lsx again
            rec['lsx_sha256'] = C.sha256_file(cfg.lsx(a))
        if a == C.BASE_ID and inputs is not None:
            bad_v = C.check_base_vocab(rec, inputs)
            if bad_v:
                missing.append((a, '; '.join(bad_v)))
                continue
        if a != C.BASE_ID and rec.get('meta_sha256') != C.sha256_file(mp):
            missing.append((a, 'meta.json is not the file the stamp binds'))
            continue
        stamps[a], metas[a] = rec, read_json(mp)
    hashes = {i: r['lsx_sha256'] for i, r in stamps.items()}
    metas_h = {i: r.get('meta_sha256') for i, r in stamps.items() if r.get('meta_sha256')}
    for a in list(stamps):
        if a == C.BASE_ID:
            continue
        problems = C.check_stamp_plan(stamps[a], specs[a], hashes, metas_h)
        if inputs is not None:
            problems += C.check_inputs_current(stamps[a], inputs)
        if problems and not partial:
            raise ValueError(f'{a}: stamp inconsistent with the plan: {"; ".join(problems)}')
        if problems:
            missing.append((a, '; '.join(problems)))
            del stamps[a], metas[a]
    if missing and not partial:
        raise FileNotFoundError(f'{cfg.model}: {len(missing)} artifacts lack current stamps or metadata (first: {missing[:3]})')
    if C.BASE_ID not in stamps:
        raise FileNotFoundError(f'the Phase 3 base index with a current Phase 3 stamp is required: {missing[:1]}')
    cfgs = {(r.get('config'), r.get('config_sha256')) for a, r in stamps.items() if a != C.BASE_ID}
    if len(cfgs) > 1:
        raise ValueError(f'stamps disagree on the resolved quantization config: {sorted(map(str, cfgs))}')
    return order, specs, stamps, metas


def write_table(cfg, name, fields, rows, partial):
    path = cfg.out_root / f'{name}.tsv'
    C.write_tsv(path, fields + ['partial'], [{k: fmt(v) for k, v in dict(r, partial=int(partial)).items()} for r in rows])
    return path


def base_cost_original(cfg, arts, metas):
    """C = Σ_t (n_t + 1)·df_t of the UNPRUNED index, computed from the BASE lexicon and the pt_counts (never taken from a
    pruned artifact: under `--partial` the stamped set may hold only the base, which used to raise StopIteration). Every
    stamped artifact's recorded `cumulative.cost_original` must agree."""
    base_df, _ = read_lexicon(cfg.lsx(C.BASE_ID))
    _, n_pt = read_pt_counts(cfg.pt, len(base_df))
    cost_original = C.expected_cost_integer(base_df, n_pt)
    for a in arts:
        if a != C.BASE_ID and int(metas[a]['cumulative']['cost_original']) != cost_original:
            raise ValueError(f'{a}: recorded cost_original {metas[a]["cumulative"]["cost_original"]} != Σ_t (n_t+1)·df_t of the base lexicon {cost_original}')
    return cost_original


def aggregate(model, partial=False, diag=True, cfg=None):
    cfg = cfg or Cfg(model)
    refuse_pilot(cfg)
    if partial:
        cfg.out_root = cfg.res_root / 'partial'
    import numpy as np
    ptmeta = cfg.root / C.TRAIN_PT_META
    # the source index and every shared input are hashed ONCE here (the SPLADE .rinv takes ~45 s)
    cfgd = C.config_digest(cfg.root / 'scripts/phase2_configs.json', cfg.root / f'results/phase2/{cfg.model}/configs.jsonl',
                           lsr=cfg.lsr)
    inputs = C.shared_inputs(cfg.rinv, cfg.pt, ptmeta, config=cfgd) if cfg.rinv.is_file() else None
    if inputs is None and not partial:
        raise FileNotFoundError(f'{cfg.rinv}: the raw .rinv the artifacts were verified against is required')
    order, specs, stamps, metas = load_stamped_artifacts(cfg, partial, inputs)
    arts = [a for a in order if a in stamps]
    hashes = {i: r['lsx_sha256'] for i, r in stamps.items()}
    root = cfg.query_root
    written = []

    # ---- pt_counts: header = manifest + model + vocabulary; every artifact built from this very file ----------------
    C.check_pt_counts(cfg.pt, model, cfg.vocab, root=cfg.root)
    pt_hash = C.sha256_file(cfg.pt)
    for a in arts:
        if a != C.BASE_ID and metas[a]['prune']['pt_counts_sha256'] != pt_hash:
            raise ValueError(f'{a}: built from a different pt_counts.tsv')
    cfg.n_train = int(read_pt_header(cfg.pt)['N'])

    # ---- prune / space ----------------------------------------------------------------------------------
    cost_original = base_cost_original(cfg, arts, metas)
    prune_rows, space_rows = [], []
    for a in arts:
        if a == C.BASE_ID:
            m = metas[a]
            P = m['space_report']['postings']
            prune_rows.append({'artifact': a, 'pipeline': 'u', 'arm': 'U', 'rho': 100, 'kind': 'u', 'total_postings': P, 'retained': P,
                               'removed': 0, 'budget': 'none', 'retained_cost': cost_original, 'cost_original': cost_original,
                               'retained_cost_ratio': 1.0, 'pt_codebooks': m.get('fit', {}).get('pt_codebooks', '') if isinstance(m.get('fit'), dict) else ''})
            space_rows.append(space_row(m, a, 'u'))
        else:
            prune_rows.append(prune_row(metas[a], specs[a]))
            space_rows.append(space_row(metas[a], a, specs[a]['kind']))
    check_exact_counts(prune_rows)
    if prune_rows[0]['total_postings'] != next((r['total_postings'] for r in prune_rows[1:]), prune_rows[0]['total_postings']):
        raise ValueError('the base index and the pruned artifacts disagree on the posting count')
    add_byte_ratios(space_rows, specs)
    pf_ = list(dict.fromkeys(k for r in prune_rows for k in r))
    sf_ = list(dict.fromkeys(k for r in space_rows for k in r))
    written += [write_table(cfg, 'prune', pf_, prune_rows, partial), write_table(cfg, 'space', sf_, space_rows, partial)]
    # identity gate: the frozen-fit artifacts must carry the fingerprint recorded by the gate
    gate = cfg.art_root / 'identity-gate.json'
    if gate.is_file():
        cref = next((C.config_of(stamps[a]) for a in arts if a != C.BASE_ID), None)
        g = C.identity_ok(gate, cfg.lsx(C.BASE_ID), cfg.pt, ptmeta, cfg.vocab, inputs, config_ref=cref)
        for a in arts:
            if specs[a]['pipeline'] in ('pf', 'qp') and metas[a]['prune']['fit_fingerprint'] != g['fit_fingerprint']:
                raise ValueError(f'{a}: frozen-fit fingerprint differs from the identity gate record')
    elif not partial:
        raise FileNotFoundError(f'{gate}: the identity gate record is required')

    # ---- lexicons, query terms, rosters ---------------------------------------------------------------------
    lex = {a: read_lexicon(cfg.lsx(a)) for a in arts}
    lex = {a: (d.astype(np.int32), m.astype(np.float32)) for a, (d, m) in lex.items()}
    n_big, n_t = read_pt_counts(cfg.pt, len(lex[C.BASE_ID][0]))
    if n_big != cfg.n_train:
        raise ValueError('pt_counts N changed while aggregating')
    canon = {s: C.roster(model, s, root=root) for s in C.SETS}
    judged = {s: C.qrels_judged(cfg.qrels[s]) for s in C.SETS}
    for s in C.SETS:
        if not set(judged[s]) <= set(canon[s]):
            raise ValueError(f'{s}: judged qids outside the query file roster')
    tsets = {s: query_term_sets(cfg, s) for s in list(C.SETS) + ['train']}
    qterms = {s: QueryTerms(tsets[s], canon[s] if s in canon else C.roster(model, 'train', root=root)) for s in tsets}
    del tsets

    # ---- quality + fidelity + per-query files ----------------------------------------------------------------
    quality_rows = []
    stores = {}
    f32_ok = {}
    bound = {}          # label -> path of every input the verdict rests on (hashed into complete.json)
    bound_runs = {}     # label -> (path, sha256 recorded by the verified done record)
    bound_files = {}    # done label -> {output name: (path, sha256 of the VERIFIED done record)}: complete.json follows them
    ref_sha = {}        # (artifact, set) -> sha256 of its exhaustive run: hashed ONCE (recorded by its verified done record)
    for set_ in C.SETS:
        judged_q = list(judged[set_])
        oracle_run = T.read_run(cfg.oracle_run(set_))
        u_run = T.read_run(cfg.u_run(set_))
        for nm, rr_ in (('oracle', oracle_run), ('base', u_run)):
            if set(rr_) - set(canon[set_]):
                raise ValueError(f'{set_}: the {nm} run has qids outside the query-file roster')
        bound[f'oracle:{set_}'] = cfg.oracle_run(set_)
        bound[f'phase3:{set_}'] = cfg.u_run(set_)
        oracle_lists, u_lists = doc_lists(oracle_run), doc_lists(u_run)
        del oracle_run, u_run
        store = {n: {} for n in ('rr10_ta', 'rr10_te', 'ndcg10_ta', 'ndcg10_te', 'noresult', 'ov10_oracle', 'ov1000_oracle',
                                  'ov10_u', 'ov1000_u', 'ov10_f32p', 'ov1000_f32p')}
        for a in arts:
            rp = cfg.quality_run(a, set_)
            if a == C.BASE_ID:
                if not rp.is_file():
                    raise FileNotFoundError(rp)
                roster = canon[set_]
            else:
                g = cfg.search_group(a, set_, 'exhaustive', 1000)
                if not g['run'].is_file():
                    if partial:
                        continue
                    raise FileNotFoundError(g['run'])
                drec = C.verify_search_done(g['done'], model, set_, a, hashes[a], 'exhaustive', 1000, None, False, None, None,
                                            canon[set_], {n: g[n] for n in ('run', 'report', 'perquery', 'roster')}, root=root)
                bound[f'done:{a}/{set_}/exhaustive.k1000'] = g['done']
                bound_files[f'done:{a}/{set_}/exhaustive.k1000'] = {n: (g[n], drec['outputs'][n]) for n in ('run', 'report', 'perquery', 'roster')}
                ref_sha[(a, set_)] = drec['outputs']['run']
                bound_runs[f'{"run" if set_ == "dev" else "runkeep"}:{set_}/{g["run"].name}'] = (g['run'], drec['outputs']['run'])
                roster = C.read_qid_list(g['roster'])
                if roster != canon[set_]:
                    raise ValueError(f'{g["roster"]}: sidecar roster differs from the query-file roster')
            run, no_result = read_run_checked(rp, set(roster), judged_q, f'{a}/{set_}')
            rr, nd, rec = trec_flags(set_)
            trec = {'trec_rr10': trec_eval_value(cfg.trec_eval, cfg.qrels[set_], rp, rr),
                    'trec_ndcg10': trec_eval_value(cfg.trec_eval, cfg.qrels[set_], rp, nd),
                    'recall1000': trec_eval_value(cfg.trec_eval, cfg.qrels[set_], rp, rec)}
            per = eval_run(run, judged[set_], set_)
            row = summarize_quality(per, set_, trec)
            lists = doc_lists(run)
            del run
            fid = {}
            for k in (10, 1000):
                for name, ref in (('oracle', oracle_lists), ('u', u_lists)):
                    if name == 'u' and a == C.BASE_ID:
                        continue
                    ov = overlap_at(lists, ref, judged_q, k)
                    store[f'ov{k}_{name}'][a] = ov
                    fid[f'ov{k}_{name}'], fid[f'ov{k}_{name}_empty_ref'] = overlap_summary(ov)
            s_ = specs[a]
            twin = a if s_['pipeline'] == 'pq' else (C.artifact_id('pq', s_['arm'], s_['rho']) if s_['pipeline'] == 'pf' else None)
            twin_run = cfg.f32_dir(twin) / f'{set_}.trec' if twin else None
            if twin_run is not None and twin in stamps and twin_run.is_file():
                if twin not in f32_ok:
                    C.verify_f32_done(cfg.f32_dir(twin) / 'f32.done.json', twin, hashes[twin], 1000, cfg.f32_dir(twin),
                                      {s: canon[s] for s in C.SETS}, C.SETS, {s: C.query_binding(model, s, None, root) for s in C.SETS},
                                      metas[twin]['prune'], stamps[twin].get('meta_sha256'))
                    f32_ok[twin] = True
                    bound[f'f32done:{twin}'] = cfg.f32_dir(twin) / 'f32.done.json'
                f32_lists = doc_lists(read_run_checked(twin_run, set(canon[set_]), judged_q, f'{twin}/f32/{set_}')[0])
                for k in (10, 1000):
                    ov = overlap_at(lists, f32_lists, judged_q, k)
                    store[f'ov{k}_f32p'][a] = ov
                    fid[f'ov{k}_f32p'], fid[f'ov{k}_f32p_empty_ref'] = overlap_summary(ov)
                del f32_lists
            else:
                if twin_run is not None and not partial:
                    raise FileNotFoundError(twin_run)
                for k in (10, 1000):
                    fid[f'ov{k}_f32p'] = 'n/a' if s_['pipeline'] in ('qp', 'u') or twin_run is None else 'missing'
            row.update(fid)
            row.update({'artifact': a, 'pipeline': s_['pipeline'], 'arm': s_['arm'], 'rho': s_['rho'], 'set': set_,
                        'n_roster': len(roster), 'tie_metric': 'rr10' if set_ == 'dev' else 'ndcg10'})
            quality_rows.append(row)
            store['rr10_ta'][a] = {q: v['rr_ta'] for q, v in per.items()}
            store['rr10_te'][a] = {q: v['rr_te'] for q, v in per.items()}
            store['ndcg10_ta'][a] = {q: v['nd_ta'] for q, v in per.items()}
            store['ndcg10_te'][a] = {q: v['nd_te'] for q, v in per.items()}
            store['noresult'][a] = {q: v['no_result'] for q, v in per.items()}
            check_noresult_cells(store, a, set_)
        # per-query files first (spec §8): wide TSV, rows = judged topics in qrels order, one column per artifact. Only the
        # significance inputs are tracked (results/); the rest go to artifacts/.
        for name, cols in store.items():
            if not cols:
                continue
            aa = [a for a in arts if a in cols]
            rows = [{'qid': q, **{a: fmt(cols[a].get(q)) for a in aa}} for q in judged_q]
            tracked = f'{set_}.{name}' in TRACKED
            path = (cfg.out_root / 'perquery' if tracked else cfg.agg_pq) / f'{set_}.{name}.tsv.gz'
            C.write_tsv(path, ['qid'] + aa, rows, gz=True)
            if tracked:
                written.append(str(path))
        rpath = cfg.out_root / 'perquery' / f'roster.{set_}.qids'
        C.atomic_write_text(rpath, C.roster_bytes(canon[set_]).decode())
        written.append(str(rpath))
        stores[set_] = store
    qfields = ['artifact', 'pipeline', 'arm', 'rho', 'set', 'n_roster', 'n_judged', 'n_no_results', 'trec_rr10', 'trec_ndcg10', 'recall1000',
               'rr10_te', 'rr10_ta', 'ndcg10_te', 'ndcg10_ta', 'tie_metric', 'rr10_tied_share', 'rr10_truncated', 'ndcg10_tied_share',
               'ndcg10_truncated', 'unjudged10', 'unjudged10_returned_rate', 'unjudged10_returned_topics']
    for name in ('oracle', 'u', 'f32p'):
        for k in (10, 1000):
            qfields += [f'ov{k}_{name}', f'ov{k}_{name}_empty_ref']
    written.append(write_table(cfg, 'quality', qfields, quality_rows, partial))

    # ---- cost: Cost(q) = Σ df_t from every artifact's own df table --------------------------------------------
    cost_rows = cost_tables(cfg, arts, specs, metas, lex, n_t, qterms, judged, partial, cost_original)
    for set_ in C.SETS:    # cost_tables read the Phase 3 exhaustive per-query file of the base (orig_cost cross-check): bound too
        pq_base = cfg.quality_perquery(C.BASE_ID, set_)
        if pq_base.is_file():
            bound[f'phase3pq:{set_}.exhaustive.k1000'] = pq_base
    cfields = list(dict.fromkeys(k for r in cost_rows for k in r))
    written.append(write_table(cfg, 'cost', cfields, cost_rows, partial))

    # ---- equivalence + MaxScore counters ---------------------------------------------------------------------
    eq_rows = []
    for a in arts:
        if a != C.BASE_ID and specs[a]['kind'] not in ('p1', 'p1c'):
            continue
        for set_ in C.SETS:
            for k in (10, 1000):
                if a == C.BASE_ID:
                    base = f'{set_}.{a}.maxscore.{C.ORDER}.k{k}'
                    rp, pp, src = cfg.p3_art / 'reports' / f'{base}.json', cfg.p3_art / 'perquery' / f'{base}.tsv', 'phase3'
                else:
                    g = cfg.search_group(a, set_, 'maxscore', k)
                    rp, pp, src = g['report'], g['perquery'], 'phase4'
                if not rp.is_file():
                    if partial:
                        continue
                    raise FileNotFoundError(rp)
                if a != C.BASE_ID:
                    ref = cfg.quality_run(a, set_)
                    if (a, set_) not in ref_sha:           # (--partial skipped the quality loop for it): still hashed once, here
                        ref_sha[(a, set_)] = C.sha256_file(ref)
                    drec = C.verify_search_done(g['done'], model, set_, a, hashes[a], 'maxscore', k, C.ORDER, True, None, ref, canon[set_],
                                                {n: g[n] for n in ('report', 'perquery', 'roster')}, root=root, ref_sha256=ref_sha[(a, set_)])
                    bound[f'done:{a}/{set_}/maxscore.k{k}'] = g['done']
                    bound_files[f'done:{a}/{set_}/maxscore.k{k}'] = {n: (g[n], drec['outputs'][n]) for n in ('report', 'perquery', 'roster')}
                else:
                    bound[f'phase3:{set_}.maxscore.k{k}'] = rp
                    bound[f'phase3pq:{set_}.maxscore.k{k}'] = pp        # the per-query file read below (scale_exp) is bound too
                eq_rows.append(equiv_row(read_json(rp), read_perquery(pp), a, set_, k, src))
    efields = list(dict.fromkeys(k for r in eq_rows for k in r))
    written.append(write_table(cfg, 'equiv', efields, eq_rows, partial))

    # ---- latency + order sensitivity ---------------------------------------------------------------------------
    lat, attempts, order_rows = latency_tables(cfg, stamps, partial, bound)
    lfields = ['session', 'valid', 'k', 'rho', 'arm', 'artifact', 'attempt', 'seed', 'session_id', 'query_set', 'num_queries', 'run1_mean_ms',
               'run2_mean_ms', 'mean_ms', 'median_ms', 'p95_ms', 'p99_ms', 'mirror_rel_diff', 'mirror_flag', 'ratio_vs_a0', 'ratio_vs_U',
               'rss_mib', 'anchor_start_ms', 'anchor_end_ms', 'anchor_drift', 'order']
    written.append(write_table(cfg, 'latency', lfields, lat, partial))
    written.append(write_table(cfg, 'latency_attempts', ['session', 'kind', 'k', 'rho', 'attempt', 'status', 'cause', 'anchor_drift', 'reason', 'valid_now'], attempts, partial))
    written.append(write_table(cfg, 'order_sensitivity', ['session', 'k', 'artifact', 'order', 'frozen', 'run1_mean_ms', 'run2_mean_ms', 'mean_ms', 'median_ms',
                                                         'p95_ms', 'mirror_rel_diff', 'ratio_vs_ubdf', 'seed', 'permutation'], order_rows, partial))

    # ---- diagnostics -----------------------------------------------------------------------------------------
    if diag:
        positives = {}
        for q, rel in judged['dev'].items():
            ps = [d for d, g in rel.items() if g >= 1]
            if ps:
                positives[q] = ps
        written += diagnostics(cfg, arts, specs, metas, lex, n_t, qterms, partial, positives)
    print(f'{model}: {len(prune_rows)} artifacts, {len(quality_rows)} quality rows, {len(eq_rows)} equivalence rows, {len(lat)} latency rows')

    # ---- completion manifest: LAST, only for a complete (non-partial) generation ---------------------------------
    if not partial:
        if not diag:
            raise ValueError('a complete generation needs the diagnostics (drop --no-diag)')
        files = {str(Path(p).relative_to(cfg.res_root)): C.sha256_file(p) for p in written}
        for p in (cfg.pt, cfg.timing_path):
            files[str(p.relative_to(cfg.res_root))] = C.sha256_file(p)
        bound['identity-gate'] = gate
        bound['pt_counts'] = cfg.pt
        bind_query_inputs(cfg, bound)
        bound_inputs = C.hash_inputs(bound, cfg.root)
        for lab, outs in sorted(bound_files.items()):       # the files each verified done record names (check_complete follows them)
            bound_inputs[lab]['files'] = {n: {'path': C.rel_to_root(p_, cfg.root), 'sha256': h_} for n, (p_, h_) in sorted(outs.items())}
        for lab, (rp_, h_) in sorted(bound_runs.items()):
            bound_inputs[lab] = {'path': C.rel_to_root(rp_, cfg.root), 'sha256': h_}   # hash of the VERIFIED done record
        extra = {'pt_counts_sha256': pt_hash, 'artifacts': {a: {'lsx_sha256': stamps[a]['lsx_sha256'], 'meta_sha256': stamps[a].get('meta_sha256')} for a in arts},
                 'n_artifacts': len(arts)}
        c = C.build_complete(model, files, {s: C.sha256_file(cfg.qrels[s]) for s in C.SETS}, extra, bound_inputs)
        C.recheck_identities(stamps, require=False)      # sealed only while every file under the stamps is the one they hashed (R4-03)
        C.atomic_write_json(cfg.res_root / 'complete.json', c)
        print(f'{model}: completion manifest {c["generation"][:12]} ({len(files)} files)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models', nargs='*', choices=C.MODELS)
    ap.add_argument('--partial', action='store_true', help='explicitly incomplete plumbing check; writes ONLY to results/phase4/<m>/partial/, tables carry partial=1, no manifest')
    ap.add_argument('--no-diag', action='store_true', help='skip the diagnostics (numpy-heavy; a complete generation requires them)')
    a = ap.parse_args()
    if not a.models:
        ap.error('at least one model required')
    for m in a.models:
        aggregate(m, a.partial, not a.no_diag)


if __name__ == '__main__':
    main()
