#!/usr/bin/env python3
"""Aggregate the compressed-index (LSX) reports and runs into atomic TSV summaries.

Inputs: indexes/lsx, runs/phase3, artifacts/phase3, the quantization sweep's runs/configs and
qrels. Outputs: results/phase3/<model>/{space,quality,equiv,latency,clip}.tsv.
Use --partial for explicitly incomplete plumbing checks; default requires full runs.
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('phase2_tieaware', ROOT / 'phase2_tieaware.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
QRELS = {'dev': 'data/msmarco/qrels.dev.small.tsv', 'dl19': 'data/trec-dl/2019qrels-pass.txt', 'dl20': 'data/trec-dl/2020qrels-pass.txt'}
ORACLE = {'bm25': 'bm25-k1_0.9-b_0.4', 'deepimpact': 'deepimpact', 'splade': 'splade-v3'}
COMP = ('docids', 'impacts', 'directory', 'lexicon', 'cb_map', 'codebooks', 'header', 'vocab', 'total')


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter='\t', extrasaction='ignore', lineterminator='\n')
            w.writeheader(); w.writerows(rows)
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def overlap(a, b, k):
    scores = [len({d for _, d in a.get(q, [])[:k]} & {d for _, d in docs[:k]}) / len(docs[:k])
              for q, docs in b.items() if docs[:k]]
    if not scores: raise ValueError('empty oracle')
    return sum(scores) / len(scores)


def te(qrels, run, flags):
    p = subprocess.run(['/usr/local/bin/trec_eval', *flags, str(qrels), str(run)], check=True, text=True, capture_output=True)
    lines = [line.split() for line in p.stdout.splitlines() if line.split() and line.split()[1] == 'all']
    if len(lines) != 1: raise ValueError('missing trec_eval all row')
    return float(lines[0][2])


def pilot_roster(set_):
    """Qids a `-pilot` run was restricted to (it must be scored on that roster only, never on
    the full qrels, or its metrics would be deflated by the queries it never ran)."""
    if set_ == 'dev':
        path = Path(os.getenv('LATENCY_QIDS', 'results/phase3/dev_latency1k.qids'))
    elif set_ in ('dl19', 'dl20'):
        return None  # the DL pilot runs use all queries
    else:
        path = Path(os.getenv('ART_ROOT', 'artifacts/phase3')) / 'train-pilot.qids'
    ids = {line.strip() for line in path.read_text().splitlines() if line.strip()}
    if not ids: raise ValueError(f'{path}: empty pilot roster')
    return ids


def quality(model, set_, path):
    config = path.name.split('.B', 1)[0]
    qrels_path = Path(QRELS[set_]); qrels = T.read_qrels(qrels_path); run = T.read_run(path)
    roster = pilot_roster(set_) if '-pilot' in path.name else None
    judged = {q: v for q, v in qrels.items() if roster is None or q in roster}
    if not judged: raise ValueError(f'{path}: no judged queries')
    oracle_name = f'{ORACLE[model]}.{set_}.trec' if model == 'bm25' else f'{ORACLE[model]}.f32.{set_}.trec'
    ref = T.read_run(Path('runs') / oracle_name)
    phase2_path = Path('runs/phase2') / model / set_ / f'{config}.trec'
    phase2 = T.read_run(phase2_path) if phase2_path.exists() else None
    ref = {q: ref.get(q, []) for q in judged}
    phase2 = {q: phase2.get(q, []) for q in judged} if phase2 is not None else None
    run = {q: run.get(q, []) for q in judged}
    vals = [T.rr_metrics(run.get(q, []), {d for d, g in v.items() if g > 0}) if set_ == 'dev' else T.ndcg_metrics(run.get(q, []), v) for q, v in judged.items()]
    # qrels are filtered to this run's roster; -c then includes all judged roster topics.
    with tempfile.NamedTemporaryFile('w', encoding='utf-8') as tmp:
        with qrels_path.open(encoding='utf-8') as f:
            for line in f:
                a = line.split()
                if a and (roster is None or a[0] in roster): tmp.write(line)
        tmp.flush()
        rr = ['-c', '-M', '10', '-m', 'recip_rank']
        rec = ['-c', '-m', 'recall.1000']
        if set_ != 'dev': rr[1:1] = ['-l', '2']; rec[1:1] = ['-l', '2']
        row = {'mrr10': te(tmp.name, path, rr), 'recall1000': te(tmp.name, path, rec)}
        if set_ != 'dev': row['ndcg10'] = te(tmp.name, path, ['-c', '-m', 'ndcg_cut.10'])
    pilot = '-pilot' in path.name
    row.update({'artifact': path.name.removesuffix('.trec').removesuffix('-pilot').removesuffix('.exhaustive.k1000') + ('-pilot' if pilot else ''), 'set': set_, 'n_judged': len(judged),
                'tie_metric': 'rr10' if set_ == 'dev' else 'ndcg10', 'tie_aware': sum(x[1] for x in vals)/len(vals),
                'tied_share': sum(x[2] for x in vals)/len(vals), 'truncated_count': sum(x[3] for x in vals),
                'unjudged10': sum(sum(d not in v for _, d in run.get(q, [])[:10]) / 10 for q,v in judged.items())/len(judged) if set_ != 'dev' else '',
                'ov10_f32': overlap(run, ref, 10), 'ov1000_f32': overlap(run, ref, 1000),
                'identical10_phase2': sum([d for _,d in run[q][:10]] == [d for _,d in phase2[q][:10]] for q in run)/len(run) if phase2 else '',
                'ov10_phase2': overlap(run, phase2, 10) if phase2 else '', 'ov1000_phase2': overlap(run, phase2, 1000) if phase2 else ''})
    return row


def aggregate(model, partial):
    metas = sorted(Path(os.getenv('LSX_ROOT','indexes/lsx'), model).glob('*.lsx.meta.json'))
    if not metas: raise FileNotFoundError(f'{model}: no metadata')
    p2 = {r['id']: r for r in (json.loads(line) for line in Path('results/phase2', model, 'configs.jsonl').read_text().splitlines())}
    space, clips = [], []
    seen_space = {}
    for path in metas:
        m = json.loads(path.read_text()); config = m['config']['id']; block = m['block']; posts = m['space_report']['postings']
        for item in ([m['written']] if m.get('written') else []) + m.get('counted', []):
            pack = item['packing']; actual = item['measured']; phase2 = p2[config]['space']['bytes'] if m.get('setting') != 'B' and block == 128 and config in p2 else None
            suffix = 'fixed' if pack == 'fx' else 'adaptive'
            expected = {c: phase2.get(c + '_' + suffix, phase2.get(c)) for c in COMP} if phase2 else None
            row = {'artifact': m.get('artifact_id', f'{config}.B{block}.{pack}') if m.get('setting') == 'B' else f'{config}.B{block}.{pack}', 'postings': posts, **actual,
                   'bits_per_posting': 8 * actual['total'] / posts, 'match_space_report': actual == ({c: m['space_report']['bytes'].get(c + ('_fixed' if pack == 'fx' else '_adaptive'), m['space_report']['bytes'].get(c)) for c in COMP}) if m.get('setting') == 'B' else (actual == item['space_report'] if 'space_report' in item else ''),
                   'match_phase2': actual == expected if expected else ''}
            key = row['artifact']
            if key in seen_space and seen_space[key] != row:
                raise ValueError(f'{path}: inconsistent duplicate space record for {key}')
            if key not in seen_space:
                seen_space[key] = row
                space.append(row)

    runs = sorted(Path(os.getenv('RUN_ROOT','runs/phase3'), model).glob('*/*.exhaustive.k1000*.trec'))
    runs = [p for p in runs if p.parent.name in QRELS and (partial or '-pilot' not in p.name)]
    if not runs and not partial: raise FileNotFoundError(f'{model}: no exhaustive runs')
    if not partial:
        configs = ['lin-raw-b8','lin-raw-b4','lin-pt-b4','kmeans-pt-p2-b4']
        if model != 'bm25': configs += ['lin-pt-b3','lin-pt-b5','kmeans-pt-p2-b3','kmeans-pt-p2-b5']
        for c in configs:
            for s in QRELS:
                path = Path(os.getenv('RUN_ROOT','runs/phase3'),model,s,f'{c}.B128.fx.exhaustive.k1000.trec')
                if not path.is_file(): raise FileNotFoundError(path)
    quality_rows = [quality(model, p.parent.name, p) for p in runs]
    eq, latency = [], []
    reports = Path(os.getenv('ART_ROOT','artifacts/phase3'),model,'reports')
    for path in sorted(reports.glob('*.maxscore.*.json')):
        m = json.loads(path.read_text()); e = m.get('equivalence')
        if not e: raise ValueError(f'{path}: missing equivalence')
        eq.append({'report': path.name, **e})
        if e['mismatches']: raise ValueError(f'{path}: mismatches')
    for path in sorted(Path(os.getenv('ART_ROOT','artifacts/phase3'),model,'bench').glob('*.json')):
        if not any(f'.{marker.stem}.' in path.name for marker in path.parent.glob('*.VALID')): continue
        m = json.loads(path.read_text())
        for i, p in enumerate(m['passes'], 1):
            latency.append({'report': path.name, 'pass': i, **p, 'pass_mean_spread_rel': m['pass_mean_spread_rel'],
                            'pass_mean_cv': m['pass_mean_cv'], 'serving_peak_rss_bytes': m['serving_peak_rss_bytes'],
                            **{f'counter_{k}':v for k,v in (m.get('counters') or {}).items()}})
    if not partial and (not eq or not latency):
        raise ValueError(f'{model}: equivalence or latency reports missing')
    # Join sidecar metadata to matching reports using their declared paths, not names.
    for path in sorted(Path(os.getenv('LSX_ROOT','indexes/lsx'), model).glob('*.hi.meta.json')):
        meta = json.loads(path.read_text()); c = meta['clip']; hi = str(path)[:-10]
        artifact = meta['artifact_id']; base_name = Path(meta['base']['path']).name.removesuffix('.lsx')
        base_space = next((r for r in space if r['artifact'] == base_name), None)
        relevant = []
        for folder in ('reports', 'bench'):
            for rp in sorted(Path(os.getenv('ART_ROOT','artifacts/phase3'),model,folder).glob('*.json')):
                report = json.loads(rp.read_text())
                if report.get('hi') and Path(report['hi']).name == Path(hi).name: relevant.append((rp,report))
        for rp, report in relevant or [(None,{})]:
            counters = report.get('counters') or {}
            row = {'artifact':artifact, 'base':base_name, 'report':rp.name if rp else '', 'mode':meta['setting'],
                   **c, 'order':report.get('order',''), 'k':report.get('k',''), 'prime':report.get('prime',''),
                   'cursors_per_query':counters.get('cursors',''), 'query_clipped_terms':counters.get('clipped_terms',''),
                   'query_high_postings':counters.get('high_postings',''),
                   'total_bits_per_posting': 8 * (base_space['total'] + c['sidecar_bytes']) / c['base_postings'] if base_space and c['base_postings'] else '',
                   'query_ub_ratio_median':(report.get('clip') or {}).get('ub_ratio_median',''),
                   'query_ub_ratio_mean':(report.get('clip') or {}).get('ub_ratio_mean','')}
            if rp and rp.parent.name == 'bench':
                # Only complete ABBA blocks from a valid session may produce speedups.
                match = re.search(r'\.(clip[AB]-[^.]+-\d{8}T\d{6}-\d+)\.(clip[AB]-.*)-(a|b)([12])\.json$', rp.name)
                if not match or not (rp.parent / (match.group(1) + '.VALID')).exists(): continue
                session, block = match.group(1), match.group(2)
                if match.group(3, 4) != (('b', '1') if meta['setting'] == 'A' else ('a', '1')): continue
                arms = {}
                for arm in ('a1','a2','b1','b2'):
                    files = list(rp.parent.glob(f'*.{session}.{block}-{arm}.json'))
                    if len(files) != 1: raise ValueError(f'incomplete ABBA block {session}/{block}')
                    arms[arm] = json.loads(files[0].read_text())
                avg = lambda r: sum(p['mean_ms'] for p in r['passes']) / len(r['passes'])
                # Setting A has clipped B arms; setting B has clipped A arms.
                basearms, cliparms = (('a1','a2'),('b1','b2')) if meta['setting'] == 'A' else (('b1','b2'),('a1','a2'))
                row['speedup_vs_unclipped'] = sum(avg(arms[x]) for x in basearms) / sum(avg(arms[x]) for x in cliparms)
                row['baseline_report'] = session + '.' + block
            clips.append(row)
    out = Path(os.getenv('RESULTS_ROOT','results/phase3'),model)
    if partial:
        print(f'WARNING: {model} summaries are explicitly partial')
    for rows in (space, quality_rows, eq, latency, clips):
        for row in rows: row['partial'] = int(partial)
    write(out/'space.tsv', ['artifact','postings',*COMP,'bits_per_posting','match_space_report','match_phase2','partial'],space)
    write(out/'quality.tsv', ['artifact','set','n_judged','mrr10','ndcg10','recall1000','tie_metric','tie_aware','tied_share','truncated_count','unjudged10','ov10_f32','ov1000_f32','identical10_phase2','ov10_phase2','ov1000_phase2','partial'],quality_rows)
    write(out/'equiv.tsv', ['report','checked','mismatches','partial'],eq)
    fields = ['report','pass','abba_arm','mean_ms','median_ms','p95_ms','p99_ms','pass_mean_spread_rel','pass_mean_cv','serving_peak_rss_bytes']
    fields += sorted({k for r in latency for k in r if k.startswith('counter_')}) + ['partial']
    write(out/'latency.tsv',fields,latency)
    write(out/'clip.tsv', ['artifact','base','report','mode','p','l_min','num_terms','eligible_lists','eligible_postings','clipped','degenerate','degenerate_postings','clipped_list_postings','base_postings','high_postings','high_share_of_base','high_share_of_clipped_lists','sidecar_bytes','sidecar_bits_per_posting','total_bits_per_posting','ub_ratio_median','ub_ratio_mean','overshoot_postings','overshoot_terms','overshoot_share_of_clipped_lists','order','k','prime','cursors_per_query','query_clipped_terms','query_high_postings','query_ub_ratio_median','query_ub_ratio_mean','speedup_vs_unclipped','baseline_report','partial'],clips)
    print(f'{model}: {len(space)} space, {len(quality_rows)} quality, {len(eq)} equivalence, {len(latency)} latency rows')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('models', nargs='*', choices=list(ORACLE)); p.add_argument('--partial', action='store_true'); p.add_argument('--self-test', action='store_true'); a=p.parse_args()
    if a.self_test:
        x={'q': [(3.,'a'),(2.,'b')]}; assert overlap(x,x,10)==1.0
        assert overlap({'q': []}, x, 10)==0.0
        assert abs(T.rr_metrics([(1.,'a'),(1.,'b'),(0.,'c')], {'a'})[1] - .75) < 1e-12
        print('self-test passed'); return
    if not a.models: p.error('at least one model required')
    for model in a.models: aggregate(model,a.partial)

if __name__ == '__main__': main()
