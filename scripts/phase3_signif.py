#!/usr/bin/env python3
"""Compute paired tie-aware randomization tests from the compressed-index exhaustive runs.

Inputs: runs/phase3/<model>/<set> and benchmark qrels. Output: atomic
results/phase3/significance.tsv. Tests use 10,000 two-sided permutations, seed 13.
"""
import argparse
import importlib.util
import os
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent

def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

A = load('phase3_aggregate'); S = load('phase2_signif'); T = A.T


def per_query(model, set_, artifact):
    path = Path(os.getenv('RUN_ROOT','runs/phase3'), model, set_, artifact + '.exhaustive.k1000.trec')
    run = T.read_run(path); qrels = T.read_qrels(A.QRELS[set_])
    judged = qrels
    if not judged: raise ValueError(f'no judged queries: {path}')
    return {q: (T.rr_metrics(run.get(q, []), {d for d,g in rel.items() if g > 0}) if set_ == 'dev'
                else T.ndcg_metrics(run.get(q, []), rel))[1] for q,rel in judged.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('models', nargs='*', choices=list(A.ORACLE)); ap.add_argument('--self-test', action='store_true'); args=ap.parse_args()
    if args.self_test:
        assert S.randomization_p([1.,-0.2,0.], 10000, 13) == S.randomization_p([1.,-0.2,0.], 10000, 13)
        assert S.randomization_p([0.,0.], 10000, 13) == (1.,0)
        print('self-test passed'); return
    if not args.models: ap.error('at least one model required')
    rows=[]
    for model in args.models:
        pairs = [(f'{c}.B128.fx','lin-raw-b8.B128.fx') for c in ('lin-raw-b4','lin-pt-b4','kmeans-pt-p2-b4')]
        if model != 'bm25':
            for family in ('lin-pt','kmeans-pt-p2'):
                for low in (3,4):
                    for comp in (low,low+1): pairs.append((f'clipB-{family}-b{low}-f64.B128.fx',f'{family}-b{comp}.B128.fx'))
        for set_ in A.QRELS:
            cache={}
            for config,baseline in pairs:
                for name in (config,baseline):
                    if name not in cache: cache[name]=per_query(model,set_,name)
                x,y=cache[config],cache[baseline]
                if set(x)!=set(y): raise ValueError(f'{model}/{set_}: qid roster mismatch')
                qids=sorted(x); diffs=[x[q]-y[q] for q in qids]
                p,nz=S.randomization_p(diffs,10000,13)
                rows.append({'model':model,'set':set_,'config':config,'vs':baseline,'metric':'rr10' if set_=='dev' else 'ndcg10',
                             'n':len(qids),'nonzero':nz,'mean_config':sum(x.values())/len(x),'mean_vs':sum(y.values())/len(y),
                             'mean_diff':sum(diffs)/len(diffs),'p_value':p,'permutations':10000,'seed':13,'note':'low power' if set_!='dev' else ''})
    dest=Path(os.getenv('RESULTS_ROOT','results/phase3'))/'significance.tsv'
    if dest.exists():
        with dest.open(newline='') as f: rows = [r for r in csv.DictReader(f, delimiter='\t') if r['model'] not in args.models] + rows
    A.write(dest,['model','set','config','vs','metric','n','nonzero','mean_config','mean_vs','mean_diff','p_value','permutations','seed','note'],rows)
    print(f'wrote {len(rows)} tests')

if __name__ == '__main__': main()
