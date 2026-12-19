"""A throw-away pseudo-repository for driving `scripts/phase4_run.sh` with the stub `lsr` (never touches the real repo).

`make_sandbox(dir)` copies the static-pruning scripts, writes a miniature deepimpact workspace (query files, manifest, base index with
verification stamp) and returns the sandbox root; `drive(root, model, stages, **env)` runs the driver there.
"""
import gzip
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO = SCRIPTS.parent
BASE = 'kmeans-pt-p2-b4.B128.fx'
PY = str(REPO / '.venv/bin/python') if (REPO / '.venv/bin/python').exists() else sys.executable


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


KEEP_STUB = '''#!/usr/bin/env python3
"""Stub of phase4_check_keep.py for the driver sandbox: writes the record the driver validates (OK; SKIP for qp)."""
import argparse, hashlib, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument('--lsx'); ap.add_argument('--rinv'); ap.add_argument('--pt'); ap.add_argument('--lsr'); ap.add_argument('--out')
ap.add_argument('--all-terms', action='store_true')
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
rec = json.load(open(a.lsx + '.prune-verified.json'))
pipeline = os.path.basename(a.lsx).split('-')[1]
out = {'artifact': rec['artifact_id'], 'status': 'SKIP' if pipeline == 'qp' else 'OK', 'all_terms': bool(a.all_terms), 'lsx_sha256': sha(a.lsx), 'meta_sha256': sha(a.lsx + '.meta.json'),
       'artifact_id': rec['artifact_id'], 'pt_sha256': sha(a.pt), 'all_terms': bool(a.all_terms)}
tmp = a.out + '.tmp'
open(tmp, 'w').write(json.dumps(out)); os.replace(tmp, a.out)
'''


def make_sandbox(root, nq_dev=1100, nq_train=1050):
    root = Path(root)
    (root / 'scripts').mkdir(parents=True)
    for f in SCRIPTS.glob('phase4_*.py'):
        shutil.copy(f, root / 'scripts' / f.name)
    shutil.copy(SCRIPTS / 'phase4_run.sh', root / 'scripts/phase4_run.sh')
    shutil.copy(SCRIPTS / 'plot_phase4.py', root / 'scripts/plot_phase4.py')
    write(root / 'scripts/phase4_check_keep.py', KEEP_STUB)
    write(root / 'scripts/phase2_configs.json', '{}')
    bin_ = root / 'bin'
    bin_.mkdir()
    lsr = bin_ / 'lsr'
    lsr.write_text(f'#!/bin/sh\nexec "{PY}" -I "{HERE / "stub_lsr.py"}" "$@"\n')
    lsr.chmod(lsr.stat().st_mode | stat.S_IXUSR)
    q = lambda n, off=0: ''.join(f'{off + i}\tw{i} x{i % 3}\n' for i in range(n))
    di = root / 'data/deepimpact'
    (di / 'queries').mkdir(parents=True)
    with gzip.open(di / 'topics.msmarco-passage.dev-subset.deepimpact.tsv.gz', 'wt') as f:
        f.write(q(nq_dev, 1000))
    write(di / 'queries/dl19.deepimpact.tsv', q(6, 2000))
    write(di / 'queries/dl20.deepimpact.tsv', q(5, 3000))
    write(di / 'queries/train_tune5k.deepimpact.tsv', q(nq_train, 4000))
    write(di / 'queries/train_pt.deepimpact.tsv', q(nq_train, 5000))
    write(root / 'results/phase2/train_tune5k.qids', ''.join(f'{4000 + i}\n' for i in range(nq_train)))
    write(root / 'results/phase4/train_pt.qids', ''.join(f'{5000 + i}\n' for i in range(nq_train)))
    write(root / 'results/phase3/dev_latency1k.qids', ''.join(f'{1000 + i}\n' for i in range(nq_dev)))
    write(root / 'results/phase2/deepimpact/configs.jsonl', '{}\n')
    for role, p in (('dev', 'data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz'), ('dl19', 'data/deepimpact/queries/dl19.deepimpact.tsv'),
                    ('dl20', 'data/deepimpact/queries/dl20.deepimpact.tsv'), ('train_tune5k', 'results/phase2/train_tune5k.qids')):
        pass
    excl = [{'kind': 'file', 'role': r, 'path': p, 'sha256': sha(root / p)} for r, p in (
        ('dev', 'data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz'), ('dl19', 'data/deepimpact/queries/dl19.deepimpact.tsv'),
        ('dl20', 'data/deepimpact/queries/dl20.deepimpact.tsv'), ('train_tune5k', 'results/phase2/train_tune5k.qids'))]
    meta = {'format': 'train-pt-manifest v2', 'root': '../..', 'n': nq_train, 'qids_sha256': sha(root / 'results/phase4/train_pt.qids'),
            'exclusions': excl, 'inputs_sha256': {}, 'outputs_sha256': {},
            'payloads': {'deepimpact': {'format': 'pretokenized', 'queries': 'data/deepimpact/queries/train_pt.deepimpact.tsv',
                                        'queries_sha256': sha(root / 'data/deepimpact/queries/train_pt.deepimpact.tsv'), 'qids': None, 'qids_sha256': None}}}
    write(root / 'results/phase4/train_pt.meta.json', json.dumps(meta, indent=1))
    ix = root / 'indexes'
    write(ix / 'deepimpact.f32.rinv', 'RINV-STUB\n')
    write(ix / 'deepimpact.f32.rinv.vocab', 'a\nb\n')
    base = ix / f'lsx/deepimpact/{BASE}.lsx'
    write(base, 'BASE-LSX\n')
    write(str(base) + '.vocab', 'a\nb\n')
    write(str(base) + '.meta.json', '{}')
    write(str(base) + '.verified.json', json.dumps({'lsx_sha256': sha(base)}))
    return root


def fake_time(root):
    """Path of an executable fake `time` (set it as P4_TIME); its numbers come from FAKE_RSS_MAXRSS / FAKE_RSS_FOOTPRINT."""
    p = Path(root) / 'bin/faketime'
    p.parent.mkdir(exist_ok=True)
    p.write_text(f'#!/bin/sh\nexec "{PY}" -I "{HERE / "fake_time.py"}" "$@"\n')
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def drive(root, model, stages, check=False, **env):
    e = dict(os.environ)
    e.update({'PY': PY, 'LSR': str(Path(root) / 'bin/lsr'), 'NO_COOLDOWN': '1', 'PRERUN_SECONDS': '1', 'WARMUP_QUERIES': '200'})
    e.update({k: str(v) for k, v in env.items()})
    for k in ('RESULTS_ROOT', 'LSX_ROOT', 'RUN_ROOT', 'ART_ROOT'):
        e.pop(k, None) if k not in env else None
    p = subprocess.run(['bash', str(Path(root) / 'scripts/phase4_run.sh'), model, *stages], capture_output=True, text=True, env=e, cwd=root)
    if check and p.returncode != 0:
        raise AssertionError(f'driver {stages} failed ({p.returncode}):\nSTDOUT:\n{p.stdout[-3000:]}\nSTDERR:\n{p.stderr[-3000:]}')
    return p


# ---------------------------------------------------------------------------------------------------- real-binary sandbox
def toy_workspace(dest):
    """Runs the Rust end-to-end test once and keeps its toy workspace (`LSR_PRUNE_E2E_KEEP`): a tiny f32 rinv, the unpruned base
    .lsx and its records.jsonl. One cargo command at a time; never concurrent with other cargo runs."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    env = dict(os.environ, LSR_PRUNE_E2E_KEEP=str(dest))
    p = subprocess.run(['cargo', 'test', '--release', '-p', 'cli', 'end_to_end_build'], cwd=REPO, env=env, capture_output=True, text=True)
    if p.returncode != 0 or not dest.exists():
        raise RuntimeError(f'toy workspace failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}')
    return dest


def make_real_sandbox(root, toy, lsr, nq_dev=1100, nq_train=1050):
    """A sandbox for the REAL `lsr` binary on the Rust toy: the toy rinv stands for `indexes/deepimpact.f32.rinv`, its unpruned base
    (re-stamped here, because stamps bind inode and mtime) for the base index; query files are generated over the toy vocabulary."""
    import random
    root, toy = Path(root), Path(toy)
    (root / 'scripts').mkdir(parents=True)
    for f in SCRIPTS.glob('phase4_*.py'):
        shutil.copy(f, root / 'scripts' / f.name)       # the REAL phase4_check_keep.py and phase4_make_ptset.py, not stubs
    for name in ('phase4_run.sh', 'plot_phase4.py', 'phase2_configs.json'):
        shutil.copy(SCRIPTS / name, root / 'scripts' / name)
    for f in SCRIPTS.glob('phase2_*.py'):               # the aggregator loads the tie-aware metrics (-> phase2_common/signif/select)
        shutil.copy(f, root / 'scripts' / f.name)
    terms = [t for t in (toy / 'toy.f32.rinv.vocab').read_text().split() if t]
    rng = random.Random(7)

    def queries(n, off):
        return ''.join(f'{off + i}\t' + ' '.join(rng.sample(terms, rng.randint(1, 3))) + '\n' for i in range(n))
    di = root / 'data/deepimpact'
    (di / 'queries').mkdir(parents=True)
    with gzip.open(di / 'topics.msmarco-passage.dev-subset.deepimpact.tsv.gz', 'wt') as f:
        f.write(queries(nq_dev, 1000))
    write(di / 'queries/dl19.deepimpact.tsv', queries(6, 2000))
    write(di / 'queries/dl20.deepimpact.tsv', queries(5, 3000))
    write(di / 'queries/train_tune5k.deepimpact.tsv', queries(nq_train, 4000))
    write(di / 'queries/train_pt.deepimpact.tsv', queries(nq_train, 10000))
    write(root / 'results/phase2/train_tune5k.qids', ''.join(f'{4000 + i}\n' for i in range(nq_train)))
    write(root / 'results/phase4/train_pt.qids', ''.join(f'{10000 + i}\n' for i in range(nq_train)))
    write(root / 'results/phase3/dev_latency1k.qids', ''.join(f'{1000 + i}\n' for i in range(nq_dev)))
    (root / 'results/phase2/deepimpact').mkdir(parents=True, exist_ok=True)
    shutil.copy(toy / 'records.jsonl', root / 'results/phase2/deepimpact/configs.jsonl')
    excl = [{'kind': 'qid-list', 'role': 'train_tune5k', 'path': 'results/phase2/train_tune5k.qids', 'sha256': sha(root / 'results/phase2/train_tune5k.qids')}]
    for role, p in (('dev', 'data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz'),
                    ('dl19', 'data/deepimpact/queries/dl19.deepimpact.tsv'), ('dl20', 'data/deepimpact/queries/dl20.deepimpact.tsv')):
        excl.append({'kind': 'queries-tsv', 'role': role, 'path': p, 'sha256': sha(root / p)})
    meta = {'format': 'train-pt-manifest v2', 'root': '../..', 'n': nq_train, 'qids_sha256': sha(root / 'results/phase4/train_pt.qids'),
            'exclusions': excl, 'inputs_sha256': {}, 'outputs_sha256': {},
            'payloads': {'deepimpact': {'format': 'pretokenized', 'queries': 'data/deepimpact/queries/train_pt.deepimpact.tsv',
                                        'queries_sha256': sha(root / 'data/deepimpact/queries/train_pt.deepimpact.tsv'), 'qids': None, 'qids_sha256': None}}}
    write(root / 'results/phase4/train_pt.meta.json', json.dumps(meta, indent=1))
    ix = root / 'indexes'
    ix.mkdir()
    shutil.copy(toy / 'toy.f32.rinv', ix / 'deepimpact.f32.rinv')
    shutil.copy(toy / 'toy.f32.rinv.vocab', ix / 'deepimpact.f32.rinv.vocab')
    d = ix / 'lsx/deepimpact'
    d.mkdir(parents=True)
    for suffix in ('', '.vocab', '.meta.json'):
        shutil.copy(toy / f'base/{BASE}.lsx{suffix}', d / f'{BASE}.lsx{suffix}')
    p = subprocess.run([lsr, 'lsx', 'verify', '--decode', '--lsx', str(d / f'{BASE}.lsx')], capture_output=True, text=True, cwd=root)
    if p.returncode != 0:
        raise RuntimeError(f'restamp of the toy base failed:\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}')
    return root


def add_aggregate_fixtures(root, lsr):
    """What the aggregator needs besides the pruning outputs: toy qrels (one random relevant doc per query), the unpruned f32 oracle
    runs and the unpruned base exhaustive runs, all produced by the real `lsr`."""
    import random
    root = Path(root)
    rng = random.Random(11)
    sets = {'dev': 'data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz', 'dl19': 'data/deepimpact/queries/dl19.deepimpact.tsv',
            'dl20': 'data/deepimpact/queries/dl20.deepimpact.tsv'}
    qrels = {'dev': 'data/msmarco/qrels.dev.small.tsv', 'dl19': 'data/trec-dl/2019qrels-pass.txt', 'dl20': 'data/trec-dl/2020qrels-pass.txt'}
    for s, q in sets.items():
        opener = gzip.open if q.endswith('.gz') else open
        with opener(root / q, 'rt') as f:
            qids = [l.split('\t')[0] for l in f if l.strip()]
        lines = []
        for qid in qids:
            for doc in rng.sample(range(9000), 2):
                lines.append(f'{qid} 0 {doc} {rng.choice((1, 2)) if s != "dev" else 1}\n')
        write(root / qrels[s], ''.join(lines))
        for d in ('runs', f'runs/phase3/deepimpact/{s}', 'artifacts/phase3/deepimpact/perquery', 'artifacts/phase3/deepimpact/reports'):
            (root / d).mkdir(parents=True, exist_ok=True)
        run = lambda *a: subprocess.run([lsr, *a], cwd=root, capture_output=True, text=True, check=True)
        run('search', '--index', 'indexes/deepimpact.f32.rinv', '--format', 'pretokenized', '--queries', q, '--k', '1000',
            '--run-name', 'deepimpact.f32', '--out', f'runs/deepimpact.f32.{s}.trec')
        run('lsx', 'search', '--lsx', f'indexes/lsx/deepimpact/{BASE}.lsx', '--format', 'pretokenized', '--queries', q, '--algo', 'exhaustive',
            '--k', '1000', '--run-name', 'phase3', '--out-run', f'runs/phase3/deepimpact/{s}/{BASE}.exhaustive.k1000.trec',
            '--perquery', f'artifacts/phase3/deepimpact/perquery/{s}.{BASE}.exhaustive.k1000.tsv',
            '--report', f'artifacts/phase3/deepimpact/reports/{s}.{BASE}.exhaustive.k1000.json', '--count')
