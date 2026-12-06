#!/usr/bin/env python3
"""Shared Phase 4 definitions: the artifact plan, query-set paths, rosters, session permutations and the validators that
decide whether an output may be used (stamps, done records, latency sessions, keep checks, the frozen timing plan).

Single source of truth for `scripts/phase4_run.sh` (it calls the CLI below), `phase4_aggregate.py`,
`phase4_signif.py` and `plot_phase4.py`. Standard library only, except `numpy` (`.npy` qid files with
`allow_pickle=False`, `.lsx` lexicons). Run with `.venv/bin/python -I scripts/phase4_common.py <command>`.

Trust model. Nothing is accepted because a file exists or is new. An artifact is current only if
`lsr prune stamp-check` says so (`stamp_check`); every search output group (run, report, perquery, roster) carries a
`.done.json` written LAST that binds the artifact's `lsx_sha256`, the exact hashes of the query file, qid list and roster,
the arguments, the exhaustive reference hash and the output hashes (`build_search_done` / `verify_search_done`); a latency
attempt is accepted only through `validate_session` and its atomic terminal record.

Commands (used by the driver; read-only unless an output path is given):
  plan MODEL [--pilot]                       one line per artifact: id pipeline arm rho kind chain prev timed f32
  qargs MODEL SET | set-spec MODEL SET       `--format F --queries Q [--qids I]` / `format=..,queries=..[,qids=..]`
  roster MODEL SET OUT [--qid-list F]        write the expected qid roster of a query set (from the query FILE)
  first-n SRC N OUT                          first N unique qids of SRC (refuses to replace a different file)
  permutation SEED ARM...                    seeded Fisher-Yates (splitmix64) order X1..Xn then mirrored Xn..X1
  session-arms MODEL RHO [--k K] [--pilot]   arms of a latency session (the frozen timing plan when present)
  arm-artifact MODEL ARM RHO | session-id K RHO
  check-ptset                                the train-pt manifest (v2) and every file it names match the disk
  check-pt-counts MODEL PT --vocab V         pt_counts header equals the manifest, the model and the vocabulary
  inputs --rinv R --pt PT --ptset-meta M --out F   the current shared fingerprints (the .rinv is hashed once per cache file)
  stamps MODEL --base-dir D --p4dir D [--pilot] [--ids ID..] [--inputs F] [--out F]   stamp-check the plan, compare nested/cost
                                             refs, the stamps' inputs with the current fingerprints and the config across stamps
  stamp-for LSX... [--phase3-only] [--inputs F]  pass-through of `lsr prune stamp-check` (+ lsx_sha256 for the base)
  rss-record | rss-gate                      peak-RSS measurements of the wrapped stages (rows carry the WORKLOAD parsed from the
                                             command's argv after `--`); the gate every full stage makes
  cleanup-check MODEL FILE                   FILE is a run recorded in complete.json with its current hash
  done bind|check|write ...                  search-output completion records; `bind` captures the query / reference hashes and file
                                             identities BEFORE the launch, `write --bound F` seals only while they still hold (see `done --help`)
  f32-done check|write ...                   pruned-f32 run directory completion records
  f32-runs-check ...                         the FULL runs.json contract of a run directory (build fast path)
  keepcheck-ok REC --stamp JSON --pt PT      a keep-check record matches the current stamp (+ sealed fingerprint)
  keepcheck-seal REC --stamp JSON            add the stamp's source/config fingerprint to a fresh keep-check record
  identity check|write ...                   identity-gate record
  session-start | session-finish | session-status    latency attempts (unique names, atomic terminal records)
  timing-plan MODEL ...                      frozen, reproducible projection from the TRAIN pilot
  drift START.json END.json [LIMIT] | check-report FILE | check-run REPORT ROSTER [--equiv]
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ('deepimpact', 'splade')
CONFIG = 'kmeans-pt-p2-b4'
BASE_ID = f'{CONFIG}.B128.fx'
RHOS = [75, 50, 30, 20, 10]
COST_RHOS = [50, 30, 20]
PILOT_RHOS = [75, 50, 20]
SEED = 13
ORDER = 'ubdf'  # frozen (spec §6.3 / Q4)
ORACLE = {'deepimpact': 'deepimpact', 'splade': 'splade-v3'}
TIMED_ARMS = ('a0', 'a1', 'df', 'am1')
QRELS = {'dev': 'data/msmarco/qrels.dev.small.tsv', 'dl19': 'data/trec-dl/2019qrels-pass.txt',
         'dl20': 'data/trec-dl/2020qrels-pass.txt'}
SETS = ('dev', 'dl19', 'dl20')
DEV_LATENCY_QIDS = 'results/phase3/dev_latency1k.qids'
TUNE_QIDS = 'results/phase2/train_tune5k.qids'
TRAIN_PT_QIDS = 'results/phase4/train_pt.qids'
TRAIN_PT_META = 'results/phase4/train_pt.meta.json'
VERIFIER = 'lsr prune verify v2'
MANIFEST_FORMAT = 'train-pt-manifest v2'
MANIFEST_ROLES = ('dev', 'dl19', 'dl20', 'train_tune5k')
SESSION_FORMAT = 'p4-session v2'
TIMING_PLAN_FORMAT = 'p4-timing-plan v1'
WARMUP = 200
PASSES = 2
DRIFT_LIMIT = 0.03
RSS_LIMIT_BYTES = 24 * 10 ** 9           # spec §4.3 abort rule
SPLADE_STAGE_LIMIT_H = 7.0               # spec §10 pre-set rule
ORDER_ARMS = ('ub', 'df', 'ubdf')
ORDER_ARTIFACT_RHO = 20

# model -> set -> (format, queries file, qids npy or None)
QUERY_SETS = {
    'deepimpact': {
        'dev': ('pretokenized', 'data/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz', None),
        'dl19': ('pretokenized', 'data/deepimpact/queries/dl19.deepimpact.tsv', None),
        'dl20': ('pretokenized', 'data/deepimpact/queries/dl20.deepimpact.tsv', None),
        'train': ('pretokenized', 'data/deepimpact/queries/train_tune5k.deepimpact.tsv', None),
        'trainpt': ('pretokenized', 'data/deepimpact/queries/train_pt.deepimpact.tsv', None),
    },
    'splade': {
        'dev': ('splade-bin', 'data/splade-v3/queries.bin', 'data/splade-v3/queries_ids.npy'),
        'dl19': ('splade-bin', 'data/splade-v3/encoded/dl19.bin', 'data/splade-v3/encoded/dl19_ids.npy'),
        'dl20': ('splade-bin', 'data/splade-v3/encoded/dl20.bin', 'data/splade-v3/encoded/dl20_ids.npy'),
        'train': ('splade-bin', 'data/splade-v3/encoded/train_sample50k_seed13.bin',
                  'data/splade-v3/encoded/train_sample50k_seed13_ids.npy'),
        'trainpt': ('splade-bin', 'data/splade-v3/encoded/train_sample50k_seed13.bin',
                    'data/splade-v3/encoded/train_sample50k_seed13_ids.npy'),
    },
}
# Sets whose query file holds more queries than the experiment uses: the restriction list is part of the set.
SET_QID_LIST = {'train': TUNE_QIDS, 'trainpt': TRAIN_PT_QIDS}


def artifact_id(pipeline, arm, rho):
    return f'prune-{pipeline}-{arm}-r{rho:03d}.{CONFIG}.B128.fx'


def plan(model, pilot=False):
    """Every artifact of the model in build order (spec §3). `prev` is the previous rho of the same chain (the
    first rho of a chain has none: its predecessor is the unpruned base, trivially nested)."""
    if model not in MODELS:
        raise ValueError(f'unknown model {model!r}')
    out = []

    def chain(pipeline, arm, rhos, kind, timed, f32):
        prev = None
        for r in rhos:
            i = artifact_id(pipeline, arm, r)
            out.append({'id': i, 'pipeline': pipeline, 'arm': arm, 'rho': r, 'kind': kind,
                        'chain': f'{pipeline}-{arm}', 'prev': prev, 'timed': timed, 'f32': f32})
            prev = i

    if pilot:
        for arm in ('a0', 'a1'):
            chain('pq', arm, PILOT_RHOS, 'p1', True, True)
        return out
    for arm in ('am1', 'a0', 'a0p5', 'a1', 'df'):
        chain('pq', arm, RHOS, 'p1', arm in TIMED_ARMS, True)
    chain('pq', 'a0c', COST_RHOS, 'p1c', True, True)
    if model == 'splade':
        chain('pq', 'qw', [50, 20], 'p1q', False, True)
    for arm in ('a0', 'a1'):
        chain('pf', arm, RHOS, 'p2', False, False)
    for arm in ('a0', 'a1'):
        chain('qp', arm, [50, 20], 'p3', False, False)
    return out


def pilot_sets(pilot):
    """(quality/equivalence sets, pruned-f32 sets). Spec §10: the pilot's pruned-f32 runs are on DL19 and DL20 only."""
    return (('dl19', 'dl20', 'dev'), ('dl19', 'dl20')) if pilot else (SETS, SETS)


def default_session_arms(rho, pilot=False):
    arms = ['U', 'pq-a0', 'pq-a1'] if pilot else ['U', 'pq-a0', 'pq-a1', 'pq-am1', 'pq-df']
    if not pilot and rho in COST_RHOS:
        arms.append('pq-a0c')
    return arms


def session_arms(model, rho, pilot=False, k=None, timing=None):
    """Latency-session arms in canonical (pre-shuffle) order: the frozen timing plan when one is given (spec §6.2 and
    the §10 seven-hour rule), the spec defaults otherwise."""
    if timing is not None and not pilot:
        if k is None:
            raise ValueError('a timing plan needs k')
        cell = timing['cells'].get(f'k{k}-r{rho:03d}')
        if cell is None:
            raise ValueError(f'timing plan has no cell k={k} rho={rho}')
        return list(cell)
    return default_session_arms(rho, pilot)


def arm_artifact(arm, rho):
    if arm == 'U':
        return BASE_ID
    pipeline, a = arm.split('-', 1)
    return artifact_id(pipeline, a, rho)


def session_ids():
    """(k, rho) -> session id 1..10 (spec §6.2 'seeded per session id')."""
    out = {}
    for k in (10, 1000):
        for r in RHOS:
            out[(k, r)] = len(out) + 1
    return out


# ------------------------------------------------------------------------------------------ permutation
M64 = (1 << 64) - 1


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def seeded_shuffle(seed, items):
    """Fisher-Yates driven by splitmix64 (independent of Python's `random` implementation, so the recorded
    permutation is reproducible across interpreter versions). `seed` is the session seed (13 + session id)."""
    out = list(items)
    state = seed & M64
    for i in range(len(out) - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & M64
        r = splitmix64(state)
        j = (r * (i + 1)) >> 64  # unbiased enough for n <= 6 (multiply-shift)
        out[i], out[j] = out[j], out[i]
    return out


def mirrored_order(seed, arms):
    p = seeded_shuffle(seed, arms)
    return p + p[::-1]


# ------------------------------------------------------------------------------------------ files
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '.')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_write_json(path, obj):
    """The only way a script writes a JSON record: a serializer, never string formatting; atomic publish."""
    atomic_write_text(path, json.dumps(obj, indent=1, sort_keys=True) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_tsv(path, fields, rows, gz=False):
    """Atomic TSV; `gz` writes a deterministic gzip (mtime 0)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '.')
    os.close(fd)
    try:
        raw = open(name, 'wb')
        out = gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) if gz else raw
        text = io.TextIOWrapper(out, encoding='utf-8', newline='')
        w = csv.DictWriter(text, fieldnames=fields, delimiter='\t', extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        text.flush()
        text.detach()
        if gz:
            out.close()
        raw.close()
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_tsv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def sha256_and_lines(path):
    """(sha256 hex, number of newline-terminated lines) in ONE pass (the large `.trec` runs are read once, not twice)."""
    h, n = hashlib.sha256(), 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
            n += chunk.count(b'\n')
    return h.hexdigest(), n


def count_lines(path):
    n = 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            n += chunk.count(b'\n')
    return n


# ------------------------------------------------------------------------------------------ rosters
def read_qid_list(path):
    ids = [line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{path}: duplicate qids')
    return ids


def roster_bytes(ids):
    return ''.join(q + '\n' for q in ids).encode('utf-8')


def _npy_strings(path):
    import numpy as np
    a = np.load(path, allow_pickle=False)  # never pickle (data-safety rule)
    if a.dtype.kind not in 'US' and a.dtype.kind not in 'iu':
        raise ValueError(f'{path}: unexpected dtype {a.dtype}')
    return [str(x) for x in a.tolist()]


def query_file_qids(model, set_, root=None):
    """qids of the query FILE in file order (never inferred from a run)."""
    fmt, queries, qids = QUERY_SETS[model][set_]
    base = Path(root) if root else ROOT
    if qids is not None:
        out = _npy_strings(base / qids)
    else:
        p = base / queries
        opener = gzip.open if p.suffix == '.gz' else open
        out = []
        with opener(p, 'rt', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    out.append(line.split('\t', 1)[0].strip())
    if len(set(out)) != len(out):
        raise ValueError(f'{model}/{set_}: duplicate qids in the query file')
    return out


def roster(model, set_, qid_list=None, root=None):
    """Expected roster of a run on `set_`: query-file qids, restricted (file order kept) to `qid_list` and to the
    set's own restriction (Train sets). Every qid of a restriction list must exist in the file."""
    base = Path(root) if root else ROOT
    ids = query_file_qids(model, set_, root)
    for lst in ([SET_QID_LIST[set_]] if set_ in SET_QID_LIST else []) + ([qid_list] if qid_list else []):
        want = read_qid_list(lst if os.path.isabs(str(lst)) else base / lst)
        have = set(ids)
        missing = [q for q in want if q not in have]
        if missing:
            raise ValueError(f'{lst}: {len(missing)} qids are not in the {model}/{set_} query file (first {missing[:3]})')
        keep = set(want)
        ids = [q for q in ids if q in keep]
    if not ids:
        raise ValueError(f'{model}/{set_}: empty roster')
    return ids


def qrels_judged(path):
    """{qid: {docno: grade}}; duplicate (qid, docno) is an error."""
    out = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        a = line.split()
        if len(a) < 4:
            continue
        d = out.setdefault(a[0], {})
        if a[2] in d:
            raise ValueError(f'{path}: duplicate qrels entry ({a[0]}, {a[2]})')
        d[a[2]] = int(a[3])
    return out


def query_binding(model, set_, qid_list=None, root=None):
    """Exact hashes of the query payload, its qid file and the restriction list a search used."""
    base = Path(root) if root else ROOT
    fmt, queries, qids = QUERY_SETS[model][set_]
    lst = qid_list or SET_QID_LIST.get(set_)
    return {'format': fmt, 'queries': queries, 'queries_sha256': sha256_file(base / queries),
            'qids': qids, 'qids_sha256': sha256_file(base / qids) if qids else None,
            'qid_list': (str(qid_list) if qid_list else SET_QID_LIST.get(set_)),
            'qid_list_sha256': sha256_file(base / lst) if lst else None}


# ------------------------------------------------------------------------------------------ gates
def anchor_drift(start_report, end_report):
    def mean(p):
        r = read_json(p)
        v = [x['mean_ms'] for x in r['passes']]
        if not v or not all(math.isfinite(x) and x > 0 for x in v):
            raise ValueError(f'{p}: no finite positive pass means')
        return sum(v) / len(v)
    a, b = mean(start_report), mean(end_report)
    return abs(b - a) / a


def check_equivalence(report_path):
    e = read_json(report_path).get('equivalence')
    if not e or e.get('checked', 0) <= 0 or e.get('mismatches', 1) != 0:
        raise ValueError(f'{report_path}: invalid equivalence report {e}')
    return e


def check_run(report_path, roster_path, equiv=False):
    """A finished run: its report covers exactly the sidecar roster (never inferred from the run file)."""
    rep = read_json(report_path)
    n = len(read_qid_list(roster_path))
    if rep.get('num_queries') != n:
        raise ValueError(f'{report_path}: num_queries {rep.get("num_queries")} != roster {n}')
    if equiv:
        check_equivalence(report_path)
        if rep['equivalence']['checked'] != n:
            raise ValueError(f'{report_path}: equivalence did not cover the whole roster')
    return n


# ------------------------------------------------------------------------------------------ ptset / pt_counts
def check_ptset(root=None):
    """The train-pt manifest (v2): format, roles, every input / output / exclusion / payload hash against the disk.
    Paths are relative to the repository root (the manifest's own `root`, resolved from its directory, must be it)."""
    base = Path(root) if root else ROOT
    mp = base / TRAIN_PT_META
    meta = read_json(mp)
    if meta.get('format') != MANIFEST_FORMAT:
        raise ValueError(f'{mp}: format {meta.get("format")!r}, expected {MANIFEST_FORMAT!r} (rerun phase4_make_ptset.py)')
    if (mp.parent / meta['root']).resolve() != base.resolve():
        raise ValueError(f'{mp}: root {meta["root"]!r} does not resolve to the repository root')
    roles = sorted(e['role'] for e in meta['exclusions'])
    if roles != sorted(MANIFEST_ROLES):
        raise ValueError(f'{mp}: exclusion roles {roles} != {sorted(MANIFEST_ROLES)}')

    def check(rel, want, what):
        if sha256_file(base / rel) != want:
            raise ValueError(f'{rel} ({what}) does not match {TRAIN_PT_META}')
    qids = base / TRAIN_PT_QIDS
    if sha256_file(qids) != meta['qids_sha256']:
        raise ValueError('train_pt.qids does not match train_pt.meta.json')
    n = len(read_qid_list(qids))
    if n != meta['n']:
        raise ValueError(f'train_pt.qids has {n} qids, meta says {meta["n"]}')
    for e in meta['exclusions']:
        check(e['path'], e['sha256'], f'exclusion {e["role"]}')
    for section in ('inputs_sha256', 'outputs_sha256'):
        for p, h in meta[section].items():
            check(p, h, section)
    for m, pl in meta['payloads'].items():
        check(pl['queries'], pl['queries_sha256'], f'{m} payload')
        if pl.get('qids'):
            check(pl['qids'], pl['qids_sha256'], f'{m} payload qids')
    return meta


# The header of a `pt_counts.tsv`: EXACTLY these keys (mirrors `PT_HEADER_KEYS` / `PT_FORMAT_VERSION` of
# `crates/cli/src/prune_meta.rs`, `Manifest::check_pt_header`).
PT_HEADER_KEYS = ('format_version', 'model', 'N', 'qids_sha256', 'payload_sha256', 'payload_qids_sha256',
                  'ptset_meta_sha256', 'vocab_sha256')
PT_FORMAT_VERSION = '1'
NONE_QIDS_SENTINEL = 'none'     # `payload_qids_sha256` of a payload without a qid file (DeepImpact)


def read_pt_header(path):
    header = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.startswith('#'):
                break
            k, v = line[1:].strip().split('=', 1)
            k = k.strip()
            if k in header:
                raise ValueError(f'{path}: duplicate header key {k!r}')
            header[k] = v.strip()
    return header


def check_pt_columns(pt_path, model):
    """R6-1 (Neon): SPLADE's qw arm needs the per-term query-weight sums (`--qsum`, a 3rd column); DeepImpact's file has two columns.
    Every row is checked, so a file written without `--qsum` (or a mixed one) fails here and not at the full build."""
    cols = 3 if model == 'splade' else 2
    with open(pt_path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if line.startswith('#'):
                continue
            if len(line.rstrip('\n').split('\t')) != cols:
                raise ValueError(f'{pt_path}:{n}: expected {cols} tab-separated columns for {model}'
                                 f'{" (term, count, qsum)" if cols == 3 else " (term, count)"}; delete it and rerun the pt stage')


def check_pt_counts(pt_path, model, vocab_path, root=None, live=True):
    """A cached pt_counts.tsv is reused only if (a) the manifest and every file it names match the disk NOW (`live`: the
    manifest's own hashes are re-checked, not trusted), and (b) its header has exactly the keys and values the Rust
    `Manifest::check_pt_header` demands for the CURRENT manifest, model and vocabulary."""
    base = Path(root) if root else ROOT
    if live:
        check_ptset(root)
    mp = base / TRAIN_PT_META
    meta = read_json(mp)
    h = read_pt_header(pt_path)
    if sorted(h) != sorted(PT_HEADER_KEYS):
        raise ValueError(f'{pt_path}: header keys {sorted(h)} differ from {sorted(PT_HEADER_KEYS)}; delete it and rerun the pt stage')
    pl = meta['payloads'][model]
    want = {'format_version': PT_FORMAT_VERSION, 'model': model, 'N': str(meta['n']), 'qids_sha256': meta['qids_sha256'],
            'payload_sha256': pl['queries_sha256'], 'payload_qids_sha256': pl.get('qids_sha256') or NONE_QIDS_SENTINEL,
            'ptset_meta_sha256': sha256_file(mp), 'vocab_sha256': sha256_file(vocab_path)}
    bad = [f'{k}: file {h.get(k)!r} != current {v!r}' for k, v in want.items() if h.get(k) != v]
    if bad:
        raise ValueError(f'{pt_path} is stale or foreign ({"; ".join(bad)}); delete it and rerun the pt stage')
    check_pt_columns(pt_path, model)
    return h


# ------------------------------------------------------------------------------------------ stamps
class StampError(Exception):
    pass


def default_lsr():
    p = os.environ.get('LSR') or 'target/release/lsr'
    return p if os.path.isabs(p) else str(ROOT / p)


# The files a stamp record rests on, and the identity of each: `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`. A record that is
# REUSED (the driver's per-stage memo, the base record, the `--stamp` JSON of a done / f32 / keep-check call) is trusted only while
# every one of these keeps the identity it had when `stamp_check` hashed it (R4-03): a rewrite, a swap or a `touch`-less in-place
# edit all change the ctime.
IDENTITY_FILES = (('lsx', ''), ('vocab', '.vocab'), ('meta', '.meta.json'), ('prune_stamp', '.prune-verified.json'),
                  ('phase3_stamp', '.verified.json'))
IDENTITY_DRIFT_EXIT = 5      # the CLI exit status of "a file under a memoized stamp changed": the driver aborts the stage on it


class IdentityDrift(StampError):
    pass


def file_identity(path):
    """[dev, ino, size, mtime_ns, ctime_ns] of `path`, or None when it does not exist."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def lsx_identity(lsx):
    """{absolute path: identity} of the artifact's `.lsx`, `.vocab`, `meta.json`, `.prune-verified.json` and Phase 3 `.verified.json`."""
    base = os.path.abspath(str(lsx))
    return {base + suffix: file_identity(base + suffix) for _, suffix in IDENTITY_FILES}


def check_identity(rec, require=False):
    """Raises `IdentityDrift` naming every file whose identity differs from the one recorded in `rec['identity']`. A record without
    an identity is refused when `require` (every CLI boundary) and accepted otherwise (hand-made records of unit tests)."""
    ident = rec.get('identity')
    if ident is None:
        if require:
            raise StampError(f'{rec.get("lsx") or rec.get("path") or rec.get("artifact_id")}: the stamp record carries no file identity (not made by stamp_check)')
        return
    drift = [p for p, was in ident.items() if file_identity(p) != was]
    if drift:
        raise IdentityDrift(f'IDENTITY DRIFT: {", ".join(sorted(drift))} changed since the stamp record was made '
                            f'(a memoized stamp is reused only while every file it covers keeps its identity)')


def recheck_identities(recs, require=True):
    """`check_identity` over every record of `recs` (a dict of records or an iterable): the last step before a record is sealed."""
    for r in (recs.values() if isinstance(recs, dict) else recs):
        check_identity(r, require)


def stamp_check(lsx_paths, phase3_only=False, lsr=None, cwd=None):
    """Run `lsr prune stamp-check` on `lsx_paths`; returns the records in input order, raises StampError unless every
    artifact is current. The unpruned base (phase3_only) has no lsx hash in the record: it is hashed here. Every record carries the
    `identity` of the files it covers (taken before and after the check: a file that changed meanwhile raises `IdentityDrift`)."""
    lsx_paths = [str(p) for p in lsx_paths]
    if not lsx_paths:
        return []
    before = {p: lsx_identity(p) for p in lsx_paths}
    cmd = [lsr or default_lsr(), 'prune', 'stamp-check', '--lsx', *lsx_paths] + (['--phase3-only'] if phase3_only else [])
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd or ROOT)
    recs = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith('{'):
            recs.append(json.loads(line))
    bad = [r for r in recs if not r.get('ok')]
    if p.returncode != 0 or bad or len(recs) != len(lsx_paths):
        msgs = '; '.join(f'{r.get("lsx")}: {r.get("error")}' for r in bad) or p.stderr.strip()[-300:]
        raise StampError(f'stamp-check failed ({len(bad)} of {len(lsx_paths)} not current): {msgs}')
    for r, path in zip(recs, lsx_paths):
        if phase3_only and 'lsx_sha256' not in r:
            r['lsx_sha256'] = sha256_file(path)
        r['path'] = path
        r['identity'] = lsx_identity(path)
        if r['identity'] != before[path]:
            moved = sorted(f for f in r['identity'] if r['identity'][f] != before[path][f])
            raise IdentityDrift(f'IDENTITY DRIFT: {", ".join(moved)} changed while it was stamp-checked')
    return recs


def stamp_ok(lsx_path, base=False, lsr=None):
    """(record or None, error). Never raises for a stale stamp."""
    try:
        return stamp_check([lsx_path], phase3_only=base, lsr=lsr)[0], None
    except StampError as e:
        return None, str(e)


COST_MATCH_KEYS = ('artifact_id', 'lsx_sha256', 'meta_sha256', 'retained_cost')


def check_stamp_plan(rec, spec, hashes_by_id, meta_hashes_by_id=None):
    """A stamp's recorded references equal the plan: its own id, the verifier, `nested_with` = the previous rho of the
    chain (None for the first), `cost_match_from` = the pq-a1 artifact at the same rho for `a0c` (None otherwise); the
    references' hashes (lsx, and for `cost_match_from` also meta.json) equal the CURRENT hashes of those artifacts.
    `cost_match_from` is the OBJECT `{artifact_id, lsx_sha256, meta_sha256, retained_cost}` the real `stamp-check` prints
    (it used to be a path string); a malformed reference is a problem, never an exception."""
    problems = []
    meta_hashes_by_id = meta_hashes_by_id or {}
    if rec.get('artifact_id') != spec['id']:
        problems.append(f'artifact_id {rec.get("artifact_id")!r} != {spec["id"]!r}')
    if rec.get('verifier') != VERIFIER:
        problems.append(f'verifier {rec.get("verifier")!r} != {VERIFIER!r}')
    nested = rec.get('nested_with')
    if nested is not None and not isinstance(nested, dict):
        problems.append(f'nested_with is {type(nested).__name__}, not an object')
    elif spec['prev'] is None:
        if nested is not None:
            problems.append(f'nested_with {nested} but {spec["id"]} starts its chain')
    elif not nested or nested.get('artifact_id') != spec['prev']:
        problems.append(f'nested_with {nested and nested.get("artifact_id")!r} != planned predecessor {spec["prev"]!r}')
    elif spec['prev'] in hashes_by_id and nested.get('lsx_sha256') != hashes_by_id[spec['prev']]:
        problems.append('nested_with references a different file than the predecessor now on disk')
    cm = rec.get('cost_match_from')
    if cm is not None and not isinstance(cm, dict):
        problems.append(f'cost_match_from is {type(cm).__name__}, not an object')
    elif spec['arm'] == 'a0c':
        want = artifact_id('pq', 'a1', spec['rho'])
        if not cm or cm.get('artifact_id') != want:
            problems.append(f'cost_match_from {cm and cm.get("artifact_id")!r} != {want!r}')
        else:
            lack = [k for k in COST_MATCH_KEYS if not cm.get(k)]
            if lack:
                problems.append(f'cost_match_from lacks {lack}')
            if want in hashes_by_id and cm.get('lsx_sha256') != hashes_by_id[want]:
                problems.append('cost_match_from references a different file than the pq-a1 artifact now on disk')
            if want in meta_hashes_by_id and cm.get('meta_sha256') != meta_hashes_by_id[want]:
                problems.append('cost_match_from references a different meta.json than the pq-a1 artifact now on disk')
    elif cm is not None:
        problems.append(f'unexpected cost_match_from {cm}')
    return problems


# What a verification stamp's `inputs` must equal NOW: the source index (first 16 hex of the FULL-file sha256 of the .rinv),
# the pt_counts, the train-pt manifest and the rinv vocabulary.
INPUT_KEYS = ('rinv_sha256_prefix', 'pt_counts_sha256', 'ptset_meta_sha256', 'vocab_sha256')
CONFIG_KEYS = ('config', 'config_sha256')  # in a current-inputs record when `config_digest` was given


def _stat_key(p):
    st = os.stat(p)
    return {'path': str(Path(p).resolve()), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def config_digest(configs, phase2_configs, config=CONFIG, lsr=None):
    """{config, config_sha256} of the resolved quantization config, from `lsr prune config-digest` (Rust computes the
    digest stamps record; it also requires the config to equal its Phase 2 record)."""
    out = subprocess.run([lsr or default_lsr(), 'prune', 'config-digest', '--configs', str(configs),
                          '--phase2-configs', str(phase2_configs), '--config', config],
                         capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        raise SystemExit(f'lsr prune config-digest failed: {out.stderr.strip()}')
    d = json.loads(out.stdout)
    if d.get('config') != config or len(str(d.get('config_sha256', ''))) != 64:
        raise SystemExit(f'lsr prune config-digest: unexpected output {out.stdout!r}')
    return {'config': d['config'], 'config_sha256': d['config_sha256']}


def shared_inputs(rinv, pt, ptmeta, cache=None, config=None):
    """The current source/config fingerprints, each hashed ONCE per stage: the (up to 12 GB) .rinv is hashed in full at
    most once per `cache` file (keyed by path, size and mtime), never once per artifact. The cheap files are rehashed.
    `config` ({config, config_sha256}, from `config_digest`) is recorded alongside when given."""
    rinv = Path(rinv)
    key = _stat_key(rinv)
    prefix = None
    if cache and Path(cache).is_file():
        try:
            c = read_json(cache)
            if c.get('rinv_key') == key:
                prefix = c['rinv_sha256_prefix']
        except (ValueError, KeyError, OSError):
            prefix = None
    if prefix is None:
        prefix = sha256_file(rinv)[:16]
    out = {'rinv_sha256_prefix': prefix, 'pt_counts_sha256': sha256_file(pt), 'ptset_meta_sha256': sha256_file(ptmeta),
           'vocab_sha256': sha256_file(str(rinv) + '.vocab')}
    if config is not None:
        out.update(config)
    if cache:
        atomic_write_json(cache, dict(out, rinv_key=key))
    return out


def load_inputs(path):
    d = read_json(path)
    return {k: d[k] for k in INPUT_KEYS + CONFIG_KEYS if k in INPUT_KEYS or k in d}


def check_inputs_current(rec, current):
    """Problems of a stamp / record whose `inputs` differ from the current fingerprints."""
    got = rec.get('inputs')
    if not isinstance(got, dict):
        return ['no recorded inputs']
    return ([f'inputs.{k}: recorded {got.get(k)!r} != current {current[k]!r}' for k in INPUT_KEYS if got.get(k) != current[k]]
            + [f'{k}: recorded {rec.get(k)!r} != current {current[k]!r}' for k in CONFIG_KEYS
               if k in current and rec.get(k) != current[k]])


def check_built(inputs, lsx_paths):
    """Problems of PUBLISHED artifacts that were built (their `meta.json` prune record) or verified (their stamp's `inputs`) against
    other source / config fingerprints than `inputs` (R3-01). Nothing is hashed here (the stamp FILE is read, not re-verified: the
    stamp-check of the verify stage decides currency); a stale artifact is named, never rebuilt over."""
    problems = []
    for lsx in lsx_paths:
        name = Path(lsx).name[:-len('.lsx')] if str(lsx).endswith('.lsx') else Path(lsx).name
        try:
            pr = read_json(str(lsx) + '.meta.json')['prune']
        except (OSError, ValueError, KeyError) as e:
            problems.append(f'{name}: meta.json unreadable ({e})')
            continue
        for k in INPUT_KEYS + CONFIG_KEYS:
            if k in inputs and pr.get(k) != inputs[k]:
                problems.append(f'{name}: meta.json prune.{k} {str(pr.get(k))[:20]!r} != current {str(inputs[k])[:20]!r}')
        sf = Path(str(lsx) + '.prune-verified.json')
        if sf.is_file():
            try:
                got = read_json(sf).get('inputs') or {}
            except (OSError, ValueError):
                got = {}
            for k in INPUT_KEYS:
                if got.get(k) != inputs[k]:
                    problems.append(f'{name}: its verification stamp checked inputs.{k} {str(got.get(k))[:20]!r}, current {str(inputs[k])[:20]!r}')
    return problems


def lsx_paths_for(model, base_dir, p4dir, ids):
    return [Path(base_dir if i == BASE_ID else p4dir) / f'{i}.lsx' for i in ids]


def check_base_vocab(base_rec, inputs):
    """Problems when the Phase 3 base's `.vocab` (printed by `stamp-check --phase3-only`) is not the current rinv vocabulary: the
    identity gate requires them byte-equal, so a base built over another vocabulary is not this experiment's base (R3-06)."""
    if inputs is None:
        return []
    got = base_rec.get('vocab_sha256')
    if not got:
        return ['the base stamp-check record has no vocab_sha256 (old lsr binary?)']
    if got != inputs['vocab_sha256']:
        return [f'base vocab_sha256 {got!r} != current rinv vocabulary {inputs["vocab_sha256"]!r}']
    return []


def load_base_record(path, base_dir):
    """A `stamp-for --phase3-only` record written ONCE per driver stage (the driver holds the kernel lock, so nothing changes the
    base meanwhile); refused unless it is a current-stamp record of THIS base file."""
    rec = read_json(path)
    want = (Path(base_dir) / f'{BASE_ID}.lsx').resolve()
    if not rec.get('ok') or not rec.get('lsx_sha256') or Path(rec.get('path', '')).resolve() != want:
        raise StampError(f'{path}: not a stamp-check record of {want}')
    check_identity(rec, require=True)       # the base record is reused for the whole stage: its files must be the ones it hashed
    return rec


def stamp_plan(model, base_dir, p4dir, ids=None, pilot=False, lsr=None, inputs=None, base_rec=None, known=None, require_identity=False):
    """Stamp-check the base and the plan's artifacts (`ids` default: all), compare the references with the plan and (with
    `inputs`, the current shared fingerprints) the inputs each verification checked against, and the base vocabulary against the
    rinv's. `base_rec`: the base's record from an earlier check in the SAME stage (not re-hashed). `known` ({id: record}, the
    driver's per-stage memo): artifacts already stamp-checked in this stage are NOT hashed again (the driver holds the kernel
    lock, so nothing changes an artifact meanwhile; a successful `prune verify` of an id is always preceded by a failed check of it,
    so a memoized record is never one that a later verify replaced). A reused record (`base_rec`, `known`) is trusted only while the
    files it covers keep the identity recorded in it (`check_identity`; `require_identity`: a record without one is refused): any drift
    raises `IdentityDrift`, naming the file, before anything is compared. Returns {id: record}; raises StampError listing every problem."""
    specs = {p['id']: p for p in plan(model, pilot)}
    ids = list(ids) if ids else list(specs)
    if base_rec is not None:
        check_identity(base_rec, require_identity)
    base = base_rec if base_rec is not None else stamp_check([Path(base_dir) / f'{BASE_ID}.lsx'], phase3_only=True, lsr=lsr)[0]
    recs = {BASE_ID: base}
    known = known or {}
    fresh = [i for i in ids if i not in known]
    for i in ids:
        if i in known:
            check_identity(known[i], require_identity)
            recs[i] = known[i]
    if fresh:
        for i, r in zip(fresh, stamp_check(lsx_paths_for(model, base_dir, p4dir, fresh), lsr=lsr)):
            recs[i] = r
    hashes = {i: r['lsx_sha256'] for i, r in recs.items()}
    metas = {i: r.get('meta_sha256') for i, r in recs.items() if r.get('meta_sha256')}
    problems = [f'{i}: {p}' for i in ids for p in check_stamp_plan(recs[i], specs[i], hashes, metas)]
    if inputs is not None:
        problems += [f'{i}: {p}' for i in ids for p in check_inputs_current(recs[i], inputs)]
        problems += [f'{BASE_ID}: {p}' for p in check_base_vocab(base, inputs)]
    cfg = {(recs[i].get('config'), recs[i].get('config_sha256')) for i in ids}
    if len(cfg) > 1 or any(c != CONFIG or not h for c, h in cfg):
        problems.append(f'stamps disagree on the resolved quantization config or it is not {CONFIG}: {sorted(map(str, cfg))}')
    if problems:
        raise StampError('; '.join(problems))
    return recs


def config_of(rec):
    return {'config': rec.get('config'), 'config_sha256': rec.get('config_sha256')}


# ------------------------------------------------------------------------------------------ search done records
class DoneError(Exception):
    pass


class EmptyRunError(DoneError):
    pass


def parse_flags(args):
    """{flag: value or True} of an argv list (`--k 10 --count` -> {'--k': '10', '--count': True})."""
    out, i = {}, 0
    while i < len(args):
        a = args[i]
        if a.startswith('--'):
            if i + 1 < len(args) and not args[i + 1].startswith('--'):
                out[a] = args[i + 1]
                i += 2
                continue
            out[a] = True
        i += 1
    return out


def _search_expect(model, set_, art_id, lsx_sha256, algo, k, order, count, qid_list, ref_sha256, roster_ids, root=None,
                   pilot=False, query=None):  # `ref_sha256`: the hash itself (callers hash the reference once); `query`: a binding made BEFORE launch
    return {'format': 'p4-search-done v1', 'model': model, 'set': set_, 'artifact_id': art_id, 'lsx_sha256': lsx_sha256,
            'algo': algo, 'k': int(k), 'order': order if algo == 'maxscore' else None, 'count': bool(count),
            'query': query if query is not None else query_binding(model, set_, qid_list, root),
            'roster_sha256': sha256_bytes(roster_bytes(roster_ids)),
            'n_roster': len(roster_ids), 'reference_sha256': ref_sha256, 'pilot': bool(pilot)}


BOUND_FORMAT = 'p4-search-bound v1'


def bound_input_paths(model, set_, qid_list, ref, root=None):
    """The absolute paths of the files one search reads besides the artifact: query payload, qid file, restriction list, reference."""
    base = Path(root) if root else ROOT
    _fmt, queries, qids = QUERY_SETS[model][set_]
    lst = qid_list or SET_QID_LIST.get(set_)
    paths = [base / queries] + ([base / qids] if qids else []) + ([base / lst] if lst else []) + ([Path(ref)] if ref else [])
    return [os.path.abspath(p) for p in paths]


def bind_search_inputs(model, set_, qid_list, ref, root=None):
    """The inputs of one search, captured BEFORE it is launched (R5-03): the query binding (payload / qid file / restriction list
    hashes), the hash of the exhaustive reference, and the file identity of every one of those files. The done record is later
    written with THESE hashes, and only while every identity is still the bound one."""
    before = {p: file_identity(p) for p in bound_input_paths(model, set_, qid_list, ref, root)}
    bound = {'format': BOUND_FORMAT, 'query': query_binding(model, set_, qid_list, root),
             'reference_sha256': sha256_file(ref) if ref else None, 'identity': before}
    after = {p: file_identity(p) for p in before}
    if after != before:
        raise IdentityDrift('IDENTITY DRIFT: ' + ', '.join(sorted(p for p in before if after[p] != before[p])) + ' changed while its hash was taken')
    return bound


def check_bound_inputs(bound, expected_paths=None):
    """Raises `IdentityDrift` naming every bound search input whose identity is no longer the one captured before the launch. The
    binding must be one `bind_search_inputs` wrote and, given `expected_paths`, bind exactly those files (R6-3, Neon)."""
    if not isinstance(bound, dict) or bound.get('format') != BOUND_FORMAT or not isinstance(bound.get('identity'), dict):
        raise DoneError(f'the input binding is not a {BOUND_FORMAT!r} record')
    if expected_paths is not None and set(bound['identity']) != set(expected_paths):
        raise DoneError(f'the input binding covers {sorted(bound["identity"])}, not this search\'s inputs {sorted(expected_paths)}')
    drift = [p for p, was in (bound.get('identity') or {}).items() if file_identity(p) != was]
    if drift:
        raise IdentityDrift(f'IDENTITY DRIFT: {", ".join(sorted(drift))} changed while the search ran (its inputs were bound before the '
                            'launch; the output is not recorded)')


def build_search_done(model, set_, art_id, lsx_sha256, algo, k, order, count, qid_list, ref, args, outputs, roster_ids,
                      root=None, pilot=False, bound=None):
    """The completion record of one search output group. `outputs`: name -> path (run, report, perquery, roster; no
    `run` for a counters-only group). An ENTIRE empty run is refused here, loudly (it cannot happen at our budgets, so
    it means a broken query set or an artifact with every list empty); per-topic empty results are normal."""
    outs = {n: str(p) for n, p in outputs.items()}
    for n, p in outs.items():
        if not Path(p).is_file():
            raise DoneError(f'{art_id}/{set_}: output {n} {p} is missing')
    run_h, run_n = sha256_and_lines(outs['run']) if 'run' in outs else (None, None)     # ONE pass over the (large) run
    if 'run' in outs and run_n == 0:
        raise EmptyRunError(f'EMPTY RUN: {outs["run"]} has no result line for ANY of its {len(roster_ids)} queries '
                            f'(artifact {art_id}, set {set_}): every posting list of its queries is empty, or the query '
                            'set does not match the index; refusing to record it as complete')
    if Path(outs['roster']).read_bytes() != roster_bytes(roster_ids):
        raise DoneError(f'{outs["roster"]} is not the roster of the query file')
    if bound is not None:        # the PRE-launch hashes go into the record (a file replaced meanwhile makes the record fail its check)
        rec = _search_expect(model, set_, art_id, lsx_sha256, algo, k, order, count, qid_list, bound.get('reference_sha256'),
                             roster_ids, root, pilot, query=bound['query'])
    else:
        rec = _search_expect(model, set_, art_id, lsx_sha256, algo, k, order, count, qid_list,
                             sha256_file(ref) if ref else None, roster_ids, root, pilot)
    rec['args'] = list(args)
    rec['outputs'] = {n: (run_h if n == 'run' else sha256_file(p)) for n, p in outs.items()}
    rec['run_lines'] = run_n
    rec['date'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    return rec


def verify_search_done(done_path, model, set_, art_id, lsx_sha256, algo, k, order, count, qid_list, ref, roster_ids,
                       outputs, root=None, pilot=False, ref_sha256=None):
    """Raises DoneError unless the record exists and matches EVERYTHING: artifact hash, query payload / qid list /
    roster hashes, the semantic arguments, the exhaustive reference hash and every output file's hash. `ref_sha256`: the
    reference's hash when the caller already has it (the aggregator hashes each exhaustive Dev run once per artifact)."""
    p = Path(done_path)
    if not p.is_file():
        raise DoneError(f'{p} missing (output incomplete or from an earlier run)')
    try:
        rec = read_json(p)
    except ValueError as e:
        raise DoneError(f'{p}: unreadable ({e})')
    want = _search_expect(model, set_, art_id, lsx_sha256, algo, k, order, count, qid_list,
                          (ref_sha256 or sha256_file(ref)) if ref else None, roster_ids, root, pilot)
    for key, v in want.items():
        if rec.get(key) != v:
            raise DoneError(f'{p}: {key} differs (record {rec.get(key)!r}, expected {v!r})')
    fl = parse_flags(rec.get('args') or [])
    chk = [('--algo', algo), ('--k', str(k))]
    if algo == 'maxscore':
        chk += [('--order', order)]
        if bool(fl.get('--count')) != bool(count):
            raise DoneError(f'{p}: --count differs from the record arguments')
    if ref and fl.get('--check-against') is None:
        raise DoneError(f'{p}: the record arguments lack --check-against')
    if not ref and fl.get('--check-against') is not None:
        raise DoneError(f'{p}: the record arguments carry an unexpected --check-against')
    for flag, v in chk:
        if fl.get(flag) != v:
            raise DoneError(f'{p}: argument {flag} is {fl.get(flag)!r} in the record, expected {v!r}')
    outs = {n: str(q) for n, q in outputs.items()}
    if set(outs) != set(rec['outputs']):
        raise DoneError(f'{p}: output set {sorted(outs)} != recorded {sorted(rec["outputs"])}')
    for n, q in outs.items():
        if not Path(q).is_file() or sha256_file(q) != rec['outputs'][n]:
            raise DoneError(f'{p}: output {n} ({q}) changed or missing since it was recorded')
    if 'run' in outs and not rec.get('run_lines'):
        raise EmptyRunError(f'{p}: the recorded run is empty')
    return rec


# `runs.json` (written by `lsr prune build --f32-runs`): what a pruned-f32 run directory was made from. `keep` is the keep-set
# identity, `sets` the query bindings, `runs` the sha256 of every `<set>.trec`.
KEEP_KEYS = ('pipeline', 'arm', 'seed', 'retained', 'k_star', 'pt_counts_sha256', 'ptset_meta_sha256', 'vocab_sha256',
             'rinv_sha256_prefix')
SET_BINDING_KEYS = ('format', 'queries_sha256', 'qids_sha256', 'qid_list_sha256')


def check_f32_runs(f32_dir, art_id, k, expected_sets, bindings, meta_prune, hashes_out=None):
    """The FULL `runs.json` contract of one pruned-f32 run directory (never just 'a file exists'):
    artifact id, `k` and the set list equal the plan; `keep` equals the stamped artifact's meta.json `prune` fields; every
    set's format / queries / qids / qid-list hash equals the CURRENT `query_binding` of the planned set (`bindings`); every
    `runs[set]` equals the sha256 of the `.trec` on disk. Returns runs.json; raises DoneError listing every problem. `hashes_out`
    (a dict) receives {set: (sha256, lines)} of every run it verified, so callers never hash a run a second time."""
    f32_dir = Path(f32_dir)
    try:
        rj = read_json(f32_dir / 'runs.json')
    except (OSError, ValueError) as e:
        raise DoneError(f'{f32_dir}/runs.json unreadable: {e}')
    problems = []
    if rj.get('artifact_id') != art_id:
        problems.append(f'artifact_id {rj.get("artifact_id")!r} != {art_id!r}')
    if rj.get('k') != k:
        problems.append(f'k {rj.get("k")!r} != {k}')
    sets = rj.get('sets') if isinstance(rj.get('sets'), list) else []
    names = [s.get('name') for s in sets]
    if sorted(map(str, names)) != sorted(expected_sets):
        problems.append(f'sets {names} != {list(expected_sets)}')
    want_keep = {key: meta_prune.get(key) for key in KEEP_KEYS}
    if rj.get('keep') != want_keep:
        diff = sorted(key for key in KEEP_KEYS if (rj.get('keep') or {}).get(key) != want_keep[key])
        problems.append(f'keep differs from the stamped artifact meta.json ({diff})')
    for s in sets:
        b = bindings.get(s.get('name'))
        if b is None:
            continue
        for key in SET_BINDING_KEYS:
            if s.get(key) != b.get(key):
                problems.append(f'set {s.get("name")}: {key} {s.get(key)!r} != current {b.get(key)!r}')
    runs = rj.get('runs')
    if not isinstance(runs, dict) or sorted(runs) != sorted(map(str, names)):
        problems.append(f'runs hashes {sorted(runs) if isinstance(runs, dict) else runs!r} do not cover the sets {names}')
    else:
        for n in names:
            f = f32_dir / f'{n}.trec'
            if not f.is_file():
                problems.append(f'{n}.trec missing')
            else:
                h, nl = sha256_and_lines(f)
                if hashes_out is not None:
                    hashes_out[n] = (h, nl)
                if h != runs[n]:
                    problems.append(f'{n}.trec differs from the hash in runs.json')
    if problems:
        raise DoneError(f'{f32_dir}/runs.json: ' + '; '.join(problems))
    return rj


def build_f32_done(art_id, lsx_sha256, k, sets, f32_dir, rosters, expected_sets, bindings, meta_prune, meta_sha256=None):
    """Completion record of a pruned-f32 run directory: the full runs.json contract (`check_f32_runs`), every `<set>.trec`
    non-empty, every sidecar roster the query-file roster. Never written over runs that fail any of it."""
    f32_dir = Path(f32_dir)
    hashes = {}
    rj = check_f32_runs(f32_dir, art_id, k, expected_sets, bindings, meta_prune, hashes)
    names = [s['name'] for s in rj['sets']]
    rec = {'format': 'p4-f32-done v2', 'artifact_id': art_id, 'lsx_sha256': lsx_sha256, 'meta_sha256': meta_sha256, 'k': k,
           'sets': sorted(names), 'runs_json_sha256': sha256_file(f32_dir / 'runs.json'), 'runs': {}, 'rosters': {}}
    for s in names:
        run = f32_dir / f'{s}.trec'
        if hashes[s][1] == 0:
            raise EmptyRunError(f'EMPTY RUN: pruned-f32 run {run} has no result line for ANY query')
        ros = f32_dir / f'{s}.roster'
        if not ros.is_file() or ros.read_bytes() != roster_bytes(rosters[s]):
            raise DoneError(f'{ros} is missing or is not the query-file roster')
        rec['runs'][s] = hashes[s][0]
        rec['rosters'][s] = sha256_file(ros)
    rec['date'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    return rec


def verify_f32_done(done_path, art_id, lsx_sha256, k, f32_dir, rosters, expected_sets, bindings, meta_prune, meta_sha256=None):
    p = Path(done_path)
    if not p.is_file():
        raise DoneError(f'{p} missing')
    rec = read_json(p)
    f32_dir = Path(f32_dir)
    for key, v in (('format', 'p4-f32-done v2'), ('artifact_id', art_id), ('lsx_sha256', lsx_sha256), ('k', k),
                   ('sets', sorted(expected_sets))) + ((('meta_sha256', meta_sha256),) if meta_sha256 else ()):
        if rec.get(key) != v:
            raise DoneError(f'{p}: {key} differs (record {rec.get(key)!r}, expected {v!r})')
    hashes = {}
    check_f32_runs(f32_dir, art_id, k, expected_sets, bindings, meta_prune, hashes)
    if rec['runs_json_sha256'] != sha256_file(f32_dir / 'runs.json'):
        raise DoneError(f'{p}: runs.json changed')
    for s in expected_sets:
        if rec['runs'].get(s) != hashes[s][0]:      # the hash `check_f32_runs` just verified against runs.json: no second pass
            raise DoneError(f'{p}: {s}.trec changed')
        if rec['rosters'].get(s) != sha256_file(f32_dir / f'{s}.roster') or \
                (f32_dir / f'{s}.roster').read_bytes() != roster_bytes(rosters[s]):
            raise DoneError(f'{p}: {s}.roster changed or differs from the query-file roster')
    return rec


def fingerprint_of(stamp):
    """What a verification / identity record must still equal: the inputs the stamp checked against and the resolved config."""
    return {'inputs': {k: (stamp.get('inputs') or {}).get(k) for k in INPUT_KEYS}, **config_of(stamp)}


def keepcheck_ok(rec_path, stamp, pt_path, pipeline, all_terms=False, inputs=None):
    """A keep-check record is accepted only if its status is OK (SKIP for qp), its hashes are the CURRENT stamp's and its
    sealed fingerprint (rinv prefix, pt_counts, manifest, vocabulary, resolved config digest) equals the stamp's now (and
    the current inputs when given)."""
    rec = read_json(rec_path)
    want_status = 'SKIP' if pipeline == 'qp' else 'OK'
    problems = []
    if rec.get('status') != want_status:
        problems.append(f'status {rec.get("status")!r} != {want_status!r}')
    for k_rec, k_st in (('lsx_sha256', 'lsx_sha256'), ('meta_sha256', 'meta_sha256'), ('artifact_id', 'artifact_id')):
        if rec.get(k_rec) != stamp.get(k_st):
            problems.append(f'{k_rec} differs from the current stamp')
    if rec.get('pt_sha256') != sha256_file(pt_path):
        problems.append('pt_sha256 differs from the current pt_counts.tsv')
    if bool(rec.get('all_terms')) != bool(all_terms):
        problems.append('all_terms differs')
    if rec.get('fingerprint') != fingerprint_of(stamp):
        problems.append('the sealed source/config fingerprint differs from the current stamp (or the record is unsealed)')
    if inputs is not None:
        got = (rec.get('fingerprint') or {}).get('inputs') or {}
        problems += [f'fingerprint.{k} {got.get(k)!r} != current {inputs[k]!r}' for k in INPUT_KEYS if got.get(k) != inputs[k]]
        fp = rec.get('fingerprint') or {}
        problems += [f'fingerprint.{k} {fp.get(k)!r} != current {inputs[k]!r}' for k in CONFIG_KEYS
                     if k in inputs and fp.get(k) != inputs[k]]
    if problems:
        raise DoneError(f'{rec_path}: ' + '; '.join(problems))
    return rec


def seal_keepcheck(rec_path, stamp):
    """Adds the stamp's source/config fingerprint to a freshly written keep-check record (atomically), after checking that
    the record is for this very stamp. `phase4_check_keep.py` does not know the fingerprint."""
    rec = read_json(rec_path)
    if rec.get('lsx_sha256') != stamp.get('lsx_sha256') or rec.get('meta_sha256') != stamp.get('meta_sha256'):
        raise DoneError(f'{rec_path}: not the record of the current stamp; refusing to seal it')
    check_identity(stamp)       # the stamp's files must still be the ones it hashed at the moment the record is sealed (R4-03)
    atomic_write_text(rec_path, json.dumps(dict(rec, fingerprint=fingerprint_of(stamp))) + '\n')


# ------------------------------------------------------------------------------------------ identity gate
def identity_record(model, artifact, base_id, base_lsx, scratch_lsx, pt, ptmeta, rinv_vocab, inputs=None, config_files=()):
    """The success record of the r100 identity gate. It carries the fingerprints it was computed against: the current
    shared inputs (rinv prefix, pt_counts, manifest, vocabulary), the resolved config digest of the scratch artifact and
    the hashes of the config files that resolve it."""
    sm = read_json(str(scratch_lsx) + '.meta.json')
    pr = sm['prune']
    base_sha, base_voc = sha256_file(base_lsx), sha256_file(str(base_lsx) + '.vocab')          # each file is hashed ONCE
    scr_sha, scr_voc = sha256_file(scratch_lsx), sha256_file(str(scratch_lsx) + '.vocab')
    return {'format': 'p4-identity v3', 'model': model, 'artifact': artifact, 'base': base_id,
            'lsx_sha256': base_sha, 'vocab_sha256': base_voc,
            'scratch_lsx_sha256': scr_sha, 'scratch_vocab_sha256': scr_voc,
            'byte_identical': base_sha == scr_sha and base_voc == scr_voc,
            'fit_fingerprint': pr['fit_fingerprint'], 'pt_counts_sha256': sha256_file(pt),
            'ptset_meta_sha256': sha256_file(ptmeta), 'rinv_vocab_sha256': sha256_file(rinv_vocab),
            'rinv_sha256_prefix': (inputs or {}).get('rinv_sha256_prefix'), 'scratch_rinv_sha256_prefix': pr.get('rinv_sha256_prefix'),
            'config': pr.get('config'), 'config_sha256': pr.get('config_sha256'),
            'config_files_sha256': {str(f): sha256_file(f) for f in config_files},
            'date': time.strftime('%Y-%m-%dT%H:%M:%S%z')}


def identity_ok(gate_path, base_lsx, pt, ptmeta, rinv_vocab, inputs=None, config_files=(), config_ref=None):
    """The gate record is reused only while the base, every source/config fingerprint and the vocabulary are the ones it was
    computed with: rinv sha256[:16] (`inputs`), pt_counts, manifest, vocabulary, the config files that resolve the config
    and (when a current stamp supplies it as `config_ref`) the resolved config digest."""
    g = read_json(gate_path)
    want = {'lsx_sha256': sha256_file(base_lsx), 'vocab_sha256': sha256_file(str(base_lsx) + '.vocab'),
            'pt_counts_sha256': sha256_file(pt), 'ptset_meta_sha256': sha256_file(ptmeta),
            'rinv_vocab_sha256': sha256_file(rinv_vocab), 'byte_identical': True, 'format': 'p4-identity v3'}
    if inputs is not None:
        want['rinv_sha256_prefix'] = inputs['rinv_sha256_prefix']
        want['scratch_rinv_sha256_prefix'] = inputs['rinv_sha256_prefix']
    if config_files:
        want['config_files_sha256'] = {str(f): sha256_file(f) for f in config_files}
    if config_ref is not None:
        want['config'] = config_ref.get('config')
        want['config_sha256'] = config_ref.get('config_sha256')
    elif inputs is not None and 'config_sha256' in inputs:
        want['config'] = inputs['config']
        want['config_sha256'] = inputs['config_sha256']
    bad = [k for k, v in want.items() if g.get(k) != v]
    if bad:
        raise DoneError(f'{gate_path}: stale ({", ".join(bad)} differ); delete it to rerun the gate')
    return g


# ------------------------------------------------------------------------------------------ lexicon / cost
def read_lexicon(path):
    """(df, max_value) arrays of an .lsx lexicon (Phase 3 §2). Header: magic, u16 version, u16 flags, u16 block,
    u8 b, u8 reserved, u32 num_docs, u32 num_terms, u64 num_postings; lexicon at byte 64, V x 16 B {u64, u32 df, f32 max}.
    Empty lists have df 0 and max 0.0."""
    import numpy as np
    import struct
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        head = f.read(64)
    if len(head) < 64 or head[:8] != b'LSRLSX01':
        raise ValueError(f'{path}: bad magic')
    version = struct.unpack_from('<H', head, 8)[0]
    num_terms = struct.unpack_from('<I', head, 20)[0]
    num_postings = struct.unpack_from('<Q', head, 24)[0]
    if version != 1:
        raise ValueError(f'{path}: version {version}')
    if 64 + 16 * num_terms > size:
        raise ValueError(f'{path}: lexicon of {num_terms} terms does not fit the file')
    lex = np.memmap(path, dtype=np.dtype([('off', '<u8'), ('df', '<u4'), ('mx', '<f4')]), mode='r', offset=64, shape=(num_terms,))
    df = np.asarray(lex['df']).astype(np.int64)
    if int(df.sum()) != num_postings:
        raise ValueError(f'{path}: lexicon df sums to {int(df.sum())}, header says {num_postings}')
    return df, np.asarray(lex['mx']).astype(np.float64)


def query_cost(term_sets, df):
    """{qid: Σ_{t∈q} df_t} for EVERY query of a roster (empty queries cost 0). term_sets: [(qid, [term ids])]."""
    import numpy as np
    out = {}
    for qid, ts in term_sets:
        out[qid] = int(df[np.asarray(ts, dtype=np.int64)].sum()) if len(ts) else 0
    return out


def expected_cost_integer(df, n_t):
    """C = Σ_t (n_t + 1) · df_t (exact, Python ints)."""
    import numpy as np
    return int(sum(int(a) * int(b) for a, b in zip(np.asarray(df, dtype=np.int64).tolist(), (np.asarray(n_t) + 1).tolist())))


# ------------------------------------------------------------------------------------------ latency sessions
def bench_file(bench_dir, art_id, order, k, session, tag, ext='json'):
    return Path(bench_dir) / f'{art_id}.{order}.k{k}.{session}.{tag}.{ext}'


def session_seed(sid):
    return SEED + sid


def expected_session(model, kind, k, rho, pilot, timing=None):
    """(arms, order list, seed, session_id, per-run order, artifact for each arm) a valid session must have."""
    if kind == 'order':
        arms = list(ORDER_ARMS)
        sid = session_ids()[(k, ORDER_ARTIFACT_RHO)]
    else:
        arms = session_arms(model, rho, pilot, k, timing)
        sid = 0 if pilot else session_ids()[(k, rho)]
    seed = session_seed(sid)
    return {'arms': arms, 'order': mirrored_order(seed, arms), 'seed': seed, 'session_id': sid}


def _finite_pos(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _finite_nonneg(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def _check_bench_report(rep, label, art_id, order, k, n, qlist_base, problems):
    """One `lsx bench` report. Percentiles and means may be 0 (real microsecond timings give zero medians on tiny
    queries); a mean is required positive only where it is a divisor (the anchor-start mean, checked by the caller)."""
    def bad(msg):
        problems.append(f'{label}: {msg}')
    if rep.get('threads') != 1:
        bad(f'threads {rep.get("threads")} != 1')
    if rep.get('prefault') is not True:
        bad('no page-touch prefault')
    if rep.get('warmup_queries') != WARMUP:
        bad(f'warmup_queries {rep.get("warmup_queries")} != {WARMUP}')
    if not isinstance(rep.get('passes'), list) or len(rep['passes']) != PASSES:
        bad(f'passes {len(rep.get("passes") or [])} != {PASSES}')
        return
    if rep.get('counters') is not None:
        bad('a counting pass ran (--no-counters-pass is required)')
    if str(rep.get('algo')).lower() != 'maxscore':
        bad(f'algo {rep.get("algo")}')
    if str(rep.get('order')).lower() != order:
        bad(f'order {rep.get("order")} != {order}')
    if rep.get('k') != k:
        bad(f'k {rep.get("k")} != {k}')
    if rep.get('num_queries') != n:
        bad(f'num_queries {rep.get("num_queries")} != roster {n}')
    if os.path.basename(str(rep.get('lsx'))) != f'{art_id}.lsx':
        bad(f'lsx {rep.get("lsx")} is not {art_id}.lsx')
    if qlist_base is not None:
        if os.path.basename(str(rep.get('qid_list'))) != qlist_base:
            bad(f'qid_list {rep.get("qid_list")} is not {qlist_base}')
    elif rep.get('qid_list') is not None:
        bad(f'qid_list {rep.get("qid_list")} but the session has no restriction list')
    if not _finite_pos(rep.get('serving_peak_rss_bytes')):
        bad('serving_peak_rss_bytes missing')
    for i, p in enumerate(rep['passes']):
        if p.get('queries') != n:
            bad(f'pass {i + 1} timed {p.get("queries")} queries, roster has {n}')
        if not all(_finite_nonneg(p.get(f)) for f in ('mean_ms', 'median_ms', 'p95_ms', 'p99_ms')):
            bad(f'pass {i + 1} has non-finite or negative latency summaries')


def latency_from_micros(micros):
    """The summary `lsx bench` computes from per-query microseconds (mean, nearest-rank median / p95 / p99, max), in ms."""
    v = sorted(micros)
    n = len(v)

    def q(p):
        if not v:
            return 0.0
        r = min(max(math.ceil(p * n), 1), n)
        return v[r - 1] / 1e3
    return {'mean_ms': sum(v) / 1e3 / max(n, 1), 'median_ms': q(0.5), 'p95_ms': q(0.95), 'p99_ms': q(0.99),
            'max_ms': (v[-1] / 1e3) if v else 0.0, 'total_s': sum(v) / 1e6}


def _close(a, b):
    return isinstance(a, (int, float)) and abs(a - b) <= 1e-9 + 1e-9 * abs(b)


def _check_timings(path, roster_ids, label, problems, rep=None):
    """The per-query timing file: qids equal the roster in every pass, every value a non-negative integer of microseconds,
    and (with the report) the report's per-pass summaries are the ones recomputed from these values."""
    try:
        rows = read_tsv(path)
    except OSError as e:
        problems.append(f'{label}: timing file unreadable ({e})')
        return
    n = len(roster_ids)
    by, micros = {}, {}
    for r in rows:
        by.setdefault(r['pass'], []).append(r['qid'])
        try:
            us = int(r['micros'])
        except (KeyError, ValueError, TypeError):
            problems.append(f'{label}: micros {r.get("micros")!r} of {r.get("qid")} is not an integer')
            return
        if us < 0:
            problems.append(f'{label}: negative timing for {r["qid"]}')
            return
        micros.setdefault(r['pass'], []).append(us)
    if sorted(by) != [str(i + 1) for i in range(PASSES)] or any(v != roster_ids for v in by.values()):
        problems.append(f'{label}: timing qids differ from the roster in some pass ({ {k: len(v) for k, v in by.items()} }, '
                        f'roster {n})')
        return
    if rep is not None and isinstance(rep.get('passes'), list) and len(rep['passes']) == PASSES:
        for i, p in enumerate(rep['passes']):
            want = latency_from_micros(micros[str(i + 1)])
            for key in ('mean_ms', 'median_ms', 'p95_ms', 'p99_ms', 'max_ms'):
                if key in p and not _close(p[key], want[key]):
                    problems.append(f'{label}: pass {i + 1} {key} {p[key]!r} differs from the value recomputed from the timings ({want[key]!r})')


def session_files(bd, name, s):
    """{relative name: path} of every file a session's verdict rests on: session.json, the roster sidecar, every report and
    timing file of the permutation and (latency) the two anchors."""
    bd = Path(bd)
    kind = s.get('kind', 'latency')
    k, rho = s.get('k'), s.get('rho')
    files = {f'{name}.session.json': bd / f'{name}.session.json', f'{name}.roster': bd / f'{name}.roster'}
    seen = set()
    for arm in s.get('order', []):
        tag = 'run2' if arm in seen else 'run1'
        seen.add(arm)
        art = artifact_id('pq', 'a1', ORDER_ARTIFACT_RHO) if kind == 'order' else arm_artifact(arm, rho)
        order = arm if kind == 'order' else ORDER
        for ext in ('json', 'timings.tsv'):
            f = bench_file(bd, art, order, k, name, tag, ext)
            files[f.name] = f
    if kind == 'latency':
        for tag in ('anchor-start', 'anchor-end'):
            for ext in ('json', 'timings.tsv'):
                f = bench_file(bd, BASE_ID, 'ub', 10, name, tag, ext)
                files[f.name] = f
    return files


def hash_session_files(bd, name, s):
    out = {}
    for rel, p in session_files(bd, name, s).items():
        out[rel] = sha256_file(p) if Path(p).is_file() else None
    return out


def validate_session(bench_dir, name, model, pilot=False, timing=None, roster_ids=None, stamps=None,
                     require_terminal=False, expected_set=None, root=None, base_vocab=None):
    """The one validator (before publication, on resume, in the aggregator). Returns (ok, problems, info).
    `stamps`: {artifact id: current lsx_sha256}; `roster_ids`: the expected query roster of the session. A terminal VALID
    record is re-checked against everything it judged: the hashes of session.json, roster, every report and timing file,
    the CURRENT query bindings, and the summaries recomputed from the timing files. `base_vocab`: the current `vocab_sha256` of
    the unpruned base (`stamp-check --phase3-only`); a latency session must have recorded the same one for `U` (R3-06)."""
    bd = Path(bench_dir)
    problems, info = [], {}
    sj = bd / f'{name}.session.json'
    if not sj.is_file():
        return False, [f'{name}: no session.json'], info
    s = read_json(sj)
    info['session'] = s
    kind = s.get('kind', 'latency')
    if s.get('format') != SESSION_FORMAT:
        problems.append(f'format {s.get("format")!r} != {SESSION_FORMAT!r}')
    if (bd / f'{name}.VALID').exists() and (bd / f'{name}.INVALID').exists():
        problems.append('both VALID and INVALID markers exist')
    if s.get('model') != model:
        problems.append(f'model {s.get("model")!r} != {model!r}')
    if bool(s.get('pilot')) != bool(pilot):
        problems.append(f'pilot flag {s.get("pilot")!r} != {pilot!r}')
    k, rho = s.get('k'), s.get('rho')
    if kind not in ('latency', 'order') or k not in (10, 1000):
        return False, problems + [f'bad kind/k {kind}/{k}'], info
    try:
        exp = expected_session(model, kind, k, rho, pilot, timing)
    except (KeyError, ValueError) as e:
        return False, problems + [f'no expected session for kind={kind} k={k} rho={rho}: {e}'], info
    for key in ('arms', 'order', 'seed', 'session_id'):
        if s.get(key) != exp[key]:
            problems.append(f'{key} {s.get(key)!r} != expected {exp[key]!r}')
    if expected_set is not None and s.get('set') != expected_set:
        problems.append(f'query set {s.get("set")!r} != {expected_set!r}')
    n = s.get('n_queries')
    if roster_ids is not None:
        if s.get('roster_sha256') != sha256_bytes(roster_bytes(roster_ids)):
            problems.append('roster hash differs from the expected roster')
        n = len(roster_ids)
    if not isinstance(n, int) or n <= 0:
        return False, problems + ['no query roster size'], info
    qlist_base = os.path.basename(s['qid_list']) if s.get('qid_list') else None
    rids = roster_ids
    if rids is None:
        for cand in ([Path(s['roster_file'])] if s.get('roster_file') else []) + [bd / f'{name}.roster']:
            if cand.is_file():
                rids = read_qid_list(cand)
                break
    arts = s.get('artifacts') or {}

    order_art = artifact_id('pq', 'a1', ORDER_ARTIFACT_RHO)

    def art_for(arm):
        return order_art if kind == 'order' else arm_artifact(arm, rho)
    seen, runs = set(), []
    for arm in s['order']:
        tag = 'run2' if arm in seen else 'run1'
        seen.add(arm)
        runs.append((arm, tag))
    for arm, tag in runs:
        art = art_for(arm)
        order = arm if kind == 'order' else ORDER
        label = f'{arm}/{tag}'
        p = bench_file(bd, art, order, k, name, tag)
        if not p.is_file():
            problems.append(f'{label}: report {p.name} missing')
            continue
        rep = read_json(p)
        _check_bench_report(rep, label, art, order, k, n, qlist_base, problems)
        if rids is not None:
            _check_timings(bench_file(bd, art, order, k, name, tag, 'timings.tsv'), rids, label, problems, rep)
        info.setdefault('runs', {})[(arm, tag)] = p
        have = (arts.get(arm) or {}).get('lsx_sha256') if kind != 'order' else (arts.get('pq-a1') or {}).get('lsx_sha256')
        if not have:
            problems.append(f'{label}: session.json does not record the artifact hash')
        elif stamps is not None and stamps.get(art) != have:
            problems.append(f'{label}: artifact {art} is not the file this session was run on (hash differs)')
    if kind == 'latency':
        anchor = {}
        for tag in ('anchor-start', 'anchor-end'):
            p = bench_file(bd, BASE_ID, 'ub', 10, name, tag)
            if not p.is_file():
                problems.append(f'{tag}: report {p.name} missing')
                continue
            rep = read_json(p)
            _check_bench_report(rep, tag, BASE_ID, 'ub', 10, n, qlist_base, problems)
            if rids is not None:
                _check_timings(bench_file(bd, BASE_ID, 'ub', 10, name, tag, 'timings.tsv'), rids, tag, problems, rep)
            try:
                anchor[tag] = sum(x['mean_ms'] for x in rep['passes']) / len(rep['passes'])
            except (KeyError, TypeError, ZeroDivisionError):
                problems.append(f'{tag}: no pass means')
        have = (arts.get('U') or {}).get('lsx_sha256')
        if stamps is not None and have and stamps.get(BASE_ID) != have:
            problems.append('the unpruned base is not the file this session was run on')
        if base_vocab is not None:
            have_v = (arts.get('U') or {}).get('vocab_sha256')
            if not have_v:
                problems.append('session.json does not record the unpruned base vocabulary hash')
            elif have_v != base_vocab:
                problems.append('the unpruned base vocabulary is not the one this session was run with (vocab hash differs)')
        # The drift divides by the START mean: it must be positive; the end mean only has to be finite and non-negative.
        if len(anchor) == 2 and _finite_pos(anchor['anchor-start']) and _finite_nonneg(anchor['anchor-end']):
            drift = abs(anchor['anchor-end'] - anchor['anchor-start']) / anchor['anchor-start']
            info['drift'] = drift
            info['anchor'] = anchor
            if drift > DRIFT_LIMIT:
                problems.append(f'anchor drift {drift:.4f} exceeds {DRIFT_LIMIT}')
        else:
            problems.append('anchor summaries are missing, not finite, or the start mean is not positive')
    qset = s.get('query_set_name')
    if qset is not None or s.get('query') is not None:
        try:
            cur = query_binding(model, qset or 'dev', s.get('qid_list'), root)
        except (OSError, KeyError) as e:
            cur, problems = None, problems + [f'current query binding unreadable: {e}']
        if cur is not None and s.get('query') != cur:
            problems.append('the session query binding (payload / qid file / restriction hashes) differs from the current files')
    term = bd / f'{name}.terminal.json'
    if term.is_file():
        info['terminal'] = read_json(term)
    elif require_terminal:
        problems.append('no terminal record')
    t = info.get('terminal')
    if t:
        if t.get('status') not in ('VALID', 'INVALID'):
            problems.append('terminal record has no VALID/INVALID status')
        if t.get('status') == 'VALID':
            rec_in = t.get('inputs')
            now = hash_session_files(bd, name, s)
            if not isinstance(rec_in, dict):
                problems.append('terminal VALID record does not hash its inputs (session, roster, reports, timings)')
            elif rec_in != now:
                diff = sorted(x for x in set(rec_in) | set(now) if rec_in.get(x) != now.get(x))
                problems.append(f'terminal record inputs changed since it was written: {diff[:4]}')
            if t.get('query') is not None and t.get('query') != s.get('query'):
                problems.append('terminal record binds another query binding than the session')
            if problems:
                problems.append('terminal record says VALID but validation fails now')
        if require_terminal and t.get('status') != 'VALID':
            problems.append(f'terminal status {t.get("status")}')
    return not problems, problems, info


def list_sessions(bench_dir, kind=None):
    bd = Path(bench_dir)
    names = sorted(p.name[:-len('.session.json')] for p in bd.glob('p4-*.session.json')) if bd.is_dir() else []
    out = []
    for n in names:
        if kind is None or read_json(bd / f'{n}.session.json').get('kind', 'latency') == kind:
            out.append(n)
    return out


def query_input_identity(model, set_, qid_list=None, root=None):
    """{absolute path: file identity} of the query payload, its qid file and the restriction list of a query set."""
    base = Path(root) if root else ROOT
    fmt, queries, qids = QUERY_SETS[model][set_]
    lst = qid_list or SET_QID_LIST.get(set_)
    paths = [base / queries] + ([base / qids] if qids else []) + ([base / lst] if lst else [])
    return {os.path.abspath(p): file_identity(p) for p in paths}


def start_identity_problems(s):
    """The files of a session (every arm's artifact files, the query inputs) compared with the identities `session-start` recorded
    (R5-04). A file whose identity (inode, size, mtime, ctime) changed during the attempt makes it INVALID even when its bytes were
    restored: a latency attempt may only be accepted on the very files it started with."""
    si = s.get('start_identity')
    if not isinstance(si, dict) or not isinstance(si.get('artifacts'), dict) or not isinstance(si.get('query'), dict):
        return ['session.json carries no start identities (arm files and query inputs): the attempt cannot be shown to have run on one set of files']
    probs = []
    want = {v['id'] for v in (s.get('artifacts') or {}).values() if isinstance(v, dict) and v.get('id')}
    if s.get('kind', 'latency') == 'latency':
        want.add(BASE_ID)
    for art in sorted(want - set(si['artifacts'])):
        probs.append(f'no start identity recorded for the files of artifact {art}')
    for art, ident in sorted(si['artifacts'].items()):
        for p_, was in sorted(ident.items()):
            if file_identity(p_) != was:
                probs.append(f'arm file {p_} ({art}) changed identity since the session started')
    for p_, was in sorted(si['query'].items()):
        if file_identity(p_) != was:
            probs.append(f'query input {p_} changed identity since the session started')
    return probs


def finish_session(bench_dir, name, model, pilot=False, timing=None, roster_ids=None, stamps=None, root=None, base_vocab=None,
                   recheck=None, require_start_identity=False):
    """Validate and publish ONE atomic terminal record (VALID or INVALID, with its reasons). Never overwrites one. The
    record hashes everything it judged (session.json, roster, every report and timing file) and the query binding. `recheck` (a
    callable) runs immediately before the terminal record is sealed: it raises when a file under a stamp the validation relied on
    changed meanwhile (R4-03)."""
    bd = Path(bench_dir)
    term = bd / f'{name}.terminal.json'
    if term.exists():
        raise DoneError(f'{term} exists: an attempt is finished once')
    ok, problems, info = validate_session(bd, name, model, pilot, timing, roster_ids, stamps, root=root, base_vocab=base_vocab)
    s = info.get('session', {})
    ident = start_identity_problems(s) if (require_start_identity and s) else []
    if ident:
        ok, problems = False, problems + ident
    drift_only = (not ok) and all('anchor drift' in p for p in problems)
    rec = {'format': 'p4-session-terminal v2', 'session': name, 'status': 'VALID' if ok else 'INVALID',
           'cause': 'ok' if ok else ('identity' if ident else 'drift' if drift_only else 'validation'),
           'reason': (f'validated; anchor drift {info["drift"]:.4f} <= {DRIFT_LIMIT}' if ok and 'drift' in info else
                      'validated' if ok else '; '.join(problems)),
           'anchor_drift': info.get('drift'), 'k': s.get('k'), 'rho': s.get('rho'), 'attempt': s.get('attempt'),
           'inputs': hash_session_files(bd, name, s) if s else {}, 'query': s.get('query'),
           'date': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    if recheck is not None:
        recheck()
    atomic_write_json(term, rec)
    return rec


def seal_identity_invalid(bench_dir, name, problems):
    """R6-04: the terminal record of an attempt whose files changed while it ran (found BEFORE the stamps are refreshed at finish,
    or by the refresh itself). The attempt is closed INVALID with cause `identity`, so it is never classified later as abandoned."""
    bd = Path(bench_dir)
    term = bd / f'{name}.terminal.json'
    if term.exists():
        raise DoneError(f'{term} exists: an attempt is finished once')
    s = read_json(bd / f'{name}.session.json')
    rec = {'format': 'p4-session-terminal v2', 'session': name, 'status': 'INVALID', 'cause': 'identity',
           'reason': '; '.join(problems), 'anchor_drift': None, 'k': s.get('k'), 'rho': s.get('rho'), 'attempt': s.get('attempt'),
           'inputs': hash_session_files(bd, name, s), 'query': s.get('query'), 'date': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    atomic_write_json(term, rec)
    return rec


def abandon_open_attempts(bench_dir):
    """A session.json without a terminal record is a crashed attempt: close it as INVALID(abandoned), which does not
    count towards the three drift attempts. Returns the closed names."""
    bd, closed = Path(bench_dir), []
    for n in list_sessions(bd):
        if not (bd / f'{n}.terminal.json').exists():
            atomic_write_json(bd / f'{n}.terminal.json', {'format': 'p4-session-terminal v1', 'session': n, 'status': 'INVALID',
                                                          'cause': 'abandoned', 'reason': 'the attempt never finished (crash or kill)',
                                                          'anchor_drift': None, 'date': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
            closed.append(n)
    return closed


def session_summary(bench_dir, kind, k, rho=None):
    """(valid session name or None, drift-invalid attempts, all attempts) for a cell."""
    bd = Path(bench_dir)
    valid, drift_bad, allp = None, 0, 0
    for n in list_sessions(bd, kind):
        s = read_json(bd / f'{n}.session.json')
        if s.get('k') != k or (rho is not None and s.get('rho') != rho):
            continue
        t = bd / f'{n}.terminal.json'
        allp += 1
        if t.exists():
            tr = read_json(t)
            if tr['status'] == 'VALID':
                valid = valid or n
            elif tr.get('cause') != 'abandoned':
                drift_bad += 1
    return valid, drift_bad, allp


# ------------------------------------------------------------------------------------------ timing plan
def timing_plan_path(model, root=None):
    return Path(root) / f'results/phase4/{model}/timing_plan.json' if root else \
        Path(os.environ.get('RESULTS_ROOT', ROOT / 'results/phase4')) / model / 'timing_plan.json'


def _plan_digest(plan_):
    body = {k: v for k, v in plan_.items() if k != 'plan_sha256'}
    return sha256_bytes(json.dumps(body, sort_keys=True).encode())


def load_timing_plan(model, path=None, required=True):
    p = Path(path) if path else timing_plan_path(model)
    if not p.is_file():
        if required:
            raise DoneError(f'{p} missing: run `phase4_run.sh {model} timing` (frozen projection from the TRAIN pilot)')
        return None
    t = read_json(p)
    if t.get('format') != TIMING_PLAN_FORMAT or t.get('model') != model:
        raise DoneError(f'{p}: not a {TIMING_PLAN_FORMAT} for {model}')
    if t.get('plan_sha256') != _plan_digest(t):
        raise DoneError(f'{p}: plan_sha256 does not match its content (edited after freezing)')
    if t['pilot']['rss_decision'] != 'OK':
        raise DoneError(f'{p}: the pilot peak RSS decision is {t["pilot"]["rss_decision"]}: redesign before timing')
    return t


def project_hours(model, ms_u, prefault_s, nq, k1000_factor, open_s, prerun_s, cooldown_s, cells, include=None):
    """Projected wall hours of the latency stage: every arm of every cell costed at the unpruned U latency (a
    conservative upper bound; the pilot times only U/a0/a1 at one rho). run = open + prefault + (warm-up + passes·nq)·ms."""
    def run_s(k):
        ms = ms_u * (k1000_factor if k == 1000 else 1.0)
        return open_s + prefault_s + (WARMUP + PASSES * nq) * ms / 1000.0
    total = 0.0
    for cell, arms in cells.items():
        if include is not None and cell not in include:
            continue
        k = int(cell.split('-')[0][1:])
        total += 2 * len(arms) * run_s(k) + 2 * run_s(10) + prerun_s + cooldown_s
    return total / 3600.0


# ------------------------------------------------------------------------------------------ peak RSS
# `bench` is its OWN stage (R3-03d): a report's in-process peak RSS never stands in for a measured `quality`/`equiv` search peak.
RSS_STAGES = ('build', 'verify', 'search', 'bench', 'aggregate')
RSS_REQUIRED = ('build', 'verify', 'search', 'bench')   # the measured pilot stages the decision needs (aggregate cannot run on the pilot)
RSS_ABORT_EXIT = 4        # `rss-record --enforce`: the peak is above the limit (the driver aborts even when the command itself failed)
RSS_BASIS_FOOTPRINT = 'peak_memory_footprint'
RSS_BASIS_FALLBACK = 'max_rss_fallback (no "peak memory footprint" line)'


def parse_time_peaks(path):
    """{'max_rss': bytes | None, 'footprint': bytes | None} from `/usr/bin/time -l` (macOS: `maximum resident set size` and
    `peak memory footprint`, both bytes) or `-v` (GNU: `Maximum resident set size (kbytes)`, no footprint). macOS's max RSS counts
    clean read-only mmapped file pages (a 12 GB rinv on top of a ~10 GB grid), the footprint counts only dirty/anonymous memory:
    the 24 GB abort rule (spec §4.3) is enforced on the footprint (R3-03a)."""
    out = {'max_rss': None, 'footprint': None}
    for line in Path(path).read_text(errors='replace').splitlines():
        t = line.strip()
        if t.endswith('maximum resident set size'):
            out['max_rss'] = int(t.split()[0])
        elif t.endswith('peak memory footprint'):
            out['footprint'] = int(t.split()[0])
        elif t.startswith('Maximum resident set size'):
            out['max_rss'] = int(t.rsplit(':', 1)[1]) * 1024
    if out['max_rss'] is None and out['footprint'] is None:
        raise ValueError(f'{path}: no peak-RSS line (is the command wrapped in /usr/bin/time -l?)')
    return out


def enforced_peak(peaks):
    """(bytes, basis): the footprint when `time` printed one, else the max RSS (and the basis says so)."""
    if peaks.get('footprint') is not None:
        return peaks['footprint'], RSS_BASIS_FOOTPRINT
    if peaks.get('max_rss') is None:
        raise ValueError('no peak measurement')
    return peaks['max_rss'], RSS_BASIS_FALLBACK


def parse_time_file(path):
    """The ENFORCED peak in bytes (footprint, else max RSS) of a `/usr/bin/time -l` file."""
    return enforced_peak(parse_time_peaks(path))[0]


# What each REQUIRED RSS stage must have measured (R5-01): coverage is defined by WORKLOAD and parameters, never by the stage name. A
# row carries `params` (derived by `rss_params` from the argv of the wrapped command itself, so a caller cannot mislabel it) and a
# `workload` tag; `rss_workload_ok` re-derives the verdict from the params and the tag must agree.
RSS_WORKLOAD_TAGS = {'build': 'build:pruned-f32-chain', 'verify': 'verify:pruned-artifact', 'search': 'search:exhaustive-k1000-dev',
                     'bench': 'bench:timed-protocol'}


def _argv_flag(argv, name):
    argv = list(argv)
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None


def _argv_all(argv, name):
    argv = list(argv)
    return [argv[i + 1] for i, a in enumerate(argv) if a == name and i + 1 < len(argv)]


def rss_params(stage, argv, model=None):
    """The workload parameters of the wrapped command `argv` (an `lsr ...` command line): the pruned-f32 `build` (rho list, the sets of
    its `--f32-runs`), the `verify` (the artifact's rho), the `search` / `bench` (algorithm, k, query set, passes, warm-up, threads)."""
    p = {}
    if stage == 'build':
        rho = _argv_flag(argv, '--rho')
        p['rhos'] = [int(x) for x in rho.split(',') if x.strip().isdigit()] if rho else []
        names = []
        if '--f32-runs' in argv:
            for spec in _argv_all(argv, '--set'):
                for part in spec.split(','):
                    if part.startswith('name='):
                        names.append(part[5:])
        p['f32_sets'] = names
        k = _argv_flag(argv, '--k')
        p['f32_k'] = int(k) if names and k and k.isdigit() else None
    elif stage == 'verify':
        lsx = _argv_flag(argv, '--lsx') or ''
        m = re.search(r'-r(\d+)\.', os.path.basename(lsx))
        p['rho'] = int(m.group(1)) if m else None
    elif stage in ('search', 'bench'):
        k = _argv_flag(argv, '--k')
        p['algo'] = _argv_flag(argv, '--algo')
        p['k'] = int(k) if k and k.isdigit() else None
        q = _argv_flag(argv, '--queries')
        p['set'] = next((s_ for s_, (_f, qf, _i) in QUERY_SETS.get(model, {}).items() if qf == q), None) if q else None
        ql = _argv_flag(argv, '--qid-list')
        p['qid_list'] = os.path.basename(ql) if ql else None
        th = _argv_flag(argv, '--threads')
        p['threads'] = int(th) if th and th.isdigit() else None
        if stage == 'bench':
            pa, wu = _argv_flag(argv, '--passes'), _argv_flag(argv, '--warmup-queries')
            p['passes'] = int(pa) if pa and pa.isdigit() else None
            p['warmup'] = int(wu) if wu and wu.isdigit() else None
            p['prefault'] = '--no-prefault' not in argv
            p['counters_pass'] = '--no-counters-pass' not in argv
    return p


def rss_workload_ok(stage, params):
    """True iff `params` are those of the workload `stage` must have measured: a PRUNED chain build WITH pruned-f32 runs (the identity
    r100 build is not one); a verify of a PRUNED artifact; the exhaustive k=1000 search on the Dev set; the timed bench protocol
    (2 passes, the production warm-up, one thread). `aggregate` has no workload requirement."""
    p = params or {}
    if stage == 'build':
        return bool(p.get('rhos')) and all(0 < r < 100 for r in p['rhos']) and bool(p.get('f32_sets')) and p.get('f32_k') == 1000
    if stage == 'verify':
        return isinstance(p.get('rho'), int) and 0 < p['rho'] < 100
    if stage == 'search':
        return p.get('algo') == 'exhaustive' and p.get('k') == 1000 and p.get('set') == 'dev'
    if stage == 'bench':   # the pilot's timed protocol (R6-02): Train first-1,000, k in {10, 1000}, prefault on, no counters pass
        return (p.get('algo') == 'maxscore' and p.get('passes') == PASSES and p.get('warmup') == WARMUP and p.get('threads') == 1
                and p.get('k') in (10, 1000) and p.get('set') == 'train' and p.get('qid_list') == 'train-first1000.qids'
                and p.get('prefault') is True and p.get('counters_pass') is False)
    return True


def covering_params(stage):
    """Canonical parameters that satisfy `rss_workload_ok` (tests and `rss-record --workload-from-argv` agree on them)."""
    return {'build': {'rhos': [75, 50, 20], 'f32_sets': ['dl19', 'dl20'], 'f32_k': 1000}, 'verify': {'rho': 75},
            'search': {'algo': 'exhaustive', 'k': 1000, 'set': 'dev'},
            'bench': {'algo': 'maxscore', 'k': 10, 'set': 'train', 'qid_list': 'train-first1000.qids', 'passes': PASSES,
                      'warmup': WARMUP, 'threads': 1, 'prefault': True, 'counters_pass': False}}.get(stage, {})


def record_rss(rss_file, stage, label, peak_bytes, rc=0, max_rss=None, footprint=None, basis=None, params=None):
    """Append one measurement (one single O_APPEND write per row, so concurrent rows never interleave). `peak_rss_bytes` is the
    ENFORCED value (footprint, else max RSS); both raw values and the basis are kept for audit. `params` (see `rss_params`) and the
    derived `workload` tag say WHAT was measured: a row without them never counts as coverage of a required stage."""
    if stage not in RSS_STAGES:
        raise ValueError(f'unknown RSS stage {stage!r}')
    Path(rss_file).parent.mkdir(parents=True, exist_ok=True)
    params = dict(params) if params else {}
    workload = RSS_WORKLOAD_TAGS.get(stage, f'{stage}:any') if params and rss_workload_ok(stage, params) else f'{stage}:other'
    row = json.dumps({'stage': stage, 'label': label, 'peak_rss_bytes': int(peak_bytes), 'max_rss_bytes': max_rss,
                      'footprint_bytes': footprint, 'basis': basis or RSS_BASIS_FALLBACK, 'rc': int(rc),
                      'workload': workload, 'params': params, 'date': time.strftime('%Y-%m-%dT%H:%M:%S%z')}) + '\n'
    fd = os.open(rss_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, row.encode())
    finally:
        os.close(fd)


def _rss_rows(rss_file):
    if rss_file and Path(rss_file).is_file():
        return [json.loads(line) for line in Path(rss_file).read_text().splitlines() if line.strip()]
    return []


def row_peak(r):
    """The ENFORCED peak (bytes) of one `rss.jsonl` row. `rss-record` writes it as `peak_rss_bytes` (the `peak memory footprint` when
    `time` printed one, else the max RSS, and the row's `basis` says which); the raw `max_rss_bytes` / `footprint_bytes` are
    audit columns and are never read by a decision."""
    return int(r['peak_rss_bytes'])


def row_covers(r):
    """A row proves its stage only when the wrapped command succeeded (rc == 0) AND its workload is the required one (tag and params)."""
    st = r.get('stage')
    if int(r.get('rc', 0)) != 0:
        return False
    if st not in RSS_WORKLOAD_TAGS:
        return True
    return r.get('workload') == RSS_WORKLOAD_TAGS[st] and rss_workload_ok(st, r.get('params'))


def rss_by_stage(rss_file):
    """{stage: max enforced peak} over the rows of SUCCESSFUL wrapped commands (rc == 0) only: a crashed or killed run proves
    nothing about the stage (R3-03b); its rows count only through `rss_aborts`. (Peaks of ALL successful rows: coverage by
    workload is `rss_covered_stages`.)"""
    out = {}
    for r in _rss_rows(rss_file):
        if int(r.get('rc', 0)) == 0:
            out[r['stage']] = max(out.get(r['stage'], 0), row_peak(r))
    return out


def rss_covered_stages(rss_file):
    """The stages that hold at least one row of their REQUIRED workload (R5-01)."""
    return {r['stage'] for r in _rss_rows(rss_file) if row_covers(r)}


def rss_aborts(rss_file):
    """Rows of ANY exit status whose enforced peak is above the limit: each one is an ABORT (R3-03b)."""
    return [{'stage': r['stage'], 'label': r.get('label'), 'peak_rss_bytes': row_peak(r), 'rc': int(r.get('rc', 0))}
            for r in _rss_rows(rss_file) if row_peak(r) > RSS_LIMIT_BYTES]


def rss_decision(by_stage, required=RSS_REQUIRED, aborts=(), covered=None):
    """ABORT above 24 GB in ANY measured stage or in any recorded row (spec §4.3), INCOMPLETE while a required stage has no
    successful measurement OF ITS WORKLOAD (`covered`; default: every stage with a successful row), else OK."""
    if aborts or any(v > RSS_LIMIT_BYTES for v in by_stage.values()):
        return 'ABORT'
    covered = set(by_stage) if covered is None else set(covered)
    return 'OK' if all(st in covered for st in required) else 'INCOMPLETE'


def rss_verdict(rss_file, required=RSS_REQUIRED):
    """THE peak-RSS decision (R4-01): `(decision, per-stage peaks, rows above the limit)` from the wrapped-command rows of
    `rss_file` ONLY (footprint enforced, rc == 0 AND the required workload for coverage, any row over the limit aborts). The timing
    plan and `rss-gate` both call this and nothing else; the engine's own figures (build meta.json, bench reports) are reported,
    never decided on."""
    by, ab = rss_by_stage(rss_file), rss_aborts(rss_file)
    return rss_decision(by, required, ab, rss_covered_stages(rss_file)), by, ab


def rss_covered(rss_file, stage):
    """True iff `rss_file` holds a successful (rc == 0) wrapped measurement of the REQUIRED WORKLOAD of `stage`: a stage whose output is
    published but whose row was lost (a kill in between), or that only ran another workload (the identity r100 build, a k=10
    search, the thermal pre-run), is NOT covered and its measurement is repeated on resume."""
    return stage in rss_covered_stages(rss_file)


def rss_gate(model, pilot_rss_file, timing_path=None):
    """The check every FULL stage makes before it starts any work: the pilot measured build, verify, search and bench peaks, none
    above the limit (`rss_verdict`), and (when frozen) the timing plan's own decision is OK. Returns the per-stage peaks."""
    d, by, ab = rss_verdict(pilot_rss_file)
    if d != 'OK':
        raise DoneError(f'pilot peak-RSS decision is {d} (per stage {by}; rows above the limit {ab}; limit {RSS_LIMIT_BYTES}): run the pilot '
                        'build, verify, quality and bench stages (PILOT=1) and keep their RSS records before any full work')
    if timing_path and Path(timing_path).is_file():
        t = read_json(timing_path)
        if t.get('pilot', {}).get('rss_decision') != 'OK':
            raise DoneError(f'{timing_path}: its pilot RSS decision is {t.get("pilot", {}).get("rss_decision")}')
    return by


def canonical_train_first1000(model, root=None):
    """The Train timing roster, derived from the query FILE and the tune5k list (never from a derived file)."""
    base = Path(root) if root else ROOT
    first = set(read_qid_list(base / TUNE_QIDS)[:1000])
    return [q for q in roster(model, 'train', root=root) if q in first]


def make_timing_plan(model, pilot_bench_dir, pilot_lsx_dir, nq, k1000_factor=2.5, open_s=15.0, prerun_s=90.0,
                     cooldown_s=60.0, prefault_s_default=None, stamps=None, rss_file=None, root=None, base_vocab=None):
    """Reproducible projection from the TRAIN pilot (spec §10). The pilot's single VALID session is REVALIDATED first, against
    the canonical Train roster (query file + tune5k, first 1,000), the CURRENT query bindings, (`stamps`) the current stamps of its
    artifacts and (`base_vocab`) the current unpruned-base vocabulary (R4-04). The peak-RSS decision is `rss_verdict(rss_file)`:
    the wrapped commands' rows ONLY (R4-01). The artifact meta.json and bench-report peaks are recorded for reporting
    (`engine_reported_rss_bytes`) and never decide anything."""
    bd = Path(pilot_bench_dir)
    valid = []
    for n in list_sessions(bd, 'latency'):
        t = bd / f'{n}.terminal.json'
        if t.is_file() and read_json(t)['status'] == 'VALID':
            valid.append(n)
    if len(valid) != 1:
        raise DoneError(f'{bd}: expected exactly one VALID pilot session, found {len(valid)}')
    name = valid[0]
    canon = canonical_train_first1000(model, root)
    ok, problems, info = validate_session(bd, name, model, pilot=True, roster_ids=canon, stamps=stamps, require_terminal=True,
                                          expected_set='train-first1000', root=root, base_vocab=base_vocab)
    if not ok:
        raise DoneError(f'pilot session {name} no longer validates against the canonical Train inputs and the current stamps: {problems}')
    inputs, mss, pf, srv = {}, [], [], []
    for (arm, tag), p in info['runs'].items():
        rep = read_json(p)
        inputs[p.name] = sha256_file(p)
        srv += [rep['serving_peak_rss_bytes'], rep['peak_rss_bytes']]
        if arm == 'U':
            mss += [x['mean_ms'] for x in rep['passes']]
            pf.append(rep['prefault_s'])
    for tag in ('anchor-start', 'anchor-end'):
        p = bench_file(bd, BASE_ID, 'ub', 10, name, tag)
        inputs[p.name] = sha256_file(p)
    built = []
    for m in Path(pilot_lsx_dir).glob('*.lsx.meta.json'):
        v = read_json(m).get('peak_rss_bytes')
        if v:
            built.append(v)
            inputs[m.name] = sha256_file(m)
    decision, by, aborts = rss_verdict(rss_file)
    if rss_file and Path(rss_file).is_file():
        inputs[Path(rss_file).name] = sha256_file(rss_file)
    ms_u = sum(mss) / len(mss)
    prefault_s = max(pf) if pf else (prefault_s_default or 0.0)
    cells = {f'k{k}-r{r:03d}': default_session_arms(r) for k in (10, 1000) for r in RHOS}
    before = project_hours(model, ms_u, prefault_s, nq, k1000_factor, open_s, prerun_s, cooldown_s, cells)
    rule = model == 'splade' and before > SPLADE_STAGE_LIMIT_H
    if rule:
        for cell in cells:
            if cell.startswith('k1000-'):
                cells[cell] = [a for a in cells[cell] if a != 'pq-am1']
    after = project_hours(model, ms_u, prefault_s, nq, k1000_factor, open_s, prerun_s, cooldown_s, cells)
    peak = max(by.values()) if by else 0
    out = {'format': TIMING_PLAN_FORMAT, 'model': model, 'pilot_session': name, 'pilot_inputs_sha256': inputs,
           'params': {'queries_per_run': nq, 'warmup': WARMUP, 'passes': PASSES, 'k1000_factor': k1000_factor,
                      'k1000_factor_note': 'ASSUMPTION: the pilot times k=10 only; the k=1000 / k=10 latency ratio is not measured',
                      'open_overhead_s': open_s, 'prerun_s': prerun_s, 'cooldown_s': cooldown_s,
                      'cost_basis': 'every arm costed at the unpruned U latency (conservative upper bound)'},
           'pilot': {'ms_per_query_U_k10': ms_u, 'prefault_s': prefault_s, 'peak_rss_bytes': peak, 'rss_by_stage': dict(sorted(by.items())),
                     'rss_required_stages': list(RSS_REQUIRED), 'rss_limit_bytes': RSS_LIMIT_BYTES, 'rss_decision': decision,
                     'rss_basis': 'wrapped-command rows of rss.jsonl only (footprint enforced, rc == 0)',
                     'engine_reported_rss_bytes': {'build_meta_max': max(built) if built else None, 'bench_report_max': max(srv) if srv else None,
                                                   'note': 'reporting only: never part of the decision'},
                     'rss_rows_above_limit': aborts,
                     'aggregate_rss_note': 'the aggregate stage cannot run on the pilot; its peak is recorded by the full run (rss.jsonl)'},
           'projection': {'hours_before_rule': before, 'hours_after_rule': after, 'limit_hours': SPLADE_STAGE_LIMIT_H,
                          'rule_applicable': model == 'splade', 'rule_applied': rule,
                          'rule': 'SPLADE projected latency stage > 7 h: pq-am1 leaves the k=1000 sessions (spec §10)'},
           'cells': cells}
    out['plan_sha256'] = _plan_digest(out)
    return out


# ------------------------------------------------------------------------------------------ completion manifest
COMPLETE_FORMAT = 'p4-complete v1'
TRACKED_PERQUERY = ('dev.rr10_ta', 'dev.noresult', 'dl19.ndcg10_ta', 'dl19.noresult', 'dl20.ndcg10_ta', 'dl20.noresult')


def results_root():
    return Path(os.environ.get('RESULTS_ROOT', ROOT / 'results/phase4'))


def rel_to_root(p, root=None):
    p = Path(p).resolve()
    base = (Path(root) if root else ROOT).resolve()
    try:
        return str(p.relative_to(base))
    except ValueError:
        return str(p)


def hash_inputs(paths, root=None):
    """{label: {path, sha256}} of the files an aggregation read."""
    return {lab: {'path': rel_to_root(p, root), 'sha256': sha256_file(p)} for lab, p in sorted(paths.items())}


# Dev runs that spec §8 drops after aggregation (`cleanup` deletes exactly these): every Dev exhaustive run except the a0 / a1 /
# a0c chains' own. ONLY these may be missing from disk when a completion manifest is re-checked (R3-04).
CLEANUP_KEEP_PREFIXES = ('prune-pq-a0-r', 'prune-pq-a1-r', 'prune-pq-a0c-r')


def is_cleanup_target(path):
    p = Path(path)
    return p.suffix == '.trec' and p.parent.name == 'dev' and p.name.startswith('prune-') and not p.name.startswith(CLEANUP_KEEP_PREFIXES)


def _check_file(base, rel, want, what, memo, why):
    """`base/rel` has the sha256 `want`. A missing file is an error unless it is an explicit cleanup target."""
    f = base / rel
    if not f.is_file():
        if is_cleanup_target(rel):
            return
        raise DoneError(f'{why}: {what} ({rel}) is missing')
    key = str(f)
    if key not in memo:
        memo[key] = sha256_file(f)       # one hash per file per validation, however many records name it
    if memo[key] != want:
        raise DoneError(f'{why}: {what} ({rel}) changed since the manifest was written')


def _follow_nested(lab, rec, base, memo, why):
    """The files a bound record's verdict rests on, followed from the record itself: a latency terminal -> its session files
    (reports, timings, anchors, roster); an f32 `.done.json` -> `runs.json` -> every `.trec` (and roster); a search `.done.json`
    -> its run / report / per-query / roster outputs (their paths are stored in the manifest, their hashes must also be the
    ones the done record carries)."""
    f = base / rec['path']
    if not f.is_file():
        return
    if lab.startswith('terminal:'):
        t = read_json(f)
        if t.get('status') != 'VALID' or not isinstance(t.get('inputs'), dict):
            raise DoneError(f'{why}: {lab} is not a VALID terminal record with hashed inputs')
        for rel, h in t['inputs'].items():
            if h is None:
                raise DoneError(f'{why}: {lab} judged a missing file ({rel})')
            _check_file(base, Path(rec['path']).parent / rel, h, f'{lab} -> {rel}', memo, why)
    elif lab.startswith('f32done:'):
        d = read_json(f)
        rdir = Path(rec['path']).parent
        _check_file(base, rdir / 'runs.json', d['runs_json_sha256'], f'{lab} -> runs.json', memo, why)
        rj = read_json(base / rdir / 'runs.json')
        for s_, h in d['runs'].items():
            if (rj.get('runs') or {}).get(s_) != h:
                raise DoneError(f'{why}: {lab}: runs.json and the done record disagree on {s_}.trec')
            _check_file(base, rdir / f'{s_}.trec', h, f'{lab} -> {s_}.trec', memo, why)
        for s_, h in d['rosters'].items():
            _check_file(base, rdir / f'{s_}.roster', h, f'{lab} -> {s_}.roster', memo, why)
    elif lab.startswith('done:') and rec.get('files'):
        d = read_json(f)
        for name, fr in rec['files'].items():
            if (d.get('outputs') or {}).get(name) != fr['sha256']:
                raise DoneError(f'{why}: {lab}: the done record does not carry the recorded hash of its {name}')
            _check_file(base, fr['path'], fr['sha256'], f'{lab} -> {name}', memo, why)


def check_complete(model, res_root=None, root=None):
    """The aggregator's completion manifest for `model`: written only after every final table, matrix and roster was
    validated; binds them (and the qrels) to one generation, and the INPUTS the aggregation read (Phase 3 and oracle runs,
    the Phase 3 per-query files, every Phase 4 `.done.json` AND the files it names (runs, reports, per-query tables, rosters),
    each pruned-f32 `.done.json` and its `runs.json` / `.trec` runs, the latency terminal records AND the session / report /
    timing files they judged). signif / plots / cleanup call this first and refuse otherwise; any table, qrels file or input
    changed since is detected here. Each file is hashed once per call. A missing file is an error unless it is an explicit
    `cleanup` target (`is_cleanup_target`); the hash of such a run stays recorded for audit."""
    rr = Path(res_root) if res_root else results_root()
    mp = rr / model / 'complete.json'
    if not mp.is_file():
        raise DoneError(f'{mp} missing: run the aggregate stage to completion (no --partial) first')
    c = read_json(mp)
    if c.get('format') != COMPLETE_FORMAT or c.get('model') != model:
        raise DoneError(f'{mp}: not a {COMPLETE_FORMAT} for {model}')
    for rel, h in c['files'].items():
        if not (rr / model / rel).is_file() or sha256_file(rr / model / rel) != h:
            raise DoneError(f'{mp}: {rel} changed or is missing since the manifest was written')
    base = Path(root) if root else ROOT
    for s, h in c['qrels_sha256'].items():
        if sha256_file(base / QRELS[s]) != h:
            raise DoneError(f'{mp}: the {s} qrels changed since the manifest was written')
    memo = {}
    for lab, rec in (c.get('inputs') or {}).items():
        _check_file(base, rec['path'], rec['sha256'], f'input {lab}', memo, str(mp))
        _follow_nested(lab, rec, base, memo, str(mp))
    if not c.get('inputs'):
        raise DoneError(f'{mp}: the manifest does not bind the aggregation inputs')
    body = {k: v for k, v in c.items() if k != 'generation'}
    if sha256_bytes(json.dumps(body, sort_keys=True).encode()) != c['generation']:
        raise DoneError(f'{mp}: generation id does not match its content')
    return c


def cleanup_allowed(model, path, res_root=None, root=None):
    """True only if `path` is a run recorded in complete.json whose CURRENT hash equals the recorded one."""
    c = check_complete(model, res_root, root)
    want = rel_to_root(Path(path), root)
    for lab, rec in c['inputs'].items():
        if lab.startswith('run:') and rec['path'] == want:
            return Path(path).is_file() and sha256_file(path) == rec['sha256']
    return False


def cleanup_run(model, files, delete=False, res_root=None, root=None, log=print):
    """Spec §8 cleanup as ONE ATOMIC BATCH (R4-08). The completion manifest is validated ONCE; then the WHOLE batch is checked before
    anything is touched: every cleanup-target candidate must be recorded in complete.json and (when on disk) carry the recorded hash,
    otherwise nothing at all is deleted and the error names every offender. Only then are the targets removed, each re-hashed
    immediately before its own unlink (a file that changes after the batch check still stops the run). `files`: candidate Dev runs
    (non-targets are only reported as kept); without `delete` the batch is validated and listed. Returns (deleted_or_listed, kept)."""
    c = check_complete(model, res_root, root)
    recorded = {rec['path']: rec for lab, rec in c['inputs'].items() if lab.startswith('run:')}
    targets, kept, problems = [], [], []
    for f in files:
        rel = rel_to_root(Path(f), root)
        if not is_cleanup_target(rel):
            kept.append(str(f))
            continue
        rec = recorded.get(rel)
        if rec is None:
            problems.append(f'{f}: not a run recorded in complete.json')
            continue
        if not Path(f).is_file():
            continue                                        # already gone (an earlier cleanup)
        if sha256_file(f) != rec['sha256']:
            problems.append(f'{f}: changed since complete.json recorded it')
            continue
        targets.append((str(f), rec['sha256']))
    if problems:
        raise DoneError('refusing to delete ANYTHING (the batch is atomic): ' + '; '.join(problems))
    done = []
    for f, want in targets:
        if delete:
            if sha256_file(f) != want:                      # re-checked immediately before the unlink
                raise DoneError(f'refusing to delete {f}: it changed after the batch was checked ({len(done)} earlier runs already deleted)')
            os.unlink(f)
        log(f'{"DELETED" if delete else "WOULD DELETE"} {f}')
        done.append(f)
    return done, kept


def build_complete(model, files, qrels_sha256, extra, inputs=None):
    c = {'format': COMPLETE_FORMAT, 'model': model, 'files': dict(sorted(files.items())), 'qrels_sha256': qrels_sha256,
         'inputs': dict(sorted((inputs or {}).items())), **extra}
    c['generation'] = sha256_bytes(json.dumps(c, sort_keys=True).encode())
    return c


# ------------------------------------------------------------------------------------------ CLI
def _split_dashdash(argv):
    if '--' in argv:
        i = argv.index('--')
        return argv[:i], argv[i + 1:]
    return argv, []


def _stamp_arg(s):
    """The `--stamp` JSON of a done / f32 / keep-check call: refused unless it carries its file identity AND every file it covers
    still has it (exit IDENTITY_DRIFT_EXIT naming the file; the driver aborts the stage on that status)."""
    rec = json.loads(s)
    if not rec.get('ok', True) or 'lsx_sha256' not in rec:
        raise SystemExit(f'stamp record without lsx_sha256: {s[:200]}')
    try:
        check_identity(rec, require=True)
    except IdentityDrift as e:
        print(str(e), file=sys.stderr)
        sys.exit(IDENTITY_DRIFT_EXIT)
    except StampError as e:
        raise SystemExit(str(e))
    return rec


def _drift_exit(e):
    print(str(e), file=sys.stderr)
    sys.exit(IDENTITY_DRIFT_EXIT)


def _stamps_for_arms(model, arms, rho, base_dir, p4dir, pilot, kind, inputs=None, base_rec=None):
    """({id: lsx_sha256}, base vocab_sha256 or None, {id: file identities of its stamp files}) of the artifacts of a session."""
    ids = [BASE_ID] if kind == 'order' else sorted({arm_artifact(a, rho) for a in arms})
    if kind == 'order':
        ids = [artifact_id('pq', 'a1', ORDER_ARTIFACT_RHO)]
    recs = stamp_plan(model, base_dir, p4dir, [i for i in ids if i != BASE_ID], pilot, inputs=inputs, base_rec=base_rec,
                      require_identity=base_rec is not None)
    keep = {i: r for i, r in recs.items() if i in ids or i == BASE_ID}
    return ({i: r['lsx_sha256'] for i, r in keep.items()}, recs[BASE_ID].get('vocab_sha256'),
            {i: r.get('identity') for i, r in keep.items()})


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, tail = _split_dashdash(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def add(name, *flags, **kw):
        p = sub.add_parser(name, **kw)
        return p
    p = add('plan'); p.add_argument('model', choices=MODELS); p.add_argument('--pilot', action='store_true')
    p = add('qargs'); p.add_argument('model', choices=MODELS); p.add_argument('set')
    p = add('set-spec'); p.add_argument('model', choices=MODELS); p.add_argument('set')
    p = add('roster'); p.add_argument('model', choices=MODELS); p.add_argument('set'); p.add_argument('out'); p.add_argument('--qid-list')
    p = add('first-n'); p.add_argument('src'); p.add_argument('n', type=int); p.add_argument('out')
    p = add('permutation'); p.add_argument('seed', type=int); p.add_argument('arms', nargs='+')
    p = add('session-arms'); p.add_argument('model', choices=MODELS); p.add_argument('rho', type=int)
    p.add_argument('--k', type=int); p.add_argument('--pilot', action='store_true'); p.add_argument('--timing')
    p.add_argument('--default', action='store_true', help='spec default arms (dry runs only; real sessions need the frozen plan)')
    p = add('arm-artifact'); p.add_argument('model', choices=MODELS); p.add_argument('arm'); p.add_argument('rho', type=int)
    p = add('session-id'); p.add_argument('k', type=int); p.add_argument('rho', type=int)
    p = add('drift'); p.add_argument('start'); p.add_argument('end'); p.add_argument('limit', nargs='?', type=float, default=DRIFT_LIMIT)
    p = add('check-report'); p.add_argument('file')
    p = add('check-run'); p.add_argument('report'); p.add_argument('roster'); p.add_argument('--equiv', action='store_true')
    add('check-ptset')
    p = add('check-pt-counts'); p.add_argument('model', choices=MODELS); p.add_argument('pt'); p.add_argument('--vocab', required=True)
    p = add('stamps'); p.add_argument('model', choices=MODELS); p.add_argument('--base-dir', required=True)
    p.add_argument('--p4dir', required=True); p.add_argument('--pilot', action='store_true'); p.add_argument('--ids', nargs='*'); p.add_argument('--out')
    p.add_argument('--inputs'); p.add_argument('--base-record'); p.add_argument('--records-out')
    p.add_argument('--memo', help='per-stage memo file {id: record}: artifacts in it are not stamp-checked again; the checked ones are added')
    p = add('stamp-rec'); p.add_argument('file'); p.add_argument('id')
    p = add('check-built'); p.add_argument('--inputs', required=True); p.add_argument('lsx', nargs='+')
    p = add('cleanup-run'); p.add_argument('model', choices=MODELS); p.add_argument('--delete', action='store_true'); p.add_argument('files', nargs='*')
    p = add('inputs'); p.add_argument('--rinv', required=True); p.add_argument('--pt', required=True)
    p.add_argument('--ptset-meta', required=True); p.add_argument('--out', required=True)
    p.add_argument('--configs'); p.add_argument('--phase2-configs')
    p = add('stamp-for'); p.add_argument('lsx', nargs='+'); p.add_argument('--phase3-only', action='store_true'); p.add_argument('--inputs')
    p = add('rss-record'); p.add_argument('--file', required=True); p.add_argument('--stage', required=True, choices=RSS_STAGES)
    p.add_argument('--label', required=True); p.add_argument('--time-file', required=True); p.add_argument('--rc', type=int, default=0)
    p.add_argument('--enforce', action='store_true'); p.add_argument('--model', choices=MODELS)
    p = add('rss-gate'); p.add_argument('--model', required=True, choices=MODELS); p.add_argument('--pilot-file', required=True)
    p.add_argument('--timing')
    p = add('cleanup-check'); p.add_argument('model', choices=MODELS); p.add_argument('file')
    for nm in ('done',):
        p = add(nm); p.add_argument('action', choices=('bind', 'check', 'write'))
        p.add_argument('--out', help='bind: where the pre-launch binding of the search inputs goes')
        p.add_argument('--bound', help='write: the binding `done bind` made BEFORE the search was launched (required)')
        p.add_argument('--model', required=True, choices=MODELS); p.add_argument('--set', required=True, dest='set_')
        p.add_argument('--id', required=True); p.add_argument('--stamp', required=True)
        p.add_argument('--algo', required=True, choices=('exhaustive', 'maxscore')); p.add_argument('--k', type=int, required=True)
        p.add_argument('--order'); p.add_argument('--count', action='store_true'); p.add_argument('--qid-list')
        p.add_argument('--ref'); p.add_argument('--done', required=True); p.add_argument('--pilot', action='store_true')
        p.add_argument('--run'); p.add_argument('--report', required=True); p.add_argument('--perquery', required=True)
        p.add_argument('--roster', required=True)
    p = add('f32-done'); p.add_argument('action', choices=('check', 'write')); p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--id', required=True); p.add_argument('--stamp', required=True); p.add_argument('--dir', required=True)
    p.add_argument('--sets', nargs='+', required=True); p.add_argument('--k', type=int, default=1000)
    p.add_argument('--roster-dir'); p.add_argument('--pilot', action='store_true'); p.add_argument('--lsx')
    p = add('f32-runs-check'); p.add_argument('--model', required=True, choices=MODELS); p.add_argument('--id', required=True)
    p.add_argument('--lsx', required=True); p.add_argument('--dir', required=True); p.add_argument('--sets', nargs='+', required=True)
    p.add_argument('--k', type=int, default=1000); p.add_argument('--roster-dir'); p.add_argument('--pilot', action='store_true')
    p = add('keepcheck-ok'); p.add_argument('rec'); p.add_argument('--stamp', required=True); p.add_argument('--pt', required=True)
    p.add_argument('--pipeline', required=True); p.add_argument('--all-terms', action='store_true'); p.add_argument('--inputs')
    p = add('keepcheck-seal'); p.add_argument('rec'); p.add_argument('--stamp', required=True)
    p = add('identity'); p.add_argument('action', choices=('check', 'write')); p.add_argument('--model', required=True)
    p.add_argument('--gate', required=True); p.add_argument('--base-lsx', required=True); p.add_argument('--pt', required=True)
    p.add_argument('--ptset-meta', required=True); p.add_argument('--rinv-vocab', required=True)
    p.add_argument('--scratch-lsx'); p.add_argument('--artifact'); p.add_argument('--inputs')
    p.add_argument('--config-file', action='append', default=[]); p.add_argument('--config-ref')
    for nm in ('session-start', 'session-finish', 'session-status'):
        p = add(nm); p.add_argument('--model', required=True, choices=MODELS); p.add_argument('--bench-dir', required=True)
        p.add_argument('--base-dir', required=True); p.add_argument('--p4dir', required=True)
        p.add_argument('--pilot', action='store_true'); p.add_argument('--timing')
        p.add_argument('--kind', default='latency', choices=('latency', 'order'))
        p.add_argument('--k', type=int); p.add_argument('--rho', type=int); p.add_argument('--name')
        p.add_argument('--roster'); p.add_argument('--set-label'); p.add_argument('--qid-list'); p.add_argument('--attempt', type=int, default=1)
        p.add_argument('--set', dest='qset', default='dev'); p.add_argument('--inputs'); p.add_argument('--base-record')
    p = add('session-abandon'); p.add_argument('--bench-dir', required=True)
    p = add('session-cell'); p.add_argument('--bench-dir', required=True); p.add_argument('--kind', default='latency')
    p.add_argument('--k', type=int, required=True); p.add_argument('--rho', type=int)
    p = add('check-complete'); p.add_argument('model', choices=MODELS)
    p = add('timing-plan'); p.add_argument('model', choices=MODELS); p.add_argument('--pilot-bench-dir', required=True)
    p.add_argument('--pilot-lsx-dir', required=True); p.add_argument('--nq', type=int, required=True)
    p.add_argument('--out', required=True); p.add_argument('--k1000-factor', type=float, default=2.5)
    p.add_argument('--base-dir', required=True); p.add_argument('--inputs'); p.add_argument('--rss-file'); p.add_argument('--base-record')
    p.add_argument('--audit-dir', help='where the projection of a plan that is NOT OK is recorded for audit (default: next to --out)')
    p = add('rss-covered'); p.add_argument('--file', required=True); p.add_argument('--stage', required=True, choices=RSS_STAGES)
    a = ap.parse_args(argv)

    if a.cmd == 'plan':
        for r in plan(a.model, a.pilot):
            print('\t'.join([r['id'], r['pipeline'], r['arm'], str(r['rho']), r['kind'], r['chain'], r['prev'] or '-',
                             str(int(r['timed'])), str(int(r['f32']))]))
    elif a.cmd in ('qargs', 'set-spec'):
        fmt, q, ids = QUERY_SETS[a.model][a.set]
        if a.cmd == 'qargs':
            print(f'--format {fmt} --queries {q}' + (f' --qids {ids}' if ids else ''))
        else:
            print(f'format={fmt},queries={q}' + (f',qids={ids}' if ids else ''))
    elif a.cmd == 'roster':
        data = roster_bytes(roster(a.model, a.set, a.qid_list))
        try:
            same = Path(a.out).read_bytes() == data
        except FileNotFoundError:
            same = False
        if not same:  # an identical roster is left in place (same inode), so resumes do not replace it
            atomic_write_text(a.out, data.decode())
    elif a.cmd == 'first-n':
        ids = read_qid_list(a.src)[:a.n]
        if len(ids) != a.n:
            raise ValueError(f'{a.src}: fewer than {a.n} qids')
        text = ''.join(q + '\n' for q in ids)
        out = Path(a.out)
        if out.exists() and out.read_text() != text:
            raise ValueError(f'{out} exists and differs')
        if not out.exists():
            atomic_write_text(out, text)
    elif a.cmd == 'permutation':
        print(' '.join(mirrored_order(a.seed, a.arms)))
    elif a.cmd == 'session-arms':
        timing = None
        if not a.pilot and not a.default:
            timing = load_timing_plan(a.model, a.timing) if (a.timing or timing_plan_path(a.model).is_file()) else None
            if timing is None:
                raise SystemExit(f'no frozen timing plan for {a.model}: run `phase4_run.sh {a.model} timing` first')
        print(' '.join(session_arms(a.model, a.rho, a.pilot, a.k, timing)))
    elif a.cmd == 'arm-artifact':
        print(arm_artifact(a.arm, a.rho))
    elif a.cmd == 'session-id':
        print(session_ids()[(a.k, a.rho)])
    elif a.cmd == 'drift':
        d = anchor_drift(a.start, a.end)
        print('anchor_drift', d)
        sys.exit(0 if d <= a.limit else 1)
    elif a.cmd == 'check-report':
        check_equivalence(a.file)
    elif a.cmd == 'check-run':
        check_run(a.report, a.roster, a.equiv)
    elif a.cmd == 'check-ptset':
        m = check_ptset()
        print('train-pt ok n=%d' % m['n'])
    elif a.cmd == 'check-pt-counts':
        check_pt_counts(a.pt, a.model, a.vocab)
        print('pt_counts ok')
    elif a.cmd == 'stamps':
        known = read_json(a.memo) if a.memo and Path(a.memo).is_file() else {}
        try:
            recs = stamp_plan(a.model, a.base_dir, a.p4dir, a.ids, a.pilot, inputs=load_inputs(a.inputs) if a.inputs else None,
                              base_rec=_base_rec(a), known=known, require_identity=True)
        except IdentityDrift as e:
            _drift_exit(e)
        except (StampError, OSError, ValueError) as e:
            raise SystemExit(f'STAMPS NOT CURRENT: {e}')
        if a.memo:      # only a fully current, plan-consistent set is memoized
            atomic_write_json(a.memo, {**known, **{i: r for i, r in recs.items() if i != BASE_ID}})
        if a.out:
            atomic_write_json(a.out, {i: {'lsx_sha256': r['lsx_sha256'], 'meta_sha256': r.get('meta_sha256')} for i, r in recs.items()})
        if a.records_out:      # the FULL records, so the caller never stamp-checks the same artifact again (R3-02/R3-07)
            atomic_write_json(a.records_out, recs)
        print(f'{len(recs)} artifacts stamped and consistent with the plan')
    elif a.cmd == 'stamp-rec':
        print(json.dumps(read_json(a.file)[a.id]))
    elif a.cmd == 'check-built':
        probs = check_built(load_inputs(a.inputs), a.lsx)
        if probs:
            raise SystemExit('STALE ARTIFACTS (built or verified against other inputs than the current ones; nothing is rebuilt over '
                             'published artifacts, delete the named ones deliberately): ' + ' | '.join(probs))
        print(f'{len(a.lsx)} published artifacts match the current inputs')
    elif a.cmd == 'cleanup-run':
        try:
            done, kept = cleanup_run(a.model, a.files, a.delete)
        except (DoneError, OSError) as e:
            raise SystemExit(f'CLEANUP REFUSED: {e}')
        for f in kept:
            print(f'KEEP {f} (not a cleanup target)')
        print(f'{a.model}: {len(done)} runs {"deleted" if a.delete else "listed (set CONFIRM_CLEANUP=1 to delete)"}')
    elif a.cmd == 'inputs':
        if bool(a.configs) != bool(a.phase2_configs):
            raise SystemExit('inputs: give both --configs and --phase2-configs, or neither')
        cfgd = config_digest(a.configs, a.phase2_configs) if a.configs else None
        shared_inputs(a.rinv, a.pt, a.ptset_meta, cache=a.out, config=cfgd)   # writes the cache file itself (WITH `rinv_key`)
    elif a.cmd == 'stamp-for':
        try:
            recs = stamp_check(a.lsx, a.phase3_only)
            if a.inputs:
                cur = load_inputs(a.inputs)
                if a.phase3_only:
                    bad = [f'{Path(r["path"]).name}: {m}' for r in recs for m in check_base_vocab(r, cur)]
                else:
                    bad = [f'{r.get("artifact_id")}: {m}' for r in recs for m in check_inputs_current(r, cur)]
                if bad:
                    raise StampError('the stamp was verified against other inputs than the current ones: ' + '; '.join(bad))
            for r in recs:
                print(json.dumps(r))
        except IdentityDrift as e:       # BEFORE StampError (its base class): drift exits with IDENTITY_DRIFT_EXIT, not a generic failure
            _drift_exit(e)
        except StampError as e:
            raise SystemExit(f'STAMP NOT CURRENT: {e}')
    elif a.cmd == 'rss-record':
        try:
            peaks = parse_time_peaks(a.time_file)
            peak, basis = enforced_peak(peaks)
        except (ValueError, OSError) as e:
            raise SystemExit(f'cannot record the peak RSS of {a.stage}/{a.label}: {e}')
        # the workload comes from the argv of the wrapped command itself (after `--`), never from a caller's say-so (R5-01)
        record_rss(a.file, a.stage, a.label, peak, a.rc, peaks['max_rss'], peaks['footprint'], basis,
                   params=rss_params(a.stage, tail, a.model) if tail else None)
        gb = lambda v: 'n/a' if v is None else f'{v / 1e9:.2f} GB'
        print(f'peak {a.stage}/{a.label}: footprint {gb(peaks["footprint"])}, max RSS {gb(peaks["max_rss"])} (enforced: {basis} = {peak / 1e9:.2f} GB)')
        if a.enforce and peak > RSS_LIMIT_BYTES:   # ANY exit status: a killed run above the limit is still an abort
            print(f'RSS ABORT: {a.stage}/{a.label} peaked at {peak / 1e9:.1f} GB ({basis}) > {RSS_LIMIT_BYTES / 1e9:.0f} GB (spec §4.3)', file=sys.stderr)
            sys.exit(RSS_ABORT_EXIT)
    elif a.cmd == 'rss-gate':
        try:
            by = rss_gate(a.model, a.pilot_file, a.timing)
        except DoneError as e:
            raise SystemExit(f'RSS GATE: {e}')
        print('rss gate ok ' + ' '.join(f'{k}={v / 1e9:.2f}GB' for k, v in sorted(by.items())))
    elif a.cmd == 'rss-covered':
        sys.exit(0 if rss_covered(a.file, a.stage) else 1)
    elif a.cmd == 'cleanup-check':
        sys.exit(0 if cleanup_allowed(a.model, a.file) else 1)
    elif a.cmd == 'done':
        st = _stamp_arg(a.stamp)
        ids = roster(a.model, a.set_, a.qid_list)
        outs = {'report': a.report, 'perquery': a.perquery, 'roster': a.roster}
        if a.run:
            outs['run'] = a.run
        try:
            if a.action == 'bind':
                if not a.out:
                    raise SystemExit('done bind: --out is required')
                atomic_write_json(a.out, bind_search_inputs(a.model, a.set_, a.qid_list, a.ref))
            elif a.action == 'write':
                if not a.bound:
                    raise SystemExit('done write: --bound is required (bind the inputs BEFORE the launch: `done bind --out F`)')
                bound = read_json(a.bound)
                check_bound_inputs(bound, bound_input_paths(a.model, a.set_, a.qid_list, a.ref))   # its shape and coverage first (R6-3)
                rec = build_search_done(a.model, a.set_, a.id, st['lsx_sha256'], a.algo, a.k, a.order, a.count, a.qid_list, a.ref,
                                        tail, outs, ids, pilot=a.pilot, bound=bound)
                n = check_run(a.report, a.roster, equiv=bool(a.ref))
                rec['report_checked'] = {'num_queries': n, 'equivalence_full': bool(a.ref)}
                check_identity(st, require=True)        # sealed only while the artifact's files are still the ones the stamp hashed (R4-03)
                check_bound_inputs(bound)                # ... and the query / reference files the search read are still the bound ones (R5-03)
                atomic_write_json(a.done, rec)
            else:
                verify_search_done(a.done, a.model, a.set_, a.id, st['lsx_sha256'], a.algo, a.k, a.order, a.count, a.qid_list,
                                   a.ref, ids, outs, pilot=a.pilot)
        except IdentityDrift as e:
            _drift_exit(e)
        except (DoneError, ValueError, OSError) as e:
            print(f'{"EMPTY RUN" if isinstance(e, EmptyRunError) else "not done"}: {e}', file=sys.stderr)
            sys.exit(2 if isinstance(e, EmptyRunError) else 1)
    elif a.cmd in ('f32-done', 'f32-runs-check'):
        try:
            st = _stamp_arg(a.stamp) if a.cmd == 'f32-done' else None
            lsx = Path(a.lsx or (st or {}).get('lsx') or (st or {}).get('path') or '')
            meta_path = Path(str(lsx) + '.meta.json')
            if st is not None and st.get('meta_sha256') and sha256_file(meta_path) != st['meta_sha256']:
                raise DoneError(f'{meta_path} is not the meta.json the current stamp binds')
            meta_prune = read_json(meta_path)['prune']
            bindings = {s_: query_binding(a.model, s_, _pilot_qid_list(a.model, s_, a.pilot, a.roster_dir)) for s_ in a.sets}
            if a.cmd == 'f32-runs-check':
                check_f32_runs(a.dir, a.id, a.k, a.sets, bindings, meta_prune)
            else:
                rosters = {s_: roster(a.model, s_, _pilot_qid_list(a.model, s_, a.pilot, a.roster_dir)) for s_ in a.sets}
                done = Path(a.dir) / 'f32.done.json'
                if a.action == 'write':
                    try:      # a record that still validates is kept byte for byte: a rewrite would only change its `date`
                        verify_f32_done(done, a.id, st['lsx_sha256'], a.k, a.dir, rosters, a.sets, bindings, meta_prune, st.get('meta_sha256'))
                        return
                    except (DoneError, ValueError, OSError, KeyError):
                        pass
                    rec_ = build_f32_done(a.id, st['lsx_sha256'], a.k, a.sets, a.dir, rosters, a.sets, bindings, meta_prune,
                                          st.get('meta_sha256'))
                    check_identity(st, require=True)    # sealed only while the artifact's files are still the ones the stamp hashed (R4-03)
                    atomic_write_json(done, rec_)
                else:
                    verify_f32_done(done, a.id, st['lsx_sha256'], a.k, a.dir, rosters, a.sets, bindings, meta_prune, st.get('meta_sha256'))
        except IdentityDrift as e:
            _drift_exit(e)
        except (DoneError, ValueError, OSError, KeyError) as e:
            print(f'{"EMPTY RUN" if isinstance(e, EmptyRunError) else "not done"}: {e}', file=sys.stderr)
            sys.exit(2 if isinstance(e, EmptyRunError) else 1)
    elif a.cmd == 'keepcheck-ok':
        try:
            keepcheck_ok(a.rec, _stamp_arg(a.stamp), a.pt, a.pipeline, a.all_terms, load_inputs(a.inputs) if a.inputs else None)
        except (DoneError, OSError, ValueError) as e:
            print(f'keepcheck not current: {e}', file=sys.stderr)
            sys.exit(1)
    elif a.cmd == 'keepcheck-seal':
        try:
            seal_keepcheck(a.rec, _stamp_arg(a.stamp))
        except IdentityDrift as e:
            _drift_exit(e)
        except (DoneError, OSError, ValueError) as e:
            print(f'keepcheck not sealed: {e}', file=sys.stderr)
            sys.exit(1)
    elif a.cmd == 'identity':
        try:
            if a.action == 'write':
                atomic_write_json(a.gate, identity_record(a.model, a.artifact, BASE_ID, a.base_lsx, a.scratch_lsx, a.pt, a.ptset_meta, a.rinv_vocab,
                                                          load_inputs(a.inputs) if a.inputs else None, a.config_file))
            else:
                identity_ok(a.gate, a.base_lsx, a.pt, a.ptset_meta, a.rinv_vocab, load_inputs(a.inputs) if a.inputs else None,
                            a.config_file, json.loads(a.config_ref) if a.config_ref and a.config_ref != 'null' else None)
        except (DoneError, OSError, ValueError, KeyError) as e:
            print(f'identity gate not current: {e}', file=sys.stderr)
            sys.exit(1)
    elif a.cmd in ('session-start', 'session-finish', 'session-status'):
        _session_cmd(a)
    elif a.cmd == 'session-abandon':
        for n in abandon_open_attempts(a.bench_dir):
            print('abandoned', n)
    elif a.cmd == 'session-cell':
        valid, bad, allp = session_summary(a.bench_dir, a.kind, a.k, a.rho)
        print(f'VALID {valid} {bad}' if valid else f'NONE - {bad}')
    elif a.cmd == 'check-complete':
        c = check_complete(a.model)
        print(f'{a.model}: complete manifest {c["generation"][:12]} ok')
    elif a.cmd == 'timing-plan':
        out = Path(a.out)
        pil_ids = [p['id'] for p in plan(a.model, True)]
        try:
            recs = stamp_plan(a.model, a.base_dir, a.pilot_lsx_dir, pil_ids, True,
                              inputs=load_inputs(a.inputs) if a.inputs else None, base_rec=_base_rec(a), require_identity=True)
            stamps = {i: r['lsx_sha256'] for i, r in recs.items()}
            t = make_timing_plan(a.model, a.pilot_bench_dir, a.pilot_lsx_dir, a.nq, a.k1000_factor, stamps=stamps, rss_file=a.rss_file,
                                 base_vocab=recs[BASE_ID].get('vocab_sha256'))
            recheck_identities(recs)
        except IdentityDrift as e:
            _drift_exit(e)
        except (StampError, DoneError) as e:
            raise SystemExit(f'TIMING PLAN REFUSED: {e}')
        decision = t['pilot']['rss_decision']
        print(f'timing plan {t["plan_sha256"][:12]}: SPLADE rule applied={t["projection"]["rule_applied"]} '
              f'hours {t["projection"]["hours_before_rule"]:.2f} -> {t["projection"]["hours_after_rule"]:.2f}; '
              f'pilot peak RSS decision {decision} ({t["pilot"]["rss_by_stage"]})')
        audit_dir = Path(a.audit_dir) if a.audit_dir else out.parent
        stamp_ = f'{time.strftime("%Y%m%dT%H%M%S")}-{os.getpid()}'
        if decision != 'OK':
            # R4-02: only an OK plan is ever frozen. An INCOMPLETE / ABORT projection goes to an attempt-specific audit file and the
            # stage fails; the next run (after the missing measurement exists) can still freeze its plan.
            audit = audit_dir / f'{out.name}.attempt-{stamp_}.{decision}.json'
            atomic_write_json(audit, t)
            raise SystemExit(f'TIMING PLAN {decision}: NOT frozen (limit {RSS_LIMIT_BYTES / 1e9:.0f} GB, required stages {list(RSS_REQUIRED)}); '
                             f'projection recorded for audit only in {audit}: redesign or complete the pilot measurements, then rerun')
        if out.exists():
            old = read_json(out)
            if old.get('pilot', {}).get('rss_decision') != 'OK':      # a plan an earlier version froze although it was not OK: never a plan
                moved = audit_dir / f'{out.name}.replaced-{stamp_}.json'
                atomic_write_json(moved, old)
                print(f'replacing a frozen plan whose pilot RSS decision was not OK (kept for audit as {moved})')
                out.unlink()
            elif old.get('plan_sha256') != t['plan_sha256']:
                raise SystemExit(f'{out} is frozen and differs from the new projection (delete it deliberately to refit)')
        if not out.exists():
            atomic_write_json(out, t)


def _pilot_qid_list(model, set_, pilot, roster_dir):
    if pilot and set_ == 'dev' and roster_dir:
        return str(Path(roster_dir) / 'pilot-dev1000.qids')
    return None


def _session_cmd(a):
    bd = Path(a.bench_dir)
    timing = None
    if a.kind == 'latency' and not a.pilot:
        timing = load_timing_plan(a.model, a.timing)
    if a.cmd == 'session-start':
        k, rho = a.k, a.rho
        exp = expected_session(a.model, a.kind, k, rho, a.pilot, timing)
        ids = read_qid_list(a.roster)
        try:
            stamps, base_vocab, idents = _stamps_for_arms(a.model, exp['arms'], rho, a.base_dir, a.p4dir, a.pilot, a.kind,
                                                          load_inputs(a.inputs) if a.inputs else None, _base_rec(a))
        except IdentityDrift as e:
            _drift_exit(e)
        except StampError as e:
            print(f'STAMPS NOT CURRENT: {e}', file=sys.stderr)
            sys.exit(3)
        if a.kind == 'order':
            artifacts = {'pq-a1': {'id': artifact_id('pq', 'a1', ORDER_ARTIFACT_RHO), 'lsx_sha256': stamps[artifact_id('pq', 'a1', ORDER_ARTIFACT_RHO)]}}
        else:
            artifacts = {arm: {'id': arm_artifact(arm, rho), 'lsx_sha256': stamps[arm_artifact(arm, rho)]} for arm in exp['arms']}
            if 'U' in artifacts:
                artifacts['U']['vocab_sha256'] = base_vocab
        s = {'format': SESSION_FORMAT, 'session': a.name, 'kind': a.kind, 'model': a.model, 'k': k, 'rho': rho,
             'pilot': bool(a.pilot), 'attempt': a.attempt, **exp, 'set': a.set_label, 'n_queries': len(ids),
             'roster_sha256': sha256_bytes(roster_bytes(ids)), 'roster_file': str(a.roster),
             'qid_list': a.qid_list, 'query_set_name': a.qset, 'query': query_binding(a.model, a.qset, a.qid_list),
             'artifacts': artifacts,
             # R5-04: the identity of every file the attempt rests on, at its START; `session-finish` compares the CURRENT files
             'start_identity': {'artifacts': {i: v for i, v in idents.items() if v}, 'query': query_input_identity(a.model, a.qset, a.qid_list)},
             'date': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        atomic_write_json(bd / f'{a.name}.session.json', s)
        print(json.dumps({'arms': exp['arms'], 'order': exp['order'], 'seed': exp['seed']}))
        return
    ids = read_qid_list(a.roster) if a.roster else None
    if a.cmd == 'session-finish':
        # R6-04: the start identities are compared FIRST. A file that changed during the attempt seals it INVALID(identity) here,
        # before the stamp refresh below would stop at the drift (exit 5) and leave the attempt open.
        sess = read_json(bd / f'{a.name}.session.json')
        ident = start_identity_problems(sess)
        if ident:
            rec = seal_identity_invalid(bd, a.name, ident)
            print(rec['status'], rec['reason'])
            sys.exit(1)
    try:
        recs = stamp_plan(a.model, a.base_dir, a.p4dir, _session_ids(a, bd), a.pilot,
                          inputs=load_inputs(a.inputs) if a.inputs else None, base_rec=_base_rec(a), require_identity=True)
        stamps = {i: r['lsx_sha256'] for i, r in recs.items()}
        base_vocab = recs[BASE_ID].get('vocab_sha256')
    except IdentityDrift as e:
        if a.cmd == 'session-finish' and not (bd / f'{a.name}.terminal.json').exists():
            seal_identity_invalid(bd, a.name, [f'a file under a stamp changed during the attempt: {e}'])
        _drift_exit(e)
    except StampError as e:
        print(f'STAMPS NOT CURRENT: {e}', file=sys.stderr)
        sys.exit(3)
    if a.cmd == 'session-finish':
        try:
            rec = finish_session(bd, a.name, a.model, a.pilot, timing, ids, stamps, base_vocab=base_vocab,
                                 recheck=lambda: recheck_identities(recs), require_start_identity=True)
        except IdentityDrift as e:
            if not (bd / f'{a.name}.terminal.json').exists():
                seal_identity_invalid(bd, a.name, [f'a file under a stamp changed during the attempt: {e}'])
            _drift_exit(e)
        print(rec['status'], rec['reason'])
        sys.exit(0 if rec['status'] == 'VALID' else 1)
    ok, problems, _ = validate_session(bd, a.name, a.model, a.pilot, timing, ids, stamps, require_terminal=True, base_vocab=base_vocab)
    print('VALID' if ok else 'INVALID: ' + '; '.join(problems))
    sys.exit(0 if ok else 1)


def _base_rec(a):
    """The stage's single base stamp record, when the driver passed one (`--base-record`)."""
    return load_base_record(a.base_record, a.base_dir) if getattr(a, 'base_record', None) else None


def _session_ids(a, bd):
    s = read_json(bd / f'{a.name}.session.json')
    return sorted({v['id'] for v in s['artifacts'].values() if v['id'] != BASE_ID})


if __name__ == '__main__':
    main()
