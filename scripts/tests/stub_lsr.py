#!/usr/bin/env python3
"""A stand-in for `target/release/lsr` that ENFORCES the Rust contracts the static-pruning driver depends on (test sandbox only).

Implements `prune pt | build | verify | stamp-check`, `lsx search | bench`. It writes small deterministic files, and refuses
(exit 2, message on stderr) exactly what the real tool refuses: a missing roster / qid list, a `--nested-with` or
`--cost-match-from` reference without a CURRENT stamp, a partial artifact, `--f32-runs` overlapping `--out`, a resumed step
whose record differs, run directories whose `runs.json` binding or run files differ, `a0c` without references.
The record SCHEMAS are the real ones (checked against the Rust toy output by the opt-in real-binary test): `stamp-check` lines
(phase3_only with `lsx_sha256`; pruned with `inputs`, `config`, `config_sha256`, an OBJECT `cost_match_from`), the verify stamp,
`runs.json` (keep fields, per-set hashes, `runs`) and the meta.json `prune` record.
`prune build` has the Rust interrupted-build contract: a `.{id}.staging` directory (or a run staging `<runs>/<id>.staging`) is refused
unless `--recover-interrupted`, which removes them and the `.vocab` / `meta.json` of an artifact whose `.lsx` is absent (the `.lsx`
is published LAST), logging "[prune] removed interrupted-build leftover ..." to stderr; an `.lsx` without its side files stays refused.
`stamp-check --phase3-only` also prints `vocab_sha256` (the hash of the base `.lsx.vocab`).
Not a model of any numerical behavior. Environment: STUB_STATE (directory for counters), STUB_EMPTY_RUN=<artifact id>,
STUB_MISMATCH=1, STUB_DRIFT_SESSIONS=<n> (the first n anchor-end runs are 25% slower), STUB_CRASH_AT=<artifact id> (the build
"dies" with exit 137 after leaving that artifact's staging directory and side files without its `.lsx`),
STUB_RSS_FOOTPRINT / STUB_RSS_MAXRSS (bytes the fake `/usr/bin/time` would print: see `tests/sandbox.py`: `fake_time`), and
STUB_STATE/stampchecks.log (one line per artifact `stamp-check` hashed), STUB_MUTATE_DURING_SEARCH=`<queries>|<old>|<new>` (the query payload is
replaced while a search runs), STUB_TOUCH_DURING_BENCH=<file> (changed and restored during every bench run).
"""
import fcntl
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

CONFIG = 'kmeans-pt-p2-b4'
CONFIG_SHA256 = hashlib.sha256(b'stub-resolved-config').hexdigest()
VERIFIER = 'lsr prune verify v2'


def die(msg, code=2):
    print(f'stub-lsr: {msg}', file=sys.stderr)
    sys.exit(code)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def opts(argv, multi=('--set', '--cost-match-from', '--lsx', '--forbid-qids')):
    o, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a.startswith('--'):
            if a in ('--phase3-only', '--count', '--no-counters-pass', '--qsum', '--no-prefault', '--recover-interrupted', '--no-stamp'):
                o[a] = True
                i += 1
            else:
                vals = []
                i += 1
                while i < len(argv) and not (argv[i].startswith('--') and len(argv[i]) > 2):
                    vals.append(argv[i])
                    i += 1
                if a in multi:
                    o.setdefault(a, []).extend(vals)
                else:
                    o[a] = vals[0] if vals else True
        else:
            i += 1
    return o


def stamp_state(lsx):
    """(phase3_ok, prune stamp or None, problems)."""
    lsx = Path(lsx)
    p3 = Path(str(lsx) + '.verified.json')
    prob = []
    if not lsx.is_file():
        return False, None, [f'{lsx} missing']
    if not p3.is_file() or json.loads(p3.read_text()).get('lsx_sha256') != sha(lsx):
        prob.append('no current lsx verification stamp')
    ps = Path(str(lsx) + '.prune-verified.json')
    rec = None
    if ps.is_file():
        rec = json.loads(ps.read_text())
        meta = Path(str(lsx) + '.meta.json')
        if rec.get('verifier') != VERIFIER:
            prob.append('wrong verifier')
        if rec.get('lsx_sha256') != sha(lsx) or rec.get('meta_sha256') != sha(meta):
            prob.append('prune stamp does not match the current files')
        if rec.get('artifact_id') != lsx.name[:-len('.lsx')]:
            prob.append('artifact id does not match the file name')
        else:
            m = json.loads(meta.read_text())['prune']
            if rec.get('cost_match_from') != m.get('cost_match'):
                prob.append('the stamp cost_match_from differs from the record')
    else:
        prob.append('no prune stamp')
    return not any('lsx verification' in p for p in prob), rec, prob


def cmd_stamp_check(o):
    bad = 0
    if os.environ.get('STUB_STATE'):      # one line per artifact hashed: tests count the stamp-checks of a stage
        with open(Path(os.environ['STUB_STATE']) / 'stampchecks.log', 'a') as f:
            f.write(''.join(f'{Path(x).name}\n' for x in o['--lsx']))
    for lsx in o['--lsx']:
        ok3, rec, prob = stamp_state(lsx)
        if o.get('--phase3-only'):
            line = ({'lsx': lsx, 'ok': True, 'phase3_only': True, 'lsx_sha256': sha(lsx), 'vocab_sha256': sha(str(lsx) + '.vocab')} if ok3 else
                    {'lsx': lsx, 'ok': False, 'error': 'no current lsx verification stamp'})
        elif prob:
            line = {'lsx': lsx, 'ok': False, 'error': '; '.join(prob)}
        else:
            line = {'lsx': lsx, 'ok': True, 'artifact_id': rec['artifact_id'], 'lsx_sha256': rec['lsx_sha256'], 'meta_sha256': rec['meta_sha256'],
                    'nested_with': rec['nested_with'], 'cost_match_from': rec['cost_match_from'], 'inputs': rec['inputs'],
                    'config': CONFIG, 'config_sha256': CONFIG_SHA256, 'verifier': rec['verifier']}
        bad += not line['ok']
        print(json.dumps(line))
    sys.exit(1 if bad else 0)


def read_roster(fmt, queries, qid_list=None):
    if fmt != 'pretokenized':
        die(f'stub supports only pretokenized queries, got {fmt}')
    p = Path(queries)
    if not p.is_file():
        die(f'missing query file {p}')
    f = gzip.open(p, 'rt') if p.suffix == '.gz' else open(p)
    ids = [line.split('\t', 1)[0] for line in f if line.strip()]
    if qid_list:
        ql = Path(qid_list)
        if not ql.is_file():
            die(f'missing qid list {ql}')
        want = [x.strip() for x in ql.read_text().split('\n') if x.strip()]
        have = set(ids)
        if any(q not in have for q in want):
            die(f'qid list {ql} names qids that are not in {p}')
        keep = set(want)
        ids = [q for q in ids if q in keep]
    return ids


def cmd_pt(o):
    meta = Path(o['--ptset-meta'])
    m = json.loads(meta.read_text())
    root = (meta.parent / m['root']).resolve()
    spec = dict(kv.split('=', 1) for kv in o['--set'][0].split(','))
    if not Path(spec['qid-list']).is_file():
        die('missing roster')
    model = o['--model']
    pl = m['payloads'][model]
    if sha(root / spec['queries']) != pl['queries_sha256']:
        die('payload does not match the manifest')
    idx = Path(o['--index'])
    out = Path(o['--out'])
    out.parent.mkdir(parents=True, exist_ok=True)
    head = [('format_version', '1'), ('model', model), ('N', str(m['n'])), ('qids_sha256', m['qids_sha256']),
            ('payload_sha256', pl['queries_sha256']), ('payload_qids_sha256', pl.get('qids_sha256') or 'none'),
            ('ptset_meta_sha256', sha(meta)), ('vocab_sha256', sha(str(idx) + '.vocab'))]
    rows = '0\t3\t4008000000000000\n1\t2\t4000000000000000\n' if o.get('--qsum') else '0\t3\n1\t2\n'   # like lsr: qsum column only with --qsum
    out.write_text(''.join(f'# {k}={v}\n' for k, v in head) + rows)


def rho_list(s):
    r = [int(x) for x in s.split(',')]
    if not all(1 <= x <= 100 for x in r) or any(a <= b for a, b in zip(r, r[1:])):
        die('rho must be strictly decreasing percents in 1..=100')
    return r


def art_id(pipeline, arm, rho):
    return f'prune-{pipeline}-{arm}-r{rho:03d}.{CONFIG}.B128.fx'


_LOCKS = []      # held (open descriptors) until the process exits, like the Rust `build_lock` file


def build_lock(d):
    """The Rust build lock: an exclusive kernel lock on `<dir>/.prune-build.lock`, created if absent and PERSISTING afterwards as a
    hidden empty file. A second build on the same directory fails."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    path = d / '.prune-build.lock'
    fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        die(f'another prune build is writing to {str(d)!r} (lock {str(path)!r} is held)')
    _LOCKS.append(fd)


def cmd_build(o):
    out, f32 = Path(o['--out']), o.get('--f32-runs')
    build_lock(out)
    if f32:
        build_lock(f32)
    pt, meta = Path(o['--pt']), Path(o['--ptset-meta'])
    for p in (pt, meta, Path(o['--index'])):
        if not p.exists():
            die(f'missing input {p}')
    out.mkdir(parents=True, exist_ok=True)
    if f32:
        Path(f32).mkdir(parents=True, exist_ok=True)
        if Path(f32).resolve() == out.resolve() or str(Path(f32).resolve()).startswith(str(out.resolve()) + '/') or str(out.resolve()).startswith(str(Path(f32).resolve()) + '/'):
            die('--f32-runs and --out must be disjoint')
    pipeline, arm, rhos = o['--pipeline'], o['--arm'], rho_list(o['--rho'])
    if arm == 'a0c':
        if pipeline != 'pq' or rhos[0] >= 100:
            die('a0c needs pq and rho < 100')
        cm = o.get('--cost-match-from', [])
        if len(cm) != len(rhos):
            die(f'a0c needs one --cost-match-from per rho ({len(cm)} for {len(rhos)})')
        for r, p in zip(rhos, cm):
            ok3, rec, prob = stamp_state(p)
            if prob:
                die(f'--cost-match-from {p} has no current stamp: {"; ".join(prob)}')
            if rec['artifact_id'] != art_id('pq', 'a1', r):
                die(f'--cost-match-from {p} is not the pq-a1 artifact at rho {r}')
    sets = []
    for s in o.get('--set', []):
        spec = dict(kv.split('=', 1) for kv in s.split(','))
        if 'qid-list' in spec and not Path(spec['qid-list']).is_file():
            die(f'missing roster {spec["qid-list"]} for set {spec["name"]}')
        sets.append(spec)
    if f32 and not sets:
        die('--f32-runs needs --set')
    pt_h, mt_h = sha(pt), sha(meta)
    rinv_prefix, vocab_h = sha(o['--index'])[:16], sha(str(o['--index']) + '.vocab')
    ids = []
    recover = '--recover-interrupted' in o

    def leftover(path, expected=None):
        """`--recover-interrupted` removes ONLY regular files at sidecar paths and staging directories whose entries are all regular
        files a build stages there (`expected(name)`); anything else is refused and left intact (Rust: `not removing it`)."""
        path = Path(path)
        if not (path.exists() or path.is_symlink()):
            return
        if not recover:
            die(f'artifact staging path already exists: {path}')
        if expected is None:
            if path.is_symlink() or not path.is_file():
                die(f'{str(path)!r} is not a regular file; not removing it (inspect it by hand)')
            path.unlink()
        else:
            if path.is_symlink() or not path.is_dir():
                die(f'{str(path)!r} is not a directory; not removing it (inspect it by hand)')
            entries = list(path.iterdir())
            for e in entries:
                if e.is_symlink() or not e.is_file() or not expected(e.name):
                    die(f'{str(path)!r} holds {str(e)!r}, which a build never stages; not removing it (inspect it by hand)')
            for e in entries:
                e.unlink()
            path.rmdir()
        print(f'[prune] removed interrupted-build leftover {str(path)!r}', file=sys.stderr)
    for r in rhos:
        i = art_id(pipeline, arm, r)
        ids.append(i)
        files = [out / f'{i}{s}' for s in ('.lsx', '.lsx.vocab', '.lsx.meta.json')]
        staging = out / f'.{i}.staging'
        if recover:
            leftover(staging, lambda n, i=i: n in (f'{i}.lsx', f'{i}.lsx.vocab', f'{i}.lsx.meta.json'))
            if f32:
                leftover(Path(f32) / f'{i}.staging', lambda n: n == 'runs.json' or n in [f'{s_["name"]}.trec' for s_ in sets])
            if not (files[0].exists() or files[0].is_symlink()):      # the .lsx is published last
                leftover(files[1])
                leftover(files[2])
        else:
            if staging.exists():
                die(f'artifact staging path already exists: {staging}')
            if f32 and (Path(f32) / f'{i}.staging').exists():
                die(f'run staging path already exists: {Path(f32) / f"{i}.staging"}')
        present = [f.exists() or f.is_symlink() for f in files]
        if any(present) and not all(present):
            die(f'partial artifact {i}')
        cm = None
        if arm == 'a0c':
            ref = Path(o['--cost-match-from'][rhos.index(r)])
            cm = {'artifact_id': art_id('pq', 'a1', r), 'lsx_sha256': sha(ref), 'meta_sha256': sha(str(ref) + '.meta.json'),
                  'retained_cost': '1000'}
        rec = {'artifact_id': i, 'pipeline': pipeline, 'arm': arm, 'rho': r, 'pt_counts_sha256': pt_h, 'ptset_meta_sha256': mt_h,
               'seed': int(o.get('--seed', 13)), 'fit_fingerprint': 7, 'retained': 100 - r, 'k_star': {'pi_bits': '0', 'h': '0', 't': 0, 'd': r},
               'vocab_sha256': vocab_h, 'rinv_sha256_prefix': rinv_prefix, 'config': CONFIG, 'config_sha256': CONFIG_SHA256, 'cost_match': cm}
        if all(present):
            old = json.loads(files[2].read_text()).get('prune')
            if old != rec:
                die(f'existing {i} has another record than this chain step computes')
        elif os.environ.get('STUB_CRASH_AT') == i:
            staging.mkdir(parents=True, exist_ok=True)
            (staging / f'{i}.lsx').write_text('half written\n')
            (staging / f'{i}.lsx.vocab').write_text('v\n')
            files[1].write_bytes(b'v\n')
            files[2].write_text(json.dumps({'prune': rec, 'peak_rss_bytes': 5 * 10 ** 9}))
            if f32:
                (Path(f32) / f'{i}.staging').mkdir(parents=True, exist_ok=True)
            print(f'stub-lsr: killed while publishing {i}', file=sys.stderr)
            os._exit(137)
        else:
            base = Path(o['--index']).parent / 'lsx' / o['--model'] / f'{CONFIG}.B128.fx.lsx'
            if r == 100 and arm == 'a0':
                files[0].write_bytes(base.read_bytes())
                files[1].write_bytes(Path(str(base) + '.vocab').read_bytes())
            else:
                files[0].write_bytes(f'STUBLSX {i} {pt_h}\n'.encode())
                files[1].write_bytes(b'v\n')
            files[2].write_text(json.dumps({'prune': rec, 'peak_rss_bytes': 5 * 10 ** 9}))
        if f32 and pipeline == 'pq':
            d = Path(f32) / i
            keep = {key: rec[key] for key in ('pipeline', 'arm', 'seed', 'retained', 'k_star', 'pt_counts_sha256', 'ptset_meta_sha256',
                                              'vocab_sha256', 'rinv_sha256_prefix')}
            binding = {'artifact_id': i, 'k': int(o.get('--k', 1000)), 'keep': keep,
                       'sets': [{'name': s['name'], 'format': s['format'], 'queries_sha256': sha(s['queries']),
                                 'qids_sha256': sha(s['qids']) if s.get('qids') else None,
                                 'qid_list_sha256': sha(s['qid-list']) if s.get('qid-list') else None} for s in sets]}
            if d.exists():
                rj = d / 'runs.json'
                found = json.loads(rj.read_text()) if rj.is_file() else {}
                runs = found.pop('runs', None)
                if found != binding or not isinstance(runs, dict) or len(runs) != len(sets):
                    die(f'existing runs {d} are bound to something else')
                for s in sets:
                    f = d / f'{s["name"]}.trec'
                    if not f.is_file():
                        die(f'existing runs {d} lack {s["name"]}.trec')
                    if runs.get(s['name']) != sha(f):
                        die(f'existing run {f} differs from the run recorded in runs.json')
            else:
                d.mkdir(parents=True)
                for s in sets:
                    ids_q = read_roster(s['format'], s['queries'], s.get('qid-list'))
                    (d / f'{s["name"]}.trec').write_text(''.join(f'{q} Q0 d{q} 1 5.0 f32\n' for q in ids_q))
                (d / 'runs.json').write_text(json.dumps(dict(binding, runs={s['name']: sha(d / f'{s["name"]}.trec') for s in sets})))
    print(f'built {len(ids)} artifacts')


def cmd_verify(o):
    lsx = Path(o['--lsx'][0])
    i = lsx.name[:-4]
    for p in (o['--pt'], o['--ptset-meta'], o['--index']):
        if not Path(p).exists():
            die(f'missing input {p}')
    meta = json.loads(Path(str(lsx) + '.meta.json').read_text())['prune']
    if meta['artifact_id'] != i:
        die('artifact id differs from the file name')
    inputs = {'rinv_sha256_prefix': sha(o['--index'])[:16], 'pt_counts_sha256': sha(o['--pt']), 'ptset_meta_sha256': sha(o['--ptset-meta']),
              'vocab_sha256': sha(str(o['--index']) + '.vocab')}
    for key, val in (('rinv_sha256_prefix', inputs['rinv_sha256_prefix']), ('pt_counts_sha256', inputs['pt_counts_sha256']),
                     ('ptset_meta_sha256', inputs['ptset_meta_sha256']), ('vocab_sha256', inputs['vocab_sha256'])):
        if meta[key] != val:
            die(f'the artifact was built from other inputs ({key} differs)')
    refs = {}
    for flag in ('--nested-with', '--cost-match-from'):
        if flag in o:
            ref = o[flag][0] if isinstance(o[flag], list) else o[flag]
            ok3, rec, prob = stamp_state(ref)
            if prob:
                die(f'{flag} {ref} has no current stamp: {"; ".join(prob)}')
            if flag == '--nested-with':
                refs[flag] = {'artifact_id': rec['artifact_id'], 'lsx_sha256': rec['lsx_sha256']}
            else:
                refs[flag] = {'artifact_id': rec['artifact_id'], 'lsx_sha256': rec['lsx_sha256'], 'meta_sha256': rec['meta_sha256'],
                              'retained_cost': '1000'}
    if meta['arm'] == 'a0c' and refs.get('--cost-match-from') != meta['cost_match']:
        die('a0c needs --cost-match-from equal to the recorded cost match')
    body = json.dumps({
        'artifact_id': i, 'model': o.get('--model', 'deepimpact'), 'lsx_stamp': {'lsx_sha256': sha(lsx)}, 'lsx_sha256': sha(lsx),
        'meta_sha256': sha(str(lsx) + '.meta.json'), 'retained': meta['retained'], 'retained_cost': '1000', 'k_star': meta['k_star'],
        'fit_fingerprint': meta['fit_fingerprint'], 'inputs': inputs,
        'nested_with': refs.get('--nested-with'), 'cost_match_from': refs.get('--cost-match-from'), 'verifier': VERIFIER})
    dest = Path(str(lsx) + '.prune-verified.json')
    if o.get('--no-stamp'):   # like lsr: publish nothing; an existing stamp must hold exactly these bytes
        if dest.exists() and dest.read_text() != body:
            die(f'{dest} differs from this verification\'s result')
        return
    (Path(str(lsx) + '.verified.json')).write_text(json.dumps({'lsx_sha256': sha(lsx)}))
    tmp = Path(f'{dest}.tmp-{os.getpid()}')
    tmp.write_text(body)
    os.replace(tmp, dest)                  # published like lsr: a new inode every time


def cmd_search(o, bench):
    lsx = Path(o['--lsx'][0])
    if not lsx.is_file():
        die(f'missing {lsx}')
    ok3, rec, prob = stamp_state(lsx)
    if not ok3:
        die('index is not verified')
    ids = read_roster(o['--format'], o['--queries'], o.get('--qid-list'))
    n, k, algo = len(ids), int(o['--k']), o['--algo']
    art = lsx.name[:-4]
    if os.environ.get('STUB_EMPTY_RUN') == art and not bench:
        ids_out = []
    else:
        ids_out = ids
    if not bench:
        if '--out-run' in o:
            Path(o['--out-run']).parent.mkdir(parents=True, exist_ok=True)
            Path(o['--out-run']).write_text(''.join(f'{q} Q0 d{q} 1 5 {o["--run-name"]}\n' for q in ids_out))
        if '--perquery' in o:
            Path(o['--perquery']).parent.mkdir(parents=True, exist_ok=True)
            Path(o['--perquery']).write_text('qid\tmicros\tcursors\tdropped_zero_ub\tanalytical_cost\torig_cost\tskipped_terms\tscale_exp\n' +
                                             ''.join(f'{q}\t1\t2\t0\t10\t10\t0\t22\n' for q in ids))
        eq = None
        if '--check-against' in o:
            ref = Path(o['--check-against'])
            if not ref.is_file():
                die(f'missing reference {ref}')
            mism = 1 if os.environ.get('STUB_MISMATCH') == '1' else 0
            eq = {'checked': n, 'mismatches': mism}
        rep = {'argv': sys.argv, 'lsx': str(lsx), 'queries': o['--queries'], 'qid_list': o.get('--qid-list'), 'algo': algo,
               'order': o.get('--order') if algo == 'maxscore' else None, 'k': k, 'num_queries': n, 'peak_rss_bytes': 1, 'threads': 12,
               'counters': {'cursors': 1.0} if '--count' in o else {}, 'equivalence': eq}
        if '--report' in o:
            Path(o['--report']).parent.mkdir(parents=True, exist_ok=True)
            Path(o['--report']).write_text(json.dumps(rep))
        mut = os.environ.get('STUB_MUTATE_DURING_SEARCH')        # `<queries path>|<old>|<new>`: another payload (same qids) appears WHILE the search runs
        if mut:
            qpath, old, new = mut.split('|')
            if qpath == o['--queries']:
                tmp = Path(qpath + '.mut')
                tmp.write_text(Path(qpath).read_text().replace(old, new))
                os.replace(tmp, qpath)
        sys.exit(1 if eq and eq['mismatches'] else 0)
    # bench
    mean = 2.0
    label = o.get('--report', '')
    state = Path(os.environ.get('STUB_STATE', '/tmp'))
    if '.anchor-end.' in label and int(os.environ.get('STUB_DRIFT_SESSIONS', '0')) > 0:
        cnt = state / 'anchor_end_count'
        c = int(cnt.read_text()) if cnt.exists() else 0
        if c < int(os.environ['STUB_DRIFT_SESSIONS']):
            mean = 2.5
        cnt.write_text(str(c + 1))
    passes = int(o.get('--passes', 2))
    # every query takes the same time: the summaries are exactly those recomputed from the per-query timings
    pl = {'queries': n, 'total_s': n * round(mean * 1000) / 1e6, 'mean_ms': round(mean * 1000) / 1e3, 'median_ms': round(mean * 1000) / 1e3,
          'p95_ms': round(mean * 1000) / 1e3, 'p99_ms': round(mean * 1000) / 1e3, 'max_ms': round(mean * 1000) / 1e3}
    rep = {'argv': sys.argv, 'lsx': str(lsx), 'queries': o['--queries'], 'qid_list': o.get('--qid-list'), 'algo': algo, 'order': o.get('--order'),
           'k': k, 'num_queries': n, 'peak_rss_bytes': 2 * 10 ** 9, 'threads': 1, 'prefault': '--no-prefault' not in o, 'prefault_s': 0.5,
           'warmup_queries': int(o.get('--warmup-queries', 200)), 'passes': [pl] * passes, 'serving_peak_rss_bytes': 10 ** 9,
           'counters': None if '--no-counters-pass' in o else {'cursors': 1.0}, 'equivalence': None}
    if '--report' in o:
        Path(o['--report']).parent.mkdir(parents=True, exist_ok=True)
        Path(o['--report']).write_text(json.dumps(rep))
    touch = os.environ.get('STUB_TOUCH_DURING_BENCH')       # a file is changed and then restored byte for byte while a latency run executes
    if touch:
        orig = Path(touch).read_bytes()
        Path(touch).write_bytes(orig + b' ')
        Path(touch).write_bytes(orig)
    if '--timings' in o:
        Path(o['--timings']).write_text('qid\tpass\tmicros\n' + ''.join(f'{q}\t{p + 1}\t{round(mean * 1000)}\n' for p in range(passes) for q in ids))


def main():
    a = sys.argv[1:]
    if a[:2] == ['prune', 'stamp-check']:
        cmd_stamp_check(opts(a[2:]))
    elif a[:2] == ['prune', 'config-digest']:
        o = opts(a[2:])
        if o.get('--config') != CONFIG:
            die(f'config {o.get("--config")} not in {o.get("--configs")}')
        print(json.dumps({'config': CONFIG, 'config_sha256': CONFIG_SHA256}))
    elif a[:2] == ['prune', 'pt']:
        cmd_pt(opts(a[2:]))
    elif a[:2] == ['prune', 'build']:
        cmd_build(opts(a[2:]))
    elif a[:2] == ['prune', 'verify']:
        cmd_verify(opts(a[2:]))
    elif a[:2] == ['lsx', 'search']:
        cmd_search(opts(a[2:]), False)
    elif a[:2] == ['lsx', 'bench']:
        cmd_search(opts(a[2:]), True)
    else:
        # `--threads N` is a global flag before the subcommand
        if a and a[0] == '--threads':
            sys.argv = [sys.argv[0]] + a[2:]
            return main()
        die(f'unsupported {a[:2]}')


if __name__ == '__main__':
    main()
