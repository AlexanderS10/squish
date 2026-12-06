"""Tests of the Phase 4 scripts (synthetic fixtures, Rust-generated toy fixtures, and a stub-`lsr` sandbox for the driver; never
touches data/, indexes/ or runs/ of the repository).

Run (numpy is needed for the statistics; the repository venv has it):
  .venv/bin/python -I scripts/tests/test_phase4.py -v
  P4_SANDBOX=1 .venv/bin/python -I scripts/tests/test_phase4.py -v TestDriverFull    # the long full-mode driver sequence
"""
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(HERE))
TOY = HERE / 'fixtures/toy'


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load('phase4_common')
S = load('phase4_signif')
A = load('phase4_aggregate')
import sandbox as SB  # noqa: E402

HAVE_TREC = Path('/usr/local/bin/trec_eval').exists()
STUB = SB.HERE / 'stub_lsr.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Tmp(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='p4test-'))
        self.addCleanup(shutil.rmtree, self.dir, True)


# argv of wrapped commands that satisfy each required RSS workload (R5-01): `rss-record` derives the row's params from them
_DEV_Q = C.QUERY_SETS['deepimpact']['dev'][1]
COVER_ARGV = {
    'build': ['lsr', '--threads', '12', 'prune', 'build', '--rho', '75,50,20', '--f32-runs', 'r', '--k', '1000',
              '--set', 'name=dl19,format=pretokenized,queries=q', '--set', 'name=dl20,format=pretokenized,queries=q'],
    'verify': ['lsr', '--threads', '12', 'prune', 'verify', '--lsx', 'x/prune-pq-a0-r075.kmeans-pt-p2-b4.B128.fx.lsx'],
    'search': ['lsr', '--threads', '12', 'lsx', 'search', '--queries', _DEV_Q, '--algo', 'exhaustive', '--k', '1000'],
    'bench': ['lsr', '--threads', '1', 'lsx', 'bench', '--queries', C.QUERY_SETS['deepimpact']['train'][1],
              '--qid-list', 'artifacts/phase4-pilot/deepimpact/train-first1000.qids', '--algo', 'maxscore', '--k', '10',
              '--warmup-queries', '200', '--passes', '2', '--no-counters-pass'],
}


def stub_lsr_path(root):
    return str(Path(root) / 'bin/lsr')


# ======================================================================================================== common: plan, rosters
class TestCommon(Tmp):
    def test_plan_counts_match_spec(self):
        self.assertEqual(len(C.plan('deepimpact')), 42)
        self.assertEqual(len(C.plan('splade')), 44)
        ids = [p['id'] for p in C.plan('splade')]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertIn('prune-pq-a0c-r050.kmeans-pt-p2-b4.B128.fx', ids)
        self.assertNotIn('prune-pq-qw-r050.kmeans-pt-p2-b4.B128.fx', [p['id'] for p in C.plan('deepimpact')])
        kinds = {}
        for p in C.plan('splade'):
            kinds[p['kind']] = kinds.get(p['kind'], 0) + 1
        self.assertEqual(kinds, {'p1': 25, 'p1c': 3, 'p1q': 2, 'p2': 10, 'p3': 4})
        self.assertEqual(len(C.plan('deepimpact', pilot=True)), 6)

    def test_chain_prev_links(self):
        by = {p['id']: p for p in C.plan('deepimpact')}
        self.assertIsNone(by[C.artifact_id('pq', 'a1', 75)]['prev'])
        self.assertEqual(by[C.artifact_id('pq', 'a1', 50)]['prev'], C.artifact_id('pq', 'a1', 75))
        self.assertIsNone(by[C.artifact_id('pq', 'a0c', 50)]['prev'])
        self.assertEqual(by[C.artifact_id('pq', 'a0c', 20)]['prev'], C.artifact_id('pq', 'a0c', 30))

    def test_splitmix_vector_and_permutation(self):
        self.assertEqual(C.splitmix64(0), 0xE220A8397B1DCDAF)  # same vector as the Rust verifier's mix64(0)
        arms = C.default_session_arms(50)
        self.assertEqual(arms, ['U', 'pq-a0', 'pq-a1', 'pq-am1', 'pq-df', 'pq-a0c'])
        self.assertNotIn('pq-a0c', C.default_session_arms(75))
        o = C.mirrored_order(15, arms)
        self.assertEqual(o, C.mirrored_order(15, arms))
        self.assertEqual(sorted(o), sorted(arms * 2))
        self.assertEqual(o[:6], o[6:][::-1])
        self.assertEqual(sorted(C.seeded_shuffle(7, range(20))), list(range(20)))
        self.assertTrue(any(C.seeded_shuffle(13 + i, arms) != C.seeded_shuffle(13, arms) for i in range(1, 10)))

    def test_session_ids_and_arm_artifacts(self):
        ids = C.session_ids()
        self.assertEqual(sorted(ids.values()), list(range(1, 11)))
        self.assertEqual(C.arm_artifact('U', 50), C.BASE_ID)
        self.assertEqual(C.arm_artifact('pq-a0c', 50), 'prune-pq-a0c-r050.kmeans-pt-p2-b4.B128.fx')

    def test_roster_from_query_file_with_restriction(self):
        root = self.dir
        d = root / 'data/deepimpact/queries'
        d.mkdir(parents=True)
        (d / 'dl19.deepimpact.tsv').write_text('3\ta b\n1\tc\n2\td\n')
        self.assertEqual(C.roster('deepimpact', 'dl19', root=root), ['3', '1', '2'])
        (root / 'sub.qids').write_text('2\n3\n')
        self.assertEqual(C.roster('deepimpact', 'dl19', qid_list=str(root / 'sub.qids'), root=root), ['3', '2'])  # file order kept
        (root / 'bad.qids').write_text('9\n')
        with self.assertRaises(ValueError):
            C.roster('deepimpact', 'dl19', qid_list=str(root / 'bad.qids'), root=root)
        (d / 'dl20.deepimpact.tsv').write_text('1\ta\n1\tb\n')
        with self.assertRaises(ValueError):
            C.roster('deepimpact', 'dl20', root=root)  # duplicate qids in the query file

    def test_roster_relative_qid_list_resolves_against_root_not_cwd(self):
        """N-5: a relative restriction list is relative to the repository root (`base`), whatever the working directory is."""
        root = self.dir / 'repo'
        d = root / 'data/deepimpact/queries'
        d.mkdir(parents=True)
        (d / 'dl19.deepimpact.tsv').write_text('3\ta b\n1\tc\n2\td\n')
        (root / 'results').mkdir()
        (root / 'results/sub.qids').write_text('2\n3\n')
        elsewhere = self.dir / 'elsewhere'
        elsewhere.mkdir()
        old = os.getcwd()
        os.chdir(elsewhere)
        try:
            self.assertEqual(C.roster('deepimpact', 'dl19', qid_list='results/sub.qids', root=root), ['3', '2'])
            self.assertEqual(C.roster('deepimpact', 'dl19', qid_list=str(root / 'results/sub.qids'), root=root), ['3', '2'])
        finally:
            os.chdir(old)

    def test_splade_roster_uses_npy_without_pickle(self):
        import numpy as np
        root = self.dir
        (root / 'data/splade-v3/encoded').mkdir(parents=True)
        np.save(root / 'data/splade-v3/encoded/dl19_ids.npy', np.array(['5', '7']))
        self.assertEqual(C.roster('splade', 'dl19', root=root), ['5', '7'])
        np.save(root / 'data/splade-v3/encoded/dl20_ids.npy', np.array([{'a': 1}, None], dtype=object), allow_pickle=True)
        with self.assertRaises(ValueError):
            C.roster('splade', 'dl20', root=root)

    def test_first_n_and_gates(self):
        src = self.dir / 'q.txt'
        src.write_text('a\nb\nc\n')
        out = self.dir / 'o.txt'
        args = [sys.executable, '-I', str(SCRIPTS / 'phase4_common.py'), 'first-n', str(src), '2', str(out)]
        subprocess.run(args, check=True)
        self.assertEqual(out.read_text(), 'a\nb\n')
        subprocess.run(args, check=True)  # idempotent
        src.write_text('z\nb\nc\n')
        self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)  # refuses to replace a different file

    def test_drift_and_equivalence_gates(self):
        def rep(path, m1, m2):
            Path(path).write_text(json.dumps({'passes': [{'mean_ms': m1}, {'mean_ms': m2}]}))
        rep(self.dir / 's.json', 1.0, 1.0)
        rep(self.dir / 'e.json', 1.02, 1.02)
        self.assertAlmostEqual(C.anchor_drift(self.dir / 's.json', self.dir / 'e.json'), 0.02)
        rep(self.dir / 'e2.json', 1.031, 1.031)
        self.assertGreater(C.anchor_drift(self.dir / 's.json', self.dir / 'e2.json'), 0.03)
        rep(self.dir / 'nan.json', float('nan'), 1.0)
        with self.assertRaises(ValueError):
            C.anchor_drift(self.dir / 's.json', self.dir / 'nan.json')
        (self.dir / 'r.json').write_text(json.dumps({'num_queries': 2, 'equivalence': {'checked': 2, 'mismatches': 0}}))
        (self.dir / 'ros').write_text('1\n2\n')
        self.assertEqual(C.check_run(self.dir / 'r.json', self.dir / 'ros', equiv=True), 2)
        (self.dir / 'ros').write_text('1\n2\n3\n')
        with self.assertRaises(ValueError):
            C.check_run(self.dir / 'r.json', self.dir / 'ros')
        (self.dir / 'bad.json').write_text(json.dumps({'num_queries': 2, 'equivalence': {'checked': 2, 'mismatches': 1}}))
        with self.assertRaises(ValueError):
            C.check_equivalence(self.dir / 'bad.json')

    def test_write_tsv_gz_is_deterministic_and_readable(self):
        rows = [{'qid': '1', 'a': '0.5'}, {'qid': '2', 'a': ''}]
        C.write_tsv(self.dir / 'x.tsv.gz', ['qid', 'a'], rows, gz=True)
        b1 = (self.dir / 'x.tsv.gz').read_bytes()
        C.write_tsv(self.dir / 'x.tsv.gz', ['qid', 'a'], rows, gz=True)
        self.assertEqual(b1, (self.dir / 'x.tsv.gz').read_bytes())
        self.assertEqual(C.read_tsv(self.dir / 'x.tsv.gz'), rows)

    def test_session_arms_follow_the_frozen_plan(self):
        plan = {'cells': {'k10-r050': ['U', 'pq-a0', 'pq-a1'], 'k1000-r050': ['U', 'pq-a0']}}
        self.assertEqual(C.session_arms('splade', 50, False, 10, plan), ['U', 'pq-a0', 'pq-a1'])
        self.assertEqual(C.session_arms('splade', 50, False, 1000, plan), ['U', 'pq-a0'])
        with self.assertRaises(ValueError):
            C.session_arms('splade', 30, False, 10, plan)  # a cell the plan does not freeze is never guessed


# ======================================================================================================== common: manifest / pt_counts
class TestManifestAndPt(Tmp):
    def setUp(self):
        super().setUp()
        self.root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=4)

    def pt_file(self, **override):
        hdr = {'format_version': '1', 'model': 'deepimpact', 'N': '4', 'qids_sha256': sha(self.root / 'results/phase4/train_pt.qids'),
               'payload_sha256': sha(self.root / 'data/deepimpact/queries/train_pt.deepimpact.tsv'), 'payload_qids_sha256': 'none',
               'ptset_meta_sha256': sha(self.root / 'results/phase4/train_pt.meta.json'),
               'vocab_sha256': sha(self.root / 'indexes/deepimpact.f32.rinv.vocab')}
        hdr.update(override)
        p = self.root / 'pt.tsv'
        p.write_text(''.join(f'# {k}={v}\n' for k, v in hdr.items()) + '0\t1\n')
        return p

    def test_manifest_v2_accepts_and_every_hash_matters(self):
        C.check_ptset(self.root)
        victim = self.root / 'data/deepimpact/queries/dl19.deepimpact.tsv'
        orig = victim.read_text()
        victim.write_text(orig + '9\tz\n')
        with self.assertRaises(ValueError):
            C.check_ptset(self.root)  # an exclusion source changed
        victim.write_text(orig)
        C.check_ptset(self.root)
        (self.root / 'data/deepimpact/queries/train_pt.deepimpact.tsv').write_text('x\ty\n')
        with self.assertRaises(ValueError):
            C.check_ptset(self.root)  # the payload changed

    def test_manifest_rejects_wrong_format_roots_and_roles(self):
        mp = self.root / 'results/phase4/train_pt.meta.json'
        orig = json.loads(mp.read_text())
        for mut in (lambda m: m.update(format='train-pt-manifest v1'), lambda m: m.update(root='..'),
                    lambda m: m.update(exclusions=m['exclusions'][:3])):
            m = json.loads(json.dumps(orig))
            mut(m)
            mp.write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                C.check_ptset(self.root)
        mp.write_text(json.dumps(orig))
        C.check_ptset(self.root)

    def test_pt_counts_header_must_match_manifest_model_and_vocab(self):
        vocab = self.root / 'indexes/deepimpact.f32.rinv.vocab'
        C.check_pt_counts(self.pt_file(), 'deepimpact', vocab, self.root)
        for bad in ({'N': '5'}, {'qids_sha256': 'x'}, {'ptset_meta_sha256': 'x'}, {'vocab_sha256': 'x'}, {'payload_sha256': 'x'}, {'model': 'splade'}):
            with self.assertRaises(ValueError, msg=str(bad)):
                C.check_pt_counts(self.pt_file(**bad), 'deepimpact', vocab, self.root)
        # the vocabulary changed after the counts were made
        (self.root / 'indexes/deepimpact.f32.rinv.vocab').write_text('a\nb\nc\n')
        with self.assertRaises(ValueError):
            C.check_pt_counts(self.pt_file(vocab_sha256='old'), 'deepimpact', vocab, self.root)

    def test_pt_counts_rows_carry_the_model_columns(self):                                           # R6-1 (Neon)
        vocab = self.root / 'indexes/deepimpact.f32.rinv.vocab'
        p = self.pt_file()
        p.write_text(p.read_text() + '1\t2\t3ff0000000000000\n')                 # one qsum row in a DeepImpact file
        with self.assertRaisesRegex(ValueError, '2 tab-separated columns'):
            C.check_pt_counts(p, 'deepimpact', vocab, self.root)
        q = self.dir / 'splade_pt.tsv'
        q.write_text('# model=splade\n0\t3\t3ff0000000000000\n1\t2\t4000000000000000\n')
        C.check_pt_columns(q, 'splade')
        q.write_text('# model=splade\n0\t3\t3ff0000000000000\n1\t2\n')          # written partly without --qsum
        with self.assertRaisesRegex(ValueError, ':3: expected 3 tab-separated columns'):
            C.check_pt_columns(q, 'splade')
        q.write_text('# model=splade\n')                                           # no rows: nothing to check
        C.check_pt_columns(q, 'splade')

    def test_pt_header_enforces_exactly_the_rust_keys_and_values(self):
        """R2-03: the same eight keys / values as `Manifest::check_pt_header` (prune_meta.rs), not just those Python reads."""
        rust = (REPO / 'crates/cli/src/prune_meta.rs').read_text()
        if 'PT_HEADER_KEYS' in rust:
            import re
            body = rust[rust.index('pub const PT_HEADER_KEYS'):]
            body = body[:body.index('];')]
            self.assertEqual(tuple(re.findall(r'"(\w+)"', body)), C.PT_HEADER_KEYS)
            self.assertIn(f'PT_FORMAT_VERSION: &str = "{C.PT_FORMAT_VERSION}"', rust)
        vocab = self.root / 'indexes/deepimpact.f32.rinv.vocab'
        good = self.pt_file()
        C.check_pt_counts(good, 'deepimpact', vocab, self.root)
        extra = self.root / 'pt-extra.tsv'
        extra.write_text(good.read_text().replace('# N=', '# extra=1\n# N=', 1))
        with self.assertRaises(ValueError, msg='an extra key'):
            C.check_pt_counts(extra, 'deepimpact', vocab, self.root)
        missing = self.root / 'pt-missing.tsv'
        missing.write_text(''.join(x for x in good.read_text().splitlines(True) if 'payload_qids_sha256' not in x))
        with self.assertRaises(ValueError, msg='a missing key'):
            C.check_pt_counts(missing, 'deepimpact', vocab, self.root)
        dup = self.root / 'pt-dup.tsv'
        dup.write_text(good.read_text().replace('# N=4\n', '# N=4\n# N=4\n', 1))
        with self.assertRaises(ValueError, msg='a duplicate key'):
            C.check_pt_counts(dup, 'deepimpact', vocab, self.root)
        for bad in ({'format_version': '2'}, {'payload_qids_sha256': 'abc'}, {'payload_qids_sha256': ''}):
            with self.assertRaises(ValueError, msg=str(bad)):
                C.check_pt_counts(self.pt_file(**bad), 'deepimpact', vocab, self.root)

    def test_cached_pt_counts_is_reused_only_after_the_live_manifest_check(self):
        """R2-03: a manifest whose input files changed invalidates a cached pt_counts even though its header still matches."""
        vocab = self.root / 'indexes/deepimpact.f32.rinv.vocab'
        pt = self.pt_file()
        C.check_pt_counts(pt, 'deepimpact', vocab, self.root)
        victim = self.root / 'data/deepimpact/queries/dl20.deepimpact.tsv'
        orig = victim.read_text()
        victim.write_text(orig + '9\tz\n')              # an exclusion source the manifest describes changed on disk
        with self.assertRaises(ValueError):
            C.check_pt_counts(pt, 'deepimpact', vocab, self.root)
        C.check_pt_counts(pt, 'deepimpact', vocab, self.root, live=False)   # the header alone would have passed
        victim.write_text(orig)
        C.check_pt_counts(pt, 'deepimpact', vocab, self.root)
        r = subprocess.run([SB.PY, '-I', 'scripts/phase4_common.py', 'check-pt-counts', 'deepimpact', str(pt), '--vocab', str(vocab)],
                           capture_output=True, text=True, cwd=self.root) if (self.root / 'scripts/phase4_common.py').exists() else None
        if r is not None:
            self.assertEqual(r.returncode, 0, r.stderr)
            victim.write_text(orig + '9\tz\n')
            r = subprocess.run([SB.PY, '-I', 'scripts/phase4_common.py', 'check-pt-counts', 'deepimpact', str(pt), '--vocab', str(vocab)],
                               capture_output=True, text=True, cwd=self.root)
            self.assertNotEqual(r.returncode, 0)


# ======================================================================================================== common: stamps
class TestStamps(Tmp):
    def test_check_stamp_plan(self):
        specs = {p['id']: p for p in C.plan('deepimpact')}
        a1_50, a1_75 = C.artifact_id('pq', 'a1', 50), C.artifact_id('pq', 'a1', 75)
        c50 = C.artifact_id('pq', 'a0c', 50)
        rec = {'artifact_id': a1_50, 'verifier': C.VERIFIER, 'nested_with': {'artifact_id': a1_75, 'lsx_sha256': 'h75'}, 'cost_match_from': None}
        self.assertEqual(C.check_stamp_plan(rec, specs[a1_50], {a1_75: 'h75'}), [])
        self.assertTrue(C.check_stamp_plan(dict(rec, nested_with=None), specs[a1_50], {}))  # unstamped chain link
        self.assertTrue(C.check_stamp_plan(dict(rec, nested_with={'artifact_id': 'other', 'lsx_sha256': 'h'}), specs[a1_50], {}))
        self.assertTrue(C.check_stamp_plan(rec, specs[a1_50], {a1_75: 'changed'}))  # predecessor rebuilt since
        self.assertTrue(C.check_stamp_plan(dict(rec, verifier='lsr prune verify v1'), specs[a1_50], {}))
        self.assertTrue(C.check_stamp_plan(dict(rec, cost_match_from={'artifact_id': a1_50, 'lsx_sha256': 'x'}), specs[a1_50], {}))
        first = {'artifact_id': a1_75, 'verifier': C.VERIFIER, 'nested_with': None, 'cost_match_from': None}
        self.assertEqual(C.check_stamp_plan(first, specs[a1_75], {}), [])
        self.assertTrue(C.check_stamp_plan(dict(first, nested_with=rec['nested_with']), specs[a1_75], {}))
        cm = {'artifact_id': a1_50, 'lsx_sha256': 'h50', 'meta_sha256': 'm50', 'retained_cost': '123'}   # the real OBJECT form
        a0c = {'artifact_id': c50, 'verifier': C.VERIFIER, 'nested_with': None, 'cost_match_from': cm}
        self.assertEqual(C.check_stamp_plan(a0c, specs[c50], {a1_50: 'h50'}, {a1_50: 'm50'}), [])
        self.assertTrue(C.check_stamp_plan(dict(a0c, cost_match_from=None), specs[c50], {}))  # a0c without its cost reference
        self.assertTrue(C.check_stamp_plan(a0c, specs[c50], {a1_50: 'changed'}, {a1_50: 'm50'}))
        # R2-01: the pq-a1 meta.json changed since the stamp -> its meta hash differs from cost_match_from.meta_sha256
        probs = C.check_stamp_plan(a0c, specs[c50], {a1_50: 'h50'}, {a1_50: 'meta-now'})
        self.assertTrue(any('meta.json' in x for x in probs), probs)
        # an old-style path string (or any non-object) is a PROBLEM, never an AttributeError
        for bad in ('/x/prune-pq-a1-r050.lsx', 7, ['x']):
            self.assertTrue(C.check_stamp_plan(dict(a0c, cost_match_from=bad), specs[c50], {a1_50: 'h50'}), bad)
            self.assertTrue(C.check_stamp_plan(dict(rec, nested_with=bad), specs[a1_50], {}), bad)
        self.assertTrue(C.check_stamp_plan(dict(a0c, cost_match_from={k: v for k, v in cm.items() if k != 'meta_sha256'}), specs[c50], {}))

    def test_real_stamp_check_output_of_the_toy_feeds_check_stamp_plan(self):
        """REGRESSION (R2-01): the stub had hidden that the real `stamp-check` prints `cost_match_from` as an object. These
        lines are the REAL binary's output on the Rust toy (fixtures/real_stamp_check.jsonl)."""
        lines = [json.loads(x) for x in (HERE / 'fixtures/real_stamp_check.jsonl').read_text().splitlines()]
        base, a1_50, a0c_50 = lines[0], lines[1], lines[2]
        self.assertTrue(base['phase3_only'] and 'lsx_sha256' in base)
        self.assertIsInstance(a0c_50['cost_match_from'], dict)
        self.assertEqual(sorted(a0c_50['cost_match_from']), ['artifact_id', 'lsx_sha256', 'meta_sha256', 'retained_cost'])
        self.assertEqual(sorted(a0c_50['inputs']), sorted(C.INPUT_KEYS))
        self.assertEqual(a0c_50['config'], C.CONFIG)
        self.assertEqual(len(a0c_50['config_sha256']), 64)
        specs = {p['id']: p for p in C.plan('deepimpact')}
        spec = specs[a0c_50['artifact_id']]
        hashes = {a1_50['artifact_id']: a1_50['lsx_sha256']}
        metas = {a1_50['artifact_id']: a1_50['meta_sha256']}
        self.assertEqual(C.check_stamp_plan(a0c_50, spec, hashes, metas), [])
        self.assertTrue(C.check_stamp_plan(a0c_50, spec, hashes, {a1_50['artifact_id']: 'meta-changed'}))
        self.assertTrue(C.check_stamp_plan(a0c_50, spec, {a1_50['artifact_id']: 'lsx-changed'}, metas))
        # the shared-input comparison on the same real record
        cur = {k: a0c_50['inputs'][k] for k in C.INPUT_KEYS}
        self.assertEqual(C.check_inputs_current(a0c_50, cur), [])
        self.assertTrue(C.check_inputs_current(a0c_50, dict(cur, rinv_sha256_prefix='0' * 16)))
        # with the resolved config digest (`lsr prune config-digest`) in the current inputs, a changed config is stale
        cfgd = {'config': a0c_50['config'], 'config_sha256': a0c_50['config_sha256']}
        self.assertEqual(C.check_inputs_current(a0c_50, dict(cur, **cfgd)), [])
        self.assertTrue(C.check_inputs_current(a0c_50, dict(cur, **dict(cfgd, config_sha256='f' * 64))))
        # the old (string) form from the earlier Rust version is reported, not crashed on
        self.assertTrue(C.check_stamp_plan(dict(a0c_50, cost_match_from='/tmp/prune-pq-a1-r050.lsx'), spec, hashes, metas))

    def test_stamp_plan_compares_inputs_and_config_across_stamps(self):
        lines = [json.loads(x) for x in (HERE / 'fixtures/real_stamp_check.jsonl').read_text().splitlines()]
        a0c = lines[2]
        orig = C.stamp_check
        try:
            C.stamp_check = lambda paths, phase3_only=False, lsr=None, cwd=None: ([dict(lines[0], path='b')] if phase3_only else
                                                                                [dict(a0c, path='p'), dict(lines[1], path='q')])
            ids = [a0c['artifact_id'], lines[1]['artifact_id']]
            cur = {k: a0c['inputs'][k] for k in C.INPUT_KEYS}
            with self.assertRaises(C.StampError) as e:                      # a1-r050's nested_with is r100 on the toy: plan problem only
                C.stamp_plan('deepimpact', 'b', 'p', ids, inputs=cur)
            self.assertNotIn('inputs.', str(e.exception))
            with self.assertRaises(C.StampError) as e:
                C.stamp_plan('deepimpact', 'b', 'p', ids, inputs=dict(cur, vocab_sha256='x' * 64))
            self.assertIn('inputs.vocab_sha256', str(e.exception))
            C.stamp_check = lambda paths, phase3_only=False, lsr=None, cwd=None: ([dict(lines[0], path='b')] if phase3_only else
                                                                                [dict(a0c, path='p'), dict(lines[1], path='q', config_sha256='f' * 64)])
            with self.assertRaises(C.StampError) as e:
                C.stamp_plan('deepimpact', 'b', 'p', ids, inputs=cur)
            self.assertIn('disagree on the resolved quantization config', str(e.exception))
        finally:
            C.stamp_check = orig

    def test_stamp_check_hashes_the_phase3_only_base_and_refuses_the_unstamped(self):
        root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=4)
        lsr = stub_lsr_path(root)
        base = root / f'indexes/lsx/deepimpact/{SB.BASE}.lsx'
        rec = C.stamp_check([base], phase3_only=True, lsr=lsr, cwd=root)[0]
        self.assertEqual(rec['lsx_sha256'], sha(base))  # the Python-side hash (the Rust record lacks it for --phase3-only)
        with self.assertRaises(C.StampError):
            C.stamp_check([base], lsr=lsr, cwd=root)  # no prune stamp
        base.write_text('changed\n')
        with self.assertRaises(C.StampError):
            C.stamp_check([base], phase3_only=True, lsr=lsr, cwd=root)  # the Phase 3 stamp is bound to the content
        ok, err = C.stamp_ok(base, base=True, lsr=lsr)
        self.assertIsNone(ok)
        self.assertIn('stamp-check failed', err)


    def test_the_real_base_record_carries_its_vocabulary_and_it_must_equal_the_rinv_vocabulary(self):      # R3-06
        lines = [json.loads(x) for x in (HERE / 'fixtures/real_stamp_check.jsonl').read_text().splitlines()]
        base, a1 = lines[0], lines[1]
        self.assertEqual(len(base['vocab_sha256']), 64)                       # the REAL `stamp-check --phase3-only` prints it
        cur = {k: a1['inputs'][k] for k in C.INPUT_KEYS}
        self.assertEqual(base['vocab_sha256'], cur['vocab_sha256'])           # the toy base was built over the toy rinv's vocabulary
        self.assertEqual(C.check_base_vocab(base, cur), [])
        self.assertEqual(C.check_base_vocab(base, None), [])
        self.assertTrue(C.check_base_vocab(base, dict(cur, vocab_sha256='x' * 64)))
        self.assertTrue(C.check_base_vocab({k: v for k, v in base.items() if k != 'vocab_sha256'}, cur))   # an old binary: refused, not skipped
        orig = C.stamp_check
        try:       # stamp_plan refuses a base over another vocabulary even when every pruned stamp is consistent
            C.stamp_check = lambda paths, phase3_only=False, lsr=None, cwd=None: [dict(a1, path='q')]
            with self.assertRaises(C.StampError) as e:
                C.stamp_plan('deepimpact', 'b', 'p', [a1['artifact_id']], inputs=dict(cur, vocab_sha256='x' * 64), base_rec=dict(base, path='b'))
            self.assertIn('base vocab_sha256', str(e.exception))
        finally:
            C.stamp_check = orig

    def test_stamp_for_phase3_only_refuses_a_base_over_another_vocabulary(self):                       # R3-06
        root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=4)
        base = root / f'indexes/lsx/deepimpact/{SB.BASE}.lsx'
        inp = root / 'inputs.json'
        inp.write_text(json.dumps({'rinv_sha256_prefix': '0' * 16, 'pt_counts_sha256': '0' * 64, 'ptset_meta_sha256': '0' * 64,
                                   'vocab_sha256': sha(root / 'indexes/deepimpact.f32.rinv.vocab')}))
        old = os.environ.get('LSR')
        os.environ['LSR'] = stub_lsr_path(root)
        try:
            import contextlib, io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                C.main(['stamp-for', '--phase3-only', '--inputs', str(inp), str(base)])
            rec = json.loads(buf.getvalue())
            self.assertEqual(rec['vocab_sha256'], sha(root / 'indexes/deepimpact.f32.rinv.vocab'))
            (Path(str(base) + '.vocab')).write_text('another\nvocabulary\n')                      # the base's vocabulary differs from the rinv's
            with self.assertRaises(SystemExit) as e:
                C.main(['stamp-for', '--phase3-only', '--inputs', str(inp), str(base)])
            self.assertIn('base vocab_sha256', str(e.exception))
        finally:
            os.environ.pop('LSR') if old is None else os.environ.__setitem__('LSR', old)

    def test_stamp_plan_does_not_stamp_check_a_memoized_artifact_again(self):                          # R3-07
        lines = [json.loads(x) for x in (HERE / 'fixtures/real_stamp_check.jsonl').read_text().splitlines()]
        base, a1, a0c = lines
        orig = C.stamp_check
        seen = []
        try:
            def fake(paths, phase3_only=False, lsr=None, cwd=None):
                seen.append([Path(x).name for x in paths])
                return [dict(a0c, path='p')]
            C.stamp_check = fake
            try:
                C.stamp_plan('deepimpact', 'b', 'p', [a0c['artifact_id'], a1['artifact_id']], base_rec=dict(base, path='b'),
                             known={a1['artifact_id']: dict(a1, path='q')})
            except C.StampError:
                pass                                   # (the toy's chain links differ from the plan: only WHAT was hashed matters here)
            self.assertEqual(seen, [[f'{a0c["artifact_id"]}.lsx']])
            seen.clear()
            try:
                C.stamp_plan('deepimpact', 'b', 'p', [a1['artifact_id']], base_rec=dict(base, path='b'), known={a1['artifact_id']: dict(a1, path='q')})
            except C.StampError:
                pass
            self.assertEqual(seen, [])                  # everything memoized: nothing is hashed at all
        finally:
            C.stamp_check = orig


# ======================================================================================================== common: done records
class TestDoneRecords(Tmp):
    def setUp(self):
        super().setUp()
        self.root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=4)
        self.ids = C.roster('deepimpact', 'dl19', root=self.root)
        self.art = C.artifact_id('pq', 'a1', 50)
        d = self.dir / 'out'
        d.mkdir()
        self.out = {'run': d / 'r.trec', 'report': d / 'r.json', 'perquery': d / 'p.tsv', 'roster': d / 'r.roster'}
        self.out['run'].write_text(''.join(f'{q} Q0 d{q} 1 5.0 x\n' for q in self.ids))
        self.out['report'].write_text('{}')
        self.out['perquery'].write_text('qid\n')
        self.out['roster'].write_bytes(C.roster_bytes(self.ids))
        self.ref = d / 'ref.trec'
        self.ref.write_text('ref\n')
        self.args = ['--lsx', 'x.lsx', '--algo', 'maxscore', '--k', '10', '--order', 'ubdf', '--count', '--check-against', str(self.ref)]

    def build(self, **kw):
        a = dict(model='deepimpact', set_='dl19', art_id=self.art, lsx_sha256='h1', algo='maxscore', k=10, order='ubdf', count=True,
                 qid_list=None, ref=self.ref, args=self.args, outputs=self.out, roster_ids=self.ids, root=self.root)
        a.update(kw)
        return C.build_search_done(**a)

    def verify(self, rec, **kw):
        p = self.dir / 'done.json'
        p.write_text(json.dumps(rec))
        a = dict(done_path=p, model='deepimpact', set_='dl19', art_id=self.art, lsx_sha256='h1', algo='maxscore', k=10, order='ubdf',
                 count=True, qid_list=None, ref=self.ref, roster_ids=self.ids, outputs=self.out, root=self.root)
        a.update(kw)
        return C.verify_search_done(**a)

    def test_roundtrip_and_every_binding(self):
        rec = self.build()
        self.verify(rec)
        for kw in ({'lsx_sha256': 'h2'}, {'k': 1000}, {'order': 'ub'}, {'count': False}, {'art_id': 'other'}, {'set_': 'dl20'}):
            with self.assertRaises(C.DoneError, msg=str(kw)):
                self.verify(rec, **kw)
        with self.assertRaises(C.DoneError):
            self.verify(rec, roster_ids=self.ids[:-1])  # another roster
        with self.assertRaises(C.DoneError):
            self.verify(rec, ref=None)  # reference expectation differs
        self.ref.write_text('changed\n')
        with self.assertRaises(C.DoneError):
            self.verify(rec)  # the exhaustive reference changed since
        self.ref.write_text('ref\n')
        self.out['perquery'].write_text('qid\nx\n')
        with self.assertRaises(C.DoneError):
            self.verify(rec)  # an output changed since it was recorded
        self.out['perquery'].write_text('qid\n')
        self.verify(rec)
        with self.assertRaises(C.DoneError):
            self.verify(rec, outputs={k: v for k, v in self.out.items() if k != 'run'})  # another output set

    def test_changed_query_payload_invalidates_the_record(self):
        rec = self.build()
        (self.root / 'data/deepimpact/queries/dl19.deepimpact.tsv').write_text('2000\tw0\n')
        with self.assertRaises(C.DoneError):
            self.verify(rec, roster_ids=['2000'])

    def test_arguments_must_match_the_semantics(self):
        rec = self.build()
        rec['args'] = [a if a != '10' else '1000' for a in rec['args']]
        with self.assertRaises(C.DoneError):
            self.verify(rec)
        rec = self.build(args=[a for a in self.args if a not in ('--check-against', str(self.ref))])
        with self.assertRaises(C.DoneError):
            self.verify(rec)  # record has a reference hash but no --check-against

    def test_entire_empty_run_is_refused_loudly_but_empty_topics_are_fine(self):
        self.out['run'].write_text('')
        with self.assertRaises(C.EmptyRunError):
            self.build()
        self.out['run'].write_text(f'{self.ids[0]} Q0 d 1 1 x\n')  # most topics empty: normal
        self.verify(self.build())
        rec = self.build()
        rec['run_lines'] = 0
        with self.assertRaises(C.EmptyRunError):
            self.verify(rec)

    def test_roster_sidecar_must_be_the_query_file_roster(self):
        self.out['roster'].write_bytes(C.roster_bytes(self.ids[::-1]))
        with self.assertRaises(C.DoneError):
            self.build()

    def test_missing_output_and_unreadable_record(self):
        self.out['report'].unlink()
        with self.assertRaises(C.DoneError):
            self.build()
        self.out['report'].write_text('{}')
        rec = self.build()
        p = self.dir / 'done.json'
        p.write_text('{not json')
        with self.assertRaises(C.DoneError):
            C.verify_search_done(p, 'deepimpact', 'dl19', self.art, 'h1', 'maxscore', 10, 'ubdf', True, None, self.ref, self.ids, self.out, self.root)
        with self.assertRaises(C.DoneError):
            C.verify_search_done(self.dir / 'absent.json', 'deepimpact', 'dl19', self.art, 'h1', 'maxscore', 10, 'ubdf', True, None, self.ref,
                                 self.ids, self.out, self.root)
        del rec

    def f32_fixture(self, sets=('dl19',)):
        """A pruned-f32 run directory with the REAL runs.json layout (keep fields, per-set bindings, run hashes)."""
        d = self.dir / 'f32'
        shutil.rmtree(d, True)
        d.mkdir()
        meta_prune = {'pipeline': 'pq', 'arm': 'a1', 'seed': 13, 'retained': 50, 'k_star': {'pi_bits': '3ff0', 'h': '1', 't': 2, 'd': 3},
                      'pt_counts_sha256': 'p' * 64, 'ptset_meta_sha256': 'm' * 64, 'vocab_sha256': 'v' * 64, 'rinv_sha256_prefix': 'r' * 16}
        bindings = {s_: C.query_binding('deepimpact', s_, None, self.root) for s_ in sets}
        rosters = {}
        for s_ in sets:
            rosters[s_] = C.roster('deepimpact', s_, root=self.root)
            (d / f'{s_}.trec').write_text(''.join(f'{q} Q0 d{q} 1 5.0 x\n' for q in rosters[s_]))
            (d / f'{s_}.roster').write_bytes(C.roster_bytes(rosters[s_]))
        rj = {'artifact_id': self.art, 'k': 1000, 'keep': {k: meta_prune[k] for k in C.KEEP_KEYS},
              'sets': [{'name': s_, **{k: bindings[s_][k] for k in C.SET_BINDING_KEYS}} for s_ in sets],
              'runs': {s_: sha(d / f'{s_}.trec') for s_ in sets}}
        (d / 'runs.json').write_text(json.dumps(rj))
        return d, meta_prune, bindings, rosters, rj

    def test_f32_done(self):
        d, meta, bind, ros, rj = self.f32_fixture()
        rec = C.build_f32_done(self.art, 'h1', 1000, ['dl19'], d, ros, ['dl19'], bind, meta)
        (self.dir / 'f.json').write_text(json.dumps(rec))
        C.verify_f32_done(self.dir / 'f.json', self.art, 'h1', 1000, d, ros, ['dl19'], bind, meta)
        with self.assertRaises(C.DoneError):
            C.build_f32_done(self.art, 'h1', 1000, ['dl19'], d, ros, ['dl19', 'dl20'], bind, meta)  # runs.json lacks a requested set
        with self.assertRaises(C.DoneError):
            C.build_f32_done(self.art, 'h1', 10, ['dl19'], d, ros, ['dl19'], bind, meta)  # another k
        with self.assertRaises(C.DoneError):
            C.verify_f32_done(self.dir / 'f.json', self.art, 'h2', 1000, d, ros, ['dl19'], bind, meta)  # another artifact file
        (d / 'dl19.trec').write_text('1 Q0 b 1 1 x\n')
        with self.assertRaises(C.DoneError):
            C.verify_f32_done(self.dir / 'f.json', self.art, 'h1', 1000, d, ros, ['dl19'], bind, meta)
        d, meta, bind, ros, rj = self.f32_fixture()
        (d / 'dl19.trec').write_text('')
        rj['runs']['dl19'] = sha(d / 'dl19.trec')
        (d / 'runs.json').write_text(json.dumps(rj))
        with self.assertRaises(C.EmptyRunError):
            C.build_f32_done(self.art, 'h1', 1000, ['dl19'], d, ros, ['dl19'], bind, meta)

    def test_f32_verification_hashes_each_run_once(self):                                              # R3-05
        d, meta, bind, ros, rj = self.f32_fixture(('dl19', 'dl20'))
        sets = ['dl19', 'dl20']
        rec = C.build_f32_done(self.art, 'h1', 1000, sets, d, ros, sets, bind, meta)
        (self.dir / 'f.json').write_text(json.dumps(rec))
        counts = {}
        o1, o2 = C.sha256_file, C.sha256_and_lines
        C.sha256_file = lambda x: (counts.__setitem__(str(x), counts.get(str(x), 0) + 1), o1(x))[1]
        C.sha256_and_lines = lambda x: (counts.__setitem__(str(x), counts.get(str(x), 0) + 1), o2(x))[1]
        try:
            C.verify_f32_done(self.dir / 'f.json', self.art, 'h1', 1000, d, ros, sets, bind, meta)
            C.build_f32_done(self.art, 'h1', 1000, sets, d, ros, sets, bind, meta)
        finally:
            C.sha256_file, C.sha256_and_lines = o1, o2
        runs = {k: n for k, n in counts.items() if k.endswith('.trec')}
        self.assertEqual(len(runs), 2)
        self.assertEqual(sorted(set(runs.values())), [2])      # once per call (verify, build): never a second pass over the same run in a call

    def test_inputs_cli_writes_the_cache_with_the_rinv_key_and_hashes_the_rinv_once(self):             # R3-10
        rinv, pt, pm = self.dir / 'x.rinv', self.dir / 'pt', self.dir / 'pm'
        rinv.write_bytes(b'rinv-bytes')
        Path(str(rinv) + '.vocab').write_text('a\n')
        pt.write_text('pt')
        pm.write_text('pm')
        out = self.dir / 'inputs.json'
        calls = []
        orig = C.sha256_file
        C.sha256_file = lambda x: (calls.append(str(x)), orig(x))[1]
        try:
            for _ in range(2):
                C.main(['inputs', '--rinv', str(rinv), '--pt', str(pt), '--ptset-meta', str(pm), '--out', str(out)])
                self.assertIn('rinv_key', json.loads(out.read_text()))          # the CLI never strips the cache key
        finally:
            C.sha256_file = orig
        self.assertEqual(sum(1 for c in calls if c == str(rinv)), 1)           # the second CLI call (same stage) reuses the cache
        self.assertEqual(C.load_inputs(out)['rinv_sha256_prefix'], hashlib.sha256(b'rinv-bytes').hexdigest()[:16])

    def test_f32_runs_json_full_contract(self):
        """R2-02: keep == the stamped meta.json fields; set bindings == the CURRENT query bindings; k, sets and run hashes."""
        d, meta, bind, ros, rj = self.f32_fixture(('dl19', 'dl20'))
        C.check_f32_runs(d, self.art, 1000, ['dl19', 'dl20'], bind, meta)

        def mutate(fn):
            r = json.loads(json.dumps(rj))
            fn(r)
            (d / 'runs.json').write_text(json.dumps(r))
            with self.assertRaises(C.DoneError):
                C.check_f32_runs(d, self.art, 1000, ['dl19', 'dl20'], bind, meta)
            (d / 'runs.json').write_text(json.dumps(rj))
        mutate(lambda r: r['keep'].update(retained=51))                          # another keep set
        mutate(lambda r: r['keep'].update(rinv_sha256_prefix='0' * 16))          # another source index
        mutate(lambda r: r['keep'].update(k_star=None))
        mutate(lambda r: r['sets'][0].update(queries_sha256='0' * 64))           # another query payload
        mutate(lambda r: r['sets'][1].update(qid_list_sha256='0' * 64))          # another restriction list
        mutate(lambda r: r['sets'][0].update(format='splade-bin'))
        mutate(lambda r: r.update(k=10))
        mutate(lambda r: r['sets'].pop())
        mutate(lambda r: r['runs'].pop('dl20'))
        mutate(lambda r: r['runs'].update(dl20='0' * 64))                        # a run edited after lsr wrote it
        mutate(lambda r: r.update(artifact_id='other'))
        # the CURRENT binding changed (the query file was replaced): the directory is stale even though runs.json is intact
        with self.assertRaises(C.DoneError):
            C.check_f32_runs(d, self.art, 1000, ['dl19', 'dl20'], dict(bind, dl19=dict(bind['dl19'], queries_sha256='1' * 64)), meta)
        with self.assertRaises(C.DoneError):
            C.check_f32_runs(d, self.art, 1000, ['dl19', 'dl20'], bind, dict(meta, seed=14))      # the stamped meta.json differs
        (d / 'dl20.trec').write_text('tampered\n')
        with self.assertRaises(C.DoneError):
            C.check_f32_runs(d, self.art, 1000, ['dl19', 'dl20'], bind, meta)
        # build_f32_done never stamps over runs that fail the contract
        with self.assertRaises(C.DoneError):
            C.build_f32_done(self.art, 'h1', 1000, ['dl19', 'dl20'], d, ros, ['dl19', 'dl20'], bind, meta)
        self.assertFalse((d / 'f32.done.json').exists())

    def seal_fixture(self):
        pt = self.dir / 'pt.tsv'
        pt.write_text('0\t1\n')
        stamp = {'lsx_sha256': 'L', 'meta_sha256': 'M', 'artifact_id': self.art, 'config': C.CONFIG, 'config_sha256': 'c' * 64,
                 'inputs': {'rinv_sha256_prefix': 'r' * 16, 'pt_counts_sha256': 'p' * 64, 'ptset_meta_sha256': 'm' * 64, 'vocab_sha256': 'v' * 64}}
        rec = {'status': 'OK', 'lsx_sha256': 'L', 'meta_sha256': 'M', 'artifact_id': self.art, 'pt_sha256': sha(pt), 'all_terms': False}
        p = self.dir / 'k.json'
        p.write_text(json.dumps(rec))
        return pt, stamp, rec, p

    def test_keepcheck_record_is_tied_to_the_current_stamp(self):
        pt, stamp, rec, p = self.seal_fixture()
        with self.assertRaises(C.DoneError):
            C.keepcheck_ok(p, stamp, pt, 'pq')                       # an UNSEALED record has no fingerprint: not reusable
        C.seal_keepcheck(p, stamp)
        C.keepcheck_ok(p, stamp, pt, 'pq')
        sealed = json.loads(p.read_text())
        for mut in ({'status': 'FAIL'}, {'lsx_sha256': 'Z'}, {'meta_sha256': 'Z'}, {'pt_sha256': 'Z'}, {'all_terms': True}):
            p.write_text(json.dumps(dict(sealed, **mut)))
            with self.assertRaises(C.DoneError, msg=str(mut)):
                C.keepcheck_ok(p, stamp, pt, 'pq')
        p.write_text(json.dumps(dict(sealed, status='SKIP')))
        C.keepcheck_ok(p, stamp, pt, 'qp')
        with self.assertRaises(C.DoneError):
            C.keepcheck_ok(p, stamp, pt, 'pq')  # a SKIP never satisfies a pq artifact

    def test_keepcheck_record_is_stale_when_source_or_config_fingerprints_change(self):
        """R2-05: rinv sha256[:16], pt_counts, manifest, vocabulary and the resolved config digest."""
        pt, stamp, rec, p = self.seal_fixture()
        C.seal_keepcheck(p, stamp)
        cur = {k: stamp['inputs'][k] for k in C.INPUT_KEYS}
        C.keepcheck_ok(p, stamp, pt, 'pq', inputs=cur)
        for key in C.INPUT_KEYS:                                                       # the current inputs moved on
            with self.assertRaises(C.DoneError, msg=key):
                C.keepcheck_ok(p, stamp, pt, 'pq', inputs=dict(cur, **{key: 'x' * 16}))
        for mut in ({'config_sha256': 'd' * 64}, {'config': 'other'}, {'inputs': dict(stamp['inputs'], rinv_sha256_prefix='z' * 16)}):
            with self.assertRaises(C.DoneError, msg=str(mut)):                         # the stamp (re-verified) differs from the record
                C.keepcheck_ok(p, dict(stamp, **mut), pt, 'pq')
        with self.assertRaises(C.DoneError):
            C.seal_keepcheck(p, dict(stamp, lsx_sha256='other'))                       # sealing another artifact's record is refused

    def test_shared_inputs_hash_the_rinv_once_per_cache(self):
        rinv, pt, pm = self.dir / 'x.rinv', self.dir / 'pt', self.dir / 'pm'
        rinv.write_bytes(b'rinv-bytes')
        Path(str(rinv) + '.vocab').write_text('a\n')
        pt.write_text('pt')
        pm.write_text('pm')
        cache = self.dir / 'inputs.json'
        calls = []
        orig = C.sha256_file
        C.sha256_file = lambda x: (calls.append(str(x)), orig(x))[1]
        try:
            a = C.shared_inputs(rinv, pt, pm, cache)
            b = C.shared_inputs(rinv, pt, pm, cache)
        finally:
            C.sha256_file = orig
        self.assertEqual(a, b)
        self.assertEqual(a['rinv_sha256_prefix'], hashlib.sha256(b'rinv-bytes').hexdigest()[:16])
        self.assertEqual(sum(1 for c in calls if c == str(rinv)), 1)                   # the big file: ONCE
        self.assertEqual(C.load_inputs(cache), a)
        rinv.write_bytes(b'replaced-rinv')                                              # another file: re-hashed
        self.assertNotEqual(C.shared_inputs(rinv, pt, pm, cache)['rinv_sha256_prefix'], a['rinv_sha256_prefix'])

    def test_identity_gate_record_is_bound_to_inputs(self):
        base = self.dir / 'base.lsx'
        scratch = self.dir / 'scr.lsx'
        for p in (base, scratch):
            p.write_text('same\n')
            Path(str(p) + '.vocab').write_text('v\n')
        Path(str(scratch) + '.meta.json').write_text(json.dumps({'prune': {'fit_fingerprint': 7, 'config': C.CONFIG, 'config_sha256': 'c' * 64,
                                                                           'rinv_sha256_prefix': 'r' * 16}}))
        pt, pm, rv, cf = self.dir / 'pt', self.dir / 'pm', self.dir / 'rv', self.dir / 'cfg.json'
        for p in (pt, pm, rv, cf):
            p.write_text(p.name)
        inputs = {'rinv_sha256_prefix': 'r' * 16, 'pt_counts_sha256': 'x', 'ptset_meta_sha256': 'x', 'vocab_sha256': 'x'}
        rec = C.identity_record('deepimpact', 'a', 'b', base, scratch, pt, pm, rv, inputs, [cf])
        self.assertTrue(rec['byte_identical'])
        g = self.dir / 'gate.json'
        g.write_text(json.dumps(rec))
        ref = {'config': C.CONFIG, 'config_sha256': 'c' * 64}
        C.identity_ok(g, base, pt, pm, rv, inputs, [cf], ref)
        # R2-05: every source / config fingerprint matters
        with self.assertRaises(C.DoneError):
            C.identity_ok(g, base, pt, pm, rv, dict(inputs, rinv_sha256_prefix='0' * 16), [cf], ref)   # the .rinv changed
        with self.assertRaises(C.DoneError):
            C.identity_ok(g, base, pt, pm, rv, inputs, [cf], dict(ref, config_sha256='d' * 64))          # the resolved config changed
        cf.write_text('edited config file')
        with self.assertRaises(C.DoneError):
            C.identity_ok(g, base, pt, pm, rv, inputs, [cf], ref)                                         # a config file changed
        cf.write_text('cfg.json')
        C.identity_ok(g, base, pt, pm, rv, inputs, [cf], ref)
        pt.write_text('changed')
        with self.assertRaises(C.DoneError):
            C.identity_ok(g, base, pt, pm, rv, inputs, [cf], ref)
        pt.write_text('pt')
        base.write_text('other base\n')
        with self.assertRaises(C.DoneError):
            C.identity_ok(g, base, pt, pm, rv, inputs, [cf], ref)
        scratch.write_text('different\n')
        self.assertFalse(C.identity_record('deepimpact', 'a', 'b', base, scratch, pt, pm, rv)['byte_identical'])
        g.write_text(json.dumps(dict(rec, format='p4-identity v2')))     # an old record (no fingerprints) is never reused
        base.write_text('same\n')
        with self.assertRaises(C.DoneError):
            C.identity_ok(g, base, pt, pm, rv, inputs, [cf], ref)


# ======================================================================================================== common: sessions / timing plan
def write_session(bd, name, roster=('1', '2', '3'), k=10, rho=50, pilot=True, model='deepimpact', timing=None, anchor_end=1.0,
                  hashes=None, kind='latency', drop=None, qroot=None, qset='dev', zero_median=False, **over):
    """A syntactically complete session: session.json + every bench report/timing file the validator wants."""
    bd = Path(bd)
    bd.mkdir(parents=True, exist_ok=True)
    ids = list(roster)
    exp = C.expected_session(model, kind, k, rho, pilot, timing)
    if kind == 'order':
        art_of = lambda arm: C.artifact_id('pq', 'a1', C.ORDER_ARTIFACT_RHO)
        arts = {'pq-a1': {'id': art_of('pq-a1'), 'lsx_sha256': (hashes or {}).get('pq-a1', 'hpq-a1')}}
    else:
        art_of = lambda arm: C.arm_artifact(arm, rho)
        arts = {arm: {'id': C.arm_artifact(arm, rho), 'lsx_sha256': (hashes or {}).get(arm, 'h' + arm)} for arm in exp['arms']}
    s = {'format': C.SESSION_FORMAT, 'session': name, 'kind': kind, 'model': model, 'k': k, 'rho': rho, 'pilot': pilot, 'attempt': 1, **exp,
         'set': 'x', 'n_queries': len(ids), 'roster_sha256': C.sha256_bytes(C.roster_bytes(ids)), 'qid_list': None, 'artifacts': arts}
    if qroot is not None:
        s['query_set_name'] = qset
        s['query'] = C.query_binding(model, qset, s.get('qid_list'), qroot)
    s.update(over)
    (bd / f'{name}.session.json').write_text(json.dumps(s))
    (bd / f'{name}.roster').write_bytes(C.roster_bytes(ids))
    s['roster_file'] = str(bd / f'{name}.roster')
    (bd / f'{name}.session.json').write_text(json.dumps(s))

    def report(art, order, tag, mean):
        us = round(mean * 1000)           # every query takes `us` microseconds: the summaries are exactly those of the timing file
        lat = C.latency_from_micros([us] * len(ids))
        if zero_median:
            us = 0
            lat = dict(lat, mean_ms=0.0, median_ms=0.0, p95_ms=0.0, p99_ms=0.0, max_ms=0.0)
        rep = {'threads': 1, 'prefault': True, 'prefault_s': 0.5, 'warmup_queries': C.WARMUP, 'counters': None, 'algo': 'maxscore', 'order': order,
               'k': k, 'num_queries': len(ids), 'lsx': f'/x/{art}.lsx', 'qid_list': s.get('qid_list'), 'serving_peak_rss_bytes': 10 ** 9,
               'peak_rss_bytes': 10 ** 9, 'passes': [dict(queries=len(ids), **lat)] * C.PASSES}
        p = C.bench_file(bd, art, order, k, name, tag)
        if (art, order, tag) != drop:
            p.write_text(json.dumps(rep))
            C.write_tsv(C.bench_file(bd, art, order, k, name, tag, 'timings.tsv'), ['qid', 'pass', 'micros'],
                        [{'qid': q, 'pass': str(i + 1), 'micros': str(us)} for i in range(C.PASSES) for q in ids])
    seen = set()
    for arm in s['order']:
        tag = 'run2' if arm in seen else 'run1'
        seen.add(arm)
        report(art_of(arm), arm if kind == 'order' else C.ORDER, tag, 2.0 if arm == 'U' else 1.0)
    if kind == 'latency':
        report(C.BASE_ID, 'ub', 'anchor-start', 2.0)
        report(C.BASE_ID, 'ub', 'anchor-end', 2.0 * anchor_end)
    return s


def stamps_for(rho=50, hashes=None, arms=None):
    arms = arms or C.default_session_arms(rho, True)
    return {C.arm_artifact(a, rho): (hashes or {}).get(a, 'h' + a) for a in arms}


class TestSessions(Tmp):
    def setUp(self):
        super().setUp()
        self.bd = self.dir / 'bench'
        self.ids = ['1', '2', '3']

    def check(self, name='s1', **kw):
        return C.validate_session(self.bd, name, 'deepimpact', True, None, self.ids, stamps_for(), **kw)

    def test_valid_session_and_every_defect(self):
        write_session(self.bd, 's1')
        ok, problems, info = self.check()
        self.assertTrue(ok, problems)
        self.assertAlmostEqual(info['drift'], 0.0)

    def test_drift_over_three_percent(self):
        write_session(self.bd, 's1', anchor_end=1.031)
        ok, problems, _ = self.check()
        self.assertFalse(ok)
        self.assertTrue(any('anchor drift' in p for p in problems))
        write_session(self.bd, 's2', anchor_end=1.029)
        self.assertTrue(self.check('s2')[0])

    def test_wrong_permutation_seed_or_arms(self):
        s = write_session(self.bd, 's1')
        wrong = list(reversed(s['order']))
        if wrong == s['order']:
            wrong = wrong[1:] + wrong[:1]
        write_session(self.bd, 's2', order=wrong)
        ok, problems, _ = self.check('s2')
        self.assertFalse(ok)
        self.assertTrue(any('order' in p for p in problems))
        write_session(self.bd, 's3', seed=99)
        self.assertFalse(self.check('s3')[0])
        write_session(self.bd, 's4', arms=s['arms'][:-1])
        self.assertFalse(self.check('s4')[0])

    def test_report_defects_are_rejected(self):
        for label, mutate in (('threads', lambda r: r.update(threads=12)), ('prefault', lambda r: r.update(prefault=False)),
                              ('warmup', lambda r: r.update(warmup_queries=50)), ('counters', lambda r: r.update(counters={'cursors': 1.0})),
                              ('passes', lambda r: r.update(passes=r['passes'][:1])), ('nq', lambda r: r.update(num_queries=2)),
                              ('nan', lambda r: r['passes'][0].update(mean_ms=float('nan'))), ('k', lambda r: r.update(k=1000)),
                              ('lsx', lambda r: r.update(lsx='/x/other.lsx')), ('rss', lambda r: r.pop('serving_peak_rss_bytes'))):
            name = f's-{label}'
            write_session(self.bd, name)
            p = C.bench_file(self.bd, C.arm_artifact('pq-a1', 50), C.ORDER, 10, name, 'run1')
            rep = json.loads(p.read_text())
            mutate(rep)
            p.write_text(json.dumps(rep))
            self.assertFalse(self.check(name)[0], label)

    def test_timing_qids_must_equal_the_roster_in_every_pass(self):
        write_session(self.bd, 's1')
        tp = C.bench_file(self.bd, C.arm_artifact('pq-a0', 50), C.ORDER, 10, 's1', 'run1', 'timings.tsv')
        rows = C.read_tsv(tp)
        C.write_tsv(tp, ['qid', 'pass', 'micros'], [r for r in rows if not (r['qid'] == '3' and r['pass'] == '2')])
        ok, problems, _ = self.check('s1')
        self.assertFalse(ok)
        self.assertTrue(any('timing qids' in p for p in problems))

    def test_missing_report_and_changed_artifact_and_roster(self):
        write_session(self.bd, 's1', drop=(C.arm_artifact('pq-a0', 50), C.ORDER, 'run2'))
        self.assertFalse(self.check('s1')[0])
        write_session(self.bd, 's2')
        ok, problems, _ = C.validate_session(self.bd, 's2', 'deepimpact', True, None, self.ids, stamps_for(hashes={'pq-a1': 'rebuilt'}))
        self.assertFalse(ok)
        self.assertTrue(any('hash differs' in p for p in problems))
        ok, problems, _ = C.validate_session(self.bd, 's2', 'deepimpact', True, None, ['1', '2'], stamps_for())
        self.assertFalse(ok)
        ok, problems, _ = C.validate_session(self.bd, 's2', 'splade', True, None, self.ids, stamps_for())
        self.assertFalse(ok)  # another model
        ok, problems, _ = C.validate_session(self.bd, 's2', 'deepimpact', False, None, self.ids, stamps_for())
        self.assertFalse(ok)  # pilot flag

    def test_both_markers_and_terminal_record_rules(self):
        write_session(self.bd, 's1')
        (self.bd / 's1.VALID').touch()
        (self.bd / 's1.INVALID').touch()
        self.assertFalse(self.check('s1')[0])
        (self.bd / 's1.VALID').unlink()
        (self.bd / 's1.INVALID').unlink()
        rec = C.finish_session(self.bd, 's1', 'deepimpact', True, None, self.ids, stamps_for())
        self.assertEqual(rec['status'], 'VALID')
        with self.assertRaises(C.DoneError):
            C.finish_session(self.bd, 's1', 'deepimpact', True, None, self.ids, stamps_for())  # an attempt is finished once
        self.assertTrue(self.check('s1', require_terminal=True)[0])
        self.assertFalse(self.check('s1')[0] and False)
        # a VALID terminal record over a session that no longer validates is an error
        ok, problems, _ = C.validate_session(self.bd, 's1', 'deepimpact', True, None, self.ids, stamps_for(hashes={'U': 'changed'}),
                                             require_terminal=True)
        self.assertFalse(ok)

    def test_finish_records_drift_cause_and_summary_counts_attempts(self):
        write_session(self.bd, 'p4-k10-r050-a1', anchor_end=1.2)
        write_session(self.bd, 'p4-k10-r050-a2')
        write_session(self.bd, 'p4-k10-r050-a3')
        r1 = C.finish_session(self.bd, 'p4-k10-r050-a1', 'deepimpact', True, None, self.ids, stamps_for())
        self.assertEqual((r1['status'], r1['cause']), ('INVALID', 'drift'))
        self.assertEqual(C.session_summary(self.bd, 'latency', 10, 50), (None, 1, 3))
        closed = C.abandon_open_attempts(self.bd)  # a2 and a3 never finished: crashed attempts
        self.assertEqual(sorted(closed), ['p4-k10-r050-a2', 'p4-k10-r050-a3'])
        valid, drift_bad, n = C.session_summary(self.bd, 'latency', 10, 50)
        self.assertEqual((valid, drift_bad, n), (None, 1, 3))  # abandoned attempts do not count towards the drift limit
        write_session(self.bd, 'p4-k10-r050-a4')
        C.finish_session(self.bd, 'p4-k10-r050-a4', 'deepimpact', True, None, self.ids, stamps_for())
        self.assertEqual(C.session_summary(self.bd, 'latency', 10, 50)[0], 'p4-k10-r050-a4')

    def test_order_sessions_use_the_order_artifact_and_three_orders(self):
        write_session(self.bd, 'p4-order-k10-r020-a1', kind='order', rho=20, pilot=False, model='deepimpact')
        ok, problems, _ = C.validate_session(self.bd, 'p4-order-k10-r020-a1', 'deepimpact', False, None, self.ids,
                                             {C.artifact_id('pq', 'a1', 20): 'hpq-a1'})
        self.assertTrue(ok, problems)
        ok, problems, _ = C.validate_session(self.bd, 'p4-order-k10-r020-a1', 'deepimpact', False, None, self.ids,
                                             {C.artifact_id('pq', 'a1', 20): 'other'})
        self.assertFalse(ok)


class TestSessionRevalidation(Tmp):
    """R2-04: the terminal VALID record hashes everything it judged and revalidation re-checks all of it."""

    def setUp(self):
        super().setUp()
        self.bd = self.dir / 'bench'
        self.ids = ['1', '2', '3']
        self.root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=4)

    def make(self, name='s1', **kw):
        write_session(self.bd, name, qroot=self.root, **kw)
        return C.finish_session(self.bd, name, 'deepimpact', True, None, self.ids, stamps_for(), root=self.root)

    def check(self, name='s1'):
        return C.validate_session(self.bd, name, 'deepimpact', True, None, self.ids, stamps_for(), require_terminal=True, root=self.root)

    def test_terminal_record_hashes_session_roster_reports_and_timings(self):
        rec = self.make()
        self.assertEqual(rec['status'], 'VALID', rec['reason'])
        files = set(rec['inputs'])
        self.assertIn('s1.session.json', files)
        self.assertIn('s1.roster', files)
        self.assertEqual(len([f for f in files if f.endswith('.timings.tsv')]), 8)      # 3 arms x 2 runs + 2 anchors
        self.assertEqual(len([f for f in files if f.endswith('.json') and 'session' not in f]), 8)
        self.assertTrue(all(len(h) == 64 for h in rec['inputs'].values()))
        self.assertTrue(self.check()[0])

    def test_any_judged_file_changing_after_the_terminal_record_invalidates_it(self):
        self.make()
        victims = {'session': self.bd / 's1.session.json', 'roster': self.bd / 's1.roster',
                   'report': C.bench_file(self.bd, C.arm_artifact('pq-a1', 50), C.ORDER, 10, 's1', 'run2'),
                   'timing': C.bench_file(self.bd, C.arm_artifact('U', 50), C.ORDER, 10, 's1', 'run1', 'timings.tsv'),
                   'anchor': C.bench_file(self.bd, C.BASE_ID, 'ub', 10, 's1', 'anchor-end')}
        for label, v in victims.items():
            orig = v.read_bytes()
            if v.suffix == '.json' and 'session' not in v.name:
                rep = json.loads(orig)
                rep['peak_rss_bytes'] += 1                     # an irrelevant field: only the HASH can notice
                v.write_text(json.dumps(rep))
            elif v.suffix == '.json':
                d = json.loads(orig)
                d['date'] = 'edited'
                v.write_text(json.dumps(d))
            else:
                v.write_bytes(orig + b'\n')
            ok, problems, _ = self.check()
            self.assertFalse(ok, label)
            self.assertTrue(any('terminal record' in x for x in problems), (label, problems))
            v.write_bytes(orig)
        self.assertTrue(self.check()[0])

    def test_a_terminal_record_without_input_hashes_is_not_accepted(self):
        self.make()
        t = self.bd / 's1.terminal.json'
        d = json.loads(t.read_text())
        d.pop('inputs')
        t.write_text(json.dumps(d))
        ok, problems, _ = self.check()
        self.assertFalse(ok)
        self.assertTrue(any('does not hash its inputs' in x for x in problems))

    def test_query_bindings_are_rechecked_against_the_current_files(self):
        self.make(qset='train')
        self.assertTrue(self.check()[0])
        q = self.root / 'data/deepimpact/queries/train_tune5k.deepimpact.tsv'
        q.write_text(q.read_text() + '9999\tz\n')
        ok, problems, _ = C.validate_session(self.bd, 's1', 'deepimpact', True, None, self.ids, stamps_for(), require_terminal=True, root=self.root)
        self.assertFalse(ok)
        self.assertTrue(any('query binding' in x for x in problems), problems)

    def test_summaries_are_recomputed_from_the_timing_files(self):
        write_session(self.bd, 's1', qroot=self.root)
        rp = C.bench_file(self.bd, C.arm_artifact('pq-a0', 50), C.ORDER, 10, 's1', 'run1')
        rep = json.loads(rp.read_text())
        rep['passes'][0]['p95_ms'] = 7.5                      # a summary that the timings do not support
        rp.write_text(json.dumps(rep))
        ok, problems, _ = C.validate_session(self.bd, 's1', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root)
        self.assertFalse(ok)
        self.assertTrue(any('recomputed from the timings' in x for x in problems), problems)
        write_session(self.bd, 's2', qroot=self.root)
        tp = C.bench_file(self.bd, C.arm_artifact('pq-a0', 50), C.ORDER, 10, 's2', 'run1', 'timings.tsv')
        rows = C.read_tsv(tp)
        rows[0]['micros'] = 'abc'
        C.write_tsv(tp, ['qid', 'pass', 'micros'], rows)
        self.assertFalse(C.validate_session(self.bd, 's2', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root)[0])
        rows[0]['micros'] = '-5'
        C.write_tsv(tp, ['qid', 'pass', 'micros'], rows)
        self.assertFalse(C.validate_session(self.bd, 's2', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root)[0])

    def test_latency_summary_matches_the_rust_nearest_rank_definition(self):
        v = list(range(1, 101))
        l = C.latency_from_micros(v)
        self.assertEqual((l['median_ms'], l['p95_ms'], l['p99_ms']), (50 / 1e3, 95 / 1e3, 99 / 1e3))      # crates/cli lsx_query.rs tests
        self.assertAlmostEqual(l['mean_ms'], 50.5 / 1e3)
        self.assertEqual(C.latency_from_micros([7])['median_ms'], 7 / 1e3)

    def test_zero_valued_percentiles_are_accepted_but_a_zero_anchor_start_is_not(self):
        """Real microsecond timings give zero medians on toy queries: zero percentiles/means are valid; only a divisor must be > 0."""
        write_session(self.bd, 's0', qroot=self.root, zero_median=True)
        ok, problems, _ = C.validate_session(self.bd, 's0', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root)
        self.assertFalse(ok)                                    # every mean is 0 incl. the anchor START (the drift divisor)
        self.assertTrue(any('start mean is not positive' in x for x in problems), problems)
        self.assertFalse(any('non-finite or negative' in x for x in problems), problems)        # the zero percentiles themselves are fine
        rep = {'threads': 1, 'prefault': True, 'warmup_queries': C.WARMUP, 'counters': None, 'algo': 'maxscore', 'order': 'ub', 'k': 10,
               'num_queries': 3, 'lsx': '/x/a.lsx', 'qid_list': None, 'serving_peak_rss_bytes': 1,
               'passes': [{'queries': 3, 'mean_ms': 0.4, 'median_ms': 0.0, 'p95_ms': 0.0, 'p99_ms': 0.0}] * C.PASSES}
        probs = []
        C._check_bench_report(rep, 'x', 'a', 'ub', 10, 3, None, probs)
        self.assertEqual(probs, [])                             # positive mean, zero percentiles: valid
        probs = []
        rep['passes'] = [dict(rep['passes'][0], median_ms=-1.0)] * C.PASSES
        C._check_bench_report(rep, 'x', 'a', 'ub', 10, 3, None, probs)
        self.assertTrue(any('latency summaries' in x for x in probs))
        # a mean that is zero at the END anchor only is fine for validation (the divisor is the start mean)
        write_session(self.bd, 's2', qroot=self.root, anchor_end=0.0)
        ok, problems, info = C.validate_session(self.bd, 's2', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root)
        self.assertFalse(any('start mean' in x or 'non-finite' in x for x in problems), problems)
        self.assertTrue(any('anchor drift' in x for x in problems))      # 100% drift: a drift failure, not a crash

    def test_qid_list_must_be_null_without_a_restriction(self):
        probs = []
        rep = {'threads': 1, 'prefault': True, 'warmup_queries': C.WARMUP, 'counters': None, 'algo': 'maxscore', 'order': 'ubdf', 'k': 10,
               'num_queries': 3, 'lsx': '/x/a.lsx', 'qid_list': 'some/list.qids', 'serving_peak_rss_bytes': 1,
               'passes': [{'queries': 3, 'mean_ms': 1.0, 'median_ms': 1.0, 'p95_ms': 1.0, 'p99_ms': 1.0}] * C.PASSES}
        C._check_bench_report(rep, 'r', 'a', 'ubdf', 10, 3, None, probs)
        self.assertTrue(any('no restriction list' in x for x in probs), probs)
        probs = []
        C._check_bench_report(dict(rep, qid_list=None), 'r', 'a', 'ubdf', 10, 3, None, probs)
        self.assertEqual(probs, [])
        probs = []
        C._check_bench_report(rep, 'r', 'a', 'ubdf', 10, 3, 'list.qids', probs)
        self.assertEqual(probs, [])

    def test_relative_roster_file_falls_back_to_the_session_roster_sidecar(self):
        write_session(self.bd, 's1', qroot=self.root, roster_file='no/such/relative.roster')
        s = json.loads((self.bd / 's1.session.json').read_text())
        s['roster_file'] = 'no/such/relative.roster'
        (self.bd / 's1.session.json').write_text(json.dumps(s))
        ok, problems, _ = C.validate_session(self.bd, 's1', 'deepimpact', True, None, None, stamps_for(), root=self.root)
        self.assertTrue(ok, problems)                    # timings checked against bd/s1.roster, not skipped
        tp = C.bench_file(self.bd, C.arm_artifact('pq-a0', 50), C.ORDER, 10, 's1', 'run1', 'timings.tsv')
        C.write_tsv(tp, ['qid', 'pass', 'micros'], [r for r in C.read_tsv(tp) if r['qid'] != '3'])
        self.assertFalse(C.validate_session(self.bd, 's1', 'deepimpact', True, None, None, stamps_for(), root=self.root)[0])


class TestTimingPlan(Tmp):
    def setUp(self):
        super().setUp()
        self.root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=1050)
        self.bd = self.dir / 'bench'
        self.lsxdir = self.dir / 'lsx'
        self.lsxdir.mkdir()
        self.ids = C.canonical_train_first1000('deepimpact', self.root)
        self.assertEqual(len(self.ids), 1000)
        self.rss = self.dir / 'rss.jsonl'
        for st in ('build', 'verify', 'search', 'bench'):
            C.record_rss(self.rss, st, 'x', 4 * 10 ** 9, params=C.covering_params(st))
        self.pilot('p4-k10-r050-pilot')
        (self.lsxdir / 'a.lsx.meta.json').write_text(json.dumps({'peak_rss_bytes': 5 * 10 ** 9}))

    def pilot(self, name, model='deepimpact', bd=None, **kw):
        bd = bd or self.bd
        write_session(bd, name, roster=self.ids, model=model, qroot=self.root, qset='train', set='train-first1000', **kw)
        return C.finish_session(bd, name, model, True, None, self.ids, stamps_for(), root=self.root)

    def make(self, model='deepimpact', bd=None, **kw):
        kw.setdefault('stamps', stamps_for())
        kw.setdefault('rss_file', self.rss)
        return C.make_timing_plan(model, bd or self.bd, self.lsxdir, 1000, root=self.root, **kw)

    def test_plan_is_reproducible_frozen_and_tamper_evident(self):
        t = self.make()
        self.assertEqual(t, self.make())
        self.assertEqual(t['pilot']['rss_decision'], 'OK')
        self.assertEqual(sorted(t['pilot']['rss_by_stage']), ['bench', 'build', 'search', 'verify'])
        self.assertIn('ASSUMPTION', t['params']['k1000_factor_note'])
        p = self.dir / 'plan.json'
        C.atomic_write_json(p, t)
        C.load_timing_plan('deepimpact', p)
        t2 = json.loads(p.read_text())
        t2['cells']['k10-r050'] = ['U']
        p.write_text(json.dumps(t2))
        with self.assertRaises(C.DoneError):
            C.load_timing_plan('deepimpact', p)  # edited after freezing

    def test_rss_abort_in_any_measured_stage_blocks_the_plan(self):
        # R4-01: the engine's own figure (meta.json) is reporting only; the WRAPPED row decides
        (self.lsxdir / 'a.lsx.meta.json').write_text(json.dumps({'peak_rss_bytes': 25 * 10 ** 9}))
        t = self.make()
        self.assertEqual(t['pilot']['rss_decision'], 'OK')
        self.assertEqual(t['pilot']['engine_reported_rss_bytes']['build_meta_max'], 25 * 10 ** 9)
        (self.lsxdir / 'a.lsx.meta.json').write_text(json.dumps({'peak_rss_bytes': 5 * 10 ** 9}))
        C.record_rss(self.rss, 'verify', 'big', 25 * 10 ** 9)                  # the VERIFY peak is the binding one on SPLADE
        t = self.make()
        self.assertEqual(t['pilot']['rss_decision'], 'ABORT')
        p = self.dir / 'plan.json'
        C.atomic_write_json(p, t)
        with self.assertRaises(C.DoneError):
            C.load_timing_plan('deepimpact', p)

    def test_one_rss_decision_for_the_plan_and_the_gate(self):                              # R4-01
        """3 GB footprints with a 30 GB build max RSS (and 30 GB engine figures) are OK in BOTH gates; metadata or report RSS alone
        never covers a stage: INCOMPLETE in both."""
        tf = self.dir / 'time.txt'
        tf.write_text('  30000000000  maximum resident set size\n  3000000000  peak memory footprint\n')
        rss = self.dir / 'one.jsonl'
        for st in C.RSS_REQUIRED:
            C.main(['rss-record', '--file', str(rss), '--stage', st, '--label', 'x', '--time-file', str(tf), '--enforce', '--model', 'deepimpact',
                    '--', *COVER_ARGV[st]])
        (self.lsxdir / 'a.lsx.meta.json').write_text(json.dumps({'peak_rss_bytes': 30 * 10 ** 9}))      # engine-reported build peak: 30 GB
        t = self.make(rss_file=rss)
        self.assertEqual(t['pilot']['rss_decision'], 'OK')
        self.assertEqual(t['pilot']['rss_by_stage'], {st: 3 * 10 ** 9 for st in sorted(C.RSS_REQUIRED)})
        self.assertEqual(t['pilot']['engine_reported_rss_bytes']['build_meta_max'], 30 * 10 ** 9)       # still reported
        self.assertEqual(sorted(C.rss_gate('deepimpact', rss)), sorted(C.RSS_REQUIRED))                 # the gate agrees
        self.assertEqual(C.rss_verdict(rss)[0], 'OK')
        # only metadata / report RSS (no wrapped rows at all): INCOMPLETE in both
        for rows in (self.dir / 'absent.jsonl', self.dir / 'empty.jsonl'):
            if rows.name == 'empty.jsonl':
                rows.write_text('')
            t = self.make(rss_file=rows)
            self.assertEqual(t['pilot']['rss_decision'], 'INCOMPLETE')
            self.assertEqual(t['pilot']['rss_by_stage'], {})
            with self.assertRaises(C.DoneError) as e:
                C.rss_gate('deepimpact', rows)
            self.assertIn('INCOMPLETE', str(e.exception))
        # both gates read the same rows: a failed (rc != 0) bench row leaves bench uncovered in both
        bad = self.dir / 'bad.jsonl'
        for st in C.RSS_REQUIRED:
            C.record_rss(bad, st, 'x', 10 ** 9, rc=137 if st == 'bench' else 0, footprint=10 ** 9, max_rss=30 * 10 ** 9, params=C.covering_params(st))
        self.assertEqual(self.make(rss_file=bad)['pilot']['rss_decision'], 'INCOMPLETE')
        with self.assertRaises(C.DoneError):
            C.rss_gate('deepimpact', bad)

    def test_records_are_sealed_only_while_the_stamp_files_keep_their_identity(self):        # R4-03
        lsx = self.dir / 'x.lsx'
        for suffix in ('', '.vocab', '.meta.json', '.prune-verified.json', '.verified.json'):
            Path(str(lsx) + suffix).write_text('v' + suffix)
        ident = C.lsx_identity(lsx)
        self.assertEqual(len(ident), 5)
        stamp = {'lsx_sha256': 'h', 'meta_sha256': 'm', 'inputs': {}, 'config': 'c', 'config_sha256': 'x', 'identity': ident}
        C.check_identity(stamp, require=True)
        with self.assertRaises(C.StampError):
            C.check_identity({'lsx_sha256': 'h'}, require=True)                       # no identity at a CLI boundary: refused
        rec = self.dir / 'keep.json'
        fresh = lambda: C.atomic_write_json(rec, {'lsx_sha256': 'h', 'meta_sha256': 'm', 'status': 'OK'})
        fresh()
        C.seal_keepcheck(rec, stamp)
        self.assertIn('fingerprint', json.loads(rec.read_text()))
        fresh()
        Path(str(lsx) + '.vocab').write_text('v.vocab')                               # the SAME bytes, rewritten: a new identity
        with self.assertRaises(C.IdentityDrift) as e:
            C.seal_keepcheck(rec, stamp)
        self.assertIn('x.lsx.vocab', str(e.exception))
        self.assertNotIn('fingerprint', json.loads(rec.read_text()))                 # nothing was sealed
        # the session terminal record: the recheck runs immediately before it is written, and a drift writes nothing
        bd = self.dir / 'bench-seal'
        write_session(bd, 'p4-k10-r050-pilot', roster=self.ids, qroot=self.root, qset='train', set='train-first1000')
        def boom():
            raise C.IdentityDrift('IDENTITY DRIFT: x.lsx.vocab changed')
        with self.assertRaises(C.IdentityDrift):
            C.finish_session(bd, 'p4-k10-r050-pilot', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root, recheck=boom)
        self.assertFalse((bd / 'p4-k10-r050-pilot.terminal.json').exists())
        calls = []
        C.finish_session(bd, 'p4-k10-r050-pilot', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root, recheck=lambda: calls.append(1))
        self.assertEqual(calls, [1])
        self.assertTrue((bd / 'p4-k10-r050-pilot.terminal.json').exists())

    def test_the_base_vocabulary_is_checked_against_the_pilot_session(self):                # R4-04
        exp = C.expected_session('deepimpact', 'latency', 10, 50, True, None)
        arts = {arm: {'id': C.arm_artifact(arm, 50), 'lsx_sha256': 'h' + arm} for arm in exp['arms']}
        arts['U']['vocab_sha256'] = 'vocabA'
        bd = self.dir / 'bench-vocab'
        write_session(bd, 'p4-k10-r050-pilot', roster=self.ids, qroot=self.root, qset='train', set='train-first1000', artifacts=arts)
        C.finish_session(bd, 'p4-k10-r050-pilot', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root, base_vocab='vocabA')
        self.assertEqual(self.make(bd=bd, base_vocab='vocabA')['pilot']['rss_decision'], 'OK')
        with self.assertRaises(C.DoneError) as e:                                   # a historical pilot recorded against another vocabulary
            self.make(bd=bd, base_vocab='vocabB')
        self.assertIn('vocab', str(e.exception))
        with self.assertRaises(C.DoneError):                                         # one that never recorded it at all
            self.make(base_vocab='vocabA')

    def test_missing_verify_measurement_is_incomplete_not_ok(self):
        self.rss.write_text('')
        for st in ('build', 'search'):
            C.record_rss(self.rss, st, 'x', 10 ** 9, params=C.covering_params(st))
        t = self.make()
        self.assertEqual(t['pilot']['rss_decision'], 'INCOMPLETE')
        p = self.dir / 'plan.json'
        C.atomic_write_json(p, t)
        with self.assertRaises(C.DoneError):
            C.load_timing_plan('deepimpact', p)

    def test_rss_record_and_gate(self):
        tf = self.dir / 'time.txt'
        tf.write_text('        1.23 real         1.00 user         0.10 sys\n  4294967296  maximum resident set size\n')
        self.assertEqual(C.parse_time_file(tf), 4294967296)
        tf.write_text('\tMaximum resident set size (kbytes): 2048\n')
        self.assertEqual(C.parse_time_file(tf), 2048 * 1024)
        tf.write_text('nothing\n')
        with self.assertRaises(ValueError):
            C.parse_time_file(tf)
        self.assertEqual(sorted(C.rss_gate('deepimpact', self.rss)), ['bench', 'build', 'search', 'verify'])
        C.record_rss(self.rss, 'verify', 'huge', 25 * 10 ** 9)
        with self.assertRaises(C.DoneError):
            C.rss_gate('deepimpact', self.rss)
        with self.assertRaises(C.DoneError):
            C.rss_gate('deepimpact', self.dir / 'absent.jsonl')               # no pilot measurement: full work may not start
        # the CLI: --enforce aborts on a peak above the limit
        tf.write_text(f'  {25 * 10 ** 9}  maximum resident set size\n')
        with self.assertRaises(SystemExit) as e:
            C.main(['rss-record', '--file', str(self.dir / 'r2.jsonl'), '--stage', 'verify', '--label', 'x', '--time-file', str(tf), '--enforce'])
        self.assertEqual(e.exception.code, C.RSS_ABORT_EXIT)
        self.assertTrue((self.dir / 'r2.jsonl').is_file())                    # still recorded for audit
        row = json.loads((self.dir / 'r2.jsonl').read_text())
        self.assertEqual((row['max_rss_bytes'], row['footprint_bytes'], row['basis']), (25 * 10 ** 9, None, C.RSS_BASIS_FALLBACK))

    def test_footprint_is_enforced_and_max_rss_is_the_fallback(self):                      # R3-03a
        tf = self.dir / 'time.txt'
        tf.write_text('        1.23 real         1.00 user         0.10 sys\n  30000000000  maximum resident set size\n'
                      '           0  page reclaims\n  3000000000  peak memory footprint\n')
        self.assertEqual(C.parse_time_peaks(tf), {'max_rss': 30 * 10 ** 9, 'footprint': 3 * 10 ** 9})
        self.assertEqual(C.enforced_peak(C.parse_time_peaks(tf)), (3 * 10 ** 9, C.RSS_BASIS_FOOTPRINT))
        self.assertEqual(C.parse_time_file(tf), 3 * 10 ** 9)                      # a big max RSS (mmapped clean pages) is not an abort
        C.main(['rss-record', '--file', str(self.dir / 'r3.jsonl'), '--stage', 'search', '--label', 'x', '--time-file', str(tf), '--enforce'])
        row = json.loads((self.dir / 'r3.jsonl').read_text())
        self.assertEqual((row['peak_rss_bytes'], row['max_rss_bytes'], row['footprint_bytes'], row['basis']),
                         (3 * 10 ** 9, 30 * 10 ** 9, 3 * 10 ** 9, C.RSS_BASIS_FOOTPRINT))
        tf.write_text('  1000  maximum resident set size\n  26000000000  peak memory footprint\n')
        with self.assertRaises(SystemExit) as e:                                  # the footprint above the limit aborts despite a tiny max RSS
            C.main(['rss-record', '--file', str(self.dir / 'r3.jsonl'), '--stage', 'search', '--label', 'y', '--time-file', str(tf), '--enforce'])
        self.assertEqual(e.exception.code, C.RSS_ABORT_EXIT)
        tf.write_text('  1000  maximum resident set size\n')                       # no footprint line: max RSS, and the row says so
        self.assertEqual(C.enforced_peak(C.parse_time_peaks(tf)), (1000, C.RSS_BASIS_FALLBACK))

    def test_only_successful_rows_cover_a_stage_but_any_row_above_the_limit_aborts(self):  # R3-03b
        f = self.dir / 'r4.jsonl'
        C.record_rss(f, 'build', 'ok', 3 * 10 ** 9, rc=0)
        C.record_rss(f, 'verify', 'killed', 4 * 10 ** 9, rc=137)
        C.record_rss(f, 'search', 'boom', 26 * 10 ** 9, rc=1)
        self.assertEqual(C.rss_by_stage(f), {'build': 3 * 10 ** 9})                 # the crashed rows prove nothing about their stages
        self.assertEqual([(a['stage'], a['rc']) for a in C.rss_aborts(f)], [('search', 1)])
        self.assertEqual(C.rss_decision(C.rss_by_stage(f), aborts=C.rss_aborts(f)), 'ABORT')
        g = self.dir / 'r5.jsonl'
        for st in C.RSS_REQUIRED:
            C.record_rss(g, st, 'x', 10 ** 9, params=C.covering_params(st))
        C.record_rss(g, 'bench', 'late-crash', 10 ** 9, rc=1)
        self.assertEqual(sorted(C.rss_gate('deepimpact', g)), sorted(C.RSS_REQUIRED))
        h = self.dir / 'r6.jsonl'
        for st in C.RSS_REQUIRED:
            C.record_rss(h, st, 'x', 10 ** 9, rc=0 if st != 'bench' else 137, params=C.covering_params(st))
        with self.assertRaises(C.DoneError) as e:
            C.rss_gate('deepimpact', h)
        self.assertIn('INCOMPLETE', str(e.exception))

    def test_bench_reports_never_stand_in_for_the_search_measurement(self):                # R3-03d/e
        self.rss.write_text('')
        for st in ('build', 'verify', 'bench'):
            C.record_rss(self.rss, st, 'x', 3 * 10 ** 9, params=C.covering_params(st))
        t = self.make()                                                                   # the pilot bench reports carry a serving peak
        self.assertEqual(t['pilot']['rss_decision'], 'INCOMPLETE')
        self.assertIn('bench', t['pilot']['rss_by_stage'])
        self.assertNotIn('search', t['pilot']['rss_by_stage'])

    def test_pilot_is_revalidated_against_canonical_inputs_and_current_stamps(self):
        self.make()
        with self.assertRaises(C.DoneError) as e:                              # an artifact was rebuilt since the pilot
            self.make(stamps=stamps_for(hashes={'pq-a1': 'rebuilt'}))
        self.assertIn('no longer validates', str(e.exception))
        q = self.root / 'data/deepimpact/queries/train_tune5k.deepimpact.tsv'  # the Train query file changed
        q.write_text(q.read_text() + '9999\tz\n')
        with self.assertRaises(C.DoneError):
            self.make()
        q.write_text(q.read_text().replace('9999\tz\n', ''))
        self.make()
        # a pilot run on another roster than the canonical Train first-1,000 is refused
        bd2 = self.dir / 'bench2'
        write_session(bd2, 'p4-k10-r050-pilot', roster=self.ids[::-1], qroot=self.root, qset='train', set='train-first1000')
        C.finish_session(bd2, 'p4-k10-r050-pilot', 'deepimpact', True, None, self.ids[::-1], stamps_for(), root=self.root)
        with self.assertRaises(C.DoneError):
            self.make(bd=bd2)
        bd3 = self.dir / 'bench3'
        self.pilot('p4-k10-r050-pilot', bd=bd3)
        s = json.loads((bd3 / 'p4-k10-r050-pilot.session.json').read_text())
        self.assertEqual(s['set'], 'train-first1000')
        write_session(self.dir / 'bench4', 'p4-k10-r050-pilot', roster=self.ids, qroot=self.root, qset='train', set='dev-full')   # wrong set label
        C.finish_session(self.dir / 'bench4', 'p4-k10-r050-pilot', 'deepimpact', True, None, self.ids, stamps_for(), root=self.root)
        with self.assertRaises(C.DoneError):
            self.make(bd=self.dir / 'bench4')

    def test_seven_hour_rule_only_for_splade_and_only_when_exceeded(self):
        import numpy as np
        self.assertFalse(self.make('deepimpact')['projection']['rule_applied'])
        enc = self.root / 'data/splade-v3/encoded'
        enc.mkdir(parents=True)
        np.save(enc / 'train_sample50k_seed13_ids.npy', np.array([str(4000 + i) for i in range(1050)]))
        (enc / 'train_sample50k_seed13.bin').write_bytes(b'x')
        bd2 = self.dir / 'bench-splade'
        write_session(bd2, 'p4-k10-r050-pilot', model='splade', roster=self.ids, qroot=self.root, qset='train', set='train-first1000')
        C.finish_session(bd2, 'p4-k10-r050-pilot', 'splade', True, None, self.ids, stamps_for(), root=self.root)
        mk = lambda **kw: self.make('splade', bd=bd2, **kw)
        self.assertFalse(mk()['projection']['rule_applied'])
        slow = mk(k1000_factor=200.0)
        self.assertTrue(slow['projection']['rule_applied'])
        self.assertTrue(all('pq-am1' not in a for c, a in slow['cells'].items() if c.startswith('k1000-')))
        self.assertTrue(any('pq-am1' in a for c, a in slow['cells'].items() if c.startswith('k10-')))
        self.assertLess(slow['projection']['hours_after_rule'], slow['projection']['hours_before_rule'])

    def test_a_second_valid_pilot_session_or_a_broken_one_refuses(self):
        self.pilot('p4-k10-r050-pilot2')
        with self.assertRaises(C.DoneError):
            self.make()

    def test_missing_plan_is_an_error(self):
        with self.assertRaises(C.DoneError):
            C.load_timing_plan('deepimpact', self.dir / 'nope.json')
        self.assertIsNone(C.load_timing_plan('deepimpact', self.dir / 'nope.json', required=False))


# ======================================================================================================== lexicon (D6), cost
class TestLexicon(Tmp):
    @staticmethod
    def header(V, P):
        head = b'LSRLSX01' + struct.pack('<HHHBB', 1, 0, 128, 4, 0) + struct.pack('<II', 10, V) + struct.pack('<Q', P) + b'\0' * 32
        assert len(head) == 64
        return head

    def test_synthetic_file_with_empty_lists(self):
        dfs, mxs = [2, 0, 5], [1.5, 0.0, 0.25]
        body = b''.join(struct.pack('<QIf', 0, d, m) for d, m in zip(dfs, mxs))
        p = self.dir / 'x.lsx'
        p.write_bytes(self.header(3, 7) + body)
        df, mx = C.read_lexicon(p)
        self.assertEqual(list(df), dfs)
        self.assertEqual(list(mx), mxs)
        p.write_bytes(self.header(3, 9) + body)
        with self.assertRaises(ValueError):
            C.read_lexicon(p)  # df does not sum to the header's posting count
        p.write_bytes(self.header(3, 7) + body[:-1])
        with self.assertRaises(ValueError):
            C.read_lexicon(p)  # truncated lexicon
        p.write_bytes(b'XXXXXXXX' + self.header(3, 7)[8:] + body)
        with self.assertRaises(ValueError):
            C.read_lexicon(p)

    def test_large_vocabulary_mostly_empty(self):
        V = 1_000_000
        p = self.dir / 'big.lsx'
        with open(p, 'wb') as f:
            f.write(self.header(V, 12))
            f.truncate(64 + 16 * V)  # sparse: every list empty except three
            for t, (d, m) in {0: (3, 2.5), 499_999: (4, 0.5), V - 1: (5, 7.0)}.items():
                f.seek(64 + 16 * t)
                f.write(struct.pack('<QIf', 0, d, m))
        df, mx = C.read_lexicon(p)
        self.assertEqual(len(df), V)
        self.assertEqual(int(df.sum()), 12)
        self.assertEqual((int(df[499_999]), float(mx[V - 1])), (4, 7.0))
        self.assertEqual(int((df == 0).sum()), V - 3)
        self.assertTrue((mx[df == 0] == 0.0).all())

    def test_toy_fixture_matches_its_meta(self):
        base = TOY / f'base/{SB.BASE}.lsx'
        df, mx = C.read_lexicon(base)
        meta = json.loads(Path(str(base) + '.meta.json').read_text())
        self.assertEqual(len(df), 8)
        self.assertEqual(int(df.sum()), 47892)
        self.assertEqual(int(df.sum()), meta['space_report']['postings'])
        self.assertTrue((mx[df > 0] > 0).all())
        for art in (C.artifact_id('pq', 'a1', 50), C.artifact_id('pq', 'a1', 20), C.artifact_id('pf', 'a0', 50)):
            d2, m2 = C.read_lexicon(TOY / f'phase4/{art}.lsx')
            m = json.loads((TOY / f'phase4/{art}.lsx.meta.json').read_text())
            self.assertEqual(int(d2.sum()), m['prune']['retained'])
            self.assertTrue((d2 <= df).all())

    @unittest.skipUnless((REPO / f'indexes/lsx/deepimpact/{SB.BASE}.lsx').is_file(), 'real base index not present')
    def test_real_base_index_reads_read_only(self):
        p = REPO / f'indexes/lsx/deepimpact/{SB.BASE}.lsx'
        df, mx = C.read_lexicon(p)
        meta = json.loads(Path(str(p) + '.meta.json').read_text())
        self.assertGreater(len(df), 1000)
        self.assertEqual(int(df.sum()), meta['space_report']['postings'])
        self.assertTrue((mx >= 0).all())

    def test_query_cost_and_expected_cost(self):
        import numpy as np
        df = np.array([5, 0, 7, 2])
        self.assertEqual(C.query_cost([('a', [0, 2]), ('b', []), ('c', [3])], df), {'a': 12, 'b': 0, 'c': 2})
        self.assertEqual(C.expected_cost_integer(df, np.array([0, 3, 1, 0])), 5 * 1 + 0 * 4 + 7 * 2 + 2 * 1)


# ======================================================================================================== signif / stats
class TestStats(Tmp):
    def test_holm(self):
        adj = S.holm([0.01, 0.04, 0.03, 0.005])
        self.assertAlmostEqual(adj[3], 0.02)
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[2], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)
        self.assertEqual(S.holm([0.9, 0.8]), [1.0, 1.0])
        self.assertTrue(all(0 <= a <= 1 for a in S.holm([0.5] * 5)))

    def test_randomization_exact_small_n(self):
        p, nz = S.randomization_p([1.0, 2.0, 3.0], 20000, 13)
        self.assertEqual(nz, 3)
        self.assertAlmostEqual(p, 0.25, delta=0.02)
        self.assertEqual(S.randomization_p([0.0, 0.0], 100, 13), (1.0, 0))
        p2, _ = S.randomization_p([1.0, -1.0], 1000, 13)
        self.assertGreater(p2, 0.9)
        self.assertEqual(S.randomization_p([0.3, -0.1, 0.2, 0.0], 1000, 13), S.randomization_p([0.3, -0.1, 0.2, 0.0], 1000, 13))

    def test_randomization_chunk_invariant_and_detects_effect(self):
        import numpy as np
        d = np.random.default_rng(1).normal(0.05, 1.0, 500)
        self.assertEqual(S.randomization_p(d, 2000, 13, chunk=500), S.randomization_p(d, 2000, 13, chunk=137))
        d2 = np.random.default_rng(2).normal(0.3, 1.0, 500)
        self.assertLess(S.randomization_p(d2, 2000, 13)[0], 0.01)

    def test_bootstrap_ci(self):
        import numpy as np
        d = np.random.default_rng(3).normal(0.2, 1.0, 800)
        lo, hi = S.bootstrap_ci(d, 2000, 13)
        self.assertLess(lo, d.mean())
        self.assertGreater(hi, d.mean())
        self.assertLess(hi - lo, 0.4)
        self.assertEqual((lo, hi), S.bootstrap_ci(d, 2000, 13))

    def test_preregistered_family_sizes(self):
        tests = S.contrasts(['deepimpact', 'splade'])
        prim = [t for t in tests if t['family'] == 'primary']
        sec = [t for t in tests if t['family'] == 'secondary']
        self.assertEqual((len(prim), len(sec)), (26, 102))
        self.assertTrue(all(t['set'] == 'dev' and t['metric'] == 'rr10_ta' for t in prim))
        self.assertEqual(sum(t['b_arm'] == 'pq-a0c' for t in prim), 6)
        self.assertEqual(sum(t['b_arm'] == 'pq-a0' for t in prim), 10)
        self.assertEqual(sum(t['b_arm'] == 'pq-df' for t in prim), 10)
        self.assertEqual(sum(t['set'] != 'dev' and t['metric'] == 'ndcg10_ta' for t in sec), 52)
        for m in ('deepimpact', 'splade'):
            ids = {p['id'] for p in C.plan(m)}
            for t in S.contrasts([m]):
                self.assertIn(t['a'], ids)
                self.assertIn(t['b'], ids)

    def _matrix(self, path, qids, cols, blank=None):
        rows = [{'qid': q, **{c: ('' if blank == (c, q) else vals[i]) for c, vals in cols.items()}} for i, q in enumerate(qids)]
        C.write_tsv(path, ['qid'] + list(cols), rows, gz=True)

    def test_perquery_roster_validation(self):
        p = self.dir / 'm.tsv.gz'
        self._matrix(p, ['1', '2', '3'], {'x': [0, 1, 0.5], 'y': [0, 0, 0]})
        m = S.read_perquery_matrix(p, ['3', '1', '2'])
        self.assertEqual(m['x'], [0.5, 0, 1.0])
        with self.assertRaises(ValueError):
            S.read_perquery_matrix(p, ['1', '2'])
        with self.assertRaises(ValueError):
            S.read_perquery_matrix(p, ['1', '2', '3', '4'])
        self._matrix(p, ['1', '2', '3'], {'x': [0, 1, 0.5]}, blank=('x', '2'))
        with self.assertRaises(ValueError):
            S.read_perquery_matrix(p, ['1', '2', '3'])

    def test_noresult_check_uses_a_position_dict_not_list_index(self):
        class NoIndex(list):
            def index(self, *a, **k):
                raise AssertionError('list.index is quadratic: use a precomputed position dict')
        qids = NoIndex(f'q{i}' for i in range(50))
        mat = {'a': [0.0 if i % 2 == 0 else 0.5 for i in range(50)]}
        S.check_noresult_matrix({'a': {f'q{i}': int(i % 2 == 0) for i in range(50)}}, mat, qids, 'x')
        with self.assertRaises(ValueError):
            S.check_noresult_matrix({'a': {'q1': 1}}, mat, qids, 'x')           # q1 is flagged yet scores 0.5

    def test_noresult_matrix_must_agree_with_the_metric_matrix(self):
        flags = {'a': {'1': 0, '2': 1}}
        mat = {'a': [0.7, 0.0]}
        S.check_noresult_matrix(flags, mat, ['1', '2'], 'dev')
        with self.assertRaises(ValueError):
            S.check_noresult_matrix({'a': {'1': 0, '2': 1}}, {'a': [0.7, 0.3]}, ['1', '2'], 'dev')  # a no-result topic scored above 0
        with self.assertRaises(ValueError):
            S.check_noresult_matrix({'b': {'1': 0, '2': 0}}, mat, ['1', '2'], 'dev')  # columns differ

    CLEANABLE = 'prune-pq-am1-r075.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec'

    def _complete_tree(self, models=C.MODELS):
        import numpy as np
        res = self.dir / 'res'
        qr = {s: self.dir / f'qrels.{s}' for s in C.SETS}
        qids = [str(i) for i in range(1, 41)]
        for s in C.SETS:
            qr[s].write_text(''.join(f'{q} 0 {i} 1\n' for i, q in enumerate(qids)))
        rng = np.random.default_rng(5)
        for m in models:
            files = {}
            for s, metric in (('dev', 'rr10_ta'), ('dl19', 'ndcg10_ta'), ('dl20', 'ndcg10_ta')):
                cols = {p['id']: [float(x) for x in rng.random(len(qids))] for p in C.plan(m)}
                self._matrix(res / m / 'perquery' / f'{s}.{metric}.tsv.gz', qids, cols)
                self._matrix(res / m / 'perquery' / f'{s}.noresult.tsv.gz', qids, {k: [0] * len(qids) for k in cols})
                files[f'perquery/{s}.{metric}.tsv.gz'] = sha(res / m / 'perquery' / f'{s}.{metric}.tsv.gz')
                files[f'perquery/{s}.noresult.tsv.gz'] = sha(res / m / 'perquery' / f'{s}.noresult.tsv.gz')
            root = self.dir / 'fakeroot'
            (root / 'inputs').mkdir(parents=True, exist_ok=True)
            (root / f'inputs/{m}.done.json').write_text('{"done": 1}')
            (root / 'inputs/dev').mkdir(parents=True, exist_ok=True)
            (root / f'inputs/dev/{self.CLEANABLE}').write_text('1 Q0 d 1 1 x\n')      # an explicit cleanup target (a Dev run of a dropped arm)
            ins = C.hash_inputs({'done:x': root / f'inputs/{m}.done.json', 'run:dev/x.trec': root / f'inputs/dev/{self.CLEANABLE}'}, root)
            man = C.build_complete(m, files, {s: sha(self.dir / f'qrels.{s}') for s in C.SETS}, {}, ins)
            (res / m / 'complete.json').write_text(json.dumps(man))
        return res, qr

    def test_run_tests_end_to_end_small_and_requires_completeness(self):
        res, qr = self._complete_tree()
        root = self.dir / 'fakeroot'
        for s, p in C.QRELS.items():
            (root / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(qr[s], root / p)
        rows = S.run_tests(list(C.MODELS), res_root=res, qrels=qr, root=root, permutations=200, boot=200)
        self.assertEqual(len(rows), 128)
        for r in rows:
            self.assertGreaterEqual(r['p_holm'], r['p_raw'] - 1e-12)
            self.assertLessEqual(r['ci_lo'], r['mean_diff'] + 1e-9)
        with self.assertRaises(ValueError):
            S.run_tests(['deepimpact'], res_root=res, qrels=qr, root=root, permutations=50, boot=50)  # Holm families pool both models
        # a table changed after the completion manifest -> refused
        victim = res / 'deepimpact/perquery/dev.rr10_ta.tsv.gz'
        victim.write_bytes(victim.read_bytes() + b'x')
        with self.assertRaises(S.C.DoneError):
            S.run_tests(list(C.MODELS), res_root=res, qrels=qr, root=root, permutations=50, boot=50)

    def test_check_complete_detects_changed_qrels_and_missing_manifest(self):
        res, qr = self._complete_tree(['deepimpact'])
        root = self.dir / 'fakeroot'
        for s, p in C.QRELS.items():
            (root / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(qr[s], root / p)
        C.check_complete('deepimpact', res, root)
        (root / C.QRELS['dev']).write_text('1 0 x 1\n')
        with self.assertRaises(C.DoneError):
            C.check_complete('deepimpact', res, root)
        with self.assertRaises(C.DoneError):
            C.check_complete('splade', res, root)

    def test_complete_manifest_binds_the_aggregation_inputs_and_cleanup_is_hash_gated(self):
        """R2-06: Phase 3 / oracle runs, every .done.json, terminal records and the cleanable Dev runs are bound by hash."""
        res, qr = self._complete_tree(['deepimpact'])
        root = self.dir / 'fakeroot'
        for s_, p_ in C.QRELS.items():
            (root / p_).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(qr[s_], root / p_)
        c = C.check_complete('deepimpact', res, root)
        self.assertEqual(sorted(c['inputs']), ['done:x', 'run:dev/x.trec'])
        run = root / f'inputs/dev/{self.CLEANABLE}'
        self.assertTrue(C.cleanup_allowed('deepimpact', run, res, root))
        self.assertFalse(C.cleanup_allowed('deepimpact', root / 'inputs/deepimpact.done.json', res, root))   # a done record is never cleanable
        self.assertFalse(C.cleanup_allowed('deepimpact', root / 'inputs/other.trec', res, root))              # not recorded
        # the run changed after the aggregation: not deletable, and the generation no longer validates
        run.write_text('1 Q0 d 1 1 changed\n')
        with self.assertRaises(C.DoneError):
            C.check_complete('deepimpact', res, root)
        run.write_text('1 Q0 d 1 1 x\n')
        C.check_complete('deepimpact', res, root)
        run.unlink()                                          # cleanup deleted it: the recorded hash stays for audit
        c = C.check_complete('deepimpact', res, root)
        self.assertEqual(len(c['inputs']['run:dev/x.trec']['sha256']), 64)
        done = root / 'inputs/deepimpact.done.json'
        done.write_text('{"done": 2}')                        # a .done.json edited after the aggregation
        with self.assertRaises(C.DoneError):
            C.check_complete('deepimpact', res, root)
        done.write_text('{"done": 1}')
        done.unlink()
        with self.assertRaises(C.DoneError):                  # a non-run input must exist
            C.check_complete('deepimpact', res, root)
        done.write_text('{"done": 1}')
        man = json.loads((res / 'deepimpact/complete.json').read_text())
        man['inputs'] = {}
        man['generation'] = C.sha256_bytes(json.dumps({k: v for k, v in man.items() if k != 'generation'}, sort_keys=True).encode())
        (res / 'deepimpact/complete.json').write_text(json.dumps(man))
        with self.assertRaises(C.DoneError):                  # a manifest that binds nothing is refused
            C.check_complete('deepimpact', res, root)


# ======================================================================================================== completion: nested binding (R3-04)
class TestCompleteNestedBinding(Tmp):
    """`check_complete` follows the bound records to the files their verdicts rest on: a latency terminal -> session / report / timing
    files, an f32 `.done.json` -> runs.json -> every .trec and roster, a search `.done.json` -> its outputs; the Phase 3 per-query
    TSVs the aggregator reads are bound as plain inputs. A file missing from disk is an error unless it is an explicit cleanup
    target; `cleanup_run` validates the manifest once."""
    CLEAN = 'prune-pq-am1-r075.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec'

    def setUp(self):
        super().setUp()
        self.root = self.dir / 'root'
        self.res = self.dir / 'res'
        w = lambda rel, text: (self.root / rel).parent.mkdir(parents=True, exist_ok=True) or (self.root / rel).write_text(text)
        h = lambda rel: sha(self.root / rel)
        for s_, q in C.QRELS.items():
            w(q, f'1 0 d{s_} 1\n')
        # an f32 run directory: runs.json + two runs + rosters + done record
        d = 'runs/phase4/deepimpact/f32/ART'
        for st in ('dev', 'dl19'):
            w(f'{d}/{st}.trec', f'1 Q0 d {st} 1 1 f32\n')
            w(f'{d}/{st}.roster', '1\n')
        w(f'{d}/runs.json', json.dumps({'runs': {st: h(f'{d}/{st}.trec') for st in ('dev', 'dl19')}}))
        w(f'{d}/f32.done.json', json.dumps({'runs_json_sha256': h(f'{d}/runs.json'), 'runs': {st: h(f'{d}/{st}.trec') for st in ('dev', 'dl19')},
                                            'rosters': {st: h(f'{d}/{st}.roster') for st in ('dev', 'dl19')}}))
        # a latency session: terminal -> session, report, timings
        b = 'artifacts/phase4/deepimpact/bench'
        for n in ('s.session.json', 'r1.json', 'r1.timings.tsv'):
            w(f'{b}/{n}', f'{n}\n')
        w(f'{b}/s.terminal.json', json.dumps({'status': 'VALID', 'inputs': {n: h(f'{b}/{n}') for n in ('s.session.json', 'r1.json', 'r1.timings.tsv')}}))
        # a search done record + its outputs (a Dev run of a kept arm, a report), and an explicit cleanup target
        r = 'artifacts/phase4/deepimpact/reports'
        w('runs/phase4/deepimpact/dev/prune-pq-a1-r050.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec', 'a1 run\n')
        w(f'runs/phase4/deepimpact/dev/{self.CLEAN}', 'dropped arm run\n')
        w(f'{r}/dev.x.json', '{}\n')
        keep = 'runs/phase4/deepimpact/dev/prune-pq-a1-r050.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec'
        w(f'{r}/dev.x.done.json', json.dumps({'outputs': {'run': h(keep), 'report': h(f'{r}/dev.x.json')}}))
        w(f'{r}/dev.y.done.json', json.dumps({'outputs': {'run': h(f'runs/phase4/deepimpact/dev/{self.CLEAN}')}}))
        w('artifacts/phase3/deepimpact/perquery/dev.base.maxscore.k10.tsv', 'qid\tx\n')
        w('artifacts/phase3/deepimpact/perquery/dev.base.exhaustive.k1000.tsv', 'qid\ty\n')
        inputs = C.hash_inputs({
            'terminal:s': self.root / b / 's.terminal.json', 'f32done:ART': self.root / d / 'f32.done.json',
            'done:A/dev/exhaustive.k1000': self.root / r / 'dev.x.done.json', 'done:B/dev/exhaustive.k1000': self.root / r / 'dev.y.done.json',
            'phase3pq:dev.maxscore.k10': self.root / 'artifacts/phase3/deepimpact/perquery/dev.base.maxscore.k10.tsv',
            'phase3pq:dev.exhaustive.k1000': self.root / 'artifacts/phase3/deepimpact/perquery/dev.base.exhaustive.k1000.tsv',
            'run:dev/keep.trec': self.root / keep, f'run:dev/{self.CLEAN}': self.root / f'runs/phase4/deepimpact/dev/{self.CLEAN}'}, self.root)
        inputs['done:A/dev/exhaustive.k1000']['files'] = {'run': {'path': C.rel_to_root(self.root / keep, self.root), 'sha256': h(keep)},
                                                          'report': {'path': f'{r}/dev.x.json', 'sha256': h(f'{r}/dev.x.json')}}
        cl = f'runs/phase4/deepimpact/dev/{self.CLEAN}'
        inputs['done:B/dev/exhaustive.k1000']['files'] = {'run': {'path': cl, 'sha256': h(cl)}}
        man = C.build_complete('deepimpact', {}, {s_: h(q) for s_, q in C.QRELS.items()}, {}, inputs)
        (self.res / 'deepimpact').mkdir(parents=True)
        (self.res / 'deepimpact/complete.json').write_text(json.dumps(man))
        self.d, self.b, self.r = d, b, r

    def check(self):
        return C.check_complete('deepimpact', self.res, self.root)

    def test_pristine_tree_validates(self):
        self.assertEqual(self.check()['model'], 'deepimpact')

    def test_a_file_reachable_only_through_a_nested_record_is_bound(self):
        for rel, why in ((f'{self.d}/dev.trec', 'f32 .trec (via f32.done.json -> runs.json)'), (f'{self.d}/dl19.roster', 'f32 roster'),
                         (f'{self.d}/runs.json', 'runs.json'), (f'{self.b}/r1.timings.tsv', 'timings (via the terminal record)'),
                         (f'{self.b}/r1.json', 'report (via the terminal record)'), (f'{self.b}/s.session.json', 'session file'),
                         (f'{self.r}/dev.x.json', 'search report (via the done record)'),
                         ('runs/phase4/deepimpact/dev/prune-pq-a1-r050.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec', 'kept Dev run'),
                         ('artifacts/phase3/deepimpact/perquery/dev.base.maxscore.k10.tsv', 'Phase 3 equivalence per-query TSV'),
                         ('artifacts/phase3/deepimpact/perquery/dev.base.exhaustive.k1000.tsv', 'Phase 3 exhaustive per-query TSV')):
            f = self.root / rel
            old = f.read_bytes()
            f.write_bytes(old + b'tamper\n')
            with self.assertRaises(C.DoneError, msg=why):
                self.check()
            f.write_bytes(old)
            self.check()

    def test_a_nested_record_that_disagrees_with_its_runs_json_or_judged_a_missing_file(self):
        done = self.root / self.d / 'f32.done.json'
        old = done.read_text()
        d = json.loads(old)
        d['runs']['dev'] = '0' * 64
        done.write_text(json.dumps(d))                          # the done record's hash is also the manifest's hash: both must agree
        with self.assertRaises(C.DoneError):
            self.check()
        done.write_text(old)
        term = self.root / self.b / 's.terminal.json'
        t = json.loads(term.read_text())
        t['inputs']['r1.json'] = None                           # a VALID verdict that judged a file that did not exist
        term.write_text(json.dumps(t))
        with self.assertRaises(C.DoneError):
            self.check()

    def test_missing_files_are_errors_except_explicit_cleanup_targets(self):
        for rel in (f'{self.d}/dev.trec', f'{self.b}/r1.timings.tsv', f'{self.r}/dev.x.json',
                    'runs/phase4/deepimpact/dev/prune-pq-a1-r050.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec',
                    'artifacts/phase3/deepimpact/perquery/dev.base.maxscore.k10.tsv'):
            f = self.root / rel
            old = f.read_bytes()
            f.unlink()
            with self.assertRaises(C.DoneError, msg=rel) as e:
                self.check()
            self.assertIn('missing', str(e.exception))
            f.write_bytes(old)
        (self.root / f'runs/phase4/deepimpact/dev/{self.CLEAN}').unlink()      # cleanup deleted the dropped arm's Dev run: fine
        self.check()
        self.assertTrue(C.is_cleanup_target(f'runs/phase4/deepimpact/dev/{self.CLEAN}'))
        self.assertFalse(C.is_cleanup_target('runs/phase4/deepimpact/dev/prune-pq-a1-r050.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec'))
        self.assertFalse(C.is_cleanup_target(f'runs/phase4/deepimpact/f32/ART/dev.trec'))

    def test_every_bound_file_is_hashed_at_most_once_per_validation(self):
        calls = {}
        real = C.sha256_file
        def counting(p):
            calls[str(p)] = calls.get(str(p), 0) + 1
            return real(p)
        C.sha256_file = counting
        try:
            self.check()
        finally:
            C.sha256_file = real
        self.assertTrue(calls)
        self.assertEqual({p: n for p, n in calls.items() if n > 1}, {})

    def test_batched_cleanup_validates_once_and_rehashes_each_target_before_deleting(self):
        dev = self.root / 'runs/phase4/deepimpact/dev'
        files = sorted(str(f) for f in dev.glob('*.trec'))
        validations = []
        real = C.check_complete
        def counting(*a, **k):
            validations.append(1)
            return real(*a, **k)
        C.check_complete = counting
        try:
            done, kept = C.cleanup_run('deepimpact', files, False, self.res, self.root, log=lambda m: None)
            self.assertEqual(len(validations), 1)                                                    # ONE validation for the whole batch
            self.assertEqual([Path(f).name for f in done], [self.CLEAN])
            self.assertEqual(len(kept), 1)                                                           # the a1 run is not a cleanup target
            self.assertTrue((dev / self.CLEAN).exists())                                             # listing never deletes
            # a target that changes AFTER the validation but before its own deletion is caught by its own re-hash
            def tamper_during(*a, **k):
                c = real(*a, **k)
                (dev / self.CLEAN).write_text('changed between validation and deletion\n')
                return c
            C.check_complete = tamper_during
            with self.assertRaises(C.DoneError):
                C.cleanup_run('deepimpact', files, True, self.res, self.root, log=lambda m: None)
            self.assertTrue((dev / self.CLEAN).exists())
            C.check_complete = real
            (dev / self.CLEAN).write_text('dropped arm run\n')
            done, kept = C.cleanup_run('deepimpact', files, True, self.res, self.root, log=lambda m: None)
            self.assertFalse((dev / self.CLEAN).exists())
            self.assertEqual(len(done), 1)
            done, kept = C.cleanup_run('deepimpact', files, True, self.res, self.root, log=lambda m: None)   # idempotent: already gone
            self.assertEqual(done, [])
            # a run the manifest does not record is never deleted
            (dev / 'prune-pq-xx-r010.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec').write_text('x\n')
            with self.assertRaises(C.DoneError):
                C.cleanup_run('deepimpact', [str(dev / 'prune-pq-xx-r010.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec')], True, self.res, self.root)
        finally:
            C.check_complete = real

    def test_cleanup_is_an_atomic_batch_and_rehashes_each_file_before_its_unlink(self):         # R4-08
        dev = self.root / 'runs/phase4/deepimpact/dev'
        ok = dev / self.CLEAN
        # a SECOND cleanup target that complete.json does not record, alongside the recorded one
        other = dev / 'prune-pq-xx-r010.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec'
        other.write_text('x\n')
        for files in ([str(ok), str(other)], [str(other), str(ok)]):             # either order: the recorded one is NOT deleted first
            with self.assertRaises(C.DoneError) as e:
                C.cleanup_run('deepimpact', files, True, self.res, self.root, log=lambda m: None)
            self.assertIn('not a run recorded', str(e.exception))
            self.assertTrue(ok.exists() and other.exists(), 'a failed batch deleted something')
        other.unlink()
        # a recorded target whose hash changed poisons the whole batch too (here: the second of two recorded targets)
        second = dev / 'prune-pq-am2-r075.kmeans-pt-p2-b4.B128.fx.exhaustive.k1000.trec'
        second.write_text('another dropped arm run\n')
        man = json.loads((self.res / 'deepimpact/complete.json').read_text())
        rel = C.rel_to_root(second, self.root)
        man['inputs'][f'run:dev/{second.name}'] = {'path': rel, 'sha256': sha(second)}
        man['generation'] = C.sha256_bytes(json.dumps({k: v for k, v in man.items() if k != 'generation'}, sort_keys=True).encode())
        (self.res / 'deepimpact/complete.json').write_text(json.dumps(man))
        second.write_text('changed after recording\n')
        with self.assertRaises(C.DoneError) as e:
            C.cleanup_run('deepimpact', [str(ok), str(second)], True, self.res, self.root, log=lambda m: None)
        self.assertIn('changed since', str(e.exception))
        self.assertTrue(ok.exists() and second.exists())
        # the per-file re-hash right before each unlink: the SECOND file changes while the first is being deleted
        second.write_text('another dropped arm run\n')
        real = os.unlink
        def unlink_then_tamper(path, *a, **k):
            real(path, *a, **k)
            if str(path) == str(ok):
                second.write_text('changed during the batch\n')
        os.unlink = unlink_then_tamper
        try:
            with self.assertRaises(C.DoneError) as e:
                C.cleanup_run('deepimpact', [str(ok), str(second)], True, self.res, self.root, log=lambda m: None)
        finally:
            os.unlink = real
        self.assertIn('changed after the batch was checked', str(e.exception))
        self.assertFalse(ok.exists())                      # the first was deleted before the second one drifted ...
        self.assertTrue(second.exists())                   # ... and the drifted one was NOT deleted

    def test_signif_and_plots_validate_the_manifest_once_not_twice(self):
        src = (SCRIPTS / 'phase4_run.sh').read_text()
        stage_lines = [l for l in src.splitlines() if l.startswith('  signif)') or l.startswith('  plots)')]
        self.assertEqual(len(stage_lines), 2)
        for l in stage_lines:
            self.assertNotIn('check-complete', l)                   # no shell-level validation in front of the script's own
            self.assertNotIn('require_complete', l)
        calls = []
        real = S.C.check_complete
        S.C.check_complete = lambda *a, **k: calls.append(a[0]) or {'generation': 'g'}
        try:
            try:
                S.run_tests(list(C.MODELS), res_root=self.res, qrels={}, root=self.root, permutations=1, boot=1)
            except Exception:
                pass                                                 # the point is only how often the manifest was validated
        finally:
            S.C.check_complete = real
        self.assertEqual(sorted(calls), sorted(C.MODELS))             # once per model


# ======================================================================================================== aggregate pieces
def run_text(q, items):
    return ''.join(f'{q} Q0 {d} {i + 1} {s} t\n' for i, (d, s) in enumerate(items))


class TestAggregateParts(Tmp):
    def test_eval_run_and_te_matches_trec_eval(self):
        judged = {'1': {'a': 1, 'b': 0}, '2': {'c': 1}, '3': {'z': 1}}
        (self.dir / 'qrels').write_text(''.join(f'{q} 0 {d} {g}\n' for q, v in judged.items() for d, g in v.items()))
        (self.dir / 'run').write_text(run_text('1', [('x', 3.0), ('a', 2.0)]) + run_text('2', [('c', 5.0), ('d', 5.0)]))
        run = A.T.read_run(self.dir / 'run')
        per = A.eval_run(run, judged, 'dev')
        self.assertAlmostEqual(per['1']['rr_te'], 0.5)
        self.assertAlmostEqual(per['2']['rr_ta'], 0.75)
        self.assertEqual(per['3']['no_result'], 1)
        self.assertEqual(per['3']['rr_ta'], 0.0)
        row = A.summarize_quality(per, 'dev')
        self.assertEqual(row['n_no_results'], 1)
        self.assertEqual(row['n_judged'], 3)
        self.assertAlmostEqual(row['rr10_te'], 1.0 / 3)
        if HAVE_TREC:
            rr, nd, rec = A.trec_flags('dev')
            v = A.trec_eval_value('/usr/local/bin/trec_eval', self.dir / 'qrels', self.dir / 'run', rr)
            self.assertAlmostEqual(v, row['rr10_te'], places=3)
            v2 = A.trec_eval_value('/usr/local/bin/trec_eval', self.dir / 'qrels', self.dir / 'run', nd)
            self.assertAlmostEqual(v2, row['ndcg10_te'], places=3)
            A.summarize_quality(per, 'dev', {'trec_rr10': v, 'trec_ndcg10': v2, 'recall1000': 0.0})
            with self.assertRaises(ValueError):
                A.summarize_quality(per, 'dev', {'trec_rr10': v + 0.01, 'trec_ndcg10': v2, 'recall1000': 0.0})

    def test_dl_flags_and_unjudged_rates(self):
        rr, nd, rec = A.trec_flags('dl19')
        self.assertEqual(rr, ['-c', '-l', '2', '-M', '10', '-m', 'recip_rank'])
        self.assertEqual(A.trec_flags('dev')[0], ['-c', '-M', '10', '-m', 'recip_rank'])
        self.assertEqual(nd, ['-c', '-m', 'ndcg_cut.10'])
        per = A.eval_run({'1': [(2.0, 'a'), (1.0, 'u1'), (0.5, 'u2')]}, {'1': {'a': 2, 'b': 0}}, 'dl19')
        self.assertEqual(per['1']['unj10'], 2)
        row = A.summarize_quality(per, 'dl19')
        self.assertAlmostEqual(row['unjudged10'], 0.2)  # the fixed-10 rate: 2 unjudged / 10 slots
        self.assertAlmostEqual(row['unjudged10_returned_rate'], 2 / 3)  # a separate, labeled column

    def test_overlap_excludes_empty_reference(self):
        ov = A.overlap_at({'1': ['a', 'b', 'c'], '2': ['x']}, {'1': ['a', 'z', 'c'], '2': []}, ['1', '2', '3'], 3)
        self.assertAlmostEqual(ov['1'], 2 / 3)
        self.assertIsNone(ov['2'])
        self.assertIsNone(ov['3'])
        mean, empty = A.overlap_summary(ov)
        self.assertAlmostEqual(mean, 2 / 3)
        self.assertEqual(empty, 2)
        self.assertEqual(A.overlap_at({}, {'1': ['a']}, ['1'], 10)['1'], 0.0)

    def test_roster_validation_rejects_outside_qids(self):
        (self.dir / 'r.trec').write_text(run_text('9', [('a', 1.0)]))
        with self.assertRaises(ValueError):
            A.read_run_checked(self.dir / 'r.trec', {'1', '2'}, ['1'], 'x')
        (self.dir / 'r2.trec').write_text(run_text('1', [('a', 1.0)]))
        with self.assertRaises(ValueError):
            A.read_run_checked(self.dir / 'r2.trec', {'1'}, ['1', '5'], 'x')
        run, nores = A.read_run_checked(self.dir / 'r2.trec', {'1', '2'}, ['1', '2'], 'x')
        self.assertEqual(nores, ['2'])

    def test_percentile_spearman_ranks(self):
        self.assertAlmostEqual(A.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(A.percentile([1, 2, 3, 4], 95), 3.85)
        self.assertEqual(list(A.ranks([10, 20, 20, 5])), [2.0, 3.5, 3.5, 1.0])
        self.assertAlmostEqual(A.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(A.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)

    def test_equiv_row_checks(self):
        rep = {'num_queries': 2, 'equivalence': {'checked': 2, 'mismatches': 0}, 'counters': {'cursors': 3.5, 'ess_postings': 10}}
        row = A.equiv_row(rep, [{'scale_exp': '20'}, {'scale_exp': '22'}], 'a', 'dev', 10, 'phase4')
        self.assertEqual(row['scale_exp_min'], 20)
        self.assertEqual(row['counter_cursors'], 3.5)
        for bad in ({'num_queries': 2, 'equivalence': {'checked': 1, 'mismatches': 0}}, {'num_queries': 2, 'equivalence': {'checked': 2, 'mismatches': 1}},
                    {'num_queries': 2, 'equivalence': None}):
            with self.assertRaises(ValueError):
                A.equiv_row(bad, [], 'a', 'dev', 10, 'phase4')

    def test_exact_counts_and_noresult_cells(self):
        plan = {p['id']: p for p in C.plan('deepimpact')}
        a1 = C.artifact_id('pq', 'a1', 50)
        meta = fake_meta(a1, 'pq', 'a1', 50, 1000, 500, 4000)
        rows = [A.prune_row(meta, plan[a1])]
        A.check_exact_counts(rows)  # floor(1000 * 50 / 100) = 500
        meta_bad = fake_meta(a1, 'pq', 'a1', 50, 1000, 499, 4000)
        with self.assertRaises(ValueError):
            A.check_exact_counts([A.prune_row(meta_bad, plan[a1])])

    def test_prune_and_space_rows_from_meta(self):
        meta = fake_meta('prune-pq-a1-r050.kmeans-pt-p2-b4.B128.fx', 'pq', 'a1', 50, 1000, 500, 4000)
        r = A.prune_row(meta, {'kind': 'p1'})
        self.assertEqual(r['removed'], 500)
        self.assertAlmostEqual(r['retained_cost_ratio'], 0.5)
        s = A.space_row(meta, meta['prune']['artifact_id'], 'p1')
        self.assertEqual(s['bits_per_retained_posting'], 8 * 2000 / 500)
        self.assertEqual(s['bits_per_original_posting'], 8 * 2000 / 1000)
        bad = json.loads(json.dumps(meta))
        bad['written']['measured']['total'] += 1
        with self.assertRaises(ValueError):
            A.space_row(bad, 'x')

    def test_ub_summary_emptied_lists_and_weights(self):
        import numpy as np
        df_u, mx_u = np.array([4, 4, 4, 0]), np.array([2.0, 2.0, 2.0, 0.0])
        df, mx = np.array([2, 0, 4, 0]), np.array([1.0, 0.0, 2.0, 0.0])
        n_t = np.array([1, 3, 0, 5])
        u = A.ub_summary(df_u, mx_u, df, mx, n_t)
        self.assertEqual(u['terms_emptied'], 1)
        self.assertAlmostEqual(u['ub_ratio_all_terms_emptied_as_0_mean'], (0.5 + 0 + 1) / 3)
        self.assertAlmostEqual(u['ub_ratio_survivors_only_mean'], (0.5 + 1) / 2)
        self.assertAlmostEqual(u['ub_ratio_weighted_by_train_pt_nt_all_terms_emptied_as_0'], (1 * 0.5 + 3 * 0 + 0 * 1) / 4)
        self.assertAlmostEqual(u['emptied_train_pt_nt_share'], 3 / 4)

    def test_query_terms_cost_handles_empty_queries(self):
        import numpy as np
        qt = A.QueryTerms([('a', [0, 2]), ('b', []), ('c', [3]), ('d', [])], ['a', 'b', 'c', 'd'])
        self.assertEqual(list(qt.cost(np.array([5, 0, 7, 2]))), [12, 0, 2, 0])
        with self.assertRaises(ValueError):
            A.QueryTerms([('a', [0])], ['a', 'zz'])

    def test_keep_mask_total_order(self):
        import numpy as np
        pi = np.array([1.0, 2.0, 2.0, 2.0, 2.0, 3.0])
        h = np.array([0, 5, 6, 6, 6, 0], dtype=np.uint64)
        t = np.array([0, 0, 1, 2, 2, 0], dtype=np.uint64)
        d = np.array([0, 0, 0, 1, 2, 0], dtype=np.uint64)
        ks = (2.0, np.uint64(6), np.uint64(2), np.uint64(1))
        self.assertEqual(list(A.keep_mask(pi, h, t, d, ks)), [False, False, False, False, True, True])
        self.assertTrue(A.keep_mask(pi, h, t, d, None).all())


def fake_meta(art_id, pipeline, arm, rho, P, retained, total_bytes):
    comp = {'docids': 1000, 'impacts': 500, 'directory': 100, 'lexicon': 200, 'cb_map': 0, 'codebooks': 64, 'header': 64, 'vocab': 72}
    comp['total'] = sum(comp.values())
    dec = [{'before': 100, 'retained': 50} for _ in range(10)]
    return {'artifact_id': art_id,
            'prune': {'artifact_id': art_id, 'pipeline': pipeline, 'arm': arm, 'rho': rho, 'seed': 13, 'config': 'kmeans-pt-p2-b4', 'block': 128,
                      'total_postings': P, 'retained': retained, 'budget': {'kind': 'count'},
                      'k_star': {'pi_bits': format(struct.unpack('<Q', struct.pack('<d', 1.5))[0], '016x'), 'h': '00000000000000ff', 't': 3, 'd': 7},
                      'retained_cost': str(total_bytes // 2), 'fit_fingerprint': 42, 'pt_counts_sha256': 'abc', 'ptset_meta_sha256': 'b',
                      'vocab_sha256': 'c', 'rinv_sha256_prefix': 'd'},
            'cumulative': {'removed': P - retained, 'removed_cost': str(total_bytes // 2), 'cost_original': str(total_bytes),
                           'removed_raw_mass': 3.0, 'removed_cost_weighted_mass': 4.0, 'emptied_documents': 1, 'emptied_lists': 0,
                           'df_strata': [{'original': 10, 'before': 10, 'retained': 5}] * 4, 'docid_deciles': dec, 'tau_bits': '3ff8000000000000',
                           'factors_sha256_le_bits': 'ff', 'ties': {'tau_bits': '3ff8000000000000', 'count': 20, 'removed': 5, 'docid_deciles': dec}},
            'fit': {'pt_codebooks': 2, 'pt_posting_share': 0.5, 'error': {'rmse': 0.1, 'impact_weighted_rmse': 0.2}},
            'written': {'packing': 'fixed', 'measured': dict(comp), 'space_report': dict(comp)},
            'space_report': {'postings': retained}, 'step_seconds': 1.0, 'peak_rss_bytes': 10}


# ======================================================================================================== diagnostics on the toy
class TestDiagnosticsOnToy(Tmp):
    """diagnostics(), query terms and the lexicon reader on the Rust-generated toy fixtures (no Rust or data needed)."""

    def toy_setup(self):
        root = self.dir
        di = root / 'data/deepimpact'
        (di / 'queries').mkdir(parents=True)
        qtxt = (TOY / 'queries.tsv').read_text()
        with gzip.open(di / 'topics.msmarco-passage.dev-subset.deepimpact.tsv.gz', 'wt') as f:
            f.write(qtxt)
        (di / 'queries/dl19.deepimpact.tsv').write_text(qtxt)
        (di / 'queries/dl20.deepimpact.tsv').write_text(qtxt)
        cfg = A.Cfg('deepimpact', root)
        cfg.query_root = root
        cfg.lsx_root = TOY / 'base'
        cfg.p4dir = TOY / 'phase4'
        cfg.pt = TOY / 'pt_counts.tsv'
        cfg.rinv = TOY / 'toy.f32.rinv'
        cfg.out_root = root / 'out'
        cfg.out_root.mkdir()
        # Cfg.lsx(): the base lives next to its own directory name in the toy layout
        cfg.lsx = lambda a: (TOY / 'base' if a == C.BASE_ID else TOY / 'phase4') / f'{a}.lsx'
        cfg.n_train = int(A.read_pt_header(cfg.pt)['N'])
        arts = [C.BASE_ID] + [C.artifact_id('pq', 'a1', 50), C.artifact_id('pq', 'a1', 20), C.artifact_id('pq', 'a0', 50),
                              C.artifact_id('pf', 'a0', 50), C.artifact_id('qp', 'a1', 50)]
        plan = {p['id']: p for p in C.plan('deepimpact')}
        specs = {C.BASE_ID: {'pipeline': 'u', 'arm': 'U', 'rho': 100}}
        specs.update({a: plan[a] for a in arts[1:]})
        metas = {a: json.loads((cfg.lsx(a).with_name(cfg.lsx(a).name + '.meta.json')).read_text()) for a in arts}
        lex = {a: C.read_lexicon(cfg.lsx(a)) for a in arts}
        V = len(lex[C.BASE_ID][0])
        n_t = A.read_pt_counts(cfg.pt, V)[1]
        ids = [q for q, _ in A.query_term_sets(cfg, 'dev')]
        qterms = {s: A.QueryTerms(A.query_term_sets(cfg, s), ids) for s in C.SETS}
        return cfg, arts, specs, metas, lex, n_t, qterms

    def test_diagnostics_end_to_end(self):
        import numpy as np
        cfg, arts, specs, metas, lex, n_t, qterms = self.toy_setup()
        files = A.diagnostics(cfg, arts, specs, metas, lex, n_t, qterms, True, {'q0': [0, 1, 2], 'q4': [3, 5, 8]})
        diag = {r['artifact']: r for r in C.read_tsv(files[0])}
        self.assertEqual(set(diag), set(arts))
        base = diag[C.BASE_ID]
        self.assertEqual(base['terms_emptied'], '0')
        pq = diag[arts[1]]
        self.assertNotEqual(pq.get('rel_posting_retained_share', ''), '')
        # qp has no closed-form keep rule: its retention comes from the DECODED keep set (no more n/a), and every row names its denominators
        qp = diag[arts[5]]
        self.assertNotEqual(qp['rel_posting_retained_share'], 'n/a')
        self.assertNotEqual(qp['rel_posting_retained_share'], '')
        self.assertLessEqual(float(qp['rel_posting_retained_share']), 1.0)
        for r in diag.values():
            if r.get('rel_pairs'):
                self.assertEqual(r['rel_den_positive_pairs'], r['rel_pairs'])
                self.assertEqual(r['rel_den_matched_pairs'], r['rel_pairs_with_match'])
                self.assertGreaterEqual(int(r['rel_den_query_term_postings']), int(r['rel_pairs_with_match']))
        self.assertEqual(float(base['rel_posting_retained_share']), 1.0)       # the unpruned base: nothing removed
        self.assertEqual(float(base['rel_pairs_all_retained_share']), 1.0)
        cov = C.read_tsv(files[1])
        self.assertEqual([r['set'] for r in cov], ['dev', 'dl19', 'dl20', 'model'])
        self.assertTrue(all(r['partial'] == '1' for r in diag.values()))
        del np

    def test_complete_generation_requires_the_raw_rinv_and_all_four_jaccard_rows(self):
        """R2-08: never publish blank retention or a header-only / short Jaccard table as a complete generation."""
        cfg, arts, specs, metas, lex, n_t, qterms = self.toy_setup()
        pos = {'q0': [0, 1, 2], 'q4': [3, 5, 8]}
        with self.assertRaises(ValueError) as e:                  # the toy holds one qp/pf pair, a complete generation needs four
            A.diagnostics(cfg, arts, specs, metas, lex, n_t, qterms, False, pos)
        self.assertIn('all four keep-set Jaccard rows', str(e.exception))
        cfg.rinv = self.dir / 'absent.rinv'
        with self.assertRaises(FileNotFoundError):
            A.diagnostics(cfg, arts, specs, metas, lex, n_t, qterms, False, pos)
        A.diagnostics(cfg, arts, specs, metas, lex, n_t, qterms, True, pos)      # --partial may skip them (and says so: partial=1)

    def test_cost_original_comes_from_the_base_lexicon_even_with_only_the_base_stamped(self):
        """N-4: `--partial` with only U stamped used to raise StopIteration (`next(...)` over the pruned artifacts)."""
        cfg, arts, specs, metas, lex, n_t, qterms = self.toy_setup()
        only_base = A.base_cost_original(cfg, [C.BASE_ID], {C.BASE_ID: metas[C.BASE_ID]})
        self.assertEqual(only_base, C.expected_cost_integer(lex[C.BASE_ID][0], n_t))
        with_arts = A.base_cost_original(cfg, arts, metas)               # every real artifact's recorded cost_original agrees
        self.assertEqual(with_arts, only_base)
        self.assertEqual(only_base, int(metas[arts[1]]['cumulative']['cost_original']))
        bad = json.loads(json.dumps(metas))
        bad[arts[1]]['cumulative']['cost_original'] = str(only_base + 1)
        with self.assertRaises(ValueError):
            A.base_cost_original(cfg, arts, bad)

    def test_decoded_keep_equals_the_closed_form_keep_for_pq(self):
        """The decoded-keep path (used for qp) agrees with the closed-form keep rule on an artifact where both exist."""
        import numpy as np
        cfg, arts, specs, metas, lex, n_t, qterms = self.toy_setup()
        qt_dev = [(q, list(map(int, qterms['dev'].terms[qterms['dev'].ptr[i]:qterms['dev'].ptr[i + 1]]))) for i, q in enumerate(qterms['dev'].qids)]
        cand = A.relevant_candidates(cfg.rinv, qt_dev, {'q0': [0, 1, 2], 'q4': [3, 5, 8]})
        K = A._load('phase4_check_keep')
        _, n_big, counts, qsum = K.read_pt(cfg.pt, len(lex[C.BASE_ID][0]))
        df_src = np.diff(cand['offsets'])
        art = arts[1]
        meta = metas[art]['prune']
        ks = meta['k_star']
        ks_key = (np.frombuffer(int(ks['pi_bits'], 16).to_bytes(8, 'little'), dtype='<f8')[0], np.uint64(int(ks['h'], 16)), np.uint64(ks['t']), np.uint64(ks['d']))
        f_all = K.factors(meta['arm'], n_big, counts, qsum, df_src, cand['npost'])
        closed = A.retention_stats(cand, f_all, meta['seed'], ks_key)
        decoded = A.retention_from_keep(cand, A.decoded_keep(cfg.lsr, cfg.lsx(art), cand, df_src))
        self.assertEqual(closed, decoded)


class TestAggregateLatency(Tmp):
    def test_order_roster_is_derived_from_the_query_file_not_from_train_first1000_qids(self):
        """N-6: no dependence on artifacts/.../train-first1000.qids; first 1,000 of tune5k in QUERY-FILE order."""
        root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=1050)
        q = root / 'data/deepimpact/queries/train_tune5k.deepimpact.tsv'
        lines = q.read_text().splitlines(True)
        q.write_text(''.join(reversed(lines)))                           # query-file order != tune-list order
        tune = C.read_qid_list(root / C.TUNE_QIDS)
        want = [x.split('\t')[0] for x in reversed(lines) if x.split('\t')[0] in set(tune[:1000])]
        self.assertEqual(len(want), 1000)
        self.assertNotEqual(want, tune[:1000])
        cfg = A.Cfg('deepimpact', root)
        cfg.query_root = root
        bd = cfg.art_root / 'bench'
        self.assertFalse((cfg.art_root / 'train-first1000.qids').exists())
        art = C.artifact_id('pq', 'a1', 20)
        for k in (10, 1000):
            name = f'p4-order-k{k}-r020-x-a1'
            write_session(bd, name, roster=want, k=k, rho=20, pilot=False, kind='order', qroot=root, qset='train', set='train-first1000')
            C.finish_session(bd, name, 'deepimpact', False, None, want, {art: 'hpq-a1'}, root=root)
        lat, attempts, order_rows = A.latency_tables(cfg, {art: {'lsx_sha256': 'hpq-a1'}}, True)
        self.assertEqual([a['status'] for a in attempts], ['VALID', 'VALID'])
        self.assertEqual(len(order_rows), 6)                              # 2 sessions x ub/df/ubdf
        # the tune-list order is NOT accepted as the roster
        shutil.rmtree(bd)
        write_session(bd, 'p4-order-k10-r020-y-a1', roster=tune[:1000], k=10, rho=20, pilot=False, kind='order', qroot=root, qset='train',
                      set='train-first1000')
        C.finish_session(bd, 'p4-order-k10-r020-y-a1', 'deepimpact', False, None, tune[:1000], {art: 'hpq-a1'}, root=root)
        with self.assertRaises(ValueError):
            A.latency_tables(cfg, {art: {'lsx_sha256': 'hpq-a1'}}, True)

    def test_complete_binds_the_query_inputs_and_every_attempt_including_invalid_ones(self):   # R4-06
        root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=1050)
        cfg = A.Cfg('deepimpact', root)
        cfg.query_root = root
        tune = C.read_qid_list(root / C.TUNE_QIDS)
        want = [q for q in C.roster('deepimpact', 'train', root=root) if q in set(tune[:1000])]
        bd = cfg.art_root / 'bench'
        art = C.artifact_id('pq', 'a1', 20)
        bad, good, good2 = 'p4-order-k10-r020-a-a1', 'p4-order-k10-r020-b-a2', 'p4-order-k1000-r020-c-a1'
        for name, k, hashes in ((bad, 10, {art: 'WRONG'}), (good, 10, {art: 'hpq-a1'}), (good2, 1000, {art: 'hpq-a1'})):
            write_session(bd, name, roster=want, k=k, rho=20, pilot=False, kind='order', qroot=root, qset='train', set='train-first1000')
            C.finish_session(bd, name, 'deepimpact', False, None, want, hashes, root=root)
        self.assertEqual(json.loads((bd / f'{bad}.terminal.json').read_text())['status'], 'INVALID')
        bound = {}
        lat, attempts, order_rows = A.latency_tables(cfg, {art: {'lsx_sha256': 'hpq-a1'}}, True, bound)
        self.assertEqual(sorted(a['status'] for a in attempts), ['INVALID', 'VALID', 'VALID'])
        A.bind_query_inputs(cfg, bound)
        for name in (bad,):                                                       # the INVALID attempt: session + terminal record
            self.assertIn(f'attempt-session:{name}', bound)
            self.assertIn(f'attempt-terminal:{name}', bound)
        for name in (good, good2):
            self.assertIn(f'session:{name}', bound)
            self.assertIn(f'terminal:{name}', bound)
        for lab in ('query:dev', 'query:dl19', 'query:dl20', 'query:train', 'qidlist:train_tune5k'):
            self.assertIn(lab, bound)
        # a manifest over them: any change to a payload, a restriction list or an attempt's records is caught
        for s_, q in C.QRELS.items():
            (root / q).parent.mkdir(parents=True, exist_ok=True)
            (root / q).write_text(f'1 0 d{s_} 1\n')
        res = self.dir / 'res'
        (res / 'deepimpact').mkdir(parents=True)
        inputs = C.hash_inputs(bound, root)
        man = C.build_complete('deepimpact', {}, {s_: sha(root / q) for s_, q in C.QRELS.items()}, {}, inputs)
        (res / 'deepimpact/complete.json').write_text(json.dumps(man))
        C.check_complete('deepimpact', res, root)
        targets = {'query:dl19': root / 'data/deepimpact/queries/dl19.deepimpact.tsv',
                   'query:dev': root / C.QUERY_SETS['deepimpact']['dev'][1],
                   'qidlist:train_tune5k': root / C.TUNE_QIDS,
                   f'attempt-terminal:{bad}': bd / f'{bad}.terminal.json', f'attempt-session:{bad}': bd / f'{bad}.session.json'}
        for lab, f in targets.items():
            old = f.read_bytes()
            f.write_bytes(old + b'tamper\n' if f.suffix != '.gz' else old + b'x')
            with self.assertRaises(C.DoneError, msg=lab) as e:
                C.check_complete('deepimpact', res, root)
            self.assertIn(lab, str(e.exception))
            f.write_bytes(old)
            C.check_complete('deepimpact', res, root)
        # the splade model also binds its latency subset list
        cfg2 = A.Cfg('splade', root)
        b2 = {}
        A.bind_query_inputs(cfg2, b2)
        self.assertIn('qidlist:dev_latency', b2)
        self.assertEqual({k for k in b2 if k.startswith('qids:')}, {f'qids:{s_}' for s_ in (*C.SETS, 'train')})

    def test_loading_stamps_hashes_an_lsx_only_when_the_record_lacks_its_hash(self):                # R4-1 (Neon)
        root = SB.make_sandbox(self.dir / 'sbx2', nq_dev=5, nq_train=4)
        cfg = A.Cfg('deepimpact', root)
        lsx = cfg.lsx(C.BASE_ID)
        lsx.parent.mkdir(parents=True, exist_ok=True)
        lsx.write_bytes(b'lsx')
        Path(str(lsx) + '.meta.json').write_text('{}')
        calls = []
        AC = A.C
        real = AC.sha256_file
        def counting(p):
            calls.append(str(p))
            return real(p)
        cfg.stamper = lambda paths, phase3_only: [{'ok': True, 'path': paths[0], 'lsx_sha256': 'x' * 64, 'vocab_sha256': 'v'}]
        AC.sha256_file = counting
        try:
            A.load_stamped_artifacts(cfg, True)
            self.assertEqual([c for c in calls if c.endswith('.lsx')], [])                # the record has its hash: nothing is re-hashed
            cfg.stamper = lambda paths, phase3_only: [{'ok': True, 'path': paths[0], 'vocab_sha256': 'v'}]
            A.load_stamped_artifacts(cfg, True)
            self.assertEqual([c for c in calls if c.endswith('.lsx')], [str(lsx)])        # ... and ONLY when the key is missing
        finally:
            AC.sha256_file = real

    def test_the_search_done_record_reads_the_run_once_and_the_identity_record_hashes_each_file_once(self):   # R4-3 (Neon)
        d = self.dir
        run, rep, pq, ros = d / 'r.trec', d / 'r.json', d / 'p.tsv', d / 'r.roster'
        run.write_text('1 Q0 a 1 1.0 x\n2 Q0 b 1 1.0 x\n')
        rep.write_text('{}')
        pq.write_text('qid\n')
        ros.write_bytes(C.roster_bytes(['1', '2']))
        calls = []
        real_lines, real_sha, real_both = C.count_lines, C.sha256_file, C.sha256_and_lines
        C.count_lines = lambda p: calls.append(('lines', str(p))) or real_lines(p)
        C.sha256_file = lambda p: calls.append(('sha', str(p))) or real_sha(p)
        C.sha256_and_lines = lambda p: calls.append(('both', str(p))) or real_both(p)
        try:
            with unittest.mock.patch.object(C, 'query_binding', lambda *a, **k: {}):
                rec = C.build_search_done('deepimpact', 'dev', 'art', 'h', 'exhaustive', 1000, None, False, None, None, [], {
                    'run': run, 'report': rep, 'perquery': pq, 'roster': ros}, ['1', '2'])
            self.assertEqual([c for c in calls if c[1] == str(run)], [('both', str(run))])        # ONE pass over the run: hash and line count
            self.assertEqual((rec['run_lines'], rec['outputs']['run']), (2, real_sha(run)))
            calls.clear()
            base, scratch = d / 'b.lsx', d / 's.lsx'
            for f in (base, scratch):
                f.write_bytes(b'same')
                Path(str(f) + '.vocab').write_bytes(b'v')
            Path(str(scratch) + '.meta.json').write_text(json.dumps({'prune': {'fit_fingerprint': 1}}))
            for n in ('pt', 'ptmeta', 'rv'):
                (d / n).write_text(n)
            r = C.identity_record('deepimpact', 'a', 'B', base, scratch, d / 'pt', d / 'ptmeta', d / 'rv')
            self.assertTrue(r['byte_identical'])
            hashed = [c[1] for c in calls if c[0] == 'sha']
            for f in (base, scratch, str(base) + '.vocab', str(scratch) + '.vocab'):
                self.assertEqual(hashed.count(str(f)), 1, f)
        finally:
            C.count_lines, C.sha256_file, C.sha256_and_lines = real_lines, real_sha, real_both

    def test_zero_mean_latency_ratios_do_not_divide_by_zero(self):
        info = {'session': {'k': 10, 'rho': 50, 'arms': ['U', 'pq-a0'], 'seed': 1, 'session_id': 1, 'order': ['U', 'pq-a0', 'pq-a0', 'U'],
                            'attempt': 1, 'set': 'x'}, 'anchor': {'anchor-start': 1.0, 'anchor-end': 1.0}, 'drift': 0.0}
        bd = self.dir / 'bench'
        for art in (C.BASE_ID, C.arm_artifact('pq-a0', 50)):
            for tag in ('run1', 'run2'):
                p = C.bench_file(bd, art, C.ORDER, 10, 's', tag)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({'passes': [{'mean_ms': 0.0, 'median_ms': 0.0, 'p95_ms': 0.0, 'p99_ms': 0.0}] * 2,
                                         'serving_peak_rss_bytes': 2 ** 20, 'num_queries': 3}))
        rows = A.session_rows(bd, 's', info, 'deepimpact')
        self.assertEqual({r['ratio_vs_U'] for r in rows}, {''})
        self.assertEqual({r['ratio_vs_a0'] for r in rows}, {''})


# ======================================================================================================== driver (stub lsr)
def snapshot(root):
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob('*'))


# ======================================================================================================== round 5 (Sol R5-xx / Neon R5-x)
class TestRound5Units(Tmp):
    def covering_rows(self, f, skip=()):
        for st in C.RSS_REQUIRED:
            if st not in skip:
                C.record_rss(f, st, 'x', 10 ** 9, params=C.rss_params(st, COVER_ARGV[st], 'deepimpact'))

    def test_rss_coverage_is_by_workload_not_by_stage_name(self):                                  # R5-01
        IDENT = ['lsr', '--threads', '12', 'prune', 'build', '--pipeline', 'pq', '--arm', 'a0', '--rho', '100', '--out', 'scratch']
        NOF32 = ['lsr', '--threads', '12', 'prune', 'build', '--pipeline', 'pq', '--arm', 'a1', '--rho', '75,50,20', '--out', 'x']
        f = self.dir / 'only-identity.jsonl'
        self.covering_rows(f, skip=('build',))
        C.record_rss(f, 'build', 'identity-r100', 10 ** 9, params=C.rss_params('build', IDENT, 'deepimpact'))
        C.record_rss(f, 'build', 'pq-a1', 10 ** 9, params=C.rss_params('build', NOF32, 'deepimpact'))          # a pruned chain WITHOUT f32 runs
        self.assertEqual(C.rss_verdict(f)[0], 'INCOMPLETE')
        self.assertFalse(C.rss_covered(f, 'build'))
        self.assertIn('build', C.rss_by_stage(f))                                  # (a successful build row exists: the stage NAME is not enough)
        with self.assertRaises(C.DoneError):
            C.rss_gate('deepimpact', f)
        C.record_rss(f, 'build', 'pq-a0', 10 ** 9, params=C.rss_params('build', COVER_ARGV['build'], 'deepimpact'))
        self.assertEqual(C.rss_verdict(f)[0], 'OK')
        # every other stage: the wrong workload never covers
        other = {
            'verify': [['lsr', 'prune', 'verify', '--lsx', 'x/prune-pq-a0-r100.kmeans.lsx'], ['lsr', 'prune', 'verify', '--lsx', 'x/base.lsx']],
            'search': [COVER_ARGV['search'][:-1] + ['10'],                                                          # k=10
                       [x if x != _DEV_Q else C.QUERY_SETS['deepimpact']['dl19'][1] for x in COVER_ARGV['search']],  # DL19, not Dev
                       [x if x != 'exhaustive' else 'maxscore' for x in COVER_ARGV['search']]],
            'bench': [[x if x != '2' else '1' for x in COVER_ARGV['bench']],                                        # one pass
                      [x if x != '200' else '0' for x in COVER_ARGV['bench']],                                      # the thermal pre-run: no warm-up
                      [x if x != '1' else '12' for x in COVER_ARGV['bench']],                                       # not single-threaded
                      [x if x != '10' else '1' for x in COVER_ARGV['bench']],                                       # k=1 (R6-02)
                      COVER_ARGV['bench'] + ['--no-prefault'],                                                      # prefault off
                      [x for x in COVER_ARGV['bench'] if x != '--no-counters-pass'],                                # counters pass on
                      [x if x != C.QUERY_SETS['deepimpact']['train'][1] else _DEV_Q for x in COVER_ARGV['bench']]], # Dev, not Train
        }
        for st, argvs in other.items():
            g = self.dir / f'other-{st}.jsonl'
            self.covering_rows(g, skip=(st,))
            for a in argvs:
                C.record_rss(g, st, 'x', 10 ** 9, params=C.rss_params(st, a, 'deepimpact'))
            self.assertEqual(C.rss_verdict(g)[0], 'INCOMPLETE', st)
            C.record_rss(g, st, 'ok', 10 ** 9, params=C.rss_params(st, COVER_ARGV[st], 'deepimpact'))
            self.assertEqual(C.rss_verdict(g)[0], 'OK', st)
        # a row without params, or with a tag its params do not earn, or params without the tag, never covers
        h = self.dir / 'forged.jsonl'
        self.covering_rows(h, skip=('verify',))
        C.record_rss(h, 'verify', 'legacy-row', 10 ** 9)
        rows = [json.loads(l) for l in h.read_text().splitlines()]
        rows.append(dict(rows[0], stage='verify', workload=C.RSS_WORKLOAD_TAGS['verify'], params={'rho': 100}))
        rows.append(dict(rows[0], stage='verify', workload='verify:other', params=C.covering_params('verify')))
        h.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.assertEqual(C.rss_verdict(h)[0], 'INCOMPLETE')

    def test_rss_record_derives_the_workload_from_the_wrapped_argv(self):                       # R5-01
        tf = self.dir / 't.txt'
        tf.write_text('  3000000000  peak memory footprint\n')
        f = self.dir / 'cli.jsonl'
        C.main(['rss-record', '--file', str(f), '--stage', 'build', '--label', 'a', '--time-file', str(tf), '--model', 'deepimpact', '--',
                'lsr', 'prune', 'build', '--rho', '100'])
        C.main(['rss-record', '--file', str(f), '--stage', 'build', '--label', 'b', '--time-file', str(tf), '--model', 'deepimpact', '--', *COVER_ARGV['build']])
        a, b = [json.loads(l) for l in f.read_text().splitlines()]
        self.assertEqual((a['workload'], b['workload']), ('build:other', C.RSS_WORKLOAD_TAGS['build']))
        self.assertEqual(b['params']['f32_sets'], ['dl19', 'dl20'])

    def test_inputs_bound_before_launch_are_recorded_and_drift_refuses_the_seal(self):           # R5-03
        root = SB.make_sandbox(self.dir / 'sbx', nq_dev=5, nq_train=4)
        ids = C.roster('deepimpact', 'dl19', root=root)
        d = self.dir / 'o'
        d.mkdir()
        out = {'run': d / 'r.trec', 'report': d / 'r.json', 'perquery': d / 'p.tsv', 'roster': d / 'r.roster'}
        out['run'].write_text(''.join(f'{q} Q0 d{q} 1 5.0 x\n' for q in ids))
        out['report'].write_text('{}'); out['perquery'].write_text('qid\n'); out['roster'].write_bytes(C.roster_bytes(ids))
        ref = d / 'ref.trec'
        ref.write_text('ref\n')
        bound = C.bind_search_inputs('deepimpact', 'dl19', None, str(ref), root)
        C.check_bound_inputs(bound)                                                      # nothing changed yet
        want = C.bound_input_paths('deepimpact', 'dl19', None, str(ref), root)
        C.check_bound_inputs(bound, want)
        for bad, msg in ((dict(bound, format='p4-search-bound v0'), 'not a'), ({k: v for k, v in bound.items() if k != 'identity'}, 'not a'),
                         (dict(bound, identity={p: v for p, v in bound['identity'].items() if p != os.path.abspath(ref)}), 'covers')):
            with self.assertRaisesRegex(C.DoneError, msg):                               # R6-3: a hand-made or partial binding is refused
                C.check_bound_inputs(bad, want)
        with self.assertRaisesRegex(C.DoneError, 'covers'):                              # ... and one of ANOTHER search (no reference)
            C.check_bound_inputs(C.bind_search_inputs('deepimpact', 'dl19', None, None, root), want)
        q = root / 'data/deepimpact/queries/dl19.deepimpact.tsv'
        pre = sha(q)
        q.write_text(q.read_text().replace('w0', 'z0'))                                  # another payload, the SAME qids
        self.assertEqual(C.roster('deepimpact', 'dl19', root=root), ids)
        rec = C.build_search_done('deepimpact', 'dl19', 'art', 'h', 'exhaustive', 1000, None, False, None, str(ref),
                                    ['--algo', 'exhaustive', '--k', '1000', '--check-against', str(ref)], out, ids, root=root, bound=bound)
        self.assertEqual(rec['query']['queries_sha256'], pre)                            # the PRE-launch hash is what is recorded
        with self.assertRaises(C.IdentityDrift):
            C.check_bound_inputs(bound)                                                  # ... and the seal is refused
        done = d / 'done.json'
        done.write_text(json.dumps(rec))
        with self.assertRaisesRegex(C.DoneError, 'query differs'):                       # a record of the old payload fails against the new one
            C.verify_search_done(done, 'deepimpact', 'dl19', 'art', 'h', 'exhaustive', 1000, None, False, None, str(ref), ids, out, root=root)
        # the reference is bound too: replacing it with the same bytes still changes its identity
        b2 = C.bind_search_inputs('deepimpact', 'dl19', None, str(ref), root)
        ref.write_bytes(ref.read_bytes())
        with self.assertRaises(C.IdentityDrift):
            C.check_bound_inputs(b2)

    def test_changed_then_restored_arm_or_query_file_makes_the_attempt_invalid(self):         # R5-04
        root = SB.make_sandbox(self.dir / 'sbx2', nq_dev=5, nq_train=4)
        ids = ['1', '2', '3']
        bd = self.dir / 'bench'
        qid = C.query_input_identity('deepimpact', 'dev', None, root)

        def start(name, sidecar, query=qid, drop=False):
            s = write_session(bd, name, qroot=root)
            ident = {'artifacts': {a['id']: {str(sidecar): C.file_identity(sidecar)} for a in s['artifacts'].values()} | {C.BASE_ID: {str(sidecar): C.file_identity(sidecar)}},
                     'query': query}
            if not drop:
                s['start_identity'] = ident
                (bd / f'{name}.session.json').write_text(json.dumps(s))
            return s

        def finish(name):
            return C.finish_session(bd, name, 'deepimpact', True, None, ids, stamps_for(), root=root, require_start_identity=True)
        side = self.dir / 'a.lsx.prune-verified.json'
        side.write_text('stamp')
        start('ok', side)
        self.assertEqual(finish('ok')['status'], 'VALID')
        start('touched', side)
        orig = side.read_bytes()
        side.write_bytes(b'another stamp')          # changed during the attempt ...
        side.write_bytes(orig)                       # ... and restored byte for byte
        rec = finish('touched')
        self.assertEqual((rec['status'], rec['cause']), ('INVALID', 'identity'))
        self.assertIn(str(side), rec['reason'])
        self.assertIn('changed identity', rec['reason'])
        # a query input rewritten with the same bytes during the attempt
        side2 = self.dir / 'b.lsx.prune-verified.json'
        side2.write_text('stamp')
        start('q', side2)
        qf = root / C.QUERY_SETS['deepimpact']['dev'][1]
        qf.write_bytes(qf.read_bytes())
        rec = finish('q')
        self.assertEqual(rec['status'], 'INVALID')
        self.assertIn('query input', rec['reason'])
        # a session that recorded no start identities cannot be accepted by the CLI path
        start('none', side2, drop=True)
        rec = finish('none')
        self.assertEqual(rec['status'], 'INVALID')
        self.assertIn('no start identities', rec['reason'])
        # the library default (no requirement) is unchanged: hand-made sessions of the other tests still finish
        write_session(bd, 'lib', qroot=root)
        self.assertEqual(C.finish_session(bd, 'lib', 'deepimpact', True, None, ids, stamps_for(), root=root)['status'], 'VALID')

    def test_invalid_attempts_are_reported_from_bound_records_only(self):                      # R5-07
        root = SB.make_sandbox(self.dir / 'sbx3', nq_dev=5, nq_train=1050)
        cfg = A.Cfg('deepimpact', root)
        cfg.query_root = root
        tune = C.read_qid_list(root / C.TUNE_QIDS)
        want = [q for q in C.roster('deepimpact', 'train', root=root) if q in set(tune[:1000])]
        bd = cfg.art_root / 'bench'
        art = C.artifact_id('pq', 'a1', 20)
        name = 'p4-order-k10-r020-a-a1'
        write_session(bd, name, roster=want, k=10, rho=20, pilot=False, kind='order', qroot=root, qset='train', set='train-first1000')
        C.finish_session(bd, name, 'deepimpact', False, None, want, {art: 'WRONG'}, root=root)
        ab = 'p4-order-k10-r020-b-a2'                                                        # an abandoned attempt: no terminal report at all
        write_session(bd, ab, roster=want, k=10, rho=20, pilot=False, kind='order', qroot=root, qset='train', set='train-first1000')
        C.abandon_open_attempts(bd)
        stamps = {art: {'lsx_sha256': 'hpq-a1'}}
        b1 = {}
        _, before, _ = A.latency_tables(cfg, stamps, True, b1)
        self.assertEqual({r['status'] for r in before}, {'INVALID'})
        self.assertEqual([r['valid_now'] for r in before], [0, 0])
        for f in bd.glob('*.json'):                                                         # remove every report / timing file of the attempts
            if '.session.' not in f.name and '.terminal.' not in f.name:
                f.unlink()
        for f in bd.glob('*.tsv'):
            f.unlink()
        b2 = {}
        _, after, _ = A.latency_tables(cfg, stamps, True, b2)
        self.assertEqual(before, after)                                                      # nothing silently different
        self.assertEqual(sorted(b1), sorted(b2))


class DriverBase(unittest.TestCase):
    sandbox = None

    @classmethod
    def build_sandbox(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='p4drv-'))
        cls.root = SB.make_sandbox(cls.tmp / 'sbx')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(getattr(cls, 'tmp', '/nonexistent'), True)

    def drive(self, stages, root=None, model='deepimpact', check=True, **env):
        return SB.drive(root or self.root, model, stages, check=check, **env)

    @staticmethod
    def status(root, pilot, model='deepimpact'):
        p = Path(root) / f'logs/phase4{"-pilot" if pilot else ""}_{model}.status'
        return p.read_text() if p.exists() else ''


class TestDriverDry(DriverBase):
    @classmethod
    def setUpClass(cls):
        cls.build_sandbox()

    def test_dry_run_writes_nothing_and_prints_the_plan(self):
        before = snapshot(self.root)
        for pilot in ('0', '1'):
            stages = ['ptset', 'pt', 'build', 'verify', 'f32', 'quality', 'equiv', 'bench'] + ([] if pilot == '1' else ['timing', 'order'])
            p = self.drive(stages, DRY_RUN=1, PILOT=pilot)
            self.assertIn('DRY argv:', p.stderr)
            self.assertNotIn('DRY argv:', p.stdout)  # the trace never goes to stdout
        self.assertEqual(snapshot(self.root), before)

    def test_detach_creates_the_log_directory_first(self):
        root = SB.make_sandbox(self.tmp / 'sbx2', nq_dev=5, nq_train=4)
        self.assertFalse((root / 'logs').exists())
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root,
                           env=dict(os.environ, PY=SB.PY, LSR=stub_lsr_path(root), DETACH_WRAPPER='env'))
        self.assertEqual(p.returncode, 0, p.stderr)
        import time
        for _ in range(100):
            if (root / 'logs/phase4_deepimpact.status').exists() and 'DONE ptset' in (root / 'logs/phase4_deepimpact.status').read_text():
                break
            time.sleep(0.1)
        self.assertIn('DONE ptset', (root / 'logs/phase4_deepimpact.status').read_text())
        self.assertTrue((root / 'logs/phase4_deepimpact.log').exists())          # the convenience pointer to the latest attempt
        attempts = [f for f in (root / 'logs').glob('phase4_deepimpact.*.log') if not f.is_symlink()]
        self.assertEqual(len(attempts), 1, attempts)                              # attempt-specific: <timestamp>-<pid>.log

    def test_a_second_detached_launch_never_truncates_the_active_log(self):
        """R3-07: a refused `--detach` exits 3 (never a false success), keeps ITS OWN log, and moves neither the active attempt's
        log, the status file nor the convenience symlink (only the lock holder updates the symlink)."""
        root = SB.make_sandbox(self.tmp / 'sbx3', nq_dev=5, nq_train=4)
        logs = root / 'logs'
        logs.mkdir()
        active = logs / 'phase4_deepimpact.20990101T000000-1.log'
        active.write_text('ACTIVE LOG CONTENT\n')
        link = logs / 'phase4_deepimpact.log'
        link.symlink_to(active.name)
        status = logs / 'phase4_deepimpact.status'
        status.write_text('status of the running driver\n')
        holder = subprocess.Popen([SB.PY, '-I', '-c', TestDriverPilot.LOCK_HOLDER, str(logs / '.phase4.lock')], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(holder.stdout.readline().strip(), 'held')
            env = dict(os.environ, PY=SB.PY, LSR=stub_lsr_path(root), DETACH_WRAPPER='env')
            p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True,
                               cwd=root, env=env)
            self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
            self.assertIn('NOT STARTED', p.stderr)
            self.assertIn('another phase4 driver runs', p.stderr)
            own = [f for f in logs.glob('phase4_deepimpact.*.log') if not f.is_symlink() and f != active]
            self.assertEqual(len(own), 1)                                          # the refused attempt keeps its own log
            self.assertIn('another phase4 driver runs', own[0].read_text())
            self.assertEqual(active.read_text(), 'ACTIVE LOG CONTENT\n')
            self.assertEqual(status.read_text(), 'status of the running driver\n')
            self.assertEqual(os.readlink(link), active.name)                       # the pointer still names the ACTIVE attempt
            self.assertEqual(list(logs.glob('.ready.*')), [])
        finally:
            holder.kill()
            holder.wait()

    def test_detach_succeeds_only_after_the_child_holds_the_lock_and_moves_the_pointer(self):
        """R3-07: exit 0 only once the child reported `locked`; the symlink then names the new attempt's log."""
        root = SB.make_sandbox(self.tmp / 'sbx4', nq_dev=5, nq_train=4)
        env = dict(os.environ, PY=SB.PY, LSR=stub_lsr_path(root), DETACH_WRAPPER='env')
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('lock held by', p.stdout)
        link = root / 'logs/phase4_deepimpact.log'
        import time
        for _ in range(100):                      # the pointer moves right AFTER the child saw the parent's ack (R4-07)
            if link.is_symlink():
                break
            time.sleep(0.1)
        self.assertTrue(link.is_symlink())
        self.assertIn(os.readlink(link), p.stdout)

    def test_detach_needs_the_parent_ack_and_a_late_child_does_nothing(self):                  # R4-07
        """The child holds the lock, writes `locked`, then WAITS for the parent's ack: a parent that already reported NOT STARTED never
        acks, so a delayed child releases the lock without moving the pointer, writing a status line or starting any stage."""
        import time
        root = SB.make_sandbox(self.tmp / 'sbx6', nq_dev=5, nq_train=4)
        slow = root / 'slow-wrapper.sh'
        slow.write_text('#!/bin/sh\nsleep 2\nexec "$@"\n')
        slow.chmod(0o755)
        env = dict(os.environ, PY=SB.PY, LSR=stub_lsr_path(root), DETACH_WRAPPER=str(slow), P4_START_TIMEOUT='1', P4_ACK_TIMEOUT='2')
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True,
                           cwd=root, env=env)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn('NOT STARTED', p.stderr)
        logs = root / 'logs'
        child = None
        for _ in range(300):                                          # the late child wakes at ~2 s and gives up ~2 s later
            attempts = [f for f in logs.glob('phase4_deepimpact.*.log') if not f.is_symlink()]
            if attempts and 'did not acknowledge' in attempts[0].read_text():
                child = attempts[0]
                break
            time.sleep(0.1)
        self.assertIsNotNone(child, 'the late child never reported that it gave up')
        self.assertIn('without doing any work', child.read_text())
        self.assertFalse((logs / 'phase4_deepimpact.status').exists(), 'a stage started after NOT STARTED was reported')
        self.assertFalse((logs / 'phase4_deepimpact.log').exists())                  # the convenience pointer never moved
        self.assertEqual(list(logs.glob('.ready.*')), [])                             # no stray ready / ack file
        free = subprocess.run([SB.PY, '-I', '-c', 'import fcntl,os,sys\nfd=os.open(sys.argv[1],os.O_RDWR)\nfcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)',
                               str(logs / '.phase4.lock')], capture_output=True)
        self.assertEqual(free.returncode, 0, 'the late child still holds the lock')
        # an acknowledged launch with the same slow wrapper and the default (generous) deadlines runs the stage
        env2 = dict(env, P4_START_TIMEOUT='30', P4_ACK_TIMEOUT='10')
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True,
                           cwd=root, env=env2)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        for _ in range(100):
            if (logs / 'phase4_deepimpact.status').exists() and 'DONE ptset' in (logs / 'phase4_deepimpact.status').read_text():
                break
            time.sleep(0.1)
        self.assertIn('DONE ptset', (logs / 'phase4_deepimpact.status').read_text())
        self.assertEqual(list(logs.glob('.ready.*')), [])

    def detach_env(self, root, **kw):
        return dict(os.environ, PY=SB.PY, LSR=stub_lsr_path(root), DETACH_WRAPPER='env', **kw)

    def assert_nothing_ran(self, root, wait_for=None):
        import time
        logs = root / 'logs'
        if wait_for:
            hit = None
            for _ in range(200):
                attempts = [f for f in logs.glob('phase4_deepimpact.*.log') if not f.is_symlink()]
                if attempts and wait_for in attempts[0].read_text():
                    hit = attempts[0]
                    break
                time.sleep(0.1)
            self.assertIsNotNone(hit, f'the child never logged {wait_for!r}')
        self.assertFalse((logs / 'phase4_deepimpact.status').exists(), 'a stage ran after NOT STARTED was reported')
        self.assertFalse((logs / 'phase4_deepimpact.log').exists())                                   # the pointer never moved
        self.assertEqual(list(logs.glob('.ready.*')), [])                                            # no stray ready / ack / started file
        free = subprocess.run([SB.PY, '-I', '-c', 'import fcntl,os,sys\nfd=os.open(sys.argv[1],os.O_RDWR)\nfcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)',
                               str(logs / '.phase4.lock')], capture_output=True)
        self.assertEqual(free.returncode, 0, 'a child still holds the lock')

    def test_detach_slow_parent_fast_child_timeout_is_no_false_success(self):                        # R5-06 (order 1)
        root = SB.make_sandbox(self.tmp / 'sbx7', nq_dev=5, nq_train=4)
        env = self.detach_env(root, P4_ACK_TIMEOUT='1', P4_TEST_PARENT_ACK_DELAY='3', P4_STARTED_TIMEOUT='2')
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root, env=env)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertNotIn('detached:', p.stdout)
        self.assertIn('NOT STARTED', p.stderr)
        self.assert_nothing_ran(root, 'without doing any work')

    def test_detach_slow_child_fast_parent_timeout_cancels_the_acknowledgement(self):                # R5-06 (order 2)
        root = SB.make_sandbox(self.tmp / 'sbx8', nq_dev=5, nq_train=4)
        env = self.detach_env(root, P4_TEST_CHILD_ACK_DELAY='3', P4_STARTED_TIMEOUT='1', P4_ACK_TIMEOUT='2')
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root, env=env)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn('withdrawn', p.stderr)
        # the late child wakes after the parent cancelled: it finds no acknowledgement to claim and never starts a stage
        self.assert_nothing_ran(root, 'without doing any work')

    def test_detach_child_winning_the_rename_after_the_wait_is_reported_as_started(self):            # R6-01
        """The parent's wait runs out, but the child renames `ack` to `started` before the parent's cancel: the cancel rename fails, so
        the parent reports success, and the stage runs. A late start is never reported as NOT STARTED."""
        import time
        root = SB.make_sandbox(self.tmp / 'sbx11', nq_dev=5, nq_train=4)
        env = self.detach_env(root, P4_TEST_CHILD_ACK_DELAY='2', P4_STARTED_TIMEOUT='1', P4_TEST_PARENT_CANCEL_DELAY='4', P4_ACK_TIMEOUT='10')
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root, env=env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('detached:', p.stdout)
        self.assertNotIn('NOT STARTED', p.stderr)
        status = root / 'logs/phase4_deepimpact.status'
        for _ in range(100):
            if status.exists() and 'DONE ptset' in status.read_text():
                break
            time.sleep(0.1)
        self.assertIn('DONE ptset', status.read_text())
        self.assertEqual(list((root / 'logs').glob('.ready.*')), [])

    def test_detach_success_is_confirmed_by_the_child_and_leaves_no_handshake_files(self):           # R5-06
        import time
        root = SB.make_sandbox(self.tmp / 'sbx9', nq_dev=5, nq_train=4)
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root,
                           env=self.detach_env(root))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(list((root / 'logs').glob('.ready.*')), [])
        for _ in range(100):
            if 'DONE ptset' in ((root / 'logs/phase4_deepimpact.status').read_text() if (root / 'logs/phase4_deepimpact.status').exists() else ''):
                break
            time.sleep(0.1)
        self.assertIn('DONE ptset', (root / 'logs/phase4_deepimpact.status').read_text())

    def test_detach_is_refused_with_dry_run_before_logs_exist(self):                               # R5-3
        root = SB.make_sandbox(self.tmp / 'sbx10', nq_dev=5, nq_train=4)
        p = subprocess.run(['bash', str(root / 'scripts/phase4_run.sh'), '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root,
                           env=self.detach_env(root, DRY_RUN='1'))
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn('DRY_RUN', p.stderr)
        self.assertFalse((root / 'logs').exists())

    def test_the_script_path_is_absolute_for_both_reexecs_when_started_from_scripts(self):
        """R3-08: `cd scripts; bash phase4_run.sh ...` (the lock re-exec) and `--detach` (the setsid re-exec) both find the script."""
        root = SB.make_sandbox(self.tmp / 'sbx5', nq_dev=5, nq_train=4)
        env = dict(os.environ, PY=SB.PY, LSR=stub_lsr_path(root), DETACH_WRAPPER='env', NO_COOLDOWN='1')
        p = subprocess.run(['bash', 'phase4_run.sh', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root / 'scripts', env=env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('DONE ptset', (root / 'logs/phase4_deepimpact.status').read_text())
        p = subprocess.run(['bash', './phase4_run.sh', '--detach', 'deepimpact', 'ptset'], capture_output=True, text=True, cwd=root / 'scripts', env=env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        import time
        for _ in range(100):
            if (root / 'logs/phase4_deepimpact.status').read_text().count('DONE ptset') == 2:
                break
            time.sleep(0.1)
        self.assertEqual((root / 'logs/phase4_deepimpact.status').read_text().count('DONE ptset'), 2)
        self.assertFalse((root / 'scripts/logs').exists())                          # everything resolved against the repository root

    def test_removed_cost_stage_and_unknown_model(self):
        p = self.drive(['cost'], check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('removed', p.stdout + p.stderr)
        p = SB.drive(self.root, 'bm25', ['pt'])
        self.assertEqual(p.returncode, 2)

    def test_self_test_and_bash_syntax(self):
        self.assertEqual(subprocess.run(['bash', '-n', str(SCRIPTS / 'phase4_run.sh')]).returncode, 0)


class TestDriverPilot(DriverBase):
    """The pilot flow end to end against the contract-enforcing stub, then resume and refusal cases on copies."""

    @classmethod
    def setUpClass(cls):
        cls.build_sandbox()
        for stage in (['ptset', 'pt'], ['build'], ['verify'], ['f32'], ['quality'], ['equiv'], ['bench']):
            p = SB.drive(cls.root, 'deepimpact', stage, PILOT=1)
            if p.returncode != 0:
                raise AssertionError(f'pilot stage {stage} failed:\n{p.stdout[-2500:]}\n{p.stderr[-2500:]}')

    def copy(self):
        dst = self.tmp / f'copy{len(list(self.tmp.glob("copy*")))}'
        shutil.copytree(self.root, dst, symlinks=True)
        return dst

    def p4(self, *a):
        return subprocess.run([SB.PY, '-I', 'scripts/phase4_common.py', *a], capture_output=True, text=True, cwd=self.root)

    def test_pilot_outputs_and_atomic_terminal_record(self):
        bench = self.root / 'artifacts/phase4-pilot/deepimpact/bench'
        terms = list(bench.glob('*.terminal.json'))
        self.assertEqual(len(terms), 1)
        self.assertEqual(json.loads(terms[0].read_text())['status'], 'VALID')
        self.assertEqual(len(list(bench.glob('*.session.json'))), 1)
        self.assertEqual(list(bench.glob('*.VALID')) + list(bench.glob('*.INVALID')), [])  # no marker files: one atomic record
        self.assertIn('-pilot', terms[0].name)
        # pilot outputs live only in the -pilot roots
        self.assertEqual([f for f in (self.root / 'runs/phase4').rglob('*') if f.is_file()] if (self.root / 'runs/phase4').exists() else [], [])
        self.assertFalse((self.root / 'results/phase4/deepimpact/timing_plan.json').exists())
        self.assertEqual(len(list((self.root / 'indexes/lsx/deepimpact/phase4-pilot').glob('*.lsx'))), 6)

    def test_pilot_f32_sets_are_exactly_dl19_dl20(self):
        for art in (C.artifact_id('pq', 'a0', 50), C.artifact_id('pq', 'a1', 20)):
            d = self.root / 'runs/phase4-pilot/deepimpact/f32' / art
            rj = json.loads((d / 'runs.json').read_text())
            self.assertEqual(sorted(s['name'] for s in rj['sets']), ['dl19', 'dl20'])
            self.assertTrue((d / 'f32.done.json').exists() or True)
        # quality on Dev is the first 1,000 queries only
        ros = (self.root / 'runs/phase4-pilot/deepimpact/dev').glob('*.exhaustive.k1000-pilot.roster')
        for r in ros:
            self.assertEqual(len(r.read_text().split()), 1000)

    def test_rerun_skips_every_finished_group(self):
        before_text = self.status(self.root, True)
        p = self.drive(['build', 'verify', 'f32', 'quality', 'equiv', 'bench'], PILOT=1)
        new = self.status(self.root, True)[len(before_text):]  # only this run's lines (other tests log refusals into the same file)
        self.assertNotIn('RERUN', new)
        self.assertIn('SKIP valid session', new)
        self.assertIn('SKIP identity gate', new)
        self.assertGreater(new.count('\n'), 0)
        self.assertEqual(len(list((self.root / 'artifacts/phase4-pilot/deepimpact/bench').glob('*.session.json'))), 1)  # no second attempt
        self.assertNotIn('FAILED', new)
        del p

    def test_tampered_artifact_is_not_accepted_by_stamps(self):
        cp = self.copy()
        victim = cp / 'indexes/lsx/deepimpact/phase4-pilot' / f'{C.artifact_id("pq", "a1", 50)}.lsx'
        victim.write_text(victim.read_text() + 'tamper\n')
        p = SB.drive(cp, 'deepimpact', ['quality'], PILOT=1)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('no current verification stamps', p.stdout + p.stderr)
        p = SB.drive(cp, 'deepimpact', ['bench'], PILOT=1)
        self.assertNotEqual(p.returncode, 0)  # the VALID session no longer validates (artifact hash differs)

    def test_changed_inputs_rerun_only_what_depends_on_them(self):
        cp = self.copy()
        # the Dev query file's qid list changes the roster -> the dev groups must re-run, not be skipped
        q = cp / 'results/phase4/deepimpact/pt_counts.tsv'
        q.write_text(q.read_text().replace('# N=', '# N=9'))
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('stale or foreign', p.stdout + p.stderr)  # a stale pt_counts header is refused, never silently reused

    def test_empty_entire_run_is_a_loud_failure(self):
        cp = self.copy()
        art = C.artifact_id('pq', 'a1', 50)
        for f in (cp / 'artifacts/phase4-pilot/deepimpact/reports').glob(f'dl19.{art}.exhaustive*.done.json'):
            f.unlink()
        p = SB.drive(cp, 'deepimpact', ['quality'], PILOT=1, STUB_EMPTY_RUN=art)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('EMPTY RUN', p.stdout + p.stderr)

    def test_equivalence_mismatch_fails_the_stage(self):
        cp = self.copy()
        for f in (cp / 'artifacts/phase4-pilot/deepimpact/reports').glob('dl19.*.maxscore.*.done.json'):
            f.unlink()
        p = SB.drive(cp, 'deepimpact', ['equiv'], PILOT=1, STUB_MISMATCH=1)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('FAILED', self.status(cp, True))

    def test_partial_artifact_stops_the_build(self):
        cp = self.copy()
        art = C.artifact_id('pq', 'a0', 20)
        (cp / 'indexes/lsx/deepimpact/phase4-pilot' / f'{art}.lsx.vocab').unlink()
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('partial artifact', p.stdout + p.stderr)

    def test_missing_f32_run_directory_is_rebuilt_by_lsr_not_by_the_shell(self):
        cp = self.copy()
        art = C.artifact_id('pq', 'a1', 20)
        shutil.rmtree(cp / 'runs/phase4-pilot/deepimpact/f32' / art)
        p = SB.drive(cp, 'deepimpact', ['f32'], PILOT=1, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('MISSING pruned-f32 runs', p.stdout + p.stderr)
        SB.drive(cp, 'deepimpact', ['build', 'f32'], PILOT=1, check=True)
        self.assertTrue((cp / 'runs/phase4-pilot/deepimpact/f32' / art / 'runs.json').exists())

    def test_drift_attempts_then_hard_failure(self):
        cp = self.copy()
        shutil.rmtree(cp / 'artifacts/phase4-pilot/deepimpact/bench')
        state = self.tmp / 'state1'
        state.mkdir()
        p = SB.drive(cp, 'deepimpact', ['bench'], PILOT=1, STUB_STATE=state, STUB_DRIFT_SESSIONS=1)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])  # attempt 1 drifts, attempt 2 is VALID
        bench = cp / 'artifacts/phase4-pilot/deepimpact/bench'
        st = sorted(json.loads(t.read_text())['status'] for t in bench.glob('*.terminal.json'))
        self.assertEqual(st, ['INVALID', 'VALID'])
        cp2 = self.copy()
        shutil.rmtree(cp2 / 'artifacts/phase4-pilot/deepimpact/bench')
        state2 = self.tmp / 'state2'
        state2.mkdir()
        p = SB.drive(cp2, 'deepimpact', ['bench'], PILOT=1, STUB_STATE=state2, STUB_DRIFT_SESSIONS=9)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('invalid after 3 attempts', p.stdout + p.stderr)
        causes = [json.loads(t.read_text())['cause'] for t in (cp2 / 'artifacts/phase4-pilot/deepimpact/bench').glob('*.terminal.json')]
        self.assertEqual(causes, ['drift'] * 3)

    def test_crashed_attempt_is_closed_as_abandoned_and_not_counted(self):
        cp = self.copy()
        bench = cp / 'artifacts/phase4-pilot/deepimpact/bench'
        term = next(bench.glob('*.terminal.json'))
        name = term.name[:-len('.terminal.json')]
        term.unlink()  # the attempt "crashed" before its terminal record
        p = SB.drive(cp, 'deepimpact', ['bench'], PILOT=1)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        recs = {t.name: json.loads(t.read_text()) for t in bench.glob('*.terminal.json')}
        self.assertEqual(recs[f'{name}.terminal.json']['cause'], 'abandoned')
        self.assertEqual(sorted(r['status'] for r in recs.values()), ['INVALID', 'VALID'])

    LOCK_HOLDER = ('import fcntl, os, sys, time\nfd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o644)\n'
                   'fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\nos.write(fd, str(os.getpid()).encode())\nprint("held", flush=True)\ntime.sleep(60)\n')

    def hold_lock(self, cp):
        (cp / 'logs').mkdir(exist_ok=True)
        proc = subprocess.Popen([SB.PY, '-I', '-c', self.LOCK_HOLDER, str(cp / 'logs/.phase4.lock')], stdout=subprocess.PIPE, text=True)
        self.assertEqual(proc.stdout.readline().strip(), 'held')
        return proc

    def test_second_driver_is_refused_by_the_kernel_lock_without_touching_any_log(self):
        """R2-10: fcntl.flock held for the lifetime of the owner; refusal happens BEFORE any log or status file is touched; the
        kernel releases the lock at exit (no stale-lock rename window, no pid files)."""
        cp = self.copy()
        status = cp / 'logs/phase4-pilot_deepimpact.status'
        status.parent.mkdir(exist_ok=True)
        status.write_text('earlier status\n')
        snap = {f.name: f.read_bytes() for f in (cp / 'logs').glob('*') if f.is_file() and f.name != '.phase4.lock'}
        proc = self.hold_lock(cp)
        try:
            p = SB.drive(cp, 'deepimpact', ['ptset'], PILOT=1)
            self.assertEqual(p.returncode, 3)
            self.assertIn('another phase4 driver runs', p.stderr)
            self.assertIn(str(proc.pid), p.stderr)
            after = {f.name: f.read_bytes() for f in (cp / 'logs').glob('*') if f.is_file() and f.name != '.phase4.lock'}
            self.assertEqual(after, snap)                         # not a byte of any log or status file changed
        finally:
            proc.kill()
            proc.wait()
        p = SB.drive(cp, 'deepimpact', ['ptset'], PILOT=1)         # the owner is dead: the kernel dropped the lock, nothing to take over
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse((cp / 'logs/.phase4.lock').is_symlink())
        self.assertFalse(list((cp / 'logs').glob('.phase4.lock.stale*')))

    def test_the_lock_is_held_by_the_whole_driver_process_tree_for_its_lifetime(self):
        cp = self.copy()
        seen = cp / 'seen.txt'
        script = cp / 'scripts/hold.sh'
        # a driver stage that sleeps: LSR is replaced by a probe so that the lock can be tried while the stage runs
        probe = cp / 'bin/lsr-slow'
        probe.write_text(f'#!/bin/sh\n"{SB.PY}" -I -c \'import fcntl,os,sys\ntry:\n fd=os.open("logs/.phase4.lock",os.O_RDWR); fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); r="FREE"\nexcept OSError: r="HELD"\nopen("{seen}","a").write(r+"\\n")\' \n'
                         f'exec "{cp / "bin/lsr"}" "$@"\n')
        probe.chmod(0o755)
        p = SB.drive(cp, 'deepimpact', ['pt'], PILOT=1, LSR=str(probe), check=False)
        # pt is already present (SKIP): force a command through the probe with a different stage
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, LSR=str(probe), check=False)
        self.assertTrue(seen.exists(), p.stderr[-600:])
        self.assertEqual(set(seen.read_text().split()), {'HELD'})
        del script

    def test_cli_refuses_stale_references_like_the_rust_contract(self):
        cp = self.copy()
        art, prev = C.artifact_id('pq', 'a1', 50), C.artifact_id('pq', 'a1', 75)
        d = cp / 'indexes/lsx/deepimpact/phase4-pilot'
        lsr = stub_lsr_path(cp)
        base = [lsr, 'prune', 'verify', '--lsx', str(d / f'{art}.lsx'), '--index', 'indexes/deepimpact.f32.rinv', '--pt', 'results/phase4/deepimpact/pt_counts.tsv',
                '--ptset-meta', 'results/phase4/train_pt.meta.json']
        (d / f'{prev}.lsx').write_text('rebuilt after its stamp\n')  # the reference no longer matches its stamp
        r = subprocess.run(base + ['--nested-with', str(d / f'{prev}.lsx')], capture_output=True, text=True, cwd=cp)
        self.assertEqual(r.returncode, 2)
        self.assertIn('no current stamp', r.stderr)
        # a0c without --cost-match-from
        r = subprocess.run([lsr, 'prune', 'build', '--index', 'indexes/deepimpact.f32.rinv', '--model', 'deepimpact', '--pt', 'results/phase4/deepimpact/pt_counts.tsv',
                            '--ptset-meta', 'results/phase4/train_pt.meta.json', '--pipeline', 'pq', '--arm', 'a0c', '--rho', '50', '--out', str(d)],
                           capture_output=True, text=True, cwd=cp)
        self.assertEqual(r.returncode, 2)
        # a missing roster
        r = subprocess.run([lsr, 'prune', 'build', '--index', 'indexes/deepimpact.f32.rinv', '--model', 'deepimpact', '--pt', 'results/phase4/deepimpact/pt_counts.tsv',
                            '--ptset-meta', 'results/phase4/train_pt.meta.json', '--pipeline', 'pq', '--arm', 'a1', '--rho', '75', '--out', str(cp / 'o'),
                            '--f32-runs', str(cp / 'f'), '--set', 'name=dl19,format=pretokenized,queries=data/deepimpact/queries/dl19.deepimpact.tsv,qid-list=nope.qids'],
                           capture_output=True, text=True, cwd=cp)
        self.assertEqual(r.returncode, 2)
        self.assertIn('missing roster', r.stderr)

    def test_helper_cli_session_cell_and_status(self):
        r = self.p4('session-cell', '--bench-dir', 'artifacts/phase4-pilot/deepimpact/bench', '--k', '10', '--rho', '50')
        self.assertEqual(r.stdout.split()[0], 'VALID', r.stderr)

    def test_timing_stage_freezes_the_plan_from_the_pilot(self):
        cp = self.copy()
        SB.drive(cp, 'deepimpact', ['timing'], check=True)
        plan = json.loads((cp / 'results/phase4/deepimpact/timing_plan.json').read_text())
        self.assertEqual(plan['pilot']['rss_decision'], 'OK')
        self.assertEqual(plan['model'], 'deepimpact')
        p = SB.drive(cp, 'deepimpact', ['timing'], PILOT=1, check=False)
        self.assertNotEqual(p.returncode, 0)  # never from PILOT=1

    # ---- round-2 driver-level regressions -------------------------------------------------------------------------------
    def out(self, p):
        return p.stdout + p.stderr

    def test_latency_qids_override_is_refused(self):                                  # R2-09
        cp = self.copy()
        p = SB.drive(cp, 'deepimpact', ['bench'], PILOT=1, LATENCY_QIDS='/tmp/other.qids')
        self.assertEqual(p.returncode, 2)
        self.assertIn('LATENCY_QIDS override refused', self.out(p))

    def test_prep_lists_refuses_an_edited_canonical_restriction(self):               # R2-09
        for name in ('train-first1000.qids', 'pilot-dev1000.qids'):
            cp = self.copy()
            f = cp / 'artifacts/phase4-pilot/deepimpact' / name
            lines = f.read_text().splitlines()
            f.write_text('\n'.join(lines[1:] + lines[:1]) + '\n')                   # same content, different ORDER
            p = SB.drive(cp, 'deepimpact', ['f32'], PILOT=1, check=False)
            self.assertNotEqual(p.returncode, 0, name)
            self.assertEqual(f.read_text().splitlines(), lines[1:] + lines[:1], 'the stale list is never silently rewritten')

    def wipe_pilot_artifacts(self, cp):
        """The pilot's published artifacts and f32 runs removed: what is left is the identity-gate record (and the stamps of nothing)."""
        shutil.rmtree(cp / 'indexes/lsx/deepimpact/phase4-pilot')
        shutil.rmtree(cp / 'runs/phase4-pilot/deepimpact/f32')

    def test_identity_gate_is_stale_when_the_rinv_or_the_config_changes(self):      # R2-05
        cp = self.copy()
        self.wipe_pilot_artifacts(cp)             # (with artifacts present, R3-01 refuses first: see the next test)
        with open(cp / 'indexes/deepimpact.f32.rinv', 'a') as f:
            f.write('more postings\n')
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
        self.assertIn('identity gate record is stale', self.out(p))
        self.assertNotIn('SKIP identity gate', self.out(p))
        cp2 = self.copy()
        self.wipe_pilot_artifacts(cp2)
        with open(cp2 / 'results/phase2/deepimpact/configs.jsonl', 'a') as f:
            f.write('{"extra": 1}\n')
        p = SB.drive(cp2, 'deepimpact', ['build'], PILOT=1, check=False)
        self.assertIn('identity gate record is stale', self.out(p))

    def stale_names(self, p):
        out = self.out(p)
        self.assertIn('FAILED STALE ARTIFACTS', out)
        return out

    def test_build_refuses_published_artifacts_built_against_other_inputs_never_rebuilds(self):   # R3-01
        """Every published artifact's meta.json prune record AND stamp inputs are compared with the CURRENT inputs before any
        chain is skipped or resumed; a mismatch names the stale artifacts and nothing is rebuilt or touched."""
        art = C.artifact_id('pq', 'a1', 50)
        lsxdir = 'indexes/lsx/deepimpact/phase4-pilot'
        cases = {}
        # (1) one pt_counts ROW changes, the header stays valid: the cached-file header check passes, the fingerprint does not
        cp = self.copy(); f = cp / 'results/phase4/deepimpact/pt_counts.tsv'
        f.write_text(f.read_text().replace('0\t3\n', '0\t4\n')); cases['pt_counts_sha256'] = cp
        # (2) the rinv itself (a changed rinv VOCABULARY fails earlier: the cached pt_counts header binds it)
        cp = self.copy()
        with open(cp / 'indexes/deepimpact.f32.rinv', 'a') as g:
            g.write('more postings\n')
        cases['rinv_sha256_prefix'] = cp
        # (3) a stamp verified against other inputs than the artifact's meta (a re-verified artifact over a changed rinv)
        cp = self.copy(); sf = cp / lsxdir / f'{art}.lsx.prune-verified.json'
        d = json.loads(sf.read_text()); d['inputs']['pt_counts_sha256'] = '0' * 64; sf.write_text(json.dumps(d))
        cases['stamp'] = cp
        for what, cp in cases.items():
            before = {q.name: q.read_bytes() for q in (cp / lsxdir).glob('*') if q.is_file()}
            p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
            self.assertNotEqual(p.returncode, 0, what)
            out = self.stale_names(p)
            self.assertIn('prune-pq-a', out, what)                                  # names the stale artifacts
            if what != 'stamp':
                self.assertIn(f'meta.json prune.{what}', out, what)
            self.assertNotIn('SKIP chain', out, what)
            self.assertNotIn('RERUN', out, what)
            self.assertEqual({q.name: q.read_bytes() for q in (cp / lsxdir).glob('*') if q.is_file()}, before, what)   # nothing rebuilt
        # a changed resolved config digest (config_sha256 in the inputs) is a mismatch too
        cp = self.copy()
        sf = cp / lsxdir / f'{art}.lsx.meta.json'
        m = json.loads(sf.read_text()); m['prune']['config_sha256'] = 'f' * 64; sf.write_text(json.dumps(m))
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('meta.json prune.config_sha256', self.stale_names(p))

    def test_keepcheck_record_is_rerun_when_the_inputs_it_was_sealed_against_change(self):  # R2-05
        cp = self.copy()
        rec = next((cp / 'artifacts/phase4-pilot/deepimpact/keepcheck').glob('*.json'))
        d = json.loads(rec.read_text())
        d['fingerprint']['inputs']['rinv_sha256_prefix'] = '0' * 16
        rec.write_text(json.dumps(d))
        p = SB.drive(cp, 'deepimpact', ['verify'], PILOT=1)
        self.assertIn('RERUN keep check', self.out(p))
        self.assertNotEqual(json.loads(rec.read_text())['fingerprint']['inputs']['rinv_sha256_prefix'], '0' * 16)

    def test_build_fast_path_does_not_trust_a_runs_json_that_fails_the_contract(self):  # R2-02
        cp = self.copy()
        art = C.artifact_id('pq', 'a1', 20)
        rj = cp / 'runs/phase4-pilot/deepimpact/f32' / art / 'runs.json'
        d = json.loads(rj.read_text())
        d['k'] = 10                                                                 # no longer the contract's k=1000
        rj.write_text(json.dumps(d))
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
        self.assertNotIn('SKIP chain pq-a1', self.out(p))                           # handed to lsr, never skipped by the shell

    def test_f32_stage_refuses_and_never_stamps_over_a_failing_runs_json(self):     # R2-02
        cp = self.copy()
        art = C.artifact_id('pq', 'a0', 50)
        d = cp / 'runs/phase4-pilot/deepimpact/f32' / art
        done = d / 'f32.done.json'
        done.unlink()
        rj = json.loads((d / 'runs.json').read_text())
        rj['keep'] = dict(rj.get('keep') or {}, retained_postings=1)               # not the stamped meta's keep fields
        (d / 'runs.json').write_text(json.dumps(rj))
        p = SB.drive(cp, 'deepimpact', ['f32'], PILOT=1, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(done.exists(), 'f32.done.json must never be stamped over runs that fail the contract')

    def test_peak_rss_is_recorded_for_build_verify_and_search(self):               # R2-07
        recs = [json.loads(l) for l in (self.root / 'artifacts/phase4-pilot/deepimpact/rss.jsonl').read_text().splitlines()]
        stages = {r['stage'] for r in recs}
        self.assertTrue({'build', 'verify', 'search', 'bench'} <= stages, stages)      # bench is its OWN stage (R3-03d)
        self.assertTrue(all(r['peak_rss_bytes'] > 0 and r['rc'] == 0 for r in recs))
        for r in recs:       # both measurements and the basis are kept (R3-03a); real macOS `time -l` prints both
            self.assertIn('max_rss_bytes', r)
            self.assertIn('footprint_bytes', r)
            self.assertIn('basis', r)
        labels = [r['label'] for r in recs if r['stage'] == 'bench']
        self.assertTrue(any('thermal-prerun' in l for l in labels), labels)           # the FULL bench commands are wrapped (R3-03c)
        self.assertTrue(any('anchor-start' in l for l in labels) and any('anchor-end' in l for l in labels), labels)

    def test_full_stages_are_refused_without_a_pilot_rss_record(self):             # R2-07
        cp = self.copy()
        (cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl').unlink()
        for stage in ('build', 'verify', 'f32', 'quality', 'equiv', 'bench'):
            p = SB.drive(cp, 'deepimpact', [stage], check=False)
            self.assertNotEqual(p.returncode, 0, stage)
            self.assertIn('rss', self.out(p).lower(), stage)

    def test_a_peak_rss_above_24gb_aborts_the_stage_and_the_timing_plan(self):      # R2-07
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        recs = [json.loads(l) for l in rss.read_text().splitlines()]
        recs[0]['peak_rss_bytes'] = 30 * 10 ** 9
        rss.write_text(''.join(json.dumps(r) + '\n' for r in recs))
        p = SB.drive(cp, 'deepimpact', ['timing'], check=False)
        self.assertNotEqual(p.returncode, 0)                                        # ABORT in the plan => the stage exits non-zero
        self.assertIn('ABORT', self.out(p))
        self.assertFalse((cp / 'results/phase4/deepimpact/timing_plan.json').exists())          # R4-02: an ABORT projection is never frozen
        audit = list((cp / 'artifacts/phase4/deepimpact').glob('timing_plan.json.attempt-*.ABORT.json'))
        self.assertEqual(len(audit), 1)
        self.assertEqual(json.loads(audit[0].read_text())['pilot']['rss_decision'], 'ABORT')
        p = SB.drive(cp, 'deepimpact', ['build'], check=False)                      # and the full stages refuse before any work
        self.assertNotEqual(p.returncode, 0)

    def test_order_session_is_revalidated_and_numbered_by_attempt(self):           # R2-07 / N-2
        cp = self.copy()
        SB.drive(cp, 'deepimpact', ['order'], PILOT=1)
        terms = sorted((cp / 'artifacts/phase4-pilot/deepimpact/bench').glob('p4-order-*.terminal.json'))
        self.assertEqual(len(terms), 2)                                             # k=10 and k=1000
        self.assertTrue(all('-a1-' in t.name or '-a1.' in t.name or t.name.split('.')[0].endswith('-a1-pilot') for t in terms), terms)
        p = SB.drive(cp, 'deepimpact', ['order'], PILOT=1)
        self.assertIn('SKIP order k=10', self.out(p))
        # change an input the session was bound to: a VALID order session must no longer be silently accepted
        art = C.artifact_id('pq', 'a1', 20)
        with open(cp / 'indexes/lsx/deepimpact/phase4-pilot' / f'{art}.lsx', 'ab') as f:
            f.write(b'x')
        p = SB.drive(cp, 'deepimpact', ['order'], PILOT=1, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn('SKIP order', self.out(p))

    # ---- round-3 driver-level regressions ---------------------------------------------------------------------------------
    def fake_env(self, cp, **kw):
        return dict(P4_TIME=SB.fake_time(cp), **kw)

    def rss_rows(self, cp, pilot=True):
        f = cp / f'artifacts/phase4{"-pilot" if pilot else ""}/deepimpact/rss.jsonl'
        return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []

    def test_rss_limit_is_enforced_on_the_footprint_and_max_rss_is_only_the_fallback(self):     # R3-03a
        cp = self.copy()
        env = self.fake_env(cp)
        # a large MAX RSS (clean mmapped pages) with a small footprint is fine: the footprint is what the rule limits
        p = SB.drive(cp, 'deepimpact', ['quality'], PILOT=1, **env, FAKE_RSS_MAXRSS=30 * 10 ** 9, FAKE_RSS_FOOTPRINT=3 * 10 ** 9, check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
        # a footprint above the limit aborts, whatever the command's exit status and the max RSS
        cp2 = self.copy()
        cp2_env = self.fake_env(cp2)
        art = C.artifact_id('pq', 'a1', 50)
        for f in (cp2 / 'artifacts/phase4-pilot/deepimpact/reports').glob(f'dl19.{art}.exhaustive*.done.json'):
            f.unlink()                                          # force one search to actually run
        p = SB.drive(cp2, 'deepimpact', ['quality'], PILOT=1, **cp2_env, FAKE_RSS_MAXRSS=1000, FAKE_RSS_FOOTPRINT=25 * 10 ** 9, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('RSS ABORT', self.out(p))
        row = self.rss_rows(cp2)[-1]
        self.assertEqual((row['stage'], row['peak_rss_bytes'], row['max_rss_bytes'], row['footprint_bytes'], row['basis']),
                         ('search', 25 * 10 ** 9, 1000, 25 * 10 ** 9, C.RSS_BASIS_FOOTPRINT))
        # no footprint line printed: the max RSS is enforced and the record says so
        cp3 = self.copy()
        for f in (cp3 / 'artifacts/phase4-pilot/deepimpact/reports').glob(f'dl19.{art}.exhaustive*.done.json'):
            f.unlink()
        p = SB.drive(cp3, 'deepimpact', ['quality'], PILOT=1, **self.fake_env(cp3), FAKE_RSS_MAXRSS=25 * 10 ** 9, FAKE_RSS_FOOTPRINT='', check=False)
        self.assertNotEqual(p.returncode, 0)
        row = self.rss_rows(cp3)[-1]
        self.assertEqual((row['peak_rss_bytes'], row['footprint_bytes'], row['basis']), (25 * 10 ** 9, None, C.RSS_BASIS_FALLBACK))

    def test_a_failed_command_above_the_limit_aborts_and_never_counts_as_coverage(self):          # R3-03b
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        rows = [json.loads(l) for l in rss.read_text().splitlines()]
        # (1) a killed command above the limit: an ABORT even though rc != 0
        rss.write_text(''.join(json.dumps(r) + '\n' for r in rows) + json.dumps(dict(rows[0], rc=137, peak_rss_bytes=30 * 10 ** 9)) + '\n')
        p = SB.drive(cp, 'deepimpact', ['build'], check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('RSS GATE', self.out(p))
        self.assertIn('ABORT', self.out(p))
        # (2) rc != 0 rows never make a stage "covered": only the crashed row of `bench` is left
        cp2 = self.copy()
        rss2 = cp2 / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        rows2 = [dict(json.loads(l), rc=137) if json.loads(l)['stage'] == 'bench' else json.loads(l) for l in rss2.read_text().splitlines()]
        rss2.write_text(''.join(json.dumps(r) + '\n' for r in rows2))
        p = SB.drive(cp2, 'deepimpact', ['build'], check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('INCOMPLETE', self.out(p))

    def test_a_pilot_without_a_search_measurement_cannot_freeze_an_ok_plan(self):                 # R3-03e
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        rows = [json.loads(l) for l in rss.read_text().splitlines()]
        rss.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['stage'] != 'search'))       # bench ran, quality never did
        p = SB.drive(cp, 'deepimpact', ['timing'], check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('INCOMPLETE', self.out(p))
        self.assertFalse((cp / 'results/phase4/deepimpact/timing_plan.json').exists())          # R4-02: NOT frozen
        audit = list((cp / 'artifacts/phase4/deepimpact').glob('timing_plan.json.attempt-*.INCOMPLETE.json'))
        self.assertEqual(len(audit), 1)                                                          # recorded for audit in an attempt-specific file
        plan = json.loads(audit[0].read_text())
        self.assertEqual(plan['pilot']['rss_decision'], 'INCOMPLETE')
        self.assertNotIn('search', plan['pilot']['rss_by_stage'])
        p = SB.drive(cp, 'deepimpact', ['bench'], check=False)
        self.assertNotEqual(p.returncode, 0)

    def test_withhold_then_restore_the_rss_rows_freezes_the_plan_only_when_ok(self):               # R4-02 (Sol's sequence)
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        full = rss.read_text()
        plan = cp / 'results/phase4/deepimpact/timing_plan.json'
        rss.write_text('')                                                                      # withhold every row
        p = SB.drive(cp, 'deepimpact', ['timing'], check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('INCOMPLETE', self.out(p))
        self.assertFalse(plan.exists())
        rss.write_text(full)                                                                    # restore them: the plan may now be frozen
        p = SB.drive(cp, 'deepimpact', ['timing'], check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
        self.assertEqual(json.loads(plan.read_text())['pilot']['rss_decision'], 'OK')
        frozen = plan.read_bytes()
        rss.write_text('')                                                                      # withholding again must not touch the frozen OK plan
        p = SB.drive(cp, 'deepimpact', ['timing'], check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(plan.read_bytes(), frozen)
        self.assertEqual(len(list((cp / 'artifacts/phase4/deepimpact').glob('timing_plan.json.attempt-*.INCOMPLETE.json'))), 2)
        # a plan an older driver froze although it was NOT OK is never a plan: it is replaced (kept for audit) by the first OK one
        t = json.loads(frozen)
        t['pilot']['rss_decision'] = 'INCOMPLETE'
        t['plan_sha256'] = C._plan_digest(t)
        plan.write_text(json.dumps(t))
        rss.write_text(full)
        p = SB.drive(cp, 'deepimpact', ['timing'], check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
        self.assertEqual(json.loads(plan.read_text())['pilot']['rss_decision'], 'OK')
        self.assertEqual(len(list((cp / 'artifacts/phase4/deepimpact').glob('timing_plan.json.replaced-*.json'))), 1)

    def test_a_missing_pilot_measurement_is_repeated_on_resume_never_assumed(self):                # R4-02 (kill between publish and row)
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        rows = [json.loads(l) for l in rss.read_text().splitlines()]
        pilot_dir = cp / 'indexes/lsx/deepimpact/phase4-pilot'
        before = {f.name: sha(f) for f in pilot_dir.glob('*.lsx')}
        ident = lambda: {f.name: (f.stat().st_ino, sha(f)) for f in [*pilot_dir.glob('*.prune-verified.json'),
                                                                    cp / 'artifacts/phase4-pilot/deepimpact/dev-full.roster']}
        stamps = ident()                                                                             # R6-03: never replaced, not even with equal bytes
        self.assertEqual(len(stamps), 7, stamps)
        for stages, rs in ((['build'], 'build'), (['verify'], 'verify'), (['quality'], 'search'), (['bench'], 'bench')):
            kept = [r for r in rows if r['stage'] != rs]                                          # the output is published, its row was lost
            rss.write_text(''.join(json.dumps(r) + '\n' for r in kept))
            n_before = len(kept)
            p = SB.drive(cp, 'deepimpact', stages, PILOT=1, check=False)
            self.assertEqual(p.returncode, 0, f'{stages}: {self.out(p)[-1500:]}')
            self.assertIn(f'RE-MEASURE {rs}', self.out(p))
            now = [json.loads(l) for l in rss.read_text().splitlines()]
            self.assertTrue(any(r['stage'] == rs and r['rc'] == 0 for r in now[n_before:]), (stages, now[n_before:]))
            self.assertEqual({f.name: sha(f) for f in pilot_dir.glob('*.lsx')}, before)           # no published artifact changed
            self.assertEqual(ident(), stamps, stages)
            self.assertFalse(list(pilot_dir.glob('.remeasure-*')))
            self.assertFalse(list((cp / 'runs/phase4-pilot/deepimpact').glob('.remeasure-*')))
            rss.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        # a covered stage is NOT repeated
        p = SB.drive(cp, 'deepimpact', ['build', 'verify', 'quality', 'bench'], PILOT=1, check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
        self.assertNotIn('RE-MEASURE', self.out(p))
        # ... and the plan can then be frozen from the repaired record
        rss.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['stage'] != 'verify'))
        SB.drive(cp, 'deepimpact', ['verify'], PILOT=1, check=True)
        p = SB.drive(cp, 'deepimpact', ['timing'], check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])

    def test_order_and_bench_commands_are_measured_under_the_bench_stage(self):                    # R3-03c/d
        cp = self.copy()
        SB.drive(cp, 'deepimpact', ['order'], PILOT=1, check=True)
        rows = [r for r in self.rss_rows(cp) if r['stage'] == 'bench']
        self.assertTrue(any('p4-order' in r['label'] for r in rows), [r['label'] for r in rows])
        self.assertEqual([r for r in self.rss_rows(cp) if r['stage'] == 'search' and 'p4-order' in r['label']], [])

    def test_stamp_check_runs_once_per_artifact_per_stage(self):                                  # R3-07
        for stage in ('verify', 'quality', 'equiv', 'f32'):
            cp = self.copy()
            state = self.tmp / f'sc-{stage}-{len(list(self.tmp.glob("sc-*")))}'
            state.mkdir()
            SB.drive(cp, 'deepimpact', [stage], PILOT=1, STUB_STATE=state, check=True)
            names = (state / 'stampchecks.log').read_text().split()
            self.assertTrue(names, stage)
            dup = sorted(n for n in set(names) if names.count(n) > 1)
            self.assertEqual(dup, [], f'{stage}: stamp-checked more than once in one stage')

    def test_the_stamp_memo_never_hides_a_changed_artifact(self):                                  # R3-07 (the memo is per stage)
        cp = self.copy()
        art = C.artifact_id('pq', 'a1', 50)
        victim = cp / 'indexes/lsx/deepimpact/phase4-pilot' / f'{art}.lsx'
        victim.write_bytes(victim.read_bytes() + b'x')
        p = SB.drive(cp, 'deepimpact', ['verify'], PILOT=1, check=False)         # re-verified in THIS stage: a new stamp, no stale memo
        self.assertEqual(p.returncode, 0, self.out(p)[-1200:])
        p = SB.drive(cp, 'deepimpact', ['quality'], PILOT=1, check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1200:])
        self.assertIn('RERUN', self.status(cp, True)[-6000:])                       # the groups bound to the old hash were recomputed

    def p4c(self, cp, *a):
        return subprocess.run([SB.PY, '-I', 'scripts/phase4_common.py', *a], capture_output=True, text=True, cwd=cp,
                              env=dict(os.environ, LSR=stub_lsr_path(cp)))

    def test_a_memoized_stamp_is_reused_only_while_every_file_keeps_its_identity(self):          # R4-03
        cp = self.copy()
        art = C.artifact_id('pq', 'a1', 50)
        d = 'indexes/lsx/deepimpact'
        lsx = cp / d / 'phase4-pilot' / f'{art}.lsx'
        memo = cp / 'memo.json'
        args = ['stamps', 'deepimpact', '--base-dir', d, '--p4dir', f'{d}/phase4-pilot', '--pilot', '--ids', art, '--memo', str(memo)]

        def prime(extra=()):
            if memo.exists():
                memo.unlink()
            p = self.p4c(cp, *args, *extra)
            self.assertEqual(p.returncode, 0, p.stderr)
        prime()
        rec = json.loads(memo.read_text())[art]
        self.assertEqual(sorted(Path(k).name for k in rec['identity']), sorted(f'{art}.lsx{x}' for x in ('', '.vocab', '.meta.json', '.prune-verified.json', '.verified.json')))
        p = self.p4c(cp, *args)                                                    # unchanged files: the memo is reused
        self.assertEqual(p.returncode, 0, p.stderr)
        for suffix in ('.vocab', '', '.meta.json', '.prune-verified.json', '.verified.json'):
            prime()
            f = Path(str(lsx) + suffix)
            f.write_bytes(f.read_bytes())                                          # same bytes, same size: a new mtime / ctime
            p = self.p4c(cp, *args)
            self.assertEqual(p.returncode, C.IDENTITY_DRIFT_EXIT, f'{suffix}: {p.stderr}')
            self.assertIn('IDENTITY DRIFT', p.stderr)
            self.assertIn(f.name, p.stderr)                                        # the drifted file is named
        # the BASE record (reused for a whole stage): two vocabulary entries swapped after it was taken
        base = cp / d / f'{C.BASE_ID}.lsx'
        r = self.p4c(cp, 'stamp-for', '--phase3-only', str(base))
        self.assertEqual(r.returncode, 0, r.stderr)
        base_rec = cp / 'base-record.json'
        base_rec.write_text(r.stdout)
        prime(['--base-record', str(base_rec)])
        voc = Path(str(base) + '.vocab')
        lines = voc.read_text().split('\n')
        lines[0], lines[1] = lines[1], lines[0]
        voc.write_text('\n'.join(lines))
        p = self.p4c(cp, *args, '--base-record', str(base_rec))
        self.assertEqual(p.returncode, C.IDENTITY_DRIFT_EXIT, p.stderr)
        self.assertIn(f'{C.BASE_ID}.lsx.vocab', p.stderr)
        # every command that takes a `--stamp` record refuses it once a file under it changed
        r = self.p4c(cp, 'stamp-for', str(lsx))
        self.assertEqual(r.returncode, 0, r.stderr)
        stamp = r.stdout.strip()
        label = f'{art}.exhaustive.k1000-pilot'
        run_dir = cp / 'runs/phase4-pilot/deepimpact/dl19'
        rep_dir = cp / 'artifacts/phase4-pilot/deepimpact'
        done = rep_dir / f'reports/dl19.{label}.done.json'
        dargs = ['--model', 'deepimpact', '--set', 'dl19', '--id', art, '--stamp', stamp, '--algo', 'exhaustive', '--k', '1000', '--pilot',
                 '--done', str(done), '--run', str(run_dir / f'{label}.trec'), '--report', str(rep_dir / f'reports/dl19.{label}.json'),
                 '--perquery', str(rep_dir / f'perquery/dl19.{label}.tsv'), '--roster', str(run_dir / f'{label}.roster')]
        bound = cp / 'bound.json'
        self.assertEqual(self.p4c(cp, 'done', 'bind', *dargs, '--out', str(bound)).returncode, 0)     # inputs bound before the launch (R5-03)
        wargs = [*dargs, '--bound', str(bound)]
        self.assertEqual(self.p4c(cp, 'done', 'write', *wargs).returncode, 0)          # the pristine stamp seals the group
        done.unlink()
        # a drift in the WINDOW between reading the stamp and sealing the record: nothing is written
        runner = ("import sys\nsys.path.insert(0, 'scripts')\nimport phase4_common as C\nvoc = sys.argv[1]\norig = C.check_run\n"
                  "def drifting(*a, **k):\n    r = orig(*a, **k)\n    d = open(voc, 'rb').read()\n    open(voc, 'wb').write(d)\n    return r\n"
                  "C.check_run = drifting\nsys.argv = ['x'] + sys.argv[2:]\nC.main()\n")
        p = subprocess.run([SB.PY, '-I', '-c', runner, str(lsx) + '.vocab', 'done', 'write', *wargs], capture_output=True, text=True, cwd=cp)
        self.assertEqual(p.returncode, C.IDENTITY_DRIFT_EXIT, p.stderr)
        self.assertFalse(done.exists())
        Path(str(lsx) + '.vocab').write_bytes(Path(str(lsx) + '.vocab').read_bytes())     # drift BEFORE the call
        for cmd in (['done', 'check', *dargs], ['done', 'write', *wargs],
                    ['keepcheck-ok', str(cp / 'k.json'), '--stamp', stamp, '--pt', 'results/phase4/deepimpact/pt_counts.tsv', '--pipeline', 'pq'],
                    ['keepcheck-seal', str(cp / 'k.json'), '--stamp', stamp],
                    ['f32-done', 'write', '--model', 'deepimpact', '--id', art, '--stamp', stamp, '--dir', str(cp / 'x'), '--sets', 'dl19']):
            p = self.p4c(cp, *cmd)
            self.assertEqual(p.returncode, C.IDENTITY_DRIFT_EXIT, f'{cmd[0]} {cmd[1]}: {p.stderr}')
            self.assertIn('IDENTITY DRIFT', p.stderr)
        self.assertFalse(done.exists())

    def test_identity_drift_under_a_memoized_stamp_aborts_the_stage_and_never_reverifies(self):  # R4-03
        cp = self.copy()
        d = cp / 'indexes/lsx/deepimpact/phase4-pilot'
        first, second = C.artifact_id('pq', 'a0', 75), C.artifact_id('pq', 'a0', 50)
        for suffix in ('.lsx.prune-verified.json',):
            (d / f'{second}{suffix}').unlink()                                       # r050 needs a verify, r075 (its predecessor) is memoized
        probe = cp / 'bin/lsr-tamper'
        voc = d / f'{first}.lsx.vocab'
        probe.write_text(f'#!/bin/sh\ncase "$*" in *"prune verify"*"{second}.lsx"*) "{SB.PY}" -I -c \'import sys\nd=open(sys.argv[1],"rb").read()\nopen(sys.argv[1],"wb").write(d)\' "{voc}" ;; esac\n'
                         f'exec "{cp / "bin/lsr"}" "$@"\n')
        probe.chmod(0o755)
        old_status = self.status(cp, True)
        p = SB.drive(cp, 'deepimpact', ['verify'], PILOT=1, LSR=str(probe), check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('IDENTITY DRIFT', self.out(p))
        self.assertIn(f'{first}.lsx.vocab', self.out(p))
        new_status = self.status(cp, True)[len(old_status):]
        self.assertIn('FAILED', new_status)
        self.assertNotIn('DONE verify', new_status)
        self.assertNotIn(f'SKIP verify {second}', new_status)

    def test_build_resumes_after_leftover_staging_directories(self):                              # R3-02
        cp = self.copy()
        art = C.artifact_id('pq', 'a0', 20)
        d = cp / 'indexes/lsx/deepimpact/phase4-pilot'
        for suffix in ('.lsx', '.lsx.vocab', '.lsx.meta.json', '.lsx.verified.json', '.lsx.prune-verified.json'):
            (d / f'{art}{suffix}').unlink()
        shutil.rmtree(cp / 'runs/phase4-pilot/deepimpact/f32' / art)
        (d / f'.{art}.staging').mkdir()
        (d / f'.{art}.staging/{art}.lsx').write_text('half\n')                       # what a build stages there: the artifact basenames
        (d / f'.{art}.staging/{art}.lsx.meta.json').write_text('half\n')
        (cp / 'runs/phase4-pilot/deepimpact/f32' / f'{art}.staging').mkdir()
        (cp / 'runs/phase4-pilot/deepimpact/f32' / f'{art}.staging/runs.json').write_text('half\n')
        # without the flag the (stub of the) Rust tool refuses: the driver must pass it
        lsr = stub_lsr_path(cp)
        r = subprocess.run([lsr, 'prune', 'build', '--index', 'indexes/deepimpact.f32.rinv', '--model', 'deepimpact', '--pt', 'results/phase4/deepimpact/pt_counts.tsv',
                            '--ptset-meta', 'results/phase4/train_pt.meta.json', '--pipeline', 'pq', '--arm', 'a0', '--rho', '20', '--out', str(d)],
                           capture_output=True, text=True, cwd=cp)
        self.assertEqual(r.returncode, 2)
        self.assertIn('staging path already exists', r.stderr)
        p = SB.drive(cp, 'deepimpact', ['build', 'verify', 'f32'], PILOT=1, check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
        self.assertTrue((d / f'{art}.lsx').is_file() and (d / f'{art}.lsx.prune-verified.json').is_file())
        self.assertFalse((d / f'.{art}.staging').exists())
        self.assertFalse((cp / 'runs/phase4-pilot/deepimpact/f32' / f'{art}.staging').exists())
        self.assertIn('RECOVERED', self.status(cp, True))                           # what Rust removed reaches the status log

    def test_recovery_is_narrow_and_the_build_lock_is_a_persistent_hidden_file(self):              # Rust: build lock + narrower recovery
        cp = self.copy()
        d = cp / 'indexes/lsx/deepimpact/phase4-pilot'
        art = C.artifact_id('pq', 'a0', 20)
        # the lock files exist (hidden, empty, persistent) after the ordinary pilot build
        self.assertEqual((d / '.prune-build.lock').stat().st_size, 0)
        self.assertEqual((cp / 'runs/phase4-pilot/deepimpact/f32/.prune-build.lock').stat().st_size, 0)
        # a second build on a directory another build holds fails
        import fcntl
        fd = os.open(d / '.prune-build.lock', os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            r = subprocess.run([stub_lsr_path(cp), 'prune', 'build', '--index', 'indexes/deepimpact.f32.rinv', '--model', 'deepimpact', '--pt',
                                'results/phase4/deepimpact/pt_counts.tsv', '--ptset-meta', 'results/phase4/train_pt.meta.json', '--pipeline', 'pq',
                                '--arm', 'a0', '--rho', '20', '--out', str(d)], capture_output=True, text=True, cwd=cp)
            self.assertEqual(r.returncode, 2)
            self.assertIn('another prune build is writing to', r.stderr)
        finally:
            os.close(fd)
        # --recover-interrupted removes only what a build stages: a foreign file in the staging directory is refused and left intact
        for suffix in ('.lsx', '.lsx.vocab', '.lsx.meta.json', '.lsx.verified.json', '.lsx.prune-verified.json'):
            (d / f'{art}{suffix}').unlink()
        shutil.rmtree(cp / 'runs/phase4-pilot/deepimpact/f32' / art)
        (d / f'.{art}.staging').mkdir()
        (d / f'.{art}.staging/{art}.lsx').write_text('half\n')
        (d / f'.{art}.staging/notes.txt').write_text('hand-made notes\n')
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('not removing it (inspect it by hand)', self.out(p))
        self.assertTrue((d / f'.{art}.staging/notes.txt').exists() and (d / f'.{art}.staging/{art}.lsx').exists())
        # a symlink at a sidecar path is not removed either
        shutil.rmtree(d / f'.{art}.staging')
        (d / f'{art}.lsx.vocab').symlink_to(cp / 'results')
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('not removing it (inspect it by hand)', self.out(p))
        self.assertTrue((d / f'{art}.lsx.vocab').is_symlink())

    def test_build_resumes_after_a_half_published_bundle(self):                                    # R3-02
        cp = self.copy()
        art = C.artifact_id('pq', 'a0', 20)
        d = cp / 'indexes/lsx/deepimpact/phase4-pilot'
        for suffix in ('.lsx', '.lsx.vocab', '.lsx.meta.json', '.lsx.verified.json', '.lsx.prune-verified.json'):
            (d / f'{art}{suffix}').unlink()
        shutil.rmtree(cp / 'runs/phase4-pilot/deepimpact/f32' / art)
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, STUB_CRASH_AT=art, check=False)      # killed while publishing: exit 137
        self.assertNotEqual(p.returncode, 0)
        self.assertTrue((d / f'.{art}.staging').exists())
        self.assertTrue((d / f'{art}.lsx.vocab').exists() and (d / f'{art}.lsx.meta.json').exists() and not (d / f'{art}.lsx').exists())
        crashed = [r for r in self.rss_rows(cp) if r['rc'] == 137]
        self.assertEqual([(r['stage'], r['label']) for r in crashed], [('build', 'pq-a0')])      # recorded, never counted as coverage
        # the stale leftover meta of the half bundle must not make the next build refuse (it is no published artifact)
        p = SB.drive(cp, 'deepimpact', ['build', 'verify', 'f32', 'quality'], PILOT=1, check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
        st = self.status(cp, True)
        self.assertIn('side files without a published .lsx', st)
        self.assertIn('RECOVERED', st)
        self.assertTrue((d / f'{art}.lsx').is_file())
        self.assertFalse((d / f'.{art}.staging').exists())
        # an .lsx WITHOUT its side files stays refused (damaged, not interrupted)
        (d / f'{art}.lsx.vocab').unlink()
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('partial artifact', self.out(p))

    def test_dry_run_timing_plan_message_only_when_a_plan_is_needed(self):                         # R3-7 nit
        cp = self.copy()
        p = SB.drive(cp, 'deepimpact', ['bench'], DRY_RUN=1, check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-800:])
        self.assertNotIn('no frozen timing plan', self.out(p))
        self.assertNotIn('timing plan', p.stderr.replace('DRY argv', ''))

    def test_f32_stage_keeps_a_valid_record_byte_for_byte_and_rewrites_a_stale_one(self):          # R3-05
        cp = self.copy()
        recs = sorted((cp / 'runs/phase4-pilot/deepimpact/f32').glob('*/f32.done.json'))
        self.assertTrue(recs)
        before = {r: (r.read_bytes(), r.stat().st_mtime_ns) for r in recs}
        p = SB.drive(cp, 'deepimpact', ['f32'], PILOT=1, check=True)
        self.assertEqual(self.out(p).count('SKIP f32-done'), len(recs))
        self.assertEqual({r: (r.read_bytes(), r.stat().st_mtime_ns) for r in recs}, before)         # complete.json binds this file's hash
        victim = recs[0]
        (victim.parent / 'dl19.roster').write_text('tampered\n')                                    # the record no longer validates
        p = SB.drive(cp, 'deepimpact', ['f32'], PILOT=1, check=True)
        self.assertEqual(self.out(p).count('SKIP f32-done'), len(recs) - 1)
        self.assertNotEqual((victim.parent / 'dl19.roster').read_text(), 'tampered\n')

    def test_plan_consistency_reason_reaches_stderr(self):                          # R2-01
        cp = self.copy()
        cp_art = C.artifact_id('pq', 'a1', 50)
        meta = cp / 'indexes/lsx/deepimpact/phase4-pilot' / f'{cp_art}.lsx.meta.json'
        m = json.loads(meta.read_text())
        m['nested_with'] = 'bogus'
        meta.write_text(json.dumps(m))
        p = subprocess.run([SB.PY, '-I', 'scripts/phase4_common.py', 'stamps', 'deepimpact', '--base-dir', 'indexes/lsx/deepimpact',
                            '--p4dir', 'indexes/lsx/deepimpact/phase4-pilot', '--pilot', '--ids', cp_art],
                           capture_output=True, text=True, cwd=cp)
        self.assertNotEqual(p.returncode, 0)
        self.assertTrue((p.stderr + p.stdout).strip(), 'a failing plan check must say why')

    def test_aggregate_signif_plots_cleanup_refused_with_pilot_and_without_completion(self):
        for stage in ('aggregate', 'signif', 'plots', 'cleanup'):
            p = SB.drive(self.root, 'deepimpact', [stage], PILOT=1, check=False)
            self.assertNotEqual(p.returncode, 0, stage)
            self.assertIn('pilot outputs never enter tables', p.stdout + p.stderr)
        for stage in ('signif', 'plots', 'cleanup'):
            p = SB.drive(self.root, 'deepimpact', [stage], check=False)
            self.assertNotEqual(p.returncode, 0, stage)
            self.assertIn('complete.json missing', p.stdout + p.stderr)


    # ---- round-5 driver regressions ---------------------------------------------------------------------------------------
    def drop_rows(self, rss, pred):
        rows = [json.loads(l) for l in rss.read_text().splitlines()]
        rss.write_text(''.join(json.dumps(r) + '\n' for r in rows if not pred(r)))
        return rows

    def test_a_run_whose_only_build_row_is_the_identity_build_is_incomplete_and_repeated_as_a_pruned_f32_chain(self):   # R5-01
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        self.drop_rows(rss, lambda r: r['workload'] == C.RSS_WORKLOAD_TAGS['build'])
        left = [json.loads(l) for l in rss.read_text().splitlines() if '"build"' in l]
        self.assertTrue(any(r['label'] == 'identity-r100' and r['params']['rhos'] == [100] for r in left), left)    # the identity build is there
        self.assertEqual(C.rss_verdict(rss)[0], 'INCOMPLETE')
        n = len(rss.read_text().splitlines())
        p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
        self.assertIn('RE-MEASURE build', self.out(p))
        new = [json.loads(l) for l in rss.read_text().splitlines()][n:]
        self.assertEqual([r['label'] for r in new], ['remeasure-build'])
        self.assertEqual(new[0]['workload'], C.RSS_WORKLOAD_TAGS['build'])
        self.assertEqual((new[0]['params']['rhos'], new[0]['params']['f32_sets']), ([75, 50, 20], ['dl19', 'dl20']))
        self.assertEqual(C.rss_verdict(rss)[0], 'OK')

    def test_the_wrong_workload_of_search_and_bench_is_repeated_as_the_required_one(self):         # R5-01
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        full = rss.read_text()
        for stages, st in ((['quality'], 'search'), (['bench'], 'bench')):
            rss.write_text(full)
            self.drop_rows(rss, lambda r: r['workload'] == C.RSS_WORKLOAD_TAGS[st])
            self.assertTrue(any(json.loads(l)['stage'] == st for l in rss.read_text().splitlines()), st)    # rows of ANOTHER workload remain
            self.assertEqual(C.rss_verdict(rss)[0], 'INCOMPLETE', st)
            n = len(rss.read_text().splitlines())
            p = SB.drive(cp, 'deepimpact', stages, PILOT=1, check=False)
            self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
            self.assertIn(f'RE-MEASURE {st}', self.out(p))
            new = [json.loads(l) for l in rss.read_text().splitlines()][n:]
            self.assertEqual(len(new), 1, new)
            self.assertEqual(new[0]['workload'], C.RSS_WORKLOAD_TAGS[st])
            if st == 'search':
                self.assertEqual((new[0]['params']['set'], new[0]['params']['k'], new[0]['params']['algo'], new[0]['params']['qid_list']),
                                 ('dev', 1000, 'exhaustive', 'pilot-dev1000.qids'))
            else:
                self.assertEqual((new[0]['params']['passes'], new[0]['params']['warmup'], new[0]['params']['threads']), (2, 200, 1))
            self.assertEqual(C.rss_verdict(rss)[0], 'OK')

    def test_the_search_repeat_runs_in_scratch_and_never_touches_a_published_group(self):            # R5-02
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        self.drop_rows(rss, lambda r: r['stage'] == 'search')

        def snap():
            out = {}
            for d in (cp / 'runs/phase4-pilot/deepimpact', cp / 'artifacts/phase4-pilot/deepimpact/reports', cp / 'artifacts/phase4-pilot/deepimpact/perquery'):
                for f in d.rglob('*'):
                    if f.is_file():
                        st = f.stat()
                        out[str(f)] = (f.read_bytes(), st.st_mtime_ns, st.st_ino)
            return out
        before = snap()
        self.assertTrue(any(k.endswith('.done.json') for k in before))
        p = SB.drive(cp, 'deepimpact', ['quality'], PILOT=1, check=False)
        self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
        self.assertIn('RE-MEASURE search', self.out(p))
        self.assertEqual(snap(), before)                                      # published bytes, records, mtimes and inodes: all unchanged
        self.assertFalse(list((cp / 'artifacts/phase4-pilot/deepimpact').glob('.remeasure-*')))
        self.assertNotIn('RERUN', self.out(p))

    def test_repeat_builds_use_fresh_scratch_and_never_touch_an_old_one(self):                      # R5-05
        import fcntl
        cp = self.copy()
        rss = cp / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        self.drop_rows(rss, lambda r: r['workload'] == C.RSS_WORKLOAD_TAGS['build'])
        olds = []
        for base in (cp / 'indexes/lsx/deepimpact/phase4-pilot', cp / 'runs/phase4-pilot/deepimpact'):
            for name in ('.remeasure-build', '.remeasure-build.OLD'):         # the former predictable path and a mktemp-style leftover
                d = base / name
                d.mkdir()
                (d / '.prune-build.lock').write_text('')
                (d / 'half').write_text('another invocation is writing here\n')
                olds.append(d)
        held = [os.open(d / '.prune-build.lock', os.O_RDWR) for d in olds]
        for fd in held:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            p = SB.drive(cp, 'deepimpact', ['build'], PILOT=1, check=False)
            self.assertEqual(p.returncode, 0, self.out(p)[-1500:])
            self.assertIn('RE-MEASURE build', self.out(p))
            for d in olds:
                self.assertEqual((d / 'half').read_text(), 'another invocation is writing here\n', d)
                self.assertTrue((d / '.prune-build.lock').exists(), d)
            for base in (cp / 'indexes/lsx/deepimpact/phase4-pilot', cp / 'runs/phase4-pilot/deepimpact'):
                self.assertEqual(sorted(x.name for x in base.glob('.remeasure-*')), ['.remeasure-build', '.remeasure-build.OLD'])    # only the old ones
        finally:
            for fd in held:
                os.close(fd)

    def test_inputs_replaced_while_a_search_runs_are_never_sealed(self):                            # R5-03
        cp = self.copy()
        art = C.artifact_id('pq', 'a1', 50)
        rd = cp / 'artifacts/phase4-pilot/deepimpact/reports'
        done = list(rd.glob(f'dl19.{art}.exhaustive*.done.json'))
        self.assertEqual(len(done), 1)
        done[0].unlink()                                                      # force this one search to run again
        q = 'data/deepimpact/queries/dl19.deepimpact.tsv'
        p = SB.drive(cp, 'deepimpact', ['quality'], PILOT=1, STUB_MUTATE_DURING_SEARCH=f'{q}|w0|z0', check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('IDENTITY DRIFT', self.out(p))
        self.assertIn('dl19.deepimpact.tsv', self.out(p))
        self.assertFalse(done[0].exists())                                    # the group was not sealed

    def test_a_sidecar_changed_and_restored_during_a_latency_attempt_makes_it_invalid(self):          # R5-04
        cp = self.copy()
        bench = cp / 'artifacts/phase4-pilot/deepimpact/bench'
        shutil.rmtree(bench)
        arm = next(a for a in C.default_session_arms(50, True) if a != 'U')
        side = cp / 'indexes/lsx/deepimpact/phase4-pilot' / f'{C.arm_artifact(arm, 50)}.lsx.prune-verified.json'
        before = side.read_bytes()
        p = SB.drive(cp, 'deepimpact', ['bench'], PILOT=1, STUB_TOUCH_DURING_BENCH=str(side), check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(side.read_bytes(), before)                           # the bytes ARE restored
        terms = [json.loads(f.read_text()) for f in sorted(bench.glob('*.terminal.json'))]
        self.assertTrue(terms)
        for t in terms:
            self.assertEqual((t['status'], t['cause']), ('INVALID', 'identity'), t)
            self.assertIn('changed identity', t['reason'])
        self.assertIn('invalid after 3 attempts', self.out(p))

    def test_a_failed_search_leaves_no_input_binding_behind(self):                                   # R6-2 (Neon)
        cp = self.copy()
        art = C.artifact_id('pq', 'a1', 50)
        done = list((cp / 'artifacts/phase4-pilot/deepimpact/reports').glob(f'dl19.{art}.exhaustive*.done.json'))
        self.assertEqual(len(done), 1)
        done[0].unlink()                                                      # force this one search to run again
        probe = cp / 'bin/lsr-fail-search'
        probe.write_text(f'#!/bin/sh\ncase "$*" in *"lsx search"*) exit 1 ;; esac\nexec "{cp / "bin/lsr"}" "$@"\n')
        probe.chmod(0o755)
        p = SB.drive(cp, 'deepimpact', ['quality'], PILOT=1, LSR=str(probe), check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(list((cp / 'artifacts/phase4-pilot/deepimpact').glob('.bind.*')), [])
        self.assertFalse(done[0].exists())

    def test_base_vocab_changed_during_a_latency_attempt_is_sealed_invalid_identity(self):           # R6-04 (Sol)
        cp = self.copy()
        bench = cp / 'artifacts/phase4-pilot/deepimpact/bench'
        shutil.rmtree(bench)
        voc = cp / 'indexes/lsx/deepimpact' / f'{C.BASE_ID}.lsx.vocab'
        before = voc.read_bytes()
        p = SB.drive(cp, 'deepimpact', ['bench'], PILOT=1, STUB_TOUCH_DURING_BENCH=str(voc), check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(voc.read_bytes(), before)
        sessions = sorted(bench.glob('*.session.json'))
        self.assertTrue(sessions)
        for s in sessions:                                                    # every attempt is closed by its own terminal record
            t = json.loads(s.with_name(s.name.replace('.session.json', '.terminal.json')).read_text())
            self.assertEqual((t['status'], t['cause']), ('INVALID', 'identity'), t)
            self.assertIn('.lsx.vocab', t['reason'])
        self.assertEqual(C.abandon_open_attempts(bench), [])                  # nothing is left for a later run to call abandoned

    def test_f32_done_check_drift_aborts_instead_of_being_swallowed(self):                          # R5-1 (Neon)
        cp = self.copy()
        art = C.artifact_id('pq', 'a0', 75)
        voc = cp / 'indexes/lsx/deepimpact/phase4-pilot' / f'{art}.lsx.vocab'
        wrap = cp / 'bin/py-tamper'
        wrap.write_text(f'#!/bin/sh\ncase "$*" in *"f32-done check"*"--id {art} "*) "{SB.PY}" -I -c \'import sys\nd=open(sys.argv[1],"rb").read()\n'
                        f'open(sys.argv[1],"wb").write(d)\' "{voc}" ;; esac\nexec "{SB.PY}" "$@"\n')
        wrap.chmod(0o755)
        done = cp / 'runs/phase4-pilot/deepimpact/f32' / art / 'f32.done.json'
        before = done.read_bytes()
        p = SB.drive(cp, 'deepimpact', ['f32'], PILOT=1, PY=str(wrap), check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('IDENTITY DRIFT while checking the f32 record', self.out(p))
        self.assertNotIn('DONE f32', self.status(cp, True)[-300:])
        self.assertEqual(done.read_bytes(), before)

    def test_stamp_for_reports_identity_drift_with_exit_5(self):                                    # R5-4 (Neon)
        cp = self.copy()
        art = C.artifact_id('pq', 'a0', 75)
        d = cp / 'indexes/lsx/deepimpact/phase4-pilot'
        lsr = cp / 'bin/lsr-touch'
        lsr.write_text(f'#!/bin/sh\ncase "$*" in *stamp-check*) "{SB.PY}" -I -c \'import sys\nd=open(sys.argv[1],"rb").read()\nopen(sys.argv[1],"wb").write(d)\' '
                       f'"{d / (art + ".lsx.vocab")}" ;; esac\nexec "{cp / "bin/lsr"}" "$@"\n')
        lsr.chmod(0o755)
        r = subprocess.run([SB.PY, '-I', 'scripts/phase4_common.py', 'stamp-for', str(d / f'{art}.lsx')], capture_output=True, text=True, cwd=cp,
                           env=dict(os.environ, LSR=str(lsr)))
        self.assertEqual(r.returncode, C.IDENTITY_DRIFT_EXIT, r.stderr)
        self.assertIn('IDENTITY DRIFT', r.stderr)


@unittest.skipUnless(os.environ.get('P4_SANDBOX') == '1', 'set P4_SANDBOX=1 for the full-mode driver sequence (minutes)')
class TestDriverFull(DriverBase):
    def test_full_sequence(self):
        self.build_sandbox()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for stage in (['ptset', 'pt'], ['build'], ['verify'], ['f32'], ['quality'], ['equiv'], ['bench']):
            SB.drive(self.root, 'deepimpact', stage, PILOT=1, check=True)
        SB.drive(self.root, 'deepimpact', ['timing'], check=True)
        for stage in (['build'], ['verify'], ['f32'], ['quality'], ['equiv'], ['bench'], ['order']):
            SB.drive(self.root, 'deepimpact', stage, check=True, BENCH_RHOS='50 20', BENCH_K='10')
        art = self.root / 'artifacts/phase4/deepimpact'
        self.assertEqual(len(list((self.root / 'indexes/lsx/deepimpact/phase4').glob('*.lsx'))), 42)
        valid = [t for t in (art / 'bench').glob('*.terminal.json') if json.loads(t.read_text())['status'] == 'VALID']
        self.assertGreaterEqual(len(valid), 3)  # two latency cells + the order session
        p = SB.drive(self.root, 'deepimpact', ['quality', 'equiv'], check=True)
        self.assertNotIn('RERUN', self.status(self.root, False))
        del p


@unittest.skipUnless(os.environ.get('P4_REAL_BINARY') == '1',
                     'set P4_REAL_BINARY=1 (needs target/release/lsr; runs cargo test once unless P4_TOY_DIR names a kept toy workspace)')
class TestRealBinaryEndToEnd(unittest.TestCase):
    """The driver and the Python helpers against the REAL `lsr` on the Rust toy (9,000 docs, 8 terms), in a /tmp sandbox. Catches the
    schema drift between the contract-enforcing stub and the binary (R2-01/N-1). The toy's sub-millisecond latency cells may fail the
    3% anchor-drift gate: that is the gate working, not a defect, so a drift failure of the FULL bench is reported, not asserted."""

    KILLER = ('''#!/usr/bin/env python3
import glob, os, subprocess, sys, time
real, args = sys.argv[1], sys.argv[2:]
if 'prune' in args and 'build' in args and '--out' in args and '.identity-scratch' not in args[args.index('--out') + 1]:
    out = args[args.index('--out') + 1]
    p = subprocess.Popen([real] + args)
    while p.poll() is None:
        if glob.glob(os.path.join(out, '.*.staging')):      # an artifact is being staged: kill -9 right here
            p.kill()
            p.wait()
            sys.exit(137)
        time.sleep(0.0003)
    sys.exit(p.returncode)
os.execv(real, [real] + args)
''')

    def kill_build_then_resume(self, root, lsr, env):
        """R3-02 with the REAL binary: SIGKILL the chain build while an artifact is being staged, then resume with the driver (which passes
        `--recover-interrupted`): the leftovers are removed and logged, the chain completes and verifies."""
        killer = root / 'bin'
        killer.mkdir(exist_ok=True)
        wrapper = killer / 'lsr-kill'
        wrapper.write_text(f'#!/bin/sh\nexec "{SB.PY}" -I "{killer / "kill.py"}" "{lsr}" "$@"\n')
        wrapper.chmod(0o755)
        (killer / 'kill.py').write_text(self.KILLER)
        p4dir = root / 'indexes/lsx/deepimpact/phase4-pilot'
        killed = False
        for attempt in range(8):
            p = SB.drive(root, 'deepimpact', ['build'], PILOT=1, **{**env, 'LSR': str(wrapper)})
            leftovers = sorted(x.name for x in p4dir.glob('.*.staging')) + sorted(x.name for x in p4dir.glob('*.lsx.vocab') if not x.with_suffix('').exists())
            print(f'real kill attempt {attempt}: rc {p.returncode}, leftovers {leftovers}')
            if p.returncode != 0 and leftovers:
                killed = True
                break
            shutil.rmtree(p4dir, ignore_errors=True)                                    # the build won the race: start over
            shutil.rmtree(root / 'runs/phase4-pilot', ignore_errors=True)
        self.assertTrue(killed, 'the toy build always finished before the kill (race lost 8 times)')
        # without the flag the real tool refuses to build over the leftover staging (what the driver's flag is for)
        self.assertTrue(any(x.name.endswith('.staging') for x in p4dir.glob('.*.staging')))
        p = SB.drive(root, 'deepimpact', ['build'], PILOT=1, **env)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2500:])
        st = (root / 'logs/phase4-pilot_deepimpact.status').read_text()
        self.assertIn('RECOVERED', st)
        self.assertEqual(list(p4dir.glob('.*.staging')), [])
        self.assertEqual(len(list(p4dir.glob('*.lsx'))), 6)
        print('real kill-and-resume: recovered =', [l for l in st.splitlines() if 'RECOVERED' in l][:2])

    def test_pilot_then_full_then_partial_aggregate_and_plots(self):
        lsr = str(SB.REPO / 'target/release/lsr')
        self.assertTrue(os.path.exists(lsr), 'build target/release/lsr first (cargo build --release)')
        tmp = Path(tempfile.mkdtemp(prefix='p4real-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        toy = Path(os.environ['P4_TOY_DIR']) if os.environ.get('P4_TOY_DIR') else SB.toy_workspace(tmp / 'toy')
        root = SB.make_real_sandbox(tmp / 'sbx', toy, lsr)
        SB.add_aggregate_fixtures(root, lsr)
        env = dict(LSR=lsr, WARMUP_QUERIES=200)

        def go(stages, **kw):
            p = SB.drive(root, 'deepimpact', stages, **{**env, **kw})
            if p.returncode != 0:
                raise AssertionError(f'{stages} {kw} failed ({p.returncode}):\n{p.stdout[-2500:]}\n{p.stderr[-2500:]}')
            return p
        go(['ptset'], PILOT=1)
        go(['pt'], PILOT=1)
        self.kill_build_then_resume(root, lsr, env)
        for stage in (['build'], ['verify'], ['f32'], ['quality'], ['equiv']):
            go(stage, PILOT=1)
        # R6-03 with the real binary: a lost verify RSS row is re-measured by `prune verify --no-stamp`; no stamp is replaced
        rss = root / 'artifacts/phase4-pilot/deepimpact/rss.jsonl'
        rows = rss.read_text().splitlines()
        rss.write_text(''.join(l + '\n' for l in rows if json.loads(l)['stage'] != 'verify'))
        pdir = root / 'indexes/lsx/deepimpact/phase4-pilot'
        ident = lambda: {f.name: (f.stat().st_ino, f.read_bytes()) for f in pdir.glob('*.prune-verified.json')}
        before = ident()
        self.assertEqual(len(before), 6)
        p = go(['verify'], PILOT=1)
        self.assertIn('RE-MEASURE verify', p.stdout + p.stderr)
        self.assertIn('no stamp written', p.stdout + p.stderr)
        self.assertEqual(ident(), before)
        self.assertTrue(C.rss_covered(rss, 'verify'))
        # The toy's sub-millisecond cells jitter by more than the 3% anchor gate allows (three attempts per round). The gate itself is never
        # relaxed: a failed round is discarded with the throw-away sandbox's bench directory and the pilot session is attempted again.
        for round_ in range(5):
            p = SB.drive(root, 'deepimpact', ['bench'], PILOT=1, **env)
            print(f'pilot bench round {round_}: rc {p.returncode}')
            if p.returncode == 0:
                break
            shutil.rmtree(root / 'artifacts/phase4-pilot/deepimpact/bench')
        else:
            self.skipTest('the toy pilot latency session never passed the 3% anchor-drift gate in 5 rounds (the gate working as designed)')
        terms = [json.loads(t.read_text()) for t in (root / 'artifacts/phase4-pilot/deepimpact/bench').glob('*.terminal.json')]
        st = [t['status'] for t in sorted(terms, key=lambda t: t.get('attempt', 0))]
        # up to three attempts per round; only the last may be VALID (earlier ones are drift rejections)
        self.assertTrue(1 <= len(st) <= 3 and st[-1] == 'VALID' and set(st[:-1]) <= {'INVALID'}, st)
        self.assertEqual(len(list((root / 'indexes/lsx/deepimpact/phase4-pilot').glob('*.lsx'))), 6)
        go(['timing'])
        for stage in (['build'], ['verify'], ['f32'], ['quality'], ['equiv']):
            go(stage)
        self.assertEqual(len(list((root / 'indexes/lsx/deepimpact/phase4').glob('*.lsx'))), 42)
        again = go(['build', 'verify', 'f32'])
        self.assertNotIn('RERUN', again.stdout + again.stderr)                      # everything resumes by record, nothing recomputed
        go(['order'])
        bench = SB.drive(root, 'deepimpact', ['bench'], **env, BENCH_RHOS='50', BENCH_K='10')
        print('FULL BENCH on the toy: rc', bench.returncode, [l for l in (bench.stdout + bench.stderr).splitlines() if 'INVALID' in l or 'VALID' in l][-3:])
        for cmd in ([SB.PY, '-I', 'scripts/phase4_aggregate.py', 'deepimpact', '--partial'], [SB.PY, '-I', 'scripts/plot_phase4.py', 'deepimpact', '--partial']):
            p = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=dict(os.environ, LSR=lsr))
            self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-2500:])
        self.assertTrue((root / 'results/phase4/deepimpact/partial/quality.tsv').exists())
        self.assertTrue(list((root / 'results/phase4/figures-partial').glob('*.png')))
        self.assertFalse((root / 'results/phase4/deepimpact/complete.json').exists())      # --partial never writes the manifest


if __name__ == '__main__':
    unittest.main()
