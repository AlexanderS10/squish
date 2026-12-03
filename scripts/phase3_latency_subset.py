#!/usr/bin/env python3
"""Sample 1,000 Dev qids with seed 13; write sorted qids and provenance JSON.

Input: data/msmarco/queries.dev.small.tsv. Outputs: results/phase3/dev_latency1k.qids
and its .meta.json sidecar. Run from the repository root.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

SOURCE = Path('data/msmarco/queries.dev.small.tsv')
OUT = Path('results/phase3/dev_latency1k.qids')


def sample(qids, n=1000):
    if len(set(qids)) != len(qids) or len(qids) < n:
        raise ValueError('source must contain at least n unique qids')
    return sorted(random.Random(13).sample(qids, n))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        assert sample(['a', 'b', 'c'], 2) == sample(['a', 'b', 'c'], 2)
        assert len(sample(['a', 'b', 'c'], 2)) == 2
        print('self-test passed')
        return
    raw = SOURCE.read_bytes()
    qids = [line.split('\t', 1)[0] for line in raw.decode('utf-8').splitlines() if line]
    content = ('\n'.join(sample(qids)) + '\n').encode()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(content)
    meta = {'source': str(SOURCE), 'source_sha256': hashlib.sha256(raw).hexdigest(),
            'sha256': hashlib.sha256(content).hexdigest(), 'seed': 13, 'count': 1000}
    OUT.with_suffix(OUT.suffix + '.meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(OUT)


if __name__ == '__main__':
    main()
