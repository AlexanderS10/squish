#!/usr/bin/env python3
"""Stand-in for `/usr/bin/time -l -o FILE cmd...` (test sandbox only): runs the command and writes FILE like macOS does, with the
byte counts of FAKE_RSS_MAXRSS (default 1000000) and FAKE_RSS_FOOTPRINT (default 2000000). An EMPTY value omits that line, e.g.
FAKE_RSS_FOOTPRINT='' reproduces a `time` that prints no `peak memory footprint` (the max-RSS fallback)."""
import os
import subprocess
import sys

a = sys.argv[1:]
assert a[0] == '-l' and a[1] == '-o', a
out, cmd = a[2], a[3:]
rc = subprocess.call(cmd)
lines = ['        0.01 real         0.01 user         0.00 sys']
for var, default, label in (('FAKE_RSS_MAXRSS', '1000000', 'maximum resident set size'), ('FAKE_RSS_FOOTPRINT', '2000000', 'peak memory footprint')):
    v = os.environ.get(var, default)
    if v:
        lines.append(f'  {v}  {label}')
with open(out, 'w') as f:
    f.write('\n'.join(lines) + '\n')
sys.exit(rc)
