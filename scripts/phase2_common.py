"""Shared helpers of the Phase 2 scripts (stdlib only).

The scripts run as `python3 -I scripts/<name>.py`, which keeps the script directory off
`sys.path`, so they load this file by path:

    import importlib.util, pathlib
    _spec = importlib.util.spec_from_file_location(
        "phase2_common", pathlib.Path(__file__).resolve().parent / "phase2_common.py")
    C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)

Layout (`<md>` = model + PHASE2_TAG, e.g. `splade` or `splade-pilot`):
  results/phase2/<md>/{configs.jsonl,manifest.json,overlap.tsv,roster.<set>.qids,...}  written by lsr
  results/phase2/<md>/{eval.tsv,eval.train.tsv,overlap.train.tsv,eval_gen.json}          by phase2_eval.py
  artifacts/phase2/<md>/perquery/<set>.overlap.tsv                                       written by lsr
  artifacts/phase2/<md>/eval/<gen>/{qrels.<set>.tsv,<set>/<id>.<metric>.tsv}             by phase2_eval.py
  results/phase2/{selected,sweep,significance}<tag>.tsv                                  one set per tag

`<gen>` is the first 16 hex digits of sha256(manifest.json || the sha256 of each original qrels
file), so cached per-query evaluations can never be mixed across sweeps or qrels versions.
"""

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import sys
from fractions import Fraction
from pathlib import Path

MODELS = ("splade", "deepimpact", "bm25")
# A tag is empty (the real sweep) or `-name`; `PHASE2_TAG=pilot` is normalized to `-pilot`.
TAG_RE = re.compile(r"^(-[A-Za-z0-9_]+)?$")
SETS = ("dev", "train", "dl19", "dl20")
EVAL_METRICS = {
    "dev": ("rr10", "recall1000"),
    "train": ("rr10", "recall1000"),
    "dl19": ("rr10", "ndcg10", "recall1000"),
    "dl20": ("rr10", "ndcg10", "recall1000"),
}
QRELS = {
    "dev": Path("data/msmarco/qrels.dev.small.tsv"),
    "train": Path("data/msmarco/qrels.train.tune5k.tsv"),
    "dl19": Path("data/trec-dl/2019qrels-pass.txt"),
    "dl20": Path("data/trec-dl/2020qrels-pass.txt"),
}
RESULTS = Path("results/phase2")
ARTIFACTS = Path("artifacts/phase2")
RUNS = Path("runs/phase2")
# Every per-query RR@10 value is 1/r (r = 1..10) or 0; the lcm scale makes sums exact integers.
RR_SCALE = 2520


def die(msg):
    sys.exit(f"ERROR: {msg}")


def normalize_tag(tag):
    """`''` -> `''`, `pilot` / `-pilot` -> `-pilot`; anything else that is not `-[A-Za-z0-9_]+` dies."""
    t = tag or ""
    if t and not t.startswith("-"):
        t = "-" + t
    if not TAG_RE.match(t):
        die(f"bad tag {tag!r}: expected empty or -[A-Za-z0-9_]+ (e.g. -pilot)")
    return t


def fix_argv(argv):
    """argparse reads `--tag -pilot` as a missing value; rewrite it to `--tag=-pilot`."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] == "--tag" and i + 1 < len(argv):
            out.append(f"--tag={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def add_tag_arg(ap):
    ap.add_argument("--tag", default=None,
                    help="PHASE2_TAG of the run (default: $PHASE2_TAG, else none); write it as "
                         "--tag=-pilot or --tag pilot")


def resolve_tag(args):
    return normalize_tag(os.environ.get("PHASE2_TAG", "") if args.tag is None else args.tag)


def split_model(md):
    """`splade-pilot` -> (`splade`, `-pilot`); validates both parts."""
    for m in MODELS:
        if md.startswith(m):
            tag = md[len(m):]
            if TAG_RE.match(tag):
                return m, tag
    die(f"bad model/tag {md!r}: expected one of {MODELS} optionally followed by -[A-Za-z0-9_]+")


def is_partial(manifest):
    return bool(manifest.get("only")) or manifest.get("max_queries") is not None


def results_dir(md):
    return RESULTS / md


def artifacts_dir(md):
    return ARTIFACTS / md


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_files(paths):
    """Digest of several files: sha256 over `name<TAB>sha256(content)` lines in sorted-name order."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda q: str(q)):
        h.update(f"{Path(p).name}\t{sha256_file(p)}\n".encode())
    return h.hexdigest()


def read_tsv(path):
    """Rows of a header + tab-separated file as dicts; a row whose field count differs from the
    header's is an error (never a silent partial dict)."""
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for n, line in enumerate(f, start=2):
            line = line.rstrip("\n")
            if line:
                fields = line.split("\t")
                if len(fields) != len(header):
                    die(f"{path}:{n}: {len(fields)} fields, expected {len(header)} ({header})")
                yield dict(zip(header, fields))


def read_perquery(path, strict=False):
    """trec_eval -q output -> ({qid: value}, all_value). Requires exactly one `all` row and no
    duplicate qid; with `strict=True` problems raise ValueError instead of exiting."""
    def bad(msg):
        if strict:
            raise ValueError(msg)
        die(msg)

    out, allv = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            try:
                v = float(p[2])
            except ValueError:
                bad(f"{path}: non-numeric value {p[2]!r} for {p[1]}")
            if not math.isfinite(v):
                bad(f"{path}: non-finite value {p[2]!r} for {p[1]}")
            if p[1] == "all":
                if allv is not None:
                    bad(f"{path}: two `all` rows")
                allv = v
            else:
                if p[1] in out:
                    bad(f"{path}: qid {p[1]} listed twice")
                out[p[1]] = v
    if allv is None:
        bad(f"{path}: no `all` row (trec_eval failed or the file is truncated)")
    return out, allv


def read_qids(path):
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip()]


def read_qrels_qids(path):
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                out.add(p[0])
    return out


def load_manifest(md):
    p = results_dir(md) / "manifest.json"
    if not p.exists():
        die(f"{p} is missing: the sweep did not finish (or this is not a sweep output)")
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("model") != md:
        die(f"{p}: manifest is for model {m.get('model')!r}, not {md!r}")
    if m.get("manifest_version") != 1:
        die(f"{p}: unsupported manifest version")
    if m.get("partial") != is_partial(m):
        die(f"{p}: `partial` disagrees with only / max_queries")
    if is_partial(m) and not split_model(md)[1]:
        die(f"{md}: this is a PARTIAL sweep (--only / --max-queries) but the directory has no "
            "PHASE2_TAG; partial outputs must be tagged (e.g. splade-pilot)")
    return m


def manifest_sha(md):
    return sha256_file(results_dir(md) / "manifest.json")


def gen_key(md):
    """The evaluation generation key (see module docs)."""
    h = hashlib.sha256()
    h.update((results_dir(md) / "manifest.json").read_bytes())
    for s in SETS:
        if not QRELS[s].exists():
            die(f"qrels file {QRELS[s]} is missing")
        h.update(f"\n{s}\t{sha256_file(QRELS[s])}".encode())
    return h.hexdigest()[:16]


def gen_dir(md):
    return artifacts_dir(md) / "eval" / gen_key(md)


def check_rosters(md, manifest, names=None):
    """Every roster file (or only those of the sets in `names`) must hash to the value recorded
    in the manifest."""
    for s in manifest["sets"]:
        if names is not None and s["name"] not in names:
            continue
        p = results_dir(md) / s["roster_file"]
        if not p.exists():
            die(f"{p} is missing")
        if sha256_file(p) != s["roster_sha256"]:
            die(f"{p} does not match the roster hash in manifest.json")


def read_eval_gen(md):
    """`eval_gen.json` written by `phase2_eval.py collect`; checks it matches the manifest."""
    p = results_dir(md) / "eval_gen.json"
    if not p.exists():
        die(f"{p} is missing: run `phase2_eval.py collect {md}` (scripts/phase2_sweep.sh does)")
    g = json.loads(p.read_text(encoding="utf-8"))
    if g["manifest_sha256"] != manifest_sha(md):
        die(f"{p} was written for a different manifest.json (stale evaluation)")
    d = artifacts_dir(md) / "eval" / g["gen"]
    if not d.is_dir():
        die(f"evaluation directory {d} is missing")
    return g, d


def verify_generation(md):
    """For scripts that may read Dev / DL data (aggregate, signif): the manifest is a finished
    sweep, every roster matches, and the evaluation generation is the one these exact manifest
    and qrels files produce. Returns (manifest, eval_gen, generation dir)."""
    m = load_manifest(md)
    if m["mode"] != "sweep":
        die(f"{md}: manifest mode is {m['mode']!r}")
    check_rosters(md, m)
    g, gd = read_eval_gen(md)
    if g["gen"] != gen_key(md):
        die(f"{md}: eval_gen.json is for generation {g['gen']} but the manifest and qrels now "
            f"hash to {gen_key(md)} (stale evaluation)")
    return m, g, gd


def valid_perquery(path, want_qids=None):
    """True iff `path` is a complete `trec_eval -q` output: exactly one `all` row, no duplicate
    qid, and (if given) exactly the expected qids."""
    try:
        per, _ = read_perquery(path, strict=True)
    except (ValueError, OSError):
        return False
    return want_qids is None or set(per) == set(want_qids)


def exact_rr(value, where):
    """Per-query RR@10 printed with 4 decimals -> integer numerator over RR_SCALE (1/r or 0)."""
    if value == 0.0:
        return 0
    for r in range(1, 11):
        if abs(value - 1.0 / r) < 5e-5:
            return RR_SCALE // r
    die(f"{where}: per-query RR@10 {value} is not 1/r for r in 1..10 (to 5e-5)")


def exact_ov(text, where):
    """Per-query overlap printed as an f64 `m/d` (d <= 10 for Overlap@10) -> numerator over RR_SCALE."""
    fr = Fraction(float(text)).limit_denominator(10)
    if abs(float(fr) - float(text)) > 1e-12:
        die(f"{where}: overlap {text} is not m/d with d <= 10")
    num = fr * RR_SCALE
    if num.denominator != 1:
        die(f"{where}: overlap {text} does not scale to an integer")
    return int(num)


def train_input_hashes(md, config_ids):
    """The sha256 of every Train input the selection uses (spec section 7 / task S5)."""
    res = results_dir(md)
    g, gd = read_eval_gen(md)
    pq = [gd / "train" / f"{c}.rr10.tsv" for c in config_ids]
    return {
        "sha_configs": sha256_file(res / "configs.jsonl"),
        "sha_manifest": sha256_file(res / "manifest.json"),
        "sha_eval_train": sha256_file(res / "eval.train.tsv"),
        "sha_overlap_train": sha256_file(res / "overlap.train.tsv"),
        "sha_train_pq_eval": sha256_files(pq),
        "sha_train_pq_overlap": sha256_file(artifacts_dir(md) / "perquery" / "train.overlap.tsv"),
    }


def write_atomic(path, text):
    """Write via a temp file named with the pid, then rename (atomic on POSIX)."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


@contextlib.contextmanager
def locked(path):
    """Exclusive advisory lock (fcntl.flock) on `<path>.lock` for a read-modify-write cycle."""
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
