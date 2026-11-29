"""DeepImpact query preprocessing (clean-room port of `cleanQ` from DI4IR/SIGIR2021 src/utils2.py).

DeepImpact queries are unweighted bags of unique terms: `list(set(cleanQ(q).strip().split()))`
(src/model.py). This script writes them in the same `qid \\t space-separated terms` format as
Castorini's `topics.msmarco-passage.dev-subset.deepimpact.tsv.gz` and verifies itself against that
file on Dev Small before being trusted on TREC DL (for which no official file exists).

Python's `set` order is hash-randomized, so terms are written sorted; `lsr` treats a query as a bag.

Usage:
  python3 -I scripts/deepimpact_queries.py convert IN.tsv[.gz] OUT.tsv
  python3 -I scripts/deepimpact_queries.py verify  queries.dev.small.tsv topics...deepimpact.tsv.gz [--report R.json]
"""

import argparse
import gzip
import json
import sys

# Verbatim word list from DI4IR/SIGIR2021 src/utils2.py.
_STOPLIST_RAW = [
    "a", "about", "also", "am", "an", "and", "another", "any", "anyone", "are", "aren't", "as", "at", "be",
    "been", "being", "but", "by", "despite", "did", "didn't", "do", "does", "doesn't", "doing", "done", "don't",
    "each", "etc", "every", "everyone", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "her", "here", "here's", "hers", "herself", "he's",
    "him", "himself", "his", "however", "i", "i'd", "if", "i'll", "i'm", "in", "into", "is", "isn't", "it",
    "its", "it's", "itself", "i've", "just", "let's", "like", "lot", "may", "me", "might", "mightn't",
    "my", "myself", "no", "nor", "not", "of", "on", "onto", "or", "other", "ought", "oughtn't", "our", "ours",
    "ourselves", "out", "over", "shall", "shan't", "she", "she'd", "she'll", "she's", "since", "so", "some",
    "something", "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through",
    "tht", "to", "too", "usually", "very", "via", "was", "wasn't", "we", "we'd", "well", "we'll", "were",
    "we're", "weren't", "we've", "will", "with", "without", "won't", "would", "wouldn't", "yes", "yet", "you",
    "you'd", "you'll", "your", "you're", "yours", "yourself", "yourselves", "you've",
]
_ALNUM_SPACE = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ")
_KEEP = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.- ")
# The original strips non-alphanumerics from stopwords ("don't" -> "dont") before use.
STOPLIST = {"".join(c for c in w if c in _ALNUM_SPACE) for w in _STOPLIST_RAW}


def clean_q(s: str) -> list[str]:
    # Keep ASCII alphanumerics, '.', '-' (lowercased); everything else becomes a space.
    words = "".join(c.lower() if c in _KEEP else " " for c in s).split()
    # Dotted words: "u.s." -> "us" (all parts short) else "3.5mm" -> "3 5mm".
    out = []
    for w in words:
        if "." in w:
            parts = w.split(".")
            w = (" " if len(max(parts, key=len)) > 1 else "").join(parts)
        out.append(w)
    words = " ".join(out).split()
    # Hyphenated words: "e-mail" -> "email" (some part short) else "long-term" -> "long term".
    out = []
    for w in words:
        if "-" in w:
            parts = w.split("-")
            w = (" " if len(min(parts, key=len)) > 1 else "").join(parts)
        out.append(w)
    words = " ".join(out).split()
    return [w for w in words if w not in STOPLIST]


def query_terms(text: str) -> list[str]:
    return sorted(set(clean_q(text)))


def read_tsv(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                qid, _, text = line.partition("\t")
                yield qid, text


def convert(src, dst):
    n = empty = 0
    with open(dst, "w", encoding="utf-8") as out:
        for qid, text in read_tsv(src):
            terms = query_terms(text)
            empty += not terms
            n += 1
            out.write(f"{qid}\t{' '.join(terms)}\n")
    print(json.dumps({"input": src, "output": dst, "queries": n, "empty": empty}))


def verify(raw, reference, report=None):
    ref = {qid: sorted(set(t.split())) for qid, t in read_tsv(reference)}
    seen = set()
    matched = set()
    duplicates = 0
    mismatches = []
    for qid, text in read_tsv(raw):
        if qid not in ref:
            continue
        if qid in seen:
            duplicates += 1
            continue
        seen.add(qid)
        ours = query_terms(text)
        if ours == ref[qid]:
            matched.add(qid)
        elif len(mismatches) < 20:
            mismatches.append({"qid": qid, "text": text, "ours": ours, "reference": ref[qid]})
    missing = sorted(set(ref) - seen)
    rep = {"reference": reference, "queries_in_reference": len(ref), "checked": len(seen),
           "identical_term_sets": len(matched), "rate": len(matched) / max(len(seen), 1),
           "reference_qids_missing_from_raw": len(missing), "duplicate_raw_qids": duplicates,
           "mismatches": mismatches}
    print(json.dumps(rep, indent=2))
    if report:
        with open(report, "w") as f:
            json.dump(rep, f, indent=2)
    # Every reference query must be present once in `raw` and match; an empty reference fails.
    return len(ref) > 0 and duplicates == 0 and not missing and len(matched) == len(ref)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="write DeepImpact query term sets")
    c.add_argument("src")
    c.add_argument("dst")
    v = sub.add_parser("verify", help="compare against Castorini's official Dev Small file")
    v.add_argument("raw")
    v.add_argument("reference")
    v.add_argument("--report")
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        convert(a.src, a.dst)
        return 0
    return 0 if verify(a.raw, a.reference, a.report) else 1


if __name__ == "__main__":
    sys.exit(main())
