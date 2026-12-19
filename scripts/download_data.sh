#!/usr/bin/env bash
# Download and verify every external dataset used by the project.
#
# Sources were vetted for provenance and format safety on 2026-11-28
# (see README.md, "Data"). Each file is checked against a published checksum where one
# exists. Nothing is extracted here: archives are only downloaded and verified.
# Extraction happens separately, after the archive member list has been
# inspected.
#
# Usage: scripts/download_data.sh [msmarco|trecdl|deepimpact|splade|all]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data"

MSMARCO="https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking"
NIST="https://trec.nist.gov/data/deep"
CASTORINI_RGW="https://rgw.cs.uwaterloo.ca/JIMMYLIN-bucket0/data"
CASTORINI_EVAL="https://raw.githubusercontent.com/castorini/eval/master/topics"
# Pin the Hugging Face dataset to the commit that was reviewed.
SPLADE_REV="234a3f8765ccec29b9361b6a040ad51850710816"
SPLADE="https://huggingface.co/datasets/tuskanny/sparse-msmarco-splade-v3/resolve/$SPLADE_REV"

# fetch <url> <dest>: resumable download that fails on HTTP errors.
fetch() {
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  echo "[fetch] $url -> ${dest#$ROOT/}"
  curl --fail --location --retry 5 --retry-delay 5 --continue-at - \
       --silent --show-error --output "$dest" "$url"
}

# check <algo> <file> <expected...>: pass if the digest matches any expected value.
check() {
  local algo="$1" file="$2"; shift 2
  local got
  case "$algo" in
    md5)    got="$(md5 -q "$file")" ;;
    sha256) got="$(shasum -a 256 "$file" | cut -d' ' -f1)" ;;
  esac
  for want in "$@"; do
    if [[ "$got" == "$want" ]]; then
      echo "[ ok ] $algo ${file#$ROOT/} = $got"
      return 0
    fi
  done
  echo "[FAIL] $algo ${file#$ROOT/} = $got (expected one of: $*)" >&2
  return 1
}

msmarco() {
  # Official Microsoft MS MARCO bundle: Dev Small queries/qrels, Train queries, collection.
  fetch "$MSMARCO/collectionandqueries.tar.gz" "$DATA/msmarco/collectionandqueries.tar.gz"
  check md5 "$DATA/msmarco/collectionandqueries.tar.gz" 31644046b18952c1386cd4564ba2ae69
}

trecdl() {
  fetch "$MSMARCO/msmarco-test2019-queries.tsv.gz" "$DATA/trec-dl/msmarco-test2019-queries.tsv.gz"
  check md5 "$DATA/trec-dl/msmarco-test2019-queries.tsv.gz" eda71eccbe4d251af83150abe065368c
  fetch "$MSMARCO/msmarco-test2020-queries.tsv.gz" "$DATA/trec-dl/msmarco-test2020-queries.tsv.gz"
  check md5 "$DATA/trec-dl/msmarco-test2020-queries.tsv.gz" 00a406fb0d14ed3752d70d1e4eb98600
  fetch "$NIST/2019qrels-pass.txt" "$DATA/trec-dl/2019qrels-pass.txt"
  check md5 "$DATA/trec-dl/2019qrels-pass.txt" 2f4be390198da108f6845c822e5ada14
  # NIST publishes no checksum for 2020; this is the digest the reviewer observed.
  fetch "$NIST/2020qrels-pass.txt" "$DATA/trec-dl/2020qrels-pass.txt"
  check md5 "$DATA/trec-dl/2020qrels-pass.txt" 0355ccee7509ac0463e8278186cdd8d1
}

deepimpact() {
  fetch "$CASTORINI_RGW/msmarco-passage-deepimpact.tar" "$DATA/deepimpact/msmarco-passage-deepimpact.tar"
  # Pyserini docs and the server metadata publish different MD5s; accept either and record which matched.
  check md5 "$DATA/deepimpact/msmarco-passage-deepimpact.tar" \
        fe827eb13ca3270bebe26b3f6b99f550 73843885b503af3c8b3ee62e5f5a9900
  # Pre-tokenized DeepImpact Dev Small queries (castorini/eval). No published checksum.
  fetch "$CASTORINI_EVAL/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz" \
        "$DATA/deepimpact/topics.msmarco-passage.dev-subset.deepimpact.tsv.gz"
}

splade() {
  local d="$DATA/splade-v3"
  # Small files without an LFS hash; integrity comes from the pinned commit.
  for f in README.md groundtruth.tsv token_to_id_mapping.json; do
    fetch "$SPLADE/$f" "$d/$f"
  done
  fetch "$SPLADE/queries.bin"     "$d/queries.bin"
  check sha256 "$d/queries.bin"     794518250aefbb84a71f1c9717758b9505ef3ab17490355c656d255794ccb194
  fetch "$SPLADE/queries_ids.npy" "$d/queries_ids.npy"
  check sha256 "$d/queries_ids.npy" 84ee4310a2ddf2732173ce19260e8a64344f0726bb5a53c88ab78592ad517b94
  fetch "$SPLADE/doc_ids.npy"     "$d/doc_ids.npy"
  check sha256 "$d/doc_ids.npy"     4ad6c36e610f987739c3a3b7eed6cdfa03d7f3c29e26217893e4da7234d464c6
  fetch "$SPLADE/documents.bin"   "$d/documents.bin"
  check sha256 "$d/documents.bin"   0561bb4ae40a2b0550d18a6b07cf92ae51546a05ffc27e7c7994b67fdc4f8a5b
}

case "${1:-all}" in
  msmarco)    msmarco ;;
  trecdl)     trecdl ;;
  deepimpact) deepimpact ;;
  splade)     splade ;;
  all)        trecdl; msmarco; deepimpact; splade ;;
  *) echo "usage: $0 [msmarco|trecdl|deepimpact|splade|all]" >&2; exit 2 ;;
esac
echo "[done] ${1:-all}"
