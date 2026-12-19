"""Download the gated `naver/splade-v3` checkpoint, pinned to a reviewed commit.

The token is read from the HF_TOKEN environment variable (exported from the git-ignored .env by
the caller) and never printed. After download, every LFS file's SHA-256 is checked against the
Hub metadata for the pinned revision.

Usage: HF_TOKEN=... .venv-encode/bin/python -I scripts/fetch_splade_model.py data/models/splade-v3
"""

import hashlib
import os
import sys

from huggingface_hub import HfApi, snapshot_download

REPO = "naver/splade-v3"
REV = "fdfeceb91d7b9de7985b38addd3ba9f53a59a355"  # reviewed 2026-11-28 (see README.md, "Data")
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "pytorch_model.bin",
    "model.safetensors",
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    out = sys.argv[1]
    token = os.environ["HF_TOKEN"]
    info = HfApi(token=token).model_info(REPO, revision=REV, files_metadata=True)
    print(f"{REPO}@{info.sha} gated={info.gated}")
    expected = {}
    for s in info.siblings:
        lfs = s.lfs.sha256 if s.lfs else None
        print(f"  {s.rfilename:28s} {s.size}  {lfs or ''}")
        if lfs:
            expected[s.rfilename] = lfs
    snapshot_download(REPO, revision=REV, local_dir=out, token=token, allow_patterns=FILES)
    for name, want in expected.items():
        path = os.path.join(out, name)
        if os.path.exists(path):
            got = sha256(path)
            status = "ok" if got == want else "MISMATCH"
            print(f"[{status}] sha256 {name} = {got}")
            if got != want:
                sys.exit(1)


if __name__ == "__main__":
    main()
