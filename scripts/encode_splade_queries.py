"""Encode queries with naver/splade-v3 into the Seismic binary format used by `lsr`.

SPLADE query vector (as in the SPLADE papers / sentence-transformers `SpladePooling`):
    w[v] = max_over_tokens( log(1 + relu(MLM_logits[token, v])) )   over non-padding tokens
BERT vocab ids (30,522) are then mapped to the collection's component ids through
`token_to_id_mapping.json` (28,638 wordpieces that occur in the corpus); nonzero query
weights on wordpieces absent from the corpus cannot match any posting and are dropped (counted).

Output: `<out>.bin` (Seismic: u32 n, then per query u32 nnz, nnz x u32 ascending ids, nnz x f32)
and `<out>_ids.npy` ('<U{n}' strings, saved with allow_pickle=False), matching
`data/splade-v3/queries.bin` / `queries_ids.npy`, so `lsr search --format splade-bin` reads them.

Safety: the checkpoint ships as a pickle-based `pytorch_model.bin`. `--convert` loads it ONCE with
`torch.load(weights_only=True)` (rejects arbitrary objects) and writes `model.safetensors`;
encoding only ever loads the safetensors file.

Usage:
  python -I scripts/encode_splade_queries.py convert  --model data/models/splade-v3
  python -I scripts/encode_splade_queries.py encode   --model ... --mapping ... --queries Q.tsv[.gz] \
        --out data/splade-v3/encoded/NAME [--sample N --seed S]
  python -I scripts/encode_splade_queries.py verify   --model ... --mapping ... --queries queries.dev.small.tsv \
        --ref-bin data/splade-v3/queries.bin --ref-ids data/splade-v3/queries_ids.npy [--limit N]
"""

import argparse
import gzip
import json
import os
import random
import struct
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

MAX_LEN = 512  # queries are short; no truncation in practice (checked and reported)


def read_queries(path):
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            qid, text = line.split("\t", 1)
            out.append((qid, text))
    return out


def convert(model_dir):
    src = os.path.join(model_dir, "pytorch_model.bin")
    dst = os.path.join(model_dir, "model.safetensors")
    state = torch.load(src, map_location="cpu", weights_only=True)
    # safetensors refuses shared storage; clone so tied weights are stored separately.
    state = {k: v.contiguous().clone() for k, v in state.items()}
    save_file(state, dst, metadata={"format": "pt", "source": "naver/splade-v3@fdfeceb9 pytorch_model.bin"})
    print(f"wrote {dst} ({len(state)} tensors)")


def load_model(model_dir):
    st = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(st):
        sys.exit("model.safetensors missing: run the `convert` subcommand first")
    config = AutoConfig.from_pretrained(model_dir)
    model = AutoModelForMaskedLM.from_config(config)
    missing, unexpected = model.load_state_dict(load_file(st), strict=False)
    # Only tied/derived buffers may be missing (e.g. position_ids, tied decoder weight).
    bad = [k for k in missing if not (k.endswith("position_ids") or k.endswith("decoder.weight") or k.endswith("decoder.bias"))]
    # Older checkpoints store the non-learned `position_ids` buffer; newer transformers derive it.
    unexpected = [k for k in unexpected if not k.endswith("position_ids")]
    if bad or unexpected:
        sys.exit(f"state dict mismatch: missing={bad} unexpected={unexpected}")
    model.tie_weights()
    model.eval()
    return AutoTokenizer.from_pretrained(model_dir), model


def build_id_map(tokenizer, mapping_path):
    mapping = json.load(open(mapping_path, encoding="utf-8"))
    vocab = tokenizer.get_vocab()  # wordpiece -> BERT id
    bert_to_comp = np.full(len(vocab), -1, dtype=np.int64)
    for tok, bid in vocab.items():
        cid = mapping.get(tok)
        if cid is not None:
            bert_to_comp[bid] = cid
    return bert_to_comp


@torch.inference_mode()
def encode(tokenizer, model, texts, batch=64, fp16_logits=False):
    """Returns a list of (bert_ids ndarray, weights ndarray float32) per text, plus #truncated."""
    out, truncated = [], 0
    for i in range(0, len(texts), batch):
        chunk = texts[i : i + batch]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        full = tokenizer(chunk, truncation=False)["input_ids"]
        truncated += sum(len(x) > MAX_LEN for x in full)
        logits = model(**enc).logits  # [B, L, V]
        if fp16_logits:
            # The bundled SPLADE-v3 vectors are log1p(relu(fp16 logit)) (verified: every document weight
            # is within 1 ulp of log1p of an fp16 value). Rounding our fp32 CPU logits to fp16 puts
            # our queries on the same value grid.
            logits = logits.half().float()
        w = torch.log1p(torch.relu(logits)) * enc["attention_mask"].unsqueeze(-1)
        w = w.max(dim=1).values  # [B, V]
        for row in w:
            nz = torch.nonzero(row).squeeze(-1)
            out.append((nz.numpy().astype(np.int64), row[nz].numpy().astype(np.float32)))
    return out, truncated


def to_components(vecs, bert_to_comp):
    res, dropped = [], 0
    for ids, ws in vecs:
        comp = bert_to_comp[ids]
        keep = comp >= 0
        dropped += int((~keep).sum())
        comp, ws = comp[keep], ws[keep]
        order = np.argsort(comp, kind="stable")
        res.append((comp[order].astype(np.uint32), ws[order]))
    return res, dropped


def write_seismic(path, vecs):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(vecs)))
        for ids, ws in vecs:
            f.write(struct.pack("<I", len(ids)))
            f.write(ids.astype("<u4").tobytes())
            f.write(ws.astype("<f4").tobytes())


def read_seismic(path):
    with open(path, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        out = []
        for _ in range(n):
            nnz = struct.unpack("<I", f.read(4))[0]
            ids = np.frombuffer(f.read(4 * nnz), "<u4").copy()
            ws = np.frombuffer(f.read(4 * nnz), "<f4").copy()
            out.append((ids, ws))
    return out


def cmd_encode(a):
    torch.set_num_threads(a.threads)
    tok, model = load_model(a.model)
    b2c = build_id_map(tok, a.mapping)
    qs = read_queries(a.queries)
    if a.sample:
        rng = random.Random(a.seed)
        qs = sorted(rng.sample(qs, a.sample), key=lambda q: int(q[0]))
    t0 = time.time()
    vecs, truncated = encode(tok, model, [t for _, t in qs], a.batch, a.fp16_logits)
    comps, dropped = to_components(vecs, b2c)
    secs = time.time() - t0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_seismic(a.out + ".bin", comps)
    qids = np.array([q for q, _ in qs], dtype=f"<U{max(len(q) for q, _ in qs)}")
    np.save(a.out + "_ids.npy", qids, allow_pickle=False)
    nnz = [len(c[0]) for c in comps]
    meta = {
        "model": "naver/splade-v3@fdfeceb91d7b9de7985b38addd3ba9f53a59a355",
        "queries": a.queries, "sample": a.sample, "seed": a.seed, "num_queries": len(qs),
        "avg_nnz": float(np.mean(nnz)), "empty_queries": int(sum(n == 0 for n in nnz)),
        "dropped_nonzero_not_in_corpus_vocab": dropped, "truncated": truncated,
        "fp16_logits": a.fp16_logits, "seconds": secs, "queries_per_second": len(qs) / secs, "threads": a.threads, "max_len": MAX_LEN,
    }
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


def cmd_verify(a):
    torch.set_num_threads(a.threads)
    tok, model = load_model(a.model)
    b2c = build_id_map(tok, a.mapping)
    ref = read_seismic(a.ref_bin)
    ref_ids = np.load(a.ref_ids, allow_pickle=False).tolist()
    text = dict(read_queries(a.queries))
    n = len(ref) if a.limit is None else min(a.limit, len(ref))
    vecs, truncated = encode(tok, model, [text[q] for q in ref_ids[:n]], a.batch, a.fp16_logits)
    ours, dropped = to_components(vecs, b2c)
    same_support, max_abs, max_rel, worst = 0, 0.0, 0.0, None
    cosines = []
    sym_diff_total, sym_diff_maxw = 0, 0.0
    for i in range(n):
        (ri, rw), (oi, ow) = ref[i], ours[i]
        rmap, omap = dict(zip(ri.tolist(), rw.tolist())), dict(zip(oi.tolist(), ow.tolist()))
        dot = sum(v * omap.get(c, 0.0) for c, v in rmap.items())
        cosines.append(dot / max(np.linalg.norm(rw) * np.linalg.norm(ow), 1e-30))
        diff = set(rmap) ^ set(omap)
        sym_diff_total += len(diff)
        for c in diff:
            sym_diff_maxw = max(sym_diff_maxw, rmap.get(c, 0.0), omap.get(c, 0.0))
        if not diff:
            same_support += 1
        for c in set(rmap) & set(omap):
            d = abs(rmap[c] - omap[c])
            if d > max_abs:
                max_abs, worst = d, (ref_ids[i], c, rmap[c], omap[c])
            max_rel = max(max_rel, d / max(abs(rmap[c]), 1e-12))
    rep = {
        "queries_checked": n, "identical_support": same_support, "identical_support_rate": same_support / n,
        "support_symmetric_difference_total": sym_diff_total,
        "max_weight_among_support_differences": sym_diff_maxw,
        "max_abs_weight_diff": max_abs, "max_rel_weight_diff": max_rel, "worst": worst,
        "dropped_nonzero_not_in_corpus_vocab": dropped, "truncated": truncated,
        "cosine_min": float(min(cosines)), "cosine_mean": float(np.mean(cosines)),
    }
    # Gate. An exact match is impossible on CPU: the reference vectors were evidently produced with
    # a different floating-point pipeline (fp32 CPU is closest; bf16 is ~100x worse; fp16 is
    # unavailable on CPU), so we require near-identity instead. The retrieval-level check
    # (MRR@10 / Overlap@10 of re-encoded Dev Small) lives in scripts/eval_learned_dl.sh.
    failures = []
    if rep["cosine_min"] < a.min_cosine:
        failures.append(f"cosine_min {rep['cosine_min']:.7f} < {a.min_cosine}")
    if rep["identical_support_rate"] < a.min_support_rate:
        failures.append(f"identical_support_rate {rep['identical_support_rate']:.4f} < {a.min_support_rate}")
    if rep["max_weight_among_support_differences"] > a.max_diff_weight:
        failures.append(f"a differing support term has weight {rep['max_weight_among_support_differences']:.4g} > {a.max_diff_weight}")
    rep["gate"] = {"min_cosine": a.min_cosine, "min_support_rate": a.min_support_rate,
                   "max_diff_weight": a.max_diff_weight, "passed": not failures, "failures": failures}
    print(json.dumps(rep, indent=2))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=2)
    if failures:
        sys.exit("VERIFY FAILED: " + "; ".join(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--model", required=True)
    for name in ("encode", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--mapping", required=True)
        s.add_argument("--queries", required=True)
        s.add_argument("--batch", type=int, default=64)
        s.add_argument("--threads", type=int, default=6)
        s.add_argument("--fp16-logits", action="store_true",
                       help="round MLM logits to fp16 before log1p(relu) (matches the bundled vectors' grid)")
    e = sub.choices["encode"]
    e.add_argument("--out", required=True)
    e.add_argument("--sample", type=int)
    e.add_argument("--seed", type=int, default=13)
    v = sub.choices["verify"]
    v.add_argument("--ref-bin", required=True)
    v.add_argument("--ref-ids", required=True)
    v.add_argument("--limit", type=int)
    v.add_argument("--report")
    v.add_argument("--min-cosine", type=float, default=0.9999)
    v.add_argument("--min-support-rate", type=float, default=0.90)
    v.add_argument("--max-diff-weight", type=float, default=0.01)
    a = p.parse_args()
    {"convert": lambda: convert(a.model), "encode": lambda: cmd_encode(a), "verify": lambda: cmd_verify(a)}[a.cmd]()


if __name__ == "__main__":
    main()
