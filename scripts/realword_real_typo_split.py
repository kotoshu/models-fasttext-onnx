#!/usr/bin/env python3
"""Build real-typo dev/train splits from the GitHub Typo Corpus (#511 round 3).

The frozen real-word eval (`eval/realword/en.json` + `en.clean.jsonl`) was
extracted from the GitHub Typo Corpus v1.0.0 by `extract_realword_pairs.py`
(real-word single-token edits, both sides in vocab, up to 3 source contexts
per (typo, correction) pair; clean sentences = corrected `tgt` texts).

This script recovers the *other* real contexts from the same corpus while
excluding every frozen-eval sentence (exact and whitespace-collapsed
lowercase, on both `src` and `tgt`):

  - error contexts: real-word edits (same `_word_pair` rules) whose `src`
    sentence is not a frozen eval context / clean sentence and whose `tgt`
    is not a frozen eval context. The remaining occurrences belong to the
    1,950 pairs that occur more than three times; up to
    `--dev-error-per-pair` contexts per pair form the dev split and the rest
    the train split (sentence-disjoint by construction);
  - clean tokens: eligible tokens sampled from the strict GitHub-domain
    corpus (`github_strict_corpus_shuf.txt`, already free of frozen-eval
    sentences) with the same eligibility rule as the eval FP probe
    (token in vocab and confusion table, non-empty candidate slate).

Every instance carries the full confusion-v2 candidate slate so the files
are drop-in inputs for `realword_dev_dump.py` (dev) and
`train_realword_distill_reranker.py --labels truth` (train).

Usage:
  python scripts/realword_real_typo_split.py --corpus corpus.jsonl.gz \
      --eval eval/realword/en.json --clean eval/realword/en.clean.jsonl \
      --confusion eval/confusion/en.json --vocab models/en/fasttext.en.vocab.json \
      --strict-corpus github_strict_corpus_shuf.txt --out-dir real_split
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_corpus import _clean_token, _word_pair  # noqa: E402


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row_candidates(confusion, obs, vocab):
    return [w for w in confusion.get(obs, {}) if w in vocab and w != obs]


def build_pool(corpus_path, eval_json, clean_jsonl, vocab):
    en = json.loads(eval_json.read_text())
    clean_exact = set(clean_jsonl.read_text().splitlines())
    ctx_exact = {c["sentence"] for p in en["pairs"] for c in p["contexts"]}
    src_blocked = clean_exact | ctx_exact
    src_blocked_norm = {_norm(s) for s in src_blocked}
    ctx_norm = {_norm(s) for s in ctx_exact}
    stats = Counter()
    pairs: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    with gzip.open(corpus_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            stats["commits"] += 1
            obj = json.loads(line)
            for edit in obj.get("edits", []):
                stats["edits"] += 1
                src = edit.get("src") or {}
                if src.get("lang") != "eng":
                    continue
                tgt = edit.get("tgt") or {}
                src_text = src.get("text", "")
                tgt_text = tgt.get("text", "")
                st, tt = src_text.split(), tgt_text.split()
                if not st or len(st) != len(tt):
                    continue
                diffs = [(i, a, b) for i, (a, b) in enumerate(zip(st, tt)) if a != b]
                if len(diffs) != 1:
                    continue
                idx, a, b = diffs[0]
                pair = _word_pair(a, b)
                if pair is None:
                    continue
                typo, corr = pair
                if typo not in vocab or corr not in vocab:
                    continue
                stats["realword_edits"] += 1
                if src_text in src_blocked or _norm(src_text) in src_blocked_norm:
                    stats["drop_src_blocked"] += 1
                    continue
                if tgt_text in ctx_exact or _norm(tgt_text) in ctx_norm:
                    stats["drop_tgt_blocked"] += 1
                    continue
                stats["kept_contexts"] += 1
                pairs[(typo, corr)].append((src_text, idx))
    return pairs, stats


def sample_clean(lines, vocab, confusion, n_tokens, rng, used_lines, split):
    out = []
    tried = 0
    while len(out) < n_tokens and tried < len(lines) * 4:
        si = int(rng.integers(0, len(lines)))
        tried += 1
        if si in used_lines:
            continue
        used_lines.add(si)
        sentence = lines[si]
        for idx, raw_tok in enumerate(sentence.split()):
            tok = _clean_token(raw_tok)
            if not tok or tok not in vocab or tok not in confusion:
                continue
            cands = row_candidates(confusion, tok, vocab)
            if not cands:
                continue
            out.append({
                "kind": "clean", "sentence": sentence, "idx": idx,
                "typo": tok, "correction": None, "candidates": cands,
                "split": split, "id": f"real-c-{si}-{idx}",
            })
            if len(out) >= n_tokens:
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True)
    ap.add_argument("--confusion", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--strict-corpus", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dev-error-per-pair", type=int, default=3)
    ap.add_argument("--dev-clean-tokens", type=int, default=12000)
    ap.add_argument("--train-clean-tokens", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()

    vocab = json.loads(args.vocab.read_text())["word_to_idx"]
    confusion = json.loads(args.confusion.read_text())["table"]
    pairs, pstats = build_pool(args.corpus, args.eval, args.clean, vocab)
    print("pool:", dict(pstats), "pairs", len(pairs), flush=True)

    rng = np.random.default_rng(args.seed)
    keys = sorted(pairs.keys())
    dev_err, train_err = [], []
    for k in keys:
        typo, corr = k
        ctxs = list(pairs[k])
        order = rng.permutation(len(ctxs))
        cands = row_candidates(confusion, typo, vocab)
        n_dev = min(args.dev_error_per_pair, len(ctxs))
        for rank, oi in enumerate(order):
            sentence, idx = ctxs[int(oi)]
            rec = {
                "kind": "error", "sentence": sentence, "idx": int(idx),
                "typo": typo, "correction": corr, "candidates": cands,
                "split": "dev" if rank < n_dev else "train",
                "id": f"real-e-{typo}-{corr}-{rank}",
            }
            (dev_err if rank < n_dev else train_err).append(rec)

    lines = args.strict_corpus.read_text().splitlines()
    used: set[int] = set()
    dev_clean = sample_clean(lines, vocab, confusion, args.dev_clean_tokens,
                             rng, used, "dev")
    train_clean = sample_clean(lines, vocab, confusion, args.train_clean_tokens,
                               rng, used, "train")
    dev = dev_err + dev_clean
    train = train_err + train_clean

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("real_dev.jsonl", dev), ("real_train.jsonl", train)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "corpus": {"path": args.corpus.name, "sha256": _sha256(args.corpus)},
        "pool": dict(pstats),
        "unique_pairs": len(pairs),
        "dev": {"error": len(dev_err), "clean": len(dev_clean), "total": len(dev)},
        "train": {"error": len(train_err), "clean": len(train_clean), "total": len(train)},
        "dev_error_per_pair_cap": args.dev_error_per_pair,
        "seed": args.seed,
        "files": {n: _sha256(out_dir / n) for n in ("real_dev.jsonl", "real_train.jsonl")},
    }
    (out_dir / "real_split_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
