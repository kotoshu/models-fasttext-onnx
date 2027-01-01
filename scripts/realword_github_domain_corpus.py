#!/usr/bin/env python3
"""Strict GitHub-domain sentence corpus for real-word reranker training (#511).

Builds the synthetic-error training corpus for `realword_teacher_distill.py` /
`realword_pll_dump.py` from the same public source as the frozen real-word
eval (GitHub Typo Corpus v1.0.0) while excluding every frozen-eval sentence:

  - English edits only; the corrected (`tgt`) text is the corpus sentence;
  - drop 4..90 whitespace-token sentences;
  - drop sentences matching `en.clean.jsonl` (the FP probe side) or any
    `en.json` context sentence (source or target side), comparing both the
    exact string and the whitespace-collapsed lowercase form;
  - dedupe; sort deterministically; then shuffle with a fixed seed.

The shuffle matters: the synthetic-instance samplers read error instances
from `[0, error_window)` lines and clean instances from
`[clean_start_line, ...)` lines, so an alphabetically sorted corpus makes
the two slices disjoint text populations (error lines start with symbols,
clean lines with letters) and any supervised model learns the slice
artifact. A shuffled corpus makes both samplers i.i.d. draws from the same
population; the instance stats check in the report (`realword-reranker-en`)
records the balanced slices.

The corpus (derived GitHub text) stays in the private jobs bucket, never in
a public repo. Output: one sentence per line.

Usage:
  python scripts/realword_github_domain_corpus.py \
      --corpus github-typo-corpus.v1.0.0.jsonl.gz \
      --eval eval/realword/en.json --clean eval/realword/en.clean.jsonl \
      --out github_strict_corpus_shuf.txt --shuffle-seed 20270102
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import re
from pathlib import Path

GITHUB_TYPO_SHA256 = "98219d275a49ad28fca832891876c255581b890d893b6d9c974ceb454ba2909d"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def build(corpus_gz: Path, eval_json: Path, clean_jsonl: Path,
          shuffle_seed: int | None,
          verify_sha: bool = True) -> tuple[list[str], dict]:
    sha = hashlib.sha256(corpus_gz.read_bytes()).hexdigest()
    if verify_sha and sha != GITHUB_TYPO_SHA256:
        raise SystemExit(f"corpus sha256 {sha} != pinned {GITHUB_TYPO_SHA256}")
    ev = json.loads(eval_json.read_text())
    clean_exact = set(clean_jsonl.read_text().splitlines())
    ctx_exact = set()
    for pair in ev["pairs"]:
        for ctx in pair["contexts"]:
            ctx_exact.add(ctx["sentence"])
    blocked_norm = {_norm(x) for x in clean_exact} | {_norm(x) for x in ctx_exact}

    stats = {"edits_english": 0, "overlap_clean_exact": 0,
             "overlap_ctx_exact": 0, "bad_len": 0, "kept_unique": 0,
             "dropped_normalized": 0}
    kept: set[str] = set()
    with gzip.open(corpus_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            for edit in obj.get("edits", []):
                src = edit.get("src") or {}
                tgt = edit.get("tgt") or {}
                if src.get("lang") != "eng" or tgt.get("lang") != "eng":
                    continue
                text = tgt.get("text", "")
                if not text:
                    continue
                stats["edits_english"] += 1
                if text in clean_exact:
                    stats["overlap_clean_exact"] += 1
                    continue
                src_text = src.get("text", "")
                if text in ctx_exact or src_text in ctx_exact:
                    stats["overlap_ctx_exact"] += 1
                    continue
                ntok = len(text.split())
                if not 4 <= ntok <= 90:
                    stats["bad_len"] += 1
                    continue
                kept.add(text)
    # The sampler corpus is line-delimited, so a multi-line target text
    # (code snippets contain \r / \n) splits into physical lines exactly as
    # writing `text + "\n"` and re-reading with universal newlines would.
    lines = []
    for text in sorted(kept):
        for frag in io.StringIO(text + "\n", newline=None):
            frag = frag.rstrip("\n")
            if _norm(frag) in blocked_norm:
                stats["dropped_normalized"] += 1
                continue
            lines.append(frag)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(lines)
    stats["kept_unique"] = len(lines)
    stats["clean_lines"] = len(clean_exact)
    stats["eval_contexts"] = len(ctx_exact)
    stats["shuffle_seed"] = shuffle_seed
    return lines, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shuffle-seed", type=int, default=20270102)
    ap.add_argument("--stats-out", type=Path, default=None)
    args = ap.parse_args()
    lines, stats = build(args.corpus, args.eval, args.clean, args.shuffle_seed)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stats["out_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps(stats, indent=1))
    if args.stats_out:
        args.stats_out.write_text(json.dumps(stats, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
