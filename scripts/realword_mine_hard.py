#!/usr/bin/env python3
"""Mine hard-negative candidates for real-word reranker training (#511 round 3).

Scores the full confusion-v2 candidate slate of each training instance with a
trained cross-encoder (`XencScorer`, frozen-eval harness semantics) and keeps
the highest-scoring *wrong* candidates per instance (the true correction is
excluded for error instances; every candidate is wrong for clean instances).
`train_realword_distill_reranker.py --mined-negatives FILE --mined-slots K`
then forces up to K of these model-mined candidates into every sampled
training slate.

Output: JSONL {"id", "hard": [candidate words], "scores"} + summary JSON.

Usage (HF Jobs):
  python scripts/realword_mine_hard.py --instances /in/real_train.jsonl \
      --model /out/mbert-combined/model-best \
      --confusion /d2/confusion/en.json --vocab /d2/models/fasttext.en.vocab.json \
      --out /out/rw2-real/mined_mbert.jsonl --summary /out/rw2-real/mined_mbert.json \
      --topk 16 --amp --batch 512
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realword_xenc import XencScorer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--max-instances", type=int, default=0)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--strict-tokenize", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--progress", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    items = []
    with open(args.instances, encoding="utf-8") as fh:
        for line in fh:
            if f'"{args.split}"' not in line:
                continue
            it = json.loads(line)
            if it.get("split") == args.split:
                items.append(it)
    if args.max_instances:
        items = items[:args.max_instances]
    print(f"instances {len(items)} ({time.time() - t0:.1f}s)", flush=True)

    scorer = XencScorer(args.model, confusion_path=args.confusion,
                        vocab_path=args.vocab, device=args.device,
                        batch_size=args.batch, amp=args.amp,
                        strict=args.strict_tokenize)
    print(f"model loaded ({time.time() - t0:.1f}s)", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = n_skipped = 0
    top1_margins = []
    with out_path.open("w", encoding="utf-8") as out:
        for i, it in enumerate(items):
            cands = it["candidates"]
            typo = it["typo"]
            marg = scorer.margins_ctx_words(typo, cands, it["sentence"], it["idx"])
            if marg is None or not len(cands):
                n_skipped += 1
                continue
            excl = None
            if it["kind"] == "error":
                excl = it.get("correction")
            order = np.argsort(-marg)
            hard, scores = [], []
            for j in order:
                w = cands[int(j)]
                if w == excl:
                    continue
                if not np.isfinite(marg[int(j)]):
                    continue
                hard.append(w)
                scores.append(round(float(marg[int(j)]), 4))
                if len(hard) >= args.topk:
                    break
            if hard:
                top1_margins.append(scores[0])
                out.write(json.dumps({"id": it["id"], "hard": hard,
                                      "scores": scores}, ensure_ascii=False) + "\n")
                n_written += 1
            if args.progress and (i + 1) % args.progress == 0:
                print(f"[{time.time() - t0:7.1f}s] {i + 1}/{len(items)}",
                      flush=True)
    summary = {
        "model": args.model, "instances": len(items), "written": n_written,
        "skipped": n_skipped, "topk": args.topk,
        "mean_top_hard_margin": round(float(np.mean(top1_margins)), 4) if top1_margins else None,
        "elapsed_s": round(time.time() - t0, 1),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.summary:
        p = Path(args.summary)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    print("MINE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
