#!/usr/bin/env python3
"""Per-instance scoring latency of the masked-LM PLL real-word scorer (S3).

Times `MlmPllScorer.margins_ctx_words` — the exact call the real-word gate
harness makes per instance (scripts/eval_realword_detection.py, --scorer pll)
— over recall instances of the frozen set: one sequential pass at the
harness batch size (the eval configuration) and one at batch 1 (single
sentence). Reports median / mean / p90 milliseconds per instance. Every
`--model` runs in the same job on the same device, so checkpoints compare on
equal hardware (zero-shot distilroberta-base vs a fine-tuned PLL checkpoint).

Usage:
  python scripts/realword_pll_latency.py --lang en --n 100 --batch 512 --amp \
      --model distilroberta-base --model /out/pll-reranker-fixed \
      --out latency.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from realword_pll import MlmPllScorer  # noqa: E402


def collect_instances(lang, confusion, vocab):
    """The harness's recall instances in frozen order: (typo, candidates,
    sentence, idx) for pairs whose typo/correction are in vocab and whose
    typo has a non-empty confusion slate."""
    realword = json.loads((REPO_ROOT / f"eval/realword/{lang}.json").read_text())
    out = []
    for pair in realword["pairs"]:
        typo, correction = pair["typo"], pair["correction"]
        if typo not in vocab or correction not in vocab:
            continue
        candidates = [w for w in confusion.get(typo, {}) if w in vocab and w != typo]
        if not candidates:
            continue
        for ctx in pair["contexts"]:
            out.append((typo, candidates, ctx["sentence"], ctx["idx"]))
    return out


def evenly_spaced(items, n):
    """`n` items spread uniformly over `items` (the full slate-size mix)."""
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def _stats(times_ms):
    ts = sorted(times_ms)
    n = len(ts)

    def q(p):
        return round(ts[min(n - 1, int(n * p))], 1)

    return {
        "median": q(0.5),
        "mean": round(sum(ts) / n, 1),
        "p90": q(0.9),
    }


def time_model(model, instances, batch_size, amp, device, max_pieces, warmup):
    import torch

    scorer = MlmPllScorer(model, device=device, batch_size=batch_size,
                          max_pieces=max_pieces, amp=amp)
    cuda = torch.cuda.is_available()

    for typo, cands, sent, idx in instances[:warmup]:
        scorer.margins_ctx_words(typo, cands, sent, idx)
    if cuda:
        torch.cuda.synchronize()

    times, scoreable = [], 0
    for typo, cands, sent, idx in instances:
        t0 = time.perf_counter()
        marg = scorer.margins_ctx_words(typo, cands, sent, idx)
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
        if marg is not None:
            scoreable += 1

    info = {
        "device": str(scorer.device),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "calls": len(times),
        "scoreable_calls": scoreable,
        "ms_per_instance": _stats(times),
        "total_s": round(sum(times) / 1000.0, 1),
    }
    del scorer
    if cuda:
        torch.cuda.empty_cache()
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--model", action="append", required=True,
                    help="masked-LM checkpoint (repeat to compare models)")
    ap.add_argument("--n", type=int, default=100,
                    help="recall instances to time per pass (evenly spaced)")
    ap.add_argument("--batch", type=int, default=512,
                    help="harness --pll-batch for the batched pass")
    ap.add_argument("--amp", action="store_true",
                    help="bf16 autocast on CUDA (harness --pll-amp)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-pieces", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    confusion = json.loads(
        (REPO_ROOT / f"eval/confusion/{args.lang}.json").read_text())["table"]
    vocab = json.loads(
        (REPO_ROOT / f"models/{args.lang}/fasttext.{args.lang}.vocab.json").read_text()
    )["word_to_idx"]
    pool = collect_instances(args.lang, confusion, vocab)
    if not pool:
        raise SystemExit("no recall instances collected")
    instances = evenly_spaced(pool, args.n)
    slate_mean = sum(len(x[1]) for x in instances) / len(instances)

    models = {}
    for model in args.model:
        models[model] = {
            "batched": time_model(model, instances, args.batch, args.amp,
                                   args.device, args.max_pieces, args.warmup),
            "batch_1": time_model(model, instances, 1, args.amp,
                                  args.device, args.max_pieces, args.warmup),
        }
        print(f"{model}: batched {models[model]['batched']['ms_per_instance']} "
              f"batch-1 {models[model]['batch_1']['ms_per_instance']}", flush=True)

    doc = {
        "language": args.lang,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "instances": len(instances),
            "slate_candidates_mean": round(slate_mean, 1),
            "batch": args.batch,
            "amp": bool(args.amp),
            "max_pieces": args.max_pieces,
            "warmup": args.warmup,
        },
        "models": models,
    }
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
