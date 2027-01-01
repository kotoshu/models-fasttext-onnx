#!/usr/bin/env python3
"""PLL margin dump over synthetic real-word instances (issue #511).

Scores every instance of a `realword_teacher_distill` / `train_realword_distill_reranker`
instances JSONL with the fixed-tokenizer masked-LM pseudo-log-likelihood scorer
(`realword_pll.MlmPllScorer`) and writes a candidate-level dump npz.

The dump stores the raw PLL margin per kept candidate (candidate minus observed,
nats), the absolute PLL of the observed word (`obs_pll`) and the candidate index
map back into `instance["candidates"]`. PLL margins are candidate-independent
(no slate normalisation), so `--max-candidates N` keeps the true correction plus
N-1 seeded random candidates without changing any kept margin; the full slate
size K is recorded separately for the feature model.

Dump fields (row order = instance order, kept candidates are contiguous via
offsets):
  kind       int8   0 error / 1 clean
  split      <U5    train / dev
  ids        object instance id (hash from the instances JSONL)
  key        object observed word (typo / clean token)
  true_pos   int32  index into the kept candidate slice of the true correction
                    (-1 when the instance is clean or the correction is not in
                    the instance slate)
  offsets    int64  length n_inst + 1
  margins    f32    raw PLL margin (candidate minus observed); -inf when the
                    candidate surface is unscoreable
  obs_pll    f32    absolute PLL of the observed word (nan when unscoreable)
  keep       int16  index of each kept candidate in instance["candidates"]
  slate_size int32  full candidate count of the instance (before --max-candidates)

Usage (HF Jobs):
  python scripts/realword_pll_dump.py --instances /in/github_instances.jsonl \
      --out /out/pllmarg/github_pll.npz --model distilroberta-base \
      --batch 512 --amp --max-candidates 64
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realword_pll import MlmPllScorer, locate_slot, match_surface  # noqa: E402


def pick_indices(inst: dict, max_candidates: int, rng: random.Random) -> list[int]:
    cands = inst["candidates"]
    k = len(cands)
    if max_candidates <= 0 or max_candidates >= k:
        return list(range(k))  # full slate in instance order
    true_idx = None
    if inst["kind"] == "error" and inst.get("correction") in cands:
        true_idx = cands.index(inst["correction"])
    pool = [j for j in range(k) if j != true_idx]
    take = max_candidates - (1 if true_idx is not None else 0)
    keep = rng.sample(pool, min(max(0, take), len(pool)))
    if true_idx is not None:
        keep = [true_idx] + keep
    return keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--max-candidates", type=int, default=64,
                    help="kept candidates per instance (true correction + seeded "
                         "random others); 0 = full slate")
    ap.add_argument("--seed", type=int, default=20270102)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--progress", type=int, default=2000)
    args = ap.parse_args()

    insts = [json.loads(line) for line in open(args.instances, encoding="utf-8")]
    if args.limit:
        insts = insts[:args.limit]
    scorer = MlmPllScorer(args.model, device=args.device, batch_size=args.batch,
                          amp=args.amp)
    rng = random.Random(args.seed)

    kind, split, key, true_pos, keep_all, slate_size, ids = [], [], [], [], [], [], []
    obs_pll, margins, offs = [], [], [0]
    t0 = time.time()
    for n, inst in enumerate(insts):
        cands = inst["candidates"]
        keep = pick_indices(inst, args.max_candidates, rng)
        sentence, idx = inst["sentence"], inst["idx"]
        span = locate_slot(sentence, idx)
        if span is None:
            ok = False
            observed_core = inst["typo"]
            surfaces = []
        else:
            observed_core = sentence[span[0]:span[1]]
            surfaces = [match_surface(cands[j], observed_core) for j in keep]
            ok = True
        plls = None
        if ok:
            plls = scorer.pll(sentence, idx, [observed_core] + surfaces)
        if not plls or observed_core not in plls:
            base = float("nan")
            m = np.full(len(keep), -np.inf, dtype=np.float32)
            tp = -1
        else:
            base = float(plls[observed_core])
            m = np.full(len(keep), -np.inf, dtype=np.float32)
            for jj, surf in enumerate(surfaces):
                if surf in plls:
                    m[jj] = float(plls[surf]) - base
            corr = inst.get("correction")
            tp = keep.index(cands.index(corr)) if (
                inst["kind"] == "error" and corr in cands
                and cands.index(corr) in keep) else -1
        kind.append(0 if inst["kind"] == "error" else 1)
        split.append(inst["split"])
        ids.append(inst.get("id", ""))
        key.append(inst["typo"])
        true_pos.append(tp)
        keep_all.append(keep)
        slate_size.append(len(cands))
        obs_pll.append(base)
        margins.append(m)
        offs.append(offs[-1] + len(keep))
        if args.progress and (n + 1) % args.progress == 0:
            print(f"[{time.time()-t0:7.1f}s] {n+1}/{len(insts)} instances", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keep_flat = np.concatenate([np.asarray(k, dtype=np.int16) for k in keep_all]) \
        if keep_all else np.zeros(0, np.int16)
    np.savez(
        out,
        kind=np.asarray(kind, dtype=np.int8),
        split=np.asarray(split, dtype="<U5"),
        ids=np.asarray(ids, dtype=object),
        key=np.asarray(key, dtype=object),
        true_pos=np.asarray(true_pos, dtype=np.int32),
        offsets=np.asarray(offs, dtype=np.int64),
        margins=(np.concatenate(margins).astype(np.float32)
                 if margins else np.zeros(0, np.float32)),
        obs_pll=np.asarray(obs_pll, dtype=np.float32),
        keep=keep_flat,
        slate_size=np.asarray(slate_size, dtype=np.int32),
    )
    print(f"[{time.time()-t0:7.1f}s] wrote {out} ({len(insts)} instances, "
          f"{len(keep_flat)} candidates, {int(np.isnan(np.asarray(obs_pll)).sum())} "
          f"unscoreable)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
