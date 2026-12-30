#!/usr/bin/env python3
"""Masked-LM scoring of n-best candidates for the #475 stack probe.

Consumes the candidate JSONL written by scripts/en_stack_decode.rb and
attaches the #460 masked-LM span margins (lm_slot / lm_neighbor /
lm_total from scripts/nbest_rescore.py SpanPll, distilroberta-base) to
every candidate. The applied-edit traces are passed through untouched.

The scorer is the same one scripts/nbest_rescore.py uses, so a policy
selected here is the #460 channel + alpha * LM-margin rule.

Usage:
  python scripts/en_stack_score.py --candidates cands.jsonl --out scored.jsonl \
      [--shard 0 --shards 8] [--kinds all|revert_only] [--device auto] \
      [--threads N] [--timing-out timing.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbest_rescore import FILTERS, SpanPll  # noqa: E402
from realword_pll import MlmPllScorer  # noqa: E402

REVERT_KINDS = set(FILTERS["revert_only"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--kinds", choices=["all", "revert_only"], default="all")
    ap.add_argument("--pll-model", default="distilroberta-base")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch intra-op threads (0: torch default)")
    ap.add_argument("--timing-out", default=None)
    ap.add_argument("--progress", type=int, default=200)
    args = ap.parse_args()

    records = [json.loads(line) for line in open(args.candidates)]
    records.sort(key=lambda r: r["id"])
    records = [r for r in records if r["id"] % args.shards == args.shard]
    if not records:
        print("no records for this shard", flush=True)

    scorer = MlmPllScorer(model_name=args.pll_model, device=args.device,
                          batch_size=args.batch, amp=args.amp)
    if args.threads:
        scorer.torch.set_num_threads(args.threads)
    pll = SpanPll(scorer)
    print(f"device={scorer.device} threads={scorer.torch.get_num_threads()} "
          f"records={len(records)}", flush=True)

    timing_io = open(args.timing_out, "w") if args.timing_out else None
    t_all = time.monotonic()
    with open(args.out, "w") as out:
        for i, rec in enumerate(records):
            cands = rec["candidates"]
            subset = cands
            if args.kinds == "revert_only":
                subset = [c for c in cands if c["kind"] in REVERT_KINDS]
            t0 = time.monotonic()
            pll.score_candidates(rec["source"], subset)
            ms = (time.monotonic() - t0) * 1000.0
            rows = pll.last_rows
            revert_rows = (pll.count_rows(rec["source"], [c for c in cands
                                                         if c["kind"] in REVERT_KINDS])
                           if args.kinds == "all" else rows)
            rec["pll_ms"] = round(ms, 3)
            rec["pll_rows"] = rows
            rec["pll_rows_revert"] = revert_rows
            out.write(json.dumps(rec) + "\n")
            if timing_io:
                timing_io.write(json.dumps({
                    "id": rec["id"], "pll_ms": round(ms, 3), "rows": rows,
                    "rows_revert": revert_rows,
                    "n_cand": len(cands),
                    "n_scored": len(subset)}) + "\n")
            if (i + 1) % args.progress == 0:
                print(f"scored {i + 1}/{len(records)} "
                      f"elapsed {time.monotonic() - t_all:.1f}s", flush=True)
    timing_io.close() if timing_io else None
    print(f"done {len(records)} records in {time.monotonic() - t_all:.1f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
