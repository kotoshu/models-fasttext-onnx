#!/usr/bin/env python3
"""Channel-only n-best rescoring on a scored candidate JSONL (#512).

`GectorDecoder#select_nbest(words, candidates)` with no scorer picks the
candidate with the largest `delta_channel` (ties keep the earlier
candidate, baseline first) — the gem's channel-only `#rescore_nbest`.
This script evaluates that rule (and its filter subsets and accept-head
stack) on the SAME per-sentence official-M2 annotator stats the
en_stack_eval run cached (`<name>.ann.pkl`), with an official m2scorer
CLI cross-check on the emitted systems.

Usage:
  python3 channel_only_eval.py --candidates scored.jsonl \
      --ann-pkl out/conll14_mc00.ann.pkl --gate accept_head.json \
      --m2 official-2014.combined.m2 --m2scorer .../m2scorer.py \
      --m2-dir .../m2scorer/scripts --name conll14_mc00 --out out/channel.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from en_stack_eval import (Scorer, compute_gate_probs, lines_for,  # noqa: E402
                           official_score, pad_probs, rounded)
from nbest_rescore import FILTERS  # noqa: E402

TIE = 1e-12
THRESHOLDS = [round(0.05 * i, 2) for i in range(21)]


def select_channel(cands, allowed):
    best_i, best_s = None, None
    for i, c in enumerate(cands):
        if allowed is not None and c["kind"] not in allowed:
            continue
        s = float(c["delta_channel"])
        if best_i is None or s > best_s + TIE:
            best_i, best_s = i, s
    return best_i


def selection_for(records, allowed):
    sel = np.empty(len(records), dtype=np.int64)
    for sid, rec in enumerate(records):
        sel[sid] = select_channel(rec["candidates"], allowed) + 1
    return sel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--ann-pkl", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--m2scorer", required=True)
    ap.add_argument("--m2-dir", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    records = [json.loads(line) for line in open(a.candidates)]
    records.sort(key=lambda r: r["id"])
    blob = pickle.load(open(a.ann_pkl, "rb"))
    opts_stats = blob["opts_stats"]
    if len(opts_stats) != len(records):
        raise SystemExit(f"ann pkl {len(opts_stats)} vs records {len(records)}")
    scorer = Scorer(opts_stats)
    n = len(records)
    rows = np.arange(n)

    gate = json.load(open(a.gate))
    probs, gate_ms = compute_gate_probs(records, gate)
    P = pad_probs(probs)

    rules = {
        "channel_only": None,
        "channel_revert_only": FILTERS["revert_only"],
        "channel_no_promote": FILTERS["no_promote"],
    }
    result = {
        "name": a.name,
        "candidates": a.candidates,
        "n_sentences": n,
        "baselines": {
            "source": rounded(scorer.score(np.zeros(n, dtype=np.int64))),
            "greedy": rounded(scorer.score(np.ones(n, dtype=np.int64))),
        },
        "rules": {},
        "gate_thresholds": THRESHOLDS,
    }
    official = {}
    with tempfile.TemporaryDirectory() as tmp:
        def off(tag, sel):
            return official_score(Path(a.m2scorer), Path(a.m2),
                                  lines_for(records, sel), Path(tmp) / "sys.txt")

        official["source"] = off("source", np.zeros(n, dtype=np.int64))
        official["greedy"] = off("greedy", np.ones(n, dtype=np.int64))

        for rname, allowed in rules.items():
            sel = selection_for(records, allowed)
            chosen = scorer.chosen(sel)
            kinds = {}
            for sid, s in enumerate(sel):
                k = records[sid]["candidates"][int(s) - 1]["kind"]
                kinds[k] = kinds.get(k, 0) + 1
            sweep = []
            for T in THRESHOLDS:
                keep = P[rows, sel - 1] >= T
                sel_g = np.where(keep, sel, 0)
                sweep.append({"threshold": T, **rounded(scorer.score(sel_g)),
                              "accepted_vs_source": int(
                                  ((P[rows, sel - 1] >= T) & (sel != 1)).sum())})
            gtn = []
            for T in THRESHOLDS:
                keep0 = P[rows, 0] >= T
                sel_g = np.where(keep0, sel, 0)
                gtn.append({"threshold": T, **rounded(scorer.score(sel_g))})
            result["rules"][rname] = {
                "metrics": rounded(scorer.score(sel)),
                "changed_vs_greedy": int((sel != 1).sum()),
                "selected_kind_counts": kinds,
                "with_accept_gate": {
                    "best_grid": max(sweep, key=lambda r: r["f05"]),
                    "sweep": sweep,
                },
                "gate_then_channel": {
                    "best_grid": max(gtn, key=lambda r: r["f05"]),
                    "sweep": gtn,
                },
            }
            official[rname] = off(rname, sel)
            if rname == "channel_only":
                b = result["rules"][rname]["with_accept_gate"]["best_grid"]["threshold"]
                official["channel_only_gate_best"] = off(
                    "channel_only_gate_best", np.where(P[rows, sel - 1] >= b, sel, 0))
                for T in (0.25, 0.5):
                    official[f"channel_only_gate_t{T}"] = off(
                        f"channel_only_gate_t{T}",
                        np.where(P[rows, sel - 1] >= T, sel, 0))
    result["official"] = official
    result["gate_feature_ms"] = {
        "mean": round(float(np.mean(gate_ms)), 3),
        "median": round(float(np.median(gate_ms)), 3),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print("CHANNEL_ONLY", json.dumps({
        "name": a.name,
        "greedy": result["baselines"]["greedy"]["f05"],
        "channel_only": result["rules"]["channel_only"]["metrics"],
        "channel_only_gate_best": result["rules"]["channel_only"]["with_accept_gate"]["best_grid"],
        "channel_revert_only": result["rules"]["channel_revert_only"]["metrics"]["f05"],
        "channel_no_promote": result["rules"]["channel_no_promote"]["metrics"]["f05"],
    }), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
