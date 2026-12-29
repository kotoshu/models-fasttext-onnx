#!/usr/bin/env python3
"""Issue #459: sweep the sentence-level accept threshold with the
official M2 scorer (per-sentence attribution, exact NUS M2 alignment).

Reads a decode trace (src, corr, features, gate_prob — gate_prob is
computed by the Ruby serving script via --gate) and the gold M2 file
for the same sentences. For each threshold t a sentence keeps its
edited output iff gate_prob >= t (sentences with no edits are
unchanged either way); the whole corpus is rescored with
en_accept_gate_m2 (exact replicate of m2scorer's batch loop).

Also reports the oracle sentence-level ceilings (accept iff the edit
set adds no false positive; accept iff accepting improves F0.5 given
the rest of the corpus) and the degenerate "never edit" operating
point (P=1, R=0, F0=0).

Usage:
  python3 scripts/en_accept_gate_sweep.py --trace TRACE.jsonl \
      --m2 GOLD.m2 --out sweep.json [--thresholds 0,0.3,0.5,...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import en_accept_gate_m2 as m2  # noqa: E402

DEFAULT_THRESHOLDS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7,
                      0.75, 0.8, 0.85, 0.9, 0.95, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds",
                    default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    recs = []
    with open(args.trace) as f:
        for line in f:
            recs.append(json.loads(line))
    srcs = [" ".join(r["src"]) for r in recs]
    corrs = [" ".join(r["corr"]) for r in recs]
    probs = [r.get("gate_prob") for r in recs]
    if any(p is None for p in probs):
        raise SystemExit("trace has no gate_prob — run the decode with --gate")
    _, gold = m2.parse_m2(args.m2)
    if len(gold) != len(recs):
        raise SystemExit(f"trace {len(recs)} vs m2 {len(gold)} sentences")

    edited = [r["n_edits"] > 0 for r in recs]
    base_stats = m2.per_sentence_stats(corrs, srcs, gold)
    base = m2.summarize(base_stats)
    # per-annotator stats computed once; a mask replays the official
    # cumulative annotator selection exactly (rejected -> source, no edits)
    per_ann = m2.annotator_stats(corrs, srcs, gold)

    def stats_for(pred_accepted):
        return m2.summarize_mask(per_ann, pred_accepted)

    # Oracle A: accept iff the edit set has no false positives.
    clean_mask = [(s[1] - s[0]) == 0 for s in base_stats]
    oracle_clean = stats_for(clean_mask)

    # Oracle B: accept iff accepting improves F0.5 vs rejecting this sentence
    # at the accept-all operating point.
    TP = sum(s[0] for s in base_stats)
    P = sum(s[1] for s in base_stats)
    G = sum(s[2] for s in base_stats)
    FP = P - TP
    FN = G - TP
    net_mask = []
    for tp, prop, g in base_stats:
        if prop == 0:
            net_mask.append(True)
            continue
        fp = prop - tp
        tp0, fp0, fn0 = TP - tp, FP - fp, FN + tp
        d_all = 5 * TP + 4 * FP + FN
        d_rej = 5 * tp0 + 4 * fp0 + fn0
        f_all = 5 * TP / d_all if d_all else 0.0
        f_rej = 5 * tp0 / d_rej if d_rej else 0.0
        net_mask.append(f_all > f_rej)
    oracle_net = stats_for(net_mask)

    thresholds = [float(t) for t in args.thresholds.split(",") if t != ""]
    rows = []
    for t in thresholds:
        mask = [p >= t for p in probs]
        summ = stats_for(mask)
        rows.append({
            "threshold": t,
            "accepted_sentences": sum(1 for a, e in zip(mask, edited) if e and a),
            "edited_sentences": sum(edited),
            **summ,
        })

    result = {
        "trace": args.trace,
        "m2": args.m2,
        "n_sentences": len(recs),
        "n_edited_sentences": sum(edited),
        "baseline_accept_all": base,
        "degenerate_never_edit": {"precision": 1.0, "recall": 0.0, "f05": 0.0},
        "oracle_ceiling": {
            "accept_if_no_false_positive": oracle_clean,
            "accept_if_improves_f05": oracle_net,
        },
        "sweep": rows,
        "label": args.label,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"baseline": base, "oracle_clean": oracle_clean,
                      "oracle_net": oracle_net}))
    for r in rows:
        print(f"t={r['threshold']:.2f} P={r['precision']:.4f} "
              f"R={r['recall']:.4f} F0.5={r['f05']:.4f} "
              f"acc={r['accepted_sentences']}/{r['edited_sentences']}")


if __name__ == "__main__":
    main()
