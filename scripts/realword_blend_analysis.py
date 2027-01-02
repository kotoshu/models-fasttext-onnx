#!/usr/bin/env python3
"""Offline channel-prior blend analysis over dumped PLL candidate margins (#432).

Reads the npz written by `eval_realword_detection.py --dump-rows` and
evaluates blends of the per-candidate PLL margin with two channel features
taken from the confusion table and the fastText vocab order:

    blended = margin + lam_log * log((obs_idx + 1) / (cand_idx + 1))
                      + lam_dl1 * [dl1 edit class]

FP-anchored operating points: the threshold tau is the quantile of the clean
instances' max blended margin (1% -> 99th percentile); true-top is the share
of covered recall instances whose true-correction blended margin exceeds tau.

Result on the en distilroberta PLL dump (68,428 rows, 2026-12-29):
  lam_log 0.25 / lam_dl1 8 -> true-top @ FP 1% = 32.5% (19.0% unblended),
  FP 2% 41.7%, FP 5% 53.3%, FP 10% 61.1%.

Usage:
  python scripts/realword_blend_analysis.py --dump rows.npz \
      --confusion eval/confusion/en.json --vocab models/en/fasttext.en.vocab.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np

FP_ANCHORS = (0.995, 0.99, 0.98, 0.95, 0.90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--blends", default=None,
                    help="comma-separated lam_log/lam_dl1 pairs (e.g. "
                         "'0/0,0.05/2,0.1/2,0.125/4'); default: the fixed grid")
    ap.add_argument("--ascii-alpha", action="store_true",
                    help="mask non-ASCII/non-alphabetic candidates to -inf")
    args = ap.parse_args()

    d = np.load(args.dump, allow_pickle=True)
    kind = d["kind"]
    key = d["key"]
    true_pos = d["true_pos"]
    offs = d["offsets"]
    margins = d["margins"]
    if args.confusion.endswith(".gz"):
        with gzip.open(args.confusion, "rt") as fh:
            confusion = json.load(fh)["table"]
    else:
        confusion = json.load(open(args.confusion))["table"]
    vocab = json.load(open(args.vocab))["word_to_idx"]

    rows = []
    skipped = 0
    for i in range(len(kind)):
        k = str(key[i])
        m = margins[offs[i]:offs[i + 1]].astype(np.float64)
        cands = [w for w in confusion.get(k, {}) if w in vocab and w != k]
        if len(cands) != len(m) or k not in vocab:
            skipped += 1
            continue
        obs_idx = vocab[k]
        cidx = np.array([vocab[c] for c in cands], dtype=np.float64)
        logratio = np.log((obs_idx + 1.0) / (cidx + 1.0))
        dl1 = np.array([1.0 if "dl1" in confusion[k][c] else 0.0 for c in cands])
        ok = np.array([1.0 if (c.isascii() and c.isalpha()) else 0.0 for c in cands])
        rows.append((int(kind[i]), int(true_pos[i]), m, logratio, dl1, ok))

    rec = [r for r in rows if r[0] == 0]
    cln = [r for r in rows if r[0] == 1]
    rec_cov = [r for r in rec if r[1] >= 0]
    print(f"rows {len(rows)} (skipped {skipped}) recall {len(rec)} "
          f"covered {len(rec_cov)} clean {len(cln)}", flush=True)

    def blended(r, lam_log, lam_dl1):
        s = r[2] + lam_log * r[3] + lam_dl1 * r[4]
        if args.ascii_alpha:
            s = np.where(r[5] > 0, s, -np.inf)
        return s

    def evaluate(lam_log, lam_dl1):
        fp_max = np.array([blended(r, lam_log, lam_dl1).max() for r in cln])
        out = {}
        for q in FP_ANCHORS:
            tau = float(np.quantile(fp_max, q))
            tt = np.mean([blended(r, lam_log, lam_dl1)[r[1]] > tau
                          for r in rec_cov])
            out[q] = (round(tau, 3), round(float(tt) * 100, 2))
        return out

    if args.blends:
        grid = [(float(a), float(b)) for a, b in
                (item.split("/") for item in args.blends.split(","))]
    else:
        grid = [(a, b) for a in (0.0, 0.25, 0.5, 1.0, 2.0)
                for b in (0.0, 1.0, 2.5, 5.0)]
    best = (0.0, None)
    for lam_log, lam_dl1 in grid:
        o = evaluate(lam_log, lam_dl1)
        print(f"lam_log {lam_log:<4} lam_dl1 {lam_dl1:<4} | "
              f"FP0.5% {o[0.995][1]:5} | FP1% tau {o[0.99][0]:8} true-top {o[0.99][1]:5} | "
              f"FP2% {o[0.98][1]:5} | FP5% {o[0.95][1]:5} | FP10% {o[0.90][1]:5}",
              flush=True)
        if o[0.99][1] > best[0]:
            best = (o[0.99][1], (lam_log, lam_dl1))
    print("best FP1% true-top:", best)


if __name__ == "__main__":
    main()
