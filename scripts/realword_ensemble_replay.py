#!/usr/bin/env python3
"""Replay cross-encoder ensembles on dev and frozen `--dump-rows` npz dumps (#511).

Every dump is scored with the frozen-eval harness semantics (full candidate
slate, `-inf` for unscoreable candidates). Per-model margins are standardized
with the dev-dump mean/std before averaging (`--standardize`, default on):
using dev statistics keeps the scales fixed without touching the frozen eval.

    score(candidate) = lam_log * log((obs_idx+1)/(cand_idx+1))
                     + lam_dl1 * [dl1]
                     + sum_m w_m * (S / sd_m) * margin_m
where S = sd of the first model and mu cancels (row constant). Ensembles are
selected on dev (`--dev-dumps`); `--frozen-dumps` reports the frozen gate
operating points at FP 1% for the same configuration.

Dumps are aligned by the ordered (kind, key, candidate-count, true_pos)
row signature; rows missing from any dump are dropped from the intersection.

Usage:
  python scripts/realword_ensemble_replay.py --confusion eval/confusion/en.json \
      --vocab models/en/fasttext.en.vocab.json \
      --dev-dumps mbert=dev/mbert.npz,rbase=dev/rbase.npz,deberta=dev/deberta.npz \
      --weights mbert=0.8,rbase=0.1,deberta=0.1 --blend 0.075/2
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np

FP_ANCHORS = (0.995, 0.99, 0.98, 0.95, 0.90)


def load_dump(path, confusion, vocab):
    d = np.load(path, allow_pickle=True)
    kind = d["kind"]
    key = d["key"]
    true_pos = d["true_pos"]
    offs = d["offsets"]
    margins = d["margins"]
    rows = []
    for i in range(len(kind)):
        k = str(key[i])
        m = margins[offs[i]:offs[i + 1]].astype(np.float64)
        cands = [w for w in confusion.get(k, {}) if w in vocab and w != k]
        if k not in vocab or len(cands) != len(m):
            rows.append(None)
            continue
        obs_idx = vocab[k]
        cidx = np.array([vocab[c] for c in cands], dtype=np.float64)
        lr = np.log((obs_idx + 1.0) / (cidx + 1.0))
        dl1 = np.array([1.0 if "dl1" in confusion[k][c] else 0.0 for c in cands])
        ok = np.array([1.0 if (c.isascii() and c.isalpha()) else 0.0 for c in cands])
        rows.append({
            "sig": (int(kind[i]), k, len(cands), int(true_pos[i])),
            "kind": int(kind[i]), "tp": int(true_pos[i]),
            "n": len(cands), "m": m, "lr": lr, "dl1": dl1, "ok": ok,
        })
    return rows


def align_pair(ref, other, window=64):
    """Order-preserving map ref index -> other index on matching row
    signatures, skipping the few rows a model marks unscoreable."""
    out = {}
    i = j = 0
    n, m = len(ref), len(other)
    while i < n and j < m:
        if ref[i]["sig"] == other[j]["sig"]:
            out[i] = j
            i += 1
            j += 1
            continue
        found_j = None
        for jj in range(j + 1, min(m, j + window + 1)):
            if other[jj]["sig"] == ref[i]["sig"]:
                found_j = jj
                break
        found_i = None
        for ii in range(i + 1, min(n, i + window + 1)):
            if ref[ii]["sig"] == other[j]["sig"]:
                found_i = ii
                break
        if found_j is not None and (found_i is None or (found_j - j) <= (found_i - i)):
            j = found_j
        elif found_i is not None:
            i = found_i
        else:
            i += 1
            j += 1
    return out


def merge_rows(row_lists):
    """Align ordered dumps on their (kind, key, ncand, true_pos) signature;
    the first dump is the reference, rows missing from any dump are dropped."""
    ref = row_lists[0]
    maps = [{i: i for i in range(len(ref))}]
    for other in row_lists[1:]:
        maps.append(align_pair(ref, other))
    out = []
    for i in range(len(ref)):
        idxs = [mp.get(i) for mp in maps]
        if any(x is None for x in idxs):
            continue
        out.append(tuple(row_lists[k][idxs[k]] for k in range(len(row_lists))))
    return out


def scale_stats(rows):
    vals = np.concatenate([r["m"][np.isfinite(r["m"])] for r in rows])
    return float(vals.mean()), float(vals.std())


def evaluate(aligned, names, weights, ratios, lam_log, lam_dl1, ascii_alpha=False):
    et, em, cm, t1 = [], [], [], []
    for tup in aligned:
        r0 = tup[0]
        s = lam_log * r0["lr"] + lam_dl1 * r0["dl1"]
        for name, r in zip(names, tup):
            w = weights.get(name, 0.0)
            if w:
                s = s + w * ratios[name] * r["m"]
        if ascii_alpha:
            s = np.where(r0["ok"] > 0, s, -np.inf)
        mx = float(s.max())
        if r0["kind"] == 0:
            em.append(mx)
            if r0["tp"] >= 0:
                et.append(float(s[r0["tp"]]))
                t1.append(bool(np.argmax(s) == r0["tp"] and np.isfinite(s[r0["tp"]])))
        else:
            cm.append(mx)
    et = np.array(et)
    em = np.array(em)
    cm = np.array(cm)
    ops = []
    for q in FP_ANCHORS:
        tau = float(np.quantile(cm, q)) if cm.size else 0.0
        ops.append({
            "fp_anchor": round(1.0 - q, 4),
            "tau": round(tau, 4),
            "true_top": round(float((et > tau).mean()), 4) if et.size else None,
            "flag_rate": round(float((em > tau).mean()), 4) if em.size else None,
            "fp_rate": round(float((cm > tau).mean()), 4),
        })
    return {"n_error": int(et.size), "n_clean": int(cm.size),
            "top1": round(float(np.mean(t1)), 4) if t1 else None,
            "operating_points": ops}


def parse_named(spec):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, path = item.partition("=")
        out.append((name, path))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--dev-dumps", default="", help="name=path,...")
    ap.add_argument("--frozen-dumps", default="", help="name=path,...")
    ap.add_argument("--weights", required=True, help="name=w[,name=w...]")
    ap.add_argument("--blend", default="0/0", help="lam_log/lam_dl1")
    ap.add_argument("--ascii-alpha", action="store_true")
    ap.add_argument("--no-standardize", action="store_true")
    args = ap.parse_args()

    if args.confusion.endswith(".gz"):
        with gzip.open(args.confusion, "rt") as fh:
            confusion = json.load(fh)["table"]
    else:
        confusion = json.load(open(args.confusion))["table"]
    vocab = json.load(open(args.vocab))["word_to_idx"]
    lam_log, lam_dl1 = (float(x) for x in args.blend.split("/"))
    weights = {}
    for item in args.weights.split(","):
        n, _, w = item.partition("=")
        weights[n.strip()] = float(w)

    dev_specs = parse_named(args.dev_dumps)
    frz_specs = parse_named(args.frozen_dumps)
    dev_rows = [(n, load_dump(p, confusion, vocab)) for n, p in dev_specs]
    frz_rows = [(n, load_dump(p, confusion, vocab)) for n, p in frz_specs]

    ratios = {}
    if args.no_standardize:
        for n in [n for n, _ in dev_rows] + [n for n, _ in frz_specs]:
            ratios[n] = 1.0
    else:
        base_sd = None
        for n, rows in dev_rows:
            valid = [r for r in rows if r is not None]
            _, sd = scale_stats(valid)
            if base_sd is None:
                base_sd = sd
            ratios[n] = base_sd / sd
            print(f"dev scale {n}: mean {scale_stats(valid)[0]:.3f} sd {sd:.3f} "
                  f"ratio {ratios[n]:.4f}", flush=True)
        # a model with no dev dump must supply its sd via --no-standardize
        for n, _ in frz_specs:
            ratios.setdefault(n, 1.0)

    result = {}
    if dev_rows:
        names = [n for n, _ in dev_rows]
        aligned = merge_rows([rows for _, rows in dev_rows])
        aligned = [t for t in aligned if all(r is not None for r in t)]
        result["dev"] = evaluate(aligned, names, weights, ratios, lam_log, lam_dl1,
                                 args.ascii_alpha)
    if frz_rows:
        names = [n for n, _ in frz_rows]
        aligned = merge_rows([rows for _, rows in frz_rows])
        aligned = [t for t in aligned if all(r is not None for r in t)]
        result["frozen"] = evaluate(aligned, names, weights, ratios, lam_log, lam_dl1,
                                    args.ascii_alpha)
    print(json.dumps({"weights": weights, "blend": {"log": lam_log, "dl1": lam_dl1},
                      "ascii_alpha": args.ascii_alpha, "ratios": ratios,
                      "result": result}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
