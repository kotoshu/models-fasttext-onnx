#!/usr/bin/env python3
"""Grid-select a cross-encoder ensemble on real-word dev dumps (#511 round 3).

Round 2 selected the channel-prior blend on the 3,000-instance GitHub-domain
dev split only for three fixed blend points. Round 3 adds two larger,
sentence-disjoint real-typo splits (`scripts/realword_real_typo_split.py`):
`real_dev` (4,681 real error contexts + 12,000 clean eligible tokens) and the
error-only `real_train_errors_dev` dump (23,730 real error contexts, not used
to train the round-2 encoders).

This script replays an ensemble grid over the full slate dumps
(`scripts/realword_dev_dump.py` for dev, `scripts/eval_realword_detection.py
--dump-rows` for the frozen gate), with the same standardization as
`realword_ensemble_replay.py`:

    score(cand) = sum_m w_m * (S / sd_m) * margin_m
                  + lam_log * log((obs_idx+1)/(cand_idx+1))
                  + lam_dl1 * [dl1]

`S` is the dev standard deviation of the first named model and `sd_m` the dev
standard deviation of model m. Two dev criteria are reported, both computed
without looking at the frozen gate:

  * unweighted -- covered true-top at the 1% clean-anchor threshold on the
    dev split (the frozen-gate metric);
  * class-weighted (`--target-dl1`) -- the same with dl1/non-dl1 covered
    errors reweighted so their dl1 share matches the corpus-wide covered-edit
    share (0.7488), because the cap-3-contexts-per-pair dev split over-represents
    dl1 pairs.

For the top `--top` configurations of each criterion the frozen gate is
reported: covered true-top at the 99th-percentile clean threshold and at the
strict FP <= 1% threshold (the largest threshold with at most
floor(0.01 * n_clean) clean tokens flagged), frozen top-1, the FP cost of
60% true-top, and the flag rate.

Usage:
  python scripts/realword_ensemble_select.py \
      --confusion eval/confusion/en.json \
      --vocab models/en/fasttext.en.vocab.json \
      --dev-dumps mbert=dev/mbert-combined.npz,rbase=dev/rbase-combined.npz,deberta=dev/deberta-combined.npz \
      --frozen-dumps mbert=frz/mbert.npz,rbase=frz/rbase.npz,deberta=frz/deberta.npz \
      --weight-step 0.05 --target-dl1 0.7488 --out report.json

Add `--dev2-dumps` with the same model names to append an error-only dev
dump (for example the real_train_errors_dev dumps) to the grid rows.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realword_ensemble_replay import load_dump, merge_rows, scale_stats  # noqa: E402


def parse_named(spec):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if item:
            name, _, path = item.partition("=")
            out.append((name.strip(), path.strip()))
    return out


def align(named):
    rows = merge_rows([r for _, r in named])
    return [(n, r) for n, r in named], [t for t in rows if all(x is not None for x in t)]


def pack(named, rows, ratios):
    names = [n for n, _ in named]
    ms = [[] for _ in names]
    lrs, dl1s, starts, kind, tpflat = [], [], [0], [], []
    for tup in rows:
        r0 = tup[0]
        n = len(r0["m"])
        for k, name in enumerate(names):
            ms[k].append(ratios[name] * tup[k]["m"])
        lrs.append(r0["lr"]); dl1s.append(r0["dl1"]); kind.append(r0["kind"])
        starts.append(starts[-1] + n)
        tpflat.append(starts[-2] + r0["tp"] if r0["kind"] == 0 and r0["tp"] >= 0 else -1)
    d = {"starts": np.array(starts[:-1], dtype=np.int64), "kind": np.array(kind, dtype=np.int8),
         "tpflat": np.array(tpflat, dtype=np.int64), "lr": np.concatenate(lrs),
         "dl1": np.concatenate(dl1s), "names": names}
    for k in range(len(names)):
        d[f"m{k}"] = np.concatenate(ms[k])
    return d


def concat(A, B):
    nA = len(A["m0"])
    out = {"names": A["names"],
           "starts": np.concatenate([A["starts"], B["starts"] + nA]),
           "kind": np.concatenate([A["kind"], B["kind"]]),
           "tpflat": np.concatenate([A["tpflat"], np.where(B["tpflat"] >= 0, B["tpflat"] + nA, -1)]),
           "lr": np.concatenate([A["lr"], B["lr"]]), "dl1": np.concatenate([A["dl1"], B["dl1"]])}
    for i in range(len(A["names"])):
        out[f"m{i}"] = np.concatenate([A[f"m{i}"], B[f"m{i}"]])
    return out


def margins(P, w, l, d):
    m = np.zeros_like(P["m0"])
    for i, wi in enumerate(w):
        if wi:
            m = m + wi * P[f"m{i}"]
    if l:
        m = m + l * P["lr"]
    if d:
        m = m + d * P["dl1"]
    return m


def error_arrays(P, m):
    mx = np.maximum.reduceat(m, P["starts"])
    clean = mx[P["kind"] == 1]
    err_rows = np.where(P["kind"] == 0)[0]
    tp = P["tpflat"][err_rows]
    cov = tp >= 0
    return mx, clean, err_rows, tp, cov, m[tp[cov]]


def dev_scores(P, w, l, d, target):
    m = margins(P, w, l, d)
    _, clean, _, tp, cov, et = error_arrays(P, m)
    tau = float(np.quantile(clean, 0.99))
    tt = float((et > tau).mean()) if len(et) else 0.0
    wtt = None
    if target is not None and len(et):
        dl1t = P["dl1"][tp[cov]] > 0
        p = float(dl1t.mean())
        wd = (target / (1.0 - target)) * ((1.0 - p) / p)
        ww = np.where(dl1t, wd, 1.0)
        wtt = float(((et > tau) * ww).sum() / ww.sum())
    return tt, wtt


def frozen_scores(P, w, l, d, want_top1=True):
    m = margins(P, w, l, d)
    mx, clean, err_rows, tp, cov, et = error_arrays(P, m)
    n = len(clean)
    tau = float(np.quantile(clean, 0.99))
    k = int(np.floor(0.01 * n))
    sc = np.sort(clean)[::-1]
    tau_s = float(sc[k]) if k < n else float("-inf")
    out = {
        "tt": round(float((et > tau).mean()), 6),
        "fp": round(float((clean > tau).mean()), 6),
        "tt_strict": round(float((et > tau_s).mean()), 6),
        "fp_strict": round(float((clean > tau_s).mean()), 6),
        "flag_rate": round(float((mx[P["kind"] == 0] > tau).mean()), 6),
        "fp_at_60": round(float((clean > np.quantile(et, 0.40)).mean()), 6),
        "n_err": int((P["kind"] == 0).sum()), "n_cov": int(cov.sum()), "n_clean": int(n),
    }
    if want_top1:
        corr = 0
        for r in err_rows[cov]:
            seg = m[P["starts"][r]:P["starts"][r + 1]]
            corr += int(np.argmax(seg) == (P["tpflat"][r] - P["starts"][r]))
        out["top1"] = round(corr / max(1, len(err_rows[cov])), 6)
    return out


def weight_grid(k, step):
    n = int(round(1.0 / step))
    if abs(n * step - 1.0) > 1e-9:
        raise SystemExit("--weight-step must divide 1 evenly")
    out = []

    def rec(prefix, remaining):
        if len(prefix) == k - 1:
            out.append(tuple(round(p * step, 4) for p in prefix + [remaining]))
            return
        for p in range(remaining + 1):
            rec(prefix + [p], remaining - p)

    rec([], n)
    return out


def parse_grid(spec):
    return [float(x) for x in spec.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--dev-dumps", required=True, help="name=path,... (first name is the scale reference)")
    ap.add_argument("--dev2-dumps", default="", help="optional error-only dev dumps appended to the dev rows")
    ap.add_argument("--frozen-dumps", required=True, help="name=path,...")
    ap.add_argument("--weight-step", type=float, default=0.05)
    ap.add_argument("--log-grid", default="0,0.025,0.05,0.075,0.1")
    ap.add_argument("--dl1-grid", default="0.5,1,1.5,2,2.5,3")
    ap.add_argument("--target-dl1", type=float, default=0.7488)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    t0 = time.time()

    if args.confusion.endswith(".gz"):
        with gzip.open(args.confusion, "rt") as fh:
            confusion = json.load(fh)["table"]
    else:
        confusion = json.load(open(args.confusion))["table"]
    vocab = json.load(open(args.vocab))["word_to_idx"]

    dev_named = [(n, load_dump(p, confusion, vocab)) for n, p in parse_named(args.dev_dumps)]
    names = [n for n, _ in dev_named]
    _, dev_rows = align(dev_named)
    sd = {}
    for k, (n, rows) in enumerate(dev_named):
        valid = [r for r in rows if r is not None]
        sd[n] = float(scale_stats(valid)[1])
    S = sd[names[0]]
    ratios = {n: S / sd[n] for n in names}
    D = pack(dev_named, dev_rows, ratios)
    if args.dev2_dumps:
        dev2_named = [(n, load_dump(p, confusion, vocab)) for n, p in parse_named(args.dev2_dumps)]
        if [n for n, _ in dev2_named] != names:
            raise SystemExit("--dev2-dumps must name the same models as --dev-dumps")
        _, dev2_rows = align(dev2_named)
        D = concat(D, pack(dev2_named, dev2_rows, ratios))
    frozen_named = [(n, load_dump(p, confusion, vocab)) for n, p in parse_named(args.frozen_dumps)]
    if [n for n, _ in frozen_named] != names:
        raise SystemExit("--frozen-dumps must name the same models as --dev-dumps")
    _, frozen_rows = align(frozen_named)
    F = pack(frozen_named, frozen_rows, ratios)
    print(f"dev rows {len(D['kind'])} ({int((D['kind'] == 1).sum())} clean), "
          f"frozen rows {len(F['kind'])} ({int((F['kind'] == 1).sum())} clean), "
          f"ratios { {n: round(v, 4) for n, v in ratios.items()} } ({time.time() - t0:.1f}s)", flush=True)

    combos = weight_grid(len(names), args.weight_step)
    blends = [(l, d) for l in parse_grid(args.log_grid) for d in parse_grid(args.dl1_grid)]
    res = []
    for w in combos:
        for l, d in blends:
            tt, wtt = dev_scores(D, w, l, d, args.target_dl1)
            res.append((tt, wtt if wtt is not None else float("nan"), w, l, d))
    print(f"evaluated {len(res)} configurations ({time.time() - t0:.1f}s)", flush=True)

    def report(key, label):
        top = sorted(res, key=lambda x: -x[key])[:args.top]
        out = []
        for tt, wtt, w, l, d in top:
            fz = frozen_scores(F, w, l, d)
            out.append({"weights": {n: w[i] for i, n in enumerate(names)}, "blend": {"log": l, "dl1": d},
                        "dev_true_top_fp1": round(tt, 6), "dev_weighted_true_top_fp1": round(wtt, 6),
                        "frozen": fz})
            print(f"  [{label}] dev_tt={tt:.4f} dev_wtt={wtt:.4f} frozen_tt={fz['tt']:.5f} "
                  f"frozen_fp={fz['fp']:.5f} strict_tt={fz['tt_strict']:.5f} strict_fp={fz['fp_strict']:.5f} "
                  f"top1={fz['top1']:.5f} fp@60={fz['fp_at_60']:.5f} w={w} blend={l}/{d}", flush=True)
        return out

    print("\nTop by unweighted dev true-top@FP1:", flush=True)
    top_unweighted = report(0, "unweighted")
    report_out = {"dev_rows": int(len(D["kind"])), "frozen_rows": int(len(F["kind"])),
                  "dev_sd": {n: round(v, 4) for n, v in sd.items()},
                  "ratios": {n: round(v, 5) for n, v in ratios.items()},
                  "weight_step": args.weight_step, "target_dl1": args.target_dl1,
                  "n_configs": len(res), "top_unweighted": top_unweighted}
    if args.target_dl1 is not None:
        print("\nTop by class-weighted dev true-top@FP1:", flush=True)
        report_out["top_weighted"] = report(1, "weighted")
    report_out["elapsed_s"] = round(time.time() - t0, 1)
    if args.out:
        Path(args.out).write_text(json.dumps(report_out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
