#!/usr/bin/env python3
"""Oracle upper bound for confusion-table v3 candidate selection (issue #480).

Given the fixed-tokenizer PLL+blend candidate dump over the v3 slate, for
each channel-prior blend (log, dl1):

  1. the FP-anchored gate-table family: base (dl1/dl2) candidates always
     admitted, v3-new candidates admitted iff margin > t — coverage /
     true-top at the FP 1% anchor (the best a margin threshold can do);
  2. the oracle ceiling at the coverage target: pick the highest-true-margin
     newly covered instances up to the coverage target (requires labels),
     with the clean threshold set by the matching margin gate.

If the oracle ceiling is below the v2 bar, no candidate-selection rule over
the v3 table can clear it for that scorer.

Usage (HF Jobs CPU):
  python scripts/confusion_v3_oracle.py --dump dump.npz \
      --confusion eval/confusion/en.v3.json.gz \
      --eval eval/realword/en.json --vocab models/en/fasttext.en.vocab.json \
      --dump-blend 0.25,8 --blends "0.25,8;0.5,4;0.5,8;0.75,10" \
      --coverage-target 0.70 --report out.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

FP_ANCHOR = 0.99
V2_CODES = {"dl1", "dl2"}


def load_table(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            return json.load(fh)["table"]
    return json.loads(path.read_text())["table"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--dump-blend", default="0.25,8")
    ap.add_argument("--blends", default="0.25,8")
    ap.add_argument("--coverage-target", type=float, default=0.70)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    table = load_table(args.confusion)
    vocab = json.loads(Path(args.vocab).read_text())["word_to_idx"]
    ev = json.loads(Path(args.eval).read_text())
    d = np.load(args.dump, allow_pickle=True)
    kind, dkey, dtp, offs, marg = (d["kind"], d["key"], d["true_pos"],
                                   d["offsets"], d["margins"].astype(np.float64))
    recall_idx = np.nonzero(kind == 0)[0]
    clean_idx = np.nonzero(kind == 1)[0]
    dl_blend = tuple(float(x) for x in args.dump_blend.split(","))
    blends = [tuple(float(x) for x in b.split(",")) for b in args.blends.split(";")]

    slates = {}

    def slate(k):
        sl = slates.get(k)
        if sl is None:
            row = table.get(k, {})
            cands = [w for w in row if w in vocab and w != k]
            isbase = np.array([bool(V2_CODES & set(row[c])) for c in cands], bool)
            dl1 = np.array([("dl1" in row[c]) for c in cands], bool)
            obs_idx = vocab[k]
            cidx = np.array([vocab[c] for c in cands], dtype=np.float64)
            logratio = np.log((obs_idx + 1.0) / (cidx + 1.0))
            sl = (cands, isbase, dl1, logratio)
            slates[k] = sl
        return sl

    def transform(m, logratio, dl1, blend):
        return m + (blend[0] - dl_blend[0]) * logratio + (blend[1] - dl_blend[1]) * dl1

    # align recall instances once: store (v2 flag, raw parts) per scoreable row
    n_instances = 0
    rec_rows = []  # (is_v2, m_array, logratio, dl1, tpf)
    r = 0
    for pair in ev["pairs"]:
        typo, corr = pair["typo"], pair["correction"]
        if typo not in vocab or corr not in vocab:
            continue
        cands, isbase, dl1, logratio = slate(typo)
        tpf = cands.index(corr) if corr in cands else -1
        for _ in pair["contexts"]:
            n_instances += 1
            matched = False
            if r < len(recall_idx):
                ri = recall_idx[r]
                if (str(dkey[ri]) == typo and int(dtp[ri]) == tpf
                        and (offs[ri + 1] - offs[ri]) == len(cands)):
                    matched = True
                    r += 1
                    m = marg[offs[ri]:offs[ri + 1]]
                    rec_rows.append((bool(isbase[tpf]) if tpf >= 0 else None,
                                     m, logratio, dl1.astype(np.float64), tpf))
            if not matched:
                rec_rows.append((None, None, None, None, -1))
    assert r == len(recall_idx)
    print(f"recall {n_instances} instances; "
          f"{sum(1 for x in rec_rows if x[0] is True)} v2-covered, "
          f"{sum(1 for x in rec_rows if x[0] is False)} new", flush=True)

    clean_rows = []
    for ci in clean_idx:
        k = str(dkey[ci])
        cands, isbase, dl1, logratio = slate(k)
        m = marg[offs[ci]:offs[ci + 1]]
        assert len(cands) == len(m)
        clean_rows.append((m, isbase, dl1.astype(np.float64), logratio))

    target_covered = int(np.ceil(args.coverage_target * n_instances))
    report = {"n_instances": n_instances, "coverage_target": args.coverage_target,
              "target_covered_instances": target_covered, "blends": {}}

    for blend in blends:
        v2_true, new_true = [], []
        for is_v2, m, logratio, dl1, tpf in rec_rows:
            if is_v2 is None or tpf < 0:
                continue
            m2 = transform(m, logratio, dl1, blend)
            (v2_true if is_v2 else new_true).append(float(m2[tpf]))
        v2_true = np.array(v2_true)
        new_true = np.array(new_true)

        base_max = np.empty(len(clean_rows))
        extras = []
        for i, (m, isbase, dl1, logratio) in enumerate(clean_rows):
            m2 = transform(m, logratio, dl1, blend)
            base_max[i] = float(m2[isbase].max()) if isbase.any() else -np.inf
            extras.append(m2[~isbase])

        def tau_for_gate(t):
            out = np.empty(len(extras))
            for i, ex in enumerate(extras):
                hi = ex[ex > t] if ex.size else ex
                out[i] = max(base_max[i], float(hi.max()) if hi.size else -np.inf)
            return float(np.quantile(out, FP_ANCHOR))

        thresholds = [-np.inf, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0,
                      13.0, 14.0, 15.0, 16.0, np.inf]
        gate_table = []
        for t in thresholds:
            tau = tau_for_gate(t)
            covered = len(v2_true) + int((new_true > t).sum())
            hits = int((v2_true > tau).sum()) + int((new_true > max(t, tau)).sum())
            gate_table.append({
                "t": None if np.isinf(t) else float(t),
                "tau": round(tau, 4), "coverage": round(covered / n_instances, 4),
                "covered_scoreable": covered, "hits": hits,
                "true_top_fp1": round(hits / covered, 4) if covered else None,
            })

        tau_v2 = float(np.quantile(base_max, FP_ANCHOR))
        hits_v2 = int((v2_true > tau_v2).sum())
        extra_hits = int((new_true > tau_v2).sum())
        need_new = max(target_covered - len(v2_true), 0)
        ceiling_covered = len(v2_true) + need_new
        ceiling_tt = (hits_v2 + min(extra_hits, need_new)) / ceiling_covered

        order = np.sort(new_true)[::-1]
        n_add = need_new
        sel = order[:n_add]
        t_min = float(sel[-1]) if len(sel) else 0.0
        tau_oracle = tau_for_gate(t_min)
        hits_oracle = int((v2_true > tau_oracle).sum()) + int((sel > tau_oracle).sum())

        row = {
            "blend": {"log": blend[0], "dl1": blend[1]},
            "v2_covered": int(len(v2_true)),
            "new_covered_total": int(len(new_true)),
            "v2_true_hits_at_v2_tau": hits_v2,
            "tau_v2_clean_base_only": round(tau_v2, 4),
            "new_true_margins_above_v2_tau": extra_hits,
            "need_new_instances": int(need_new),
            "ceiling_true_top_at_v2_tau_and_target_cov": round(ceiling_tt, 4),
            "oracle_top_n": {
                "n_add": int(n_add),
                "min_selected_true_margin": round(t_min, 4),
                "tau": round(tau_oracle, 4),
                "coverage": round(ceiling_covered / n_instances, 4),
                "hits": hits_oracle,
                "true_top_fp1": round(hits_oracle / ceiling_covered, 4),
            },
            "new_true_margin_quantiles": {
                "gt0": int((new_true > 0).sum()),
                "gt5": int((new_true > 5).sum()),
                "gt10": int((new_true > 10).sum()),
                "gt13.8": int((new_true > 13.8).sum()),
                "gt15": int((new_true > 15).sum()),
            },
            "gate_table": gate_table,
        }
        report["blends"][f"log={blend[0]:g},dl1={blend[1]:g}"] = row
        print(f"blend log={blend[0]:g} dl1={blend[1]:g}: tau_v2={tau_v2:.3f} "
              f"v2_hits={hits_v2} new>tau_v2={extra_hits} need_new={need_new} "
              f"ceiling={ceiling_tt:.4f} oracle={hits_oracle}/{ceiling_covered}="
              f"{hits_oracle / ceiling_covered:.4f}", flush=True)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
