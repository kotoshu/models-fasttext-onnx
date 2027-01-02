#!/usr/bin/env python3
"""Dump cross-encoder margins on a held-out dev split (#511 round 2).

Scores every `split == "dev"` instance of a combined instances file with the
frozen-eval harness semantics (`XencScorer`: full confusion-table candidate
slate, max_len 512, max_pieces 8, unscoreable candidates at -inf) and writes
the same kind/key/true_pos/offsets/margins npz as the frozen probe dumps.
The dump allows blend weights, ensemble weights, per-class offsets and
threshold calibration to be selected on dev only, before a frozen probe.

Unlike `eval_dev` in train_realword_distill_reranker.py (max_len 128,
unscoreable candidates dropped), this uses the XencScorer path so dev rows
are produced exactly as the frozen `eval_realword_detection.py --scorer
xenc` probe scores them.

Usage (HF Jobs):
  python scripts/realword_dev_dump.py \
      --instances /in/combined_instances.jsonl \
      --model /out/mbert-combined/model-best \
      --confusion /d2/confusion/en.json \
      --vocab /d2/models/fasttext.en.vocab.json \
      --out-dump /out/rw2-dev/mbert-combined.npz \
      --out-json /out/rw2-dev/mbert-combined.json --amp --batch 512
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

FP_ANCHORS = (0.995, 0.99, 0.98, 0.95, 0.90)


def row_candidates(confusion, obs, vocab):
    return [w for w in confusion.get(obs, {}) if w in vocab and w != obs]


def load_dev(instances_path):
    dev = []
    with open(instances_path, encoding="utf-8") as fh:
        for line in fh:
            if '"split": "dev"' not in line:
                continue
            it = json.loads(line)
            if it.get("split") == "dev":
                dev.append(it)
    return dev


def operating_points(err_true, cln_max, anchors=FP_ANCHORS):
    et = np.asarray(err_true, dtype=np.float64)
    cm = np.asarray(cln_max, dtype=np.float64)
    out = []
    for q in anchors:
        tau = float(np.quantile(cm, q)) if cm.size else 0.0
        out.append({
            "fp_anchor": round(1.0 - q, 4),
            "tau": round(tau, 4),
            "true_top": round(float((et > tau).mean()), 4) if et.size else None,
            "fp_rate": round(float((cm > tau).mean()), 4),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out-dump", required=True)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--strict-tokenize", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--progress", type=int, default=200)
    ap.add_argument("--blends", default="0/0,0.05/2,0.1/2,0.125/4,0.25/8")
    args = ap.parse_args()

    t0 = time.time()
    confusion = json.loads(Path(args.confusion).read_text())["table"]
    vocab = json.loads(Path(args.vocab).read_text())["word_to_idx"]
    scorer = XencScorer(args.model, confusion_path=args.confusion,
                        vocab_path=args.vocab, device=args.device,
                        batch_size=args.batch, amp=args.amp,
                        strict=args.strict_tokenize)
    dev = load_dev(args.instances)
    print(f"dev instances {len(dev)} ({time.time() - t0:.1f}s)", flush=True)

    kind, key, true_pos, dump_marg = [], [], [], []
    n_unscoreable = 0
    for i, it in enumerate(dev):
        typo = it["typo"]
        candidates = row_candidates(confusion, typo, vocab)
        if it["kind"] == "error":
            corr = it["correction"]
            tp = candidates.index(corr) if corr in candidates else -1
            k = 0
        else:
            tp = -1
            k = 1
        if not candidates:
            continue
        marg = scorer.margins_ctx_words(typo, candidates, it["sentence"], it["idx"])
        if marg is None:
            n_unscoreable += 1
            continue
        kind.append(k)
        key.append(typo)
        true_pos.append(tp)
        dump_marg.append(marg)
        if args.progress and (i + 1) % args.progress == 0:
            print(f"[{time.time() - t0:7.1f}s] {i + 1}/{len(dev)}", flush=True)

    offs = np.cumsum([0] + [len(m) for m in dump_marg]).astype(np.int64)
    dump_path = Path(args.out_dump)
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dump_path,
             kind=np.array(kind, dtype=np.int8),
             key=np.array(key, dtype=object),
             true_pos=np.array(true_pos, dtype=np.int32),
             offsets=offs,
             margins=(np.concatenate(dump_marg).astype(np.float32)
                      if dump_marg else np.zeros(0, np.float32)))
    print(f"dumped {len(kind)} rows -> {dump_path} ({time.time() - t0:.1f}s)",
          flush=True)

    kind_a = np.array(kind)
    tp_a = np.array(true_pos)
    blends = []
    for item in args.blends.split(","):
        lam_l, lam_d = (float(x) for x in item.split("/"))
        blends.append((lam_l, lam_d))

    def describe(lam_l, lam_d, ascii_only=False):
        et, em, cm, t1, cls = [], [], [], [], []
        for r, (k, t, m) in enumerate(zip(kind, true_pos, dump_marg)):
            t = int(t)
            cands = row_candidates(confusion, key[r], vocab)
            c = confusion.get(key[r], {})
            oi = vocab[key[r]]
            ci = np.array([vocab[w] for w in cands], dtype=np.float64)
            lr = np.log((oi + 1.0) / (ci + 1.0))
            dl1 = np.array([1.0 if "dl1" in c[w] else 0.0 for w in cands])
            ok = np.array([1.0 if (w.isascii() and w.isalpha()) else 0.0 for w in cands])
            assert len(cands) == len(m), (key[r], len(cands), len(m))
            s = m.astype(np.float64) + lam_l * lr + lam_d * dl1
            if ascii_only:
                s = np.where(ok > 0, s, -np.inf)
            mx = float(s.max()) if s.size else -np.inf
            if k == 0:
                em.append(mx)
                if t >= 0:
                    et.append(float(s[t]))
                    t1.append(bool(s.size and np.argmax(s) == t and np.isfinite(s[t])))
                    cls.append(bool(dl1[t] > 0))
            else:
                cm.append(mx)
        et = np.array(et)
        cls = np.array(cls)
        ops = operating_points(et, cm)
        op1 = next(o for o in ops if o["fp_anchor"] == 0.01)
        tau = op1["tau"]
        return {
            "blend": {"log": lam_l, "dl1": lam_d},
            **({"ascii_alpha_filter": True} if ascii_only else {}),
            "top1": round(float(np.mean(t1)), 4) if t1 else None,
            "operating_points": ops,
            "true_top_fp1_dl1": round(float((et[cls] > tau).mean()), 4) if cls.any() else None,
            "true_top_fp1_non_dl1": round(float((et[~cls] > tau).mean()), 4) if (~cls).any() else None,
            "n_dl1": int(cls.sum()), "n_non_dl1": int((~cls).sum()),
            "flag_rate_fp1": round(float((np.array(em) > tau).mean()), 4),
        }

    variants = [describe(l, d) for l, d in blends]
    variants += [describe(0.125, 4.0, ascii_only=True)]
    doc = {
        "label": args.label,
        "language": "en",
        "scorer": "xenc",
        "model": args.model,
        "strict_tokenize": bool(args.strict_tokenize),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coverage": {
            "n_instances": len(dev),
            "scoreable_instances": int(len(kind)),
            "unscoreable_instances": int(n_unscoreable),
            "clean_eligible_tokens": int((kind_a == 1).sum()),
            "error_instances": int((kind_a == 0).sum()),
            "covered_error_instances": int(((kind_a == 0) & (tp_a >= 0)).sum()),
        },
        "elapsed_s": round(time.time() - t0, 1),
        "variants": variants,
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {p}", flush=True)
    for v in variants:
        op = next(o for o in v["operating_points"] if o["fp_anchor"] == 0.01)
        print(f"blend {v['blend']['log']}/{v['blend']['dl1']} top1={v['top1']} "
              f"true_top@FP1={op['true_top']} tau={op['tau']} "
              f"dl1={v['true_top_fp1_dl1']} non_dl1={v['true_top_fp1_non_dl1']}",
              flush=True)
    print("DEV_DUMP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
