#!/usr/bin/env python3
"""Observed-word absolute PLL for the frozen real-word eval rows (#511).

Computes `obs_pll = PLL(observed_core | sentence)` with the fixed-tokenizer
masked-LM PLL scorer for every row of the frozen v2 eval in the exact
`eval_realword_detection.py` order (recall rows, then the seeded clean
sample), batched across instances. Used to replay feature-reranker models
offline on a candidate-margin dump (`--scorer feat` recomputes it online).
Rows are keyed so they can be aligned against `--dump-rows` output.

Usage (HF Jobs):
  python scripts/realword_frozen_obs_pll.py --lang en --out /out/frozen_obs_pll.npz \
      --model distilroberta-base --batch 512 --amp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_corpus import _clean_token  # noqa: E402
from realword_pll import MlmPllScorer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def row_candidates(conf, obs, vocab):
    return [w for w in conf.get(obs, {}) if w in vocab and w != obs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--clean-sample", type=int, default=4000)
    args = ap.parse_args()

    confusion = json.loads((REPO_ROOT / f"eval/confusion/{args.lang}.json").read_text())["table"]
    vocab = json.loads((REPO_ROOT / f"models/{args.lang}/fasttext.{args.lang}.vocab.json").read_text())["word_to_idx"]
    realword = json.loads((REPO_ROOT / f"eval/realword/{args.lang}.json").read_text())
    clean_lines = (REPO_ROOT / f"eval/realword/{args.lang}.clean.jsonl").read_text().splitlines()

    # (key, kind, sentence, idx) in harness dump order
    order = []
    for pair in realword["pairs"]:
        typo, correction = pair["typo"], pair["correction"]
        if typo not in vocab or correction not in vocab:
            continue
        cands = row_candidates(confusion, typo, vocab)
        if not cands:
            continue
        for ctx in pair["contexts"]:
            order.append((typo, 0, ctx["sentence"], ctx["idx"]))
    rng = np.random.default_rng(42)
    sample = rng.choice(len(clean_lines), size=min(args.clean_sample, len(clean_lines)), replace=False)
    for si in sample:
        sentence = clean_lines[si]
        for idx, raw_tok in enumerate(sentence.split()):
            tok = _clean_token(raw_tok)
            if not tok or tok not in vocab or tok not in confusion:
                continue
            if not row_candidates(confusion, tok, vocab):
                continue
            order.append((tok, 1, sentence, idx))

    scorer = MlmPllScorer(args.model, device=args.device, batch_size=args.batch,
                          amp=args.amp)
    slot_tok = scorer.slot_tok
    mask_id = scorer.mask_id

    # Build the masked rows for every locatable observed core; batch all rows.
    rows = []          # (seq, mask_pos, pid)
    inst_rows = []     # per order item: list of row indices, or None (unscoreable)
    for key, kind, sentence, idx in order:
        slot = slot_tok.slot(sentence, idx)
        if slot is None:
            inst_rows.append(None)
            continue
        core = sentence[slot.start:slot.end]
        single = slot.single_piece(core)
        if single is not None:
            left, pid = single
            seq = list(left) + [mask_id] + slot.right
            inst_rows.append(([len(rows)], [(len(rows), pid)]))
            rows.append((seq, len(left), [pid]))
            continue
        mrows = slot.masked_rows(core)
        if not mrows:
            inst_rows.append(None)
            continue
        base = len(rows)
        ids = []
        lookups = []
        for seq, pos, pid in mrows:
            ids.append(len(rows))
            lookups.append((len(rows), pid))
            rows.append((seq, pos, [pid]))
        inst_rows.append((ids, lookups))

    vals = scorer._forward(rows)  # list of [logp(pid)]
    obs_pll = np.full(len(order), np.nan, dtype=np.float32)
    for i, item in enumerate(inst_rows):
        if item is None:
            continue
        _, lookups = item
        obs_pll[i] = float(sum(vals[ri][0] for ri, _ in lookups))
    np.savez(args.out,
             key=np.asarray([o[0] for o in order], dtype=object),
             kind=np.asarray([o[1] for o in order], dtype=np.int8),
             obs_pll=obs_pll)
    print(f"wrote {args.out}: {len(order)} rows, {int(np.isnan(obs_pll).sum())} unscoreable, "
          f"{len(rows)} masked rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
