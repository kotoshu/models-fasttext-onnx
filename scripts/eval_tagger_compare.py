#!/usr/bin/env python3
"""Same-slice GECToR tagger baseline for the S2b LevT adoption gate (#426).

Loads a trained token-classification checkpoint, decodes an eval slice of
gector jsonl rows with the standard GECToR iterative scheme (argmax label per
word, up to --rounds re-encodes), and reports the token-level P/R/F0.5
(gold_score edit metric — the same one train_levt_hf.py uses) plus batch-1
latency, so the LevT prototype can be compared against a tagger trained on
the same slice and encoder.

Usage (HF Jobs):
  python eval_tagger_compare.py --model /out/gec/sameslice-tagger/r1s2/final \
      --base-model distilroberta-base --eval /d2/en_eval800.jsonl \
      --rounds 4 --out /out/tagger-compare.json
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from train_levt_hf import labels_to_tgt, report_scores

_KEEP = "$KEEP"


def apply_label(tok, lab):
    """Return a list of output tokens for one source token + its label."""
    if lab == _KEEP:
        return [tok]
    if lab == "$DELETE":
        return []
    if lab.startswith("$REPLACE_"):
        return [lab[len("$REPLACE_"):]]
    if lab.startswith("$APPEND_"):
        return [tok, lab[len("$APPEND_"):]]
    if lab.startswith("$MERGE_"):
        return [lab[len("$MERGE_"):]]
    if lab == "$TRANSFORM_CASE_CAPITALIZE":
        return [tok.capitalize()]
    if lab == "$TRANSFORM_CASE_LOWER":
        return [tok.lower()]
    if lab == "$TRANSFORM_CASE_UPPER":
        return [tok.upper()]
    return [tok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-model", default="distilroberta-base")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--max-words", type=int, default=128)
    ap.add_argument("--max-latency", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)

    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tkw = {"add_prefix_space": True} if "roberta" in args.base_model.lower() else {}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, **tkw)
    model = AutoModelForTokenClassification.from_pretrained(args.model).to(device).eval()
    id2label = model.config.id2label

    rows = []
    with open(args.eval) as f:
        for line in f:
            d = json.loads(line)
            src = d["src_tokens"][:args.max_words]
            tgt = labels_to_tgt(d["src_tokens"], d["labels"])[:args.max_words]
            if src and tgt:
                rows.append((src, tgt))

    @torch.no_grad()
    def decode(seqs, rounds):
        hyps = [list(s) for s in seqs]
        for _ in range(rounds):
            enc = tokenizer(hyps, is_split_into_words=True, padding=True,
                            truncation=True, max_length=args.max_words * 4,
                            return_tensors="pt")
            word_ids = [enc.word_ids(batch_index=b) for b in range(len(hyps))]
            enc_dev = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc_dev).logits
            preds = logits.argmax(-1).cpu()
            new_hyps = []
            for b in range(len(hyps)):
                n_words = len(hyps[b])
                w_to_sub = {}
                for s_idx, w in enumerate(word_ids[b]):
                    if w is not None and w < n_words and w not in w_to_sub:
                        w_to_sub[w] = s_idx
                new_toks = []
                for w in range(n_words):
                    s_idx = w_to_sub.get(w)
                    if s_idx is None:
                        new_toks.append(hyps[b][w])
                        continue
                    lab = id2label[int(preds[b, s_idx])]
                    new_toks.extend(apply_label(hyps[b][w], lab))
                new_hyps.append(new_toks)
            if new_hyps == hyps:
                break
            hyps = new_hyps
        return hyps

    t0 = time.time()
    preds = decode([s for s, _ in rows], args.rounds)
    total_ms = (time.time() - t0) * 1000
    triples = [(src, tgt, pred) for (src, tgt), pred in zip(rows, preds)]
    scores = report_scores(triples)

    n_lat = min(args.max_latency, len(rows))
    t0 = time.time()
    for src, _ in rows[:n_lat]:
        decode([src], args.rounds)
    bs1_ms = (time.time() - t0) * 1000 / max(1, n_lat)

    doc = {
        "model": args.model, "rounds": args.rounds, "eval_rows": len(rows),
        "scores": scores,
        "latency_ms_per_sentence": round(total_ms / max(1, len(rows)), 2),
        "latency_ms_per_sentence_batch1": round(bs1_ms, 2),
    }
    print(json.dumps(doc, indent=1))
    if args.out:
        import os
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(doc, f, indent=1)


if __name__ == "__main__":
    main()
