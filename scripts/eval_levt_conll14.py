#!/usr/bin/env python3
"""Decode CoNLL-14 sources with a saved S2b LevT edit decoder (#426).

Loads the model saved by train_levt_hf.py --save-dir (state_dict.pt +
meta.json with base_model + insertion vocab), runs the same predict -> apply
decode loop with early exit, and writes corrected sentences (one per line)
for the official M2 scorer.

Usage (HF Jobs):
  python eval_levt_conll14.py --model-dir /out/levt-en-full \
      --sources /code/conll14_sources.txt --out /out/levt/conll14.levt.txt --rounds 2
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from train_levt_hf import LevTEditModel, count_words, featurize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)

    from transformers import AutoTokenizer

    meta = json.load(open(f"{args.model_dir}/meta.json"))
    base_model = meta["base_model"]
    ins_list = meta["ins_list"]
    max_words = int(meta.get("max_words", 48))
    id2tok = {i + 1: w for i, w in enumerate(ins_list)}
    tkw = {"add_prefix_space": True} if "roberta" in base_model.lower() else {}
    tokenizer = AutoTokenizer.from_pretrained(base_model, **tkw)
    model = LevTEditModel(base_model, len(ins_list) + 1).to(device)
    model.load_state_dict(torch.load(f"{args.model_dir}/state_dict.pt", map_location=device))
    model.eval()
    max_tok = max_words * 4 + 2

    lines = [l.rstrip("\n") for l in open(args.sources)]
    seqs = [l.split()[:max_words] for l in lines]

    @torch.no_grad()
    def decode(batch_hys):
        hys = [list(s) for s in batch_hys]
        active = [i for i in range(len(hys)) if hys[i]]
        for _ in range(args.rounds):
            if not active:
                break
            batch = [hys[i] for i in active]
            input_ids, attention_mask, word_ids = featurize(tokenizer, batch, device, max_tok)
            n_words = count_words(word_ids)
            del_logits, gate_logits, tok_logits, _ = model(
                input_ids, attention_mask, word_ids, n_words)
            nxt = []
            for j, b in enumerate(active):
                n = n_words[j]
                d = (torch.sigmoid(del_logits[j, :n]) > 0.5).tolist()
                g = (torch.sigmoid(gate_logits[j, :n + 1]) > 0.5).tolist()
                ids = tok_logits[j, :n + 1].argmax(-1).tolist()
                out = []
                for i in range(n):
                    if g[i] and ids[i] in id2tok:
                        out.append(id2tok[ids[i]])
                    if not d[i]:
                        out.append(hys[b][i])
                if g[n] and ids[n] in id2tok:
                    out.append(id2tok[ids[n]])
                if out != hys[b]:
                    hys[b] = out
                    nxt.append(b)
            active = nxt
        return hys

    t0 = time.time()
    preds = []
    for i in range(0, len(seqs), args.batch_size):
        preds.extend(decode(seqs[i:i + args.batch_size]))
    with open(args.out, "w") as f:
        for toks in preds:
            f.write(" ".join(toks) + "\n")
    print(f"decoded {len(preds)} sentences ({time.time()-t0:.1f}s) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
