#!/usr/bin/env python3
"""Supervised PLL reranker for the real-word gate (plan S3 next rung, #418).

Fine-tunes a masked LM with the pseudo-log-likelihood objective on synthetic
(typo, correction) instances sampled from a clean corpus + the confusion
table: pick a clean word that has a confusion slate, sample a confusable
typo whose slate contains the clean word, replace the word by the typo
(surface-matched), then train the MLM to predict the correction's pieces
with one masked slot per piece — the same objective the eval harness
scores with (scripts/realword_pll.py).

The saved checkpoint is consumable by the harness directly:
  eval_realword_detection.py --scorer pll --pll-model <saved dir>

Usage (HF Jobs):
  python scripts/train_realword_pll_reranker.py --corpus /d2/base_en_xl.txt \
      --confusion /d2/en.confusion.json --vocab /d2/fasttext.en.vocab.json \
      --out /out/pll-reranker
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time

from realword_pll import SlotTokenizer, match_surface

_CORE = re.compile(r"[A-Za-z]+")
_NONSPACE = re.compile(r"\S+")


def build_instances(corpus_path, confusion, vocab, limit_sentences, per_sentence,
                    rng, n_instances=0):
    """Sample (typo_sentence, idx, correction_word) instances from the corpus."""
    pool_cache = {}

    def candidates_for(w):
        if w not in pool_cache:
            pool_cache[w] = [
                c for c in confusion.get(w, {})
                if c != w and c in vocab and w in confusion.get(c, {})]
        return pool_cache[w]

    instances = []
    with open(corpus_path) as f:
        for li, line in enumerate(f):
            if li >= limit_sentences or (n_instances and len(instances) >= n_instances):
                break
            s = line.rstrip("\n")
            if len(s) < 20:
                continue
            toks = list(_NONSPACE.finditer(s))
            if len(toks) < 4:
                continue
            added = 0
            for idx, m in enumerate(toks):
                core = _CORE.search(s, m.start(), m.end())
                if core is None:
                    continue
                w = core.group(0).lower()
                if w not in confusion or w not in vocab:
                    continue
                cands = candidates_for(w)
                if not cands:
                    continue
                c = cands[rng.randrange(len(cands))]
                core_text = core.group(0)
                if len(core_text) > 1 and core_text.isupper():
                    c_surf = c.upper()
                elif core_text[:1].isupper():
                    c_surf = c.capitalize()
                else:
                    c_surf = c
                typo_sentence = s[:core.start()] + c_surf + s[core.end():]
                instances.append((typo_sentence, idx, w))
                added += 1
                if added >= per_sentence:
                    break
    return instances


class RowBuilder:
    """Masked MLM training rows for (typo_sentence, idx, correction_word).

    The masked input is the sentence's natural tokenization with one piece
    of the correction word at the slot replaced by [MASK] (same slot
    construction the eval harness scores with, scripts/realword_pll.py).
    Each row is (input_ids, mask_pos, target_piece_id, negative_piece_id);
    the negative is the observed typo's token when both the correction and
    the typo are single-piece at the slot, else -1.
    """

    def __init__(self, tok, max_pieces=8, max_len=128):
        self.slot_tok = SlotTokenizer(tok, max_pieces=max_pieces)
        self.max_len = max_len

    def rows_for(self, instance):
        sentence, idx, w = instance
        slot = self.slot_tok.slot(sentence, idx)
        if slot is None:
            return []
        observed_core = slot.observed_core
        word = match_surface(w, observed_core)
        masked = slot.masked_rows(word)
        if not masked or any(len(seq) > self.max_len for seq, _, _ in masked):
            return []
        tp = slot.piece_ids(observed_core)
        neg = tp[0] if (tp is not None and len(tp) == 1 and len(masked) == 1) else -1
        return [(seq, pos, pid, neg) for seq, pos, pid in masked]


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--base-model", default="distilroberta-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin-loss", type=float, default=0.0,
                    help="hinge margin: logit(correction piece) - logit(observed typo piece) >= margin "
                         "(single-piece instances only; 0 = plain MLM CE)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit-sentences", type=int, default=200000)
    ap.add_argument("--per-sentence", type=int, default=1)
    ap.add_argument("--n-instances", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64, help="masked rows per step")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-pieces", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(args.base_model).to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    confusion = json.load(open(args.confusion))["table"]
    vocab = json.load(open(args.vocab))["word_to_idx"]

    t0 = time.time()
    instances = build_instances(args.corpus, confusion, vocab, args.limit_sentences,
                                args.per_sentence, rng, args.n_instances)
    print(f"instances: {len(instances)} ({time.time()-t0:.1f}s)", flush=True)

    row_builder = RowBuilder(tok, max_pieces=args.max_pieces, max_len=args.max_len)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    ce = torch.nn.functional.cross_entropy
    step = 0
    for ep in range(args.epochs):
        rng.shuffle(instances)
        buf = []
        running = 0.0

        def flush():
            nonlocal buf, step, running
            if not buf:
                return
            rows = buf
            buf = []
            width = max(len(r[0]) for r in rows)
            inp = torch.full((len(rows), width), pad_id, dtype=torch.long)
            pos, labs, negs = [], [], []
            for i, (seq, p, lab, neg) in enumerate(rows):
                inp[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                pos.append(p)
                labs.append(lab)
                negs.append(neg)
            inp = inp.to(device)
            attn = (inp != pad_id).long()
            logits = model(input_ids=inp, attention_mask=attn).logits
            sel = logits[torch.arange(len(rows), device=device),
                          torch.tensor(pos, device=device)]
            lab_t = torch.tensor(labs, device=device)
            loss = ce(sel, lab_t)
            if args.margin_loss > 0:
                neg_t = torch.tensor(negs, device=device)
                mm = neg_t >= 0
                if mm.any():
                    idx = torch.arange(len(rows), device=device)[mm]
                    d = sel[idx, lab_t[mm]] - sel[idx, neg_t[mm]]
                    loss = loss + torch.relu(args.margin_loss - d).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            running += float(loss)
            if step % 100 == 0:
                print(f"[{time.time()-t0:7.1f}s] ep {ep} step {step} "
                      f"loss {running/100:.4f}", flush=True)
                running = 0.0

        for inst in instances:
            rowset = row_builder.rows_for(inst)
            if rowset:
                buf.extend(rowset)
            if len(buf) >= args.batch:
                flush()
        flush()
        print(f"[{time.time()-t0:7.1f}s] epoch {ep} done, step {step}", flush=True)

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved {args.out} (steps {step}, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
