#!/usr/bin/env python3
"""On-policy self-training smoke with a verifiable edit reward (kotoshu/kotoshu#437).

Student: the S2b LevT edit decoder (scripts/train_levt_hf.py).
Reward: 1 - token Levenshtein(student decode, gold) / max(len) on the
student's OWN decodes of the training inputs (on-policy).
Accept: reward >= --min-reward and the decode changed the input.
Round 2: continue training on the accepted (src -> student decode) pairs
(rejection-sampling fine-tuning / on-policy distillation).
Gate number: held-out token-level P/R/F0.5 before vs after.

Usage (HF Jobs):
  python scripts/onpolicy_levt_smoke.py --data /d2/en_gector_slice.jsonl \
      --base-model distilroberta-base --out /out/levt/onpolicy-smoke.json
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
from torch import nn

from train_levt_hf import (LevTEditModel, apply_oracle, build_targets, count_words,
                           featurize, labels_to_tgt, oracle, report_scores)


def lev(a, b):
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if a[i - 1] == b[j - 1] else 1))
            prev = cur
    return dp[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base-model", default="distilroberta-base")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-words", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--decode-rounds", type=int, default=2)
    ap.add_argument("--ins-vocab", type=int, default=2000)
    ap.add_argument("--train-rows", type=int, default=30000)
    ap.add_argument("--eval-rows", type=int, default=800)
    ap.add_argument("--min-reward", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    from transformers import AutoTokenizer

    rows = []
    with open(args.data) as f:
        for i, line in enumerate(f):
            if i >= args.train_rows + args.eval_rows:
                break
            d = json.loads(line)
            src = d["src_tokens"][:args.max_words]
            tgt = labels_to_tgt(d["src_tokens"], d["labels"])[:args.max_words]
            if src and tgt:
                rows.append((src, tgt))
    eval_rows = rows[-args.eval_rows:]
    train_rows = rows[:-args.eval_rows]
    print(f"train {len(train_rows)} eval {len(eval_rows)}", flush=True)

    from collections import Counter
    ins_counts = Counter()
    for src, tgt in train_rows:
        _, ins = oracle(src, tgt)
        for slot in ins:
            for w in slot:
                ins_counts[w] += 1
    ins_list = [w for w, _ in ins_counts.most_common(args.ins_vocab)]
    ins_vocab = {w: i + 1 for i, w in enumerate(ins_list)}
    id2tok = {i + 1: w for i, w in enumerate(ins_list)}

    tkw = {"add_prefix_space": True} if "roberta" in args.base_model.lower() else {}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, **tkw)
    model = LevTEditModel(args.base_model, len(ins_list) + 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    max_tok = args.max_words * 4 + 2

    def train_epoch(pairs, tag):
        model.train()
        random.shuffle(pairs)
        for b0 in range(0, len(pairs), args.batch):
            chunk = pairs[b0:b0 + args.batch]
            hyps = [list(s) for s, _ in chunk]
            tgts = [t for _, t in chunk]
            opt.zero_grad()
            for _ in range(args.rounds):
                input_ids, attention_mask, word_ids = featurize(tokenizer, hyps, device, max_tok)
                n_words = count_words(word_ids)
                del_logits, gate_logits, tok_logits, _ = model(
                    input_ids, attention_mask, word_ids, n_words)
                del_t, gate_t, tok_t, del_mask = build_targets(hyps, tgts, ins_vocab, n_words)
                del_t, gate_t, tok_t = del_t.to(device), gate_t.to(device), tok_t.to(device)
                del_mask = del_mask.to(device)
                d_loss = (bce(del_logits, del_t) * del_mask).sum() / del_mask.sum().clamp_min(1)
                gate_mask = torch.zeros_like(gate_logits)
                for b, n in enumerate(n_words):
                    gate_mask[b, :n + 1] = 1.0
                g_loss = (bce(gate_logits, gate_t) * gate_mask).sum() / gate_mask.sum().clamp_min(1)
                t_loss = ce(tok_logits.view(-1, tok_logits.shape[-1]), tok_t.view(-1)) \
                    if (tok_t != -100).any() else torch.zeros(())
                loss = d_loss + g_loss + t_loss
                loss.backward()
                hyps = [apply_oracle(h, *oracle(h, t)) for h, t in zip(hyps, tgts)]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print(f"[{time.time()-t_start:6.1f}s] {tag}: {len(pairs)} pairs, last loss {loss.item():.4f}",
              flush=True)

    @torch.no_grad()
    def decode(seqs, batch_chunks=512):
        model.eval()
        hys = [list(s) for s in seqs]
        for rnd in range(args.decode_rounds):
            new = []
            for c0 in range(0, len(hys), batch_chunks):
                chunk = hys[c0:c0 + batch_chunks]
                input_ids, attention_mask, word_ids = featurize(tokenizer, chunk, device, max_tok)
                n_words = count_words(word_ids)
                del_logits, gate_logits, tok_logits, _ = model(
                    input_ids, attention_mask, word_ids, n_words)
                for b in range(len(chunk)):
                    n = n_words[b]
                    d = (torch.sigmoid(del_logits[b, :n]) > 0.5).tolist()
                    g = (torch.sigmoid(gate_logits[b, :n + 1]) > 0.5).tolist()
                    ids = tok_logits[b, :n + 1].argmax(-1).tolist()
                    out = []
                    for i in range(n):
                        if g[i] and ids[i] in id2tok:
                            out.append(id2tok[ids[i]])
                        if not d[i]:
                            out.append(chunk[b][i])
                    if g[n] and ids[n] in id2tok:
                        out.append(id2tok[ids[n]])
                    new.append(out)
            hys = new
        return hys

    def evaluate():
        preds = decode([s for s, _ in eval_rows])
        triples = [(src, tgt, pred) for (src, tgt), pred in zip(eval_rows, preds)]
        return report_scores(triples)

    # phase 1: supervised seed training
    for _ in range(args.epochs):
        train_epoch(train_rows, "phase1")

    before = evaluate()
    print(f"before on-policy: {json.dumps(before)}", flush=True)

    # on-policy reward: student's own decodes of the training inputs
    tr_src = [s for s, _ in train_rows]
    tr_tgt = [t for _, t in train_rows]
    preds = decode(tr_src)
    rewards = []
    accepted = []
    for src, tgt, pred in zip(tr_src, tr_tgt, preds):
        r = 1.0 - lev(pred, tgt) / max(len(pred), len(tgt), 1)
        rewards.append(r)
        if r >= args.min_reward and pred != src:
            accepted.append((src, pred))
    mean_r = sum(rewards) / max(len(rewards), 1)
    exact = sum(1 for r in rewards if r >= 0.999)
    print(f"on-policy: mean reward {mean_r:.3f} exact {exact} accepted {len(accepted)}",
          flush=True)

    # round 2: continue training on the accepted on-policy decodes
    for _ in range(args.epochs):
        train_epoch(accepted, "phase2-onpolicy")

    after = evaluate()
    print(f"after on-policy: {json.dumps(after)}", flush=True)

    doc = {
        "base_model": args.base_model,
        "train_rows": len(train_rows), "eval_rows": len(eval_rows),
        "epochs": args.epochs, "min_reward": args.min_reward,
        "onpolicy_mean_reward": round(mean_r, 4),
        "onpolicy_exact": exact,
        "onpolicy_accepted": len(accepted),
        "before": before, "after": after,
        "wall_s": round(time.time() - t_start, 1),
    }
    print(json.dumps(doc, indent=1))
    if args.out:
        import os
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(doc, f, indent=1)


if __name__ == "__main__":
    main()
