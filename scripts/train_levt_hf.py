#!/usr/bin/env python3
"""Levenshtein-Transformer-style edit decoder prototype (kotoshu/kotoshu#436).

Design record: TODO.sota/2-constrained-seq2seq-corrector.md ("S2b").

Encoder: an HF auto-model (the shipped tagger's encoder family) with word
states pooled from the word's subword states. Heads over the word states:
  - deletion: 1 logit per source word
  - insertion gate: 1 logit per slot in 0..n (slot 0 = before word 0)
  - insertion token: softmax over the top-K insertion vocabulary
Training is imitation: per refinement round the oracle comes from a
Levenshtein alignment of the current hypothesis to the clean target
(substitution = delete + insert; one insert per slot per round; the rest
is the next round's oracle). Inference iterates predict -> apply.

Data: the gector jsonl the tagger trains on (src_tokens + labels). The
target words are reconstructed from the GECToR labels.

Usage (HF Jobs; never the workstation):
  python scripts/train_levt_hf.py --data /d2/en_gector_slice.jsonl \
      --base-model distilroberta-base --epochs 1 --out /out/levt-smoke.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import time
from collections import Counter

import torch
from torch import nn


# ---------- labels -> target words (GECToR label scheme) ------------

def labels_to_tgt(src, labels):
    out = []
    for tok, lab in zip(src, labels):
        if lab == "$KEEP":
            out.append(tok)
        elif lab == "$DELETE":
            continue
        elif lab.startswith("$REPLACE_"):
            out.append(lab[len("$REPLACE_"):])
        elif lab.startswith("$APPEND_"):
            out.append(tok)
            out.append(lab[len("$APPEND_"):])
        elif lab.startswith("$MERGE_"):
            out.append(lab[len("$MERGE_"):])
        elif lab == "$TRANSFORM_CASE_CAPITALIZE":
            out.append(tok.capitalize())
        elif lab == "$TRANSFORM_CASE_LOWER":
            out.append(tok.lower())
        elif lab == "$TRANSFORM_CASE_UPPER":
            out.append(tok.upper())
        elif lab.startswith("$TRANSFORM_VERB"):
            out.append(tok)  # not modelled by the prototype
        else:
            out.append(tok)
    return out


# ---------- Levenshtein alignment oracle ------------------------------

def oracle(src, tgt):
    """-> (del_mask[n], ins[n+1]) — ins[i] are words inserted before src[i]."""
    n, m = len(src), len(tgt)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        si = src[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            c = 0 if si == tgt[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + c)
    delm = [0] * n
    ins = [[] for _ in range(n + 1)]
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if src[i - 1] == tgt[j - 1] else 1):
            if src[i - 1] != tgt[j - 1]:
                delm[i - 1] = 1
                ins[i].insert(0, tgt[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            delm[i - 1] = 1
            i -= 1
        else:
            ins[i].insert(0, tgt[j - 1])
            j -= 1
    return delm, ins


def apply_oracle(src, delm, ins):
    """Apply one round of oracle edits (at most one insert per slot)."""
    out = []
    for i in range(len(src)):
        if ins[i]:
            out.append(ins[i][0])
        if not delm[i]:
            out.append(src[i])
    if ins[len(src)]:
        out.append(ins[len(src)][0])
    return out


# ---------- model ------------------------------------------------------

def word_pool(hidden, word_ids, n_words):
    """Mean subword state per word -> (B, W, H) and word mask (B, W)."""
    B, S, H = hidden.shape
    W = max(n_words)
    rows = [[(-1 if w is None else min(w, W - 1)) for w in wids] for wids in word_ids]
    idx = torch.tensor(rows, dtype=torch.long, device=hidden.device)
    valid = idx >= 0
    idx_c = idx.clamp(min=0)
    vf = valid.to(hidden.dtype)
    acc = torch.zeros(B, W, H, device=hidden.device, dtype=hidden.dtype)
    acc.scatter_add_(1, idx_c.unsqueeze(-1).expand(-1, -1, H), hidden * vf.unsqueeze(-1))
    cnt = torch.zeros(B, W, device=hidden.device, dtype=hidden.dtype)
    cnt.scatter_add_(1, idx_c, vf)
    mask = (cnt > 0).to(hidden.dtype)
    return acc / cnt.clamp_min(1).unsqueeze(-1), mask


class LevTEditModel(nn.Module):
    def __init__(self, base_model: str, ins_vocab_size: int):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(base_model)
        hidden = self.encoder.config.hidden_size
        self.start = nn.Parameter(torch.zeros(hidden))
        self.del_head = nn.Linear(hidden, 1)
        self.ins_gate = nn.Linear(hidden, 1)
        self.ins_tok = nn.Linear(hidden, ins_vocab_size)

    def forward(self, input_ids, attention_mask, word_ids, n_words):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        words, wmask = word_pool(h, word_ids, n_words)
        B, W, H = words.shape
        del_logits = self.del_head(words).squeeze(-1)                      # (B, W)
        slots = torch.cat([self.start.view(1, 1, H).expand(B, 1, H), words], dim=1)
        gate_logits = self.ins_gate(slots).squeeze(-1)                     # (B, W+1)
        tok_logits = self.ins_tok(slots)                                   # (B, W+1, V)
        return del_logits, gate_logits, tok_logits, wmask


def featurize(tokenizer, seqs, device, max_tok):
    enc = tokenizer(seqs, is_split_into_words=True, padding=True, truncation=True,
                    max_length=max_tok, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    word_ids = [enc.word_ids(batch_index=b) for b in range(len(seqs))]
    return input_ids, attention_mask, word_ids


def count_words(word_ids):
    out = []
    for wids in word_ids:
        n = 0
        for w in wids:
            if w is not None and w + 1 > n:
                n = w + 1
        out.append(n)
    return out


# ---------- batch target building --------------------------------------

def build_targets(hyps, tgts, ins_vocab, n_words):
    """Per-example tensors for one round: del (B,W), gate (B,W+1), tok (B,W+1)."""
    B = len(hyps)
    W = max(n_words) if n_words else 0
    del_t = torch.zeros(B, W)
    gate_t = torch.zeros(B, W + 1)
    tok_t = torch.full((B, W + 1), -100, dtype=torch.long)
    del_mask = torch.zeros(B, W)
    for b, hyp in enumerate(hyps):
        n = n_words[b]
        delm, ins = oracle(hyp[:n], tgts[b])
        del_mask[b, :n] = 1.0
        for i in range(n):
            del_t[b, i] = float(delm[i])
        for s in range(n + 1):
            if ins[s]:
                gate_t[b, s] = 1.0
                tok_t[b, s] = ins_vocab.get(ins[s][0], 0)
    return del_t, gate_t, tok_t, del_mask


# ---------- F0.5 (gold_score edit metric) ------------------------------

def edits(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [(i1, i2, b[j1:j2]) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]


def report_scores(triples):
    tp = fp = fn = 0
    for src, tgt, pred in triples:
        gt = edits(src, tgt)
        sy = edits(src, pred)
        matched = 0
        for s in sy:
            span = (s[0], s[1])
            hit = any(max(0, min(span[1], g[1]) - max(span[0], g[0])) > 0
                      and (span[1] - span[0]) <= 3 * (g[1] - g[0]) + 3 for g in gt)
            if hit:
                matched += 1
            else:
                fp += 1
        fn += max(0, len(gt) - matched)
        tp += matched
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f05 = 1.25 * p * r / (0.25 * p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f0.5": round(f05, 4),
            "tp": tp, "fp": fp, "fn": fn, "sentences": len(triples)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="gector jsonl (src_tokens + labels)")
    ap.add_argument("--base-model", default="distilroberta-base")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-words", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=2, help="training refinement rounds")
    ap.add_argument("--decode-rounds", type=int, default=0, help="0 = same as --rounds")
    ap.add_argument("--ins-vocab", type=int, default=2000)
    ap.add_argument("--train-rows", type=int, default=20000)
    ap.add_argument("--eval-rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-dir", default=None,
                    help="directory to save the trained model + insertion vocab")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    decode_rounds = args.decode_rounds or args.rounds

    from transformers import AutoTokenizer, AutoModel  # noqa: F401

    rows = []
    with open(args.data) as f:
        for i, line in enumerate(f):
            if args.train_rows and args.eval_rows and i >= args.train_rows + args.eval_rows:
                break
            d = json.loads(line)
            src = d["src_tokens"][:args.max_words]
            tgt = labels_to_tgt(d["src_tokens"], d["labels"])[:args.max_words]
            if not src or not tgt:
                continue
            rows.append((src, tgt))
    eval_rows = rows[-args.eval_rows:] if args.eval_rows else []
    train_rows = rows[:-args.eval_rows] if args.eval_rows else rows
    print(f"train {len(train_rows)} eval {len(eval_rows)}", flush=True)

    ins_counts = Counter()
    for src, tgt in train_rows:
        delm, ins = oracle(src, tgt)
        for slot in ins:
            for w in slot:
                ins_counts[w] += 1
    ins_list = [w for w, _ in ins_counts.most_common(args.ins_vocab)]
    ins_vocab = {w: i + 1 for i, w in enumerate(ins_list)}  # 0 = OOV (no insert)
    id2tok = {i + 1: w for i, w in enumerate(ins_list)}
    print(f"insertion vocab {len(ins_vocab)} (top {ins_counts.most_common(5)})", flush=True)

    tkw = {"add_prefix_space": True} if "roberta" in args.base_model.lower() else {}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, **tkw)
    model = LevTEditModel(args.base_model, len(ins_list) + 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    max_tok = args.max_words * 4 + 2

    t_start = time.time()
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(train_rows)
        for b0 in range(0, len(train_rows), args.batch):
            chunk = train_rows[b0:b0 + args.batch]
            hyps = [list(s) for s, _ in chunk]
            tgts = [t for _, t in chunk]
            opt.zero_grad()
            for rnd in range(args.rounds):
                input_ids, attention_mask, word_ids = featurize(tokenizer, hyps, device, max_tok)
                n_words = count_words(word_ids)
                del_logits, gate_logits, tok_logits, wmask = model(
                    input_ids, attention_mask, word_ids, n_words)
                del_t, gate_t, tok_t, del_mask = build_targets(hyps, tgts, ins_vocab, n_words)
                del_t, gate_t, tok_t = del_t.to(device), gate_t.to(device), tok_t.to(device)
                del_mask = del_mask.to(device)
                # mask logits on padded positions out of the BCE
                d_loss = (bce(del_logits, del_t) * del_mask).sum() / del_mask.sum().clamp_min(1)
                gate_mask = torch.zeros_like(gate_logits)
                for b, n in enumerate(n_words):
                    gate_mask[b, :n + 1] = 1.0
                g_loss = (bce(gate_logits, gate_t) * gate_mask).sum() / gate_mask.sum().clamp_min(1)
                t_mask = tok_t != -100
                t_loss = ce(tok_logits.view(-1, tok_logits.shape[-1]), tok_t.view(-1)) \
                    if t_mask.any() else torch.zeros(())
                loss = d_loss + g_loss + t_loss
                loss.backward()
                # teacher-forced next round: apply the oracle to every hyp
                hyps = [apply_oracle(h, *oracle(h, t)) for h, t in zip(hyps, tgts)]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                print(f"[{time.time()-t_start:6.1f}s] step {step} loss {loss.item():.4f} "
                      f"(del {d_loss.item():.3f} gate {g_loss.item():.3f} tok {t_loss.item():.3f})",
                      flush=True)

    # ---------- evaluate: decode the held-out slice ----------
    model.eval()

    @torch.no_grad()
    def decode(seqs, rounds):
        hys = [list(s) for s in seqs]
        round_ms = [0.0] * rounds
        active_per_round = []
        active = list(range(len(hys)))
        for rnd in range(rounds):
            active_per_round.append(len(active))
            if not active:
                break
            t0 = time.perf_counter()
            batch = [hys[i] for i in active]
            input_ids, attention_mask, word_ids = featurize(tokenizer, batch, device, max_tok)
            n_words = count_words(word_ids)
            del_logits, gate_logits, tok_logits, _ = model(
                input_ids, attention_mask, word_ids, n_words)
            next_active = []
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
                    next_active.append(b)
            round_ms[rnd] += (time.perf_counter() - t0) * 1000
            active = next_active
        return hys, round_ms, active_per_round

    t0 = time.time()
    preds, round_ms, active_per_round = decode([s for s, _ in eval_rows], decode_rounds)
    total_ms = (time.time() - t0) * 1000
    # single-sentence latency (batch 1)
    bs1_n = min(50, len(eval_rows))
    t0 = time.time()
    for src, _ in eval_rows[:bs1_n]:
        decode([src], decode_rounds)
    bs1_ms = (time.time() - t0) * 1000 / max(1, bs1_n)
    triples = [(src, tgt, pred) for (src, tgt), pred in zip(eval_rows, preds)]
    scores = report_scores(triples)
    identity = report_scores([(src, tgt, src) for src, tgt in eval_rows])
    doc = {
        "base_model": args.base_model,
        "train_rows": len(train_rows), "eval_rows": len(eval_rows),
        "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
        "rounds": args.rounds, "decode_rounds": decode_rounds,
        "insertion_vocab": len(ins_list),
        "scores": scores, "identity_scores": identity,
        "latency_ms_per_sentence": round(total_ms / max(1, len(eval_rows)), 2),
        "latency_ms_per_sentence_batch1": round(bs1_ms, 2),
        "latency_ms_per_round": [round(x / max(1, len(eval_rows)), 2) for x in round_ms],
        "active_per_round": active_per_round,
        "device": str(device),
    }
    print(json.dumps(doc, indent=1))
    if args.out:
        import os
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(doc, f, indent=1)
    if args.save_dir:
        import os
        os.makedirs(args.save_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(args.save_dir, "state_dict.pt"))
        with open(os.path.join(args.save_dir, "meta.json"), "w") as f:
            json.dump({"base_model": args.base_model, "ins_list": ins_list,
                       "max_words": args.max_words}, f)
        print("saved model to", args.save_dir, flush=True)


if __name__ == "__main__":
    main()
