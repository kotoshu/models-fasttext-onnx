#!/usr/bin/env python3
"""Cross-encoder real-word candidate reranker trainer (#456).

Trains a small cross-encoder (default distilroberta-base) to score a sentence
with a word substituted at one slot: the logit is a "this word is the intended
word in this context" score, and the harness margin is the candidate logit
minus the observed logit (scripts/realword_xenc.py).

Training rows come from a clean corpus + the confusion table, never from the
eval set:
  synthetic typo instances — pick a clean word w with a confusion slate,
    sample a confusable typo c0 (dl1-frac matching the eval pair mix), then
    condition on observing c0: the positive row is the clean sentence with w,
    negatives are the observed typo row plus a draw from the slate of c0;
  clean instances — the false-positive side of the gate: pick a clean word w,
    the positive row is w, negatives are slate alternates of w substituted at
    the slot.
With --mine-top K the negatives also include K hard negatives per instance
mined from the confusion slate by a masked LM over the same slot context
(ranked by masked log-probability plus the channel-prior bonus), which target
the plausible confusables that drive the max-over-slate false-positive tail.
Channel-prior features (rank ratio + dl1 flag, relative to the observed word)
enter the head as a linear term — the #439 blend features, trained jointly.

Usage (HF Jobs):
  python scripts/train_realword_cross_encoder.py --corpus /d2/base_en_xl.txt \
      --confusion /d2/en.confusion.json --vocab /d2/fasttext.en.vocab.json \
      --out /out/xenc-model
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from fetch_corpus import _clean_token
from realword_pll import MlmPllScorer
from realword_xenc import (CrossEncoder, SequenceBuilder, SlotContext,
                           channel_features, save_xenc)

_NONSPACE = re.compile(r"\S+")
_CORE = re.compile(r"[A-Za-z]+")


def scan_instances(corpus_path, confusion, vocab, rng, n_syn, n_clean,
                   limit_sentences, per_sentence, dl1_frac, start_line=0):
    """Sample synthetic typo and clean-side instances from the corpus."""
    syn, clean = [], []
    with open(corpus_path) as f:
        for li, line in enumerate(f):
            if li < start_line:
                continue
            if limit_sentences and li - start_line >= limit_sentences:
                break
            if len(syn) >= n_syn and len(clean) >= n_clean:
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
                if w not in vocab or w not in confusion:
                    continue
                # the whole whitespace token must be the word (clean-side
                # eligibility in the harness; skips "19th", "an-", ...)
                if _clean_token(m.group(0)) != w:
                    continue
                cands = [c for c in confusion[w] if c != w and c in vocab]
                if not cands:
                    continue
                if len(syn) < n_syn:
                    dl1 = [c for c in cands if "dl1" in confusion[w][c]]
                    other = [c for c in cands if "dl1" not in confusion[w][c]]
                    if dl1 and (not other or rng.random() < dl1_frac):
                        pool = dl1
                    else:
                        pool = other or dl1
                    c0 = pool[rng.randrange(len(pool))]
                    syn.append((s, idx, w, c0))
                if len(clean) < n_clean:
                    clean.append((s, idx, w))
                added += 1
                if added >= per_sentence:
                    break
    return syn, clean


def mine_hard_negatives(items, confusion, vocab, builder, mlm_model, device,
                        top_k, prior_log, prior_dl1, batch_size=128, amp=False):
    """Mine hard negatives with a masked LM scoring the slot context.

    items: list of (sentence, idx, observed, positive). Candidates are the
    confusion slate of `observed` (in vocab, excluding observed/positive);
    single-piece candidates are ranked by their masked-slot log-probability
    plus the channel-prior bonus the head sees, and the top_k are returned.
    Contexts are deduplicated by (sentence, idx), so a synthetic typo instance
    and its clean twin share one masked-LM forward."""
    surface = MlmPllScorer._surface
    if builder.mask_id is None:
        raise ValueError("the tokenizer has no mask token")
    ctx_cache = {}
    ctxs = []          # (ctx, masked seq ids, mask position)
    for s, idx, _, _ in items:
        key = (s, idx)
        if key in ctx_cache:
            continue
        ctx = SlotContext(builder, s, idx)
        cut = ctx.start - 1 if ctx.lead_ws else ctx.start
        left = builder.ids(s[:cut])
        if builder.bos_id is not None:
            left = [builder.bos_id] + left
        right = builder.ids(s[ctx.end:])
        if builder.eos_id is not None:
            right = right + [builder.eos_id]
        ctx_cache[key] = len(ctxs)
        ctxs.append((ctx, left + [builder.mask_id] + right, len(left)))
    items_by_ctx = [[] for _ in ctxs]
    for i, (s, idx, _, _) in enumerate(items):
        items_by_ctx[ctx_cache[(s, idx)]].append(i)

    out = [None] * len(items)
    pad_id = builder.pad_id
    log_rank = np.log(np.arange(max(vocab.values()) + 2, dtype=np.float64) + 1.0)
    table_cache = {}

    def cand_table(obs, lead_ws, core):
        """Single-piece slate candidates of `obs` for this slot surface:
        (candidate words, piece ids, rank ratio, dl1 flag), cached per slot."""
        if len(core) > 1 and core.isupper():
            mode = 2
        elif core[:1].isupper():
            mode = 1
        else:
            mode = 0
        key = (obs, lead_ws, mode)
        tbl = table_cache.get(key)
        if tbl is None:
            codes = confusion.get(obs, {})
            words, pids, lrs, dl1s = [], [], [], []
            obs_log = float(log_rank[vocab[obs]]) if obs in vocab else 0.0
            for cand in codes:
                if cand == obs or cand not in vocab:
                    continue
                pcs = builder.pieces(lead_ws, surface(cand, core))
                if len(pcs) != 1:
                    continue
                words.append(cand)
                pids.append(pcs[0])
                lrs.append(obs_log - float(log_rank[vocab[cand]]))
                dl1s.append(1.0 if "dl1" in codes[cand] else 0.0)
            tbl = (words, np.asarray(pids, dtype=np.int64),
                   np.asarray(lrs, dtype=np.float32), np.asarray(dl1s, dtype=np.float32))
            table_cache[key] = tbl
        return tbl

    for b0 in range(0, len(ctxs), batch_size):
        chunk = list(range(b0, min(b0 + batch_size, len(ctxs))))
        width = max(len(ctxs[c][1]) for c in chunk)
        ids = np.full((len(chunk), width), pad_id, dtype=np.int64)
        mask_pos = []
        for j, c in enumerate(chunk):
            _, seq, mpos = ctxs[c]
            ids[j, :len(seq)] = seq
            mask_pos.append(mpos)
        id_t = torch.from_numpy(ids).to(device)
        attn = (id_t != pad_id).long()
        with torch.no_grad():
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = mlm_model(input_ids=id_t, attention_mask=attn).logits
            else:
                logits = mlm_model(input_ids=id_t, attention_mask=attn).logits
        sel = logits[
            torch.arange(len(chunk), device=device),
            torch.tensor(mask_pos, device=device),
        ].float()
        logp = torch.log_softmax(sel, dim=-1).cpu().numpy()
        for j, c in enumerate(chunk):
            ctx = ctxs[c][0]
            lp = logp[j]
            for i in items_by_ctx[c]:
                _, _, obs, pos = items[i]
                words, pids, lrs, dl1s = cand_table(obs, ctx.lead_ws, ctx.observed_core)
                scores = lp[pids] + prior_log * lrs + prior_dl1 * dl1s
                try:
                    scores[words.index(pos)] = -np.inf
                except ValueError:
                    pass
                if len(words) > top_k:
                    top = np.argpartition(-scores, top_k)[:top_k]
                    top = top[np.argsort(-scores[top])]
                else:
                    top = np.argsort(-scores)
                out[i] = [words[k] for k in top if np.isfinite(scores[k])]
    return out


def build_rows(syn, clean, confusion, vocab, builder, rng, neg_slate, neg_clean,
               hard_syn=None, hard_clean=None):
    """Rows: (input ids, log_rank_ratio, dl1, label); label 1 = intended word."""
    rows = []
    lengths = []
    counts = {"pos": 0, "neg": 0, "pos_dl1": 0, "neg_dl1": 0,
              "hard": 0, "hard_dl1": 0, "skipped_syn": 0, "skipped_clean": 0}

    def add(seq, feats, label, hard=False):
        rows.append((seq, feats[0], feats[1], label))
        lengths.append(len(seq))
        counts["pos" if label else "neg"] += 1
        if feats[1]:
            counts["pos_dl1" if label else "neg_dl1"] += 1
        if hard:
            counts["hard"] += 1
            if feats[1]:
                counts["hard_dl1"] += 1

    for i, (s, idx, w, c0) in enumerate(syn):
        try:
            ctx = SlotContext(builder, s, idx)
        except ValueError:
            counts["skipped_syn"] += 1
            continue
        pos_seq, obs_seq = ctx.seq_for(w), ctx.seq_for(c0)
        if pos_seq is None or obs_seq is None:
            counts["skipped_syn"] += 1
            continue
        add(pos_seq, channel_features(c0, w, confusion, vocab), 1)
        add(obs_seq, (0.0, 0.0), 0)
        hard = hard_syn[i] if hard_syn is not None else []
        hard_set = set(hard)
        for c in hard:
            seq = ctx.seq_for(c)
            if seq is not None:
                add(seq, channel_features(c0, c, confusion, vocab), 0, hard=True)
        slate = [c for c in confusion[c0]
                 if c != c0 and c != w and c not in hard_set and c in vocab]
        if slate and neg_slate > 0:
            for c in rng.sample(slate, min(neg_slate, len(slate))):
                seq = ctx.seq_for(c)
                if seq is not None:
                    add(seq, channel_features(c0, c, confusion, vocab), 0)

    for i, (s, idx, w) in enumerate(clean):
        try:
            ctx = SlotContext(builder, s, idx)
        except ValueError:
            counts["skipped_clean"] += 1
            continue
        pos_seq = ctx.seq_for(w)
        if pos_seq is None:
            counts["skipped_clean"] += 1
            continue
        add(pos_seq, (0.0, 0.0), 1)
        hard = hard_clean[i] if hard_clean is not None else []
        hard_set = set(hard)
        for c in hard:
            seq = ctx.seq_for(c)
            if seq is not None:
                add(seq, channel_features(w, c, confusion, vocab), 0, hard=True)
        slate = [c for c in confusion[w] if c != w and c not in hard_set and c in vocab]
        if slate and neg_clean > 0:
            for c in rng.sample(slate, min(neg_clean, len(slate))):
                seq = ctx.seq_for(c)
                if seq is not None:
                    add(seq, channel_features(w, c, confusion, vocab), 0)

    return rows, counts, lengths


def make_batches(rows, rng, batch):
    """Shuffle, then group by length so padded batches waste few tokens."""
    order = list(range(len(rows)))
    rng.shuffle(order)
    order.sort(key=lambda i: len(rows[i][0]))
    return [order[i:i + batch] for i in range(0, len(order), batch)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default="distilroberta-base")
    ap.add_argument("--n-instances", type=int, default=200000,
                    help="synthetic typo instances")
    ap.add_argument("--n-clean", type=int, default=100000,
                    help="clean-side (false-positive) instances")
    ap.add_argument("--limit-sentences", type=int, default=0,
                    help="max corpus lines scanned (0 = until quotas fill)")
    ap.add_argument("--start-line", type=int, default=0,
                    help="first corpus line to scan (fresh slice for iterated runs)")
    ap.add_argument("--per-sentence", type=int, default=1)
    ap.add_argument("--dl1-frac", type=float, default=0.83,
                    help="share of synthetic typo pairs drawn from dl1 when the "
                         "correction has dl1 confusables (~0.75 of the realized "
                         "pairs match the eval recall pair mix)")
    ap.add_argument("--neg-slate", type=int, default=4,
                    help="random slate negatives per synthetic typo instance")
    ap.add_argument("--neg-clean", type=int, default=4,
                    help="random slate negatives per clean instance")
    ap.add_argument("--mine-top", type=int, default=0,
                    help="hard negatives per instance mined with a masked LM over the "
                         "confusion slate (0 = no mining, uniform random only)")
    ap.add_argument("--mine-log", type=float, default=0.5,
                    help="rank-ratio prior weight used to rank mined candidates")
    ap.add_argument("--mine-dl1", type=float, default=4.0,
                    help="dl1 prior weight used to rank mined candidates")
    ap.add_argument("--mine-batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--prior-lr", type=float, default=5e-4,
                    help="learning rate of the 2-parameter channel-prior linear term "
                         "(its weights start at 0 and are small, so it gets its own rate)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-prior", action="store_true",
                    help="omit the channel-prior linear term from the head")
    ap.add_argument("--max-pieces", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    use_amp = args.amp and device.type == "cuda"
    t0 = time.time()

    confusion = json.load(open(args.confusion))["table"]
    vocab = json.load(open(args.vocab))["word_to_idx"]
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)

    syn, clean = scan_instances(args.corpus, confusion, vocab, rng,
                                args.n_instances, args.n_clean,
                                args.limit_sentences, args.per_sentence,
                                args.dl1_frac, start_line=args.start_line)
    print(f"instances: syn {len(syn)} clean {len(clean)} ({time.time()-t0:.1f}s)",
          flush=True)

    builder = SequenceBuilder(tok, max_pieces=args.max_pieces, max_len=args.max_len)
    hard_syn = hard_clean = None
    if args.mine_top > 0:
        tm = time.time()
        mlm = AutoModelForMaskedLM.from_pretrained(args.base_model).to(device).eval()
        syn_items = [(s, idx, c0, w) for s, idx, w, c0 in syn]
        clean_items = [(s, idx, w, w) for s, idx, w in clean]
        mined = mine_hard_negatives(
            syn_items + clean_items, confusion, vocab, builder, mlm, device,
            args.mine_top, args.mine_log, args.mine_dl1,
            batch_size=args.mine_batch, amp=use_amp)
        hard_syn = mined[:len(syn)]
        hard_clean = mined[len(syn):]
        del mlm
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"mined hard negatives: {sum(len(h) for h in mined)} "
              f"({time.time()-tm:.1f}s)", flush=True)
    rows, counts, lengths = build_rows(syn, clean, confusion, vocab, builder, rng,
                                       args.neg_slate, args.neg_clean,
                                       hard_syn=hard_syn, hard_clean=hard_clean)
    lens = np.array(lengths) if lengths else np.zeros(1)
    stats = {
        "syn_instances": len(syn), "clean_instances": len(clean),
        **counts,
        "rows": len(rows),
        "len_mean": round(float(lens.mean()), 2),
        "len_p95": round(float(np.percentile(lens, 95)), 1),
        "len_max": int(lens.max()),
    }
    print(f"rows: {len(rows)} pos {counts['pos']} neg {counts['neg']} "
          f"hard {counts['hard']} (dl1 {counts['hard_dl1']}) "
          f"dl1+ {counts['pos_dl1']}/{counts['pos']} "
          f"dl1- {counts['neg_dl1']}/{counts['neg']} "
          f"skip {counts['skipped_syn']}/{counts['skipped_clean']} "
          f"len mean {stats['len_mean']} p95 {stats['len_p95']} max {stats['len_max']} "
          f"({time.time()-t0:.1f}s)", flush=True)

    model = CrossEncoder(AutoModel.from_pretrained(args.base_model),
                         dropout=args.dropout, use_prior=not args.no_prior)
    model.to(device)
    pad_id = builder.pad_id

    total_steps = (len(rows) * args.epochs + args.batch - 1) // args.batch
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * args.warmup_frac))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    if model.prior is not None:
        encoder_head = [p for n, p in model.named_parameters()
                        if not n.startswith("prior.")]
        groups = [
            {"params": encoder_head, "lr": args.lr},
            {"params": list(model.prior.parameters()), "lr": args.prior_lr},
        ]
    else:
        groups = [{"params": model.parameters(), "lr": args.lr}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    step = 0
    running = 0.0
    window_t0 = time.time()
    model.train()
    for ep in range(args.epochs):
        batches = make_batches(rows, rng, args.batch)
        print(f"[{time.time()-t0:7.1f}s] epoch {ep} batches {len(batches)}", flush=True)
        for idxs in batches:
            chunk = [rows[i] for i in idxs]
            width = max(len(r[0]) for r in chunk)
            ids = np.full((len(chunk), width), pad_id, dtype=np.int64)
            for i, (seq, _, _, _) in enumerate(chunk):
                ids[i, :len(seq)] = seq
            feats = np.asarray([[r[1], r[2]] for r in chunk], dtype=np.float32)
            labels = np.asarray([r[3] for r in chunk], dtype=np.float32)
            id_t = torch.from_numpy(ids).to(device)
            attn = (id_t != pad_id).long()
            feat_t = torch.from_numpy(feats).to(device)
            label_t = torch.from_numpy(labels).to(device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model.encode_logits(id_t, attn, feat_t)
            else:
                logits = model.encode_logits(id_t, attn, feat_t)
            loss = F.binary_cross_entropy_with_logits(logits, label_t)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running += float(loss)
            if args.log_every and step % args.log_every == 0:
                dt = time.time() - window_t0
                print(f"[{time.time()-t0:7.1f}s] ep {ep} step {step}/{total_steps} "
                      f"loss {running/args.log_every:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} "
                      f"{args.log_every/dt:.2f} step/s", flush=True)
                running = 0.0
                window_t0 = time.time()
            if args.max_steps and step >= args.max_steps:
                break
        print(f"[{time.time()-t0:7.1f}s] epoch {ep} done, step {step}", flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    prior = None
    if model.prior is not None:
        prior = {name: round(float(w), 4) for name, w in
                 zip(("log_rank_ratio", "dl1"), model.prior.weight.detach().cpu().flatten())}
    cfg = {
        "architecture": "cross_encoder_cls_prior_v1",
        "base_model": args.base_model,
        "hidden_size": int(model.head.in_features),
        "dropout": args.dropout,
        "use_prior": model.prior is not None,
        "prior_weights": prior,
        "max_pieces": args.max_pieces,
        "train_max_len": args.max_len,
        "train": stats,
        "args": vars(args),
    }
    save_xenc(model, tok, args.out, cfg)
    print(f"prior weights: {prior}", flush=True)
    print(f"saved {args.out} (steps {step}, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
