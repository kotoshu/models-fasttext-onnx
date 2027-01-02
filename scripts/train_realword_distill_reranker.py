#!/usr/bin/env python3
"""Teacher-distillation listwise reranker for real-word detection (#478).

Trains the distilroberta-base cross-encoder of `realword_xenc` (CLS head +
the #439 channel-prior linear term: vocab rank ratio and dl1 flag) to
imitate the DeepSeek-Flash teacher ranking labels collected by
`realword_teacher_distill.py` on synthetic corpus errors + clean tokens.

Each training instance is a listwise group: the observed sentence (the "OK"
option index 0) plus the candidate slate with each candidate substituted at
the slot. The teacher's reply is a top choice (OK or one candidate) and a
confidence f. Per instance:
  soft (default) — cross-entropy to the two-point teacher distribution:
    choice == OK:        q[0] = f, q[candidates] = (1-f)/K  (observed above
                         the slate by log(f K/(1-f)))
    choice == candidate: q[choice] = f, q[0] = 1-f, q[others] = 0
                         (chosen-minus-observed margin target logit(f), the
                         same confidence scale the #455 probe thresholds on)
  hard           — one-hot cross-entropy on the teacher's choice
Optional `--margin-weight` adds a pairwise smooth-L1 term on the chosen-
minus-other logit gaps against M(f) = alpha * log(f/(1-f)).

The confidence is clamped to `--clip-conf` (default 0.99) so the coarse
0.99 / 1.0 bucket the teacher emits shares one target scale.

Dev selection: the held-out synthetic dev split (never teacher-prompted) is
scored with the harness metric (FP-anchored operating points on clean max
margins vs true-correction margins, using the ground-truth correction for
error instances). The raw margins carry the learned head prior; the dev
report also scores the #439-style external channel-prior blends on top
(BLEND_GRID), so the variant probed on the frozen set is chosen on dev.
The best-dev checkpoint and the last checkpoint are saved in the
`save_xenc` format consumed by `XencScorer` / the frozen en gate.

Usage (HF Jobs):
  python scripts/train_realword_distill_reranker.py \
      --instances /out/distill/instances.jsonl \
      --state /out/distill/teacher_state.jsonl \
      --confusion /d2/en.confusion.json --vocab /d2/fasttext.en.vocab.json \
      --out /out/distill/model-last --best-out /out/distill/model-best
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from realword_xenc import (CrossEncoder, SequenceBuilder, SlotContext,
                           channel_features, save_xenc)

FP_ANCHORS = (0.995, 0.99, 0.98, 0.95, 0.90)
# External channel-prior blends (log rank-ratio weight, dl1 weight) scored
# on dev next to the raw student. Entry 0 is the raw margin; (0.25, 8.0) is
# the #439 blend the PLL bar (`en.probe.pllblend.fixed.json`) runs with.
# Round 2 (#511) dev scans over the GitHub-domain dev dump selected the
# lower-dl1 region (0.05/2 and 0.1/2), so the grid covers it.
BLEND_GRID = ((0.0, 0.0), (0.05, 2.0), (0.1, 2.0), (0.125, 4.0), (0.25, 8.0))


class SlotCache:
    """Per-(sentence, idx) SlotContext cache (tokenizer calls happen once)."""

    def __init__(self, builder, max_len):
        self.builder = builder
        self.max_len = max_len
        self._cache = {}

    def get(self, sentence, idx):
        key = (sentence, idx)
        ctx = self._cache.get(key)
        if ctx is None:
            try:
                ctx = SlotContext(self.builder, sentence, idx)
            except ValueError:
                ctx = False
            self._cache[key] = ctx
        return ctx if ctx is not False else None


def load_examples(instances_path, state_path, labels, clean_fp="keep"):
    insts = [json.loads(l) for l in open(instances_path, encoding="utf-8")]
    state = {}
    if labels == "teacher":
        for l in open(state_path, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:  # noqa: BLE001
                continue
            state[r["id"]] = r
    train, dev, skipped = [], [], {"no_state": 0, "invalid": 0}
    for it in insts:
        base = {
            "id": it["id"], "kind": it["kind"], "sentence": it["sentence"],
            "idx": it["idx"], "typo": it["typo"],
            "correction": it["correction"], "candidates": it["candidates"],
        }
        if it["split"] == "dev":
            dev.append({**base, "choice": "OK", "conf": 1.0})
            continue
        if labels == "truth":
            if it["kind"] == "error":
                choice, conf = it["correction"], 1.0
            else:
                choice, conf = "OK", 1.0
        else:
            r = state.get(it["id"])
            if r is None:
                skipped["no_state"] += 1
                continue
            if not r.get("valid", False):
                skipped["invalid"] += 1
                continue
            choice, conf = r["choice"], float(r["conf"])
            if choice != "OK" and choice not in it["candidates"]:
                skipped["invalid"] += 1
                continue
            if clean_fp == "ok" and it["kind"] == "clean" and choice != "OK":
                # clean-side hard-negative policy: the observed token is
                # ground-truth correct, so a teacher candidate pick is noise
                choice, conf = "OK", 1.0
        train.append({**base, "choice": choice, "conf": conf})
    return train, dev, skipped


def hard_prior(typo, cand, confusion, vocab, w_log=0.5, w_dl1=4.0):
    """Channel-prior hardness score for a candidate against the observed word:
    w_log * log((obs_idx+1)/(cand_idx+1)) + w_dl1 * dl1_flag. High scores are
    the frequent / edit-distance-1 confusions where clean-token FPs live."""
    oi = vocab.get(typo)
    ci = vocab.get(cand)
    lr = math.log((oi + 1.0) / (ci + 1.0)) if oi is not None and ci is not None else 0.0
    dl1 = 1.0 if "dl1" in confusion.get(typo, {}).get(cand, ()) else 0.0
    return w_log * lr + w_dl1 * dl1


def build_group(ex, slots, confusion, vocab, rng=None, max_slate=0,
                require_choice=True, hard_frac=0.0, hard_pool=32,
                hard_prior_log=0.5, hard_prior_dl1=4.0,
                mined=None, mined_slots=0):
    """Listwise group for one instance: option 0 = observed, rest = slate.

    With hard_frac > 0, that fraction of the sampled slate is drawn from the
    top-prior pool (frequent words + dl1 table neighbours) instead of
    uniformly, so the clean-token FP candidates are trained every epoch.
    With mined (a list of candidate words ranked by a trained model's
    margin, from realword_mine_hard.py), up to mined_slots of those wrong
    candidates are forced into every sampled slate.
    """
    ctx = slots.get(ex["sentence"], ex["idx"])
    if ctx is None:
        return None
    obs_seq = ctx.observed_seq()
    if obs_seq is None:
        return None
    choice = ex["choice"]
    cands = ex["candidates"]
    if require_choice and choice != "OK" and choice not in cands:
        return None
    if max_slate and len(cands) > max_slate:
        chosen = choice if choice != "OK" else None
        rest = [c for c in cands if c != chosen]
        rng = rng or random
        slots = max(0, max_slate - (1 if chosen else 0))
        keep = []
        if mined and mined_slots > 0:
            rest_set = set(rest)
            keep = [w for w in mined if w in rest_set][:min(mined_slots, slots)]
            kset = set(keep)
            rest = [c for c in rest if c not in kset]
        if hard_frac > 0:
            n_hard = min(slots, int(round(hard_frac * max_slate)))
            ranked = sorted(rest, key=lambda w: hard_prior(
                ex["typo"], w, confusion, vocab, hard_prior_log, hard_prior_dl1),
                reverse=True)
            pool = ranked[:min(len(ranked), max(hard_pool, n_hard))]
            add = rng.sample(pool, min(max(0, n_hard - len(keep)), len(pool)))
            keep = keep + add
            kset = set(keep)
            rest = [c for c in rest if c not in kset]
        keep = keep + rng.sample(rest, min(slots - len(keep), len(rest)))
        cands = keep + ([chosen] if chosen else [])
    seqs = [obs_seq]
    feats = [(0.0, 0.0)]
    words = []
    for c in cands:
        seq = ctx.seq_for(c)
        if seq is None:
            continue
        seqs.append(seq)
        feats.append(channel_features(ex["typo"], c, confusion, vocab))
        words.append(c)
    if choice == "OK" or not require_choice:
        target = 0
    else:
        try:
            target = 1 + words.index(choice)
        except ValueError:
            return None
    return {
        "kind": ex["kind"],
        "seqs": seqs,
        "feats": np.asarray(feats, dtype=np.float32),
        "words": words,
        "target": target,
        "conf": ex["conf"],
        "correction": ex["correction"],
    }


def pad_chunk(seqs, feats, pad_id):
    width = max(len(s) for s in seqs)
    ids = np.full((len(seqs), width), pad_id, dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
    return ids, feats


def encode_rows(model, seqs, feats, pad_id, device, use_amp, chunk_rows=1024):
    """Logits for a flat list of rows, chunked forward; keeps autograd graph."""
    outs = []
    feats = np.asarray(feats, dtype=np.float32)
    for b0 in range(0, len(seqs), chunk_rows):
        cseqs = seqs[b0:b0 + chunk_rows]
        ids, f = pad_chunk(cseqs, feats[b0:b0 + chunk_rows], pad_id)
        id_t = torch.from_numpy(ids).to(device)
        attn = (id_t != pad_id).long()
        feat_t = torch.as_tensor(f, dtype=torch.float32, device=device)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model.encode_logits(id_t, attn, feat_t)
        else:
            z = model.encode_logits(id_t, attn, feat_t)
        outs.append(z.float())
    return torch.cat(outs)


def margin_target(conf, alpha, clip_conf, clip_lo=0.01):
    f = min(max(conf, clip_lo), clip_conf)
    return alpha * math.log(f / (1.0 - f))


def instance_loss(z, conf, target, args, device):
    """Listwise loss for one group (z: logits of [observed] + slate)."""
    n = z.shape[0]
    k = max(n - 1, 1)
    f = min(max(conf, 0.01), args.clip_conf)
    if args.target == "soft":
        if target == 0:
            q = torch.full((n,), (1.0 - f) / k, dtype=z.dtype, device=device)
            q[0] = f
        else:
            q = torch.zeros(n, dtype=z.dtype, device=device)
            q[target] = f
            q[0] = 1.0 - f
        loss = -(q * F.log_softmax(z, dim=0)).sum()
    else:
        loss = F.cross_entropy(z.unsqueeze(0),
                               torch.tensor([target], device=device))
        if args.conf_weight == "f":
            loss = loss * f
        elif args.conf_weight == "f2":
            loss = loss * f * f
    if args.margin_weight > 0:
        m = margin_target(conf, args.margin_alpha, args.clip_conf)
        others = torch.cat([z[:target], z[target + 1:]])
        if others.numel() > 0:
            gaps = z[target] - others
            lm = F.smooth_l1_loss(gaps, torch.full_like(gaps, m),
                                  beta=args.margin_beta)
            loss = loss + args.margin_weight * lm
    return loss


def make_batches(examples, rng, batch_instances, max_rows, shuffle=True):
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    order.sort(key=lambda i: len(examples[i]["sentence"]))
    batches, cur, cur_rows = [], [], 0
    for i in order:
        est = len(examples[i]["candidates"]) + 1
        if cur and (len(cur) >= batch_instances or cur_rows + est > max_rows):
            batches.append(cur)
            cur, cur_rows = [], 0
        cur.append(i)
        cur_rows += est
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def operating_points(err_true, err_max, cln_max):
    """Harness operating points: tau = clean-score quantile, true-top =
    share of error instances whose ground-truth correction clears tau."""
    et = np.asarray(err_true, dtype=np.float64)
    em = np.asarray(err_max, dtype=np.float64)
    cm = np.asarray(cln_max, dtype=np.float64)
    ops = []
    for q in FP_ANCHORS:
        tau = float(np.quantile(cm, q)) if cm.size else 0.0
        ops.append({
            "fp_anchor": round(1.0 - q, 4),
            "tau": round(tau, 4),
            "true_top": round(float((et > tau).mean()), 4) if et.size else None,
            "flag_rate": round(float((em > tau).mean()), 4) if em.size else None,
            "fp_rate": round(float((cm > tau).mean()), 4) if cm.size else None,
        })
    return ops


def eval_dev(model, dev_ex, slots, builder, confusion, vocab, device, pad_id,
             max_len, use_amp, max_slate=0, rng=None):
    """Harness-metric operating points on the synthetic dev split.

    Error instance score = margin of the ground-truth correction (exact
    harness definition); clean token score = max candidate margin. The raw
    margins already carry the learned head prior; each BLEND_GRID entry
    additionally reports the #439-style external channel-prior blend on
    top, so the variant probed on the frozen set is chosen here, on dev.
    """
    model.eval()
    err, cln, top1 = [], [], []
    skipped = 0
    chunk = []
    rows = 0

    def flush(chunk):
        nonlocal skipped
        groups = []
        seqs, feats = [], []
        for ex in chunk:
            g = build_group(ex, slots, confusion, vocab, rng=rng,
                            max_slate=max_slate, require_choice=False)
            if g is None:
                skipped += 1
                continue
            g["off"] = len(seqs)
            seqs.extend(g["seqs"])
            feats.extend(g["feats"])
            groups.append(g)
        if not groups:
            return
        with torch.no_grad():
            z = encode_rows(model, seqs, feats, pad_id, device, use_amp)
        zc = z.cpu().numpy()
        for g in groups:
            n = len(g["seqs"])
            zz = zc[g["off"]:g["off"] + n]
            marg = zz[1:] - float(zz[0])
            cand_feats = g["feats"][1:]
            if g["kind"] == "error":
                corr = g["correction"]
                tpos = g["words"].index(corr) if corr in g["words"] else -1
                err.append((marg, cand_feats, tpos))
                top1.append(tpos >= 0 and marg.size > 0
                            and int(np.argmax(marg)) == tpos)
            else:
                cln.append((marg, cand_feats))

    for ex in dev_ex:
        chunk.append(ex)
        rows += len(ex["candidates"]) + 1
        if rows >= 2048:
            flush(chunk)
            chunk, rows = [], 0
    if chunk:
        flush(chunk)
    model.train()

    def blended(marg, feats, blend_log, blend_dl1):
        if blend_log or blend_dl1:
            return marg + blend_log * feats[:, 0] + blend_dl1 * feats[:, 1]
        return marg

    variants = []
    for blend_log, blend_dl1 in BLEND_GRID:
        et = [float(blended(m, f, blend_log, blend_dl1)[t]) if t >= 0 else -np.inf
              for m, f, t in err]
        em = [float(blended(m, f, blend_log, blend_dl1).max()) if m.size else -np.inf
              for m, f, t in err]
        cm = [float(blended(m, f, blend_log, blend_dl1).max()) if m.size else -np.inf
              for m, f in cln]
        t1 = [t >= 0 and m.size > 0
              and int(np.argmax(blended(m, f, blend_log, blend_dl1))) == t
              for m, f, t in err]
        variants.append({
            "blend": {"log": blend_log, "dl1": blend_dl1},
            "top1": round(float(np.mean(t1)), 4) if t1 else None,
            "operating_points": operating_points(et, em, cm),
        })
    return {
        "n_error": len(err), "n_clean": len(cln),
        "skipped": skipped,
        "top1": variants[0]["top1"],
        "operating_points": variants[0]["operating_points"],
        "blend_variants": variants[1:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--state", default=None)
    ap.add_argument("--labels", choices=("teacher", "truth"), default="teacher")
    ap.add_argument("--clean-fp", choices=("keep", "ok"), default="keep",
                    help="clean tokens the teacher flagged: keep its pick "
                         "(imitate, default) or treat as OK (observed is correct)")
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True, help="last checkpoint directory")
    ap.add_argument("--best-out", default=None,
                    help="best-dev checkpoint directory")
    ap.add_argument("--summary", default=None, help="training summary JSON")
    ap.add_argument("--base-model", default="distilroberta-base")
    ap.add_argument("--target", choices=("soft", "hard"), default="soft")
    ap.add_argument("--conf-weight", choices=("none", "f", "f2"), default="none",
                    help="hard-target loss weight by teacher confidence")
    ap.add_argument("--clip-conf", type=float, default=0.99,
                    help="upper clamp on teacher confidence in the target")
    ap.add_argument("--margin-weight", type=float, default=0.0,
                    help="pairwise smooth-L1 margin-calibration term weight")
    ap.add_argument("--margin-alpha", type=float, default=1.0)
    ap.add_argument("--margin-beta", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-instances", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=2048)
    ap.add_argument("--max-slate", type=int, default=0,
                    help="cap candidates per instance per epoch (0 = full slate)")
    ap.add_argument("--hard-frac", type=float, default=0.0,
                    help="fraction of --max-slate filled from the top-prior "
                         "hard-negative pool (frequent words + dl1 table "
                         "neighbours); 0 = uniform random slate")
    ap.add_argument("--hard-pool", type=int, default=32,
                    help="size of the top-prior pool hard negatives are drawn from")
    ap.add_argument("--hard-prior-log", type=float, default=0.5)
    ap.add_argument("--hard-prior-dl1", type=float, default=4.0)
    ap.add_argument("--mined-negatives", default=None,
                    help="JSONL id -> {'hard': [...]} mined by realword_mine_hard.py")
    ap.add_argument("--mined-slots", type=int, default=8,
                    help="mined hard candidates forced into each sampled slate")
    ap.add_argument("--max-pieces", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--prior-lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="enable gradient checkpointing on the encoder "
                         "(needed for DeBERTa-v2/v3 at large row batches)")
    ap.add_argument("--strict-tokenize", action="store_true",
                    help="tokenize the whole substituted sentence per candidate "
                         "(SentencePiece boundary-safe; see SequenceBuilder.strict)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--dev-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    use_amp = args.amp and device.type == "cuda"
    t0 = time.time()

    confusion = json.load(open(args.confusion))["table"]
    vocab = json.load(open(args.vocab))["word_to_idx"]
    train_ex, dev_ex, skipped = load_examples(
        args.instances, args.state, args.labels, args.clean_fp)
    mined_map = {}
    if args.mined_negatives:
        for line in open(args.mined_negatives, encoding="utf-8"):
            r = json.loads(line)
            mined_map[r["id"]] = r.get("hard", [])
        print(f"mined negatives: {len(mined_map)} instances", flush=True)
    print(f"examples: train {len(train_ex)} dev {len(dev_ex)} "
          f"(skipped {skipped}) ({time.time()-t0:.1f}s)", flush=True)
    if not train_ex:
        raise SystemExit("no training examples")

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    builder = SequenceBuilder(tok, max_pieces=args.max_pieces,
                              max_len=args.max_len,
                              strict=args.strict_tokenize)
    slots = SlotCache(builder, args.max_len)
    pad_id = builder.pad_id

    # Build groups count for timeline estimate
    est_rows = sum(len(e["candidates"]) + 1 for e in train_ex)
    print(f"train rows/epoch ~{est_rows} (slate mean "
          f"{est_rows/len(train_ex):.1f})", flush=True)

    model = CrossEncoder(AutoModel.from_pretrained(args.base_model),
                         dropout=args.dropout, use_prior=not args.no_prior)
    if args.grad_checkpoint:
        model.encoder.gradient_checkpointing_enable()
        if hasattr(model.encoder, "enable_input_require_grads"):
            model.encoder.enable_input_require_grads()
        model.encoder.config.use_cache = False
    model.to(device)

    total_steps = 0
    batches_preview = make_batches(train_ex, random.Random(args.seed),
                                   args.batch_instances, args.max_rows)
    total_steps = len(batches_preview) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * args.warmup_frac))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    if model.prior is not None:
        enc_head = [p for n, p in model.named_parameters()
                    if not n.startswith("prior.")]
        groups = [{"params": enc_head, "lr": args.lr},
                  {"params": list(model.prior.parameters()), "lr": args.prior_lr}]
    else:
        groups = [{"params": model.parameters(), "lr": args.lr}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    base_cfg = {
        "architecture": "cross_encoder_cls_prior_v1",
        "base_model": args.base_model,
        "hidden_size": int(model.head.in_features),
        "dropout": args.dropout,
        "use_prior": model.prior is not None,
        "max_pieces": args.max_pieces,
        "train_max_len": args.max_len,
        "strict_tokenize": bool(args.strict_tokenize),
        "labels": args.labels,
        "clean_fp": args.clean_fp,
        "hard_slate": {
            "frac": args.hard_frac, "pool": args.hard_pool,
            "prior_log": args.hard_prior_log, "prior_dl1": args.hard_prior_dl1,
            "mined_negatives": args.mined_negatives,
            "mined_slots": args.mined_slots,
        },
        "loss": {
            "target": args.target, "conf_weight": args.conf_weight,
            "clip_conf": args.clip_conf, "margin_weight": args.margin_weight,
            "margin_alpha": args.margin_alpha, "margin_beta": args.margin_beta,
        },
        "train": {"instances": len(train_ex), "dev_instances": len(dev_ex),
                  "skipped": skipped, "rows_per_epoch": est_rows},
        "args": vars(args),
    }

    def current_priors():
        if model.prior is None:
            return None
        return {name: round(float(w), 4) for name, w in
                zip(("log_rank_ratio", "dl1"),
                    model.prior.weight.detach().cpu().flatten())}

    dev_history = []
    best_score = -1.0
    best_epoch = -1
    step = 0
    running = 0.0
    seen = 0
    rows_seen = 0
    window_t0 = time.time()
    model.train()
    stop_flag = threading.Event()

    def producer(idxs_batches, q):
        """Build listwise groups one batch ahead of the GPU thread."""
        try:
            for idxs in idxs_batches:
                if stop_flag.is_set():
                    break
                gs = []
                for i in idxs:
                    g = build_group(train_ex[i], slots, confusion, vocab,
                                    rng=rng, max_slate=args.max_slate,
                                    hard_frac=args.hard_frac,
                                    hard_pool=args.hard_pool,
                                    hard_prior_log=args.hard_prior_log,
                                    hard_prior_dl1=args.hard_prior_dl1,
                                    mined=mined_map.get(train_ex[i]["id"]),
                                    mined_slots=args.mined_slots)
                    if g is not None:
                        gs.append(g)
                if gs:
                    q.put(gs)
            q.put(None)
        except Exception as e:  # noqa: BLE001 - surfaced to the main thread
            q.put(e)

    for ep in range(args.epochs):
        batches = make_batches(train_ex, rng, args.batch_instances,
                               args.max_rows)
        print(f"[{time.time()-t0:7.1f}s] epoch {ep} batches {len(batches)}",
              flush=True)
        q = queue.Queue(maxsize=3)
        th = threading.Thread(target=producer, args=(batches, q), daemon=True)
        th.start()
        stop_ep = False
        while True:
            gs = q.get()
            if gs is None:
                break
            if isinstance(gs, Exception):
                raise gs
            seqs, feats, offs = [], [], []
            for g in gs:
                offs.append(len(seqs))
                seqs.extend(g["seqs"])
                feats.extend(g["feats"])
            logits = encode_rows(model, seqs, feats, pad_id, device, use_amp,
                                 chunk_rows=args.batch_instances * 64)
            losses = []
            for off, g in zip(offs, gs):
                z = logits[off:off + len(g["seqs"])]
                losses.append(instance_loss(z, g["conf"], g["target"], args,
                                            device))
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += len(gs)
            rows_seen += sum(len(g["seqs"]) for g in gs)
            running += float(loss)
            if args.log_every and step % args.log_every == 0:
                dt = time.time() - window_t0
                print(f"[{time.time()-t0:7.1f}s] ep {ep} step {step}/{total_steps} "
                      f"inst {seen} loss {running/args.log_every:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} "
                      f"{args.log_every/dt:.2f} step/s "
                      f"rows {rows_seen / seen:.0f}/inst "
                      f"prior {current_priors()}", flush=True)
                running = 0.0
                window_t0 = time.time()
            if args.max_steps and step >= args.max_steps:
                stop_ep = True
                stop_flag.set()
                break
        if stop_ep:
            while True:
                item = q.get()
                if item is None or isinstance(item, Exception):
                    break
        th.join()
        stop_flag.clear()
        ep_log = {"epoch": ep, "step": step, "prior": current_priors()}
        if (ep + 1) % max(1, args.dev_every) == 0 or ep == args.epochs - 1:
            td = time.time()
            dev = eval_dev(model, dev_ex, slots, builder, confusion, vocab,
                           device, pad_id, args.max_len, use_amp, rng=rng)
            dev["seconds"] = round(time.time() - td, 1)
            ep_log["dev"] = dev
            ops = dev["operating_points"]
            score = next((o["true_top"] or 0.0 for o in ops
                          if abs(o["fp_anchor"] - 0.01) < 1e-9), 0.0)
            blend_str = " ".join(
                "%g/%g=%s" % (
                    v["blend"]["log"], v["blend"]["dl1"],
                    next(o["true_top"] for o in v["operating_points"]
                         if o["fp_anchor"] == 0.01))
                for v in dev["blend_variants"])
            print(f"[{time.time()-t0:7.1f}s] epoch {ep} dev top1 {dev['top1']} "
                  f"true_top@FP1% {score} "
                  + " ".join(f"FP{o['fp_anchor']*100:g}%={o['true_top']}"
                             for o in ops)
                  + " | blend@FP1% " + blend_str, flush=True)
            if score > best_score:
                best_score = score
                best_epoch = ep
                if args.best_out:
                    save_xenc(model, tok, args.best_out,
                              {**base_cfg, "prior_weights": current_priors(),
                               "best_epoch": ep, "dev": dev,
                               "dev_history": dev_history + [ep_log]})
                    print(f"saved best {args.best_out}", flush=True)
            if args.best_out:
                save_xenc(model, tok, args.out,
                          {**base_cfg, "prior_weights": current_priors(),
                           "last_epoch": ep, "dev": dev,
                           "dev_history": dev_history + [ep_log]})
            dev_history.append(ep_log)
        if args.max_steps and step >= args.max_steps:
            break
        print(f"[{time.time()-t0:7.1f}s] epoch {ep} done, step {step}", flush=True)

    if not args.best_out:
        save_xenc(model, tok, args.out,
                  {**base_cfg, "prior_weights": current_priors(),
                   "last_epoch": args.epochs - 1,
                   "dev_history": dev_history})
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "labels": args.labels,
        "train_instances": len(train_ex),
        "dev_instances": len(dev_ex),
        "steps": step,
        "best_epoch": best_epoch,
        "best_dev_fp1_true_top": best_score if best_epoch >= 0 else None,
        "prior_weights": current_priors(),
        "dev_history": dev_history,
        "args": vars(args),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=1) + "\n")
        print(f"wrote {args.summary}", flush=True)
    print(json.dumps({k: summary[k] for k in
                      ("steps", "best_epoch", "best_dev_fp1_true_top",
                       "prior_weights", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
