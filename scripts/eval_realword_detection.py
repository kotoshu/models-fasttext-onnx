#!/usr/bin/env python3
"""Calibration probe: can a margin detector flag real-word errors? (plan 15)

Two scorers on the ladder (docs/realword-detection-design.md), plus a
control:

  cosine   v0, the shipped context math (rs CosineReranker / gem
           rank_by_context): score(w|ctx) = sum of cosines between w's
           tier vector and each context neighbor's tier vector.
  skipgram fastText's own conditional scoring: score(w|ctx) =
           out(w) . sum(in_raw(c) for c in ctx), with output rows
           extracted from the training .bin
           (scripts/extract_output_matrix.py). NOTE: the shipped
           cc.*.300 output matrices are zeroed — kept as the documented
           dead rung; the run produces the all-zero evidence.
  freq     context-free control (vocab rank gap) — the floor any
           context scorer must beat.

A real word w is flagged when some confusion candidate x scores higher
by more than the margin threshold tau: score(x) - score(w) > tau.

Measured on BOTH sides, because a real-word detector lives or dies on
precision:
  recall  — eval/realword/{lang}.json pair instances (typo in-vocab,
            correction in-vocab, real sentence, diff index): flagged at
            tau, and flagged with the TRUE correction as the argmax
            candidate (the product metric: flag + right suggestion).
  FP rate — clean sentences ({lang}.clean.jsonl, the corrected sides):
            fraction of eligible in-vocab tokens flagged at tau.

Operating points are anchored on clean-margin quantiles (tau chosen so
the FP rate IS 0.5/1/2/5/10%), plus a fixed grid for comparability.
Thresholds are FROZEN from this evidence, never tuned in an engine.

Usage:
  python scripts/eval_realword_detection.py --lang en [--scorer skipgram]

Candidate-generation filters (issue #480):
  --confusion-sources dl1,dl2,dl3   keep only candidates carrying one of
                                    these table provenance codes
  --source-prior dl3=-2             per-source additive margin prior
                                    (repeatable; summed over a candidate's
                                    provenance codes)
  --stage2 [--stage2-mode abs|rel_max --stage2-threshold T]
            two-stage retrieval: base-source candidates (default dl1,dl2)
            are always admitted; the remaining candidates enter the slate
            only when their blended margin clears the stage-2 gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_corpus import _clean_token  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TAUS = [round(t, 3) for t in np.arange(0.00, 0.31, 0.02)]
FP_ANCHORS = [0.995, 0.99, 0.98, 0.95, 0.90]  # clean-margin quantiles -> operating points
WINDOW = 5  # context tokens each side, the reranker's operating scale
MIN_CONTEXT_SUPPORT = 100  # min unigram count for a context word's MLE to be trusted


def load_tier(lang: str) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Vocab, raw tier vectors, L2-normalized tier vectors. The full-tier
    onnx is release-only since TODO.deploy/1 - embeddings load only for
    the cosine scorer; the other scorers never touch them."""
    vocab = json.loads((REPO_ROOT / f"models/{lang}/fasttext.{lang}.vocab.json").read_text())["word_to_idx"]
    onnx_path = REPO_ROOT / f"models/{lang}/fasttext.{lang}.onnx"
    if not onnx_path.exists():
        return vocab, np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32)
    model = onnx.load(onnx_path)
    raw = numpy_helper.to_array(model.graph.node[0].attribute[0].t).astype(np.float32)
    return vocab, raw, raw / np.linalg.norm(raw, axis=1, keepdims=True)


class CosineScorer:
    """score(w|ctx) = sum of cos(w, c) over context neighbors."""

    def __init__(self, _, normalized: np.ndarray):
        self.vectors = normalized

    def margins(self, word_idx: int, cand_idxs: list[int], ctx: list[int]) -> np.ndarray:
        sel = np.array([word_idx] + cand_idxs)
        scores = (self.vectors[sel] @ self.vectors[ctx].T).sum(axis=1)
        return scores[1:] - scores[0]


class SkipgramScorer:
    """score(w|ctx) = out(w) . sum(in_raw(c)) — fastText skipgram scoring."""

    def __init__(self, output: np.ndarray, raw: np.ndarray):
        self.output, self.raw = output, raw

    def margins(self, word_idx: int, cand_idxs: list[int], ctx: list[int]) -> np.ndarray:
        ctx_vec = self.raw[ctx].sum(axis=0)
        sel = np.array([word_idx] + cand_idxs)
        scores = self.output[sel] @ ctx_vec
        return scores[1:] - scores[0]


class FreqScorer:
    """Context-free control: margin = vocab rank gap (positive = candidate
    more frequent). The floor any context scorer must beat — misspellings
    are rarer than their corrections, so rank alone 'detects'."""

    def __init__(self, _, __):
        pass

    def margins(self, word_idx: int, cand_idxs: list[int], ctx: list[int]) -> np.ndarray:
        return np.array([word_idx - c for c in cand_idxs], dtype=np.float64)


SCORERS = {"cosine": CosineScorer, "skipgram": SkipgramScorer, "freq": FreqScorer}

NEURAL_WINDOW = 8  # matches scripts/modal_train_ctx_neural.py


class _NeuralScorer:
    """The plan-17 cloze transformer: S(c, ctx) = log P(c | +/-8 window,
    gap-position encoding). Ordered context is required, so the harness
    passes the sentence and target index through `margins_ctx`."""

    def __init__(self, onnx_path, vocab):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.vocab = vocab
        self.pad = max(vocab.values()) + 1
        ctx_len = 2 * NEURAL_WINDOW
        self.pos = np.concatenate([np.arange(NEURAL_WINDOW),
                                   np.arange(NEURAL_WINDOW + 1, ctx_len + 1)])
        self.ctx_len = ctx_len

    def _window(self, sentence: str, idx: int, exclude: str):
        toks = [_clean_token(t) for t in sentence.split()]
        left = [self.vocab[t] for t in toks[max(0, idx - NEURAL_WINDOW):idx]
                if t in self.vocab and t != exclude][-NEURAL_WINDOW:]
        right = [self.vocab[t] for t in toks[idx + 1:idx + 1 + NEURAL_WINDOW]
                 if t in self.vocab and t != exclude][:NEURAL_WINDOW]
        ids = np.full(self.ctx_len, self.pad, dtype=np.int64)
        ids[:len(left)] = left
        ids[NEURAL_WINDOW:NEURAL_WINDOW + len(right)] = right
        return ids

    def margins_ctx(self, word_idx, cand_idxs, sentence, idx, exclude):
        ids = self._window(sentence, idx, exclude)
        logits = self.sess.run(None, {"context_ids": ids[None, :],
                                      "pos_ids": self.pos[None, :]})[0][0]
        logp = logits - np.logaddexp.reduce(logits)
        return np.array([logp[c] for c in cand_idxs]) - logp[word_idx]

class _CtxLMScorer:
    """Loads the trainer's .npz and exposes margins(observed, cands, ctx)."""
    def __init__(self, npz_path, vocab_size, alpha=0.4):
        from ctxlm_scorer import load_ctx
        self.uni, self.bg_dict, self.log_p_uni, self.alpha = load_ctx(npz_path, vocab_size, alpha)
    def margins(self, word_idx, cand_idxs, ctx):
        from ctxlm_scorer import _bigram_count
        total = max(int(self.uni.sum()), 1)
        denom = total + len(self.uni)

        def score(t):
            import math
            p_smooth = (int(self.uni[t]) + 1) / denom
            s = 0.0
            for c in ctx:
                if c == t:
                    continue
                c_count = int(self.uni[c])
                cnt = _bigram_count(self.bg_dict, None, c, t)
                # min-support gate: an MLE conditional off a rare context
                # word (c(c)=2, cnt=2 -> P=1.0) is noise, not evidence;
                # fall back to the smoothed unigram below MIN_SUPPORT
                if cnt > 0 and c_count >= MIN_CONTEXT_SUPPORT:
                    p = cnt / c_count
                else:
                    p = self.alpha * p_smooth
                s += math.log(p)
            return s
        # candidate-minus-observed, the polarity every other scorer uses:
        # positive margin = the candidate fits the context BETTER
        base = score(word_idx)
        return np.array([score(w) - base for w in cand_idxs], dtype=np.float64)


SCORERS["ctxlm"] = None  # resolved lazily in main()




def adjacent_ids(sentence: str, idx: int, vocab: dict[str, int]) -> list[int]:
    """The immediately adjacent in-vocab tokens — the context a BIGRAM
    can actually score. Window-summing non-adjacent pairs mostly
    measures backoff fallback, not fit."""
    toks = sentence.split()
    ids = []
    for i in (idx - 1, idx + 1):
        if 0 <= i < len(toks):
            tok = _clean_token(toks[i])
            if tok and tok in vocab:
                ids.append(vocab[tok])
    return ids


def context_ids(sentence: str, idx: int, vocab: dict[str, int], exclude: str) -> list[int]:
    toks = sentence.split()
    ids = []
    for i in range(max(0, idx - WINDOW), min(len(toks), idx + WINDOW + 1)):
        if i == idx:
            continue
        tok = _clean_token(toks[i])
        if tok and tok != exclude and tok in vocab:
            ids.append(vocab[tok])
    return ids


def row_candidates(confusion, obs, vocab, allowed_sources=None):
    """The in-vocab candidate slate for `obs` from the confusion table,
    optionally restricted to candidates carrying at least one provenance
    code in `allowed_sources` (issue #480 precision filter)."""
    out = []
    for w, codes in confusion.get(obs, {}).items():
        if w not in vocab or w == obs:
            continue
        if allowed_sources is not None and not (allowed_sources & set(codes)):
            continue
        out.append(w)
    return out


def source_prior_term(codes, candidates, prior):
    """Additive margin offset from per-source priors (issue #480): the sum
    of prior weights over each candidate's provenance codes."""
    if not prior:
        return np.zeros(len(candidates), dtype=np.float64)
    return np.array([sum(prior.get(code, 0.0) for code in codes.get(c, ()))
                     for c in candidates], dtype=np.float64)


def stage2_filter(candidates, marg, codes, base_sources, mode="rel_max",
                  threshold=0.0, abs_fallback=None):
    """Two-stage retrieval (issue #480): the base slate — candidates carrying
    a `base_sources` provenance code — is always kept; every other candidate
    enters the slate only on a strong blended scorer margin.

    mode rel_max: margin > best base margin + threshold (abs_fallback applies
    when the base slate is empty; None admits all extras).
    mode abs: margin > threshold.

    Returns (gated_candidates, gated_margins, keep_mask)."""
    base = np.array([bool(base_sources & set(codes.get(c, ()))) for c in candidates],
                    dtype=bool)
    keep = base.copy()
    extra = ~base
    if extra.any():
        if mode == "abs":
            gate = marg > threshold
        elif base.any():
            gate = marg > float(marg[base].max()) + threshold
        elif abs_fallback is not None:
            gate = marg > abs_fallback
        else:
            gate = np.ones(len(candidates), dtype=bool)
        keep = base | (extra & gate)
    gated = [c for c, k in zip(candidates, keep) if k]
    return gated, marg[keep], keep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", required=True)
    parser.add_argument("--scorer", choices=sorted(SCORERS) + ["ctxlm", "neural", "pll", "byt5", "xenc", "feat"], default="cosine")
    parser.add_argument("--clean-sample", type=int, default=4000)
    parser.add_argument("--pll-model", default=None,
                        help="checkpoint for --scorer pll (masked LM, default distilroberta-base) "
                             "or --scorer byt5 (byte-level seq2seq, default stanfordnlp/mrt5-small)")
    parser.add_argument("--xenc-model", default=None,
                        help="checkpoint dir for --scorer xenc (cross-encoder saved by "
                             "scripts/train_realword_cross_encoder.py)")
    parser.add_argument("--feat-model", default=None,
                        help="feature weights JSON for --scorer feat (scripts/realword_feat_reranker.py)")
    parser.add_argument("--strict-tokenize", action="store_true",
                        help="xenc: tokenize the whole substituted sentence per candidate "
                             "(tokenizers whose slot assembly diverges, e.g. DeBERTa-v3)")
    parser.add_argument("--byt5-length-norm", action="store_true",
                        help="byt5: average byte log-probs instead of summing (per-byte score)")
    parser.add_argument("--pll-tokenizer", default=None,
                        help="tokenizer for --scorer byt5 when the checkpoint ships none (MrT5: google/byt5-small)")
    parser.add_argument("--pll-device", default="auto")
    parser.add_argument("--pll-batch", type=int, default=256)
    parser.add_argument("--pll-amp", action="store_true",
                        help="pll: bf16 autocast on CUDA (log-softmax stays fp32)")
    parser.add_argument("--out", default=None, help="probe JSON path (default: eval/realword/<lang>.probe.<scorer>.json)")
    parser.add_argument("--progress", type=int, default=2000,
                        help="stderr progress line every N instances (0 = off)")
    parser.add_argument("--dump-rows", default=None,
                        help="npz path: dump per-instance candidate margins for offline "
                             "blending (word-level scorers)")
    parser.add_argument("--blend-log", type=float, default=0.0,
                        help="word-level scorers: add LAM * log((obs_idx+1)/(cand_idx+1)) "
                             "(fastText vocab rank) to the margin")
    parser.add_argument("--blend-dl1", type=float, default=0.0,
                        help="word-level scorers: add LAM for candidates with the "
                             "confusion-table dl1 source code")
    parser.add_argument("--pair-limit", type=int, default=0,
                        help="score only the first N pairs (smoke run; 0 = all)")
    parser.add_argument("--confusion", default=None,
                        help="confusion-table JSON path (default: eval/confusion/<lang>.json); "
                             "used to probe alternative table versions (e.g. en.v3.json) "
                             "without touching the default table")
    parser.add_argument("--confusion-sources", default=None,
                        help="comma-separated provenance codes (issue #480 precision filter): "
                             "keep only candidates carrying at least one of these codes "
                             "(default: all candidates of the table)")
    parser.add_argument("--source-prior", action="append", default=[],
                        metavar="CODE=WEIGHT",
                        help="per-source margin prior (issue #480, repeatable): add WEIGHT "
                             "to a candidate's blended margin for each provenance code it "
                             "carries, e.g. dl3=-2")
    parser.add_argument("--stage2", action="store_true",
                        help="two-stage retrieval (issue #480): candidates carrying a "
                             "--stage2-base-sources code are always admitted; every other "
                             "candidate only when its blended margin clears the stage-2 gate")
    parser.add_argument("--stage2-base-sources", default="dl1,dl2",
                        help="comma-separated provenance codes of the always-admitted base slate")
    parser.add_argument("--stage2-mode", choices=["rel_max", "abs"], default="rel_max",
                        help="rel_max: extra admitted when margin > best base margin + "
                             "--stage2-threshold; abs: margin > --stage2-threshold")
    parser.add_argument("--stage2-threshold", type=float, default=0.0)
    parser.add_argument("--stage2-abs-fallback", type=float, default=None,
                        help="rel_max with an empty base slate: admit extras above this "
                             "absolute margin (default: admit all extras)")
    args = parser.parse_args()

    import time as _time
    _t0 = _time.time()

    def _tick(label, i):
        if args.progress > 0 and i % args.progress == 0:
            print(f"[{_time.time() - _t0:7.1f}s] {label} {i}", file=sys.stderr, flush=True)

    vocab, raw, normalized = load_tier(args.lang)
    if args.scorer == "skipgram":
        output = np.load(REPO_ROOT / f"eval/cache/{args.lang}.output.npy")
        scorer = SkipgramScorer(output, raw)
    elif args.scorer == "ctxlm":
        from ctxlm_scorer import load_ctx
        scorer = _CtxLMScorer(REPO_ROOT / f"models/{args.lang}/fasttext.{args.lang}.ctx.npz",
                              vocab_size=max(vocab.values()) + 1, alpha=0.4)
    elif args.scorer == "neural":
        scorer = _NeuralScorer(REPO_ROOT / f"models/{args.lang}/fasttext.{args.lang}.ctx-neural.onnx", vocab)
    elif args.scorer == "pll":
        from realword_pll import MlmPllScorer
        scorer = MlmPllScorer(args.pll_model or "distilroberta-base", device=args.pll_device,
                              batch_size=args.pll_batch, amp=args.pll_amp)
    elif args.scorer == "byt5":
        from realword_byt5 import Seq2seqByteScorer
        scorer = Seq2seqByteScorer(args.pll_model or "stanfordnlp/mrt5-small", device=args.pll_device,
                                   batch_size=args.pll_batch, length_norm=args.byt5_length_norm,
                                   tokenizer_name=args.pll_tokenizer, amp=args.pll_amp)
    elif args.scorer == "xenc":
        xenc_model = args.xenc_model or args.pll_model
        if not xenc_model:
            parser.error("--scorer xenc requires --xenc-model <dir>")
        from realword_xenc import XencScorer
        scorer = XencScorer(xenc_model,
                            confusion_path=REPO_ROOT / f"eval/confusion/{args.lang}.json",
                            vocab_path=REPO_ROOT / f"models/{args.lang}/fasttext.{args.lang}.vocab.json",
                            device=args.pll_device, batch_size=args.pll_batch, amp=args.pll_amp,
                            strict=args.strict_tokenize)
    elif args.scorer == "feat":
        if not args.feat_model:
            parser.error("--scorer feat requires --feat-model <weights.json>")
        from realword_feat_reranker import FeatureRerankerScorer
        scorer = FeatureRerankerScorer(args.feat_model,
                                       confusion_path=REPO_ROOT / f"eval/confusion/{args.lang}.json",
                                       vocab_path=REPO_ROOT / f"models/{args.lang}/fasttext.{args.lang}.vocab.json",
                                       pll_model=args.pll_model or "distilroberta-base",
                                       device=args.pll_device, batch_size=args.pll_batch,
                                       amp=args.pll_amp)
    else:
        scorer = SCORERS[args.scorer](None, normalized)
    word_level = hasattr(scorer, "margins_ctx_words")
    if args.stage2 and not word_level:
        parser.error("--stage2 needs a word-level scorer (pll / byt5 / xenc / neural)")

    confusion_path = (Path(args.confusion) if args.confusion
                      else REPO_ROOT / f"eval/confusion/{args.lang}.json")
    if confusion_path.suffix == ".gz":
        import gzip
        with gzip.open(confusion_path, "rt") as fh:
            confusion = json.load(fh)["table"]
    else:
        confusion = json.loads(confusion_path.read_text())["table"]
    realword = json.loads((REPO_ROOT / f"eval/realword/{args.lang}.json").read_text())
    clean_lines = (REPO_ROOT / f"eval/realword/{args.lang}.clean.jsonl").read_text().splitlines()

    source_prior = {}
    for item in args.source_prior:
        code, _, weight = item.partition("=")
        source_prior[code] = source_prior.get(code, 0.0) + float(weight)

    def _blend(marg, codes, obs, candidates):
        """Channel-prior blend (issue #439): frequency rank + dl1 class,
        plus optional per-source priors (issue #480)."""
        if marg is None:
            return marg
        out = marg
        if args.blend_log:
            obs_idx = vocab[obs]
            cidx = np.array([vocab[c] for c in candidates], dtype=np.float64)
            out = out + args.blend_log * np.log((obs_idx + 1.0) / (cidx + 1.0))
        if args.blend_dl1:
            out = out + args.blend_dl1 * np.array(
                [1.0 if "dl1" in codes[c] else 0.0 for c in candidates])
        if source_prior:
            out = out + source_prior_term(codes, candidates, source_prior)
        return out

    allowed_sources = (frozenset(args.confusion_sources.split(","))
                       if args.confusion_sources else None)
    stage2_base = (frozenset(args.stage2_base_sources.split(","))
                   if args.stage2 else frozenset())

    def _stage2_gate(obs, correction, candidates, marg):
        """Two-stage retrieval (issue #480): the base slate (candidates with a
        base-source code) is always kept; the remaining candidates enter the
        slate only on a strong scorer margin. Coverage, the flag decision and
        the true-correction margin are all evaluated on the gated slate."""
        codes = confusion.get(obs, {})
        gated, gated_marg, _ = stage2_filter(
            candidates, marg, codes, stage2_base,
            mode=args.stage2_mode, threshold=args.stage2_threshold,
            abs_fallback=args.stage2_abs_fallback)
        true_pos = gated.index(correction) if correction in gated else None
        return gated, gated_marg, true_pos

    # ---- recall side -------------------------------------------------
    n_instances = covered = n_unmatched = 0
    slate_sizes: list[int] = []      # candidate-slate size per instance
    dump_kind, dump_key, dump_true, dump_marg = [], [], [], []
    margins_all: list[float] = []    # max over candidates (flag decision)
    margins_true: list[float] = []   # margin of the true correction
    pairs = realword["pairs"][:args.pair_limit] if args.pair_limit else realword["pairs"]
    for pair in pairs:
        typo, correction = pair["typo"], pair["correction"]
        if typo not in vocab or correction not in vocab:
            continue
        candidates = row_candidates(confusion, typo, vocab, allowed_sources)
        true_pos = candidates.index(correction) if correction in candidates else None
        for ctx_info in pair["contexts"]:
            if word_level:
                # sentence-level scorer: no fastText context needed; an
                # instance whose idx token is not the typo is unscoreable
                n_instances += 1
                _tick("recall", n_instances)
                if not args.stage2:
                    slate_sizes.append(len(candidates))
                    if true_pos is not None:
                        covered += 1
                    if not candidates:
                        continue
                    marg = scorer.margins_ctx_words(
                        typo, candidates, ctx_info["sentence"], ctx_info["idx"])
                    if marg is None:
                        n_unmatched += 1
                        continue
                    marg = _blend(marg, confusion.get(typo, {}), typo, candidates)
                else:
                    if not candidates:
                        slate_sizes.append(0)
                        continue
                    marg = scorer.margins_ctx_words(
                        typo, candidates, ctx_info["sentence"], ctx_info["idx"])
                    if marg is None:
                        n_unmatched += 1
                        slate_sizes.append(len(candidates))
                        continue
                    marg = _blend(marg, confusion.get(typo, {}), typo, candidates)
                    candidates, marg, true_pos = _stage2_gate(
                        typo, correction, candidates, marg)
                    slate_sizes.append(len(candidates))
                    if true_pos is not None:
                        covered += 1
                    if not candidates:
                        continue
                margins_all.append(float(marg.max()))
                if true_pos is not None:
                    margins_true.append(float(marg[true_pos]))
                if args.dump_rows:
                    dump_kind.append(0); dump_key.append(typo)
                    dump_true.append(true_pos if true_pos is not None else -1)
                    dump_marg.append(marg)
                continue
            ctx = (adjacent_ids(ctx_info["sentence"], ctx_info["idx"], vocab)
                   if args.scorer == "ctxlm"
                   else context_ids(ctx_info["sentence"], ctx_info["idx"], vocab, typo))
            if not ctx:
                continue
            n_instances += 1
            slate_sizes.append(len(candidates))
            if true_pos is not None:
                covered += 1
            if not candidates:
                continue
            if hasattr(scorer, "margins_ctx"):
                marg = scorer.margins_ctx(vocab[typo], [vocab[c] for c in candidates],
                                          ctx_info["sentence"], ctx_info["idx"], typo)
            else:
                marg = scorer.margins(vocab[typo], [vocab[c] for c in candidates], ctx)
            margins_all.append(float(marg.max()))
            if true_pos is not None:
                margins_true.append(float(marg[true_pos]))

    # ---- FP side -----------------------------------------------------
    rng = np.random.default_rng(42)
    sample = rng.choice(len(clean_lines), size=min(args.clean_sample, len(clean_lines)), replace=False)
    fp_margins: list[float] = []
    fp_seen = 0
    for si in sample:
        sentence = clean_lines[si]
        for idx, raw_tok in enumerate(sentence.split()):
            tok = _clean_token(raw_tok)
            if not tok or tok not in vocab or tok not in confusion:
                continue
            candidates = row_candidates(confusion, tok, vocab, allowed_sources)
            if word_level:
                if not candidates:
                    continue
                if not args.stage2:
                    fp_seen += 1
                    _tick("clean", fp_seen)
                    marg = scorer.margins_ctx_words(tok, candidates, sentence, idx)
                    if marg is None:
                        continue
                    marg = _blend(marg, confusion[tok], tok, candidates)
                else:
                    marg = scorer.margins_ctx_words(tok, candidates, sentence, idx)
                    if marg is None:
                        continue
                    marg = _blend(marg, confusion[tok], tok, candidates)
                    candidates, marg, _ = _stage2_gate(tok, None, candidates, marg)
                    if not candidates:
                        continue
                    fp_seen += 1
                    _tick("clean", fp_seen)
                fp_margins.append(float(marg.max()))
                if args.dump_rows:
                    dump_kind.append(1); dump_key.append(tok)
                    dump_true.append(-1); dump_marg.append(marg)
                continue
            ctx = (adjacent_ids(sentence, idx, vocab)
                   if args.scorer == "ctxlm"
                   else context_ids(sentence, idx, vocab, tok))
            if not candidates or not ctx:
                continue
            if hasattr(scorer, "margins_ctx"):
                marg = scorer.margins_ctx(vocab[tok], [vocab[c] for c in candidates],
                                          sentence, idx, tok)
            else:
                marg = scorer.margins(vocab[tok], [vocab[c] for c in candidates], ctx)
            fp_margins.append(float(marg.max()))

    ma, mt, mf = (np.array(x) if x else np.zeros(0) for x in (margins_all, margins_true, fp_margins))

    def at(tau: float) -> dict:
        return {
            "tau": round(float(tau), 4),
            "flag_rate_scoreable": round(float((ma > tau).mean()), 4) if ma.size else None,
            "recall_true_correction_top": round(float((mt > tau).mean()), 4) if mt.size else None,
            "fp_rate": round(float((mf > tau).mean()), 4) if mf.size else None,
        }

    grid = [at(t) for t in TAUS]
    operating = [at(np.quantile(mf, q)) for q in FP_ANCHORS] if mf.size else []

    if args.dump_rows:
        offs = np.cumsum([0] + [len(m) for m in dump_marg]).astype(np.int64)
        np.savez(args.dump_rows,
                 kind=np.array(dump_kind, dtype=np.int8),
                 key=np.array(dump_key, dtype=object),
                 true_pos=np.array(dump_true, dtype=np.int32),
                 offsets=offs,
                 margins=(np.concatenate(dump_marg).astype(np.float32)
                          if dump_marg else np.zeros(0, np.float32)))
        print(f"dumped {len(dump_kind)} rows -> {args.dump_rows}")

    probe_model = args.xenc_model or args.pll_model
    if args.scorer == "pll":
        probe_model = probe_model or "distilroberta-base"
    elif args.scorer == "feat":
        probe_model = probe_model or "distilroberta-base"
    elif args.scorer == "byt5":
        probe_model = probe_model or "stanfordnlp/mrt5-small"
    doc = {
        "language": args.lang,
        "scorer": args.scorer,
        **({"blend": {"log": args.blend_log, "dl1": args.blend_dl1}}
           if (args.blend_log or args.blend_dl1) else {}),
        **({"confusion_sources": sorted(allowed_sources)}
           if allowed_sources is not None else {}),
        **({"source_prior": source_prior} if source_prior else {}),
        **({"stage2": {
            "base_sources": args.stage2_base_sources.split(","),
            "mode": args.stage2_mode,
            "threshold": args.stage2_threshold,
            **({"abs_fallback": args.stage2_abs_fallback}
               if args.stage2_abs_fallback is not None else {}),
        }} if args.stage2 else {}),
        **({"model": probe_model,
            "batch": args.pll_batch, "amp": bool(args.pll_amp)}
           if args.scorer in ("pll", "byt5", "xenc", "feat") else {}),
        **({"feat_model": args.feat_model}
           if args.scorer == "feat" else {}),
        **({"strict_tokenize": True}
           if args.strict_tokenize else {}),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coverage": {
            "n_instances": n_instances,
            "table_covered_instances": covered,
            "table_coverage": round(covered / n_instances, 4) if n_instances else None,
            "slate_candidates": ({
                "mean": round(float(np.mean(slate_sizes)), 2),
                "median": float(np.median(slate_sizes)),
                "max": int(max(slate_sizes)),
            } if slate_sizes else None),
            "scoreable_instances": int(ma.size),
            "unscoreable_instances": n_unmatched,
            "clean_eligible_tokens": int(mf.size),
        },
        "operating_points_fp_anchored": operating,
        "grid": grid,
    }
    out = Path(args.out) if args.out else REPO_ROOT / f"eval/realword/{args.lang}.probe.{args.scorer}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["coverage"]))
    print(f"[{_time.time() - _t0:.1f}s] wrote {out}")
    print(f"{'tau':>8} {'flag%':>7} {'true-top%':>9} {'fp%':>6}")
    for r in operating:
        print(f"{r['tau']:>8} {r['flag_rate_scoreable']*100:>6.1f}% {r['recall_true_correction_top']*100:>8.1f}% {r['fp_rate']*100:>5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
