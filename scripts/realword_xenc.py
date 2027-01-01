"""Cross-encoder candidate reranker for the real-word harness (#456).

Plan S3 (kotoshu/kotoshu#456): rank the confusion-set candidates of an
observed word by reading the sentence with the candidate substituted at the
slot — a cross-encoder that sees context and candidate jointly. The score is
a single logit per (sentence, candidate) row; the harness margin is the
candidate logit minus the observed logit, the candidate-minus-observed
polarity every word-level scorer uses.

The channel-prior features of the #439 blend — the fastText rank ratio
log((obs_idx+1)/(cand_idx+1)) and the confusion-table dl1 flag, both relative
to the observed word — can be folded into the head as a linear term trained
jointly with the encoder (CrossEncoder.prior).

Slot semantics match the PLL scorer (MlmPllScorer._locate / _surface: the
alphabetic core of the idx-th whitespace token, candidates case-matched to
the observed core). Every row is tokenized as the whole substituted sentence,
identical to tokenizing the text itself: SequenceBuilder assembles the ids
from cached prefix/suffix pieces and carries the slot's leading whitespace on
the candidate pieces so no duplicate space token is emitted.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - torch-free environments (CI unit tests)
    torch = None
    nn = None

from realword_pll import MlmPllScorer

XENC_CONFIG = "xenc_config.json"
HEAD_FILE = "head.pt"


def channel_features(obs: str, cand: str, confusion: dict, vocab: dict) -> tuple[float, float]:
    """Channel-prior feature vector for `cand` against observed `obs`:
    (log rank ratio, dl1 flag) — the harness `_blend` features."""
    if cand == obs:
        return 0.0, 0.0
    oi = vocab.get(obs)
    ci = vocab.get(cand)
    logratio = math.log((oi + 1.0) / (ci + 1.0)) if oi is not None and ci is not None else 0.0
    dl1 = 1.0 if "dl1" in confusion.get(obs, {}).get(cand, ()) else 0.0
    return logratio, dl1


class SequenceBuilder:
    """Whole-sentence token ids for slot substitutions, without retokenizing
    the sentence per candidate.

    `prefix` stops before the slot's leading whitespace character (when the
    core is preceded by whitespace) and the candidate `pieces` carry that
    whitespace, so `prefix + pieces + suffix` equals tokenizing the whole
    substituted sentence. A core preceded by an apostrophe ("'s", "'t", ...)
    can change BPE segmentation across the boundary; those rare slots fall
    back to full-sentence tokenization.
    """

    def __init__(self, tok, max_pieces: int = 8, max_len: int | None = None,
                 strict: bool = False):
        self.tok = tok
        self.max_pieces = max_pieces
        self.max_len = max_len
        # strict: tokenize the whole substituted sentence for every candidate
        # (required when the tokenizer's boundary behaviour makes
        # prefix + pieces + suffix diverge from whole-sentence tokenization,
        # e.g. SentencePiece leading-space normalisation on DeBERTa-v3).
        self.strict = strict
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        self.mask_id = getattr(tok, "mask_token_id", None)
        cls_id = getattr(tok, "cls_token_id", None)
        sep_id = getattr(tok, "sep_token_id", None)
        self.bos_id = cls_id if cls_id is not None else getattr(tok, "bos_token_id", None)
        self.eos_id = sep_id if sep_id is not None else getattr(tok, "eos_token_id", None)
        self._pieces_cache: dict[tuple[str, str], list[int]] = {}

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def full_ids(self, text: str) -> list[int]:
        ids = self.ids(text)
        if self.bos_id is not None:
            ids = [self.bos_id] + ids
        if self.eos_id is not None:
            ids = ids + [self.eos_id]
        return ids

    def pieces(self, lead_ws: str, surface: str) -> list[int]:
        key = (lead_ws, surface)
        pcs = self._pieces_cache.get(key)
        if pcs is None:
            pcs = self.ids(lead_ws + surface)
            self._pieces_cache[key] = pcs
        return pcs


class SlotContext:
    """A located sentence slot, able to tokenize any candidate word in it."""

    def __init__(self, builder: SequenceBuilder, sentence: str, idx: int):
        self.builder = builder
        self.sentence = sentence
        self.idx = idx
        span = MlmPllScorer._locate(sentence, idx)
        if span is None:
            raise ValueError(f"slot {idx} not locatable in sentence")
        self.start, self.end = span
        self.observed_core = sentence[self.start:self.end]
        prev = sentence[self.start - 1] if self.start > 0 else ""
        nxt = sentence[self.end] if self.end < len(sentence) else ""
        self.lead_ws = prev if prev.isspace() else ""
        # An apostrophe ("'s", "'t", ...) or a non-ASCII letter adjacent to
        # the core changes the BPE segmentation across the slot boundary:
        # tokenize the whole substituted sentence there instead of pieces.
        self.full_text = (prev == "'"
                          or (prev.isalpha() and not prev.isascii())
                          or (nxt.isalpha() and not nxt.isascii()))
        cut = self.start - 1 if self.lead_ws else self.start
        left = builder.ids(sentence[:cut])
        if builder.bos_id is not None:
            left = [builder.bos_id] + left
        right = builder.ids(sentence[self.end:])
        if builder.eos_id is not None:
            right = right + [builder.eos_id]
        self.left, self.right = left, right

    def _too_long(self, seq: list[int]) -> bool:
        return self.builder.max_len is not None and len(seq) > self.builder.max_len

    def observed_seq(self) -> list[int] | None:
        """Token ids of the sentence as given (the observed word at the slot)."""
        b = self.builder
        pcs = b.pieces(self.lead_ws, self.observed_core)
        if not pcs or len(pcs) > b.max_pieces:
            return None
        seq = b.full_ids(self.sentence)
        return None if self._too_long(seq) else seq

    def seq_for(self, word: str) -> list[int] | None:
        """Token ids of the sentence with `word` (surface-matched) at the slot,
        or None when the word has too many pieces or the row is too long."""
        b = self.builder
        surf = MlmPllScorer._surface(word, self.observed_core)
        if self.full_text or b.strict:
            seq = b.full_ids(self.sentence[:self.start] + surf + self.sentence[self.end:])
        else:
            pcs = b.pieces(self.lead_ws, surf)
            if not pcs or len(pcs) > b.max_pieces:
                return None
            seq = self.left + pcs + self.right
        return None if self._too_long(seq) else seq


def _hidden_size(config) -> int:
    for attr in ("hidden_size", "dim", "d_model"):
        val = getattr(config, attr, None)
        if val is not None:
            return int(val)
    raise ValueError(f"cannot determine encoder hidden size from {type(config).__name__}")


if nn is not None:
    class CrossEncoder(nn.Module):
        """Encoder + CLS linear head + optional linear channel-prior term.

        logit = head(dropout(h_cls)) + w_log * log_rank_ratio + w_dl1 * dl1_flag
        """

        def __init__(self, encoder, dropout: float = 0.1, use_prior: bool = True):
            super().__init__()
            self.encoder = encoder
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(_hidden_size(encoder.config), 1)
            if use_prior:
                self.prior = nn.Linear(2, 1, bias=False)
                nn.init.zeros_(self.prior.weight)
            else:
                self.prior = None

        def encode_logits(self, input_ids, attention_mask, features=None):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            h = hidden.last_hidden_state[:, 0]
            logits = self.head(self.dropout(h)).squeeze(-1).float()
            if self.prior is not None and features is not None:
                logits = logits + self.prior(features.float()).squeeze(-1)
            return logits
else:  # pragma: no cover - torch-free environments
    class CrossEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("realword_xenc.CrossEncoder requires torch")


def save_xenc(model: CrossEncoder, tokenizer, out_dir, config: dict) -> None:
    """Save encoder + tokenizer + head weights + xenc config to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(out)
    tokenizer.save_pretrained(out)
    head = {k: v.detach().cpu() for k, v in model.state_dict().items()
            if not k.startswith("encoder.")}
    torch.save(head, out / HEAD_FILE)
    (out / XENC_CONFIG).write_text(json.dumps(config, indent=1) + "\n")


def load_xenc(model_dir, device="cpu"):
    """Load a saved cross-encoder; returns (model in eval mode, tokenizer, config)."""
    from transformers import AutoModel, AutoTokenizer

    model_dir = Path(model_dir)
    head_path = model_dir / HEAD_FILE
    if not head_path.exists():
        raise FileNotFoundError(f"{head_path} missing: not a saved cross-encoder directory")
    cfg_path = model_dir / XENC_CONFIG
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    encoder = AutoModel.from_pretrained(str(model_dir))
    model = CrossEncoder(encoder, dropout=cfg.get("dropout", 0.1),
                         use_prior=cfg.get("use_prior", True))
    model.load_state_dict(torch.load(str(head_path), map_location="cpu"), strict=False)
    model.to(device).eval()
    return model, tok, cfg


class XencScorer:
    """Cross-encoder margins for the eval_realword_detection harness.

    margins_ctx_words(observed, candidates, sentence, idx) returns the
    candidate-minus-observed logit margins aligned with `candidates`
    (unscoreable candidates get -inf), or None when the observed slot is
    unscoreable.
    """

    def __init__(self, model_dir, confusion_path, vocab_path, device="auto",
                 batch_size: int = 512, max_pieces: int = 8, max_len: int | None = 512,
                 amp: bool = False, strict: bool = False):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model, self.tok, self.cfg = load_xenc(model_dir, self.device)
        self.use_prior = self.model.prior is not None
        self.batch_size = batch_size
        self.amp = amp and self.device.type == "cuda"
        conf = json.loads(Path(confusion_path).read_text())
        self.confusion = conf["table"] if "table" in conf else conf
        self.vocab = json.loads(Path(vocab_path).read_text())["word_to_idx"]
        self.builder = SequenceBuilder(self.tok, max_pieces=max_pieces,
                                       max_len=max_len, strict=strict)

    def _score_rows(self, rows: list[tuple[list[int], tuple[float, float]]]) -> np.ndarray:
        """One logit per (input ids, channel features) row."""
        out = np.empty(len(rows), dtype=np.float32)
        pad_id = self.builder.pad_id
        for b0 in range(0, len(rows), self.batch_size):
            chunk = rows[b0:b0 + self.batch_size]
            width = max(len(seq) for seq, _ in chunk)
            ids = np.full((len(chunk), width), pad_id, dtype=np.int64)
            for i, (seq, _) in enumerate(chunk):
                ids[i, :len(seq)] = seq
            feats = np.asarray([f for _, f in chunk], dtype=np.float32)
            id_t = torch.from_numpy(ids).to(self.device)
            attn = (id_t != pad_id).long()
            feat_t = torch.from_numpy(feats).to(self.device)
            with torch.no_grad():
                if self.amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = self.model.encode_logits(id_t, attn, feat_t)
                else:
                    logits = self.model.encode_logits(id_t, attn, feat_t)
            out[b0:b0 + len(chunk)] = logits.float().cpu().numpy()
        return out

    def margins_ctx_words(self, observed, candidates, sentence, idx):
        """Candidate-minus-observed logit margins, aligned with `candidates`."""
        try:
            ctx = SlotContext(self.builder, sentence, idx)
        except ValueError:
            return None
        obs_seq = ctx.observed_seq()
        if obs_seq is None:
            return None
        rows = [(obs_seq, (0.0, 0.0))]
        slots: list[int | None] = []
        for cand in candidates:
            seq = ctx.seq_for(cand)
            if seq is None:
                slots.append(None)
                continue
            feats = (channel_features(observed, cand, self.confusion, self.vocab)
                     if self.use_prior else (0.0, 0.0))
            slots.append(len(rows))
            rows.append((seq, feats))
        scores = self._score_rows(rows)
        base = float(scores[0])
        out = np.full(len(candidates), -np.inf, dtype=np.float64)
        for i, slot in enumerate(slots):
            if slot is not None:
                out[i] = float(scores[slot]) - base
        return out
