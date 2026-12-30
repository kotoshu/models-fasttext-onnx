"""Masked-LM pseudo-log-likelihood (PLL) scorer for the real-word harness.

Plan S3 (#432, models-fasttext-onnx/TODO.sota/3-contextual-reranker-mlm.md):
rank EXISTING confusion-set candidates — never generate — by how well each
fits the sentence according to a masked language model.

Score (Salazar et al., 2020, "Masked Language Model Scoring"):

    PLL(w | ctx) = sum over surface pieces i of w of
                   log P(w_i | ctx, w_{<i} visible, w_{>i} visible, w_i masked)

A single-piece candidate needs one masked slot; every single-piece candidate
of an instance is scored from the SAME forward (one logits vector), so the
cost per instance is one forward plus one per piece of the multi-piece
candidates and of the observed word.

The target word is located by its alphabetic core inside the idx-th
whitespace token; attached punctuation stays in the context. Candidates are
surface-matched to the observed token's case (lower / Capitalized / UPPER).

Masked inputs are the sentence's natural tokenization with the slot's own
token(s) replaced by [MASK] (#470): the whitespace before the core is carried
on the slot's pieces, so no separate `Ġ` space token is emitted before the
slot. Slots whose boundary can change BPE segmentation (preceding apostrophe,
adjacent non-ASCII letter) tokenize the whole substituted sentence.
"""

from __future__ import annotations

import re

_CORE = re.compile(r"[A-Za-z]+")


def locate_slot(sentence, idx):
    """Char span of the alphabetic core of the idx-th whitespace token."""
    toks = list(re.finditer(r"\S+", sentence))
    if not (0 <= idx < len(toks)):
        return None
    m = toks[idx]
    core = _CORE.search(sentence, m.start(), m.end())
    if core is None:
        return None
    return core.start(), core.end()


def match_surface(word, observed_core):
    """Match the candidate's case to the observed token's surface."""
    if len(observed_core) > 1 and observed_core.isupper():
        return word.upper()
    if observed_core[:1].isupper():
        return word.capitalize()
    return word


class SlotTokenizer:
    """Whole-sentence tokenization of a word slot for masked-LM scoring.

    The slot is the alphabetic core of the idx-th whitespace token. The
    prefix is cut before the slot's leading space (only a literal space
    attaches to the following word in GPT-2 BPE); the slot pieces carry it
    (`lead_ws + surface`), so `left + pieces + right` equals tokenizing the
    whole substituted sentence: `ids("The ")` would otherwise end in its own
    `Ġ` token ahead of a `Ġ...` slot piece.
    """

    def __init__(self, tok, max_pieces=8):
        self.tok = tok
        self.max_pieces = max_pieces
        self.mask_id = getattr(tok, "mask_token_id", None)
        cls_id = getattr(tok, "cls_token_id", None)
        sep_id = getattr(tok, "sep_token_id", None)
        self.bos_id = cls_id if cls_id is not None else getattr(tok, "bos_token_id", None)
        self.eos_id = sep_id if sep_id is not None else getattr(tok, "eos_token_id", None)
        self._pieces_cache = {}

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def pieces(self, lead_ws, surface):
        """(context_prefix, word_pieces) for `surface` at the slot.

        Tokenizes `lead_ws + surface` once and splits on the word's char
        span: the leading space rides on the first word piece when BPE
        absorbs it (`Ġcat`), and is returned as context when BPE leaves it
        standalone (`Ġ`, `urn`).
        """
        key = (lead_ws, surface)
        got = self._pieces_cache.get(key)
        if got is None:
            if not lead_ws:
                got = ((), tuple(self.ids(surface)))
            else:
                enc = self.tok(lead_ws + surface, add_special_tokens=False,
                               return_offsets_mapping=True)
                w0, w1 = len(lead_ws), len(lead_ws) + len(surface)
                prefix, word = [], []
                for pid, (s, e) in zip(enc["input_ids"], enc["offset_mapping"]):
                    if e > w0 and s < w1:
                        word.append(pid)
                    else:
                        prefix.append(pid)
                got = (tuple(prefix), tuple(word))
            self._pieces_cache[key] = got
        return got

    def slot(self, sentence, idx):
        """WordSlot for whitespace token `idx`, or None if not locatable."""
        span = locate_slot(sentence, idx)
        if span is None:
            return None
        return WordSlot(self, sentence, idx, span)


class WordSlot:
    """A located word slot able to tokenize any surface form at the slot."""

    def __init__(self, tokenizer: SlotTokenizer, sentence, idx, span):
        self.tb = tokenizer
        self.sentence = sentence
        self.idx = idx
        self.start, self.end = span
        self.observed_core = sentence[self.start:self.end]
        prev = sentence[self.start - 1] if self.start > 0 else ""
        nxt = sentence[self.end] if self.end < len(sentence) else ""
        # Only a literal space attaches to the following word in GPT-2 BPE
        # (` ?\p{L}+`); a tab/newline is its own token and stays in the
        # context prefix.
        self.lead_ws = " " if prev == " " else ""
        # A preceding apostrophe ("'s", "'t", ...) or an adjacent non-ASCII
        # letter puts the slot and its neighbour in one BPE pre-token:
        # tokenize the whole substituted sentence there instead of
        # prefix + pieces + suffix.
        self.full_text = (prev == "'"
                          or (prev.isalpha() and not prev.isascii())
                          or (nxt.isalpha() and not nxt.isascii()))
        cut = self.start - 1 if self.lead_ws else self.start
        left = tokenizer.ids(sentence[:cut])
        if tokenizer.bos_id is not None:
            left = [tokenizer.bos_id] + left
        right = tokenizer.ids(sentence[self.end:])
        if tokenizer.eos_id is not None:
            right = right + [tokenizer.eos_id]
        self.left, self.right = left, right

    def _full_tokenization(self, surface):
        """(ids, positions) for `surface` substituted at the slot, with
        whole-sentence tokenization; positions index the tokens covering it."""
        text = self.sentence[:self.start] + surface + self.sentence[self.end:]
        enc = self.tb.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs = enc["offset_mapping"]
        w0, w1 = self.start, self.start + len(surface)
        positions = [k for k, (s, e) in enumerate(offs)
                     if not (s == 0 and e == 0) and e > w0 and s < w1]
        return ids, positions

    def _common_pieces(self, surface):
        """(left_with_prefix, word_pieces) for a non-full-text slot, or
        None when `surface` is unscoreable (empty or > max_pieces)."""
        prefix, pcs = self.tb.pieces(self.lead_ws, surface)
        if not pcs or len(pcs) > self.tb.max_pieces:
            return None
        return list(self.left) + list(prefix), list(pcs)

    def single_piece(self, surface):
        """(left_with_prefix, piece_id) when `surface` is a single token at
        a common slot; None otherwise (multi-piece, full-text slot, or
        unscoreable)."""
        if self.full_text:
            return None
        got = self._common_pieces(surface)
        if got is None or len(got[1]) != 1:
            return None
        return got[0], got[1][0]

    def piece_ids(self, surface):
        """Token ids of `surface` at the slot in the sentence's natural
        tokenization, or None when unscoreable (empty or > max_pieces)."""
        if self.full_text:
            ids, positions = self._full_tokenization(surface)
            if not positions or len(positions) > self.tb.max_pieces:
                return None
            return [ids[k] for k in positions]
        got = self._common_pieces(surface)
        return None if got is None else got[1]

    def masked_rows(self, surface):
        """[(input_ids, mask_pos, piece_id)] — one row per piece of
        `surface`, masking that piece with the rest of the sentence visible.
        Empty when the surface is unscoreable at the slot."""
        if not self.full_text:
            got = self._common_pieces(surface)
            if got is None:
                return []
            left, pcs = got
            return [(left + pcs[:i] + [self.tb.mask_id] + pcs[i + 1:] + self.right,
                     len(left) + i, pid)
                    for i, pid in enumerate(pcs)]
        ids, positions = self._full_tokenization(surface)
        if not positions or len(positions) > self.tb.max_pieces:
            return []
        seq_base = list(ids)
        if self.tb.bos_id is not None:
            seq_base = [self.tb.bos_id] + seq_base
        if self.tb.eos_id is not None:
            seq_base = seq_base + [self.tb.eos_id]
        off = 1 if self.tb.bos_id is not None else 0
        rows = []
        for k in positions:
            seq = list(seq_base)
            pid = seq[off + k]
            seq[off + k] = self.tb.mask_id
            rows.append((seq, off + k, pid))
        return rows


class MlmPllScorer:
    """PLL margins for the eval_realword_detection harness.

    margins_ctx_words(observed, candidates, sentence, idx) returns the
    candidate-minus-observed PLL margins aligned with `candidates`
    (unscoreable candidates get -inf), or None when the instance is
    unscoreable (slot not locatable or observed word missing).
    """

    _locate = staticmethod(locate_slot)
    _surface = staticmethod(match_surface)

    def __init__(self, model_name="distilroberta-base", device="auto",
                 batch_size=256, max_pieces=8, amp=False):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.slot_tok = SlotTokenizer(self.tok, max_pieces=max_pieces)
        self.mask_id = self.slot_tok.mask_id
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self.bos_id = self.slot_tok.bos_id
        self.eos_id = self.slot_tok.eos_id
        self.batch_size = batch_size
        self.max_pieces = max_pieces
        self.amp = amp and self.device.type == "cuda"  # bf16 autocast on GPU

    # -- scoring -------------------------------------------------------

    def _forward(self, rows):
        """rows: list of (input_ids, mask_pos, lookup_ids) -> list of values."""
        torch = self.torch
        out = []
        for b0 in range(0, len(rows), self.batch_size):
            chunk = rows[b0:b0 + self.batch_size]
            width = max(len(seq) for seq, _, _ in chunk)
            ids = torch.full((len(chunk), width), self.pad_id, dtype=torch.long)
            pos = []
            for i, (seq, mask_pos, _) in enumerate(chunk):
                ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                pos.append(mask_pos)
            ids = ids.to(self.device)
            attn = (ids != self.pad_id).long()
            with torch.no_grad():
                if self.amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = self.model(input_ids=ids, attention_mask=attn).logits
                else:
                    logits = self.model(input_ids=ids, attention_mask=attn).logits
            sel = logits[torch.arange(len(chunk), device=self.device),
                          torch.tensor(pos, device=self.device)].float()
            logp = torch.log_softmax(sel, dim=-1).cpu()
            for i, (_, _, lookup) in enumerate(chunk):
                out.append([float(logp[i][k]) for k in lookup])
        return out

    def pll(self, sentence, idx, words):
        """PLL of each word in `words` at the sentence slot; {word: float}.

        `words` are the forms to score (already surface-matched); the slot is
        located from the raw sentence at whitespace token `idx`.
        """
        slot = self.slot_tok.slot(sentence, idx)
        if slot is None:
            return None

        plls = {}
        piece_rows = []       # (word, seq, mask_pos, pid) — one per piece
        common_single = {}    # tuple(left) -> {pid: [words]}
        full_single = {}      # (seq_tuple, mask_pos) -> {pid: [words]}
        for word in words:
            single = slot.single_piece(word)
            if single is not None:
                left, pid = single
                group = common_single.setdefault(tuple(left), {})
                group.setdefault(pid, []).append(word)
                continue
            rows = slot.masked_rows(word)
            if not rows:
                continue
            if len(rows) == 1:
                seq, pos, pid = rows[0]
                group = full_single.setdefault((tuple(seq), pos), {})
                group.setdefault(pid, []).append(word)
            else:
                for seq, pos, pid in rows:
                    piece_rows.append((word, seq, pos, pid))
        if not common_single and not full_single and not piece_rows:
            return plls

        batch = [(seq, pos, [pid]) for _, seq, pos, pid in piece_rows]
        assigns = []  # (row index, sorted pids, pid -> words)
        for left, pid_map in common_single.items():
            pids = sorted(pid_map)
            assigns.append((len(batch), pids, pid_map))
            batch.append((list(left) + [self.mask_id] + slot.right, len(left), pids))
        for (seq, pos), pid_map in full_single.items():
            pids = sorted(pid_map)
            assigns.append((len(batch), pids, pid_map))
            batch.append((list(seq), pos, pids))

        vals = self._forward(batch)
        for (word, _, _, _), v in zip(piece_rows, vals[:len(piece_rows)]):
            plls[word] = plls.get(word, 0.0) + v[0]
        for row_idx, pids, pid_map in assigns:
            for pid, val in zip(pids, vals[row_idx]):
                for w in pid_map[pid]:
                    plls[w] = val
        return plls

    def margins_ctx_words(self, observed, candidates, sentence, idx):
        """Candidate-minus-observed PLL margins, aligned with `candidates`."""
        import numpy as np

        span = self._locate(sentence, idx)
        if span is None:
            return None
        observed_core = sentence[span[0]:span[1]]
        cand_surface = [self._surface(c, observed_core) for c in candidates]
        plls = self.pll(sentence, idx, [observed_core] + cand_surface)
        if plls is None or observed_core not in plls:
            return None
        base = plls[observed_core]
        out = np.full(len(candidates), -np.inf, dtype=np.float64)
        for i, cs in enumerate(cand_surface):
            if cs in plls:
                out[i] = plls[cs] - base
        return out
