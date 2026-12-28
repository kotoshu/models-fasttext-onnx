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
"""

from __future__ import annotations

import re

_CORE = re.compile(r"[A-Za-z]+")


class MlmPllScorer:
    """PLL margins for the eval_realword_detection harness.

    margins_ctx_words(observed, candidates, sentence, idx) returns the
    candidate-minus-observed PLL margins aligned with `candidates`
    (unscoreable candidates get -inf), or None when the instance is
    unscoreable (slot not locatable or observed word missing).
    """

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
        self.mask_id = self.tok.mask_token_id
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        cls_id = getattr(self.tok, "cls_token_id", None)
        sep_id = getattr(self.tok, "sep_token_id", None)
        self.bos_id = cls_id if cls_id is not None else getattr(self.tok, "bos_token_id", None)
        self.eos_id = sep_id if sep_id is not None else getattr(self.tok, "eos_token_id", None)
        self.batch_size = batch_size
        self.max_pieces = max_pieces
        self.amp = amp and self.device.type == "cuda"  # bf16 autocast on GPU
        self._pieces_cache = {}

    # -- tokenization helpers ------------------------------------------

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _word_pieces(self, word, lead_space):
        key = (word, lead_space)
        if key not in self._pieces_cache:
            self._pieces_cache[key] = self._ids(
                (" " if lead_space else "") + word)
        return self._pieces_cache[key]

    @staticmethod
    def _locate(sentence, idx):
        """Char span of the alphabetic core of the idx-th whitespace token."""
        toks = list(re.finditer(r"\S+", sentence))
        if not (0 <= idx < len(toks)):
            return None
        m = toks[idx]
        core = _CORE.search(sentence, m.start(), m.end())
        if core is None:
            return None
        return core.start(), core.end()

    @staticmethod
    def _surface(word, observed_core):
        """Match the candidate's case to the observed token's surface."""
        if len(observed_core) > 1 and observed_core.isupper():
            return word.upper()
        if observed_core[:1].isupper():
            return word.capitalize()
        return word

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
        span = self._locate(sentence, idx)
        if span is None:
            return None
        start, end = span
        lead_space = start > 0 and sentence[start - 1].isspace()
        left = self._ids(sentence[:start])
        right = self._ids(sentence[end:])
        if self.bos_id is not None:
            left = [self.bos_id] + left
        if self.eos_id is not None:
            right = right + [self.eos_id]

        plls = {}
        multi_rows = []      # (word, pid, seq, mask_pos)
        single_ids = {}      # pid -> [words]
        for word in words:
            pcs = self._word_pieces(word, lead_space)
            if not pcs or len(pcs) > self.max_pieces:
                continue
            if len(pcs) == 1:
                single_ids.setdefault(pcs[0], []).append(word)
            else:
                for i, pid in enumerate(pcs):
                    seq = left + pcs[:i] + [self.mask_id] + pcs[i + 1:] + right
                    multi_rows.append((word, pid, seq, len(left) + i))
        if not single_ids and not multi_rows:
            return plls

        rows = [(seq, pos, [pid]) for _, pid, seq, pos in multi_rows]
        single_at = None
        single_pids = []
        if single_ids:
            single_pids = sorted(single_ids)
            single_at = len(rows)
            rows.append((left + [self.mask_id] + right, len(left), single_pids))

        vals = self._forward(rows)
        for (word, _, _, _), v in zip(multi_rows, vals[:len(multi_rows)]):
            plls[word] = plls.get(word, 0.0) + v[0]
        if single_at is not None:
            for pid, val in zip(single_pids, vals[single_at]):
                for w in single_ids[pid]:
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
