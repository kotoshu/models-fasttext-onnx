"""Byte-level encoder-decoder conditional scorer for the real-word harness.

kotoshu/kotoshu#433 — a backbone for the S3 real-word scorer with no
vocabulary: every candidate is scored as a byte string, so nothing is out
of vocabulary (MrT5, arXiv:2410.20771, is a ByT5-small derivative with a
learned delete gate that halves the encoder sequence).

Score (noisy-channel conditional likelihood, no generation):

    score(w | ctx) = log P(bytes(w) </s> | encoder(left <extra_id_0> right))

The decoder never generates: every candidate is teacher-forced in ONE
batched decoder pass per instance, so out-of-slate output is impossible by
construction. One encoder pass per instance is shared by all candidates.
"""

from __future__ import annotations

import re

_CORE = re.compile(r"[A-Za-z]+")
SENTINEL = "<extra_id_0>"


class Seq2seqByteScorer:
    """Byte-level candidate-minus-observed log-likelihood margins."""

    def __init__(self, model_name="stanfordnlp/mrt5-small", device="auto",
                 batch_size=256, max_bytes=32, length_norm=False, tokenizer_name=None,
                 amp=False):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        # MrT5 ships config + modeling code only; its card says to use the
        # google/byt5-small tokenizer (same byte vocab + sentinels)
        self.tok = AutoTokenizer.from_pretrained(tokenizer_name or model_name, trust_remote_code=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.pad_id = self.model.config.pad_token_id or 0
        self.sentinel_id = self.tok.convert_tokens_to_ids(SENTINEL)
        if self.sentinel_id is None or self.sentinel_id == self.tok.unk_token_id:
            raise ValueError(f"{model_name}: no {SENTINEL} token")
        self.batch_size = batch_size
        self.max_bytes = max_bytes
        self.length_norm = length_norm
        self.amp = amp and self.device.type == "cuda"
        # MrT5 raises when the delete gate masks every token (a training
        # collapse guard). At inference we never hard-delete, so the check
        # has no meaning — relax the threshold to disable it.
        for module in self.model.modules():
            if getattr(module, "deletion_threshold", None) is not None:
                module.deletion_threshold = -1e9
        self._labels_cache = {}

    # -- helpers -------------------------------------------------------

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
        if len(observed_core) > 1 and observed_core.isupper():
            return word.upper()
        if observed_core[:1].isupper():
            return word.capitalize()
        return word

    def _labels(self, word):
        """Byte ids of the word plus </s> (the decoder target)."""
        if word not in self._labels_cache:
            ids = self.tok(word, add_special_tokens=True)["input_ids"]
            self._labels_cache[word] = ids
        return self._labels_cache[word]

    # -- scoring -------------------------------------------------------

    @staticmethod
    def _expand_encoder_output(out, n):
        """Clone the single-sentence encoder output onto a batch of n."""
        fields = {"last_hidden_state": out.last_hidden_state.expand(n, -1, -1)}
        dgm = getattr(out, "delete_gate_mask", None)
        if dgm is not None:
            fields["delete_gate_mask"] = dgm.expand(n, *([-1] * (dgm.dim() - 1)))
        return type(out)(**fields)

    def _model_call(self, **kwargs):
        torch = self.torch
        if self.amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return self.model(**kwargs)
        return self.model(**kwargs)

    def score(self, sentence, idx, words):
        """{word: score} for each word of `words` at the sentence slot."""
        span = self._locate(sentence, idx)
        if span is None:
            return None
        start, end = span
        torch = self.torch
        enc_ids = self.tok(sentence[:start] + SENTINEL + sentence[end:])["input_ids"]
        enc = torch.tensor([enc_ids], dtype=torch.long, device=self.device)
        # one encoder pass per instance, shared by every candidate chunk;
        # MrT5's decoder reads a custom encoder-output object carrying
        # delete_gate_mask, so the object is cloned per chunk, not rebuilt
        with torch.no_grad():
            enc_out = self.model.get_encoder()(input_ids=enc, return_dict=True)
        enc_len = enc_out.last_hidden_state.shape[1]

        scored = {}
        batchable = []
        for w in words:
            labels = self._labels(w)
            if len(labels) > self.max_bytes + 1:
                continue
            batchable.append((w, labels))

        for b0 in range(0, len(batchable), self.batch_size):
            chunk = batchable[b0:b0 + self.batch_size]
            width = max(len(l) for _, l in chunk)
            dec = torch.full((len(chunk), width), self.pad_id, dtype=torch.long)
            tgt = torch.full((len(chunk), width), -100, dtype=torch.long)
            for i, (_, labels) in enumerate(chunk):
                # decoder input: <pad> + bytes; target: bytes + </s>
                dec[i, :len(labels) - 1] = torch.tensor(labels[:-1])
                tgt[i, :len(labels)] = torch.tensor(labels)
            dec, tgt = dec.to(self.device), tgt.to(self.device)
            n = len(chunk)
            with torch.no_grad():
                out = self._model_call(encoder_outputs=self._expand_encoder_output(enc_out, n),
                                       attention_mask=torch.ones(1, enc_len, dtype=torch.long,
                                                                 device=self.device).expand(n, -1),
                                       decoder_input_ids=dec)
            logp = torch.log_softmax(out.logits.float(), dim=-1)
            tok_lp = logp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            tok_lp = tok_lp.masked_fill(tgt.eq(-100), 0.0)
            sums = tok_lp.sum(dim=-1)
            if self.length_norm:
                sums = sums / tgt.ne(-100).sum(dim=-1).clamp_min(1)
            for (w, _), s in zip(chunk, sums.cpu().tolist()):
                scored[w] = float(s)
        return scored

    def margins_ctx_words(self, observed, candidates, sentence, idx):
        """Candidate-minus-observed margins aligned with `candidates`."""
        import numpy as np

        span = self._locate(sentence, idx)
        if span is None:
            return None
        observed_core = sentence[span[0]:span[1]]
        cand_surface = [self._surface(c, observed_core) for c in candidates]
        scored = self.score(sentence, idx, [observed_core] + cand_surface)
        if scored is None or observed_core not in scored:
            return None
        base = scored[observed_core]
        out = np.full(len(candidates), -np.inf, dtype=np.float64)
        for i, cs in enumerate(cand_surface):
            if cs in scored:
                out[i] = scored[cs] - base
        return out
