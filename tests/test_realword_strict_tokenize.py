#!/usr/bin/env python3
"""Unit tests for the strict whole-sentence slot tokenization (#511).

`SequenceBuilder(strict=True)` tokenizes the whole substituted sentence for
every candidate. It is required for tokenizers whose boundary behaviour makes
the cached prefix + pieces + suffix assembly diverge from whole-sentence
tokenization (SentencePiece leading-space normalisation on DeBERTa-v3 made
9.6% of candidate sequences differ in the parity check). A tiny fake
tokenizer reproduces that divergence without torch or model downloads.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from realword_xenc import SequenceBuilder, SlotContext  # noqa: E402


class _FakeTok:
    """Word-level tokenizer that mimics SentencePiece leading-space
    normalisation: a string starting with a space gets a distinct first id."""

    pad_token_id = 0
    mask_token_id = 99
    cls_token_id = 1
    sep_token_id = 2

    def __init__(self):
        self.words = {"the": 10, "cat": 11, "sat": 12, "cot": 13,
                      "mat": 14, "a": 15, "on": 16}

    def _ids(self, text):
        ids = [self.words.get(t, 3) for t in text.split()]
        if text.startswith(" ") and ids:
            ids[0] += 50
        return ids

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": self._ids(text)}
        if return_offsets_mapping:
            out["offset_mapping"] = [(0, 0)] * len(out["input_ids"])
        return out


class StrictTokenizeTest(unittest.TestCase):
    SENTENCE = "the cat sat on a mat"

    def test_fast_assembly_differs_and_strict_matches_full(self):
        tok = _FakeTok()
        fast = SlotContext(SequenceBuilder(tok, max_len=64), self.SENTENCE, 1)
        strict = SlotContext(SequenceBuilder(tok, max_len=64, strict=True),
                             self.SENTENCE, 1)
        full = SequenceBuilder(tok).full_ids("the cot sat on a mat")
        self.assertNotEqual(fast.seq_for("cot"), full)
        self.assertEqual(strict.seq_for("cot"), full)

    def test_observed_seq_is_full_in_both_modes(self):
        tok = _FakeTok()
        for strict in (False, True):
            ctx = SlotContext(SequenceBuilder(tok, max_len=64, strict=strict),
                              self.SENTENCE, 1)
            self.assertEqual(ctx.observed_seq(),
                             SequenceBuilder(tok).full_ids(self.SENTENCE))


if __name__ == "__main__":
    unittest.main()
