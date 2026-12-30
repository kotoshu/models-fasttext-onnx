#!/usr/bin/env python3
"""Regression tests for the real-word PLL slot tokenization (#470).

The masked input must be the sentence's natural tokenization with the slot's
token(s) replaced by [MASK] — in particular no duplicated `Ġ` space token
ahead of the slot (`... ĠThe Ġ [MASK]` was the bug). Runs without a model:
the assertions use a tiny GPT-2-style byte-level BPE fixture whose
pre-tokenization and byte table reproduce the space artifact, and the same
cases run against distilroberta-base's tokenizer when transformers is
installed.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from realword_pll import SlotTokenizer, match_surface  # noqa: E402
from train_realword_pll_reranker import RowBuilder  # noqa: E402

try:  # optional: real tokenizer if the environment has transformers
    from transformers import AutoTokenizer
except Exception:  # pragma: no cover - transformers is absent in CI
    AutoTokenizer = None


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-to-unicode table (space -> Ġ)."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class TinyBpeTokenizer:
    """Minimal GPT-2-style byte-level BPE tokenizer for the tokenization tests.

    Pre-tokenizes with the GPT-2 regex, encodes bytes through the GPT-2
    byte-to-unicode table (space -> Ġ) and applies a tiny merge list, so
    `ids("The ")` ends in a `Ġ` token exactly as distilroberta's does.
    """

    _PRETOK = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
    )
    MERGES = [
        ("T", "h"), ("Th", "e"),
        ("h", "e"),
        ("Ġ", "c"), ("Ġc", "a"), ("Ġca", "t"),
        ("Ġ", "s"), ("Ġs", "a"), ("Ġsa", "t"),
        ("Ġ", "C"), ("ĠC", "a"), ("ĠCa", "t"),
        ("C", "a"), ("Ca", "t"),
        ("c", "a"), ("ca", "t"),
        ("Ġ", "'"),
    ]

    def __init__(self):
        self.byte_enc = _bytes_to_unicode()
        self.vocab = {sym: i for i, sym in enumerate(self.byte_enc.values())}
        self.ranks = {}
        for rank, (a, b) in enumerate(self.MERGES):
            merged = a + b
            if merged not in self.vocab:
                self.vocab[merged] = len(self.vocab)
            self.ranks[(a, b)] = rank
        for tok in ("<s>", "<pad>", "</s>", "<mask>"):
            self.vocab[tok] = len(self.vocab)
        self.id_to_tok = {i: t for t, i in self.vocab.items()}
        self.cls_token_id = self.vocab["<s>"]
        self.pad_token_id = self.vocab["<pad>"]
        self.sep_token_id = self.vocab["</s>"]
        self.mask_token_id = self.vocab["<mask>"]

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self.id_to_tok[ids]
        return [self.id_to_tok[i] for i in ids]

    def _pretok(self, text):
        return [(m.group(0), m.start(), m.end())
                for m in self._PRETOK.finditer(text)]

    def _bpe(self, piece):
        """[(symbol, b0, b1)] for the UTF-8 bytes of `piece`."""
        raw = piece.encode("utf-8")
        toks = [(self.byte_enc[b], i, i + 1) for i, b in enumerate(raw)]
        while len(toks) > 1:
            best = None
            for i in range(len(toks) - 1):
                rank = self.ranks.get((toks[i][0], toks[i + 1][0]))
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, i)
            if best is None:
                break
            _, i = best
            a, b = toks[i], toks[i + 1]
            toks[i:i + 2] = [(a[0] + b[0], a[1], b[2])]
        return toks

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = [], []
        for piece, start, _end in self._pretok(text):
            byte_to_char = []
            for ci, ch in enumerate(piece):
                byte_to_char.extend([ci] * len(ch.encode("utf-8")))
            for sym, b0, b1 in self._bpe(piece):
                ids.append(self.vocab[sym])
                offsets.append((start + byte_to_char[b0],
                                start + byte_to_char[b1 - 1] + 1))
        if add_special_tokens:
            ids = [self.cls_token_id] + ids + [self.sep_token_id]
            offsets = [(0, 0)] + offsets + [(0, 0)]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _natural_masked_rows(tok, sentence, start, end, surface):
    """Oracle: tokenize the substituted sentence and mask, in turn, every
    token whose offset overlaps the substituted surface span."""
    sub = sentence[:start] + surface + sentence[end:]
    enc = tok(sub, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), enc["offset_mapping"]
    bos = getattr(tok, "cls_token_id", None)
    eos = getattr(tok, "sep_token_id", None)
    seq_base = ([bos] if bos is not None else []) + ids + ([eos] if eos is not None else [])
    off = 1 if bos is not None else 0
    w0, w1 = start, start + len(surface)
    rows = []
    for k, (s, e) in enumerate(offs):
        if (s, e) == (0, 0) or not (e > w0 and s < w1):
            continue
        seq = list(seq_base)
        pid = seq[off + k]
        seq[off + k] = tok.mask_token_id
        rows.append((seq, off + k, pid))
    return rows


class SlotTokenizationContract:
    """Assertions shared by the fixture tokenizer and distilroberta."""

    tok = None  # set by subclasses

    def _slot(self, sentence, idx, max_pieces=8):
        return SlotTokenizer(self.tok, max_pieces=max_pieces).slot(sentence, idx)

    def _tokens(self, ids):
        return self.tok.convert_ids_to_tokens(ids)

    def assert_natural(self, sentence, idx, word):
        slot = self._slot(sentence, idx)
        rows = slot.masked_rows(word)
        natural = _natural_masked_rows(self.tok, sentence, slot.start, slot.end, word)
        self.assertEqual(rows, natural)
        return slot, rows

    def test_slot_after_word_no_duplicate_space(self):
        slot, rows = self.assert_natural("The cat sat.", 1, "cat")
        self.assertFalse(slot.full_text)
        self.assertEqual(len(rows), 1)
        toks = self._tokens(rows[0][0])
        self.assertNotIn("Ġ", toks)
        self.assertEqual(toks[1], "The")
        self.assertEqual(toks[2], "<mask>")
        self.assertEqual(rows[0][1], 2)
        # the masked sequence is the natural sentence tokenization:
        # <s> The <mask> Ġsat . </s>  (not <s> The Ġ <mask> Ġsat . </s>)
        self.assertEqual(toks[2:], ["<mask>", "Ġsat", ".", "</s>"])

    def test_sentence_initial_word_has_no_lead_space(self):
        slot, rows = self.assert_natural("Cat sat.", 0, "Cat")
        self.assertEqual(slot.lead_ws, "")
        toks = self._tokens(rows[0][0])
        self.assertEqual(toks[:3], ["<s>", "<mask>", "Ġsat"])
        self.assertNotIn("Ġ", toks[:2])

    def test_multi_piece_word_masks_each_piece_in_turn(self):
        slot = self._slot("The catwalk sat.", 1)
        rows = slot.masked_rows("catwalk")
        self.assertGreater(len(rows), 1)
        natural = _natural_masked_rows(self.tok, "The catwalk sat.", slot.start, slot.end, "catwalk")
        self.assertEqual(rows, natural)
        for seq, pos, _pid in rows:
            toks = self._tokens(seq)
            self.assertEqual(toks.count("<mask>"), 1)
            self.assertEqual(toks[pos], "<mask>")
            self.assertNotIn("Ġ", toks)
            # the first slot piece carries the space; no separate Ġ token
            self.assertEqual(toks[1], "The")
            self.assertTrue(toks[2].startswith("Ġ") or toks[2] == "<mask>")

    def test_capitalized_surface_no_duplicate_space(self):
        slot, rows = self.assert_natural("The Cat sat.", 1, "Cat")
        self.assertEqual(slot.observed_core, "Cat")
        self.assertEqual(match_surface("cat", "Cat"), "Cat")
        toks = self._tokens(rows[0][0])
        self.assertNotIn("Ġ", toks)
        self.assertEqual(toks[2:], ["<mask>", "Ġsat", ".", "</s>"])

    def test_attached_punctuation_stays_in_context(self):
        _slot, rows = self.assert_natural("The cat, sat.", 1, "cat")
        toks = self._tokens(rows[0][0])
        self.assertEqual(toks[2:5], ["<mask>", ",", "Ġsat"])

    def test_apostrophe_boundary_tokenizes_whole_sentence(self):
        slot, rows = self.assert_natural("he 'cat sat", 1, "s")
        self.assertTrue(slot.full_text)
        toks = self._tokens(rows[0][0])
        self.assertEqual(toks.count("<mask>"), 1)
        self.assertEqual(toks[0], "<s>")
        self.assertEqual(toks[-1], "</s>")

    def test_non_space_whitespace_stays_in_context(self):
        # a tab / newline is its own token: it must not be masked as a slot
        # piece of the word that follows it.
        for sentence in ("The\ncat sat.", "The\tcat sat.", "\tcat sat."):
            idx = 1 if sentence[0] != "\t" else 0
            slot, rows = self.assert_natural(sentence, idx, "cat")
            self.assertEqual(slot.lead_ws, "")
            self.assertEqual(len(rows), 1)
            toks = self._tokens(rows[0][0])
            self.assertEqual(toks.count("<mask>"), 1)
            self.assertEqual(toks[rows[0][1]], "<mask>")
            self.assertNotIn("Ġ", toks)

    def test_standalone_space_token_stays_in_context(self):
        # " urn" tokenizes as ["Ġ", "urn"] in distilroberta (and as
        # ["Ġ", "u", "r", "n"] in the fixture): the standalone space token is
        # context and must never be masked as a piece of the word.
        slot, rows = self.assert_natural("The urn sat.", 1, "urn")
        self.assertEqual(slot.lead_ws, " ")
        self.assertGreaterEqual(len(rows), 1)
        for seq, pos, _pid in rows:
            toks = self._tokens(seq)
            self.assertEqual(toks.count("Ġ"), 1)
            self.assertEqual(toks[2], "Ġ")
            self.assertEqual(toks[pos], "<mask>")
            self.assertNotEqual(toks[2], toks[pos])


class FixtureTokenizerTests(SlotTokenizationContract, unittest.TestCase):
    """CI-runnable: no model and no transformers needed."""

    @classmethod
    def setUpClass(cls):
        cls.tok = TinyBpeTokenizer()

    def test_tiny_fixture_reproduces_the_artifact(self):
        # sanity: the fixture really does emit a standalone Ġ after "The "
        self.assertEqual(self._tokens(self.tok("The ", add_special_tokens=False)["input_ids"]),
                         ["The", "Ġ"])
        self.assertEqual(self._tokens(self.tok(" cat", add_special_tokens=False)["input_ids"]),
                         ["Ġcat"])

    def test_piece_ids_carry_leading_space(self):
        st = SlotTokenizer(self.tok)
        slot = st.slot("The cat sat.", 1)
        self.assertEqual(self._tokens(slot.piece_ids("cat")), ["Ġcat"])
        self.assertEqual(self._tokens(st.slot("Cat sat.", 0).piece_ids("Cat")), ["Cat"])
        self.assertEqual(self._tokens(st.slot("The Cat sat.", 1).piece_ids("Cat")), ["ĠCat"])

    def test_row_builder_multi_piece_and_margin_negative(self):
        rb = RowBuilder(self.tok, max_pieces=8, max_len=128)
        # correction "cat" is single-piece and the typo "cats" is not: no
        # margin negative, one masked row with the correction piece masked.
        rows = rb.rows_for(("The cats sat.", 1, "cat"))
        self.assertEqual(len(rows), 1)
        seq, pos, pid, neg = rows[0]
        self.assertEqual(neg, -1)
        self.assertEqual(self._tokens([pid]), ["Ġcat"])
        self.assertEqual(self._tokens(seq), ["<s>", "The", "<mask>", "Ġsat", ".", "</s>"])
        # both single-piece: the negative is the observed typo's token id.
        rows = rb.rows_for(("The cat sat.", 1, "sat"))
        self.assertEqual(len(rows), 1)
        seq, pos, pid, neg = rows[0]
        self.assertEqual(self._tokens([pid]), ["Ġsat"])
        self.assertEqual(self._tokens([neg]), ["Ġcat"])
        self.assertEqual(self._tokens(seq), ["<s>", "The", "<mask>", "Ġsat", ".", "</s>"])
        # multi-piece correction: one row per piece, no margin negative.
        rows = rb.rows_for(("The cat sat.", 1, "cats"))
        self.assertGreater(len(rows), 1)
        for seq, pos, _pid, neg in rows:
            toks = self._tokens(seq)
            self.assertNotIn("Ġ", toks)
            self.assertEqual(toks[pos], "<mask>")
            self.assertEqual(neg, -1)
        # capitalization matched to the observed surface
        rows = rb.rows_for(("The Cat sat.", 1, "cat"))
        self.assertEqual(self._tokens(rows[0][0]), ["<s>", "The", "<mask>", "Ġsat", ".", "</s>"])
        self.assertGreaterEqual(rows[0][3], 0)

    def test_row_builder_skips_overlong_rows(self):
        rb = RowBuilder(self.tok, max_len=4)
        self.assertEqual(rb.rows_for(("The cat sat.", 1, "cat")), [])

    def test_row_builder_with_standalone_space_typo(self):
        rb = RowBuilder(self.tok, max_pieces=8, max_len=128)
        rows = rb.rows_for(("The urn sat.", 1, "cat"))
        self.assertEqual(len(rows), 1)
        seq, pos, pid, neg = rows[0]
        self.assertEqual(neg, -1)  # typo "urn" is multi-piece in the fixture
        self.assertEqual((seq, pos, pid),
                         _natural_masked_rows(self.tok, "The urn sat.", 4, 7, "cat")[0])
        self.assertNotIn("Ġ", self._tokens(seq))


class DistilRobertaTokenizerTests(SlotTokenizationContract, unittest.TestCase):
    """Same assertions against the production tokenizer when available."""

    @classmethod
    def setUpClass(cls):
        if AutoTokenizer is None:
            raise unittest.SkipTest("transformers not installed")
        try:
            cls.tok = AutoTokenizer.from_pretrained("distilroberta-base", use_fast=True)
        except Exception as exc:  # pragma: no cover - offline without cache
            raise unittest.SkipTest(f"distilroberta-base tokenizer unavailable: {exc}")

    def test_piece_ids_carry_leading_space(self):
        st = SlotTokenizer(self.tok)
        self.assertEqual(self._tokens(st.slot("The cat sat.", 1).piece_ids("cat")), ["Ġcat"])
        self.assertEqual(self._tokens(st.slot("Cat sat.", 0).piece_ids("Cat")), ["Cat"])
        self.assertEqual(self._tokens(st.slot("The Cat sat.", 1).piece_ids("Cat")), ["ĠCat"])

    def test_multi_piece_word_splits_into_multiple_pieces(self):
        # a distilroberta word that is genuinely multi-piece at the slot
        st = SlotTokenizer(self.tok)
        pcs = st.slot("The categorization sat.", 1).piece_ids("categorization")
        self.assertGreater(len(pcs), 1)
        slot = st.slot("The categorization sat.", 1)
        rows = slot.masked_rows("categorization")
        self.assertEqual(len(rows), len(pcs))
        natural = _natural_masked_rows(self.tok, "The categorization sat.",
                                       slot.start, slot.end, "categorization")
        self.assertEqual(rows, natural)
        for seq, pos, _pid in rows:
            toks = self._tokens(seq)
            self.assertEqual(toks[pos], "<mask>")
            self.assertNotIn("Ġ", toks)

    def test_non_ascii_boundary_tokenizes_whole_sentence(self):
        slot, rows = self.assert_natural("naïve cat", 0, "naive")
        self.assertTrue(slot.full_text)
        for seq, pos, _pid in rows:
            self.assertEqual(self._tokens(seq)[pos], "<mask>")


if __name__ == "__main__":
    unittest.main()
