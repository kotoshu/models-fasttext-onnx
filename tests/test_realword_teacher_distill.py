#!/usr/bin/env python3
"""Unit tests for the teacher distillation data generator (#478).

Covers the pure-instance helpers (no API calls, no torch): synthetic error
substitution (the marked token must be the typo, not the clean word), token
eligibility, deterministic train/dev split, and a tiny offline corpus run of
the synthetic/clean samplers.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from realword_teacher_distill import (  # noqa: E402
    eligible_tokens, error_sentence, item_id, sample_clean, sample_errors,
    split_instances)

VOCAB = {"data": 0, "dat": 1, "date": 2, "the": 3, "he": 4, "she": 5,
         "shows": 6, "show": 7, "cat": 8, "cot": 9, "cut": 10}
CONF = {
    "data": {"dat": ["dl1"], "date": ["dl1"]},
    "dat": {"data": ["dl1"]},
    "date": {"data": ["dl1"], "dat": ["dl1"]},
    "the": {"he": ["dl1"], "she": ["dl1"]},
    "he": {"the": ["dl1"], "she": ["dl2"]},
    "she": {"the": ["dl1"], "he": ["dl2"]},
    "shows": {"show": ["dl1"]},
    "show": {"shows": ["dl1"]},
    "cat": {"cot": ["dl1"], "cut": ["dl1"]},
    "cot": {"cat": ["dl1"], "cut": ["dl1"]},
    "cut": {"cat": ["dl1"], "cot": ["dl1"]},
}


class ErrorSentenceTest(unittest.TestCase):
    def test_substitutes_core_case_matched(self):
        self.assertEqual(error_sentence("The data shows.", 1, "dat"),
                         "The dat shows.")
        self.assertEqual(error_sentence("Data matters", 0, "dat"),
                         "Dat matters")
        self.assertEqual(error_sentence("DATA matters", 0, "dat"),
                         "DAT matters")

    def test_keeps_punctuation(self):
        self.assertEqual(error_sentence("A (data) value", 1, "dat"),
                         "A (dat) value")
        self.assertEqual(error_sentence("data, and", 0, "dat"),
                         "dat, and")

    def test_rejects_unclean_result(self):
        # The typo would be glued to letters -> not a clean token.
        self.assertIsNone(error_sentence("data-entry", 0, "datx"))


class EligibleTokensTest(unittest.TestCase):
    def test_filters_to_whole_clean_tokens(self):
        got = eligible_tokens("The data shows (cat).", CONF, set(VOCAB))
        words = [w for _, w in got]
        self.assertIn("the", words)
        self.assertIn("data", words)
        self.assertIn("cat", words)
        # "shows" has a slate; "(" split off so the punctuation token is not
        # eligible on its own
        self.assertEqual([idx for idx, w in got],
                         [0, 1, 2, 3])

    def test_requires_candidates(self):
        conf = {"data": {}}
        self.assertEqual(eligible_tokens("data", conf, {"data"}), [])


class SamplerTest(unittest.TestCase):
    LINES = [
        "The data shows a cat today.",
        "He shows the data to her.",
        "She cut the cot in half.",
        "The cat shows data again.",
        "A data cut the cot badly.",
    ]

    def _write(self):
        fh = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        fh.write("\n".join(self.LINES) + "\n")
        fh.close()
        return fh.name

    def test_synthetic_errors_replace_word_with_typo(self):
        path = self._write()
        insts = sample_errors(path, CONF, VOCAB, 4, 0, seed=1, dl1_frac=0.83,
                              typo_rank_sigma=0.6, corpus_rank_gamma=0.25)
        self.assertEqual(len(insts), 4)
        for it in insts:
            toks = it["sentence"].split()
            self.assertEqual(toks[it["idx"]].strip(".,()").lower(), it["typo"])
            self.assertNotEqual(it["typo"], it["correction"])
            self.assertIn(it["correction"], it["candidates"])
            self.assertNotIn(it["typo"], it["candidates"])

    def test_clean_tokens_are_in_vocab_with_slate(self):
        path = self._write()
        insts = sample_clean(path, CONF, VOCAB, 4, 0, seed=1)
        self.assertEqual(len(insts), 4)
        for it in insts:
            self.assertIsNone(it["correction"])
            self.assertTrue(it["candidates"])
            self.assertNotIn(it["typo"], it["candidates"])

    def test_deterministic(self):
        path = self._write()
        a = sample_errors(path, CONF, VOCAB, 3, 0, seed=5, dl1_frac=0.83,
                          typo_rank_sigma=0.6, corpus_rank_gamma=0.25)
        b = sample_errors(path, CONF, VOCAB, 3, 0, seed=5, dl1_frac=0.83,
                          typo_rank_sigma=0.6, corpus_rank_gamma=0.25)
        self.assertEqual(a, b)


class SplitTest(unittest.TestCase):
    def test_split_sizes_and_ids(self):
        insts = [{"kind": "error", "typo": f"t{i}", "correction": "c",
                  "sentence": f"s{i}", "idx": 0, "candidates": []}
                 for i in range(10)]
        out = split_instances(insts, 3, seed=2)
        self.assertEqual(sum(i["split"] == "dev" for i in out), 3)
        self.assertEqual(sum(i["split"] == "train" for i in out), 7)
        ids = {item_id(i) for i in out}
        self.assertEqual(len(ids), 10)


if __name__ == "__main__":
    unittest.main()
