#!/usr/bin/env python3
"""Unit tests for the hard-negative slate sampler (#511 round 2).

`build_group(..., hard_frac>0)` fills part of the sampled training slate
from the top channel-prior candidates (frequent words + dl1 table
neighbours), the population where clean-token false positives live, instead
of a uniform random draw. Pure selection logic: no torch or model downloads
(stub modules satisfy the training script's top-level imports).
"""

from __future__ import annotations

import random
import sys
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))


def _load_train_module():
    """Import train_realword_distill_reranker with torch/transformers stubs
    so CI without ML packages can exercise the pure slate helpers."""
    if "torch" not in sys.modules:
        torch = types.ModuleType("torch")
        nn = types.ModuleType("torch.nn")
        nn.Module = object
        fn = types.ModuleType("torch.nn.functional")
        torch.nn = nn
        nn.functional = fn
        sys.modules["torch"] = torch
        sys.modules["torch.nn"] = nn
        sys.modules["torch.nn.functional"] = fn
    if "transformers" not in sys.modules:
        tr = types.ModuleType("transformers")
        tr.AutoModel = object
        tr.AutoTokenizer = object
        sys.modules["transformers"] = tr
    import train_realword_distill_reranker as mod
    return mod


class _FakeCtx:
    def observed_seq(self):
        return [1, 2, 3]

    def seq_for(self, word):
        return [1, 2, 3, 4]


class _FakeSlots:
    def get(self, sentence, idx):
        return _FakeCtx()


VOCAB = {"obs": 0, **{f"w{i}": i + 1 for i in range(20)}}
CONF = {
    "obs": {
        "w0": ["dl1"], "w1": ["dl1"], "w2": ["dl1"], "w3": ["dl1"],
        "w4": ["dl2"], "w5": ["dl2"], "w6": ["dl2"], "w7": ["dl2"],
        "w8": [], "w9": [], "w10": [], "w11": [], "w12": [],
    }
}
CANDS = [f"w{i}" for i in range(13)]


class HardPriorTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load_train_module()

    def test_dl1_flag_adds_weight(self):
        hp = self.mod.hard_prior
        self.assertAlmostEqual(
            hp("obs", "w0", CONF, VOCAB, w_log=0.5, w_dl1=4.0),
            0.5 * __import__("math").log((VOCAB["obs"] + 1) / (VOCAB["w0"] + 1)) + 4.0)
        self.assertAlmostEqual(hp("obs", "w8", CONF, VOCAB, w_log=0.5, w_dl1=4.0),
                               0.5 * __import__("math").log((VOCAB["obs"] + 1) / (VOCAB["w8"] + 1)))

    def test_frequent_dl1_candidates_rank_highest(self):
        hp = self.mod.hard_prior
        self.assertGreater(hp("obs", "w0", CONF, VOCAB), hp("obs", "w4", CONF, VOCAB))
        self.assertGreater(hp("obs", "w4", CONF, VOCAB), hp("obs", "w8", CONF, VOCAB))


class HardSlateTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load_train_module()
        self.ex = {"kind": "error", "sentence": "s", "idx": 0, "typo": "obs",
                   "correction": "w5", "choice": "w5", "conf": 1.0,
                   "candidates": CANDS}

    def _words(self, **kw):
        g = self.mod.build_group(self.ex, _FakeSlots(), CONF, VOCAB,
                                 rng=random.Random(7), max_slate=4, **kw)
        return g["words"]

    def test_hard_slate_keeps_correction_and_fills_hard_first(self):
        words = self._words(hard_frac=0.5, hard_pool=2)
        self.assertIn("w5", words)
        self.assertLessEqual(len(words), 4)
        # hard half is the top-2 prior pool (w0, w1: frequent dl1 neighbours)
        self.assertIn("w0", words)
        self.assertIn("w1", words)

    def test_clean_instance_has_no_chosen(self):
        ex = dict(self.ex, kind="clean", choice="OK", correction="w8")
        g = self.mod.build_group(ex, _FakeSlots(), CONF, VOCAB,
                                 rng=random.Random(7), max_slate=4,
                                 hard_frac=0.5, hard_pool=2)
        self.assertLessEqual(len(g["words"]), 4)
        self.assertIn("w0", g["words"])
        self.assertIn("w1", g["words"])

    def test_uniform_slate_unchanged_without_hard_fraction(self):
        words = self._words(hard_frac=0.0)
        self.assertIn("w5", words)
        self.assertEqual(len(words), 4)

    def test_mined_negatives_forced_into_slate(self):
        mined = ["w9", "w10", "w5", "w0"]  # w5 is the chosen correction
        g = self.mod.build_group(self.ex, _FakeSlots(), CONF, VOCAB,
                                 rng=random.Random(7), max_slate=4,
                                 mined=mined, mined_slots=2)
        self.assertIn("w5", g["words"])
        self.assertIn("w9", g["words"])
        self.assertIn("w10", g["words"])
        self.assertLessEqual(len(g["words"]), 4)


if __name__ == "__main__":
    unittest.main()
