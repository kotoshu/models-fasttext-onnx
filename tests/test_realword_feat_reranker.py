#!/usr/bin/env python3
"""Unit tests for the contextual feature reranker (#511).

Covers the pure-numpy feature map, the linear scorer + ASCII-alpha mask, the
harness operating-point evaluation on a synthetic dump, and (when sklearn /
scipy are installed) the pointwise and listwise fits. No torch, no model
downloads.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import realword_feat_reranker as fr  # noqa: E402
from realword_pll_dump import pick_indices  # noqa: E402

VOCAB = {"data": 0, "dat": 1, "date": 2, "the": 3, "he": 4, "she": 5,
         "then": 6, "than": 7, "cat": 8, "cot": 9, "cut": 10}
CONF = {
    "data": {"dat": ["dl1"], "date": ["dl1"]},
    "dat": {"data": ["dl1"]},
    "date": {"data": ["dl1"], "dat": ["dl1"]},
    "the": {"he": ["dl1"], "she": ["dl1"]},
    "he": {"the": ["dl1"], "she": ["dl2"]},
    "she": {"the": ["dl1"], "he": ["dl2"]},
    "then": {"than": ["dl1"]},
    "than": {"then": ["dl1"]},
    "cat": {"cot": ["dl1"], "cut": ["dl1"]},
    "cot": {"cat": ["dl1"], "cut": ["dl1"]},
    "cut": {"cat": ["dl1"], "cot": ["dl1"]},
}
OBS = "data"
CANDS = ["dat", "date"]


class FeatureMapTest(unittest.TestCase):
    def test_shape_and_values(self):
        f = fr.candidate_features(OBS, CANDS, CONF[OBS], VOCAB,
                                  "The data shows.", 1,
                                  np.array([2.5, -1.0]), -7.0)
        self.assertEqual(f.shape, (2, fr.N_FEATURES))
        i = fr.FEATURE_INDEX
        self.assertAlmostEqual(f[0, i["pll_margin"]], 2.5)
        self.assertAlmostEqual(f[1, i["pll_margin"]], -1.0)
        self.assertAlmostEqual(f[0, i["obs_pll"]], -7.0)
        self.assertEqual(f[0, i["dl1"]], 1.0)
        self.assertEqual(f[0, i["edit_dist"]], 1.0)  # data -> dat
        self.assertEqual(f[0, i["lcp_ratio"]], 3.0 / 4.0)
        self.assertAlmostEqual(float(f[0, i["log_rank_ratio"]]),
                               float(np.log((0 + 1.0) / (1 + 1.0))), places=5)
        self.assertEqual(f[0, i["pos_rel"]], 1.0 / 2.0)
        self.assertEqual(f[0, i["ascii_alpha"]], 1.0)

    def test_unscoreable_margin_is_masked_by_score_rows(self):
        f = fr.candidate_features(OBS, CANDS, CONF[OBS], VOCAB, "The data.", 1,
                                  np.array([-np.inf, 1.0]), float("nan"))
        w = np.zeros(fr.N_FEATURES)
        w[fr.FEATURE_INDEX["pll_margin"]] = 1.0
        s = fr.score_rows(f, w, ascii_filter=False)
        self.assertEqual(s[0], 0.0)   # finite placeholder in the feature row
        self.assertEqual(s[1], 1.0)

    def test_ascii_filter_masks_non_ascii_candidate(self):
        cands = ["dat", "中文"]
        f = fr.candidate_features(OBS, cands, {c: ["dl1"] for c in cands},
                                  VOCAB, "The data.", 1,
                                  np.array([1.0, 9.0]), -5.0)
        w = np.zeros(fr.N_FEATURES)
        w[fr.FEATURE_INDEX["pll_margin"]] = 1.0
        s = fr.score_rows(f, w, ascii_filter=True)
        self.assertEqual(s[0], 1.0)
        self.assertEqual(s[1], -np.inf)


class EvalRowsTest(unittest.TestCase):
    def _rows(self):
        w = np.zeros(fr.N_FEATURES)
        # error: observed 'data', candidates ['dat', 'date'], true = date (idx 1)
        e = fr.candidate_features(OBS, CANDS, CONF[OBS], VOCAB,
                                  "The data shows.", 1, np.array([1.0, 5.0]), -5.0)
        # clean: observed 'data', same slate, max margin 4.0
        c = fr.candidate_features(OBS, CANDS, CONF[OBS], VOCAB,
                                  "The data shows.", 1, np.array([1.0, 4.0]), -5.0)
        return [{"kind": 0, "observed": OBS, "feats": e, "true_pos": 1,
                 "k_full": 2},
                {"kind": 1, "observed": OBS, "feats": c, "true_pos": -1,
                 "k_full": 2}]

    def test_operating_points_true_margin_and_clean_max(self):
        rows = self._rows()
        res = fr.eval_rows(rows, {"weights": {"pll_margin": 1.0}}, False)
        self.assertEqual(res["n_error"], 1)
        self.assertEqual(res["n_clean"], 1)
        self.assertEqual(res["top1"], 1.0)
        op = next(o for o in res["operating_points"] if o["fp_anchor"] == 0.01)
        # tau = clean max 4.0; true margin 5.0 > 4.0 -> recalled; FP strict > -> 0
        self.assertEqual(op["true_top"], 1.0)
        self.assertEqual(op["fp_rate"], 0.0)

    def test_ascii_filter_reduces_clean_max(self):
        rows = self._rows()
        rows[1]["feats"] = fr.candidate_features(OBS, CANDS, CONF[OBS], VOCAB,
                                                 "The data shows.", 1,
                                                 np.array([1.0, 5.0]), -5.0)
        # mask candidate 1 -> clean max becomes 1.0 < true margin 5.0
        rows[1]["feats"][1, fr.FEATURE_INDEX["ascii_alpha"]] = 0.0
        res = fr.eval_rows(rows, {"weights": {"pll_margin": 1.0}}, True)
        op = next(o for o in res["operating_points"] if o["fp_anchor"] == 0.01)
        self.assertEqual(op["true_top"], 1.0)


class FitSmokeTest(unittest.TestCase):
    def _dump(self, tmp):
        # tiny dump with two instances: one error, one clean; kept = full slate
        z = {
            "kind": np.array([0, 1], dtype=np.int8),
            "split": np.array(["train", "train"]),
            "ids": np.array(["e1", "c1"], dtype=object),
            "key": np.array(["data", "the"], dtype=object),
            "true_pos": np.array([1, -1], dtype=np.int32),
            "offsets": np.array([0, 2, 4], dtype=np.int64),
            "margins": np.array([1.0, 5.0, 0.5, -2.0], dtype=np.float32),
            "obs_pll": np.array([-5.0, -4.0], dtype=np.float32),
            "keep": np.array([0, 1, 0, 1], dtype=np.int16),
            "slate_size": np.array([2, 2], dtype=np.int32),
        }
        dump = Path(tmp) / "d.npz"
        np.savez(dump, **z)
        insts = Path(tmp) / "i.jsonl"
        with open(insts, "w") as fh:
            fh.write(json.dumps({
                "id": "e1", "kind": "error", "split": "train",
                "sentence": "The data shows.", "idx": 1, "typo": "data",
                "correction": "date", "candidates": CANDS}) + "\n")
            fh.write(json.dumps({
                "id": "c1", "kind": "clean", "split": "train",
                "sentence": "The the.", "idx": 0, "typo": "the",
                "correction": None, "candidates": ["he", "she"]}) + "\n")
        return dump, insts

    def test_dump_rows_and_pointwise(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump, insts = self._dump(tmp)
            rows = fr.dump_rows(str(dump), str(insts), CONF, VOCAB, split="train")
            self.assertEqual(len(rows), 2)
            try:
                from sklearn.linear_model import LogisticRegression  # noqa: F401
            except Exception:
                self.skipTest("scikit-learn not installed")
            w = fr.fit_pointwise(rows, ["pll_margin", "dl1"], False)
            self.assertEqual(set(w), {"pll_margin", "dl1"})
            res = fr.eval_rows(rows, {"weights": w}, False)
            self.assertEqual(res["n_error"], 1)

    def test_dump_rows_and_listwise(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump, insts = self._dump(tmp)
            rows = fr.dump_rows(str(dump), str(insts), CONF, VOCAB, split="train")
            self.assertEqual(len(rows), 2)
            try:
                import scipy  # noqa: F401
            except Exception:
                self.skipTest("scipy not installed")
            wl = fr.fit_listwise(rows, ["pll_margin", "dl1"], False)
            self.assertEqual(set(wl), {"pll_margin", "dl1"})
            res = fr.eval_rows(rows, {"weights": wl}, False)
            self.assertEqual(res["n_error"], 1)


class PickIndicesTest(unittest.TestCase):
    def test_keeps_true_first_and_respects_cap(self):
        import random
        inst = {"kind": "error", "correction": "b",
                "candidates": ["a", "b", "c", "d", "e"]}
        keep = pick_indices(inst, 3, random.Random(0))
        self.assertEqual(keep[0], 1)
        self.assertEqual(len(keep), 3)
        self.assertEqual(len(set(keep)), 3)

    def test_clean_cap(self):
        import random
        inst = {"kind": "clean", "correction": None,
                "candidates": ["a", "b", "c", "d", "e"]}
        keep = pick_indices(inst, 3, random.Random(0))
        self.assertEqual(len(keep), 3)


if __name__ == "__main__":
    unittest.main()
