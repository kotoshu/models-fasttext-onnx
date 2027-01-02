#!/usr/bin/env python3
"""Unit tests for the round-3 ensemble selection helpers (#511 round 3).

Pure grid and metric logic over a small synthetic packed dump (no torch, no
real dumps): weight-grid enumeration, strict FP<=1% threshold, and the
unweighted / class-weighted dev criteria.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from realword_ensemble_select import (  # noqa: E402
    dev_scores, frozen_scores, margins, parse_grid, parse_named, weight_grid)


def _pack():
    """Three error rows (two covered: one dl1, one non-dl1; one uncovered)
    and two clean rows. Candidate margins total 8."""
    return {
        "starts": np.array([0, 2, 4, 6, 7], dtype=np.int64),
        "kind": np.array([0, 0, 0, 1, 1], dtype=np.int8),
        "tpflat": np.array([1, 2, -1, -1, -1], dtype=np.int64),
        "lr": np.zeros(8),
        # row 0 candidates [c0 non-dl1, c1 dl1]; rows 1-2 and clean rows have no dl1
        "dl1": np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        # row 0: true candidate margin 0.9; row 1: true candidate margin 0.9;
        # clean maxima 2.0 and 0.5
        "m0": np.array([0.1, 0.9, 0.9, 0.2, 0.5, 0.6, 2.0, 0.5]),
        "names": ["a"],
    }


class SelectTest(unittest.TestCase):
    def test_weight_grid_sums_to_one(self):
        for step, k in ((0.5, 2), (0.25, 3), (0.1, 4)):
            grid = weight_grid(k, step)
            self.assertTrue(all(abs(sum(w) - 1.0) < 1e-9 for w in grid))
            self.assertTrue(all(len(w) == k for w in grid))
            self.assertEqual(len(set(grid)), len(grid))
        self.assertEqual(len(weight_grid(2, 0.5)), 3)
        self.assertEqual(len(weight_grid(3, 0.1)), 66)

    def test_parse_helpers(self):
        self.assertEqual(parse_named("a=x.npz, b=y.npz"), [("a", "x.npz"), ("b", "y.npz")])
        self.assertEqual(parse_grid("0,0.5,2"), [0.0, 0.5, 2.0])

    def test_margins_weight_and_blend(self):
        P = _pack()
        m = margins(P, (0.5,), 0.0, 2.0)
        np.testing.assert_allclose(m, 0.5 * P["m0"] + 2.0 * P["dl1"])

    def test_dev_scores_threshold_and_weighting(self):
        P = _pack()
        # clean maxima 2.0 and 0.5 -> 99th percentile 1.985; true margins 0.9
        tt, wtt = dev_scores(P, (1.0,), 0.0, 0.0, target=0.25)
        self.assertEqual(tt, 0.0)
        self.assertEqual(wtt, 0.0)
        # dl1 bonus 3.0 lifts only the dl1 true candidate (row 0) above 1.985
        tt, wtt = dev_scores(P, (1.0,), 0.0, 3.0, target=0.25)
        self.assertAlmostEqual(tt, 0.5)
        # class weighting: p(dl1) = 0.5, target 0.25 -> w_dl1 = 1/3 -> 0.25
        self.assertAlmostEqual(wtt, 0.25)

    def test_frozen_strict_fp_budget_and_top1(self):
        P = _pack()
        fz = frozen_scores(P, (1.0,), 0.0, 0.0)
        self.assertEqual(fz["n_err"], 3)
        self.assertEqual(fz["n_cov"], 2)
        self.assertEqual(fz["n_clean"], 2)
        # k = floor(0.01 * 2) = 0 -> tau_strict = largest clean margin -> no clean row flagged
        self.assertEqual(fz["fp_strict"], 0.0)
        self.assertEqual(fz["tt_strict"], 0.0)
        # both covered rows pick their true candidate as argmax
        self.assertEqual(fz["top1"], 1.0)


if __name__ == "__main__":
    unittest.main()
