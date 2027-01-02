#!/usr/bin/env python3
"""Unit tests for the ensemble replay helpers (#511 round 2).

Constructs tiny synthetic margin dumps (no torch) and checks the ordered
row alignment, dev-derived scale standardization, and the FP-anchored
operating points.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from realword_ensemble_replay import (  # noqa: E402
    evaluate, load_dump, merge_rows, scale_stats)

CONF = {
    "obs": {"a": ["dl1"], "b": ["dl1"], "c": ["dl2"]},
    "a": {"obs": ["dl1"]},
}
VOCAB = {"obs": 0, "a": 1, "b": 2, "c": 3}


def _write_dump(path, rows):
    """rows: list of (kind, key, true_pos, margins list)."""
    kind = np.array([r[0] for r in rows], dtype=np.int8)
    key = np.array([r[1] for r in rows], dtype=object)
    tp = np.array([r[2] for r in rows], dtype=np.int32)
    offs = np.cumsum([0] + [len(r[3]) for r in rows]).astype(np.int64)
    margins = np.concatenate([np.asarray(r[3], dtype=np.float32) for r in rows])
    np.savez(path, kind=kind, key=key, true_pos=tp, offsets=offs, margins=margins)


class EnsembleReplayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _rows(self, margin_obs_a):
        # error row: true correction "a" (tp 0); clean row: observed "obs"
        return [
            (0, "obs", 0, [margin_obs_a, 1.0, 0.0]),
            (1, "obs", -1, [margin_obs_a - 1.0, 0.5, 0.0]),
        ]

    def test_load_dump_builds_channel_features(self):
        p = self.dir / "m.npz"
        _write_dump(p, self._rows(2.0))
        rows = load_dump(p, CONF, VOCAB)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["sig"], (0, "obs", 3, 0))
        self.assertTrue(np.allclose(rows[0]["dl1"], [1.0, 1.0, 0.0]))
        self.assertTrue(np.allclose(rows[0]["lr"],
                                   np.log(np.ones(3) / np.array([2.0, 3.0, 4.0]))))

    def test_merge_rows_drops_missing_signatures(self):
        a = [{"sig": (0, "x", 2, 0)}, {"sig": (0, "y", 2, 0)}]
        b = [{"sig": (0, "y", 2, 0)}]
        aligned = merge_rows([a, b])
        self.assertEqual(len(aligned), 1)
        self.assertEqual(aligned[0][0]["sig"], (0, "y", 2, 0))

    def test_evaluate_standardized_ensemble_fp_anchor(self):
        pa, pb = self.dir / "a.npz", self.dir / "b.npz"
        _write_dump(pa, self._rows(2.0))
        _write_dump(pb, self._rows(0.5))
        ra = [r for r in load_dump(pa, CONF, VOCAB) if r]
        rb = [r for r in load_dump(pb, CONF, VOCAB) if r]
        _, sd_a = scale_stats(ra)
        _, sd_b = scale_stats(rb)
        ratios = {"m": 1.0, "o": sd_a / sd_b}
        aligned = merge_rows([ra, rb])
        res = evaluate(aligned, ["m", "o"], {"m": 0.75, "o": 0.25}, ratios,
                       0.0, 0.0)
        self.assertEqual(res["n_error"], 1)
        self.assertEqual(res["n_clean"], 1)
        op = next(o for o in res["operating_points"] if o["fp_anchor"] == 0.01)
        # the clean row's max is the error row's true margin minus 1, so
        # tau (the only clean max) is cleared by the true correction
        self.assertEqual(op["true_top"], 1.0)


if __name__ == "__main__":
    unittest.main()
