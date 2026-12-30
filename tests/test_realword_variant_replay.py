#!/usr/bin/env python3
"""Tests for the confusion-table variant replay and the two-stage gate
(issue #480): source subsets, structural gates, source priors, two-stage
retrieval and listwise normalisation on a synthetic slate, plus the
equivalence of the harness gate with the replay's two-stage rule.

Unittest convention (matches tests/test_confusion_tables.py): pure
python + numpy, no fixture files, no model.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from build_confusion_tables import damerau as builder_damerau  # noqa: E402
from eval_realword_detection import (  # noqa: E402
    row_candidates,
    source_prior_term,
    stage2_filter,
)
from realword_variant_replay import (  # noqa: E402
    SRC_BIT,
    Row,
    Slate,
    Variant,
    codes_to_bits,
    damerau,
    dl_dist,
    string_features,
)

VOCAB = {"teh": 0, "ten": 1, "then": 2, "hen": 3, "thin": 4, "than": 5, "the": 6}
CODES = {
    "teh": ["dl1", "kbd"],
    "ten": ["dl1"],
    "then": ["dl2"],
    "than": ["dl2", "phonetic"],
    "hen": ["dl3"],
    "thin": ["ortho"],
}
CANDS = ["teh", "ten", "then", "than", "hen", "thin"]


def make_row(margins, blend=(0.0, 0.0)):
    bits = np.array([codes_to_bits(CODES[c]) for c in CANDS], dtype=np.int64)
    slate = Slate("the", CANDS, bits, VOCAB["the"], VOCAB)
    return Row(slate, np.array(margins, dtype=np.float64), blend)


MARGINS = [12.0, 1.0, 14.0, 3.0, 13.5, 15.0]


class SourceSubset(unittest.TestCase):
    def test_no_sources_admits_everything(self):
        v = Variant({"name": "all"}, {})
        admitted, score = v.evaluate(make_row(MARGINS))
        self.assertTrue(admitted.all())
        np.testing.assert_allclose(score, MARGINS)

    def test_subset_keeps_only_those_codes(self):
        v = Variant({"name": "v2", "sources": ["dl1", "dl2"]}, {})
        admitted, _ = v.evaluate(make_row(MARGINS))
        self.assertEqual([c for c, a in zip(CANDS, admitted) if a],
                         ["teh", "ten", "then", "than"])

    def test_unknown_code_is_ignored(self):
        self.assertEqual(codes_to_bits(["dl1", "nope"]), SRC_BIT["dl1"])


class StructuralGates(unittest.TestCase):
    def test_string_features(self):
        self.assertEqual(string_features("bonding", "pointing"), (0, 3, 2))
        self.assertEqual(string_features("unclear", "unleash"), (2, 0, 3))
        self.assertEqual(string_features("an", "a"), (1, 0, 0))

    def test_gate_restricts_only_that_source(self):
        # hen (dl3) shares neither prefix nor suffix with "the" -> dropped;
        # thin (ortho) is ungated and stays
        v = Variant({"name": "g", "gates": {"dl3": {"lcp_or_lcs_min": 1}}}, {})
        admitted, _ = v.evaluate(make_row(MARGINS))
        self.assertEqual([c for c, a in zip(CANDS, admitted) if not a], ["hen"])

    def test_candidate_passing_through_another_code_survives_the_gate(self):
        v = Variant({"name": "g", "gates": {"phonetic": {"min_len": 9}}}, {})
        admitted, _ = v.evaluate(make_row(MARGINS))
        # "than" carries dl2 as well, so the phonetic gate cannot drop it
        self.assertTrue(admitted[3])

    def test_len_ratio_and_prefix_gates(self):
        row = make_row(MARGINS)
        v = Variant({"name": "g", "gates": {"ortho": {"min_len_ratio": 0.7}}}, {})
        admitted, _ = v.evaluate(row)
        self.assertTrue(admitted[5])   # thin / the: 3 / 4 = 0.75
        v0 = Variant({"name": "g", "gates": {"ortho": {"min_len_ratio": 0.9}}}, {})
        admitted, _ = v0.evaluate(row)
        self.assertFalse(admitted[5])
        v2 = Variant({"name": "g", "gates": {"ortho": {"lcp_min": 2}}}, {})
        admitted, _ = v2.evaluate(row)
        self.assertTrue(admitted[5])   # "th" shared
        v3 = Variant({"name": "g", "gates": {"ortho": {"lcp_min": 3}}}, {})
        admitted, _ = v3.evaluate(row)
        self.assertFalse(admitted[5])  # "the" vs "thi"

    def test_dl_distance_matches_the_builder(self):
        for a, b in [("then", "than"), ("their", "there"), ("cat", "dog"),
                     ("abcd", "badc"), ("bonding", "pointing"), ("ab", "ba")]:
            with self.subTest(a=a, b=b):
                d = builder_damerau(a, b)
                self.assertEqual(dl_dist(a, b, d), d)
                self.assertEqual(dl_dist(a, b, d + 2), d)
                if d:
                    self.assertEqual(dl_dist(a, b, d - 1), d)  # cut off above d - 1
        self.assertEqual(damerau("cat", "dog", 1), 2)          # cutoff + 1
        self.assertEqual(damerau("cat", "dogging", 3), 4)      # length bound


class SourceFilter(unittest.TestCase):
    def test_row_candidates_source_filter_matches_the_replay_variant(self):
        table = {"the": CODES}
        row = make_row(MARGINS)
        for allowed in ({"dl1"}, {"dl1", "dl2"}, {"dl3", "ortho"}, {"kbd"}):
            with self.subTest(allowed=sorted(allowed)):
                v = Variant({"name": "s", "sources": sorted(allowed)}, {})
                admitted, _ = v.evaluate(row)
                expected = [c for c, a in zip(CANDS, admitted) if a]
                got = row_candidates(table, "the", VOCAB, frozenset(allowed))
                self.assertEqual(got, expected)

    def test_row_candidates_without_filter_keeps_vocab_order(self):
        table = {"the": CODES, "of": {"the": ["dl1"]}}
        got = row_candidates(table, "the", VOCAB)
        self.assertEqual(got, CANDS)


class SourcePrior(unittest.TestCase):
    def test_prior_is_summed_over_codes(self):
        v = Variant({"name": "p", "prior": {"dl2": -1.0, "phonetic": -0.5}}, {})
        _, score = v.evaluate(make_row(MARGINS))
        # then: dl2 only -> -1; than: dl2 + phonetic -> -1.5; others unchanged
        np.testing.assert_allclose(score, [12.0, 1.0, 13.0, 1.5, 13.5, 15.0])

    def test_harness_source_prior_matches_the_replay_prior(self):
        prior = {"dl2": -1.0, "phonetic": -0.5, "dl1": 2.0}
        v = Variant({"name": "p", "prior": prior}, {})
        _, score = v.evaluate(make_row(MARGINS))
        np.testing.assert_allclose(
            score, np.array(MARGINS) + source_prior_term(CODES, CANDS, prior))


class TwoStage(unittest.TestCase):
    def test_rel_max_admits_extras_beating_the_base_best(self):
        v = Variant({"name": "t", "two_stage": {
            "base_sources": ["dl1", "dl2"], "mode": "rel_max", "threshold": 0.0}}, {})
        admitted, _ = v.evaluate(make_row(MARGINS))
        # base best = then 14.0; hen 13.5 fails, thin 15.0 passes
        self.assertEqual([c for c, a in zip(CANDS, admitted) if a],
                         ["teh", "ten", "then", "than", "thin"])

    def test_rel_max_threshold(self):
        v = Variant({"name": "t", "two_stage": {
            "base_sources": ["dl1", "dl2"], "mode": "rel_max", "threshold": 2.0}}, {})
        admitted, _ = v.evaluate(make_row(MARGINS))
        self.assertEqual([c for c, a in zip(CANDS, admitted) if a],
                         ["teh", "ten", "then", "than"])

    def test_abs_gate(self):
        v = Variant({"name": "t", "two_stage": {
            "base_sources": ["dl1", "dl2"], "mode": "abs", "threshold": 14.0}}, {})
        admitted, _ = v.evaluate(make_row(MARGINS))
        self.assertEqual([c for c, a in zip(CANDS, admitted) if not a], ["hen"])

    def test_empty_base_admits_all_extras_by_default(self):
        v = Variant({"name": "t", "two_stage": {
            "base_sources": ["abbrev"], "mode": "rel_max", "threshold": 5.0}}, {})
        admitted, _ = v.evaluate(make_row(MARGINS))
        self.assertTrue(admitted.all())

    def test_matches_the_harness_gate(self):
        """The replay rule and eval_realword_detection.stage2_filter must
        admit the same slate for every base/threshold combination."""
        row = make_row(MARGINS)
        for base in (["dl1", "dl2"], ["dl1"], ["kbd"]):
            for mode, thr, fb in (("rel_max", 0.0, None), ("rel_max", 1.5, 13.0),
                                  ("abs", 14.0, None)):
                with self.subTest(base=base, mode=mode, thr=thr):
                    v = Variant({"name": "t", "two_stage": {
                        "base_sources": base, "mode": mode, "threshold": thr,
                        **({"fallback_abs": fb} if fb is not None else {})}}, {})
                    admitted, score = v.evaluate(row)
                    gated, gated_marg, keep = stage2_filter(
                        CANDS, row.margins, CODES, frozenset(base), mode, thr, fb)
                    self.assertEqual(list(admitted), list(keep))
                    np.testing.assert_allclose(score[admitted], gated_marg)


class Listwise(unittest.TestCase):
    def test_logsoftmax_pll_subtracts_the_slate_logsumexp(self):
        v = Variant({"name": "l", "listwise": {"mode": "logsoftmax_pll"}}, {})
        _, score = v.evaluate(make_row(MARGINS))
        m = max(MARGINS)
        lse = m + math.log(sum(math.exp(x - m) for x in MARGINS))
        np.testing.assert_allclose(score, np.array(MARGINS) - lse)

    def test_dump_blend_is_removed_before_reblending(self):
        # margins dumped WITH blend 0.25/8 on "the" (rank 5) -> raw PLL differs
        logterm = np.log((VOCAB["the"] + 1.0) / (np.arange(6) + 1.0))
        dumped = np.array(MARGINS) + 0.25 * logterm + 8.0 * np.array(
            [1.0 if "dl1" in CODES[c] else 0.0 for c in CANDS])
        row = make_row(dumped, blend=(0.25, 8.0))
        v = Variant({"name": "b"}, {"log": 0.25, "dl1": 8.0})
        _, score = v.evaluate(row)
        np.testing.assert_allclose(score, dumped)


if __name__ == "__main__":
    unittest.main()
