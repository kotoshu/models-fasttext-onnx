#!/usr/bin/env python3
"""Unit tests for the strict GitHub-domain corpus builder (#511)."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from realword_github_domain_corpus import build  # noqa: E402


def _edit(src_text, tgt_text):
    return {"src": {"lang": "eng", "text": src_text},
            "tgt": {"lang": "eng", "text": tgt_text}}


class CorpusBuildTest(unittest.TestCase):
    def test_excludes_eval_sentences_and_shuffles(self):
        edits = [
            _edit("The cat sat on the mat.", "The cat sat on the mat."),
            _edit("I want to each rice.", "I want to eat rice."),          # eval context
            _edit("a b c d e", "a b c d e"),                               # eval clean sentence
            _edit("Teh quick fox jumps over it.", "The quick fox jumps over it."),
            _edit("x", "too short"),                                       # < 4 tokens
        ]
        with tempfile.TemporaryDirectory() as tmp:
            gz = Path(tmp) / "c.jsonl.gz"
            with gzip.open(gz, "wt", encoding="utf-8") as fh:
                for i, e in enumerate(edits):
                    fh.write(json.dumps({"id": str(i), "edits": [e]}) + "\n")
            ev = Path(tmp) / "en.json"
            ev.write_text(json.dumps({"pairs": [{
                "typo": "each", "correction": "eat",
                "contexts": [{"sentence": "I want to each rice.", "idx": 3}]}]}))
            clean = Path(tmp) / "en.clean.jsonl"
            clean.write_text("a b c d e\n")
            lines, stats = build(gz, ev, clean, shuffle_seed=7, verify_sha=False)
            self.assertEqual(sorted(lines), sorted([
                "The cat sat on the mat.", "The quick fox jumps over it."]))
            self.assertEqual(stats["overlap_ctx_exact"], 1)
            self.assertEqual(stats["overlap_clean_exact"], 1)
            self.assertEqual(stats["bad_len"], 1)

    def test_normalized_duplicate_dropped(self):
        edits = [_edit("The  cat sat on the mat.", "The  cat sat on the mat.")]
        with tempfile.TemporaryDirectory() as tmp:
            gz = Path(tmp) / "c.jsonl.gz"
            with gzip.open(gz, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": "0", "edits": edits}) + "\n")
            ev = Path(tmp) / "en.json"
            ev.write_text(json.dumps({"pairs": []}))
            clean = Path(tmp) / "en.clean.jsonl"
            clean.write_text("the cat sat on the mat.\n")
            lines, stats = build(gz, ev, clean, shuffle_seed=7, verify_sha=False)
            self.assertEqual(lines, [])
            self.assertEqual(stats["dropped_normalized"], 1)


if __name__ == "__main__":
    unittest.main()
