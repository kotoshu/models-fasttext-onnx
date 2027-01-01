"""Tests for the Wikipedia real-error miner (issues #458, #514).

Covers the older-window enumerator (`list=allrevisions`, added for the
scaled strict mining run of issue #514) and its parity with the
recentchanges candidate filter.
"""
import collections
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mine_real_errors as m  # noqa: E402


class AllRevisionsTest(unittest.TestCase):
    def test_flatten_maps_pages_and_revisions(self):
        resp = {"query": {"allrevisions": [
            {"pageid": 7, "ns": 0, "title": "Dog", "revisions": [
                {"revid": 102, "parentid": 101, "minor": False,
                 "user": "Editor", "timestamp": "2026-11-09T23:59:59Z",
                 "comment": "fixed typo"},
                {"revid": 100, "parentid": 0, "minor": True,
                 "user": "New", "timestamp": "2026-11-09T23:59:58Z",
                 "comment": ""},
            ]},
        ]}}
        entries = m._flatten_allrevisions(resp)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0], {
            "title": "Dog", "pageid": 7, "revid": 102, "old_revid": 101,
            "timestamp": "2026-11-09T23:59:59Z", "comment": "fixed typo",
            "user": "Editor"})
        # a page creation has no parent; the candidate loop drops it as no_parent
        self.assertEqual(entries[1]["old_revid"], 0)
        self.assertEqual(entries[1]["comment"], "")

    def test_enumerate_paginates_with_continue(self):
        pages = [
            {"query": {"allrevisions": [{"pageid": 1, "title": "A", "revisions": [
                {"revid": 12, "parentid": 11, "user": "u", "comment": "typo",
                 "timestamp": "2026-11-01T00:00:02Z"}]}]},
             "continue": {"arvcontinue": "20261101000002|12", "continue": "-||"}},
            {"query": {"allrevisions": [{"pageid": 2, "title": "B", "revisions": [
                {"revid": 9, "parentid": 8, "user": "v", "comment": "",
                 "timestamp": "2026-11-01T00:00:01Z"}]}]}},
        ]
        calls = []

        def fake_get(params, ua=None, api=None):
            calls.append(dict(params))
            return pages[len(calls) - 1]

        original = m._api_get
        m._api_get = fake_get
        try:
            stats = collections.Counter()
            entries = m.enumerate_allrevisions(
                "https://example/api.php", "2026-11-01T00:00:00Z",
                "2026-11-02T00:00:00Z", "UA", stats)
        finally:
            m._api_get = original
        self.assertEqual(len(entries), 2)
        self.assertEqual(stats["allrevisions_requests"], 2)
        self.assertEqual(stats["revisions_seen"], 2)
        self.assertEqual(calls[0]["list"], "allrevisions")
        self.assertEqual(calls[0]["arvnamespace"], "0")
        self.assertEqual(calls[0]["arvdir"], "older")
        self.assertEqual(calls[0]["arvstart"], "2026-11-02T00:00:00Z")
        self.assertEqual(calls[0]["arvend"], "2026-11-01T00:00:00Z")
        self.assertEqual(calls[1]["arvcontinue"], "20261101000002|12")

    def test_candidate_filter_is_shared_with_recentchanges(self):
        self.assertTrue(m.comment_is_candidate("fixed typo"))
        self.assertTrue(m.comment_is_candidate("copyedit: spelling"))
        self.assertFalse(m.comment_is_candidate("Added to the lead"))
        # MOS-only summaries without a strong term stay excluded; a summary
        # carrying a strong copyedit term is a candidate even when it cites MOS
        self.assertFalse(m.comment_is_candidate("MOS:ITALICS ce"))
        self.assertTrue(m.comment_is_candidate("MOS:ITALICS typo"))


if __name__ == "__main__":
    unittest.main()
