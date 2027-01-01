#!/usr/bin/env python3
"""Mine sentence-level single-edit (before, after) pairs from public edit
histories for the English real-error training corpus (issue #458, R1 data
breadth).

Sources
-------
github
    GitHub Typo Corpus v1.0.0 (Hagiwara & Mita, "GitHub Typo Corpus: A
    Large-Scale Multilingual Dataset of Misspellings and Grammatical
    Errors", LREC 2020; repository license MIT, individual texts follow
    their source repositories' terms). Gzipped jsonl of commits, each with
    per-edit (src, tgt) text spans. Kept: English edits flagged `is_typo`
    whose prose line differs in exactly one alphabetic/punctuation token.

wikipedia
    English Wikipedia revision diffs through the MediaWiki API
    (CC BY-SA 4.0; attribution and share-alike apply to derived text).
    A census of all main-namespace non-bot edits in a fixed UTC window
    (list=recentchanges, bounded by --window-start/--window-end, 30-day
    retention; --enumerator allrevisions reads the same census from
    list=allrevisions for older windows; the matching edits are recorded
    in the manifest so the candidate set can be replayed permanently from
    the revision ids), filtered to edit
    summaries in the copyedit / typo-fix vocabulary (typo, spelling,
    grammar, copyedit, punctuation, ...). Every candidate's revision and
    direct-parent wikitext are fetched in batches and line-diffed; a pair
    is kept when a changed in-place line pair has its changed span outside
    links / templates / refs / URLs and, after stripping wiki markup, the
    prose differs by one localized token edit inside a single sentence.

build
    Applies the contamination filters (CoNLL-14 official sources: exact
    match or token Jaccard >= 0.8; frozen real-word eval
    eval/realword/en.json: pair overlap + context-sentence overlap, plus
    the en.clean.jsonl FP-probe sentence overlap), dedupes, and converts
    the surviving pairs to GECToR rows with the kotoshu repo's
    scripts/gector_prep.py::extract. The existing label-density gate
    (factory/run.py::_label_density_gate: mean edits/sentence <= 5.0,
    $DELETE share <= 0.30) is executed on the built rows; the stats JSON
    records the error-class distribution.

Usage
-----
    python3 scripts/mine_real_errors.py selftest

    python3 scripts/mine_real_errors.py mine-github \
        --corpus eval/corpora/github-typo-corpus.v1.0.0.jsonl.gz \
        --out-pairs out/pairs_github.jsonl --stats out/stats_github.json

    python3 scripts/mine_real_errors.py mine-wikipedia \
        --out-pairs out/pairs_wikipedia.jsonl --stats out/stats_wikipedia.json \
        --manifest out/manifest_wikipedia.json \
        --window-start 2026-12-26T12:00:00Z --window-end 2026-12-28T00:00:00Z \
        --max-candidates 8000 --seed 458

    python3 scripts/mine_real_errors.py build \
        --pairs out/pairs_github.jsonl out/pairs_wikipedia.jsonl \
        --source-stats out/stats_github.json out/stats_wikipedia.json \
        --conll14 conll14_sources.txt \
        --realword en.realword.json --realword-clean en.clean.jsonl \
        --vocab fasttext.en.vocab.json \
        --kotoshu-scripts /path/to/kotoshu/scripts \
        --kotoshu-factory /path/to/kotoshu/factory \
        --out-gector out/mined_gector.jsonl --out-pairs out/mined_pairs.jsonl \
        --stats out/stats.json
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import html
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

# ---------------------------------------------------------------- constants

GITHUB_CORPUS_SHA256 = (
    "98219d275a49ad28fca832891876c255581b890d893b6d9c974ceb454ba2909d"
)
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_UA = (
    "kotoshu-real-error-mining/1.0 "
    "(https://github.com/kotoshu/kotoshu; research corpus build)"
)
WIKI_LICENSE = (
    "CC BY-SA 4.0 (Wikimedia Foundation terms of use; attribution and "
    "share-alike apply to derived text)"
)
GITHUB_LICENSE = (
    "MIT (kotoshu/embedding-corpus github-typo-corpus repository license); "
    "individual texts follow their source repositories' terms"
)

MIN_SENT_TOKENS = 4
MAX_SENT_TOKENS = 90
MIN_PROSE_RATIO = 0.85
CONLL_JACCARD = 0.8
EVAL_STRIP = "\"'`*_=~|.,;:!?()[]{}<>«»„“”‘’…·–—„\t"

# tokens that never appear in clean natural-language prose
CODE_CHARS_RE = re.compile(r"[{}\[\]<>|\\/*=@#$^~`_]|://|\t")
# prose-like whitespace token: starts with a letter/digit after opening
# quote/bracket, inner letters/digits/apostrophes/hyphens/dots, optional
# trailing punctuation
WORD_RE = re.compile(
    r"^[\"'(\[]*[A-Za-z0-9\u00C0-\u024F][A-Za-z0-9\u00C0-\u024F'’.\-]*"
    r"[\"')\].,;:!?%°]*$"
)
DIGIT_RE = re.compile(r"\d")

# ---------------------------------------------------------- text utilities


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_ws(s: str) -> str:
    return " ".join(s.split())


def strip_tok(tok: str) -> str:
    """Symmetric punctuation stripping, same table as the real-word eval
    extraction (fetch_corpus.py::_word_pair)."""
    return tok.strip(EVAL_STRIP)


PUNCT_ONLY_RE = re.compile(r"^[\"'().,;:!?%°\-–—…]+$")


def word_ratio(tokens) -> float:
    if not tokens:
        return 0.0
    good = sum(1 for t in tokens
               if WORD_RE.match(t) or PUNCT_ONLY_RE.match(t))
    return good / len(tokens)


def changed_tokens_ok(old_tok: str, new_tok: str) -> bool:
    """Two changed tokens are clean when both carry an alphabetic core
    (word substitution, case, punctuation) or share the same core
    (punctuation-only / case-only edits)."""
    cx, cy = strip_tok(old_tok), strip_tok(new_tok)
    if not cx or not cy:
        return False
    if len(old_tok) > 30 or len(new_tok) > 30:
        return False
    if cx.lower() == cy.lower():
        return True
    return cx.isalpha() and cy.isalpha()


def token_ok(tok: str) -> bool:
    if not tok:
        return False
    if DIGIT_RE.search(tok) or CODE_CHARS_RE.search(tok):
        return False
    return True


# ------------------------------------------------------ sentence segmentation

ABBREV = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "vs.", "etc.",
    "e.g.", "i.e.", "u.s.", "u.k.", "u.s.a.", "u.n.", "no.", "nos.", "vol.",
    "vols.", "pp.", "p.", "pg.", "inc.", "ltd.", "co.", "corp.", "mt.",
    "ave.", "blvd.", "rd.", "gen.", "col.", "capt.", "lt.", "sgt.", "rev.",
    "hon.", "fig.", "figs.", "approx.", "dept.", "est.", "min.", "max.",
    "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.", "sep.", "sept.",
    "oct.", "nov.", "dec.", "a.m.", "p.m.", "b.c.", "a.d.", "ed.", "eds.",
    "trans.", "repr.", "cf.", "al.", "ch.", "sec.", "art.", "op.", "cit.",
    "ibid.", "viz.", "ft.", "lb.", "lbs.", "oz.", "kg.", "km.", "cm.", "mm.",
    "mi.", "sq.", "cu.",
}

_SENT_END_RE = re.compile(r'[.!?]["\')\]\u201d\u2019]*$')
_TRAIL_PUNCT_RE = re.compile(r'["\')\]\u201d\u2019]+$')
_OPENERS = '"\'([\u201c\u2018'


def sentence_spans(tokens):
    """Return [(start, end), ...] token ranges. A boundary falls after a
    token ending in .!? when the next token starts a sentence and the
    token is not a known abbreviation / single-letter initial."""
    spans = []
    start = 0
    n = len(tokens)
    for i in range(n - 1):
        t = tokens[i]
        if not _SENT_END_RE.search(t):
            continue
        core = _TRAIL_PUNCT_RE.sub("", t)
        low = core.lower()
        if low in ABBREV or re.fullmatch(r"[A-Z]\.", core):
            continue
        nxt = tokens[i + 1]
        if nxt[:1].isupper() or nxt[:1].isdigit() or nxt[:1] in _OPENERS:
            spans.append((start, i + 1))
            start = i + 1
    spans.append((start, n))
    return spans


def span_for(spans, lo, hi, ntok):
    """Sentence span containing the token range [lo, hi); an empty range
    anchors to the token before the insertion point (gector_prep's
    $APPEND convention: attach to the previous token, or token 0)."""
    if hi > lo:
        for s in spans:
            if s[0] <= lo and hi <= s[1]:
                return s
        return None
    if ntok == 0:
        return None
    a = lo - 1 if lo > 0 else 0
    for s in spans:
        if s[0] <= a < s[1]:
            return s
    return None


def diff_tokens(old_toks, new_toks):
    """Single localized token edit -> (tag, i1, i2, j1, j2) or None."""
    sm = SequenceMatcher(None, old_toks, new_toks, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if len(ops) != 1:
        return None
    tag, i1, i2, j1, j2 = ops[0]
    if max(i2 - i1, j2 - j1) > 2:
        return None
    return tag, i1, i2, j1, j2


_QUOTE_MAP = str.maketrans({
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
})


def _norm_quotes(s: str) -> str:
    return s.translate(_QUOTE_MAP)


def extract_sentence_pair(old_text, new_text):
    """Apply the single-edit rule to two prose lines and return the
    containing sentence pair ((before, after), None) or (None, reason)."""
    old_toks = old_text.split()
    new_toks = new_text.split()
    if not old_toks or not new_toks:
        return None, "empty"
    if old_toks == new_toks:
        return None, "identical"
    d = diff_tokens(old_toks, new_toks)
    if d is None:
        return None, "multi_edit"
    tag, i1, i2, j1, j2 = d
    old_changed = old_toks[i1:i2]
    new_changed = new_toks[j1:j2]
    if not old_changed and not new_changed:
        return None, "identical"
    if not any(ch.isalpha() for ch in "".join(old_changed + new_changed)):
        return None, "no_alpha_edit"
    if _norm_quotes(" ".join(old_changed)) == _norm_quotes(" ".join(new_changed)):
        return None, "quote_style_change"
    for t in old_changed + new_changed:
        if not token_ok(t):
            return None, "bad_changed_token"
    old_spans = sentence_spans(old_toks)
    new_spans = sentence_spans(new_toks)
    os_ = span_for(old_spans, i1, i2, len(old_toks))
    ns_ = span_for(new_spans, j1, j2, len(new_toks))
    if os_ is None or ns_ is None:
        return None, "sentence_boundary"
    old_sent = old_toks[os_[0]:os_[1]]
    new_sent = new_toks[ns_[0]:ns_[1]]
    if not (MIN_SENT_TOKENS <= len(old_sent) <= MAX_SENT_TOKENS):
        return None, "sentence_len"
    if not (MIN_SENT_TOKENS <= len(new_sent) <= MAX_SENT_TOKENS):
        return None, "sentence_len"
    vops = diff_tokens(old_sent, new_sent)
    if vops is None:
        return None, "sentence_mismatch"
    vtag, vi1, vi2, vj1, vj2 = vops
    if (vtag, vi2 - vi1, vj2 - vj1) != (tag, i2 - i1, j2 - j1):
        return None, "sentence_mismatch"
    before = " ".join(old_sent)
    after = " ".join(new_sent)
    for sent in (before, after):
        if word_ratio(sent.split()) < MIN_PROSE_RATIO:
            return None, "low_prose_ratio"
        if CODE_CHARS_RE.search(sent):
            return None, "code_chars"
        if "http" in sent or "www." in sent:
            return None, "url"
        head = sent[:1]
        if not (head.isupper() or head.isdigit() or head in _OPENERS):
            return None, "lower_start"
    return (before, after), None


# ------------------------------------------------------ wikitext stripping

COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
REF_SELF_RE = re.compile(r"<ref\b[^>]*/\s*>", re.I)
REF_PAIR_RE = re.compile(r"<ref\b[^>]*>.*?</ref\s*>", re.I | re.S)
REFERENCES_RE = re.compile(r"<references\b[^>]*/?\s*>", re.I)
LINK_RE = re.compile(r"\[\[([^\[\]]*)\]\]")
EXTLINK_TEXT_RE = re.compile(r"\[(?:https?:)?//[^\s\]]+\s+([^\]]*)\]", re.I)
EXTLINK_BARE_RE = re.compile(r"\[(?:https?:)?//[^\s\]]+\]", re.I)
TAG_RE = re.compile(r"<[^>]+>")
LINE_SKIP_PREFIXES = (
    "{|", "|}", "|-", "!", "|", "==", "*", "#", ";", ":", "{{",
    "<table", "<gallery", "<math", "<syntaxhighlight", "<source",
    "<timeline", "<score", "<code", "<pre", "<imagemap",
)


def remove_balanced(s: str, open_tok: str, close_tok: str) -> str:
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith(open_tok, i):
            depth = 0
            j = i
            while j < n:
                if s.startswith(open_tok, j):
                    depth += 1
                    j += len(open_tok)
                elif s.startswith(close_tok, j):
                    depth -= 1
                    j += len(close_tok)
                    if depth == 0:
                        break
                else:
                    j += 1
            i = j if j > i else i + len(open_tok)
            continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _balanced_spans(s: str, open_tok: str, close_tok: str):
    spans = []
    i = 0
    n = len(s)
    while i < n:
        j = s.find(open_tok, i)
        if j < 0:
            break
        depth = 1
        k = j + len(open_tok)
        while k < n and depth > 0:
            a = s.find(open_tok, k)
            b = s.find(close_tok, k)
            if b < 0:
                break
            if 0 <= a < b:
                depth += 1
                k = a + len(open_tok)
            else:
                depth -= 1
                k = b + len(close_tok)
        if depth == 0:
            spans.append((j, k))
        i = k if k > j else j + len(open_tok)
    return spans


def markup_spans(raw: str):
    spans = []
    spans += [(m.start(), m.end()) for m in COMMENT_RE.finditer(raw)]
    spans += [(m.start(), m.end()) for m in REF_SELF_RE.finditer(raw)]
    spans += [(m.start(), m.end()) for m in REF_PAIR_RE.finditer(raw)]
    spans += _balanced_spans(raw, "{{", "}}")
    spans += _balanced_spans(raw, "[[", "]]")
    spans += [(m.start(), m.end()) for m in EXTLINK_TEXT_RE.finditer(raw)]
    spans += [(m.start(), m.end()) for m in EXTLINK_BARE_RE.finditer(raw)]
    spans += [(m.start(), m.end())
              for m in re.finditer(r"https?://\S+", raw, re.I)]
    return spans


def overlaps(spans, start, end) -> bool:
    for s, e in spans:
        if start == end:
            if s <= start <= e:
                return True
        elif start < e and end > s:
            return True
    return False


def _link_repl(m: re.Match) -> str:
    inner = m.group(1)
    parts = inner.split("|")
    target = parts[0].strip()
    tl = target.lower().lstrip(":")
    if tl.startswith(("file:", "image:", "category:", "media:",
                      "commons:", "portal:")):
        return ""
    if len(parts) > 1:
        return parts[-1].strip()
    disp = target[1:] if target.startswith(":") else target
    # strip interwiki / language prefixes (wikt:bowl -> bowl, w:en:X -> X)
    return re.sub(r"^(?:[a-z]{2,4}:)+", "", disp)


def strip_wikitext(s: str) -> str:
    s = COMMENT_RE.sub("", s)
    s = REF_SELF_RE.sub("", s)
    s = REF_PAIR_RE.sub("", s)
    s = REFERENCES_RE.sub("", s)
    s = remove_balanced(s, "{{", "}}")
    s = LINK_RE.sub(_link_repl, s)
    s = EXTLINK_TEXT_RE.sub(r"\1", s)
    s = EXTLINK_BARE_RE.sub("", s)
    s = s.replace("'''", "").replace("''", "")
    s = TAG_RE.sub("", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def prose_line_ok(raw: str) -> bool:
    s = raw.lstrip()
    if not s:
        return False
    for p in LINE_SKIP_PREFIXES:
        if s.startswith(p):
            return False
    return True


# ----------------------------------------------------------- diff parsing

def parse_wiki_pair(old_raw: str, new_raw: str):
    """Return ((before, after), None) or (None, reason)."""
    if not prose_line_ok(old_raw) or not prose_line_ok(new_raw):
        return None, "non_prose_line"
    sm = SequenceMatcher(None, old_raw, new_raw, autojunk=False)
    blocks = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not blocks:
        return None, "markup_only"
    if sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in blocks) > 120:
        return None, "large_raw_change"
    old_spans = markup_spans(old_raw)
    new_spans = markup_spans(new_raw)
    for _tag, i1, i2, j1, j2 in blocks:
        if overlaps(old_spans, i1, i2) or overlaps(new_spans, j1, j2):
            return None, "markup_change"
    old_text = strip_wikitext(old_raw)
    new_text = strip_wikitext(new_raw)
    if old_text == new_text:
        return None, "markup_only"
    for bad in ("[[", "]]", "{{", "}}", "{|", "|}", "<", ">", "|"):
        if bad in old_text or bad in new_text:
            return None, "residual_markup"
    return extract_sentence_pair(old_text, new_text)


def parse_wiki_revision_pair(old_text: str, new_text: str):
    """Line-diff the wikitext of two revisions and validate every changed
    in-place line pair independently as a clean single-edit sentence pair.

    Returns (pairs, reasons, n_changed_blocks). Blocks whose line counts
    differ (a whole line inserted or deleted) are rejected: only in-place
    line modifications can carry a localized single-token sentence edit.
    """
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    sm = SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    pairs = []
    reasons = []
    n_blocks = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        n_blocks += 1
        if tag == "insert":
            reasons.append("line_insert")
            continue
        if tag == "delete":
            reasons.append("line_delete")
            continue
        if (i2 - i1) != (j2 - j1):
            reasons.append("block_replace")
            continue
        for k in range(i2 - i1):
            pair, reason = parse_wiki_pair(old_lines[i1 + k],
                                           new_lines[j1 + k])
            if pair is None:
                reasons.append(reason)
            else:
                pairs.append(pair)
    return pairs, reasons, n_blocks


# ----------------------------------------------------------- GitHub mining


def mine_github(corpus_path, out_pairs, stats_path, expected_sha256=None):
    stats = collections.Counter()
    reject = collections.Counter()
    seen = set()
    t0 = time.time()
    digest = sha256_file(corpus_path)
    if expected_sha256 and digest != expected_sha256:
        raise SystemExit(
            f"{corpus_path}: sha256 {digest} != pinned {expected_sha256}")
    pairs = []
    with gzip.open(corpus_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            stats["commits"] += 1
            obj = json.loads(line)
            repo = obj.get("repo", "")
            commit = obj.get("commit", "")
            for edit in obj.get("edits", []):
                stats["edits_total"] += 1
                src = edit.get("src") or {}
                tgt = edit.get("tgt") or {}
                if src.get("lang") != "eng" or tgt.get("lang") != "eng":
                    reject["non_eng"] += 1
                    continue
                stats["edits_eng"] += 1
                if edit.get("is_typo") is not True:
                    reject["not_typo_flag"] += 1
                    continue
                a = src.get("text", "")
                b = tgt.get("text", "")
                sa = a.split()
                sb = b.split()
                if len(sa) < MIN_SENT_TOKENS or len(sb) < MIN_SENT_TOKENS:
                    reject["too_short"] += 1
                    continue
                if len(sa) > MAX_SENT_TOKENS or len(sb) > MAX_SENT_TOKENS:
                    reject["too_long"] += 1
                    continue
                if len(sa) != len(sb):
                    reject["token_count_diff"] += 1
                    continue
                diffs = [(x, y) for x, y in zip(sa, sb) if x != y]
                if len(diffs) != 1:
                    reject["not_single_token"] += 1
                    continue
                x, y = diffs[0]
                if CODE_CHARS_RE.search(a) or CODE_CHARS_RE.search(b):
                    reject["code_chars"] += 1
                    continue
                if DIGIT_RE.search(x) or DIGIT_RE.search(y):
                    reject["numeric_token"] += 1
                    continue
                if not changed_tokens_ok(x, y):
                    reject["nonword_token"] += 1
                    continue
                if word_ratio(sa) < MIN_PROSE_RATIO:
                    reject["low_prose_ratio"] += 1
                    continue
                before = " ".join(sa)
                after = " ".join(sb)
                if (before, after) in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add((before, after))
                pairs.append({
                    "source": "github_typo_corpus",
                    "before": before,
                    "after": after,
                    "repo": repo,
                    "commit": commit,
                    "path": src.get("path", ""),
                    "prob_typo": edit.get("prob_typo"),
                })
    write_jsonl(out_pairs, pairs)
    doc = {
        "source": "github_typo_corpus",
        "corpus": "GitHub Typo Corpus v1.0.0",
        "license": GITHUB_LICENSE,
        "corpus_path": str(corpus_path),
        "corpus_sha256": digest,
        "rules": {
            "lang": "eng on both sides",
            "is_typo_flag": True,
            "token_count": f"{MIN_SENT_TOKENS}..{MAX_SENT_TOKENS}, equal on both sides",
            "diff": "exactly one differing token; alphabetic cores both sides or same core (case/punctuation)",
            "filters": "no digits in changed tokens; no code characters; prose ratio >= 0.85",
            "dedup": "(before, after)",
        },
        "stats": dict(stats),
        "reject_reasons": dict(reject),
        "pairs_kept_unique": len(pairs),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    write_json(stats_path, doc)
    print(f"github: kept {len(pairs)} unique pairs "
          f"(from {stats['edits_total']} edits) -> {out_pairs}")
    return doc


# -------------------------------------------------------- Wikipedia mining

COPYEDIT_RE = re.compile(
    r"\b(?:typo|typos|typographical|spelling|spellings|misspell\w*|grammar|"
    r"grammatical|copyedit\w*|copy-edit\w*|copy edit\w*|copyediting|"
    r"copy-editing|punctuation|wording|ce|spelling error|word choice)\b",
    re.I,
)
STRONG_RE = re.compile(
    r"\b(?:typo|typos|typographical|spelling|spellings|misspell\w*|grammar|"
    r"grammatical|punctuation)\b",
    re.I,
)
MOS_RE = re.compile(r"\bmos:", re.I)
BOT_RE = re.compile(r"(?i)\bbot\b|bot$")


def comment_is_candidate(comment: str) -> bool:
    if not comment or not COPYEDIT_RE.search(comment):
        return False
    if MOS_RE.search(comment) and not STRONG_RE.search(comment):
        return False
    return True


# one sequential, throttled client: the Wikimedia API rate-limits
# anonymous cloud-IP traffic (HTTP 429 "too many requests"), and a burst
# of concurrent workers trips it within seconds.
_RATE_LOCK = threading.Lock()
_RATE_STATE = {"last": 0.0, "min_interval": 0.5}


def _throttle():
    with _RATE_LOCK:
        wait = _RATE_STATE["last"] + _RATE_STATE["min_interval"] - time.time()
        if wait > 0:
            time.sleep(wait)
        _RATE_STATE["last"] = time.time()


def _api_get(params, ua=WIKI_UA, api=WIKI_API, retries=8, timeout=120):
    params = {**params, "format": "json", "formatversion": "2",
              "maxlag": "5"}
    url = api + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(retries):
        _throttle()
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            if "error" in data:
                code = data["error"].get("code", "")
                if code in ("maxlag", "ratelimited", "readonly",
                            "internal_api_error_DBQueryTimeoutError"):
                    time.sleep(5 * (attempt + 1) + random.random())
                    last = RuntimeError(f"api error {code}")
                    continue
                raise RuntimeError(f"api error: {data['error']}")
            return data
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (429, 500, 502, 503, 504):
                try:
                    retry_after = int(exc.headers.get("Retry-After", "0") or 0)
                except (TypeError, ValueError):
                    retry_after = 0
                time.sleep(max(retry_after, 10 * (attempt + 1))
                           + random.random())
                continue
            raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(2 + attempt)
    raise RuntimeError(f"api failed after {retries} attempts: {last}")


def enumerate_recentchanges(api, window_start, window_end, ua, stats):
    """Census of main-namespace non-bot edits in [window_start,
    window_end) (ISO-8601 UTC), newest -> oldest through the
    list=recentchanges continue protocol."""
    entries = []
    cont = {}
    while True:
        params = {
            "action": "query", "list": "recentchanges",
            "rcnamespace": "0", "rctype": "edit", "rcshow": "!bot",
            "rcprop": "title|ids|timestamp|comment|user",
            "rclimit": "500",
            "rcstart": window_end, "rcend": window_start, "rcdir": "older",
        }
        params.update(cont)
        r = _api_get(params, ua=ua, api=api)
        batch = r.get("query", {}).get("recentchanges", [])
        stats["recentchanges_requests"] += 1
        stats["revisions_seen"] += len(batch)
        entries.extend(batch)
        cont = r.get("continue", {})
        if not cont:
            break
    return entries


def _flatten_allrevisions(resp):
    """canned/captured list=allrevisions response -> recentchanges-shaped
    entries (one dict per revision)."""
    out = []
    for page in resp.get("query", {}).get("allrevisions", []):
        for rv in page.get("revisions", []):
            out.append({
                "title": page.get("title"),
                "pageid": page.get("pageid"),
                "revid": rv.get("revid"),
                "old_revid": rv.get("parentid"),
                "timestamp": rv.get("timestamp"),
                "comment": rv.get("comment") or "",
                "user": rv.get("user") or "",
            })
    return out


def enumerate_allrevisions(api, window_start, window_end, ua, stats):
    """Census of main-namespace revisions in [window_start, window_end)
    (ISO-8601 UTC), newest -> oldest through the list=allrevisions continue
    protocol. Unlike list=recentchanges (30-day retention), allrevisions
    can enumerate older windows; the candidate filters below are the same
    as on the recentchanges path (page creations have no parent and are
    dropped as no_parent)."""
    entries = []
    cont = {}
    while True:
        params = {
            "action": "query", "list": "allrevisions",
            "arvnamespace": "0",
            "arvprop": "ids|timestamp|user|comment|flags",
            "arvlimit": "500",
            "arvstart": window_end, "arvend": window_start, "arvdir": "older",
        }
        params.update(cont)
        r = _api_get(params, ua=ua, api=api)
        batch = _flatten_allrevisions(r)
        stats["allrevisions_requests"] += 1
        stats["revisions_seen"] += len(batch)
        entries.extend(batch)
        cont = r.get("continue", {})
        if not cont:
            break
    return entries


def fetch_revision_contents(api, revids, ua, chunk=50):
    """Fetch wikitext (main slot) for a list of revision ids in batches
    (the API accepts multiple revids with rvprop=content, up to 50 per
    request). Returns {str(revid): content}."""
    out = {}
    revids = [str(r) for r in revids]
    for i in range(0, len(revids), chunk):
        part = revids[i:i + chunk]
        r = _api_get({"action": "query", "revids": "|".join(part),
                      "prop": "revisions",
                      "rvprop": "ids|content", "rvslots": "main"},
                     ua=ua, api=api)
        for pg in r.get("query", {}).get("pages", []):
            for rv in pg.get("revisions", []):
                content = ((rv.get("slots") or {}).get("main")
                           or {}).get("content")
                if content is not None:
                    out[str(rv["revid"])] = content
    return out


def mine_wikipedia(args):
    t0 = time.time()
    _RATE_STATE["min_interval"] = args.min_interval
    stats = collections.Counter()
    reject = collections.Counter()
    settings = {
        "api": args.api,
        "user_agent": args.ua,
        "window_start": args.window_start,
        "window_end": args.window_end,
        "seed": args.seed,
        "max_candidates": args.max_candidates,
        "min_interval_sec": args.min_interval,
        "recentchanges_filter": "rcnamespace=0, rctype=edit, rcshow=!bot",
        "enumerator": getattr(args, "enumerator", "recentchanges"),
        "comment_regex": COPYEDIT_RE.pattern,
        "comment_mos_excluded_without_strong_term": True,
        "bot_users_excluded": BOT_RE.pattern,
        "diff": "line-level diff of the wikitext of revid vs old_revid; "
                "each changed in-place line pair validated as one localized "
                "single-token sentence edit",
        "candidate_source": ("recentchanges census of the window"
                             if not args.candidates_file
                             else f"replayed from {args.candidates_file}"),
    }
    if args.candidates_file:
        manifest = json.load(open(args.candidates_file, encoding="utf-8"))
        candidates = list(manifest.get("candidates", []))
        stats["candidates_from_manifest"] = len(candidates)
    else:
        enumerator = getattr(args, "enumerator", "recentchanges")
        if enumerator == "allrevisions":
            entries = enumerate_allrevisions(args.api, args.window_start,
                                             args.window_end, args.ua, stats)
        else:
            entries = enumerate_recentchanges(args.api, args.window_start,
                                              args.window_end, args.ua, stats)
        print(f"wikipedia: {stats['revisions_seen']} revisions via "
              f"{enumerator} in [{args.window_start}, {args.window_end})",
              flush=True)
        candidates = []
        for e in entries:
            comment = e.get("comment") or ""
            if not comment_is_candidate(comment):
                if MOS_RE.search(comment) and COPYEDIT_RE.search(comment) \
                        and not STRONG_RE.search(comment):
                    reject["mos_style_only"] += 1
                continue
            user = e.get("user") or ""
            if BOT_RE.search(user):
                reject["bot_user"] += 1
                continue
            old_id = e.get("old_revid")
            if not old_id:
                reject["no_parent"] += 1
                continue
            stats["candidates_comment_match"] += 1
            candidates.append({
                "title": e.get("title"),
                "pageid": e.get("pageid"),
                "revid": e.get("revid"),
                "parentid": old_id,
                "timestamp": e.get("timestamp"),
                "comment": comment,
                "user": user,
            })
    candidates.sort(key=lambda c: (c.get("pageid") or 0, c["revid"]))
    if len(candidates) > args.max_candidates:
        rng = random.Random(args.seed)
        candidates = sorted(rng.sample(candidates, args.max_candidates),
                            key=lambda c: (c.get("pageid") or 0, c["revid"]))
        stats["candidates_sampled_capped"] = len(candidates)
    stats["candidates_compared"] = len(candidates)
    print(f"wikipedia: {len(candidates)} candidates; fetching revision "
          f"contents...", flush=True)

    revids = []
    for c in candidates:
        revids.append(str(c["revid"]))
        revids.append(str(c["parentid"]))
    revids = list(dict.fromkeys(revids))
    contents = fetch_revision_contents(args.api, revids, args.ua)
    stats["revisions_fetched"] = len(contents)
    stats["content_requests"] = (len(revids) + 49) // 50
    print(f"wikipedia: fetched {len(contents)}/{len(revids)} revision "
          f"contents; parsing diffs...", flush=True)

    pairs = []
    seen = set()
    for c in candidates:
        old_text = contents.get(str(c["parentid"]))
        new_text = contents.get(str(c["revid"]))
        if old_text is None or new_text is None:
            reject["content_missing"] += 1
            continue
        stats["revisions_compared"] += 1
        pairs_out, reasons, nblocks = parse_wiki_revision_pair(old_text,
                                                               new_text)
        if nblocks > 1:
            stats["revisions_multi_line"] += 1
        for reason in reasons:
            reject[reason or "unknown"] += 1
        rev_kept = 0
        for before, after in pairs_out:
            if (before, after) in seen:
                stats["duplicates"] += 1
                continue
            seen.add((before, after))
            stats["pairs_kept"] += 1
            rev_kept += 1
            pairs.append({
                "source": "wikipedia",
                "before": before,
                "after": after,
                "title": c["title"],
                "revid": c["revid"],
                "parentid": c["parentid"],
                "timestamp": c["timestamp"],
                "comment": c["comment"],
                "user": c["user"],
                "url": ("https://en.wikipedia.org/w/index.php?title="
                        + urllib.parse.quote((c["title"] or "").replace(" ", "_"))
                        + f"&diff={c['revid']}&oldid={c['parentid']}"),
            })
        if rev_kept:
            stats["revisions_with_pairs"] += 1
            if nblocks > 1:
                stats["pairs_from_multi_line"] += rev_kept

    write_jsonl(args.out_pairs, pairs)
    doc = {
        "source": "wikipedia",
        "license": WIKI_LICENSE,
        "settings": settings,
        "stats": dict(stats),
        "reject_reasons": dict(reject),
        "pairs_kept_unique": len(pairs),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    write_json(args.stats, doc)
    if args.manifest:
        write_json(args.manifest, {
            "settings": settings,
            "window": {"start": args.window_start, "end": args.window_end},
            "candidates": candidates,
            "generated_at": iso_now(),
        })
    print(f"wikipedia: kept {len(pairs)} unique pairs -> {args.out_pairs}")
    return doc


# ------------------------------------------------------------ build corpus

_WORD_TOK_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def norm_tokens(s: str):
    return tuple(_WORD_TOK_RE.findall(s.lower()))


def ngrams(toks, n):
    return [toks[i:i + n] for i in range(len(toks) - n + 1)]


class Conll14Filter:
    """Exact or near-duplicate (token Jaccard >= 0.8) match against the
    CoNLL-14 official test source sentences."""

    def __init__(self, path):
        self.sents = []
        self.exact = set()
        self.gram_index = collections.defaultdict(set)
        self.sent_sets = []
        for line in open(path, encoding="utf-8"):
            s = line.strip()
            if not s:
                continue
            toks = norm_tokens(s)
            if not toks:
                continue
            self.exact.add(toks)
            idx = len(self.sents)
            self.sents.append(toks)
            self.sent_sets.append(set(toks))
            for g in set(ngrams(toks, 3)):
                self.gram_index[g].add(idx)

    def check(self, sentence):
        toks = norm_tokens(sentence)
        if not toks:
            return None, 0.0
        if toks in self.exact:
            return "exact", 1.0
        cand = set()
        for g in set(ngrams(toks, 3)):
            cand |= self.gram_index.get(g, set())
        if not cand:
            return None, 0.0
        a = set(toks)
        best = 0.0
        for i in cand:
            b = self.sent_sets[i]
            inter = len(a & b)
            if not inter:
                continue
            j = inter / len(a | b)
            if j > best:
                best = j
        if best >= CONLL_JACCARD:
            return "near", best
        return None, best


class RealwordEvalFilter:
    """Overlap against the frozen real-word eval: en.json (pairs + context
    sentences) and, when supplied, en.clean.jsonl (FP-probe sentences)."""

    def __init__(self, json_path, clean_path=None):
        d = json.load(open(json_path, encoding="utf-8"))
        self.pairs = set()
        self.contexts = set()
        for p in d.get("pairs", []):
            self.pairs.add((p["typo"].lower(), p["correction"].lower()))
            for c in p.get("contexts", []):
                self.contexts.add(norm_ws(c.get("sentence", "")))
        self.clean = set()
        if clean_path:
            with open(clean_path, encoding="utf-8") as fh:
                for line in fh:
                    s = norm_ws(line)
                    if s:
                        self.clean.add(s)
        self.meta = {
            "pairs": len(self.pairs),
            "context_sentences": len(self.contexts),
            "clean_sentences": len(self.clean),
            "sha256": sha256_file(json_path),
            "clean_sha256": sha256_file(clean_path) if clean_path else None,
        }

    def check(self, before, after, old_tok, new_tok):
        tags = []
        b, a = norm_ws(before), norm_ws(after)
        if b in self.contexts or a in self.contexts:
            tags.append("enjson_context")
        if old_tok and new_tok and (strip_tok(old_tok).lower(),
                                    strip_tok(new_tok).lower()) in self.pairs:
            tags.append("enjson_pair")
        if self.clean and (b in self.clean or a in self.clean):
            tags.append("clean_sentence")
        return tags


def edit_class(before, after, vocab):
    old_toks, new_toks = before.split(), after.split()
    d = diff_tokens(old_toks, new_toks)
    if d is None:
        return "other"
    tag, i1, i2, j1, j2 = d
    oc, nc = old_toks[i1:i2], new_toks[j1:j2]
    if tag == "insert":
        return "insertion"
    if tag == "delete":
        return "deletion"
    if len(oc) == 2 and len(nc) == 1:
        return "merge"
    if len(oc) == 1 and len(nc) == 1:
        x, y = oc[0], nc[0]
        cx, cy = strip_tok(x), strip_tok(y)
        if cx == cy:
            if x.lower() == y.lower():
                return "case_change"
            return "punctuation_change"
        if cx.lower() == cy.lower():
            return "case_change"
        if cx.isalpha() and cy.isalpha():
            if vocab and cx.lower() in vocab and cy.lower() in vocab:
                return "word_choice_realword"
            return "word_typo_nonword"
        return "other_substitution"
    return "multi_token_replace"


def label_metrics(rows):
    """Gate-compatible metrics (factory/run.py::_label_density_gate)."""
    edits = 0
    labels = collections.Counter()
    detailed = collections.Counter()
    for r in rows:
        for lab in r["labels"]:
            if lab == "$KEEP":
                continue
            edits += 1
            if lab.startswith("$REPLACE"):
                labels["REPLACE"] += 1
            else:
                labels[lab.lstrip("$").split("_")[0]] += 1
            if lab.startswith("$REPLACE"):
                detailed["$REPLACE"] += 1
            elif lab.startswith("$APPEND"):
                detailed["$APPEND"] += 1
            elif lab.startswith("$MERGE"):
                detailed["$MERGE"] += 1
            else:
                detailed[lab] += 1
    n = len(rows)
    return {
        "rows": n,
        "edits": edits,
        "mean_edits_per_sentence": round(edits / n, 4) if n else 0.0,
        "delete_share": round(labels["DELETE"] / max(1, edits), 4),
        "labels": dict(labels),
        "detailed_labels": dict(detailed),
    }


def build_corpus(args):
    t0 = time.time()
    pairs_in = []
    for p in args.pairs:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    pairs_in.append(json.loads(line))
    conll = Conll14Filter(args.conll14) if args.conll14 else None
    rw = (RealwordEvalFilter(args.realword, args.realword_clean)
          if args.realword else None)
    vocab = None
    if args.vocab:
        v = json.load(open(args.vocab, encoding="utf-8"))
        vocab = set(v.get("word_to_idx", v))

    excl = collections.Counter()
    kept = []
    cands = []
    seen = set()
    by_source_in = collections.Counter()
    by_source_kept = collections.Counter()
    classes = collections.Counter()
    classes_by_source = collections.defaultdict(collections.Counter)
    kept_if_enjson_only = 0

    for pr in pairs_in:
        src = pr.get("source", "unknown")
        by_source_in[src] += 1
        before, after = norm_ws(pr["before"]), norm_ws(pr["after"])
        old_toks, new_toks = before.split(), after.split()
        d = diff_tokens(old_toks, new_toks)
        old_tok = new_tok = ""
        if d and d[0] == "replace" and (d[2] - d[1]) == 1 and (d[4] - d[3]) == 1:
            old_tok = old_toks[d[1]]
            new_tok = new_toks[d[3]]

        conll_src = conll.check(before) if conll else (None, 0.0)
        conll_tgt = conll.check(after) if conll else (None, 0.0)
        conll_tag = None
        if "exact" in (conll_src[0], conll_tgt[0]):
            conll_tag = "exact"
            excl["conll14_exact"] += 1
        elif "near" in (conll_src[0], conll_tgt[0]):
            conll_tag = "near"
            excl["conll14_near"] += 1

        rw_tags = rw.check(before, after, old_tok, new_tok) if rw else []
        for t in rw_tags:
            excl[f"realword_{t}"] += 1
        enjson_hit = any(t in ("enjson_context", "enjson_pair") for t in rw_tags)
        clean_hit = "clean_sentence" in rw_tags
        if conll_tag is None and not enjson_hit:
            kept_if_enjson_only += 1
        if conll_tag is not None or enjson_hit or clean_hit:
            if conll_tag is not None and (enjson_hit or clean_hit):
                excl["excluded_multiple_filters"] += 1
            continue
        if (before, after) in seen:
            excl["duplicates"] += 1
            continue
        seen.add((before, after))
        rec = dict(pr)
        rec["before"] = before
        rec["after"] = after
        cands.append(rec)

    # edit-history reverts produce opposite-direction pairs for the same
    # sentence: keep neither direction (contested edits are not clean).
    pair_set = {(r["before"], r["after"]) for r in cands}
    reversals = {(a, b) for (a, b) in pair_set if (b, a) in pair_set}
    if reversals:
        before_rev = len(cands)
        cands = [r for r in cands if (r["before"], r["after"]) not in reversals]
        excl["contradictory_reverts"] = before_rev - len(cands)
    for rec in cands:
        cls = edit_class(rec["before"], rec["after"], vocab)
        rec["edit_class"] = cls
        classes[cls] += 1
        classes_by_source[rec.get("source", "unknown")][cls] += 1
        by_source_kept[rec.get("source", "unknown")] += 1
        kept.append(rec)

    # convert with the canonical kotoshu gector_prep
    if args.kotoshu_scripts:
        sys.path.insert(0, str(args.kotoshu_scripts))
    try:
        import gector_prep  # noqa: E402
    except ImportError as exc:
        raise SystemExit(
            "gector_prep.py not importable — pass --kotoshu-scripts DIR "
            f"(kotoshu repo scripts/) ({exc})")

    rows = []
    row_meta = []
    for rec in kept:
        src_toks = rec["before"].split()
        tgt_toks = rec["after"].split()
        if not (1 <= len(src_toks) <= MAX_SENT_TOKENS) or not tgt_toks:
            continue
        labels = gector_prep.extract(src_toks, tgt_toks)
        if all(l == "$KEEP" for l in labels):
            continue
        rows.append({"src_tokens": src_toks, "labels": labels})
        row_meta.append(rec)

    # write rows + filtered pairs
    os.makedirs(os.path.dirname(os.path.abspath(args.out_gector)) or ".",
                exist_ok=True)
    with open(args.out_gector, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_jsonl(args.out_pairs, kept)

    metrics = label_metrics(rows)
    gate_output = ""
    gate_status = "PASS"
    if args.kotoshu_factory:
        sys.path.insert(0, str(args.kotoshu_factory))
        import contextlib
        import io
        import run as kotoshu_run  # noqa: E402
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                kotoshu_run._label_density_gate(args.out_gector)
        except SystemExit as exc:
            gate_status = f"FAIL: {exc}"
            gate_output = buf.getvalue().strip()
            write_json(args.stats, {
                "build": {"mined_gector": args.out_gector,
                          "gate": gate_status, "gate_output": gate_output},
            })
            raise
        gate_output = buf.getvalue().strip()
    else:
        if metrics["mean_edits_per_sentence"] > 5.0:
            gate_status = "FAIL"
        if metrics["delete_share"] > 0.30:
            gate_status = "FAIL"
        if gate_status == "FAIL":
            raise SystemExit(
                f"GATE FAIL: {args.out_gector} " + json.dumps(metrics))

    source_stats = {}
    for sp in args.source_stats or []:
        d = json.load(open(sp, encoding="utf-8"))
        source_stats[d.get("source", Path(sp).stem)] = d

    doc = {
        "issue": "kotoshu/kotoshu#458",
        "generated_at": iso_now(),
        "inputs": {
            "conll14": {"path": args.conll14,
                        "sha256": sha256_file(args.conll14)} if args.conll14 else None,
            "realword_eval": rw.meta if rw else None,
            "vocab": {"path": args.vocab,
                      "sha256": sha256_file(args.vocab)} if args.vocab else None,
            "pairs_files": [{"path": p, "sha256": sha256_file(p),
                             "pairs": sum(1 for _ in open(p, encoding="utf-8"))}
                            for p in args.pairs],
        },
        "sources": source_stats,
        "build": {
            "pairs_in": len(pairs_in),
            "pairs_in_by_source": dict(by_source_in),
            "contamination": {
                "conll14_exact": excl["conll14_exact"],
                "conll14_near_jaccard_0.8": excl["conll14_near"],
                "realword_enjson_context": excl["realword_enjson_context"],
                "realword_enjson_pair": excl["realword_enjson_pair"],
                "realword_clean_sentence": excl["realword_clean_sentence"],
                "excluded_multiple_filters": excl["excluded_multiple_filters"],
                "duplicates_removed": excl["duplicates"],
                "contradictory_reverts_removed": excl["contradictory_reverts"],
                "kept_pairs": len(kept),
                "pairs_without_conll_or_enjson_hit": kept_if_enjson_only,
            },
            "kept_by_source": dict(by_source_kept),
            "edit_classes": dict(classes.most_common()),
            "edit_classes_by_source": {k: dict(v.most_common())
                                       for k, v in classes_by_source.items()},
            "gector": {
                **metrics,
                "label_density_gate": gate_status,
                "gate_output": gate_output,
                "output": args.out_gector,
                "output_sha256": sha256_file(args.out_gector),
            },
            "mined_pairs_output": args.out_pairs,
            "mined_pairs_sha256": sha256_file(args.out_pairs),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    write_json(args.stats, doc)
    print(f"build: {len(pairs_in)} pairs in -> {len(kept)} kept -> "
          f"{len(rows)} gector rows; gate {gate_status}")
    if gate_output:
        print(gate_output)
    return doc


# ------------------------------------------------------------------- assemble


def assemble_mix(args):
    """Concatenate the base gector corpus and the mined gector rows into
    the candidate training file (deterministic order: base first, then
    mined), write the sha256 sidecar, and run the canonical label-density
    gate on the mixture."""
    t0 = time.time()
    counts = {}
    with open(args.out, "w", encoding="utf-8") as out:
        for name, path in (("base", args.base_gector),
                           ("mined", args.mined_gector)):
            n = 0
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    out.write(line if line.endswith("\n") else line + "\n")
                    n += 1
            counts[name] = {"path": str(path), "rows": n,
                            "sha256": sha256_file(path)}
    digest = sha256_file(args.out)
    sidecar = args.out + ".sha256"
    with open(sidecar, "w", encoding="utf-8") as fh:
        fh.write(f"{digest}  {os.path.basename(args.out)}\n")
    gate_output = ""
    gate_status = "PASS"
    if args.kotoshu_factory:
        sys.path.insert(0, str(args.kotoshu_factory))
        import contextlib
        import io
        import run as kotoshu_run  # noqa: E402
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                kotoshu_run._label_density_gate(args.out)
        except SystemExit as exc:
            gate_status = f"FAIL: {exc}"
            gate_output = buf.getvalue().strip()
            if args.stats:
                write_json(args.stats, {"output": args.out, "sha256": digest,
                                        "inputs": counts,
                                        "gate_status": gate_status,
                                        "gate_output": gate_output})
            raise
        gate_output = buf.getvalue().strip()
    doc = {
        "output": args.out,
        "rows": counts["base"]["rows"] + counts["mined"]["rows"],
        "sha256": digest,
        "sidecar": sidecar,
        "inputs": counts,
        "gate_status": gate_status,
        "gate_output": gate_output,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if args.stats:
        write_json(args.stats, doc)
    print(f"assembled {doc['rows']} rows -> {args.out} "
          f"(sha256 {digest[:16]}..., gate {gate_status})")
    if gate_output:
        print(gate_output)
    return doc


# ------------------------------------------------------------------ helpers


def iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")


def write_jsonl(path, records):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ selftest


def selftest():
    # allrevisions response flattening (the older-window enumerator)
    resp = {"query": {"allrevisions": [
        {"pageid": 7, "ns": 0, "title": "Dog", "revisions": [
            {"revid": 102, "parentid": 101, "minor": False, "user": "Editor",
             "timestamp": "2026-11-09T23:59:59Z", "comment": "fixed typo"},
            {"revid": 100, "parentid": 0, "minor": True, "user": "New",
             "timestamp": "2026-11-09T23:59:58Z", "comment": ""}]}]},
        "continue": {"arvcontinue": "x"}}
    ent = _flatten_allrevisions(resp)
    assert ent[0] == {"title": "Dog", "pageid": 7, "revid": 102,
                      "old_revid": 101, "timestamp": "2026-11-09T23:59:59Z",
                      "comment": "fixed typo", "user": "Editor"}, ent[0]
    assert ent[1]["old_revid"] == 0 and ent[1]["comment"] == ""

    # wikitext stripping
    assert strip_wikitext(
        "The [[Over (cricket)|over]] was [[wikt:bowl]]ed by [[File:x.png]]"
        " John Smith.<ref name=a>{{cite web|url=http://x}}</ref>"
    ) == "The over was bowled by John Smith."
    assert strip_wikitext("A [http://example.com labelled link] here.") \
        == "A labelled link here."
    assert strip_wikitext("[[Category:1980 births]]Some text.") == "Some text."
    assert strip_wikitext("He said ''it'' was '''fine'''.") == "He said it was fine."
    assert strip_wikitext("Weight {{convert|5|kg}} total.") == "Weight total."

    # single-edit sentence extraction
    pair, reason = parse_wiki_pair(
        "The cat sat on the mat. It was a sunny day.",
        "The cat sat on the rug. It was a sunny day.")
    assert pair == ("The cat sat on the mat.", "The cat sat on the rug."), (pair, reason)
    # revision line-diff: each changed line pair validated independently,
    # inserted/deleted lines rejected
    pairs, reasons, nblocks = parse_wiki_revision_pair(
        "Lead line.\nThe cat sat on the mat. It was sunny.\nMiddle line.\n"
        "A dog ran fast today.\n",
        "Lead line.\nThe cat sat on the rug. It was sunny.\nMiddle line.\n"
        "A dog ran quick today.\n")
    assert nblocks == 2 and len(pairs) == 2, (pairs, reasons, nblocks)
    # adjacent changed lines form one replace block but each line still
    # validates independently
    pairs, reasons, nblocks = parse_wiki_revision_pair(
        "The cat sat on the mat. It was sunny.\nA dog ran fast today.\n",
        "The cat sat on the rug. It was sunny.\nA dog ran quick today.\n")
    assert nblocks == 1 and len(pairs) == 2, (pairs, reasons, nblocks)
    pairs, reasons, nblocks = parse_wiki_revision_pair(
        "The cat sat on the mat.\n",
        "The cat sat on the mat.\nIt was a sunny day.\n")
    assert pairs == [] and reasons == ["line_insert"] and nblocks == 1
    # quote-style normalisation (curly -> straight) is not an error edit
    p, r = parse_wiki_pair("He received a bachelor’s degree from Yale.",
                           "He received a bachelor's degree from Yale.")
    assert p is None and r == "quote_style_change", (p, r)
    # change inside a template/link rejected
    p, r = parse_wiki_pair("The [[Over (cricket)|over]] was bowled.",
                           "The [[Over (cricket)|overs]] was bowled.")
    assert p is None and r == "markup_change", (p, r)
    p, r = parse_wiki_pair("A {{cite web|title=An Servey of Things}} line.",
                           "A {{cite web|title=A Survey of Things}} line.")
    assert p is None and r == "markup_change", (p, r)
    # multi-edit sentence rejected
    p, r = parse_wiki_pair("The cat sat on the mat today.",
                           "The dog sat on the rug today.")
    assert p is None and r == "multi_edit", (p, r)
    # numeric edits rejected
    p, r = parse_wiki_pair("The war ended in 1945 after years.",
                           "The war ended in 1946 after years.")
    assert p is None and r in ("bad_changed_token", "no_alpha_edit"), (p, r)
    # punctuation fix kept
    p, r = parse_wiki_pair("He walked home , then slept.",
                           "He walked home, then slept.")
    assert p is not None and p[0] != p[1], (p, r)
    # sentence boundary respected: change across two sentences rejected
    p, r = parse_wiki_pair("He left. She stayed home today.",
                           "He left! She stayed home today.")
    assert p is None, (p, r)

    # sentence splitter + abbreviation guard
    toks = "Dr. Smith lives in the U.S. Army base. He is fine.".split()
    sp = sentence_spans(toks)
    assert sp == [(0, 8), (8, 11)], sp  # Dr./U.S. do not split; base. does
    toks = "The cat sat down. The dog ran away quickly. Done.".split()
    assert len(sentence_spans(toks)) == 3

    # token diff / changed tokens
    assert changed_tokens_ok("pages..", "pages.")
    assert changed_tokens_ok("The", "the")
    assert changed_tokens_ok("practictitioners", "practitioners")
    assert not changed_tokens_ok("value,", "42,")
    assert not changed_tokens_ok('"abort', "123")

    # conll filter
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "conll.txt"
        cp.write_text("What is genetic risk ?\nThe cat sat on the mat .\n")
        cf = Conll14Filter(cp)
        assert cf.check("What is genetic risk?")[0] == "exact"
        assert cf.check("The cat sat on the mat.")[0] == "exact"
        assert cf.check("The cat sat quietly on the mat.")[0] == "near"
        assert cf.check("Completely unrelated sentence here.")[0] is None

    # gate math
    rows = [
        {"src_tokens": ["a", "b"], "labels": ["$KEEP", "$REPLACE_c"]},
        {"src_tokens": ["d", "e"], "labels": ["$DELETE", "$KEEP"]},
    ]
    m = label_metrics(rows)
    assert m["rows"] == 2 and m["edits"] == 2
    assert m["mean_edits_per_sentence"] == 1.0
    assert m["delete_share"] == 0.5
    print("selftest: OK")


# --------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(
        description="Mine real-error single-edit pairs (issue #458)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    g = sub.add_parser("mine-github")
    g.add_argument("--corpus", required=True)
    g.add_argument("--out-pairs", required=True)
    g.add_argument("--stats", required=True)
    g.add_argument("--expected-sha256", default=GITHUB_CORPUS_SHA256)

    w = sub.add_parser("mine-wikipedia")
    w.add_argument("--out-pairs", required=True)
    w.add_argument("--stats", required=True)
    w.add_argument("--manifest", default=None)
    w.add_argument("--window-start", default="2026-12-26T12:00:00Z",
                   help="UTC start (older boundary) of the recentchanges window")
    w.add_argument("--window-end", default="2026-12-28T00:00:00Z",
                   help="UTC end (newer boundary) of the recentchanges window")
    w.add_argument("--seed", type=int, default=458)
    w.add_argument("--max-candidates", type=int, default=8000)
    w.add_argument("--min-interval", type=float, default=0.5,
                   help="seconds between API requests (rate-limit politeness)")
    w.add_argument("--candidates-file", default=None,
                   help="replay a recorded manifest's candidate edit list")
    w.add_argument("--enumerator", choices=["recentchanges", "allrevisions"],
                   default="recentchanges",
                   help="revision census source: list=recentchanges (30-day "
                        "retention) or list=allrevisions (any window)")
    w.add_argument("--api", default=WIKI_API)
    w.add_argument("--ua", default=WIKI_UA)

    b = sub.add_parser("build")
    b.add_argument("--pairs", nargs="+", required=True)
    b.add_argument("--source-stats", nargs="*", default=[])
    b.add_argument("--conll14", default=None)
    b.add_argument("--realword", default=None)
    b.add_argument("--realword-clean", default=None)
    b.add_argument("--vocab", default=None)
    b.add_argument("--kotoshu-scripts", default=None)
    b.add_argument("--kotoshu-factory", default=None)
    b.add_argument("--out-gector", required=True)
    b.add_argument("--out-pairs", required=True)
    b.add_argument("--stats", required=True)

    a = sub.add_parser("assemble")
    a.add_argument("--base-gector", required=True)
    a.add_argument("--mined-gector", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--stats", default=None)
    a.add_argument("--kotoshu-factory", default=None)

    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
    elif args.cmd == "mine-github":
        mine_github(args.corpus, args.out_pairs, args.stats,
                    expected_sha256=args.expected_sha256 or None)
    elif args.cmd == "mine-wikipedia":
        mine_wikipedia(args)
    elif args.cmd == "build":
        build_corpus(args)
    elif args.cmd == "assemble":
        assemble_mix(args)


if __name__ == "__main__":
    main()
