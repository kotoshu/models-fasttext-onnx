#!/usr/bin/env python3
"""Build the per-language confusion-pair table (real-word detection, plan 15).

A confusion set is the runtime's answer to "which OTHER in-vocab words
could this valid word be a mis-selection of?" — the candidate pool the
context scorer ranks the observed word against (an/a, then/than,
seperate/separate; zh homophone pairs in the CJK phase).

Membership v1 = Damerau-Levenshtein distance <= 1 (substitution,
insertion, deletion, adjacent transposition). Generated via the
deletion-neighborhood index: every DL<=1 pair shares at least one
1-deletion variant, so bucketing words by their deletion variants and
verifying pairs inside buckets enumerates exactly the DL<=1 set without
an O(n^2) sweep. Keyboard-adjacency and phonetic-class sources are
additive follow-ons (the format stores per-pair sources so enrichment
never changes the runtime shape); corpus-derived pairs are deliberately
EXCLUDED — they are the evaluation set, and a table that memorized its
own benchmark reports a fake ceiling.

Table v2 (plan 16): bounded DL<=2 (one side in the top band frequency
ranks), still deletion-indexed.

Table v3 (issue #457): structural sources over the same table format —
  dl1       DL <= 1, all pairs (v2)
  dl2       DL <= 2, all pairs (v2's band-30000 subset is preserved
            verbatim; the remaining rare-rare DL=2 pairs are additive)
  dl3       DL == 3, one side in the band — the distance-3 edit
            neighbourhood, capped per word (mutual top-K by frequency)
  morph     Porter-stem equality, orthographic containment (shorter word
            is a substring of the longer, min length 3), or affix-root
            family (two words built from the same in-vocab root with a
            known prefix/suffix)
  phonetic  Metaphone-style key equality, bounded by DL <= 4 and
            |len diff| <= 2 (sound-alikes: right/write, their/there)
  ortho     orthographic neighbours: shared 2-char prefix/suffix or
            shared first+last char within a length window, capped per
            word (mutual top-K by frequency)
  abbrev    abbreviation: the short word (len <= 6) is a first-char
            aligned subsequence of the long word (args/arguments), capped
  kbd       provenance ANNOTATION on dl1 pairs that are a single
            adjacent-key substitution or an adjacent transposition.
            Keyboard adjacency adds no pairs beyond dl1 (every such
            pair is DL <= 1) — the tag is a channel feature only.

The non-dl1/dl2 sources are additive candidates and are pruned with a
deterministic per-word cap: for each word keep its top-K candidates by
vocab frequency rank, and keep a pair only when BOTH endpoints keep each
other (mutual top-K). That bounds every word's degree from the source by
K. The caps were chosen by measuring coverage vs slate; the build report
(see scripts/confusion_coverage_report.py) records both the pre-cap and
post-cap slate distributions.

Output: eval/confusion/{lang}.json (v2) or --v3 out path — the table
format is unchanged: {word: {neighbor: [source, ...]}}.

Usage:
  python scripts/build_confusion_tables.py --lang en
  python scripts/build_confusion_tables.py --lang en --band 30000
  python scripts/build_confusion_tables.py --lang en --v3 --out eval/confusion/en.v3.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import itertools
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_vocab(lang: str) -> list[str]:
    path = REPO_ROOT / f"models/{lang}/fasttext.{lang}.vocab.json"
    return list(json.loads(path.read_text())["word_to_idx"])


def dl_distance_le1(a: str, b: str) -> bool:
    """Damerau-Levenshtein distance <= 1, without building a matrix."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(diff) == 1:
            return True
        # adjacent transposition: exactly two positions differ, swapped
        return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
    if la > lb:
        a, b, la, lb = b, a, lb, la  # a is the shorter word
    # deletion from b == insertion into a: exactly one char extra
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1 :]


def deletion_variants(word: str) -> list[str]:
    """The word itself plus its 1-deletion variants (the SymSpell
    identity variant). Without the identity, insertion/deletion pairs
    between len>=2 words NEVER share a bucket — the shorter word IS the
    variant but only the longer word emits it — which is exactly the
    hole that made table v1 miss you/your and occured/occurred."""
    return [word] + [word[:i] + word[i + 1 :] for i in range(len(word))]


def core_variants(word: str) -> list[str]:
    """Distinct variants with 0, 1, or 2 characters removed. DL(a,b)<=2
    implies a and b share at least one such core (delete the edited
    positions from both sides), so a core-index meet enumerates exactly
    the DL<=2 candidate set."""
    cores = {word}
    for v1 in deletion_variants(word):
        cores.add(v1)
        for i in range(len(v1)):
            cores.add(v1[:i] + v1[i + 1 :])
    return list(cores)


def cores_k(word: str, k: int) -> set[str]:
    """All distinct strings obtained from `word` by deleting 0..k chars.

    DL(a,b) <= k implies a and b share a common subsequence of length
    >= max(len(a), len(b)) - k, so their k-deletion core sets intersect;
    buckets built over this set enumerate every DL<=k candidate (exact
    membership is then verified with damerau())."""
    out = {word}
    for _ in range(k):
        nxt = set(out)
        for v in out:
            for i in range(len(v)):
                nxt.add(v[:i] + v[i + 1 :])
        out = nxt
    return out


def damerau(a: str, b: str) -> int:
    la, lb = len(a), len(b)
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[lb]


def build_confusions(vocab: list[str], band: int = 0) -> dict[str, dict[str, list[str]]]:
    """Confusion pairs over `vocab` (frequency-ordered).

    Always: DL<=1 for every word (the deletion index carries the
    identity variant, so insert/delete pairs pair up — see
    deletion_variants). With band > 0 (plan 16, table v2):
    additionally DL<=2 pairs where at least one side sits in the top
    `band` frequency ranks — Phase 0 found distance-2 classes
    (their/there, weather/whether) beyond DL<=1's reach, bounded so
    the table stays small. Non-alpha vocab entries (punctuation,
    markup) are excluded: they can never be an observed word.
    """
    # lowercase alpha only: the tokenizer lowercases, so a cased
    # vocab entry ("Quick") can never be an observed token — and an
    # unseen candidate must never enter the confusion set.
    vocab = [w for w in vocab if w.isalpha() and w == w.lower()]
    index: dict[str, list[str]] = defaultdict(list)
    for word in vocab:
        for variant in deletion_variants(word):
            index[variant].append(word)
    table: dict[str, dict[str, list[str]]] = defaultdict(dict)
    seen: set[frozenset[str]] = set()
    for words in index.values():
        if len(words) < 2:
            continue
        for i, w1 in enumerate(words):
            for w2 in words[i + 1 :]:
                if w1 == w2 or frozenset((w1, w2)) in seen:
                    continue
                if dl_distance_le1(w1, w2):
                    seen.add(frozenset((w1, w2)))
                    table[w1][w2] = ["dl1"]
                    table[w2][w1] = ["dl1"]
    if band > 0:
        core_index: dict[str, list[str]] = defaultdict(list)
        for word in vocab:
            for core in core_variants(word):
                core_index[core].append(word)
        band_words = vocab[:band]
        for f in band_words:
            for core in core_variants(f):
                for w in core_index.get(core, ()):
                    if w == f or frozenset((f, w)) in seen:
                        continue
                    if damerau(f, w) <= 2:
                        seen.add(frozenset((f, w)))
                        table[f][w] = ["dl2"]
                        table[w][f] = ["dl2"]
    return table


# ---------------------------------------------------------------------------
# Table v3 structural sources (issue #457) — pure Python, deterministic.
# ---------------------------------------------------------------------------

_VOWELS = set("aeiou")


def _is_cons(word: str, i: int) -> bool:
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch == "y":
        return i == 0 or not _is_cons(word, i - 1)
    return True


def _porter_m(stem: str) -> int:
    """Porter measure: number of vowel-consonant sequences."""
    n = 0
    i = 0
    length = len(stem)
    while i < length and _is_cons(stem, i):
        i += 1
    while i < length:
        while i < length and not _is_cons(stem, i):
            i += 1
        if i >= length:
            break
        n += 1
        while i < length and _is_cons(stem, i):
            i += 1
    return n


def _porter_has_vowel(stem: str) -> bool:
    return any(not _is_cons(stem, i) for i in range(len(stem)))


def _porter_double_cons(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_cons(word, len(word) - 1)


def _porter_cvc(word: str) -> bool:
    if len(word) < 3:
        return False
    return (_is_cons(word, len(word) - 1) and not _is_cons(word, len(word) - 2)
            and _is_cons(word, len(word) - 3) and word[-1] not in "wxy")


def porter_stem(word: str) -> str:
    """Porter stemmer (M. Porter, 1980). Deterministic, dependency-free."""
    w = word
    if len(w) <= 2:
        return w
    # step 1a
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]
    # step 1b
    flag = False
    if w.endswith("eed"):
        if _porter_m(w[:-3]) > 0:
            w = w[:-1]
    elif w.endswith("ed") and _porter_has_vowel(w[:-2]):
        w = w[:-2]
        flag = True
    elif w.endswith("ing") and _porter_has_vowel(w[:-3]):
        w = w[:-3]
        flag = True
    if flag:
        if w.endswith(("at", "bl", "iz")):
            w += "e"
        elif _porter_double_cons(w) and w[-1] not in "lsz":
            w = w[:-1]
        elif _porter_m(w) == 1 and _porter_cvc(w):
            w += "e"
    # step 1c
    if w.endswith("y") and _porter_has_vowel(w[:-1]):
        w = w[:-1] + "i"
    # step 2
    for suf, rep in (("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
                     ("anci", "ance"), ("izer", "ize"), ("bli", "ble"),
                     ("alli", "al"), ("entli", "ent"), ("eli", "e"),
                     ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
                     ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
                     ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
                     ("iviti", "ive"), ("biliti", "ble"), ("logi", "log")):
        if w.endswith(suf):
            base = w[: -len(suf)]
            if _porter_m(base) > 0:
                w = base + rep
            break
    # step 3
    for suf, rep in (("icate", "ic"), ("ative", ""), ("alize", "al"),
                     ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", "")):
        if w.endswith(suf):
            base = w[: -len(suf)]
            if _porter_m(base) > 0:
                w = base + rep
            break
    # step 4
    for suf in ("al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
                "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize"):
        if w.endswith(suf):
            base = w[: -len(suf)]
            if suf == "ion":
                if base and base[-1] in "st" and _porter_m(base) > 1:
                    w = base
            elif _porter_m(base) > 1:
                w = base
            break
    # step 5a
    if w.endswith("e"):
        base = w[:-1]
        m = _porter_m(base)
        if m > 1 or (m == 1 and not _porter_cvc(base)):
            w = base
    # step 5b
    if _porter_m(w) > 1 and _porter_double_cons(w) and w.endswith("l"):
        w = w[:-1]
    return w


_METAPHONE_START = (("ae", "e"), ("gn", "n"), ("kn", "n"), ("pn", "n"),
                    ("wr", "r"), ("ps", "s"), ("wh", "w"), ("x", "s"))


def metaphone_key(word: str) -> str:
    """Metaphone-style phonetic key (pure Python, deterministic).

    Collapses the spelling differences that leave pronunciation
    unchanged: silent initial letters (wr/kn/gn/ps), ph->f, th->0,
    sh/ch->x, ck/qu->k, soft c/g, silent gh, double letters. Sound-alike
    pairs map to the same key (right/write -> rt, their/there -> 0r,
    knight/night -> nt)."""
    w = word.lower()
    for a, b in _METAPHONE_START:
        if w.startswith(a):
            w = b + w[len(a):]
            break
    out: list[str] = []
    i, n = 0, len(w)
    first = True
    while i < n:
        c = w[i]
        nxt = w[i + 1] if i + 1 < n else ""
        nxt2 = w[i + 2] if i + 2 < n else ""
        if c in "aeiouy":
            if first:
                out.append(c)
            i += 1
            first = False
            continue
        first = False
        if c == "c":
            if nxt == "h":
                c2 = "x"; i += 1
            elif nxt in "eiy":
                c2 = "s"
            else:
                c2 = "k"
        elif c == "d":
            c2 = "j" if (nxt == "g" and nxt2 in "eiy") else "t"
        elif c == "g":
            if nxt == "h":
                c2 = ""; i += 1
            elif nxt in "eiy":
                c2 = "j"
            else:
                c2 = "k"
        elif c == "h":
            c2 = "h" if nxt in "aeiou" else ""
        elif c == "p":
            if nxt == "h":
                c2 = "f"; i += 1
            else:
                c2 = "p"
        elif c == "q":
            c2 = "k"
        elif c == "s":
            if nxt == "h":
                c2 = "x"; i += 1
            else:
                c2 = "s"
        elif c == "t":
            if nxt == "h":
                c2 = "0"; i += 1
            elif nxt == "i" and nxt2 in "ao":
                c2 = "x"
            else:
                c2 = "t"
        elif c == "v":
            c2 = "f"
        elif c == "w":
            c2 = "w" if nxt in "aeiou" else ""
        elif c == "x":
            c2 = "ks"
        elif c == "z":
            c2 = "s"
        else:
            c2 = c
        if c2:
            for ch in c2:
                if not out or out[-1] != ch:
                    out.append(ch)
        i += 1
    return "".join(out)


_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")


def keyboard_neighbors() -> dict[str, set[str]]:
    """QWERTY key adjacency: horizontal neighbours plus the staggered
    vertical neighbours (English layout)."""
    adj: dict[str, set[str]] = defaultdict(set)
    for row in _KEYBOARD_ROWS:
        for i, ch in enumerate(row):
            adj[ch].add(ch)
            for j in (i - 1, i + 1):
                if 0 <= j < len(row):
                    adj[ch].add(row[j])
    for upper, lower in zip(_KEYBOARD_ROWS, _KEYBOARD_ROWS[1:]):
        for i, ch in enumerate(upper):
            for j in (i - 1, i):
                if 0 <= j < len(lower):
                    adj[ch].add(lower[j])
                    adj[lower[j]].add(ch)
    return adj


_KB_ADJ = keyboard_neighbors()
_KEYBOARD_KEYS = frozenset("".join(_KEYBOARD_ROWS))


def is_keyboard_pair(a: str, b: str) -> bool:
    """True when a DL<=1 pair is plausibly a typing slip: a single
    substitution between adjacent QWERTY keys or a transposition."""
    if len(a) != len(b):
        return False
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(diff) == 1:
        i = diff[0]
        return b[i] in _KB_ADJ.get(a[i], ())
    if len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]:
        return a[diff[0]] in _KEYBOARD_KEYS and a[diff[1]] in _KEYBOARD_KEYS
    return False


def _alpha_vocab(vocab: list[str]) -> list[str]:
    return [w for w in vocab if w.isalpha() and w == w.lower()]


def _mutual_top_k(adj: dict[str, set[str]], rank: dict[str, int], k: int) -> dict[str, set[str]]:
    """Keep the lowest-rank K neighbours of every word, keeping a pair
    only when BOTH endpoints keep each other. Caps every word's degree
    from the source at K. k <= 0 disables the cap."""
    if k <= 0:
        return {w: set(ns) for w, ns in adj.items()}
    top = {w: set(sorted(ns, key=lambda x: rank.get(x, 1 << 30))[:k])
           for w, ns in adj.items()}
    out: dict[str, set[str]] = defaultdict(set)
    for a, ns in adj.items():
        for b in ns:
            if b in top.get(a, ()) and a in top.get(b, ()):
                out[a].add(b)
    return out


def _heap_top_k(heaps: dict[str, list], word: str, neighbor: str,
                rank: dict[str, int], k: int) -> None:
    """Streaming top-K by rank (smallest ranks win) into a max-heap."""
    r = rank.get(neighbor, 1 << 30)
    h = heaps[word]
    if len(h) < k:
        heapq.heappush(h, (-r, neighbor))
    elif -h[0][0] > r:
        heapq.heapreplace(h, (-r, neighbor))


def _lists_to_mutual(lists: dict[str, list[str]], k: int) -> dict[str, set[str]]:
    top = {w: set(lists.get(w, ())[:k]) for w in lists}
    out: dict[str, set[str]] = defaultdict(set)
    for a, lst in lists.items():
        for b in lst[:k]:
            if a in top.get(b, ()):
                out[a].add(b)
    return out


# Affixes used by the affix-root family (morph source): two words built
# from the same in-vocab root with a productive prefix or suffix.
_PREFIXES = ("un", "re", "in", "im", "de", "dis", "en", "ex", "pre", "post",
             "mis", "non", "sub", "super", "over", "under", "out", "up",
             "down", "back", "fore", "mid", "inter", "intra", "trans", "anti",
             "auto", "co", "con", "com", "counter", "micro", "macro", "meta",
             "multi", "semi", "pro", "per", "sur", "be", "em")
_SUFFIXES = ("s", "es", "ed", "ing", "er", "or", "ly", "ness", "ment", "tion",
             "sion", "ation", "ity", "ize", "ise", "able", "ible", "ful",
             "less", "ous", "ive", "al", "ic", "ist", "ism", "ary", "ory", "y")

_SOURCE_ORDER = ("dl1", "dl2", "dl3", "morph", "phonetic", "ortho", "abbrev", "kbd")


def build_v3(
    vocab: list[str],
    band: int = 30000,
    dl3_top_k: int = 400,
    ortho_top_k: int = 300,
    abbrev_top_k: int = 200,
    morph_top_k: int = 0,
    phonetic_top_k: int = 0,
) -> tuple[dict[str, dict[str, list[str]]], dict]:
    """Build the v3 table: v2 pairs (dl1 + banded dl2) plus structural
    sources, with per-word caps on the additive new sources.

    Returns (table, stats). `stats` carries per-source pre-cap counts and
    the pre-cap degree of every word (sum over all sources), for the
    before-pruning slate report.
    """
    words = _alpha_vocab(vocab)
    wset = set(words)
    rank = {w: i for i, w in enumerate(words)}
    band_words = words[:band]
    band_set = set(band_words)
    sources: dict[tuple[str, str], set[str]] = {}

    def add(a: str, b: str, src: str) -> None:
        key = (a, b) if a < b else (b, a)
        sources.setdefault(key, set()).add(src)

    stats: dict = {"pre_cap_pairs": {}, "kept_pairs": {}, "pre_cap_degree": {}}
    pre_degree: dict[str, int] = defaultdict(int)

    # ---- dl1 + banded dl2 (table v2, reproduced verbatim) ---------------
    base = build_confusions(vocab, band=band)
    for a, nbrs in base.items():
        for b, codes in nbrs.items():
            for code in codes:
                add(a, b, code)
    stats["pre_cap_pairs"]["dl1_dl2"] = sum(len(v) for v in base.values()) // 2
    stats["kept_pairs"]["dl1_dl2"] = stats["pre_cap_pairs"]["dl1_dl2"]

    # ---- dl2 additive: remaining DL<=2 pairs (neither side in band) -----
    core2: dict[str, list[str]] = defaultdict(list)
    for w in words:
        for c in core_variants(w):
            core2[c].append(w)
    dl2_extra = 0
    for w in words:
        seen: set[str] = set()
        for c in core_variants(w):
            for w2 in core2.get(c, ()):
                if w2 == w or w2 in seen:
                    continue
                seen.add(w2)
                key = (w, w2) if w < w2 else (w2, w)
                if key in sources:
                    continue
                if damerau(w, w2) == 2:
                    add(w, w2, "dl2")
                    dl2_extra += 1
                    pre_degree[w] += 1
                    pre_degree[w2] += 1
    stats["pre_cap_pairs"]["dl2_extra"] = dl2_extra
    stats["kept_pairs"]["dl2_extra"] = dl2_extra

    # ---- dl3: DL == 3, one side in band, mutual top-K by frequency ------
    core3: dict[str, list[str]] = defaultdict(list)
    for w in words:
        for c in cores_k(w, 3):
            core3[c].append(w)
    dl3_adj: dict[str, set[str]] = defaultdict(set)
    for f in band_words:
        cands: set[str] = set()
        for c in cores_k(f, 3):
            for w in core3.get(c, ()):
                if w != f:
                    cands.add(w)
        for w in cands:
            if abs(len(f) - len(w)) > 3:
                continue
            key = (f, w) if f < w else (w, f)
            if key in sources:
                continue
            if damerau(f, w) == 3:
                dl3_adj[f].add(w)
                dl3_adj[w].add(f)
    stats["pre_cap_pairs"]["dl3"] = sum(len(v) for v in dl3_adj.values()) // 2
    for w, ns in dl3_adj.items():
        pre_degree[w] += len(ns)
    dl3_kept = _mutual_top_k(dl3_adj, rank, dl3_top_k)
    stats["kept_pairs"]["dl3"] = sum(len(v) for v in dl3_kept.values()) // 2
    for a, ns in dl3_kept.items():
        for b in ns:
            add(a, b, "dl3")

    # ---- morph: Porter stem / containment / affix-root ------------------
    morph_adj: dict[str, set[str]] = defaultdict(set)
    stems: dict[str, list[str]] = defaultdict(list)
    for w in words:
        stems[porter_stem(w)].append(w)
    for group in stems.values():
        if len(group) < 2:
            continue
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                morph_adj[a].add(b)
                morph_adj[b].add(a)
    for w in words:
        length = len(w)
        for i in range(length):
            for j in range(i + 3, length + 1):
                if i == 0 and j == length:
                    continue
                sub = w[i:j]
                if sub in wset:
                    morph_adj[sub].add(w)
                    morph_adj[w].add(sub)
    roots: dict[tuple[str, str], set[str]] = defaultdict(set)
    for w in words:
        for px in _PREFIXES:
            if w.startswith(px) and len(w) - len(px) >= 3 and w[len(px):] in wset:
                roots[("p", w[len(px):])].add(w)
        for sx in _SUFFIXES:
            if w.endswith(sx) and len(w) - len(sx) >= 3 and w[:-len(sx)] in wset:
                roots[("s", w[:-len(sx)])].add(w)
    for group in roots.values():
        if len(group) < 2:
            continue
        gl = list(group)
        for i, a in enumerate(gl):
            for b in gl[i + 1:]:
                morph_adj[a].add(b)
                morph_adj[b].add(a)
    stats["pre_cap_pairs"]["morph"] = sum(len(v) for v in morph_adj.values()) // 2
    for w, ns in morph_adj.items():
        pre_degree[w] += len(ns)
    morph_kept = _mutual_top_k(morph_adj, rank, morph_top_k)
    stats["kept_pairs"]["morph"] = sum(len(v) for v in morph_kept.values()) // 2
    for a, ns in morph_kept.items():
        for b in ns:
            add(a, b, "morph")

    # ---- phonetic: metaphone key, bounded edit/length agreement ---------
    phon_groups: dict[str, list[str]] = defaultdict(list)
    for w in words:
        phon_groups[metaphone_key(w)].append(w)
    phon_adj: dict[str, set[str]] = defaultdict(set)
    for group in phon_groups.values():
        if len(group) < 2:
            continue
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if abs(len(a) - len(b)) <= 2 and damerau(a, b) <= 4:
                    phon_adj[a].add(b)
                    phon_adj[b].add(a)
    stats["pre_cap_pairs"]["phonetic"] = sum(len(v) for v in phon_adj.values()) // 2
    for w, ns in phon_adj.items():
        pre_degree[w] += len(ns)
    phon_kept = _mutual_top_k(phon_adj, rank, phonetic_top_k)
    stats["kept_pairs"]["phonetic"] = sum(len(v) for v in phon_kept.values()) // 2
    for a, ns in phon_kept.items():
        for b in ns:
            add(a, b, "phonetic")

    # ---- ortho: shared 2-char prefix/suffix or first+last char ----------
    # Streaming top-K by rank per word so the unbounded pair set used for
    # the before-pruning degree count never has to be materialised in memory.
    ortho_heaps: dict[str, list] = defaultdict(list)
    heap_k = ortho_top_k

    def _bucket_pairs(key_fn, max_len_diff):
        buckets: dict = defaultdict(list)
        for w in words:
            key = key_fn(w)
            if key is not None:
                buckets[key].append(w)
        for ws in buckets.values():
            if len(ws) < 2:
                continue
            in_band = [w in band_set for w in ws]
            lens = [len(w) for w in ws]
            for i in range(len(ws)):
                a = ws[i]
                for j in range(i + 1, len(ws)):
                    if abs(lens[i] - lens[j]) > max_len_diff:
                        continue
                    if not (in_band[i] or in_band[j]):
                        continue
                    yield a, ws[j]

    # priority order: prefix2 > suffix2 > first+last; skip a pair already
    # emitted by an earlier rule so heaps never see duplicates.
    ortho_pre_pairs = 0

    def _emit(a, b, rule):
        nonlocal ortho_pre_pairs
        if rule > 0 and abs(len(a) - len(b)) <= 4 and len(a) >= 2 and len(b) >= 2 and a[:2] == b[:2]:
            return
        if rule > 1 and abs(len(a) - len(b)) <= 2 and len(a) >= 2 and len(b) >= 2 and a[-2:] == b[-2:]:
            return
        if a in band_set or b in band_set:
            _heap_top_k(ortho_heaps, a, b, rank, heap_k)
            _heap_top_k(ortho_heaps, b, a, rank, heap_k)
            pre_degree[a] += 1
            pre_degree[b] += 1
            ortho_pre_pairs += 1

    for a, b in _bucket_pairs(lambda w: w[:2] if len(w) >= 2 else None, 4):
        _emit(a, b, 0)
    for a, b in _bucket_pairs(lambda w: w[-2:] if len(w) >= 2 else None, 2):
        _emit(a, b, 1)
    for a, b in _bucket_pairs(lambda w: (w[0], w[-1]) if len(w) >= 2 else None, 2):
        _emit(a, b, 2)
    ortho_lists = {w: [x[1] for x in sorted(h, key=lambda e: -e[0])]
                   for w, h in ortho_heaps.items()}
    stats["pre_cap_pairs"]["ortho"] = ortho_pre_pairs
    ortho_kept = _lists_to_mutual(ortho_lists, ortho_top_k)
    stats["kept_pairs"]["ortho"] = sum(len(v) for v in ortho_kept.values()) // 2
    for a, ns in ortho_kept.items():
        for b in ns:
            add(a, b, "ortho")

    # ---- abbrev: first-char aligned subsequence abbreviation ------------
    abbrev_heaps: dict[str, list] = defaultdict(list)
    short_words = {w for w in words if len(w) <= 6}
    abbrev_pre_pairs = 0
    for w in words:
        if len(w) < 5:
            continue
        max_k = min(6, len(w) - 1)
        seen: set[str] = set()
        for k in range(1, max_k + 1):
            if k > 4 and len(w) < 8:
                continue
            for comb in itertools.combinations(range(len(w)), k):
                s = "".join(w[i] for i in comb)
                if s == w or s in seen or s not in short_words or s[0] != w[0]:
                    continue
                seen.add(s)
                if not (s in band_set or w in band_set):
                    continue
                _heap_top_k(abbrev_heaps, s, w, rank, abbrev_top_k)
                _heap_top_k(abbrev_heaps, w, s, rank, abbrev_top_k)
                pre_degree[s] += 1
                pre_degree[w] += 1
                abbrev_pre_pairs += 1
    abbrev_lists = {w: [x[1] for x in sorted(h, key=lambda e: -e[0])]
                    for w, h in abbrev_heaps.items()}
    stats["pre_cap_pairs"]["abbrev"] = abbrev_pre_pairs
    abbrev_kept = _lists_to_mutual(abbrev_lists, abbrev_top_k)
    stats["kept_pairs"]["abbrev"] = sum(len(v) for v in abbrev_kept.values()) // 2
    for a, ns in abbrev_kept.items():
        for b in ns:
            add(a, b, "abbrev")

    # ---- kbd annotation on dl1 pairs (adds no pairs) --------------------
    stats["pre_cap_degree"] = dict(pre_degree)

    order = {s: i for i, s in enumerate(_SOURCE_ORDER)}
    table: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for (a, b), srcs in sources.items():
        if "dl1" in srcs and is_keyboard_pair(a, b):
            srcs.add("kbd")
        codes = sorted(srcs, key=lambda s: order.get(s, 99))
        table[a][b] = codes
        table[b][a] = codes
    # byte-reproducible output: sort words and neighbour keys (set iteration
    # order above is PYTHONHASHSEED-dependent)
    table = {w: {n: table[w][n] for n in sorted(table[w])} for w in sorted(table)}
    stats["n_pairs"] = sum(len(v) for v in table.values()) // 2
    return table, stats


V3_SOURCE_DESCRIPTIONS = {
    "dl1": "Damerau-Levenshtein <= 1 (substitution/insertion/deletion/transposition)",
    "dl2": "Damerau-Levenshtein <= 2 (all pairs; superset of v2's band-30000 DL<=2)",
    "dl3": "Damerau-Levenshtein == 3, one side in the top-30000 band, mutual top-K capped per word",
    "morph": "Porter stem equality, containment (min len 3), or affix-root family",
    "phonetic": "Metaphone-style phonetic key equality, bounded DL <= 4 and |len diff| <= 2",
    "ortho": "orthographic neighbour: shared 2-char prefix/suffix or first+last char within a length window, mutual top-K capped per word",
    "abbrev": "first-char aligned subsequence abbreviation (short word <= 6 chars), mutual top-K capped per word",
    "kbd": "provenance annotation on dl1 pairs that are a single adjacent-QWERTY-key substitution or transposition (adds no pairs)",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", required=True)
    parser.add_argument("--band", type=int, default=0,
                        help="table v2: also emit DL<=2 pairs with one side in the top N frequency ranks (plan 16)")
    parser.add_argument("--v3", action="store_true",
                        help="build the v3 structural table (issue #457) using --band as the band size (default 30000)")
    parser.add_argument("--out", default=None,
                        help="output path (default: eval/confusion/<lang>.json; v3 default: eval/confusion/<lang>.v3.json)")
    parser.add_argument("--no-compact", action="store_true",
                        help="write default json separators instead of the compact ones v3 uses")
    parser.add_argument("--dl3-top-k", type=int, default=400)
    parser.add_argument("--ortho-top-k", type=int, default=300)
    parser.add_argument("--abbrev-top-k", type=int, default=200)
    parser.add_argument("--morph-top-k", type=int, default=0,
                        help="0 = uncapped (morph groups are small)")
    parser.add_argument("--phonetic-top-k", type=int, default=0,
                        help="0 = uncapped (phonetic groups are small)")
    parser.add_argument("--stats-out", default=None,
                        help="v3: write build stats (pre/post-cap pairs, pre-cap degree map) as JSON")
    args = parser.parse_args()

    vocab_path = REPO_ROOT / f"models/{args.lang}/fasttext.{args.lang}.vocab.json"
    vocab = load_vocab(args.lang)

    if args.v3:
        band = args.band if args.band else 30000
        table, stats = build_v3(
            vocab, band=band,
            dl3_top_k=args.dl3_top_k, ortho_top_k=args.ortho_top_k,
            abbrev_top_k=args.abbrev_top_k, morph_top_k=args.morph_top_k,
            phonetic_top_k=args.phonetic_top_k,
        )
        doc = {
            "language": args.lang,
            "version": 3,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "vocab": {"tier": "full", "sha256": sha256_of(vocab_path), "size": len(vocab)},
            "sources": V3_SOURCE_DESCRIPTIONS,
            "pruning": {
                "band": band,
                "dl3_top_k": args.dl3_top_k, "ortho_top_k": args.ortho_top_k,
                "abbrev_top_k": args.abbrev_top_k, "morph_top_k": args.morph_top_k,
                "phonetic_top_k": args.phonetic_top_k,
                "rule": ("mutual top-K by vocab frequency rank per word for the additive edit/ortho/abbrev neighbourhoods; 0 = uncapped (morph/phonetic groups are small)"),
            },
            "n_words_with_confusions": len(table),
            "n_pairs": stats["n_pairs"],
            "table": table,
        }
        # determinism hash over the pair set (word\tn neighbor, sorted)
        digest = hashlib.sha256()
        for a in sorted(table):
            for b in sorted(table[a]):
                if a < b:
                    digest.update(f"{a}\t{b}\n".encode())
        doc["pair_set_sha256"] = digest.hexdigest()
        out = Path(args.out) if args.out else REPO_ROOT / f"eval/confusion/{args.lang}.v3.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if args.no_compact:
            payload = json.dumps(doc, ensure_ascii=False) + "\n"
        else:
            payload = json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"
        if out.suffix == ".gz":
            # plain git blobs must stay under GitHub's 100 MiB push limit
            # (.gitattributes); the table is stored gzipped and the harness
            # reads .gz transparently.
            out.write_bytes(gzip.compress(payload.encode(), compresslevel=9))
        else:
            out.write_text(payload)
        if args.stats_out:
            stats_doc = {
                "language": args.lang,
                "generated_at": doc["generated_at"],
                "pre_cap_pairs": stats["pre_cap_pairs"],
                "kept_pairs": stats["kept_pairs"],
                "pre_cap_degree": stats["pre_cap_degree"],
            }
            Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.stats_out).write_text(json.dumps(stats_doc, separators=(",", ":")) + "\n")
        print(
            f"{args.lang} v3: vocab={len(vocab)} words_with_confusions={len(table)} "
            f"pairs={doc['n_pairs']} size={out.stat().st_size / 1e6:.1f}MB"
        )
        print("kept pairs per source:", stats["kept_pairs"])
        return 0

    table = build_confusions(vocab, band=args.band)

    out = Path(args.out) if args.out else REPO_ROOT / f"eval/confusion/{args.lang}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    sources = {"dl1": "Damerau-Levenshtein <= 1 (substitution/insertion/deletion/transposition)"}
    if args.band:
        sources["dl2"] = f"Damerau-Levenshtein <= 2, one side in the top {args.band} frequency ranks"
    doc = {
        "language": args.lang,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "vocab": {"tier": "full", "sha256": sha256_of(vocab_path), "size": len(vocab)},
        "sources": sources,
        "n_words_with_confusions": len(table),
        "n_pairs": sum(len(n) for n in table.values()) // 2,
        "table": table,
    }
    out.write_text(json.dumps(doc, ensure_ascii=False) + "\n")
    print(
        f"{args.lang}: vocab={len(vocab)} words_with_confusions={len(table)} "
        f"pairs={doc['n_pairs']} mean_degree={doc['n_pairs'] * 2 / max(len(table), 1):.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
