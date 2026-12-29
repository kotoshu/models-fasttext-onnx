#!/usr/bin/env python3
"""Issue #459 data prep for the en sentence-level edit-acceptance gate.

Two subcommands:

  wi M2 OUT_SOURCES OUT_GOLD
    Convert a BEA-19 gold .m2 file (W&I+LOCNESS) into line-aligned
    whitespace-tokenized source and gold-target files (one line per
    m2 block, edits applied with start/end token offsets). Used to
    decode the sources with the shipped en tagger and label its
    proposed edits against the gold target / m2.

  synthetic CLEAN OUT_SOURCES OUT_GOLD --n N --rate 0.8 --seed 20261230
    Sample N clean sentences from a one-sentence-per-line corpus and
    inject learner-style errors with known ground truth (corrupted,
    clean) pairs: closed-class grammar substitutions (articles,
    agreement, prepositions, determiners, confusables), punctuation
    drops/inserts, and keyboard-aware typos (eval/noise.py).

  sample SOURCES GOLD M2 OUT_SOURCES OUT_GOLD OUT_M2 OUT_INDICES --n N
    Deterministic seeded line-subset of a (sources, gold, m2) triple,
    with the m2 subset by block so sentences stay aligned.

Usage:
  python3 scripts/en_accept_gate_prep.py wi ABC.train.gold.bea19.m2 \
      wi_train_sources.txt wi_train_gold.txt
  python3 scripts/en_accept_gate_prep.py synthetic base_en_xl.txt \
      synth_sources.txt synth_gold.txt --n 20000
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path


# ----------------------------- W&I .m2 -------------------------------------

def parse_m2(path):
    sent = None
    edits = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("S "):
                if sent is not None:
                    yield sent, edits
                sent, edits = line[2:], []
            elif line.startswith("A "):
                parts = line[2:].split("|||")
                span = parts[0].split()
                if len(span) != 2:
                    continue
                start, end = int(span[0]), int(span[1])
                rep = parts[2] if len(parts) > 2 else ""
                if start < 0 or end < 0:
                    continue  # noop
                edits.append((start, end, rep))
    if sent is not None:
        yield sent, edits


def apply_edits(sentence, edits):
    toks = sentence.split()
    out = []
    i = 0
    k = 0
    es = sorted(edits, key=lambda e: (e[0], -e[1]))
    while i < len(toks):
        if k < len(es) and es[k][0] == i:
            _s, e, rep = es[k]
            k += 1
            if rep:
                out.extend(rep.split())
            i = max(e, i + 1)
        else:
            out.append(toks[i])
            i += 1
    return toks, out


def cmd_wi(args):
    n = 0
    n_changed = 0
    with open(args.out_sources, "w", encoding="utf-8") as fs, \
            open(args.out_gold, "w", encoding="utf-8") as fg:
        for sent, edits in parse_m2(args.m2):
            src, tgt = apply_edits(sent, edits)
            fs.write(" ".join(src) + "\n")
            fg.write(" ".join(tgt) + "\n")
            n += 1
            if src != tgt:
                n_changed += 1
    print(json.dumps({"m2": args.m2, "blocks": n, "changed": n_changed}))


# ----------------------------- synthetic ------------------------------------

PREP_SWAPS = [("in", "on"), ("on", "in"), ("at", "in"), ("to", "for")]
ARTICLES = ["a", "an", "the"]
AGREE = [
    ("is", "are"), ("are", "is"), ("was", "were"), ("were", "was"),
    ("has", "have"), ("have", "has"), ("does", "do"), ("do", "does"),
    ("this", "these"), ("these", "this"), ("that", "those"),
]
CONFUSABLES = [
    ("their", "there"), ("there", "their"), ("then", "than"),
    ("than", "then"), ("its", "it's"), ("it's", "its"),
    ("your", "you're"), ("you're", "your"), ("lose", "loose"),
    ("affect", "effect"), ("to", "too"), ("too", "to"),
]
PUNCT = [".", ",", "?", "!"]

_WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?$")


def corrupt_sentence(words, rng, rate, make_typo):
    """Inject 1..3 errors into a token list; returns corrupted list or None."""
    out = list(words)
    n_ops = rng.choice([1, 1, 1, 2, 2, 3])
    changed = False
    for _ in range(n_ops):
        if rng.random() > rate:
            continue
        kind = rng.choices(
            ["agree", "article", "prep", "confusable", "punct", "typo"],
            weights=[30, 12, 12, 12, 10, 24])[0]
        idxs = list(range(len(out)))
        rng.shuffle(idxs)
        applied = False
        if kind == "agree":
            for i in idxs:
                lw = out[i].lower()
                for a, b in AGREE:
                    if lw == a:
                        out[i] = _match_case(out[i], b)
                        applied = True
                        break
                if applied:
                    break
        elif kind == "article":
            for i in idxs:
                lw = out[i].lower()
                if lw in ("a", "an"):
                    out[i] = _match_case(out[i], "an" if lw == "a" else "a")
                    applied = True
                    break
        elif kind == "prep":
            for i in idxs:
                lw = out[i].lower()
                for a, b in PREP_SWAPS:
                    if lw == a:
                        out[i] = _match_case(out[i], b)
                        applied = True
                        break
                if applied:
                    break
        elif kind == "confusable":
            for i in idxs:
                lw = out[i].lower()
                for a, b in CONFUSABLES:
                    if lw == a:
                        out[i] = _match_case(out[i], b)
                        applied = True
                        break
                if applied:
                    break
        elif kind == "punct":
            pidx = [i for i in idxs if out[i] in PUNCT]
            if pidx and rng.random() < 0.5:
                out.pop(pidx[0])
                applied = True
            else:
                widx = [i for i in idxs if _WORD_RE.match(out[i]) and len(out[i]) > 2]
                if widx:
                    i = widx[0]
                    out.insert(i + 1, rng.choice(PUNCT))
                    applied = True
        elif kind == "typo":
            for i in idxs:
                w = out[i]
                if len(w) >= 4 and w.isalpha() and w.islower():
                    t = make_typo(rng, w, "en")
                    if t and t != w:
                        out[i] = t
                        applied = True
                        break
                elif len(w) >= 4 and w.isalpha() and w[0].isupper() and w[1:].islower():
                    t = make_typo(rng, w.lower(), "en")
                    if t and t != w.lower():
                        out[i] = t.capitalize()
                        applied = True
                        break
        changed = changed or applied
    if not changed or not out:
        return None
    return out


def _match_case(orig, repl):
    if orig[:1].isupper():
        return repl.capitalize()
    return repl


def cmd_synthetic(args):
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "eval"))
    from noise import make_typo  # noqa: E402

    import numpy as np
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    # reservoir-free: read candidate lines, sample by stride
    with open(args.clean, encoding="utf-8") as f:
        lines = [l.strip() for l in f]
    lines = [l for l in lines if 5 <= len(l.split()) <= 40]
    rng.shuffle(lines)
    n = 0
    tried = 0
    with open(args.out_sources, "w", encoding="utf-8") as fs, \
            open(args.out_gold, "w", encoding="utf-8") as fg:
        for line in lines:
            if n >= args.n:
                break
            tried += 1
            words = line.split()
            cor = corrupt_sentence(words, rng, args.rate,
                                   lambda _r, w, lang: make_typo(nrng, w, lang))
            if cor is None:
                continue
            fs.write(" ".join(cor) + "\n")
            fg.write(" ".join(words) + "\n")
            n += 1
    print(json.dumps({"clean": args.clean, "pairs": n, "tried": tried,
                      "seed": args.seed, "rate": args.rate}))


def _m2_blocks(path):
    blocks = []
    cur = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                if cur:
                    blocks.append(cur)
                    cur = []
            else:
                cur.append(line)
    if cur:
        blocks.append(cur)
    return blocks


def cmd_sample(args):
    """Deterministic line-subset of a (sources, gold, m2) triple.

    The m2 is subset by block (one block per sentence, same order as the
    sources/gold lines written by `wi`), so trace lines stay aligned with
    m2 sentences for official scoring.
    """
    src = [l.rstrip("\n") for l in open(args.sources, encoding="utf-8")]
    gold = [l.rstrip("\n") for l in open(args.gold, encoding="utf-8")]
    blocks = _m2_blocks(args.m2)
    if not (len(src) == len(gold) == len(blocks)):
        raise SystemExit(f"unaligned inputs: {len(src)} src, {len(gold)} gold, "
                         f"{len(blocks)} m2 blocks")
    rng = random.Random(args.seed)
    idx = sorted(rng.sample(range(len(src)), min(args.n, len(src))))
    with open(args.out_sources, "w", encoding="utf-8") as fs, \
            open(args.out_gold, "w", encoding="utf-8") as fg, \
            open(args.out_m2, "w", encoding="utf-8") as fm:
        for i in idx:
            fs.write(src[i] + "\n")
            fg.write(gold[i] + "\n")
            fm.write("".join(blocks[i]))
            fm.write("\n")
    with open(args.out_indices, "w") as f:
        json.dump({"seed": args.seed, "n": len(idx), "indices": idx}, f)
    print(json.dumps({"sampled": len(idx), "of": len(src), "seed": args.seed}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wi")
    w.add_argument("m2")
    w.add_argument("out_sources")
    w.add_argument("out_gold")
    s = sub.add_parser("synthetic")
    s.add_argument("clean")
    s.add_argument("out_sources")
    s.add_argument("out_gold")
    s.add_argument("--n", type=int, default=20000)
    s.add_argument("--rate", type=float, default=0.8)
    s.add_argument("--seed", type=int, default=20261230)
    p = sub.add_parser("sample")
    p.add_argument("sources")
    p.add_argument("gold")
    p.add_argument("m2")
    p.add_argument("out_sources")
    p.add_argument("out_gold")
    p.add_argument("out_m2")
    p.add_argument("out_indices")
    p.add_argument("--n", type=int, default=12000)
    p.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()
    if args.cmd == "wi":
        cmd_wi(args)
    elif args.cmd == "synthetic":
        cmd_synthetic(args)
    else:
        cmd_sample(args)


if __name__ == "__main__":
    main()
