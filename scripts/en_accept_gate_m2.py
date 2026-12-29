#!/usr/bin/env python3
"""Per-sentence official-M2 attribution for the en accept-gate sweep.

Replicates the NUS M2 scorer's exact alignment and annotator selection
(levenshtein.batch_multi_pre_rec_f1) while recording per-sentence
(correct, proposed, gold) counts, so a sentence-level accept gate can be
swept with the official instrument without re-running the scorer CLI
per threshold.

The levenshtein/Tokenizer modules are imported from a local m2scorer
checkout (--m2-dir or the M2SCORER_DIR env; defaults to
/code/data/m2scorer under HF Jobs, or
~/.cache/kotoshu-gec/conll14_gate/m2scorer locally).
"""
from __future__ import annotations

import json
import os
import sys

DEFAULT_M2_DIR = os.environ.get(
    "M2SCORER_DIR",
    "/code/data/m2scorer/scripts" if os.path.isdir("/code/data/m2scorer/scripts")
    else os.path.expanduser("~/.cache/kotoshu-gec/conll14_gate/m2scorer"),
)

_LEV = None


def lev(m2_dir=None):
    global _LEV
    if _LEV is None:
        d = m2_dir or DEFAULT_M2_DIR
        if d not in sys.path:
            sys.path.insert(0, d)
        import levenshtein  # noqa: E402
        _LEV = levenshtein
    return _LEV


def parse_m2(path):
    """m2 blocks -> (sources, gold_edits) exactly like m2scorer.load_annotation."""
    source_sentences = []
    gold_edits = []
    with open(path, encoding="utf-8") as f:
        puffer = f.read()
    # mirror m2scorer.util.paragraphs: blocks separated by blank lines
    blocks = []
    cur = []
    for line in puffer.splitlines(True):
        if line.strip() == "":
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append(cur)
    for item in blocks:
        item = [l.rstrip("\r\n") for l in item]
        sentence = [line[2:].strip() for line in item if line.startswith("S ")]
        assert sentence != []
        annotations = {}
        for line in item[1:]:
            if line.startswith("I ") or line.startswith("S "):
                continue
            assert line.startswith("A "), line
            line = line[2:]
            fields = line.split("|||")
            start_offset = int(fields[0].split()[0])
            end_offset = int(fields[0].split()[1])
            etype = fields[1]
            if etype == "noop":
                start_offset = -1
                end_offset = -1
            corrections = [c.strip() if c != "-NONE-" else ""
                           for c in fields[2].split("||")]
            original = " ".join(" ".join(sentence).split()[start_offset:end_offset])
            annotator = int(fields[5])
            annotations.setdefault(annotator, []).append(
                (start_offset, end_offset, original, corrections))
        tok_offset = 0
        for this_sentence in sentence:
            tok_offset += len(this_sentence.split())
            source_sentences.append(this_sentence)
            this_edits = {}
            for annotator, annotation in annotations.items():
                this_edits[annotator] = [
                    edit for edit in annotation
                    if edit[0] <= tok_offset and edit[1] <= tok_offset
                    and edit[0] >= 0 and edit[1] >= 0]
            if len(this_edits) == 0:
                this_edits[0] = []
            gold_edits.append(this_edits)
    return source_sentences, gold_edits


def per_sentence_stats(candidates, sources, gold_edits,
                       max_unchanged_words=2, beta=0.5,
                       ignore_whitespace_casing=False, m2_dir=None):
    """[(correct, proposed, gold)] per sentence, official annotator choice."""
    lv = lev(m2_dir)
    assert len(candidates) == len(sources) == len(gold_edits)
    stat_correct = 0.0
    stat_proposed = 0.0
    stat_gold = 0.0
    out = []
    sqbeta = beta * beta
    for candidate, source, golds_set in zip(candidates, sources, gold_edits):
        candidate_tok = candidate.split()
        source_tok = source.split()
        if candidate_tok == source_tok:
            # no system edits -> empty edit sequence for every annotator
            per_ann = {ann: ([], []) for ann in golds_set}
        else:
            lmatrix1, backpointers1 = lv.levenshtein_matrix(source_tok, candidate_tok, 1, 1, 1)
            lmatrix2, backpointers2 = lv.levenshtein_matrix(source_tok, candidate_tok, 1, 1, 2)
            V1, E1, dist1, edits1 = lv.edit_graph(lmatrix1, backpointers1)
            V2, E2, dist2, edits2 = lv.edit_graph(lmatrix2, backpointers2)
            V, E, dist, edits = lv.merge_graph(V1, V2, E1, E2, dist1, dist2, edits1, edits2)
            V, E, dist, edits = lv.transitive_arcs(V, E, dist, edits, max_unchanged_words)
            per_ann = {}
            for annotator, gold in golds_set.items():
                localdist = lv.set_weights(E, dist, edits, gold)
                editSeq = lv.best_edit_seq_bf(V, E, localdist, edits)
                if ignore_whitespace_casing:
                    editSeq = [x for x in editSeq
                               if not lv.equals_ignore_whitespace_casing(x[2], x[3])]
                correct = lv.matchSeq(editSeq, gold, ignore_whitespace_casing)
                per_ann[annotator] = (correct, editSeq)
        chosen_ann = -1
        f1_max = -1.0
        argmax_correct = 0.0
        argmax_proposed = 0.0
        argmax_gold = 0.0
        max_stat_correct = -1.0
        min_stat_proposed = float("inf")
        min_stat_gold = float("inf")
        for annotator, gold in golds_set.items():
            correct, editSeq = per_ann[annotator]
            stat_correct_local = stat_correct + len(correct)
            stat_proposed_local = stat_proposed + len(editSeq)
            stat_gold_local = stat_gold + len(gold)
            f1_local = lv.comp_f1(stat_correct_local, stat_proposed_local,
                                  stat_gold_local, beta)
            if f1_max < f1_local or \
                (f1_max == f1_local and max_stat_correct < stat_correct_local) or \
                (f1_max == f1_local and max_stat_correct == stat_correct_local and
                 min_stat_proposed + sqbeta * min_stat_gold >
                 stat_proposed_local + sqbeta * stat_gold_local):
                chosen_ann = annotator
                f1_max = f1_local
                max_stat_correct = stat_correct_local
                min_stat_proposed = stat_proposed_local
                min_stat_gold = stat_gold_local
                argmax_correct = len(correct)
                argmax_proposed = len(editSeq)
                argmax_gold = len(gold)
        stat_correct += argmax_correct
        stat_proposed += argmax_proposed
        stat_gold += argmax_gold
        out.append((int(argmax_correct), int(argmax_proposed), int(argmax_gold)))
    return out


def annotator_stats(candidates, sources, gold_edits,
                    max_unchanged_words=2,
                    ignore_whitespace_casing=False, m2_dir=None):
    """Per sentence and annotator: {ann: (correct, proposed, gold)}.

    The alignment and per-annotator edit-sequence extraction are the
    official M2 ones; the annotator *choice* is deferred so a sentence
    mask (accept gate) can replay the exact cumulative selection cheaply.
    """
    lv = lev(m2_dir)
    assert len(candidates) == len(sources) == len(gold_edits)
    out = []
    for candidate, source, golds_set in zip(candidates, sources, gold_edits):
        candidate_tok = candidate.split()
        source_tok = source.split()
        per_ann = {}
        if candidate_tok == source_tok:
            for ann, gold in golds_set.items():
                per_ann[ann] = (0, 0, len(gold))
        else:
            lmatrix1, backpointers1 = lv.levenshtein_matrix(source_tok, candidate_tok, 1, 1, 1)
            lmatrix2, backpointers2 = lv.levenshtein_matrix(source_tok, candidate_tok, 1, 1, 2)
            V1, E1, dist1, edits1 = lv.edit_graph(lmatrix1, backpointers1)
            V2, E2, dist2, edits2 = lv.edit_graph(lmatrix2, backpointers2)
            V, E, dist, edits = lv.merge_graph(V1, V2, E1, E2, dist1, dist2, edits1, edits2)
            V, E, dist, edits = lv.transitive_arcs(V, E, dist, edits, max_unchanged_words)
            for ann, gold in golds_set.items():
                localdist = lv.set_weights(E, dist, edits, gold)
                editSeq = lv.best_edit_seq_bf(V, E, localdist, edits)
                if ignore_whitespace_casing:
                    editSeq = [x for x in editSeq
                               if not lv.equals_ignore_whitespace_casing(x[2], x[3])]
                correct = lv.matchSeq(editSeq, gold, ignore_whitespace_casing)
                per_ann[ann] = (len(correct), len(editSeq), len(gold))
        out.append(per_ann)
    return out


def summarize_mask(per_ann, accepted_mask, beta=0.5, m2_dir=None):
    """Exact m2scorer totals for a sentence-level accept mask.

    Replays the official cumulative annotator selection over
    annotator_stats(); a rejected sentence reverts to its source
    (0 correct, 0 proposed, gold unchanged).
    """
    lv = lev(m2_dir)
    sqbeta = beta * beta
    stat_correct = 0.0
    stat_proposed = 0.0
    stat_gold = 0.0
    for pa, acc in zip(per_ann, accepted_mask):
        f1_max = -1.0
        argmax_correct = 0.0
        argmax_proposed = 0.0
        argmax_gold = 0.0
        max_stat_correct = -1.0
        min_stat_proposed = float("inf")
        min_stat_gold = float("inf")
        for ann, (c, p, g) in pa.items():
            if not acc:
                c, p = 0, 0
            sc = stat_correct + c
            sp = stat_proposed + p
            sg = stat_gold + g
            f1_local = lv.comp_f1(sc, sp, sg, beta)
            if f1_max < f1_local or \
                (f1_max == f1_local and max_stat_correct < sc) or \
                (f1_max == f1_local and max_stat_correct == sc and
                 min_stat_proposed + sqbeta * min_stat_gold > sp + sqbeta * sg):
                f1_max = f1_local
                max_stat_correct = sc
                min_stat_proposed = sp
                min_stat_gold = sg
                argmax_correct = c
                argmax_proposed = p
                argmax_gold = g
        stat_correct += argmax_correct
        stat_proposed += argmax_proposed
        stat_gold += argmax_gold
    prec = stat_correct / stat_proposed if stat_proposed else 1.0
    rec = stat_correct / stat_gold if stat_gold else 1.0
    f = ((1 + beta * beta) * prec * rec / (beta * beta * prec + rec)
         if (beta * beta * prec + rec) > 0 else 0.0)
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f05": round(f, 4), "tp": int(stat_correct),
            "proposed": int(stat_proposed), "gold": int(stat_gold)}


def summarize(stats, beta=0.5):
    c = sum(s[0] for s in stats)
    p = sum(s[1] for s in stats)
    g = sum(s[2] for s in stats)
    prec = c / p if p else 1.0
    rec = c / g if g else 1.0
    f = ((1 + beta * beta) * prec * rec / (beta * beta * prec + rec)
         if (beta * beta * prec + rec) > 0 else 0.0)
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f05": round(f, 4), "tp": c, "proposed": p, "gold": g}


def m2_from_pairs(sources, targets):
    """Build an M2 gold file from line-aligned (source, target) token lists."""
    from difflib import SequenceMatcher
    out = []
    for src, tgt in zip(sources, targets):
        st = src.split()
        tt = tgt.split()
        out.append("S " + " ".join(st) + "\n")
        sm = SequenceMatcher(None, st, tt, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            rep = " ".join(tt[j1:j2])
            if tag == "insert":
                # M2 insertion: zero-width span before source token i1
                out.append(f"A {i1} {i1}|||UNK|||{rep}|||REQUIRED|||-NONE-|||0\n")
            elif tag == "delete":
                out.append(f"A {i1} {i2}|||UNK||||||REQUIRED|||-NONE-|||0\n")
            else:
                out.append(f"A {i1} {i2}|||UNK|||{rep}|||REQUIRED|||-NONE-|||0\n")
        out.append("\n")
    return "".join(out)


if __name__ == "__main__":
    # CLI: print official summary + per-sentence stats for system vs m2
    system_file, gold_file = sys.argv[1], sys.argv[2]
    with open(system_file, encoding="utf-8") as f:
        cands = [l.strip() for l in f]
    srcs, gold = parse_m2(gold_file)
    assert len(cands) == len(srcs), (len(cands), len(srcs))
    stats = per_sentence_stats(cands, srcs, gold)
    print(json.dumps({"summary": summarize(stats), "n": len(stats)}))
