#!/usr/bin/env python3
"""Real-learner gap diagnosis: tagger-alphabet ceiling on public
real-learner GEC benchmarks (kotoshu/kotoshu#482).

For each frozen test set this script
  1. rebuilds the serving tokens the shipped tagger sees
     (zh: ZhSegmenter segments, ko/uk: whitespace eojeol),
  2. aligns them to the gold target with the GECToR operation set
     (KEEP / REPLACE / APPEND / DELETE / MERGE) — every non-KEEP
     step is one gold token-level edit,
  3. checks each edit against the artifact's CLOSED label alphabet
     (labels.json) under the decoder's exact semantics (<= ROUNDS
     rounds, one label per token per round),
  4. builds the ORACLE outputs (every expressible edit made perfectly,
     every inexpressible edit left untouched) and scores them with the
     same scorer and frozen gold as the published number.

Ceilings reported per benchmark and artifact:
  open      every edit applied (operation alphabet with unrestricted
            label values) — the ceiling of the architecture + serving
            tokenisation alone
  closed    only edits expressible by the shipped artifact's labels
  measured  the frozen published decode, re-scored by the same scorer

Usage:
  python3 scripts/real_learner_gaps.py gold-score --bench nacgec \
      --bench-dir ~/.cache/kotoshu-gec/gaps/bench \
      --artifact cjk-v11-r3=$ART/cjk-v11-r3/labels.json \
      --out eval/reports/real-learner-gaps.nacgec.json

  python3 scripts/real_learner_gaps.py uagec \
      --bench-dir ~/.cache/kotoshu-gec/gaps/bench \
      --artifact deberta-uk=$ART/deberta-uk/labels.json \
      --out eval/reports/real-learner-gaps.uagec.json
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "real_learner"))
from alphabet import (Alphabet, token_atoms, emit_text, slot_chain,  # noqa: E402
                      merge_chain, delete_run_reachable)
from chunk_align import gold_chunks, token_spans_in_atoms, build_regions

ROUNDS = 4  # every published real-learner decode used ROUNDS=4
WORKDIR = os.environ.get(
    "GAPS_WORKDIR", os.path.expanduser("~/.cache/kotoshu-gec/gaps/out/tmp"))


def is_cjk_norm(line):
    """gold_score._norm's branch test (verbatim from factory/gold_score.py)."""
    cjk = sum(1 for ch in line
              if "\u4e00" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af"
              or "\u3040" <= ch <= "\u30ff")
    return cjk >= 0.3 * max(1, len(line))


def load_labels(path):
    obj = json.load(open(path, encoding="utf-8"))
    if isinstance(obj, dict):
        # labels.json maps id -> label; iterate in numeric id order for
        # determinism (the file is an object with "0".."N" keys)
        return [obj[k] for k in sorted(obj, key=lambda x: int(x))]
    return list(obj)


def run_scorer(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"scorer failed: {' '.join(cmd)}\n{out.stderr[-2000:]}")
    return out.stdout


# ---------------------------------------------------------------- gold_score

def tokenize_pairs(bench, bench_dir, pairs, zh_dict):
    if bench == "nacgec":
        from zhseg import ZhSegmenter
        seg = ZhSegmenter(zh_dict)
        return [seg.segment(corrupted) for corrupted, _ in pairs], "zh_segmenter"
    if bench == "korlang8":
        return [corrupted.split() for corrupted, _ in pairs], "whitespace"
    raise SystemExit(f"unknown bench {bench}")


def region_kind(reg, chunks, tokens, TA, mode):
    """Label-type requirement of one token region under the decoder."""
    idxs = reg["idxs"]
    T = tuple(reg["target"])
    first = TA[idxs[0]]
    if not T:
        return "delete"
    ins = [chunks[k] for k in reg.get("chunks", []) if chunks[k]["a"] == chunks[k]["b"]]
    if len(idxs) == 1:
        if ins:
            if any(ch["a"] == 0 for ch in ins):
                return "insert_initial"
            return "insert_medial_or_end"
        if reg.get("inserted_after"):
            return "insert_medial_or_end"
        return "replace"
    if ins and not any(chunks[k]["a"] < chunks[k]["b"] for k in reg.get("chunks", [])):
        return "insert_initial" if any(ch["a"] == 0 for ch in ins) else "insert_medial_or_end"
    return "multi_token_rewrite"


def region_reachable(reg, tokens, TA, kept, A, rounds):
    idxs = reg["idxs"]
    T = tuple(reg["target"])
    if not T:
        return delete_run_reachable(idxs[0], idxs[-1], TA, kept, A, rounds)
    if len(idxs) == 1:
        return slot_chain(TA[idxs[0]], T, A, rounds)
    m, n = len(idxs), len(T)
    reach = [[False] * (n + 1) for _ in range(m + 1)]
    reach[0][0] = True
    for k in range(m):
        i = idxs[k]
        for j in range(n + 1):
            if not reach[k][j]:
                continue
            S = TA[i]
            for kk in range(j + 1, n + 1):
                if reach[k + 1][kk]:
                    continue
                ok, _ = slot_chain(S, T[j:kk], A, rounds)
                if ok:
                    reach[k + 1][kk] = True
            # token i vanishes: $DELETE, or a $MERGE_<kept neighbour> absorbing it
            if A.has_delete:
                reach[k + 1][j] = True
            else:
                left = i > 0 and kept[i - 1] and TA[i - 1] in A.mrg
                right = i + 1 < len(TA) and kept[i + 1] and TA[i + 1] in A.mrg
                if left or right:
                    reach[k + 1][j] = True
            if k + 1 < m and A.mrg:
                for kk in range(j + 1, n + 1):
                    if reach[k + 2][kk]:
                        continue
                    ok, _ = merge_chain(T[j:kk], A, rounds)
                    if ok:
                        reach[k + 2][kk] = True
    return reach[m][n], ("partition" if reach[m][n] else None)


def analyze_gold_score(args):
    os.makedirs(WORKDIR, exist_ok=True)
    bench_dir = args.bench_dir
    if args.bench == "nacgec":
        gold_tsv = os.path.join(bench_dir, "nacgec", "nacgec_gold.tsv")
        decoded_path = os.path.join(bench_dir, "nacgec", "nacgec_cjk_v11_decoded.txt")
        pairs = []
        for line in open(gold_tsv, encoding="utf-8"):
            if not line.strip():
                continue
            a, b = line.rstrip("\n").split("\t")
            pairs.append((a, b))
    elif args.bench == "korlang8":
        gold_tsv = os.path.join(bench_dir, "kor_lang8", "kor_lang8.txt")
        decoded_path = os.path.join(bench_dir, "kor_lang8", "kor_lang8_v11_decoded.txt")
        pairs = [l.rstrip("\n").split("\t") for l in
                 open(gold_tsv, encoding="utf-8") if l.strip()]
    else:
        raise SystemExit(f"unknown bench {args.bench}")
    gold_score_py = os.path.join(bench_dir, "gold_score.py")
    decoded = [l.rstrip("\n") for l in open(decoded_path, encoding="utf-8")]
    assert len(decoded) == len(pairs), (len(decoded), len(pairs))
    token_lists, tok_name = tokenize_pairs(args.bench, bench_dir, pairs, args.zh_dict)
    if args.bench == "nacgec":
        from zhseg import ZhSegmenter
        seg = ZhSegmenter(args.zh_dict)
        tgt_word_lists = [set(seg.segment(clean)) for _, clean in pairs]
    else:
        tgt_word_lists = [set(clean.split()) for _, clean in pairs]

    # ---- prepare once (label-independent)
    prepared = []
    tag_counts = collections.Counter()
    shape_counts = collections.Counter()
    no_token = 0
    dropped_char_lines = 0
    mixed_norm = 0
    for idx, (corrupted, clean) in enumerate(pairs):
        tokens = token_lists[idx]
        mode = "char" if is_cjk_norm(clean) else "word"
        if is_cjk_norm(corrupted) != is_cjk_norm(clean):
            mixed_norm += 1
        src_atoms = list(corrupted.replace(" ", "")) if mode == "char" \
            else corrupted.split()
        tgt_atoms = list(clean.replace(" ", "")) if mode == "char" else clean.split()
        if mode == "char" and "".join(tokens) != "".join(src_atoms):
            dropped_char_lines += 1
        chunks = gold_chunks(src_atoms, tgt_atoms)
        spans = token_spans_in_atoms(tokens, src_atoms, mode) if tokens else []
        regions, drop_regions = ([], [])
        if tokens:
            regions, drop_regions = build_regions(tokens, src_atoms, tgt_atoms,
                                                  chunks, mode, spans)
        for ch in chunks:
            tag_counts[ch["tag"]] += 1
            shape_counts[ch["shape"]] += 1
            if ch["shape"] == "no_token":
                no_token += 1
        # words of the target sentence, for the real-word flag
        tgt_words = tgt_word_lists[idx]
        prepared.append((corrupted, tokens, mode, src_atoms, regions, chunks, tgt_words))

    report = {
        "bench": args.bench,
        "sentences": len(pairs),
        "serving_tokenization": tok_name,
        "scorer": "factory/gold_score.py (frozen copy): span-overlap F0.5",
        "decode": "ROUNDS=4, MIN_CONFIDENCE=0.5 (recorded eval default)",
        "rounds": ROUNDS,
        "gold_tsv_sha256": sha256(gold_tsv),
        "decoded_sha256": sha256(decoded_path),
        "gold_edits_scorer_frame": {
            "total": sum(tag_counts.values()),
            "by_tag": dict(tag_counts),
            "insertion_share": round(tag_counts["insert"] / max(1, sum(tag_counts.values())), 4),
            "note": "gold_score matches a system edit to a gold edit by span overlap; "
                    "a zero-length (insertion) span never overlaps, so insertion gold "
                    "edits can neither be credited nor penalised as matches",
        },
        "gold_edit_shapes_under_serving_tokenization": dict(shape_counts),
        "special": {
            "mixed_norm_lines": mixed_norm,
            "lines_where_serving_tokens_dropped_source_chars": dropped_char_lines,
            "gold_edits_on_dropped_chars": no_token,
        },
        "artifacts": {},
    }
    with tempfile.TemporaryDirectory(dir=WORKDIR) as td:
        report["measured_baseline"] = json.loads(run_scorer(
            [sys.executable, gold_score_py, gold_tsv,
             _dump(td, "baseline.txt", decoded)]))
        # identity decode through the serving path (no label fires)
        ident = [" ".join(p[1]) if p[1] else p[0] for p in prepared]
        report["identity_through_serving_path"] = json.loads(run_scorer(
            [sys.executable, gold_score_py, gold_tsv,
             _dump(td, "identity.txt", ident)]))

    for spec in args.artifact:
        name, labels_path = spec.split("=", 1)
        labels = load_labels(labels_path)
        A = {m: Alphabet(labels, m) for m in ("char", "word")}
        stats = collections.Counter()
        by_kind = collections.defaultdict(collections.Counter)
        routes = collections.Counter()
        realword = collections.Counter()
        open_lines, closed_lines = [], []
        for corrupted, tokens, mode, src_atoms, regions, chunks, tgt_words in prepared:
            if not tokens:
                open_lines.append(corrupted)
                closed_lines.append(corrupted)
                stats["empty_source"] += 1
                continue
            TA = [token_atoms(t, mode) for t in tokens]
            in_region = set()
            for reg in regions:
                for i in reg["idxs"]:
                    in_region.add(i)
            kept = [i not in in_region for i in range(len(tokens))]
            open_toks, closed_toks = [], []
            pos = 0
            for reg in regions:
                i0 = reg["idxs"][0]
                while pos < i0:
                    open_toks.append(tokens[pos])
                    closed_toks.append(tokens[pos])
                    pos += 1
                kind = region_kind(reg, chunks, tokens, TA, mode)
                reach, route = region_reachable(reg, tokens, TA, kept, A[mode], ROUNDS)
                stats["regions"] += 1
                by_kind[kind]["total"] += 1
                routes[route or "inexpressible"] += 1
                if kind == "replace":
                    ttext = emit_text(reg["target"], mode)
                    is_real = ttext in tgt_words
                    realword["real_word" if is_real else "non_word_target"] += 1
                    if reach:
                        realword[("real_word" if is_real else "non_word_target")
                                 + "_expressible"] += 1
                if reach:
                    stats["expressible"] += 1
                    by_kind[kind]["expressible"] += 1
                else:
                    stats["inexpressible"] += 1
                    by_kind[kind]["inexpressible"] += 1
                # open oracle: every region realises its target
                open_toks.extend(emit_tokens(reg["target"], mode))
                if reach:
                    closed_toks.extend(emit_tokens(reg["target"], mode))
                else:
                    closed_toks.extend(tokens[i] for i in reg["idxs"])
                pos = reg["idxs"][-1] + 1
            while pos < len(tokens):
                open_toks.append(tokens[pos])
                closed_toks.append(tokens[pos])
                pos += 1
            open_lines.append(" ".join(open_toks))
            closed_lines.append(" ".join(closed_toks))

        with tempfile.TemporaryDirectory(dir=WORKDIR) as td:
            open_s = json.loads(run_scorer(
                [sys.executable, gold_score_py, gold_tsv,
                 _dump(td, "open.txt", open_lines)]))
            closed_s = json.loads(run_scorer(
                [sys.executable, gold_score_py, gold_tsv,
                 _dump(td, "closed.txt", closed_lines)]))
        report["artifacts"][name] = {
            "labels_sha256": sha256(labels_path),
            "alphabet": A["char"].summary(),
            "token_regions": stats["regions"],
            "expressible_regions": stats["expressible"],
            "inexpressible_regions": stats["inexpressible"],
            "expressible_fraction": round(
                stats["expressible"] / max(1, stats["regions"]), 4),
            "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
            "routes": dict(routes),
            "replace_targets": dict(realword),
            "ceiling_open": open_s,
            "ceiling_closed": closed_s,
        }
        if args.keep:
            os.makedirs(os.path.dirname(args.keep) or ".", exist_ok=True)
            with open(f"{args.keep}.{name}.open.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(open_lines) + "\n")
            with open(f"{args.keep}.{name}.closed.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(closed_lines) + "\n")
    return report


def emit_tokens(atoms, mode):
    if not atoms:
        return []
    if mode == "char":
        return ["".join(atoms)]
    return list(atoms)


def _dump(td, name, lines):
    p = os.path.join(td, name)
    with open(p, "w", encoding="utf-8") as f:
        for l in lines:
            f.write(l + "\n")
    return p


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------- UA-GEC

def load_m2(path):
    """Verbatim logic of m2scorer's load_annotation (data/m2scorer/m2scorer)."""
    sys.path.insert(0, os.path.join(os.path.dirname(path), "..", "m2scorer", "scripts"))
    puffer = open(path, encoding="utf-8").read()
    # m2scorer.util.paragraphs: split on blank lines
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
    source_sentences = []
    gold_edits = []
    for item in blocks:
        sentence = [line[2:].strip() for line in item if line.startswith("S ")]
        if not sentence:
            continue
        annotations = {}
        for line in item[1:]:
            if line.startswith("I ") or line.startswith("S "):
                continue
            if not line.startswith("A "):
                continue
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
                    e for e in annotation
                    if e[0] <= tok_offset and e[1] <= tok_offset
                    and e[0] >= 0 and e[1] >= 0]
            if not this_edits:
                this_edits[0] = []
            gold_edits.append(this_edits)
    return source_sentences, gold_edits


def _corr_tokens(edit):
    corr = edit[3]
    text = corr[0] if isinstance(corr, list) else corr
    return text.split() if text else []


def _edit_shape(src_tokens, edit):
    start, end, _orig, corr = edit
    T = _corr_tokens(edit)
    S = src_tokens[start:end]
    m, n = len(S), len(T)
    if m == 0:
        return "insert_initial" if start == 0 else "insert_medial"
    if n == 0:
        return "delete"
    if m == 1 and n == 1:
        return "replace_1to1"
    if m == 1 and n > 1:
        return "split_or_multi_insert"
    if m == 2 and n == 1:
        return "merge"
    if sorted(S) == sorted(T) and S != T:
        return "reorder"
    return "replace_m_to_n"


def _edit_reachable(src_tokens, TA, kept, edit, A, rounds):
    start, end, _orig, corr = edit
    T = tuple(_corr_tokens(edit))
    m = end - start
    if m == 0:
        # insertion at gap `start`
        if start == 0:
            if not src_tokens:
                return False, None
            return slot_chain(TA[0], T + TA[0], A, rounds)
        anchor = start - 1
        if not kept[anchor]:
            return False, "anchor_edited"
        return slot_chain(TA[anchor], TA[anchor] + T, A, rounds)
    if not T:
        return delete_run_reachable(start, end - 1, TA, kept, A, rounds)
    # 1..m source tokens -> T target tokens: partition DP
    S = TA[start:end]
    n = len(T)
    reach = [[False] * (n + 1) for _ in range(m + 1)]
    reach[0][0] = True
    for i in range(m):
        for j in range(n + 1):
            if not reach[i][j]:
                continue
            for k in range(j + 1, n + 1):
                if not reach[i + 1][k]:
                    ok, _ = slot_chain(S[i], T[j:k], A, rounds)
                    if ok:
                        reach[i + 1][k] = True
            if A.has_delete or (i > 0 and S[i - 1] in A.mrg) or \
                    (i + 1 < m and S[i + 1] in A.mrg):
                reach[i + 1][j] = True
            if i + 1 < m and A.mrg:
                for k in range(j + 1, n + 1):
                    if not reach[i + 2][k]:
                        ok, _ = merge_chain(T[j:k], A, rounds)
                        if ok:
                            reach[i + 2][k] = True
    return reach[m][n], ("partition" if reach[m][n] else None)


def apply_edits(tokens, edits):
    """Apply non-overlapping (start,end,_,corr) edits; return token list."""
    eds = sorted(edits, key=lambda e: (e[0], e[1]))
    res = []
    pos = 0
    eidx = 0
    while pos <= len(tokens) and eidx < len(eds):
        e = eds[eidx]
        if e[0] < pos:
            # overlapping edit: cannot apply after an earlier one
            eidx += 1
            continue
        while eidx < len(eds) and eds[eidx][0] == pos and eds[eidx][1] == pos:
            res.extend(_corr_tokens(eds[eidx]))
            eidx += 1
        if eidx >= len(eds):
            break
        e = eds[eidx]
        if e[0] == pos and e[1] > pos:
            res.extend(_corr_tokens(e))
            pos = e[1]
            eidx += 1
            continue
        res.append(tokens[pos])
        pos += 1
    while pos < len(tokens):
        res.append(tokens[pos])
        pos += 1
    while eidx < len(eds):
        # trailing insertion at end
        e = eds[eidx]
        if e[0] == len(tokens) and e[1] == e[0]:
            res.extend(_corr_tokens(e))
        eidx += 1
    return res


def analyze_uagec(args):
    os.makedirs(WORKDIR, exist_ok=True)
    bench_dir = args.bench_dir
    m2path = os.path.join(bench_dir, "ua-gec", "ua_gec_test.m2")
    decoded_path = os.path.join(bench_dir, "ua-gec", "ua_gec_grammar_uk_decoded.txt")
    m2scorer = os.path.join(bench_dir, "m2scorer", "scripts", "m2scorer.py")
    sources, gold_edits = load_m2(m2path)
    decoded = [l.rstrip("\n") for l in open(decoded_path, encoding="utf-8")]
    assert len(sources) == len(decoded), (len(sources), len(decoded))

    def m2_score(lines):
        with tempfile.TemporaryDirectory(dir=WORKDIR) as td:
            p = _dump(td, "sys.txt", lines)
            out = run_scorer([sys.executable, m2scorer, "--max_unchanged_words", "2",
                              p, m2path])
        vals = {}
        for line in out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip()
                try:
                    vals[k] = float(v.strip())
                except ValueError:
                    pass
        return {"precision": vals.get("Precision"),
                "recall": vals.get("Recall"),
                "f0.5": vals.get("F_0.5"), "raw": out.strip()}

    report = {
        "bench": "uagec",
        "sentences": len(sources),
        "serving_tokenization": "whitespace (the M2 source lines)",
        "scorer": "official m2scorer (NUS, max_unchanged_words=2, beta=0.5)",
        "decode": "ROUNDS=4, MIN_CONFIDENCE=0.5 (recorded eval default)",
        "rounds": ROUNDS,
        "m2_sha256": sha256(m2path),
        "decoded_sha256": sha256(decoded_path),
        "measured_baseline": None if args.no_score else m2_score(decoded),
        "artifacts": {},
    }

    for spec in args.artifact:
        name, labels_path = spec.split("=", 1)
        labels = load_labels(labels_path)
        A = Alphabet(labels, "word")
        stats = collections.Counter()
        by_ann = {0: collections.Counter(), 1: collections.Counter()}
        by_shape = {0: collections.defaultdict(collections.Counter),
                    1: collections.defaultdict(collections.Counter)}
        open_lines = {0: [], 1: []}
        closed_lines = {0: [], 1: []}
        for si, (sent, golds_set) in enumerate(zip(sources, gold_edits)):
            tokens = sent.split()
            TA = [token_atoms(t, "word") for t in tokens]
            for ann in (0, 1):
                edits = golds_set.get(ann, [])
                # dedupe accidental exact duplicates
                seen = set()
                clean_edits = []
                for e in edits:
                    key = (e[0], e[1], e[2], tuple(e[3]))
                    if key in seen:
                        continue
                    seen.add(key)
                    clean_edits.append(e)
                kept = [True] * len(tokens)
                for e in clean_edits:
                    for t in range(e[0], e[1]):
                        kept[t] = False
                open_ed, closed_ed = [], []
                for e in clean_edits:
                    if e[0] < 0:
                        continue
                    shape = _edit_shape(tokens, e)
                    reach, route = _edit_reachable(tokens, TA, kept, e, A, ROUNDS)
                    stats["gold_edits"] += 1
                    by_ann[ann]["edits"] += 1
                    by_shape[ann][shape]["total"] += 1
                    if reach:
                        stats["expressible"] += 1
                        by_ann[ann]["expressible"] += 1
                        by_shape[ann][shape]["expressible"] += 1
                        closed_ed.append(e)
                    else:
                        stats["inexpressible"] += 1
                        by_ann[ann]["inexpressible"] += 1
                        by_shape[ann][shape]["inexpressible"] += 1
                    open_ed.append(e)
                open_lines[ann].append(" ".join(apply_edits(tokens, open_ed)))
                closed_lines[ann].append(" ".join(apply_edits(tokens, closed_ed)))
        ceilings = {}
        if not args.no_score:
            for ann in (0, 1):
                ceilings[f"open_annotator{ann}"] = m2_score(open_lines[ann])
                ceilings[f"closed_annotator{ann}"] = m2_score(closed_lines[ann])
        closed_keys = ["closed_annotator0", "closed_annotator1"]
        open_keys = ["open_annotator0", "open_annotator1"]
        if ceilings:
            closed_best = max(closed_keys, key=lambda k: ceilings[k]["f0.5"] or 0)
            open_best = max(open_keys, key=lambda k: ceilings[k]["f0.5"] or 0)
        else:
            closed_best = open_best = None
        report["artifacts"][name] = {
            "labels_path": labels_path,
            "alphabet": A.summary(),
            "gold_edits": stats["gold_edits"],
            "expressible": stats["expressible"],
            "inexpressible": stats["inexpressible"],
            "expressible_fraction": round(
                stats["expressible"] / max(1, stats["gold_edits"]), 4),
            "by_annotator": {str(a): dict(by_ann[a]) for a in (0, 1)},
            "by_shape": {str(a): {k: dict(v) for k, v in sorted(by_shape[a].items())}
                         for a in (0, 1)},
            "ceiling_open_best_key": open_best,
            "ceiling_open_best": ceilings.get(open_best) if open_best else None,
            "ceiling_closed_best_key": closed_best,
            "ceiling_closed_best": ceilings.get(closed_best) if closed_best else None,
            "ceilings": ceilings,
        }
        if args.keep:
            os.makedirs(os.path.dirname(args.keep) or ".", exist_ok=True)
            for tag, dct in (("open", open_lines), ("closed", closed_lines)):
                for ann in (0, 1):
                    with open(f"{args.keep}.{name}.{tag}.ann{ann}.txt", "w",
                              encoding="utf-8") as f:
                        f.write("\n".join(dct[ann]) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gold-score", "uagec"):
        p = sub.add_parser(name)
        p.add_argument("--bench", default="nacgec", choices=["nacgec", "korlang8"])
        p.add_argument("--bench-dir", required=True)
        p.add_argument("--artifact", action="append", required=True,
                       help="NAME=path/to/labels.json")
        p.add_argument("--out", required=True)
        p.add_argument("--zh-dict", default=os.environ.get(
            "ZH_DICT", os.path.expanduser(
                "~/.cache/kotoshu-gec/nacgecseg/zh_dict.txt")))
        p.add_argument("--keep", default="", help="prefix to dump oracle outputs")
        p.add_argument("--no-score", action="store_true",
                       help="write oracle outputs, defer m2scorer/gold_score")
    a = ap.parse_args()
    if a.cmd == "gold-score":
        rep = analyze_gold_score(a)
    else:
        rep = analyze_uagec(a)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
