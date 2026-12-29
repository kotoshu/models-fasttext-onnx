#!/usr/bin/env python3
"""Coverage and slate report for a confusion-table version (issue #457).

Reads a confusion table (v2 or v3) and the frozen real-word eval set, and
writes a JSON report with:

  coverage        covered instances (the true correction is in the
                  observed word's candidate slate), overall and per
                  evaluation set
  slate           candidate-slate distribution per instance
                  (mean/median/p90/p95/max + buckets)
  attribution     per confusion source: pairs, words, and the instances
                  newly covered relative to the baseline (v2) table
  pruning         pre-cap vs post-cap figures from the builder stats
                  (scripts/build_confusion_tables.py --v3 --stats-out)
  independence    the builder's inputs and a hash of the resulting pair
                  set, so the table's provenance can be checked without
                  re-running the build (the builder reads ONLY the
                  frequency vocab; the eval file is read here, for
                  measurement, and never by the builder)

This script only measures: it never writes or edits a confusion table.

Usage:
  python scripts/confusion_coverage_report.py --lang en \
      --v2 eval/confusion/en.json --v3 eval/confusion/en.v3.json \
      --eval eval/realword/en.json \
      --build-stats eval/reports/en-confusion-v3.build.json \
      --precision-sample 20 \
      --out eval/reports/en-confusion-v3.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NEW_SOURCES = ("dl3", "morph", "phonetic", "ortho", "abbrev")
ATTRIBUTION_ORDER = ("dl2", "dl3", "morph", "phonetic", "ortho", "abbrev")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_vocab(lang: str) -> dict[str, int]:
    path = REPO_ROOT / f"models/{lang}/fasttext.{lang}.vocab.json"
    return json.loads(path.read_text())["word_to_idx"]


def load_maybe_gz(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            return json.load(fh)
    return json.loads(path.read_text())


def quantile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def slate_summary(values: list[int]) -> dict:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "max": 0}
    s = sorted(values)
    buckets = Counter()
    for v in values:
        if v == 0:
            buckets["0"] += 1
        elif v <= 10:
            buckets["1-10"] += 1
        elif v <= 50:
            buckets["11-50"] += 1
        elif v <= 100:
            buckets["51-100"] += 1
        elif v <= 250:
            buckets["101-250"] += 1
        elif v <= 500:
            buckets["251-500"] += 1
        elif v <= 1000:
            buckets["501-1000"] += 1
        else:
            buckets[">1000"] += 1
    return {
        "mean": round(sum(s) / len(s), 2),
        "median": round(float(quantile(s, 0.5)), 2),
        "p90": round(float(quantile(s, 0.9)), 2),
        "p95": round(float(quantile(s, 0.95)), 2),
        "max": s[-1],
        "buckets": dict(sorted(buckets.items())),
    }


def candidates(table: dict, word: str, vocab: dict[str, int]) -> dict[str, list[str]]:
    return {w: codes for w, codes in table.get(word, {}).items()
            if w in vocab and w != word}


def evaluate(table: dict, eval_doc: dict, vocab: dict[str, int]) -> dict:
    n_instances = covered = 0
    slates: list[int] = []
    covered_slates: list[int] = []
    per_pair = []
    for pair in eval_doc["pairs"]:
        typo, correction = pair["typo"], pair["correction"]
        if typo not in vocab or correction not in vocab:
            continue
        cands = candidates(table, typo, vocab)
        n = len(pair["contexts"])
        is_covered = correction in cands
        n_instances += n
        if is_covered:
            covered += n
            covered_slates.extend([len(cands)] * n)
        slates.extend([len(cands)] * n)
        per_pair.append((typo, correction, n, is_covered, cands))
    return {
        "n_instances": n_instances,
        "covered_instances": covered,
        "coverage": round(covered / n_instances, 4) if n_instances else None,
        "slate_per_instance": slate_summary(slates),
        "slate_per_covered_instance": slate_summary(covered_slates),
        "_pairs": per_pair,
    }


def table_stats(table: dict, vocab: dict[str, int]) -> dict:
    pair_sources: Counter = Counter()
    words_by_source: dict[str, set] = defaultdict(set)
    n_pairs = 0
    deg = []
    for w, nbrs in table.items():
        deg.append(len(nbrs))
        for n, codes in nbrs.items():
            if w < n:
                n_pairs += 1
                for code in codes:
                    pair_sources[code] += 1
            for code in codes:
                words_by_source[code].add(w)
    return {
        "n_words": len(table),
        "n_pairs": n_pairs,
        "n_pairs_by_source": dict(sorted(pair_sources.items())),
        "n_words_by_source": {k: len(v) for k, v in sorted(words_by_source.items())},
        "mean_degree": round(sum(deg) / len(deg), 2) if deg else 0.0,
        "max_degree": max(deg) if deg else 0,
    }


def pair_set_sha256(table: dict) -> str:
    digest = hashlib.sha256()
    keys = []
    for a, nbrs in table.items():
        for b in nbrs:
            if a < b:
                keys.append(f"{a}\t{b}")
    for k in sorted(keys):
        digest.update(k.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def precision_sample(table: dict, v2_pairs: set[tuple[str, str]], per_source: int, seed: int) -> dict:
    rng = random.Random(seed)
    by_source: dict[str, list[tuple[str, str]]] = {s: [] for s in NEW_SOURCES}
    for a, nbrs in table.items():
        for b, codes in nbrs.items():
            if a >= b:
                continue
            if (a, b) in v2_pairs:
                continue
            for code in codes:
                if code in by_source:
                    by_source[code].append((a, b))
    out = {}
    for code, pairs in by_source.items():
        pairs.sort()
        sample = rng.sample(pairs, min(per_source, len(pairs))) if pairs else []
        out[code] = [list(p) for p in sorted(sample)]
    return {"seed": seed, "per_source": per_source,
            "new_pairs_available": {k: len(v) for k, v in by_source.items()},
            "samples": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", required=True)
    ap.add_argument("--v2", required=True)
    ap.add_argument("--v3", required=True)
    ap.add_argument("--eval", required=True, dest="eval_path")
    ap.add_argument("--build-stats", default=None)
    ap.add_argument("--precision-sample", type=int, default=0)
    ap.add_argument("--precision-labels", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    vocab = load_vocab(args.lang)
    v2_doc = load_maybe_gz(args.v2)
    v3_doc = load_maybe_gz(args.v3)
    eval_doc = load_maybe_gz(args.eval_path)
    v2_table, v3_table = v2_doc["table"], v3_doc["table"]

    v2 = evaluate(v2_table, eval_doc, vocab)
    v3 = evaluate(v3_table, eval_doc, vocab)

    # ---- per-source attribution of NEW coverage --------------------------
    v2_pairs = set()
    for a, nbrs in v2_table.items():
        for b in nbrs:
            if a < b:
                v2_pairs.add((a, b))
    new_total = 0
    old_covered = 0
    exclusive = Counter()
    any_source = Counter()
    multi = 0
    for typo, correction, n, is_covered, cands in v3["_pairs"]:
        if not is_covered:
            continue
        key = (typo, correction) if typo < correction else (correction, typo)
        if correction in candidates(v2_table, typo, vocab):
            old_covered += n
            continue
        new_total += n
        codes = v3_table[typo][correction]
        new_codes = [c for c in codes if c not in ("dl1", "kbd")]
        for c in new_codes:
            any_source[c] += n
        if len(new_codes) > 1:
            multi += n
        for c in ATTRIBUTION_ORDER:
            if c in new_codes:
                exclusive[c] += n
                break
    attribution = {
        "old_covered_instances": old_covered,
        "newly_covered_instances": new_total,
        "newly_covered_by_source_exclusive": dict(sorted(exclusive.items())),
        "newly_covered_by_source_any": dict(sorted(any_source.items())),
        "newly_covered_pairs_with_multiple_new_sources": multi,
        "attribution_rule": ("instances not covered by v2 whose correction pair in v3 "
                             "carries a new-source tag; exclusive picks the first present "
                             "in precedence " + " > ".join(ATTRIBUTION_ORDER)),
    }

    # ---- pruning report --------------------------------------------------
    pruning = None
    if args.build_stats:
        stats = json.loads(Path(args.build_stats).read_text())
        pre_deg = stats.get("pre_cap_degree", {})
        # Pre-pruning slate estimate: v2 candidates + the pre-cap degree of the
        # additive structural sources (upper bound: a pair may be counted by
        # both a new source and v2, e.g. a morph pair that is also DL<=2).
        pre_slates = []
        for pair in eval_doc["pairs"]:
            typo = pair["typo"]
            if typo not in vocab:
                continue
            base = len(candidates(v2_table, typo, vocab))
            pre_slates.extend([base + pre_deg.get(typo, 0)] * len(pair["contexts"]))
        pruning = {
            "pre_cap_pairs_by_source": stats.get("pre_cap_pairs"),
            "kept_pairs_by_source": stats.get("kept_pairs"),
            "note": ("pre-cap pairs count all pairs generated before the per-word "
                     "mutual top-K cap; kept counts the pairs that survive; "
                     "dl2_extra is uncapped and identical in both"),
            "slate_pre_prune_estimate": slate_summary(pre_slates),
            "slate_post_prune": v3["slate_per_instance"],
            "slate_pre_note": ("slate_pre_prune_estimate = v2 slate + summed pre-cap degree "
                               "of the additive sources (upper bound; additive pairs that "
                               "also exist in v2 are counted twice)"),
        }

    # ---- independence / provenance ---------------------------------------
    builder_src = (REPO_ROOT / "scripts/build_confusion_tables.py").read_text()
    vocab_sha = sha256_bytes(
        (REPO_ROOT / f"models/{args.lang}/fasttext.{args.lang}.vocab.json").read_bytes())
    layout = (REPO_ROOT / "scripts/eval_realword_detection.py").read_text()
    report = {
        "language": args.lang,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_file": str(Path(args.eval_path).relative_to(REPO_ROOT)
                         if str(args.eval_path).startswith(str(REPO_ROOT)) else args.eval_path),
        "eval_file_sha256": sha256_bytes(Path(args.eval_path).read_bytes()),
        "v2": {
            "path": str(args.v2),
            "n_pairs": v2_doc.get("n_pairs"),
            "n_instances": v2["n_instances"],
            "covered_instances": v2["covered_instances"],
            "coverage": v2["coverage"],
            "slate_per_instance": v2["slate_per_instance"],
            "slate_per_covered_instance": v2["slate_per_covered_instance"],
        },
        "v3": {
            "path": str(args.v3),
            "version": v3_doc.get("version", 3),
            "n_pairs": v3_doc.get("n_pairs"),
            "pruning": v3_doc.get("pruning"),
            "n_instances": v3["n_instances"],
            "covered_instances": v3["covered_instances"],
            "coverage": v3["coverage"],
            "slate_per_instance": v3["slate_per_instance"],
            "slate_per_covered_instance": v3["slate_per_covered_instance"],
            "table_stats": table_stats(v3_table, vocab),
        },
        "attribution": attribution,
        "pruning": pruning,
        "independence": {
            "builder": "scripts/build_confusion_tables.py --v3",
            "builder_sha256": sha256_bytes(builder_src.encode()),
            "builder_input": {"vocab": f"models/{args.lang}/fasttext.{args.lang}.vocab.json",
                              "sha256": vocab_sha},
            "builder_mentions_eval_realword": ("eval/realword" in builder_src
                                               or "realword" in builder_src),
            "harness_supports_confusion_path": "--confusion" in layout,
            "pair_set_sha256": pair_set_sha256(v3_table),
            "v2_pairs_preserved": len(v2_pairs - set(
                (a, b) for a, nbrs in v3_table.items() for b in nbrs if a < b)),
            "v2_dl1_dl2_provenance_preserved": None,
            "note": ("the builder reads only the frequency-ordered vocab JSON; "
                     "pairs come from deterministic structural rules "
                     "(edit neighbourhood, Porter stem, metaphone key, "
                     "orthographic buckets, abbreviation subsequence). "
                     "The eval file is read here only to MEASURE coverage."),
        },
    }
    # v2 provenance preservation check (every v2 pair keeps its v2 source code)
    prov_ok = True
    for a, nbrs in v2_table.items():
        for b, codes in nbrs.items():
            got = v3_table.get(a, {}).get(b)
            if got is None or any(c not in got for c in codes):
                prov_ok = False
                break
        if not prov_ok:
            break
    report["independence"]["v2_dl1_dl2_provenance_preserved"] = prov_ok

    if args.precision_sample:
        report["precision_sample"] = precision_sample(
            v3_table, v2_pairs, args.precision_sample, seed=42)
    if args.precision_labels:
        report["precision_audit"] = json.loads(Path(args.precision_labels).read_text())

    # internal consistency
    assert old_covered == v2["covered_instances"], (old_covered, v2["covered_instances"])
    assert old_covered + new_total == v3["covered_instances"]

    # drop internal working key
    v3.pop("_pairs", None)
    v2.pop("_pairs", None)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({
        "v2_coverage": report["v2"]["coverage"],
        "v3_coverage": report["v3"]["coverage"],
        "v2_slate_mean": report["v2"]["slate_per_instance"]["mean"],
        "v3_slate_mean": report["v3"]["slate_per_instance"]["mean"],
        "v3_slate_max": report["v3"]["slate_per_instance"]["max"],
        "newly_covered": new_total,
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
