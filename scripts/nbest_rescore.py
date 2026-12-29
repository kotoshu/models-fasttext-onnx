#!/usr/bin/env python3
"""N-best edit rescoring probe (kotoshu/kotoshu#460).

Consumes the candidate JSONL produced by
scripts/grammar_gector_decode_nbest.rb (greedy decode plus
single-decision edit variants, each with its channel log-probability
delta against the greedy decode), scores every candidate against the
source sentence with the masked-LM scorer from realword_pll.py, and
selects the best candidate under channel + alpha * LM_margin.

LM margin of a candidate = sum over its edit spans against the source:
  * equal-length replace span: per slot, PLL(candidate token) -
    PLL(source token) with the slot masked in the candidate sentence
    (the realword_pll slot comparison, generalised to multi-slot
    spans);
  * insert / delete / merge (length-changing) span: the two nearest
    unchanged tokens on each side, PLL under the candidate sentence
    minus PLL under the source sentence — token-level PLL sums are
    length-biased, so length-changing spans are judged by their
    context effect only.

Policies are evaluated with the official NUS M2 scorer (beta=0.5).
For honest selection the alpha/filter/signal choice is also made by
2-fold cross-validation over sentence parity (select on one half,
apply to the other), so the CV F0.5 is not tuned on the reported half.
An oracle (per-sentence gold edit matching) bounds what the candidate
set can achieve.

Usage:
  python scripts/nbest_rescore.py \
    --candidates /out/nbest/candidates.jsonl \
    --m2 /code/data/official-2014.combined.m2 \
    --sources /code/data/conll14_sources.txt \
    --m2scorer /code/data/m2scorer/scripts/m2scorer.py \
    --out-dir /out/nbest --report /out/nbest/report.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realword_pll import MlmPllScorer

ALPHA_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
SIGNALS = ("total", "slot")
FILTERS = {
    "all": None,
    "no_promote": {"baseline", "round_stop", "flip_keep", "flip_label"},
    "revert_only": {"baseline", "round_stop", "flip_keep"},
}
NEIGHBOR_WINDOW = 2
M2_RE = re.compile(
    r"Precision\s*:\s*([\d.]+).*?Recall\s*:\s*([\d.]+).*?F_0\.5\s*:\s*([\d.]+)",
    re.S,
)


# ---------- official M2 scorer glue ---------------------------------

def run_m2scorer(sys_path: Path, gold_path: Path, m2scorer: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(m2scorer), "--max_unchanged_words", "2",
         str(sys_path), str(gold_path)],
        capture_output=True, text=True, check=True,
    )
    m = M2_RE.search(proc.stdout)
    if m is None:
        raise RuntimeError(f"m2scorer output unparsed:\n{proc.stdout}\n{proc.stderr}")
    return {"P": float(m.group(1)), "R": float(m.group(2)),
            "F05": float(m.group(3))}


def _score_file(task):
    tag, sys_path, gold_path, m2scorer = task
    return tag, run_m2scorer(Path(sys_path), Path(gold_path), Path(m2scorer))


def score_files(tasks, workers):
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return dict(pool.map(_score_file, tasks))
    return dict(_score_file(t) for t in tasks)


# ---------- gold m2 helpers -----------------------------------------

def load_m2_gold(m2_path: Path):
    """Source sentences + per-sentence annotator edit lists, mirroring
    m2scorer.load_annotation (single-sentence paragraphs)."""
    sys.path.insert(0, str(m2_path.parent / "m2scorer" / "scripts"))
    from util import paragraphs  # noqa: E402

    lines = m2_path.read_text().splitlines(True)
    sources, gold = [], []
    for item in paragraphs(lines):
        item = item.splitlines(False)
        sents = [ln[2:].strip() for ln in item if ln.startswith("S ")]
        if len(sents) != 1:
            raise ValueError("multi-sentence m2 paragraph unsupported")
        anns = {}
        for ln in item[1:]:
            if ln.startswith(("I ", "S ")):
                continue
            fields = ln[2:].split("|||")
            start, end = map(int, fields[0].split()[:2])
            if fields[1] == "noop":
                start = end = -1
            corr = [c.strip() if c != "-NONE-" else ""
                    for c in fields[2].split("||")]
            orig = " ".join(" ".join(sents).split()[start:end])
            anns.setdefault(int(fields[5]), []).append((start, end, orig, corr))
        if not anns:
            anns = {0: []}
        sources.append(sents[0])
        gold.append(anns)
    return sources, gold


def split_m2(m2_path: Path, out_dir: Path, fold_ids):
    """Write the m2 paragraphs for each fold's sentence ids (parity split)."""
    sys.path.insert(0, str(m2_path.parent / "m2scorer" / "scripts"))
    from util import paragraphs  # noqa: E402

    lines = m2_path.read_text().splitlines(True)
    paras = list(paragraphs(lines))
    if len(paras) <= max(max(v) for v in fold_ids.values()):
        raise ValueError("m2 paragraph count does not cover fold ids")
    paths = {}
    for name, ids in fold_ids.items():
        parts = []
        for sid in ids:
            p = paras[sid]
            parts.append(p if p.endswith("\n") else p + "\n")
            parts.append("\n")
        path = out_dir / f"gold_fold_{name}.m2"
        path.write_text("".join(parts))
        paths[name] = path
    return paths


# ---------- masked-LM span scorer -----------------------------------

class SpanPll:
    """Token/span PLL under a MlmPllScorer's masked LM."""

    def __init__(self, scorer: MlmPllScorer):
        self.scorer = scorer
        self.tok = scorer.tok
        self.mask_id = scorer.mask_id
        self._requests = {}   # (tokens_tuple, idx) -> [(row_key, target)]
        self._values = {}     # row_key -> logP(target)
        self._token_sum = {}

    def token_requests(self, tokens, idx):
        key = (tuple(tokens), idx)
        cached = self._requests.get(key)
        if cached is not None:
            return cached
        text = " ".join(tokens)
        start = sum(len(t) + 1 for t in tokens[:idx])
        end = start + len(tokens[idx])
        enc = self.tok(text, add_special_tokens=True,
                       return_offsets_mapping=True)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        positions = [k for k, (s, e) in enumerate(offs)
                     if not (s == 0 and e == 0) and e > start and s < end]
        reqs = []
        for k in positions:
            row = list(ids)
            target = row[k]
            row[k] = self.mask_id
            reqs.append(((tuple(row), k, target), target))
        self._requests[key] = reqs
        return reqs

    def gather(self, tokens_tuple, idx, pending):
        for row_key, _ in self.token_requests(list(tokens_tuple), idx):
            if row_key not in self._values and row_key not in pending:
                pending.add(row_key)

    def flush(self, pending):
        if not pending:
            return
        keys = sorted(pending, key=lambda rk: len(rk[0]))
        start = time.monotonic()
        for i in range(0, len(keys), self.scorer.batch_size):
            chunk = keys[i:i + self.scorer.batch_size]
            rows = [(list(rk[0]), rk[1], [rk[2]]) for rk in chunk]
            vals = self.scorer._forward(rows)
            for rk, val in zip(chunk, vals):
                self._values[rk] = val[0]
        self._last_flush_s = time.monotonic() - start

    def token_pll(self, tokens_tuple, idx):
        key = (tokens_tuple, idx)
        if key in self._token_sum:
            return self._token_sum[key]
        reqs = self.token_requests(list(tokens_tuple), idx)
        if not reqs:
            self._token_sum[key] = None
            return None
        total = 0.0
        for row_key, _ in reqs:
            total += self._values[row_key]
        self._token_sum[key] = total
        return total

    @staticmethod
    def margin_terms(source, cand):
        """(slot_terms, neighbor_terms); each term is (tokens_tuple, idx, sign)."""
        src_t = tuple(source)
        cand_t = tuple(cand)
        slot, neighbor = [], []
        ops = difflib.SequenceMatcher(a=source, b=cand, autojunk=False).get_opcodes()
        for oi, (tag, i1, i2, j1, j2) in enumerate(ops):
            if tag == "equal":
                continue
            ns, nc = i2 - i1, j2 - j1
            if tag == "replace" and ns == nc:
                for d in range(ns):
                    slot.append((cand_t, j1 + d, 1.0))
                    slot.append((src_t, i1 + d, -1.0))
                continue
            pairs = []
            if oi > 0 and ops[oi - 1][0] == "equal":
                _, li1, li2, lj1, lj2 = ops[oi - 1]
                k = min(NEIGHBOR_WINDOW, li2 - li1)
                for d in range(k):
                    pairs.append((li2 - k + d, lj2 - k + d))
            if oi + 1 < len(ops) and ops[oi + 1][0] == "equal":
                _, ri1, ri2, rj1, rj2 = ops[oi + 1]
                k = min(NEIGHBOR_WINDOW, ri2 - ri1)
                for d in range(k):
                    pairs.append((ri1 + d, rj1 + d))
            for si, ci in pairs:
                neighbor.append((cand_t, ci, 1.0))
                neighbor.append((src_t, si, -1.0))
        return slot, neighbor

    def score_candidates(self, source, candidates):
        """Attach lm_slot / lm_neighbor / lm_total to each candidate."""
        terms = []
        pending = set()
        for cand in candidates:
            slot, neighbor = self.margin_terms(source, cand["tokens"])
            terms.append((slot, neighbor))
            for t_toks, idx, _ in slot + neighbor:
                self.gather(t_toks, idx, pending)
        self.last_rows = len(pending)
        self.flush(pending)
        for cand, (slot, neighbor) in zip(candidates, terms):
            lm_slot = 0.0
            for t_toks, idx, sign in slot:
                val = self.token_pll(t_toks, idx)
                if val is not None:
                    lm_slot += sign * val
            lm_neighbor = 0.0
            for t_toks, idx, sign in neighbor:
                val = self.token_pll(t_toks, idx)
                if val is not None:
                    lm_neighbor += sign * val
            cand["lm_slot"] = round(lm_slot, 6)
            cand["lm_neighbor"] = round(lm_neighbor, 6)
            cand["lm_total"] = round(lm_slot + lm_neighbor, 6)

    def count_rows(self, source, candidates):
        """Unique masked rows a candidate subset needs (ignores the cache)."""
        keys = set()
        for cand in candidates:
            slot, neighbor = self.margin_terms(source, cand["tokens"])
            for t_toks, idx, _ in slot + neighbor:
                for row_key, _ in self.token_requests(list(t_toks), idx):
                    keys.add(row_key)
        return len(keys)


# ---------- policies -------------------------------------------------

def build_policies():
    policies = []
    for signal in SIGNALS:
        for fname in FILTERS:
            for alpha in ALPHA_GRID:
                policies.append({
                    "name": f"{signal}|{fname}|a{alpha}",
                    "signal": signal, "filter": fname, "alpha": alpha,
                })
            policies.append({
                "name": f"{signal}|{fname}|lm_only",
                "signal": signal, "filter": fname, "alpha": "lm_only",
            })
    return policies


def select_index(cands, policy):
    allowed = FILTERS[policy["filter"]]
    key = f"lm_{policy['signal']}"
    alpha = policy["alpha"]
    best_i, best_score = None, None
    for i, cand in enumerate(cands):
        if allowed is not None and cand["kind"] not in allowed:
            continue
        if alpha == "lm_only":
            score = cand[key]
        else:
            score = cand["delta_channel"] + alpha * cand[key]
        if best_i is None or score > best_score + 1e-12:
            best_i, best_score = i, score
    return best_i


def output_for(records, sentence_ids, policy):
    lines = []
    for sid in sentence_ids:
        rec = records[sid]
        idx = select_index(rec["candidates"], policy)
        lines.append(" ".join(rec["candidates"][idx]["tokens"]))
    return lines


# ---------- oracle ---------------------------------------------------

_ORACLE_LEV = None


def _oracle_init(m2scorer_path):
    global _ORACLE_LEV
    sys.path.insert(0, str(Path(m2scorer_path).parent))
    import levenshtein  # noqa: E402
    _ORACLE_LEV = levenshtein


def _oracle_chunk(items):
    out = []
    for sid, src, gold_by_ann, cand_strings in items:
        best_i, best_key = 0, None
        for ci, cand_str in enumerate(cand_strings):
            best_f = 0.0
            best_c, best_p = 0.0, 0.0
            for gold in gold_by_ann.values():
                correct, proposed, gold_n = _ORACLE_LEV.f1_suffstats(
                    cand_str, src, gold, 2)
                denom = 0.25 * gold_n + proposed
                f05 = 1.25 * correct / denom if denom else (
                    1.0 if correct == 0 else 0.0)
                if f05 > best_f or (f05 == best_f and correct > best_c):
                    best_f, best_c, best_p = f05, correct, proposed
            key = (round(best_f, 9), best_c, -best_p)
            if best_key is None or key > best_key:
                best_i, best_key = ci, key
        out.append((sid, best_i, best_key[0]))
    return out


def oracle_selection(records, gold, workers, m2scorer):
    items_chunks = []
    chunk = []
    for sid, rec in enumerate(records):
        cands = rec["candidates"]
        strings = [" ".join(c["tokens"]) for c in cands]
        src = " ".join(rec["source"])
        chunk.append((sid, src, gold[sid], strings))
        if len(chunk) >= 64:
            items_chunks.append(chunk)
            chunk = []
    if chunk:
        items_chunks.append(chunk)
    chosen = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_oracle_init,
                             initargs=(str(m2scorer),)) as pool:
        for res in pool.map(_oracle_chunk, items_chunks):
            for sid, ci, f05 in res:
                chosen[sid] = (ci, f05)
    return chosen


# ---------- main ------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--m2scorer", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--pll-model", default="distilroberta-base")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timing-nbest", default=None,
                    help="JSONL of sequential nbest decode timing rows")
    ap.add_argument("--timing-greedy-fast", default=None,
                    help="JSONL of sequential de-bugged greedy decode timing rows")
    ap.add_argument("--timing-baseline", default=None,
                    help="JSONL of sequential baseline timing rows")
    ap.add_argument("--scored-out", default=None,
                    help="write candidates with lm_* fields to this JSONL")
    ap.add_argument("--progress", type=int, default=100)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "scratch"
    scratch.mkdir(exist_ok=True)

    records = [json.loads(line) for line in open(args.candidates)]
    records.sort(key=lambda r: r["id"])
    if args.limit:
        records = records[:args.limit]
    source_lines = [ln.strip() for ln in open(args.sources)]
    if args.limit:
        source_lines = source_lines[:args.limit]
    if len(source_lines) != len(records):
        raise SystemExit(f"records {len(records)} != sources {len(source_lines)}")
    m2_path = Path(args.m2)
    if args.limit:
        sys.path.insert(0, str(m2_path.parent / "m2scorer" / "scripts"))
        from util import paragraphs as _paragraphs
        _paras = list(_paragraphs(m2_path.read_text().splitlines(True)))
        _paras = _paras[:args.limit]
        m2_path = out_dir / f"gold_limit_{args.limit}.m2"
        _parts = []
        for _p in _paras:
            _parts.append(_p if _p.endswith("\n") else _p + "\n")
            _parts.append("\n")
        m2_path.write_text("".join(_parts))
        args.m2 = str(m2_path)
    gold_sources, gold = load_m2_gold(m2_path)
    if args.limit:
        gold = gold[:args.limit]
    for i, rec in enumerate(records):
        if " ".join(rec["source"]) != gold_sources[i]:
            raise SystemExit(f"source mismatch at {i}")

    n = len(records)

    # ---- baselines ---------------------------------------------------
    source_sys = scratch / "sys_source.txt"
    source_sys.write_text("\n".join(source_lines) + "\n")
    baseline_sys = scratch / "sys_greedy_r4.txt"
    baseline_sys.write_text(
        "\n".join(" ".join(r["baseline"]) for r in records) + "\n")
    base_metrics = score_files([
        ("source", str(source_sys), args.m2, args.m2scorer),
        ("greedy_r4", str(baseline_sys), args.m2, args.m2scorer),
    ], args.workers)
    print("baselines:", json.dumps(base_metrics), flush=True)

    # ---- PLL scoring -------------------------------------------------
    scorer = MlmPllScorer(model_name=args.pll_model, device="auto",
                          batch_size=args.batch, amp=args.amp)
    pll = SpanPll(scorer)
    t_pll = time.monotonic()
    pll_ms = []
    pll_rows = []
    pll_revert_rows = []
    revert_kinds = {"baseline", "round_stop", "flip_keep"}
    for i, rec in enumerate(records):
        t0 = time.monotonic()
        pll.score_candidates(rec["source"], rec["candidates"])
        pll_ms.append((time.monotonic() - t0) * 1000.0)
        pll_rows.append(pll.last_rows)
        pll_revert_rows.append(pll.count_rows(
            rec["source"],
            [c for c in rec["candidates"] if c["kind"] in revert_kinds]))
        if (i + 1) % args.progress == 0:
            print(f"pll {i + 1}/{n} elapsed "
                  f"{time.monotonic() - t_pll:.1f}s", flush=True)
    pll_wall_s = time.monotonic() - t_pll
    print(f"pll scored {n} sentences in {pll_wall_s:.1f}s", flush=True)
    if args.scored_out:
        with open(args.scored_out, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print("wrote", args.scored_out, flush=True)

    # ---- grid evaluation --------------------------------------------
    policies = build_policies()
    sids = list(range(n))
    tasks = []
    policy_lines = {}
    for pol in policies:
        lines = output_for(records, sids, pol)
        path = scratch / f"sys_pol_{pol['name'].replace('|', '_')}.txt"
        path.write_text("\n".join(lines) + "\n")
        policy_lines[pol["name"]] = lines
        tasks.append((pol["name"], str(path), args.m2, args.m2scorer))
    grid_metrics = score_files(tasks, args.workers)
    grid_rows = []
    for pol in policies:
        m = grid_metrics[pol["name"]]
        grid_rows.append({"name": pol["name"], "signal": pol["signal"],
                          "filter": pol["filter"], "alpha": pol["alpha"],
                          **m,
                          "selected_nonbaseline": sum(
                              1 for sid in sids
                              if select_index(records[sid]["candidates"], pol) != 0)})
    grid_rows.sort(key=lambda r: -r["F05"])
    print("best grid:", json.dumps(grid_rows[:8]), flush=True)

    # ---- 2-fold cross-validated selection (parity split) -------------
    folds = {"a": list(range(0, n, 2)), "b": list(range(1, n, 2))}
    if args.limit:
        folds = {}
    fold_paths = split_m2(Path(args.m2), out_dir, folds) if folds else {}
    cv_metrics = None
    cv_choice = {}
    if folds:
        fold_scores = {}
        for fname, ids in folds.items():
            ftasks = []
            for pol in policies:
                lines = [(" ".join(records[sid]["candidates"][
                    select_index(records[sid]["candidates"], pol)]["tokens"]))
                    for sid in ids]
                path = scratch / f"sys_{fname}_{pol['name'].replace('|', '_')}.txt"
                path.write_text("\n".join(lines) + "\n")
                ftasks.append((pol["name"], str(path), str(fold_paths[fname]),
                               args.m2scorer))
            fold_scores[fname] = score_files(ftasks, args.workers)
        chosen = {}
        for train, test in (("a", "b"), ("b", "a")):
            best = max(policies,
                       key=lambda p: fold_scores[train][p["name"]]["F05"])
            chosen[test] = best
            cv_choice[test] = {"name": best["name"], "signal": best["signal"],
                               "filter": best["filter"], "alpha": best["alpha"],
                               "train_f05": fold_scores[train][best["name"]]["F05"]}
        cv_lines = []
        for sid in sids:
            fname = "a" if sid % 2 == 0 else "b"
            pol = chosen[fname]
            rec = records[sid]
            idx = select_index(rec["candidates"], pol)
            cv_lines.append(" ".join(rec["candidates"][idx]["tokens"]))
        cv_sys = scratch / "sys_cv.txt"
        cv_sys.write_text("\n".join(cv_lines) + "\n")
        cv_metrics = run_m2scorer(cv_sys, Path(args.m2), Path(args.m2scorer))
        print("cv:", json.dumps({"choice": cv_choice, "metrics": cv_metrics}),
              flush=True)

    # ---- oracle ------------------------------------------------------
    oracle = oracle_selection(records, gold, args.workers, Path(args.m2scorer))
    oracle_lines = []
    for sid in sids:
        ci, _ = oracle[sid]
        oracle_lines.append(" ".join(records[sid]["candidates"][ci]["tokens"]))
    oracle_sys = scratch / "sys_oracle.txt"
    oracle_sys.write_text("\n".join(oracle_lines) + "\n")
    oracle_metrics = run_m2scorer(oracle_sys, Path(args.m2), Path(args.m2scorer))
    print("oracle:", json.dumps(oracle_metrics), flush=True)

    # ---- best policy detail / examples -------------------------------
    def write_output(name, lines):
        (out_dir / f"decoded_{name}.txt").write_text("\n".join(lines) + "\n")

    write_output("source", source_lines)
    write_output("greedy_r4", [" ".join(r["baseline"]) for r in records])
    best_pol = policies[[p["name"] for p in policies].index(grid_rows[0]["name"])]
    write_output("best_grid", policy_lines[best_pol["name"]])
    if cv_metrics is not None:
        write_output("cv_selected", cv_lines)
    write_output("oracle", oracle_lines)

    # per-sentence outcome of the best grid policy vs greedy
    _oracle_init(args.m2scorer)
    changed = helped = hurt = same = 0
    examples = []
    for sid in sids:
        rec = records[sid]
        cands = rec["candidates"]
        idx = select_index(cands, best_pol)
        if idx == 0:
            continue
        changed += 1
        src_str = " ".join(rec["source"])
        base_str = " ".join(cands[0]["tokens"])
        cand_str = " ".join(cands[idx]["tokens"])

        def per_sentence_f05(text):
            best = 0.0
            for g in gold[sid].values():
                c, p, gn = _ORACLE_LEV.f1_suffstats(text, src_str, g, 2)
                denom = 0.25 * gn + p
                f = 1.25 * c / denom if denom else (1.0 if c == 0 else 0.0)
                best = max(best, f)
            return best

        base_f = per_sentence_f05(base_str)
        cand_f = per_sentence_f05(cand_str)
        if cand_f > base_f:
            helped += 1
        elif cand_f < base_f:
            hurt += 1
        else:
            same += 1
        if len(examples) < 12:
            examples.append({
                "id": sid, "source": src_str, "baseline": base_str,
                "selected": cand_str, "kind": cands[idx]["kind"],
                "delta_channel": cands[idx]["delta_channel"],
                "lm_total": cands[idx]["lm_total"],
                "changes": cands[idx]["changes"],
                "base_f05": round(base_f, 3), "selected_f05": round(cand_f, 3),
            })

    # candidate-set statistics
    kind_counts = {}
    cand_counts = []
    for rec in records:
        cand_counts.append(len(rec["candidates"]))
        for c in rec["candidates"]:
            kind_counts[c["kind"]] = kind_counts.get(c["kind"], 0) + 1
    best_kinds = {}
    for sid in sids:
        k = records[sid]["candidates"][select_index(
            records[sid]["candidates"], best_pol)]["kind"]
        best_kinds[k] = best_kinds.get(k, 0) + 1
    cv_kinds = None
    if cv_metrics is not None:
        cv_kinds = {}
        for sid in sids:
            fname = "a" if sid % 2 == 0 else "b"
            k = records[sid]["candidates"][select_index(
                records[sid]["candidates"], chosen[fname])]["kind"]
            cv_kinds[k] = cv_kinds.get(k, 0) + 1
    cand_stats = {
        "candidates_per_sentence": {
            "mean": round(sum(cand_counts) / len(cand_counts), 2),
            "median": sorted(cand_counts)[len(cand_counts) // 2],
            "max": max(cand_counts),
        },
        "kind_counts_total": kind_counts,
        "sentences_with_edits": sum(
            1 for r in records if r["baseline"] != r["source"]),
        "rounds_executed_mean": round(
            sum(r["rounds_executed"] for r in records) / len(records), 2),
        "pll_rows_per_sentence": {
            "all_candidates_mean": round(sum(pll_rows) / len(pll_rows), 1),
            "revert_only_mean": round(sum(pll_revert_rows) /
                                      len(pll_revert_rows), 1),
        },
        "selection_kinds_best_grid": best_kinds,
        "selection_kinds_cv": cv_kinds,
    }

    # latency: sequential timing samples (same hardware, same job)
    ruby_ms = sorted(r["decode_ms"] for r in records)
    pll_sorted = sorted(pll_ms)

    def _stats(values):
        s = sorted(values)
        return {"median": round(s[len(s) // 2], 1),
                "mean": round(sum(s) / len(s), 1),
                "p90": round(s[int(len(s) * 0.9)], 1)}

    timing = {"timing_samples": None}
    if args.timing_nbest and args.timing_baseline:
        nbest_t = [json.loads(l)["decode_ms"] for l in open(args.timing_nbest)]
        base_t = [json.loads(l)["decode_ms"] for l in open(args.timing_baseline)]
        fast_t = None
        if args.timing_greedy_fast:
            fast_t = [json.loads(l)["decode_ms"]
                      for l in open(args.timing_greedy_fast)]
        nb = _stats(nbest_t)
        bl = _stats(base_t)
        pl = _stats(pll_ms)
        total_med = nb["median"] + pl["median"]
        total_mean = nb["mean"] + pl["mean"]
        timing = {
            "timing_samples": len(nbest_t),
            "shipped_rounds4_decode_ms": bl,
            "nbest_decode_ms": nb,
            "pll_ms": pl,
            "total_ms": {"median": round(total_med, 1),
                         "mean": round(total_mean, 1)},
            "ratio_vs_shipped_decode": {
                "median": round(total_med / bl["median"], 3),
                "mean": round(total_mean / bl["mean"], 3),
            },
        }
        if fast_t is not None:
            gf = _stats(fast_t)
            timing["greedy_fast_decode_ms"] = gf
            timing["ratio_vs_greedy_fast"] = {
                "decode_only_median": round(nb["median"] / gf["median"], 2),
                "total_median": round(total_med / gf["median"], 2),
                "total_mean": round(total_mean / gf["mean"], 2),
            }
        timing["budget"] = 2.0
        timing["within_budget"] = bool(
            timing["ratio_vs_shipped_decode"]["median"] <= 2.0)
    latency = {
        "all_nbest_decode_ms_per_sentence": _stats(ruby_ms),
        "pll_ms_per_sentence": _stats(pll_ms),
        "pll_wall_s": round(pll_wall_s, 1),
        **timing,
    }

    report = {
        "issue": "kotoshu/kotoshu#460",
        "artifact": "kotoshu/gec-artifacts/deberta-en-real-mix",
        "pll_model": args.pll_model,
        "sentences": n,
        "baselines": base_metrics,
        "candidate_set": cand_stats,
        "grid_top": grid_rows[:25],
        "cv_selected": None if cv_metrics is None else {
            "folds": cv_choice,
            "metrics": cv_metrics,
        },
        "oracle": oracle_metrics,
        "best_grid_policy": {
            "name": best_pol["name"], "signal": best_pol["signal"],
            "filter": best_pol["filter"], "alpha": best_pol["alpha"],
            "metrics": grid_metrics[best_pol["name"]],
            "vs_greedy": {"changed": changed, "helped": helped,
                          "hurt": hurt, "same": same},
            "examples": examples,
        },
        "latency": latency,
        "config": {
            "alpha_grid": ALPHA_GRID, "signals": list(SIGNALS),
            "filters": {k: sorted(v) if v else None
                        for k, v in FILTERS.items()},
            "neighbor_window": NEIGHBOR_WINDOW,
        },
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print("REPORT_PATH", args.report, flush=True)
    print("FINAL", json.dumps({
        "greedy_r4": base_metrics["greedy_r4"],
        "best_grid": {"name": best_pol["name"],
                      "metrics": grid_metrics[best_pol["name"]]},
        "cv": cv_metrics,
        "oracle": oracle_metrics,
    }), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
