#!/usr/bin/env python3
"""Offline replay of confusion-table candidate variants from a candidate dump.

`eval_realword_detection.py --dump-rows` records, for every scoreable
recall and clean instance, the per-candidate scorer margin aligned with
that instance's confusion-table row. The masked-LM PLL score of a candidate
word at a slot does not depend on the other candidates in the slate, so one
scoring run over the full confusion-table v3 slate yields the margins
needed to measure any candidate-generation / re-scoring variant that is a
function of the table row and the candidate margins:

  * source subsets          candidate admitted when one of its provenance
                            codes is in `sources`
  * structural gates        per-source string-similarity / length / edit
                            constraints on (observed, candidate)
  * source priors           additive margin offsets by provenance code
  * two-stage retrieval     base-source candidates always admitted; the
                            remaining candidates only when their margin
                            clears an absolute or relative margin threshold
  * listwise normalisation  log-softmax / z-score over the admitted slate

The FP-anchored operating points (quantile of the clean max margin at
FP 0.5/1/2/5/10%, true-correction margin above that threshold) are the
exact harness formulas; replaying the unfiltered slate reproduces the
frozen probe JSON.

Variant spec (JSON file):
  {"dump_blend": {"log": 0.25, "dl1": 8.0},   # blend used when dumping
   "blend": {"log": 0.25, "dl1": 8.0},        # blend applied in replay
   "variants": [
      {"name": "v3-all"},
      {"name": "v2", "sources": ["dl1", "dl2"]},
      {"name": "...", "sources": [...],
       "gates": {"dl3": {"len_diff_max": 2, "lcp_or_lcs_min": 1}},
       "prior": {"dl3": -1.0},
       "two_stage": {"base_sources": ["dl1", "dl2"], "mode": "rel_max",
                     "threshold": 1.0},
       "listwise": {"mode": "logsoftmax_pll"}}
   ]}

Source codes are the table v3 provenance codes; a variant with no
`sources` admits every code.

Usage:
  python scripts/realword_variant_replay.py \
      --dump v3p-dump.npz --confusion eval/confusion/en.v3.json.gz \
      --eval eval/realword/en.json \
      --vocab models/en/fasttext.en.vocab.json \
      --variants spec.json --out-dir eval/realword \
      --report eval/reports/en-confusion-v3-precision.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TAUS = [round(t, 3) for t in np.arange(0.00, 0.31, 0.02)]
FP_ANCHORS = [0.995, 0.99, 0.98, 0.95, 0.90]  # clean-margin quantiles -> operating points

SOURCE_ORDER = ("dl1", "dl2", "dl3", "morph", "phonetic", "ortho", "abbrev", "kbd")
SRC_BIT = {s: 1 << i for i, s in enumerate(SOURCE_ORDER)}


def load_table(path: str | Path) -> dict:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            return json.load(fh)["table"]
    return json.loads(path.read_text())["table"]


def codes_to_bits(codes) -> int:
    b = 0
    for c in codes:
        b |= SRC_BIT.get(c, 0)
    return b


def damerau(a: str, b: str, cutoff: int) -> int:
    """Damerau-Levenshtein (OSA) distance, cut off above `cutoff`.

    Same recurrence as scripts/build_confusion_tables.py::damerau."""
    la, lb = len(a), len(b)
    if abs(la - lb) > cutoff:
        return cutoff + 1
    if la == 0 or lb == 0:
        return la + lb
    prev2 = None
    prev = list(range(lb + 1))
    inf = cutoff + 1
    for i in range(1, la + 1):
        cur = [inf] * (lb + 1)
        cur[0] = i
        lo = max(1, i - cutoff)
        hi = min(lb, i + cutoff)
        row_min = cur[0]
        for j in range(lo, hi + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            v = prev[j] + 1
            t = cur[j - 1] + 1
            if t < v:
                v = t
            t = prev[j - 1] + cost
            if t < v:
                v = t
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                t = prev2[j - 2] + 1
                if t < v:
                    v = t
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > cutoff:
            return inf
        prev2, prev = prev, cur
    return prev[lb]


try:  # optional C fast path; installed in the HF job image
    from rapidfuzz.distance import OSA as _RF_OSA

    def dl_dist(a: str, b: str, cutoff: int) -> int:
        return int(_RF_OSA.distance(a, b, score_cutoff=cutoff))
except Exception:  # pragma: no cover
    dl_dist = damerau


def bigrams(w: str) -> set[str]:
    return {w[i:i + 2] for i in range(len(w) - 1)}


def string_features(key: str, cand: str) -> tuple[int, int, int]:
    """(lcp, lcs, bigram intersection count)."""
    la, lb = len(key), len(cand)
    m = la if la < lb else lb
    lcp = 0
    while lcp < m and key[lcp] == cand[lcp]:
        lcp += 1
    lcs = 0
    while lcs < m - lcp and key[la - 1 - lcs] == cand[lb - 1 - lcs]:
        lcs += 1
    inter = len(bigrams(key) & bigrams(cand))
    return lcp, lcs, inter


class Slate:
    """Table row for one observed word: candidates, codes, static features."""

    __slots__ = ("key", "cands", "bits", "obs_idx", "cidx", "logratio",
                 "dl1flag", "n", "feat", "_dl")

    def __init__(self, key, cands, bits, obs_idx, vocab):
        self.key = key
        self.cands = cands
        self.bits = bits
        self.obs_idx = obs_idx
        self.n = len(cands)
        self.cidx = np.array([vocab[c] for c in cands], dtype=np.float64) if cands else np.zeros(0)
        self.logratio = (np.log((obs_idx + 1.0) / (self.cidx + 1.0))
                         if cands else np.zeros(0))
        self.dl1flag = ((bits & SRC_BIT["dl1"]) != 0).astype(np.float64)
        self.feat = None
        self._dl = {}

    def features(self):
        if self.feat is None:
            n = self.n
            lcp = np.empty(n, np.int32)
            lcs = np.empty(n, np.int32)
            inter = np.empty(n, np.int32)
            lb = np.empty(n, np.int32)
            keybg = bigrams(self.key)
            klen = len(self.key)
            for i, c in enumerate(self.cands):
                a, b, it = string_features(self.key, c)
                lcp[i] = a
                lcs[i] = b
                inter[i] = it
                lb[i] = len(c)
            nbg = np.maximum(lb - 1, 0) + max(klen - 1, 0)
            self.feat = {
                "lcp": lcp, "lcs": lcs, "inter": inter, "len_c": lb,
                "len_obs": klen, "len_diff": np.abs(lb - klen),
                "nbg": nbg,
                "min_len": np.minimum(lb, klen),
                "max_len": np.maximum(lb, klen),
                "keybg": keybg,
            }
        return self.feat

    def dl_values(self, cutoff: int) -> np.ndarray:
        got = self._dl.get(cutoff)
        if got is not None:
            return got
        n = self.n
        out = np.full(n, cutoff + 1, np.int32)
        klen = len(self.key)
        for i, c in enumerate(self.cands):
            if abs(len(c) - klen) <= cutoff:
                d = dl_dist(self.key, c, cutoff)
                out[i] = d if d <= cutoff else cutoff + 1
        self._dl[cutoff] = out
        return out


class Row:
    """One dumped instance: a slate's margins for that sentence."""

    __slots__ = ("slate", "margins", "raw_pll")

    def __init__(self, slate: Slate, margins: np.ndarray, dump_blend):
        self.slate = slate
        self.margins = margins
        if dump_blend[0] or dump_blend[1]:
            self.raw_pll = (margins - dump_blend[0] * slate.logratio
                            - dump_blend[1] * slate.dl1flag)
        else:
            self.raw_pll = margins.copy()


def gate_mask(slate: Slate, gate: dict) -> np.ndarray:
    """Boolean mask of candidates passing a structural gate."""
    n = slate.n
    if not gate:
        return np.ones(n, dtype=bool)
    f = slate.features()
    ok = np.ones(n, dtype=bool)
    if "lcp_min" in gate:
        ok &= f["lcp"] >= gate["lcp_min"]
    if "lcs_min" in gate:
        ok &= f["lcs"] >= gate["lcs_min"]
    if "lcp_or_lcs_min" in gate:
        ok &= np.maximum(f["lcp"], f["lcs"]) >= gate["lcp_or_lcs_min"]
    if "len_diff_max" in gate:
        ok &= f["len_diff"] <= gate["len_diff_max"]
    if "min_len" in gate:
        ok &= f["min_len"] >= gate["min_len"]
    if "min_cand_len" in gate:
        ok &= f["len_c"] >= gate["min_cand_len"]
    if "max_len_ratio" in gate:
        ratio = f["min_len"] / np.maximum(f["max_len"], 1)
        ok &= ratio <= gate["max_len_ratio"]
    if "min_len_ratio" in gate:
        ratio = f["min_len"] / np.maximum(f["max_len"], 1)
        ok &= ratio >= gate["min_len_ratio"]
    if "bigram_jaccard_min" in gate:
        denom = np.maximum(f["nbg"] - f["inter"], 1)
        ok &= (f["inter"] / denom) >= gate["bigram_jaccard_min"]
    if "bigram_dice_min" in gate:
        denom = np.maximum(f["nbg"], 1)
        ok &= (2.0 * f["inter"] / denom) >= gate["bigram_dice_min"]
    if "dl_max" in gate:
        cut = int(gate["dl_max"])
        ok &= slate.dl_values(cut) <= cut
    return ok


class Variant:
    def __init__(self, spec: dict, blend: dict):
        self.name = spec["name"]
        self.spec = spec
        srcs = spec.get("sources")
        self.allowed_bits = (0xFFFFFFFF if srcs is None
                             else sum(SRC_BIT.get(s, 0) for s in srcs))
        self.gates = spec.get("gates", {}) or {}
        self.gate_bits = sum(SRC_BIT[s] for s in self.gates)
        self.prior = spec.get("prior", {}) or {}
        self.prior_items = [(SRC_BIT.get(s, 0), float(v)) for s, v in self.prior.items()]
        self.two_stage = spec.get("two_stage")
        if self.two_stage:
            self.base_bits = sum(SRC_BIT[s] for s in self.two_stage["base_sources"])
        self.listwise = spec.get("listwise")
        vb = spec.get("blend") or blend
        self.blend_log = float(vb.get("log", 0.0))
        self.blend_dl1 = float(vb.get("dl1", 0.0))

    def static_mask(self, slate: Slate) -> np.ndarray:
        """Acceptance from provenance + structural gates only."""
        bits = slate.bits
        m = (bits & self.allowed_bits) != 0
        if self.gates:
            n = slate.n
            gated = np.zeros(n, dtype=bool)
            for s, gate in self.gates.items():
                b = SRC_BIT[s]
                has = (bits & b) != 0
                if not has.any():
                    continue
                gated |= has & gate_mask(slate, gate)
            ungated = self.allowed_bits & ~self.gate_bits
            if ungated:
                gated |= (bits & ungated) != 0
            m = m & gated
        return m

    def evaluate(self, row: Row):
        """Return (admitted_bool_mask, final_scores_aligned_with_cands)."""
        sl = row.slate
        bits = sl.bits
        n = sl.n
        score = row.raw_pll + self.blend_log * sl.logratio + self.blend_dl1 * sl.dl1flag
        for b, w in self.prior_items:
            score = score + w * ((bits & b) != 0)
        admitted = self.static_mask(sl)
        if self.two_stage:
            base = admitted & ((bits & self.base_bits) != 0)
            extra = admitted & ~base
            if extra.any():
                ts = self.two_stage
                mode = ts.get("mode", "rel_max")
                thr = float(ts.get("threshold", 0.0))
                if mode == "rel_max":
                    if base.any():
                        ref = float(score[base].max())
                        keep = score > ref + thr
                    else:
                        fb = ts.get("fallback_abs")
                        keep = (score > float(fb)) if fb is not None else np.ones(n, bool)
                elif mode == "abs":
                    keep = score > thr
                elif mode == "rel_max_or_abs":
                    if base.any():
                        ref = float(score[base].max())
                        keep = score > ref + thr
                    else:
                        keep = score > float(ts.get("abs_fallback", 0.0))
                else:
                    raise ValueError(f"unknown two_stage mode {mode}")
                admitted = base | (extra & keep)
        if self.listwise and admitted.any():
            lw = self.listwise
            mode = lw.get("mode", "logsoftmax_pll")
            idx = np.nonzero(admitted)[0]
            if mode == "logsoftmax_pll":
                z = row.raw_pll[idx]
                m = float(z.max())
                if np.isfinite(m):
                    lse = m + math.log(float(np.exp(z - m).sum()))
                    score = score.copy()
                    score[idx] = score[idx] - lse
            elif mode == "logsoftmax_score":
                s = score[idx]
                m = float(s.max())
                if np.isfinite(m):
                    lse = m + math.log(float(np.exp(s - m).sum()))
                    score = score.copy()
                    score[idx] = s - lse
            elif mode == "zscore_pll":
                z = row.raw_pll[idx]
                mu, sd = float(z.mean()), float(z.std())
                if sd > 1e-9:
                    score = score.copy()
                    score[idx] = score[idx] - z + (z - mu) / sd
            elif mode == "slate_log":
                alpha = float(lw.get("alpha", 1.0))
                score = score.copy()
                score[idx] = score[idx] - alpha * math.log(len(idx))
            else:
                raise ValueError(f"unknown listwise mode {mode}")
        return admitted, score


def at(ma, mt, mf, tau):
    return {
        "tau": round(float(tau), 4),
        "flag_rate_scoreable": round(float((ma > tau).mean()), 4) if ma.size else None,
        "recall_true_correction_top": round(float((mt > tau).mean()), 4) if mt.size else None,
        "fp_rate": round(float((mf > tau).mean()), 4) if mf.size else None,
    }


def quantile_stats(vals):
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(a.mean()), 2), "median": float(np.median(a)),
            "max": int(a.max())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--out-dir", default=None, help="write probe JSON per variant here")
    ap.add_argument("--out-prefix", default=None,
                    help="filename prefix for probe JSONs (default: <lang>.probe)")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--report", default=None, help="combined report JSON path")
    ap.add_argument("--progress", type=int, default=10000)
    ap.add_argument("--pair-limit", type=int, default=0,
                    help="smoke runs: replay only the first N eval pairs (matches the harness)")
    ap.add_argument("--baseline", action="append", default=[],
                    help="NAME=frozen probe JSON to restate in the report (repeatable)")
    ap.add_argument("--dod-true-top", type=float, default=None,
                    help="report which variants clear this true-top @ FP 1%% floor")
    ap.add_argument("--dod-coverage", type=float, default=None,
                    help="report which variants clear this coverage floor")
    ap.add_argument("--note", default=None, help="free-text provenance note stored in the report")
    args = ap.parse_args()

    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    spec = json.loads(Path(args.variants).read_text())
    variants = [Variant(v, spec.get("blend", {})) for v in spec["variants"]]
    dump_blend = spec.get("dump_blend", {})
    dump_blend_t = (float(dump_blend.get("log", 0.0)), float(dump_blend.get("dl1", 0.0)))
    log(f"variants: {len(variants)}")

    table = load_table(args.confusion)
    log(f"table loaded: {len(table)} words")
    vocab = json.loads(Path(args.vocab).read_text())["word_to_idx"]
    ev = json.loads(Path(args.eval).read_text())
    log(f"eval: {len(ev['pairs'])} pairs")

    d = np.load(args.dump, allow_pickle=True)
    kind = d["kind"]
    dkey = d["key"]
    dtype_ = d["true_pos"]
    offs = d["offsets"]
    dmarg = d["margins"].astype(np.float64)
    recall_idx = np.nonzero(kind == 0)[0]
    clean_idx = np.nonzero(kind == 1)[0]
    log(f"dump: recall rows {len(recall_idx)}, clean rows {len(clean_idx)}, margins {dmarg.size}")

    slates: dict[str, Slate] = {}

    def get_slate(k: str) -> Slate:
        sl = slates.get(k)
        if sl is None:
            row_tbl = table.get(k, {})
            cands = [w for w in row_tbl if w in vocab and w != k]
            bits = np.array([codes_to_bits(row_tbl[c]) for c in cands], dtype=np.int64)
            sl = Slate(k, cands, bits, vocab[k], vocab)
            slates[k] = sl
        return sl

    def row_from_dump(i):
        k = str(dkey[i])
        sl = get_slate(k)
        m = dmarg[offs[i]:offs[i + 1]]
        if sl.n != len(m):
            raise RuntimeError(f"candidate/dump length mismatch for {k}: {sl.n} != {len(m)}")
        return Row(sl, m, dump_blend_t)

    acc = {v.name: {"ma": [], "mt": [], "mf": [], "slates": [], "covered": 0,
                    "unmatched": 0} for v in variants}

    # ---------------- recall side ----------------
    r = 0
    n_recall_rows = len(recall_idx)
    n_instances = 0
    pairs = ev["pairs"][:args.pair_limit] if args.pair_limit else ev["pairs"]
    for pi, pair in enumerate(pairs):
        typo, correction = pair["typo"], pair["correction"]
        if typo not in vocab or correction not in vocab:
            continue
        sl = get_slate(typo)
        full = sl.cands
        true_pos_full = full.index(correction) if correction in full else -1
        n_ctx = len(pair["contexts"])
        if not full:
            n_instances += n_ctx
            for v in variants:
                acc[v.name]["slates"].extend([0] * n_ctx)
            continue
        static_eval = {v.name: v.static_mask(sl) for v in variants}
        for _ci in range(n_ctx):
            n_instances += 1
            matched = False
            if r < n_recall_rows:
                ri = recall_idx[r]
                if (str(dkey[ri]) == typo
                        and int(dtype_[ri]) == true_pos_full
                        and (int(offs[ri + 1]) - int(offs[ri])) == sl.n):
                    row = row_from_dump(ri)
                    r += 1
                    matched = True
                    for vi, v in enumerate(variants):
                        a = acc[v.name]
                        admitted, score = v.evaluate(row)
                        n_acc = int(admitted.sum())
                        a["slates"].append(n_acc)
                        if n_acc == 0:
                            continue
                        a["ma"].append(float(score[admitted].max()))
                        if true_pos_full >= 0 and admitted[true_pos_full]:
                            a["covered"] += 1
                            a["mt"].append(float(score[true_pos_full]))
            if not matched:
                # unscoreable instance (no margin row): mirror the harness
                for v in variants:
                    a = acc[v.name]
                    adm = static_eval[v.name]
                    n_acc = int(adm.sum())
                    if v.two_stage:
                        # the gated harness path appends the ungated slate size,
                        # counts the instance unscoreable and does not count it
                        # covered (its gate cannot be evaluated without margins)
                        a["slates"].append(sl.n)
                        a["unmatched"] += 1
                    else:
                        a["slates"].append(n_acc)
                        if n_acc > 0:
                            a["unmatched"] += 1
                            if true_pos_full >= 0 and adm[true_pos_full]:
                                a["covered"] += 1
        if args.progress and (pi + 1) % args.progress == 0:
            log(f"recall pairs {pi + 1}/{len(pairs)} rows {r}/{n_recall_rows}")

    if r != n_recall_rows:
        raise RuntimeError(f"recall row alignment mismatch: consumed {r} of {n_recall_rows}")

    # ---------------- clean / FP side ----------------
    for j, ci in enumerate(clean_idx):
        row = row_from_dump(ci)
        for v in variants:
            admitted, score = v.evaluate(row)
            if admitted.any():
                acc[v.name]["mf"].append(float(score[admitted].max()))
        if args.progress and (j + 1) % args.progress == 0:
            log(f"clean rows {j + 1}/{len(clean_idx)}")
    log("replay done, computing metrics")

    report_variants = []
    out_dir = Path(args.out_dir) if args.out_dir else None
    prefix = args.out_prefix or f"{args.lang}.probe"
    for v in variants:
        a = acc[v.name]
        ma = np.asarray(a["ma"], dtype=np.float64)
        mt = np.asarray(a["mt"], dtype=np.float64)
        mf = np.asarray(a["mf"], dtype=np.float64)
        grid = [at(ma, mt, mf, t) for t in TAUS]
        qtaus = [float(np.quantile(mf, q)) for q in FP_ANCHORS] if mf.size else []
        operating = [at(ma, mt, mf, t) for t in qtaus]
        cov = round(a["covered"] / n_instances, 4) if n_instances else None
        doc = {
            "language": args.lang,
            "scorer": "pll",
            "replay": {
                "variant": v.name,
                "spec": v.spec,
                "dump_blend": spec.get("dump_blend", {}),
                "blend": spec.get("blend", {}),
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "coverage": {
                "n_instances": n_instances,
                "table_covered_instances": a["covered"],
                "table_coverage": cov,
                "slate_candidates": quantile_stats(a["slates"]),
                "scoreable_instances": int(ma.size),
                "unscoreable_instances": int(a["unmatched"]),
                "clean_eligible_tokens": int(mf.size),
            },
            "operating_points_fp_anchored": operating,
            "grid": grid,
        }
        op1 = operating[1] if len(operating) > 1 else None
        tt1 = op1["recall_true_correction_top"] if op1 else None
        log(f"{v.name:40s} cov={cov:.4f} slate_mean="
            f"{(doc['coverage']['slate_candidates'] or {}).get('mean')} "
            f"true-top@FP1%={tt1} tau={op1['tau'] if op1 else None}")
        dod = None
        if args.dod_true_top is not None and args.dod_coverage is not None and tt1 is not None:
            dod = bool(tt1 >= args.dod_true_top and cov >= args.dod_coverage)
        report_variants.append({
            "name": v.name,
            "family": family_of(v),
            "spec": v.spec,
            "coverage": cov,
            "covered_instances": a["covered"],
            "slate_candidates": doc["coverage"]["slate_candidates"],
            "scoreable_instances": int(ma.size),
            "clean_eligible_tokens": int(mf.size),
            "true_top_counts": [int((mt > t).sum()) for t in qtaus],
            "operating_points_fp_anchored": operating,
            **({"dod_pass": dod} if dod is not None else {}),
        })
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            safe = v.name.replace("/", "_")
            (out_dir / f"{prefix}.{safe}.json").write_text(json.dumps(doc, indent=1) + "\n")

    if args.report:
        baselines = {}
        for item in args.baseline:
            name, _, path = item.partition("=")
            frozen = json.loads(Path(path).read_text())
            baselines[name] = {
                "path": path,
                "coverage": frozen.get("coverage"),
                "operating_points_fp_anchored": frozen.get("operating_points_fp_anchored"),
            }
        rep = {
            "language": args.lang,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "method": ("offline replay of eval_realword_detection.py --dump-rows candidate margins "
                       "(exact harness metrics; the unfiltered slate reproduces the frozen probe)"),
            **({"note": args.note} if args.note else {}),
            "dump_blend": spec.get("dump_blend", {}),
            "blend": spec.get("blend", {}),
            "fp_anchors": FP_ANCHORS,
            **({"dod": {"true_top_fp1_min": args.dod_true_top,
                        "coverage_min": args.dod_coverage}}
               if args.dod_true_top is not None and args.dod_coverage is not None else {}),
            "baselines": baselines,
            "variants": report_variants,
        }
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(rep, indent=1) + "\n")
        log(f"wrote report {args.report}")
    return 0


def family_of(v: Variant) -> str:
    tags = []
    if v.two_stage:
        tags.append("two-stage")
    if v.gates:
        tags.append("structural gate")
    if v.prior:
        tags.append("source prior")
    if v.listwise:
        tags.append("listwise")
    if "blend" in v.spec:
        tags.append("blend tune")
    if v.spec.get("sources") is not None:
        tags.append("source subset")
    if not tags:
        tags.append("source subset")
    return " + ".join(tags)


if __name__ == "__main__":
    raise SystemExit(main())
