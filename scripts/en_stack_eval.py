#!/usr/bin/env python3
"""Issue #475: evaluate the n-best x accept-gate stack on one decode.

Input is a candidate JSONL from scripts/en_stack_decode.rb whose
candidates carry the #460 masked-LM margins (scripts/en_stack_score.py)
and, per candidate, the applied-edit trace the #459 accept head
consumes. Everything below is scored with the official NUS M2
alignment (per-sentence per-annotator counts from
scripts/en_accept_gate_m2.py, cumulative annotator selection replayed
exactly); key outputs are cross-checked against the m2scorer CLI.

Designs (p = #460 policy: filter x signal x alpha; T = accept threshold):
  nbest             select candidate p (never reverts to source by itself)
  accept_gate       keep the greedy edit set iff p_gate(greedy) >= T
  nbest_then_gate   select candidate p, keep it iff p_gate(selected) >= T
  gate_then_nbest   keep the greedy edit set iff p_gate(greedy) >= T,
                    then rerank with p among the kept sentences
  gate_filtered     among candidates with p_gate(candidate) >= T pick the
                    best under p; source when none passes

Honest selection:
  --cv               2-fold parity CV on this dataset (as #460): every
                     knob is chosen on one half and applied to the other
  --dev-selection    apply knobs chosen on another dataset's eval JSON
                     (its "selection" block) to this one
The dataset's own best grid point is always reported for reference
only (it is tuned on the scored data).

Usage:
  python scripts/en_stack_eval.py eval --candidates scored.jsonl \
      --m2 GOLD.m2 --name conll14_mc03 --out-dir OUT \
      --gate linear=gate.linear.json --gate gbdt=gate.gbdt.json \
      [--cv] [--dev-selection DEV.eval.json] \
      [--official-m2scorer /code/data/m2scorer/scripts/m2scorer.py] \
      [--write-outputs]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import en_accept_gate_m2 as m2  # noqa: E402
from en_stack_features import features, gate_probability  # noqa: E402
from nbest_rescore import FILTERS, M2_RE, build_policies, select_index  # noqa: E402

DESIGNS = ("nbest_then_gate", "gate_then_nbest", "gate_filtered_nbest")
TIE = 1e-12
DEFAULT_THRESHOLDS = [round(0.05 * i, 2) for i in range(21)]


# ---------- official-M2 replay over per-sentence options ---------------

def comp_f1(c, p, g):
    """levenshtein.comp_f1 at beta 0.5 (cumulative counts)."""
    den = 0.25 * g + p
    if den == 0.0:
        return 1.0 if c == 0.0 else 0.0
    return 1.25 * c / den


def metrics_of(c, p, g):
    prec = c / p if p else 1.0
    rec = c / g if g else 1.0
    den = 0.25 * prec + rec
    f = 1.25 * prec * rec / den if den > 0 else 0.0
    return {"precision": prec, "recall": rec, "f05": f,
            "tp": int(c), "proposed": int(p), "gold": int(g)}


def rounded(m):
    return {"precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
            "f05": round(m["f05"], 4), "tp": m["tp"],
            "proposed": m["proposed"], "gold": m["gold"]}


class Scorer:
    """Exact m2scorer replay for a per-sentence choice among fixed options.

    opts_stats[sid][opt] = [(annotator, correct, proposed, gold), ...] in
    the gold dict's annotator order; opt 0 is the source sentence.
    """

    def __init__(self, opts_stats):
        self.opts_stats = opts_stats
        self.n = len(opts_stats)
        self.O = max(len(o) for o in opts_stats)
        self.n_ann = [len(o[0]) for o in opts_stats]
        self.max_ann = max(self.n_ann)
        shape = (self.n, self.O)
        self.C = [np.zeros(shape, dtype=np.int64) for _ in range(self.max_ann)]
        self.P = [np.zeros(shape, dtype=np.int64) for _ in range(self.max_ann)]
        self.G = [np.zeros(shape, dtype=np.int64) for _ in range(self.max_ann)]
        for i, opts in enumerate(opts_stats):
            for j, ann_list in enumerate(opts):
                for a, (_ann, c, p, g) in enumerate(ann_list):
                    self.C[a][i, j] = c
                    self.P[a][i, j] = p
                    self.G[a][i, j] = g
        self.rows = np.arange(self.n)

    def counts(self, sel, idx=None):
        """(correct, proposed, gold) for option vector `sel` over `idx`."""
        if idx is None:
            idx = self.rows
        if self.max_ann == 1:
            s = sel[idx]
            return (int(self.C[0][idx, s].sum()), int(self.P[0][idx, s].sum()),
                    int(self.G[0][idx, s].sum()))
        s = sel[idx]
        c0 = self.C[0][idx, s].tolist()
        p0 = self.P[0][idx, s].tolist()
        g0 = self.G[0][idx, s].tolist()
        c1 = self.C[1][idx, s].tolist()
        p1 = self.P[1][idx, s].tolist()
        g1 = self.G[1][idx, s].tolist()
        n_ann = self.n_ann
        sc = sp = sg = 0.0
        for i, sid in enumerate(idx):
            tc = sc + c0[i]
            tp = sp + p0[i]
            tg = sg + g0[i]
            f = comp_f1(tc, tp, tg)
            bc, bp, bg = c0[i], p0[i], g0[i]
            if n_ann[sid] == 2:
                uc = sc + c1[i]
                up = sp + p1[i]
                ug = sg + g1[i]
                fu = comp_f1(uc, up, ug)
                if (fu > f or (fu == f and tc < uc)
                        or (fu == f and tc == uc and tp + 0.25 * tg > up + 0.25 * ug)):
                    bc, bp, bg = c1[i], p1[i], g1[i]
            sc += bc
            sp += bp
            sg += bg
        return int(sc), int(sp), int(sg)

    def score(self, sel, idx=None):
        return metrics_of(*self.counts(sel, idx))

    def f05(self, sel, idx=None):
        return self.score(sel, idx)["f05"]

    def chosen(self, sel, idx=None):
        """Per-sentence (correct, proposed, gold) of the chosen annotator."""
        if idx is None:
            idx = self.rows
        out = []
        if self.max_ann == 1:
            s = sel[idx]
            c = self.C[0][idx, s].tolist()
            p = self.P[0][idx, s].tolist()
            g = self.G[0][idx, s].tolist()
            return list(zip(c, p, g))
        sc = sp = sg = 0.0
        for sid in idx:
            anns = self.opts_stats[sid][sel[sid]]
            best = None
            for a, (_ann, c, p, g) in enumerate(anns):
                tc, tp, tg = sc + c, sp + p, sg + g
                f = comp_f1(tc, tp, tg)
                if best is None:
                    best = [f, tc, tp + 0.25 * tg, (c, p, g)]
                    continue
                if (f > best[0] or (f == best[0] and best[1] < tc)
                        or (f == best[0] and best[1] == tc and best[2] > tp + 0.25 * tg)):
                    best = [f, tc, tp + 0.25 * tg, (c, p, g)]
            out.append(best[3])
            sc += best[3][0]
            sp += best[3][1]
            sg += best[3][2]
        return out


def _ann_task(task):
    m2_dir, items = task
    out = {}
    for sid, src, gold, outs in items:
        uniq = list(dict.fromkeys(outs))
        pa = m2.annotator_stats(uniq, [src] * len(uniq), [gold] * len(uniq),
                                m2_dir=m2_dir)
        out[sid] = {s: [(ann, c, p, g) for ann, (c, p, g) in d.items()]
                    for s, d in zip(uniq, pa)}
    return out


def option_strings(rec):
    return [" ".join(rec["source"])] + [" ".join(c["tokens"])
                                        for c in rec["candidates"]]


def build_opts_stats(records, gold, m2_path, m2_dir, cache, workers):
    opts = [option_strings(r) for r in records]
    fp = hashlib.sha256()
    fp.update(Path(m2_path).read_bytes())
    for i, o in enumerate(opts):
        fp.update(f"\x00{i}\x00".join(o).encode())
    digest = fp.hexdigest()
    if cache and Path(cache).exists():
        with open(cache, "rb") as f:
            blob = pickle.load(f)
        if blob.get("fingerprint") == digest:
            print(f"ann stats cache hit: {cache}", flush=True)
            return blob["opts_stats"]
    items = [(i, " ".join(records[i]["source"]), gold[i], opts[i])
             for i in range(len(records))]
    chunks = []
    size = max(1, (len(items) + workers * 6 - 1) // (workers * 6))
    for i in range(0, len(items), size):
        chunks.append((m2_dir, items[i:i + size]))
    t0 = time.monotonic()
    by_sid = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(_ann_task, chunks):
            by_sid.update(part)
    print(f"ann stats: {len(items)} sentences, "
          f"{sum(len(o) for o in opts)} options in "
          f"{time.monotonic() - t0:.1f}s", flush=True)
    opts_stats = [[by_sid[i][s] for s in opts[i]] for i in range(len(items))]
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump({"fingerprint": digest, "opts_stats": opts_stats}, f)
    return opts_stats


# ---------- oracles ------------------------------------------------------

def oracle_masks(chosen):
    """#459 sentence-level oracles over per-sentence chosen stats."""
    clean = [(p - c) == 0 for c, p, _g in chosen]
    tp = sum(s[0] for s in chosen)
    prop = sum(s[1] for s in chosen)
    gold = sum(s[2] for s in chosen)
    fp = prop - tp
    fn = gold - tp
    d_all = 5 * tp + 4 * fp + fn
    f_all = 5 * tp / d_all if d_all else 0.0
    net = []
    for c, p, _g in chosen:
        if p == 0:
            net.append(True)
            continue
        sfp = p - c
        tp0, fp0, fn0 = tp - c, fp - sfp, fn + c
        d_rej = 5 * tp0 + 4 * fp0 + fn0
        f_rej = 5 * tp0 / d_rej if d_rej else 0.0
        net.append(f_all > f_rej)
    return clean, net


def nbest_oracle_selection(opts_stats):
    """#460 oracle: per sentence the option with the best sentence F0.5."""
    sel = np.empty(len(opts_stats), dtype=np.int64)
    for sid, opts in enumerate(opts_stats):
        best_key = None
        best_opt = 0
        for oi, ann_list in enumerate(opts):
            bf = bc = bp = 0.0
            for _ann, c, p, g in ann_list:
                f = comp_f1(c, p, g)
                if f > bf or (f == bf and c > bc):
                    bf, bc, bp = f, c, p
            key = (round(bf, 9), bc, -bp)
            if best_key is None or key > best_key:
                best_key, best_opt = key, oi
        sel[sid] = best_opt
    return sel


# ---------- n-best policies ---------------------------------------------

def rank_candidates(cands, pol):
    """Candidate indices in policy preference order (first = select_index)."""
    allowed = FILTERS[pol["filter"]]
    key = f"lm_{pol['signal']}"
    alpha = pol["alpha"]
    scored = []
    for i, c in enumerate(cands):
        if allowed is not None and c["kind"] not in allowed:
            continue
        s = c[key] if alpha == "lm_only" else c["delta_channel"] + alpha * c[key]
        scored.append([i, s])
    rank = []
    while scored:
        best = 0
        for j in range(1, len(scored)):
            if scored[j][1] > scored[best][1] + TIE:
                best = j
        rank.append(scored[best][0])
        scored.pop(best)
    return rank


def nbest_selections(records, policies):
    sel, ranks = {}, {}
    for pol in policies:
        s = np.empty(len(records), dtype=np.int64)
        r = []
        for sid, rec in enumerate(records):
            rk = rank_candidates(rec["candidates"], pol)
            if rk[0] != select_index(rec["candidates"], pol):
                raise SystemExit("rank/select_index disagreement")
            s[sid] = rk[0] + 1
            r.append(rk)
        sel[pol["name"]] = s
        ranks[pol["name"]] = r
    return sel, ranks


def policy_info(pol):
    return {"name": pol["name"], "signal": pol["signal"],
            "filter": pol["filter"], "alpha": pol["alpha"]}


def argmax_first(values, tol=TIE):
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best] + tol:
            best = i
    return best


def argmax_matrix(mat, tol=TIE):
    bi = bj = 0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] > mat[bi, bj] + tol:
                bi, bj = i, j
    return bi, bj


def gate_filter_pick(rank, prob, T):
    for ci in rank:
        if prob[ci] >= T:
            return ci + 1
    return 0


def combo_selection(design, pol, T, sel, ranks, probs, Pmat):
    s = sel[pol["name"]]
    if design == "nbest_then_gate":
        selprob = Pmat[np.arange(Pmat.shape[0]), s - 1]
        return np.where(selprob >= T, s, 0)
    if design == "gate_then_nbest":
        prob0 = Pmat[np.arange(Pmat.shape[0]), 0]
        return np.where(prob0 >= T, s, 0)
    if design == "gate_filtered_nbest":
        rk = ranks[pol["name"]]
        return np.array([gate_filter_pick(rk[i], probs[i], T)
                         for i in range(len(probs))], dtype=np.int64)
    raise ValueError(design)


def combo_matrices(scorer, policies, sel, ranks, probs, Pmat, thresholds, idx,
                   designs=DESIGNS):
    rows = np.arange(Pmat.shape[0])
    idxs = rows if idx is None else idx
    prob0 = Pmat[rows, 0]
    mats = {d: np.empty((len(policies), len(thresholds))) for d in designs}
    for pi, pol in enumerate(policies):
        s = sel[pol["name"]]
        selprob = Pmat[rows, s - 1]
        for ti, T in enumerate(thresholds):
            if "nbest_then_gate" in mats:
                mats["nbest_then_gate"][pi, ti] = scorer.f05(
                    np.where(selprob >= T, s, 0), idx)
            if "gate_then_nbest" in mats:
                mats["gate_then_nbest"][pi, ti] = scorer.f05(
                    np.where(prob0 >= T, s, 0), idx)
            if "gate_filtered_nbest" in mats:
                rk = ranks[pol["name"]]
                pick = np.array([gate_filter_pick(rk[i], probs[i], T)
                                 for i in idxs], dtype=np.int64)
                sel_d = np.zeros(Pmat.shape[0], dtype=np.int64)
                sel_d[idxs] = pick
                mats["gate_filtered_nbest"][pi, ti] = scorer.f05(sel_d, idx)
    return mats


def select_nbest(scorer, policies, sel, idx):
    vals = [scorer.f05(sel[p["name"]], idx) for p in policies]
    bi = argmax_first(vals)
    return policies[bi], vals[bi]


def select_gate(scorer, Pmat, thresholds, idx):
    rows = np.arange(Pmat.shape[0])
    prob0 = Pmat[rows, 0]
    vals = [scorer.f05(np.where(prob0 >= T, 1, 0), idx) for T in thresholds]
    ti = argmax_first(vals)
    return thresholds[ti], vals[ti]


def top_rows(mat, policies, thresholds, scorer, maker, k=25):
    order = sorted(((mat[i, j], i, j) for i in range(mat.shape[0])
                    for j in range(mat.shape[1])), key=lambda t: (-t[0], t[1], t[2]))
    out = []
    for f, i, j in order[:k]:
        out.append({**policy_info(policies[i]), "threshold": thresholds[j],
                    **rounded(scorer.score(maker(policies[i], thresholds[j])))})
    return out


# ---------- helpers ------------------------------------------------------

def load_records(path):
    recs = [json.loads(line) for line in open(path)]
    recs.sort(key=lambda r: r["id"])
    if [r["id"] for r in recs] != list(range(len(recs))):
        raise SystemExit(f"{path}: ids are not 0..n-1")
    for rec in recs:
        cands = rec["candidates"]
        if not cands or cands[0]["kind"] != "baseline" \
                or cands[0]["tokens"] != rec["baseline"]:
            raise SystemExit(f"{path}: first candidate must be the greedy baseline")
        for c in cands:
            for k in ("lm_slot", "lm_total"):
                if k not in c:
                    raise SystemExit(f"{path}: candidate lacks {k} — run en_stack_score.py")
    return recs


def lines_for(records, sel):
    out = []
    for rec, s in zip(records, sel):
        out.append(" ".join(rec["source"]) if s == 0
                   else " ".join(rec["candidates"][s - 1]["tokens"]))
    return out


def official_score(m2scorer, m2_path, lines, tmp):
    Path(tmp).write_text("\n".join(lines) + "\n")
    proc = subprocess.run([sys.executable, str(m2scorer), "--max_unchanged_words", "2",
                           str(tmp), str(m2_path)], capture_output=True, text=True,
                          check=True)
    m = M2_RE.search(proc.stdout)
    if m is None:
        raise RuntimeError(f"m2scorer output unparsed:\n{proc.stdout}\n{proc.stderr}")
    return {"P": float(m.group(1)), "R": float(m.group(2)), "F05": float(m.group(3))}


def stats_ms(values):
    s = sorted(values)
    if not s:
        return {}
    return {"median": round(s[len(s) // 2], 3), "mean": round(sum(s) / len(s), 3),
            "p90": round(s[min(len(s) - 1, int(len(s) * 0.9))], 3), "n": len(s)}


# ---------- eval ---------------------------------------------------------

def cmd_eval(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    thresholds = ([float(t) for t in args.thresholds.split(",") if t != ""]
                  if args.thresholds else list(DEFAULT_THRESHOLDS))
    records = load_records(args.candidates)
    srcs, gold = m2.parse_m2(args.m2)
    if len(gold) != len(records):
        raise SystemExit(f"candidates {len(records)} vs m2 {len(gold)} sentences")
    for i, rec in enumerate(records):
        if " ".join(rec["source"]) != srcs[i]:
            raise SystemExit(f"source mismatch at sentence {i}")
    gates = {}
    for spec in args.gate or []:
        name, path = spec.split("=", 1)
        gates[name] = json.load(open(path))
    if gates and any("applied" not in c for r in records for c in r["candidates"]):
        raise SystemExit("candidates carry no applied-edit trace — decode with "
                         "scripts/en_stack_decode.rb")
    policies = build_policies()
    by_name = {p["name"]: p for p in policies}
    m2_dir = args.m2_dir or os.environ.get("M2SCORER_DIR")
    opts_stats = build_opts_stats(records, gold, args.m2, m2_dir,
                                  out_dir / f"{args.name}.ann.pkl", args.workers)
    scorer = Scorer(opts_stats)
    sel, ranks = nbest_selections(records, policies)
    probs, gate_ms = {}, {}
    for gname, gate in gates.items():
        probs[gname], gate_ms[gname] = compute_gate_probs(records, gate)
    Pmats = {g: pad_probs(probs[g]) for g in gates}
    n = len(records)
    n_edited = sum(1 for r in records if r["baseline"] != r["source"])
    result = {
        "name": args.name, "candidates": args.candidates, "m2": args.m2,
        "n_sentences": n, "n_edited_greedy": n_edited,
        "thresholds": thresholds, "gates": list(gates),
    }

    # ---- baselines -----------------------------------------------------
    source_sel = np.zeros(n, dtype=np.int64)
    greedy_sel = np.ones(n, dtype=np.int64)
    result["baselines"] = {"source": rounded(scorer.score(source_sel)),
                           "greedy": rounded(scorer.score(greedy_sel))}

    # ---- n-best alone --------------------------------------------------
    nb_rows = []
    for pol in policies:
        m = scorer.score(sel[pol["name"]])
        nb_rows.append({**policy_info(pol), **rounded(m),
                        "changed_vs_greedy": int((sel[pol["name"]] != 1).sum())})
    nb_rows.sort(key=lambda r: -r["f05"])
    result["nbest"] = {
        "grid": nb_rows,
        "best_grid": nb_rows[0],
        "oracle": rounded(scorer.score(nbest_oracle_selection(opts_stats))),
    }

    # ---- accept gate alone ---------------------------------------------
    result["accept_gate"] = {}
    for gname in gates:
        Pmat = Pmats[gname]
        prob0 = Pmat[np.arange(n), 0]
        sweep = []
        for T in thresholds:
            keep = prob0 >= T
            m = scorer.score(np.where(keep, 1, 0))
            sweep.append({"threshold": T, **rounded(m),
                          "accepted_sentences": int(sum(
                              1 for i in range(n)
                              if keep[i] and len(records[i]["candidates"][0]["applied"]) > 0)),
                          "edited_sentences": n_edited})
        chosen = scorer.chosen(greedy_sel)
        clean, net = oracle_masks(chosen)
        result["accept_gate"][gname] = {
            "sweep": sweep,
            "best_grid": max(sweep, key=lambda r: r["f05"]),
            "oracle_clean": rounded(scorer.score(np.where(clean, 1, 0))),
            "oracle_net": rounded(scorer.score(np.where(net, 1, 0))),
            "gate_feature_ms_all_candidates": stats_ms(gate_ms[gname]),
        }

    # ---- combination grids ---------------------------------------------
    result["combination"] = {}
    full_mats = {}
    for design in DESIGNS:
        result["combination"][design] = {}
        for gname in gates:
            mats = combo_matrices(scorer, policies, sel, ranks, probs[gname],
                                  Pmats[gname], thresholds, None, (design,))
            mat = mats[design]
            full_mats[(design, gname)] = mat
            bi, bj = argmax_matrix(mat)
            maker = lambda pol, T, d=design, g=gname: combo_selection(  # noqa: E731
                d, pol, T, sel, ranks, probs[g], Pmats[g])
            # reference family of #460: total signal, revert_only filter
            fam = [i for i, p in enumerate(policies)
                   if p["signal"] == "total" and p["filter"] == "revert_only"]
            # T = 0 accepts everything: every design must reduce to n-best alone
            nb_f05 = {r["name"]: r["f05"] for r in nb_rows}
            for pi, pol in enumerate(policies):
                if abs(mat[pi, 0] - nb_f05[pol["name"]]) > 1e-4:
                    raise SystemExit(f"{design}/{gname}: T=0 row differs from "
                                     f"n-best alone for {pol['name']}")
            result["combination"][design][gname] = {
                "best_grid": {**policy_info(policies[bi]), "threshold": thresholds[bj],
                              **rounded(scorer.score(maker(policies[bi], thresholds[bj])))},
                "top": top_rows(mat, policies, thresholds, scorer, maker),
                "f05_total_revert_only": {
                    "alphas": [policies[i]["alpha"] for i in fam],
                    "thresholds": thresholds,
                    "f05": [[round(mat[i, j], 4) for j in range(len(thresholds))]
                            for i in fam],
                },
            }

    # ---- this dataset's own selection (dev knobs when run on dev) -------
    pol_nb, f_nb = select_nbest(scorer, policies, sel, None)
    selection = {
        "nbest_policy": {**policy_info(pol_nb),
                         "metrics": rounded(scorer.score(sel[pol_nb["name"]]))},
        "gate_threshold": {}, "independent": {}, "joint": {},
    }
    for gname in gates:
        T, f = select_gate(scorer, Pmats[gname], thresholds, None)
        selection["gate_threshold"][gname] = {
            "threshold": T,
            "metrics": rounded(scorer.score(np.where(Pmats[gname][np.arange(n), 0] >= T, 1, 0))),
        }
    for design in DESIGNS:
        selection["independent"][design] = {}
        selection["joint"][design] = {}
        for gname in gates:
            s = combo_selection(design, pol_nb, selection["gate_threshold"][gname]["threshold"],
                                sel, ranks, probs[gname], Pmats[gname])
            selection["independent"][design][gname] = {
                "policy": policy_info(pol_nb),
                "threshold": selection["gate_threshold"][gname]["threshold"],
                "metrics": rounded(scorer.score(s)),
            }
            bi, bj = argmax_matrix(full_mats[(design, gname)])
            s = combo_selection(design, policies[bi], thresholds[bj],
                                sel, ranks, probs[gname], Pmats[gname])
            selection["joint"][design][gname] = {
                "policy": policy_info(policies[bi]), "threshold": thresholds[bj],
                "metrics": rounded(scorer.score(s)),
            }
    result["selection"] = selection

    # ---- oracles on top of the selected n-best policy -------------------
    chosen_nb = scorer.chosen(sel[pol_nb["name"]])
    clean_nb, net_nb = oracle_masks(chosen_nb)
    base_nb = sel[pol_nb["name"]]
    result["oracles"] = {
        "note": "gate oracles keep/revert whole sentences with gold knowledge; "
                "nbest_candidates chooses the best candidate per sentence",
        "nbest_candidates": result["nbest"]["oracle"],
        "gate_on_greedy": {g: {"clean": result["accept_gate"][g]["oracle_clean"],
                               "net": result["accept_gate"][g]["oracle_net"]}
                           for g in gates},
        "gate_on_nbest_selected": {"policy": policy_info(pol_nb),
                                   "clean": rounded(scorer.score(np.where(clean_nb, base_nb, 0))),
                                   "net": rounded(scorer.score(np.where(net_nb, base_nb, 0)))},
    }

    # ---- 2-fold parity CV ------------------------------------------------
    outputs = {"source": source_sel, "greedy": greedy_sel,
               "nbest_oracle": nbest_oracle_selection(opts_stats)}
    if args.cv:
        folds = {"a": np.arange(0, n, 2), "b": np.arange(1, n, 2)}
        cv = {"folds": {k: int(len(v)) for k, v in folds.items()}}
        choice, cv_sel = {}, np.empty(n, dtype=np.int64)
        for test in ("a", "b"):
            train = "b" if test == "a" else "a"
            pol, f = select_nbest(scorer, policies, sel, folds[train])
            choice[test] = {"policy": policy_info(pol), "train_f05": round(f, 4)}
            cv_sel[folds[test]] = sel[pol["name"]][folds[test]]
        cv["nbest"] = {"fold_choice": choice, "metrics": rounded(scorer.score(cv_sel))}
        outputs["nbest_cv"] = cv_sel
        cv["accept_gate"] = {}
        for gname in gates:
            Pmat = Pmats[gname]
            prob0 = Pmat[np.arange(n), 0]
            choice, cv_sel = {}, np.empty(n, dtype=np.int64)
            for test in ("a", "b"):
                train = "b" if test == "a" else "a"
                T, f = select_gate(scorer, Pmat, thresholds, folds[train])
                choice[test] = {"threshold": T, "train_f05": round(f, 4)}
                cv_sel[folds[test]] = np.where(prob0 >= T, 1, 0)[folds[test]]
            cv["accept_gate"][gname] = {"fold_choice": choice,
                                        "metrics": rounded(scorer.score(cv_sel))}
            outputs[f"gate_{gname}_cv"] = cv_sel
        cv["independent"], cv["joint"] = {}, {}
        for design in DESIGNS:
            cv["independent"][design], cv["joint"][design] = {}, {}
            for gname in gates:
                choice, cv_sel = {}, np.empty(n, dtype=np.int64)
                for test in ("a", "b"):
                    train = "b" if test == "a" else "a"
                    pol, f = select_nbest(scorer, policies, sel, folds[train])
                    T, fg = select_gate(scorer, Pmats[gname], thresholds, folds[train])
                    choice[test] = {"policy": policy_info(pol), "threshold": T,
                                    "train_f05": round(scorer.f05(
                                        combo_selection(design, pol, T, sel, ranks,
                                                        probs[gname], Pmats[gname]),
                                        folds[train]), 4)}
                    cv_sel[folds[test]] = combo_selection(
                        design, pol, T, sel, ranks, probs[gname], Pmats[gname])[folds[test]]
                cv["independent"][design][gname] = {
                    "fold_choice": choice, "metrics": rounded(scorer.score(cv_sel))}
                outputs[f"combo_{design}_{gname}_cv_independent"] = cv_sel
                # joint: (policy, threshold) maximising the train half
                choice, cv_sel = {}, np.empty(n, dtype=np.int64)
                for test in ("a", "b"):
                    train = "b" if test == "a" else "a"
                    mat = combo_matrices(scorer, policies, sel, ranks, probs[gname],
                                         Pmats[gname], thresholds, folds[train],
                                         (design,))[design]
                    bi, bj = argmax_matrix(mat)
                    choice[test] = {**policy_info(policies[bi]),
                                    "threshold": thresholds[bj],
                                    "train_f05": round(mat[bi, bj], 4)}
                    cv_sel[folds[test]] = combo_selection(
                        design, policies[bi], thresholds[bj], sel, ranks,
                        probs[gname], Pmats[gname])[folds[test]]
                cv["joint"][design][gname] = {
                    "fold_choice": choice, "metrics": rounded(scorer.score(cv_sel))}
                outputs[f"combo_{design}_{gname}_cv_joint"] = cv_sel
        result["cv"] = cv

    # ---- apply a dev selection to this dataset ---------------------------
    if args.dev_selection:
        dev = json.load(open(args.dev_selection))["selection"]
        applied = {"source": args.dev_selection}
        pol = by_name[dev["nbest_policy"]["name"]]
        s_nb = sel[pol["name"]]
        applied["nbest"] = {"policy": policy_info(pol),
                            "changed_vs_greedy": int((s_nb != 1).sum()),
                            "metrics": rounded(scorer.score(s_nb))}
        outputs["nbest_dev"] = s_nb
        chosen_dev = scorer.chosen(s_nb)
        clean_dev, net_dev = oracle_masks(chosen_dev)
        applied["stack_oracle"] = {
            "note": "gold-knowledge gate oracle on the dev-selected n-best "
                    "edit set (keep it or revert the whole sentence to source)",
            "policy": policy_info(pol),
            "clean": rounded(scorer.score(np.where(clean_dev, s_nb, 0))),
            "net": rounded(scorer.score(np.where(net_dev, s_nb, 0))),
        }
        applied["accept_gate"] = {}
        for gname in gates:
            if gname not in dev["gate_threshold"]:
                continue
            T = dev["gate_threshold"][gname]["threshold"]
            s = np.where(Pmats[gname][np.arange(n), 0] >= T, 1, 0)
            applied["accept_gate"][gname] = {
                "threshold": T, "changed_vs_greedy": int((s != 1).sum()),
                "metrics": rounded(scorer.score(s))}
            outputs[f"gate_{gname}_dev"] = s
        for mode in ("independent", "joint"):
            applied[mode] = {}
            for design in DESIGNS:
                applied[mode][design] = {}
                for gname in gates:
                    cfg = dev[mode].get(design, {}).get(gname)
                    if cfg is None:
                        continue
                    s = combo_selection(design, by_name[cfg["policy"]["name"]],
                                        cfg["threshold"], sel, ranks,
                                        probs[gname], Pmats[gname])
                    applied[mode][design][gname] = {
                        "policy": cfg["policy"], "threshold": cfg["threshold"],
                        "changed_vs_greedy": int((s != 1).sum()),
                        "metrics": rounded(scorer.score(s))}
                    outputs[f"combo_{design}_{gname}_dev_{mode}"] = s
        result["dev_selection_applied"] = applied

    # ---- write outputs + official cross-check ---------------------------
    if args.write_outputs:
        for tag, s in outputs.items():
            path = out_dir / f"{args.name}__{tag}.txt"
            path.write_text("\n".join(lines_for(records, s)) + "\n")
    if args.official_m2scorer:
        official = {}
        with tempfile.TemporaryDirectory() as tmp:
            for tag, s in outputs.items():
                fast = rounded(scorer.score(s))
                off = official_score(args.official_m2scorer, args.m2,
                                     lines_for(records, s), Path(tmp) / "sys.txt")
                official[tag] = {
                    "fast": fast, "official": off,
                    "match": (round(fast["precision"], 4) == off["P"]
                              and round(fast["recall"], 4) == off["R"]
                              and round(fast["f05"], 4) == off["F05"]),
                }
        result["official_cross_check"] = official
        bad = [t for t, v in official.items() if not v["match"]]
        print("official cross-check mismatches:", bad, flush=True)

    path = out_dir / f"{args.name}.eval.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("EVAL_PATH", path, flush=True)
    summary = {"name": args.name, "baselines": result["baselines"],
               "nbest_best_grid": result["nbest"]["best_grid"],
               "nbest_oracle": result["nbest"]["oracle"]}
    if args.cv:
        summary["cv"] = {"nbest": result["cv"]["nbest"]["metrics"],
                         "accept_gate": {g: result["cv"]["accept_gate"][g]["metrics"]
                                         for g in gates}}
    if args.dev_selection:
        summary["dev_applied"] = result["dev_selection_applied"]
    print("SUMMARY", json.dumps(summary), flush=True)
    return 0


def compute_gate_probs(records, gate):
    freq = gate.get("freq")
    probs, ms = [], []
    for rec in records:
        t0 = time.perf_counter()
        row = [gate_probability(gate, features(rec["source"], c["applied"], freq))
               for c in rec["candidates"]]
        ms.append((time.perf_counter() - t0) * 1000.0)
        probs.append(row)
    return probs, ms


def pad_probs(probs):
    n = len(probs)
    k = max(len(p) for p in probs)
    P = np.full((n, k), -1.0)
    for i, p in enumerate(probs):
        P[i, :len(p)] = p
    return P


# ---------- latency ------------------------------------------------------

def cmd_latency(args):
    """Per-sentence latency of the stacked pipeline vs the single decode.

    Design nbest_then_gate pays stack decode + PLL + gate on every
    sentence. Design gate_then_nbest gates the greedy edit set first and
    only pays PLL on accepted sentences (candidate generation shares the
    greedy forward passes, so stack decode is paid either way).
    """
    base = {json.loads(l)["id"]: json.loads(l) for l in open(args.baseline_timing)}
    stack = {json.loads(l)["id"]: json.loads(l) for l in open(args.stack_timing)}
    gate = json.load(open(args.gate))
    freq = gate.get("freq")
    policies = {p["name"]: p for p in build_policies()}
    pol = policies[args.policy]
    rows = []
    for sid in sorted(stack):
        rec = stack[sid]
        rk = rank_candidates(rec["candidates"], pol)
        cand = rec["candidates"][rk[0]]
        t0 = time.perf_counter()
        p_sel = gate_probability(gate, features(rec["source"], cand["applied"], freq))
        t1 = time.perf_counter()
        p_gre = gate_probability(gate, features(rec["source"],
                                                rec["candidates"][0]["applied"], freq))
        t2 = time.perf_counter()
        rows.append({
            "id": sid,
            "baseline_decode_ms": base[sid]["decode_ms"],
            "stack_decode_ms": rec["decode_ms"],
            "pll_ms": rec.get("pll_ms"),
            "pll_rows": rec.get("pll_rows"),
            "gate_sel_ms": round((t1 - t0) * 1000.0, 4),
            "gate_greedy_ms": round((t2 - t1) * 1000.0, 4),
            "prob_selected": round(p_sel, 6),
            "prob_greedy": round(p_gre, 6),
            "accepted_selected": bool(p_sel >= args.threshold),
            "accepted_greedy": bool(p_gre >= args.threshold),
            "same_baseline": base[sid]["baseline"] == rec["baseline"],
        })
    out = {"policy": args.policy, "threshold": args.threshold,
           "gate": args.gate, "n_sentences": len(rows),
           "baseline_agrees_with_stack": all(r["same_baseline"] for r in rows),
           "rows": rows}
    for key in ("baseline_decode_ms", "stack_decode_ms", "pll_ms",
                "gate_sel_ms", "gate_greedy_ms"):
        vals = [r[key] for r in rows if r[key] is not None]
        out[key] = stats_ms(vals)
    if all(r["pll_ms"] is not None for r in rows):
        tot_a = [r["stack_decode_ms"] + r["pll_ms"] + r["gate_sel_ms"] for r in rows]
        tot_b = [r["stack_decode_ms"] + r["gate_greedy_ms"]
                 + (r["pll_ms"] if r["accepted_greedy"] else 0.0) for r in rows]
        bd = out["baseline_decode_ms"]
        out["nbest_then_gate"] = {
            "combined_ms": stats_ms(tot_a),
            "ratio_vs_single_decode": {
                "median": round(stats_ms(tot_a)["median"] / bd["median"], 3),
                "mean": round(stats_ms(tot_a)["mean"] / bd["mean"], 3),
            },
            "labels": ["stack_decode", "pll_scored_candidates", "gate_selected"],
        }
        out["gate_then_nbest"] = {
            "combined_ms": stats_ms(tot_b),
            "ratio_vs_single_decode": {
                "median": round(stats_ms(tot_b)["median"] / bd["median"], 3),
                "mean": round(stats_ms(tot_b)["mean"] / bd["mean"], 3),
            },
            "accepted_fraction": round(sum(1 for r in rows if r["accepted_greedy"]) / len(rows), 3),
            "labels": ["stack_decode", "gate_greedy", "pll_only_if_accepted"],
        }
        out["stack_decode_ratio_vs_single"] = {
            "median": round(out["stack_decode_ms"]["median"] / bd["median"], 3),
            "mean": round(out["stack_decode_ms"]["mean"] / bd["mean"], 3),
        }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print("LATENCY", json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--candidates", required=True)
    e.add_argument("--m2", required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--gate", action="append", default=[],
                   help="NAME=gate.json (repeatable)")
    e.add_argument("--thresholds", default="")
    e.add_argument("--m2-dir", default=None)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--cv", action="store_true")
    e.add_argument("--dev-selection", default=None)
    e.add_argument("--official-m2scorer", default=None)
    e.add_argument("--write-outputs", action="store_true")
    e.set_defaults(func=cmd_eval)
    l = sub.add_parser("latency")
    l.add_argument("--baseline-timing", required=True)
    l.add_argument("--stack-timing", required=True,
                   help="scored stack timing JSONL (carries pll_ms)")
    l.add_argument("--gate", required=True)
    l.add_argument("--policy", required=True)
    l.add_argument("--threshold", type=float, required=True)
    l.add_argument("--out", required=True)
    l.set_defaults(func=cmd_latency)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
