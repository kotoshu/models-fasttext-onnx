#!/usr/bin/env python3
"""Contextual feature reranker over the confusion-table slate (issue #511).

Scores each confusion candidate in sentence context with a masked-LM
pseudo-log-likelihood margin (fixed-tokenizer `realword_pll.MlmPllScorer`,
the #470 baseline) combined with frequency, edit-distance, provenance and
position features. One feature map serves two fitting objectives:

  pointwise  independent per-candidate binary logistic regression on
             "candidate is the intended correction" over synthetic error +
             clean instances (clean-instance candidates are all negatives);
  listwise   linear scorer trained with a softmax cross-entropy over
             [observed (score 0), candidates] with soft two-point targets:
             error -> q[true]=conf, q[obs]=1-conf; clean -> q[obs]=conf,
             q[candidates]=(1-conf)/K (the #478 distillation target shape).

Both objectives return a linear score w.phi(c); the harness margin vector is
that score aligned with the candidate slate (flag iff max_c score > tau,
true-top iff score(true) > tau). Because the frozen FP-anchored operating
point only depends on the ordering of candidate scores, only the direction w
matters. Weights are fit on synthetic GitHub-domain instances whose
fixed-tokenizer PLL margins come from `realword_pll_dump.py`; the frozen
eval is never used for fitting.

The feature list (FEATURE_NAMES) is also the ablation unit: `fit --features`
restricts the fit to a subset, `eval`/`ablate` report operating points on a
dump (e.g. the synthetic dev split or the frozen v2 fixed-tokenizer dump).

Usage:
  # fit on the synthetic train dump
  python scripts/realword_feat_reranker.py fit --dump github_pll.npz \
      --instances github_instances.jsonl --confusion eval/confusion/en.json \
      --vocab models/en/fasttext.en.vocab.json --objective pointwise \
      --out weights-pointwise.json
  # evaluate on a dump (dev replay / frozen replay)
  python scripts/realword_feat_reranker.py eval --model weights-pointwise.json \
      --dump github_pll.npz --instances github_instances.jsonl --split dev ...
  # harness probe: scripts/eval_realword_detection.py --scorer feat --feat-model weights.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realword_pll import MlmPllScorer, locate_slot, match_surface  # noqa: E402

FEATURE_NAMES = (
    "pll_margin",     # fixed-tokenizer PLL margin (cand - obs), nats
    "obs_pll",        # absolute PLL of the observed word (0 when unavailable)
    "log_rank_ratio", # log((rank_obs+1)/(rank_cand+1)) fastText vocab ranks
    "dl1", "dl2",     # confusion-table provenance codes
    "edit_dist",      # Levenshtein distance, capped at 3
    "len_log_ratio",  # log((len(cand)+1)/(len(obs)+1))
    "lcp_ratio",      # longest common prefix / len(obs)
    "lcs_ratio",      # longest common suffix / len(obs)
    "pos_rel",        # idx / (sentence tokens - 1)
    "pos_start", "pos_end",
    "log_sent_len",   # log1p(sentence tokens)
    "log_obs_rank", "log_cand_rank",
    "log_k",          # log1p(full slate size)
    "obs_cap",        # observed core starts uppercase
    "has_punct",      # observed token carries punctuation around the core
    "obs_len",        # observed core length
    "ascii_alpha",    # candidate is ASCII letters only
)
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
N_FEATURES = len(FEATURE_NAMES)

# Feature groups for the cumulative / leave-one-group-out ablations.
FEATURE_GROUPS = (
    ("pll", ("pll_margin",)),
    ("frequency", ("log_rank_ratio", "log_obs_rank", "log_cand_rank")),
    ("provenance", ("dl1", "dl2")),
    ("edit_distance", ("edit_dist", "len_log_ratio", "lcp_ratio", "lcs_ratio")),
    ("position", ("pos_rel", "pos_start", "pos_end", "log_sent_len",
                  "obs_cap", "has_punct", "obs_len")),
    ("obs_pll", ("obs_pll",)),
    ("slate", ("log_k",)),
    ("ascii", ("ascii_alpha",)),
)
GROUP_FEATURES = dict(FEATURE_GROUPS)

FP_ANCHORS = (0.995, 0.99, 0.98, 0.95, 0.90)


# ---------------------------------------------------------------------------
# feature map
# ---------------------------------------------------------------------------

def _lev(a: str, b: str, cap: int = 3) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap
    if la == lb:
        d = sum(x != y for x, y in zip(a, b))
        return d if d < cap else cap
    if la > lb:
        a, b, la, lb = b, a, lb, la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
        if min(prev) >= cap:
            return cap
    return prev[lb] if prev[lb] < cap else cap


def _lcp(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _lcs(a: str, b: str) -> int:
    return _lcp(a[::-1], b[::-1])


def _observed_core(sentence: str, idx: int, observed: str) -> str:
    span = locate_slot(sentence, idx)
    if span is None:
        return observed
    return sentence[span[0]:span[1]]


def candidate_features(observed: str, candidates: list[str], codes: dict,
                       vocab: dict, sentence: str, idx: int,
                       pll_margins: np.ndarray, obs_pll: float) -> np.ndarray:
    """(n_candidates, N_FEATURES) float32 feature matrix, row-aligned with
    `candidates`. Observed-word features are repeated on every candidate row
    (they shift the instance relative to the observed option, whose implicit
    score is 0)."""
    core = _observed_core(sentence, idx, observed)
    obs_key = observed if observed in vocab else core.lower()
    n_tok = max(len(sentence.split()), 1)
    obs_rank = vocab.get(obs_key, len(vocab))
    obs_len = max(len(obs_key), 1)
    obs_cap = 1.0 if core[:1].isupper() else 0.0
    tok_at_idx = ""
    parts = sentence.split()
    if 0 <= idx < len(parts):
        tok_at_idx = parts[idx]
    has_punct = 1.0 if tok_at_idx and not tok_at_idx.isalpha() else 0.0
    pos_rel = idx / max(n_tok - 1, 1)
    pos_start = 1.0 if idx == 0 else 0.0
    pos_end = 1.0 if idx == n_tok - 1 else 0.0
    log_sent_len = math.log1p(n_tok)
    log_obs_rank = math.log(obs_rank + 1.0)
    log_k = math.log1p(len(candidates))
    ops = 0.0 if not np.isfinite(obs_pll) else float(obs_pll)

    n = len(candidates)
    out = np.zeros((n, N_FEATURES), dtype=np.float32)
    for j, w in enumerate(candidates):
        cr = vocab.get(w, len(vocab))
        ed = _lev(obs_key, w)
        codes_w = codes.get(w, ())
        row = out[j]
        row[0] = float(pll_margins[j]) if np.isfinite(pll_margins[j]) else 0.0
        row[1] = ops
        row[2] = math.log((obs_rank + 1.0) / (cr + 1.0))
        row[3] = 1.0 if "dl1" in codes_w else 0.0
        row[4] = 1.0 if "dl2" in codes_w else 0.0
        row[5] = float(ed)
        row[6] = math.log((len(w) + 1.0) / (obs_len + 1.0))
        row[7] = _lcp(obs_key, w) / obs_len
        row[8] = _lcs(obs_key, w) / obs_len
        row[9] = pos_rel
        row[10] = pos_start
        row[11] = pos_end
        row[12] = log_sent_len
        row[13] = log_obs_rank
        row[14] = math.log(cr + 1.0)
        row[15] = log_k
        row[16] = obs_cap
        row[17] = has_punct
        row[18] = float(obs_len)
        row[19] = 1.0 if (w.isascii() and w.isalpha()) else 0.0
    return out


def score_rows(feats: np.ndarray, weights: np.ndarray, ascii_filter: bool) -> np.ndarray:
    """Linear score from a feature matrix; non-ASCII candidates are masked to
    -inf when the model was fit with the ASCII-alpha filter."""
    s = feats @ weights
    if ascii_filter:
        s = np.where(feats[:, FEATURE_INDEX["ascii_alpha"]] > 0.5, s, -np.inf)
    return s


# ---------------------------------------------------------------------------
# dump loading / fitting
# ---------------------------------------------------------------------------

def load_instances(path: str, ids=None) -> dict:
    """id -> instance record."""
    out = {}
    for line in open(path, encoding="utf-8"):
        it = json.loads(line)
        out[it.get("id", "")] = it
    return out


def dump_rows(dump_path: str, instances_path: str, confusion: dict, vocab: dict,
              split: str | None = "train"):
    """Yield per-instance (kind, split, observed, scores_true(-1 if none),
    max over candidates, candidate feature rows, labels, true_pos)."""
    z = np.load(dump_path, allow_pickle=True)
    kind = z["kind"]; key = z["key"]; tp = z["true_pos"]; offs = z["offsets"]
    marg = z["margins"]; obs_pll = z["obs_pll"]; keep = z["keep"]
    split_arr = z["split"] if "split" in z.files else None
    ids = z["ids"] if "ids" in z.files else None
    insts = load_instances(instances_path) if instances_path else None
    rows = []
    for i in range(len(kind)):
        if split is not None and split_arr is not None and str(split_arr[i]) != split:
            continue
        it = None
        if insts is not None and ids is not None:
            it = insts.get(str(ids[i]))
        if it is None:
            continue
        a, b = int(offs[i]), int(offs[i + 1])
        cands_full = it["candidates"]
        kidx = keep[a:b].astype(int)
        cands = [cands_full[j] for j in kidx]
        m = marg[a:b].astype(np.float64)
        feats = candidate_features(it["typo"], cands, confusion.get(it["typo"], {}),
                                   vocab, it["sentence"], it["idx"], m,
                                   float(obs_pll[i]))
        tpos = int(tp[i])
        mask = np.isfinite(m)
        if not mask.all():
            # unscoreable candidates cannot be scored by the harness scorer
            remap = np.cumsum(mask) - 1
            if tpos >= 0 and not mask[tpos]:
                tpos = -1
            elif tpos >= 0:
                tpos = int(remap[tpos])
            feats = feats[mask]
            m = m[mask]
        if len(m) == 0:
            continue
        rows.append({
            "kind": int(kind[i]), "observed": it["typo"],
            "sentence": it["sentence"], "idx": it["idx"],
            "feats": feats, "margins": m, "true_pos": tpos,
            "k_full": int(z["slate_size"][i]) if "slate_size" in z.files else len(cands_full),
        })
    return rows


def fit_pointwise(rows, feature_names, ascii_filter, C=1.0, seed=7,
                  hard_negatives=0):
    """Binary logistic regression on (candidate == true correction). Clean
    instances contribute negative rows only; the ASCII filter is a scoring
    mask, so it does not drop training rows.

    `hard_negatives > 0` mines the decision boundary: per instance only the
    K highest-PLL-margin non-true candidates are kept as negatives (plus the
    true correction for error instances), so the fit is not dominated by the
    easy majority of the slate."""
    from sklearn.linear_model import LogisticRegression
    X, y, w = [], [], []
    pll_col = FEATURE_INDEX["pll_margin"]
    for r in rows:
        f = r["feats"]
        n = len(f)
        if n == 0:
            continue
        tp = r["true_pos"] if (r["kind"] == 0 and r["true_pos"] >= 0) else -1
        if hard_negatives and n > hard_negatives + 1:
            order = np.argsort(-f[:, pll_col])
            neg = [int(j) for j in order if j != tp][:hard_negatives]
            keep = np.array(neg + ([tp] if tp >= 0 else []), dtype=np.int64)
            f = f[keep]
            n = len(f)
            tp = n - 1 if tp >= 0 else -1
        lab = np.zeros(n, dtype=np.int8)
        sw = np.ones(n, dtype=np.float32)
        if tp >= 0:
            lab[tp] = 1
            # compensate the candidate subsample: one positive stands for the full slate
            sw[tp] = max(1.0, (r["k_full"] - 1) / max(n - 1, 1))
        X.append(f); y.append(lab); w.append(sw)
    X = np.concatenate(X); y = np.concatenate(y); w = np.concatenate(w)
    cols = [FEATURE_INDEX[nm] for nm in feature_names]
    # standardise for conditioning, fold back into raw weights
    Xs = X[:, cols].astype(np.float64)
    mu = Xs.mean(axis=0); sd = Xs.std(axis=0); sd[sd == 0] = 1.0
    Z = (Xs - mu) / sd
    try:  # scikit-learn >= 1.10 renamed C -> alpha
        clf = LogisticRegression(alpha=1.0 / C, fit_intercept=False,
                                 max_iter=2000, solver="lbfgs")
    except TypeError:
        clf = LogisticRegression(C=C, fit_intercept=False, max_iter=2000,
                                 solver="lbfgs")
    clf.fit(Z, y, sample_weight=w)
    coef = clf.coef_[0]
    # Z = (X - mu)/sd  ->  w.X  with  w = coef/sd, intercept absorbed (irrelevant)
    weights = {nm: float(coef[k] / sd[k]) for k, nm in enumerate(feature_names)}
    return weights


def fit_listwise(rows, feature_names, ascii_filter, conf=0.99, l2=1e-4, seed=7):
    """Softmax over [observed (score 0), candidates]; soft two-point targets."""
    from scipy.optimize import minimize
    cols = [FEATURE_INDEX[nm] for nm in feature_names]
    allf = np.concatenate([r["feats"][:, cols] for r in rows if len(r["feats"])]).astype(np.float64)
    mu = allf.mean(axis=0); sd = allf.std(axis=0); sd[sd == 0] = 1.0
    groups = []
    for r in rows:
        f = (r["feats"][:, cols].astype(np.float64) - mu) / sd
        n = len(f)
        q = np.zeros(n + 1, dtype=np.float64)  # row 0 = observed
        if r["kind"] == 0 and r["true_pos"] >= 0:
            q[0] = 1.0 - conf
            q[1 + r["true_pos"]] = conf
        else:
            q[0] = conf
            q[1:] = (1.0 - conf) / max(n, 1)
        groups.append((f, q))
    d = len(cols)

    def loss_grad(w):
        loss = 0.0
        grad = np.zeros(d, dtype=np.float64)
        for f, q in groups:
            z = np.empty(len(f) + 1, dtype=np.float64)
            z[0] = 0.0
            z[1:] = f @ w
            zmax = z.max()
            ez = np.exp(z - zmax)
            s = ez.sum()
            p = ez / s
            loss -= float((q * np.log(np.maximum(p, 1e-300))).sum())
            g = p - q
            grad += g[1:] @ f
        loss += 0.5 * l2 * float(w @ w)
        grad += l2 * w
        return loss / max(len(groups), 1), grad / max(len(groups), 1)

    res = minimize(loss_grad, np.zeros(d), jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-10})
    w = res.x / sd
    return {nm: float(w[k]) for k, nm in enumerate(feature_names)}


def eval_rows(rows, model, ascii_filter: bool):
    """Harness operating points on dump rows: error score = true correction's
    candidate score; clean score = max candidate score."""
    w_full = np.zeros(N_FEATURES, dtype=np.float64)
    for k, v in model["weights"].items():
        if k in FEATURE_INDEX:
            w_full[FEATURE_INDEX[k]] = v
    et, em, cm = [], [], []
    top1 = []
    for r in rows:
        s = score_rows(r["feats"], w_full, ascii_filter)
        if r["kind"] == 0:
            if r["true_pos"] >= 0:
                et.append(float(s[r["true_pos"]]))
                top1.append(bool(np.argmax(s) == r["true_pos"]))
            em.append(float(s.max()) if s.size else -np.inf)
        else:
            cm.append(float(s.max()) if s.size else -np.inf)
    et = np.asarray(et); em = np.asarray(em); cm = np.asarray(cm)
    ops = []
    for q in FP_ANCHORS:
        tau = float(np.quantile(cm, q)) if cm.size else 0.0
        ops.append({
            "fp_anchor": round(1.0 - q, 4),
            "tau": round(tau, 4),
            "true_top": round(float((et > tau).mean()), 4) if et.size else None,
            "flag_rate": round(float((em > tau).mean()), 4) if em.size else None,
            "fp_rate": round(float((cm > tau).mean()), 4) if cm.size else None,
        })
    return {"n_error": int(len(et)), "n_clean": int(len(cm)),
            "top1": round(float(np.mean(top1)), 4) if top1 else None,
            "operating_points": ops}


def load_frozen_v2_dump(dump_path: str, confusion: dict, vocab: dict,
                        meta: str | None = None,
                        sentences_path: str | None = None,
                        obs_pll_path: str | None = None):
    """Load a `eval_realword_detection.py --dump-rows` v2 dump whose margins
    are the #439 blend (0.25 log-rank + 8 dl1) and recover the raw PLL margin
    (verified against en.probe.pll.fixed.json). `sentences_path` (a npz with
    the row-aligned `sentences` + `idx` arrays) makes the sentence features
    exact; `obs_pll_path` (from `realword_frozen_obs_pll.py`) supplies the
    observed-word absolute PLL. Models that use obs_pll need that array."""
    z = np.load(dump_path, allow_pickle=True)
    kind = z["kind"]; key = z["key"]; tp = z["true_pos"]; offs = z["offsets"]
    marg = z["margins"]
    meta_arr = np.load(meta) if meta and Path(meta).exists() else None
    sent_pair = None
    if sentences_path and Path(sentences_path).exists():
        sn = np.load(sentences_path, allow_pickle=True)
        if len(sn["sentences"]) == len(kind):
            sent_pair = (sn["sentences"], sn["idx"])
    obs_pll = None
    if obs_pll_path and Path(obs_pll_path).exists():
        op = np.load(obs_pll_path, allow_pickle=True)
        if len(op["obs_pll"]) == len(kind) and (op["key"] == key).all():
            obs_pll = op["obs_pll"]
    rows = []
    for i in range(len(kind)):
        t = str(key[i])
        c = confusion.get(t, {})
        cands = [w for w in c if w in vocab and w != t]
        m = marg[offs[i]:offs[i + 1]].astype(np.float64)
        oi = vocab.get(t, len(vocab))
        ci = np.array([vocab.get(w, len(vocab)) for w in cands], dtype=np.float64)
        lr = np.log((oi + 1.0) / (ci + 1.0))
        dl1 = np.array([1.0 if "dl1" in c[w] else 0.0 for w in cands])
        raw = m - 0.25 * lr - 8.0 * dl1
        if sent_pair is not None:
            sentence = str(sent_pair[0][i]); spos = int(sent_pair[1][i])
        else:
            spos = int(meta_arr["sent_pos"][i]) if meta_arr is not None else 0
            slen = int(meta_arr["sent_len"][i]) if meta_arr is not None else 1
            sentence = " ".join([t if k == spos else "x" for k in range(slen)])
        opv = float(obs_pll[i]) if obs_pll is not None else float("nan")
        feats = candidate_features(t, cands, c, vocab, sentence, spos, raw, opv)
        tpos = int(tp[i])
        mask = np.isfinite(raw)
        if not mask.all():
            remap = np.cumsum(mask) - 1
            if tpos >= 0 and not mask[tpos]:
                tpos = -1
            elif tpos >= 0:
                tpos = int(remap[tpos])
            feats = feats[mask]
        rows.append({"kind": int(kind[i]), "observed": t, "feats": feats,
                     "true_pos": tpos, "k_full": len(cands)})
    return rows


# ---------------------------------------------------------------------------
# harness scorer
# ---------------------------------------------------------------------------

class FeatureRerankerScorer:
    """`eval_realword_detection.py --scorer feat` scorer.

    Computes the fixed-tokenizer PLL margin online (MlmPllScorer), the
    candidate feature matrix and the linear model score. Unscoreable
    candidates get -inf. The model JSON carries `weights`, `features`,
    `objective` and `ascii_alpha_filter`.
    """

    def __init__(self, model_path, confusion_path, vocab_path,
                 pll_model="distilroberta-base", device="auto",
                 batch_size=256, max_pieces=8, amp=False):
        self.cfg = json.loads(Path(model_path).read_text())
        self.w = np.zeros(N_FEATURES, dtype=np.float64)
        for k, v in self.cfg["weights"].items():
            if k in FEATURE_INDEX:
                self.w[FEATURE_INDEX[k]] = float(v)
        self.ascii_filter = bool(self.cfg.get("ascii_alpha_filter", False))
        conf = json.loads(Path(confusion_path).read_text())
        self.confusion = conf["table"] if "table" in conf else conf
        self.vocab = json.loads(Path(vocab_path).read_text())["word_to_idx"]
        self.pll = MlmPllScorer(pll_model, device=device, batch_size=batch_size,
                                max_pieces=max_pieces, amp=amp)

    def _pll_margins(self, observed_core, candidates, sentence, idx):
        span = locate_slot(sentence, idx)
        if span is None:
            return None, None
        surfaces = [match_surface(c, observed_core) for c in candidates]
        plls = self.pll.pll(sentence, idx, [observed_core] + surfaces)
        if plls is None or observed_core not in plls:
            return None, None
        base = float(plls[observed_core])
        out = np.full(len(candidates), -np.inf, dtype=np.float64)
        for j, surf in enumerate(surfaces):
            if surf in plls:
                out[j] = float(plls[surf]) - base
        return out, base

    def margins_ctx_words(self, observed, candidates, sentence, idx):
        span = locate_slot(sentence, idx)
        if span is None:
            return None
        observed_core = sentence[span[0]:span[1]]
        pll_margins, obs_pll = self._pll_margins(observed_core, candidates,
                                                  sentence, idx)
        if pll_margins is None:
            return None
        feats = candidate_features(observed, candidates,
                                   self.confusion.get(observed, {}),
                                   self.vocab, sentence, idx, pll_margins, obs_pll)
        s = score_rows(feats, self.w, self.ascii_filter)
        return np.where(np.isfinite(pll_margins), s, -np.inf)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _conf_vocab(args):
    conf = json.loads(Path(args.confusion).read_text())
    conf = conf["table"] if "table" in conf else conf
    vocab = json.loads(Path(args.vocab).read_text())["word_to_idx"]
    return conf, vocab


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("fit", "eval", "ablate"):
        p = sub.add_parser(name)
        p.add_argument("--dump", required=True)
        p.add_argument("--instances", required=True)
        p.add_argument("--confusion", required=True)
        p.add_argument("--vocab", required=True)
        p.add_argument("--split", default="train")
        p.add_argument("--features", default="",
                       help="comma-separated FEATURE_NAMES subset (default: all)")
        p.add_argument("--ascii-filter", action="store_true")
        if name == "fit":
            p.add_argument("--objective", choices=("pointwise", "listwise"),
                           default="pointwise")
            p.add_argument("--out", required=True)
            p.add_argument("--C", type=float, default=1.0)
            p.add_argument("--hard-negatives", type=int, default=0,
                           help="pointwise: keep only the K highest-PLL-margin "
                                "negatives per instance (0 = all)")
            p.add_argument("--conf", type=float, default=0.99)
            p.add_argument("--l2", type=float, default=1e-4)
        if name in ("eval", "ablate"):
            p.add_argument("--model", default=None)
            p.add_argument("--out", default=None)
            p.add_argument("--dev-dump", default=None,
                           help="full-slate dev dump to score on (default: the "
                                "dev split of --dump)")
            p.add_argument("--objective", choices=("pointwise", "listwise"),
                           default="listwise")
            p.add_argument("--frozen", action="store_true",
                           help="dump is a harness --dump-rows v2 blend dump")
            p.add_argument("--meta", default=None,
                           help="sentence pos/len npz for --frozen")
            p.add_argument("--sentences", default=None,
                           help="row-aligned sentences/idx npz for --frozen")
            p.add_argument("--obs-pll", default=None,
                           help="row-aligned observed-word PLL npz for --frozen")
    args = ap.parse_args()
    conf, vocab = _conf_vocab(args)
    fnames = ([f.strip() for f in args.features.split(",") if f.strip()]
              if args.features else list(FEATURE_NAMES))
    for f in fnames:
        if f not in FEATURE_INDEX:
            raise SystemExit(f"unknown feature {f}")

    if args.cmd == "fit":
        rows = dump_rows(args.dump, args.instances, conf, vocab, split=args.split)
        print(f"fit rows: {len(rows)} instances, features={len(fnames)} "
              f"objective={args.objective}", flush=True)
        if args.objective == "pointwise":
            weights = fit_pointwise(rows, fnames, args.ascii_filter, C=args.C,
                                    hard_negatives=args.hard_negatives)
        else:
            weights = fit_listwise(rows, fnames, args.ascii_filter, conf=args.conf,
                                   l2=args.l2)
        model = {"features": fnames, "weights": weights,
                 "objective": args.objective,
                 "ascii_alpha_filter": bool(args.ascii_filter),
                 "dump": str(args.dump), "split": args.split}
        Path(args.out).write_text(json.dumps(model, indent=1) + "\n")
        # report the training split and the other split of the same dump
        for sp in ("train", "dev"):
            rr = dump_rows(args.dump, args.instances, conf, vocab, split=sp)
            if rr:
                res = eval_rows(rr, model, args.ascii_filter)
                print(sp, json.dumps(res), flush=True)
        print(f"wrote {args.out}")
        return 0

    if args.cmd == "eval":
        if args.frozen:
            rows = load_frozen_v2_dump(args.dump, conf, vocab, args.meta,
                                       args.sentences, args.obs_pll)
            model = json.loads(Path(args.model).read_text())
            res = eval_rows(rows, model, model.get("ascii_alpha_filter", False))
            print(json.dumps(res, indent=1))
            if args.out:
                Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
            return 0
        rows = dump_rows(args.dump, args.instances, conf, vocab, split=args.split)
        model = json.loads(Path(args.model).read_text())
        res = eval_rows(rows, model, model.get("ascii_alpha_filter", False))
        print(json.dumps(res, indent=1))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
        return 0

    # ablate: cumulative feature-group build-up and leave-one-group-out fits
    # on the training dump, scored on the full-slate dev dump when supplied.
    rows_tr = dump_rows(args.dump, args.instances, conf, vocab, split="train")
    dev_rows = None
    if args.dev_dump:
        dev_rows = dump_rows(args.dev_dump, args.instances, conf, vocab, split=None)
        print(f"dev full-slate rows: {len(dev_rows)}", flush=True)
    else:
        dev_rows = dump_rows(args.dump, args.instances, conf, vocab, split="dev")
    objective = args.objective
    ascii_filter = bool(args.ascii_filter)
    report = {"objective": objective, "ascii_alpha_filter": ascii_filter,
              "n_train": len(rows_tr), "n_dev": len(dev_rows),
              "dev_full_slate": bool(args.dev_dump), "configs": {}}

    def run_cfg(name, feats):
        if objective == "pointwise":
            wts = fit_pointwise(rows_tr, feats, ascii_filter)
        else:
            wts = fit_listwise(rows_tr, feats, ascii_filter)
        model = {"features": feats, "weights": wts}
        res = eval_rows(dev_rows, model, ascii_filter)
        op = next(o for o in res["operating_points"] if o["fp_anchor"] == 0.01)
        report["configs"][name] = {
            "features": list(feats), "weights": wts,
            "dev_top1": res["top1"], "dev_fp1_true_top": op["true_top"],
            "dev_operating_points": res["operating_points"],
        }
        print(f"{name:28s} features={len(feats):2d} dev top1 {res['top1']:.4f} "
              f"FP1 true-top {op['true_top']:.4f}", flush=True)

    # cumulative build-up in group order (+ all, all+ascii filter)
    cum = []
    for gname, gfeats in FEATURE_GROUPS:
        cum.extend(gfeats)
        run_cfg("cum_" + gname, list(cum))
    # leave-one-group-out from all features
    for gname, gfeats in FEATURE_GROUPS:
        sub = [f for f in FEATURE_NAMES if f not in gfeats]
        run_cfg("drop_" + gname, sub)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
