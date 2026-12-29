#!/usr/bin/env python3
"""Issue #459: train the en sentence-level edit-acceptance head.

Reads decode traces (scripts/en_accept_gate_decode.rb --trace) together
with the gold M2 file for the same sentences, attributes official-M2
(correct, proposed, gold) counts per sentence, labels each edited
sentence by whether accepting its edit set improves CoNLL F0.5 (the
exact marginal decision at the corpus's accept-all operating point),
and fits a sentence-level accept classifier over the trace features.

Outputs the gate JSON consumed by scripts/en_accept_gate_decode.rb
(--gate / --accept-threshold).

Usage:
  python3 scripts/en_accept_gate_train.py \
      --train TRACE.jsonl M2 [--train TRACE2.jsonl M2_2 ...] \
      --dev DEV_TRACE.jsonl DEV.m2 \
      --out gate.json --summary summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import en_accept_gate_m2 as m2  # noqa: E402

# Canonical feature order — must match EnAcceptGate::FEATURES in
# scripts/en_accept_gate_decode.rb (asserted at load).
FEATURES = [
    "n_edits", "log_n_edits", "n_rounds", "max_round", "frac_round1",
    "min_conf", "mean_conf", "max_conf", "sum_log_conf", "mean_log_conf",
    "min_keep_conf", "mean_keep_conf", "max_keep_conf", "sum_log_keep",
    "min_margin", "mean_margin", "max_margin", "sum_log_margin_ratio",
    "n_replace", "n_append", "n_delete", "n_transform_case",
    "n_transform_verb", "n_merge",
    "n_punct_edit", "n_closed_edit", "n_open_replace", "n_word_append",
    "n_punct_append",
    "n_conf_lt_03", "n_conf_lt_05", "n_conf_lt_07",
    "n_tokens", "edit_density", "unk_rate_source",
    "mean_freq_before", "min_freq_before", "mean_freq_after",
    "min_freq_after", "mean_delta_freq", "min_delta_freq",
    "n_freq_before_zero", "n_freq_after_zero", "n_freq_increased",
    "n_case_only_change", "n_repeat_before_token",
    "mean_len_before", "mean_len_after", "mean_len_delta",
    "mean_conf_replace", "mean_conf_append", "mean_conf_delete",
    "has_delete", "has_append", "has_merge", "has_transform",
    "mean_conf_gap", "min_conf_gap", "n_before_cap_midsent",
]


def assert_features(trace_paths):
    for p in trace_paths:
        with open(p) as f:
            first = json.loads(f.readline())
        keys = set(first["features"].keys())
        missing = [k for k in FEATURES if k not in keys]
        extra = [k for k in keys if k not in FEATURES]
        if missing or extra:
            raise SystemExit(f"feature mismatch in {p}: missing={missing} extra={extra}")


def load_dataset(trace_path, m2_path, label_mode="net"):
    recs = []
    with open(trace_path) as f:
        for line in f:
            recs.append(json.loads(line))
    cands = [" ".join(r["corr"]) for r in recs]
    srcs, gold = m2.parse_m2(m2_path)
    if len(srcs) != len(recs):
        raise SystemExit(f"{trace_path}: {len(recs)} trace lines vs {len(srcs)} m2 sentences")
    stats = m2.per_sentence_stats(cands, srcs, gold)
    TP = sum(s[0] for s in stats)
    PROPOSED = sum(s[1] for s in stats)
    GOLD = sum(s[2] for s in stats)
    FP = PROPOSED - TP
    FN = GOLD - TP
    denom = 5 * TP + 4 * FP + FN
    f_accept = 5 * TP / denom if denom else 0.0

    rows = []
    for rec, (tp, prop, g) in zip(recs, stats):
        if prop == 0:
            continue
        fp = prop - tp
        tp0, fp0, fn0 = TP - tp, FP - fp, FN + tp
        den0 = 5 * tp0 + 4 * fp0 + fn0
        f_rej = 5 * tp0 / den0 if den0 else 0.0
        net = 1 if f_accept > f_rej else 0
        clean = 1 if fp == 0 else 0
        rows.append({
            "features": rec["features"],
            "n_edits": rec["n_edits"],
            "label_net": net,
            "label_clean": clean,
            "tp": tp, "fp": fp, "gold": g,
        })
    meta = {
        "trace": trace_path, "m2": m2_path,
        "sentences": len(recs), "edited_sentences": len(rows),
        "accept_all": {"tp": TP, "proposed": PROPOSED, "gold": GOLD,
                       "precision": round(TP / PROPOSED, 4) if PROPOSED else 0.0,
                       "recall": round(TP / GOLD, 4) if GOLD else 0.0,
                       "f05": round(m2.summarize(stats)["f05"], 4)},
        "label_net_positive": sum(r["label_net"] for r in rows),
        "label_clean_positive": sum(r["label_clean"] for r in rows),
    }
    return rows, meta


def X_of(rows):
    return [[float(r["features"].get(k, 0.0)) for k in FEATURES] for r in rows]


def export_linear(clf, scaler):
    coef = clf.coef_[0]
    return {
        "format": "linear",
        "features": FEATURES,
        "weights": [float(x) for x in coef],
        "means": [float(x) for x in scaler.mean_],
        "scales": [float(x) for x in scaler.scale_],
        "intercept": float(clf.intercept_[0]),
    }


def export_gbdt(clf, ytr=None):
    # sklearn GradientBoostingClassifier: raw = init + lr * sum tree values
    # (binary log-loss); tree_.value holds [.., 1] leaf values already
    # in raw-margin units. sklearn >=1.10 fits init_ as a
    # DummyClassifier(strategy="prior") whose logit prior is the initial
    # raw margin; older versions kept LogOddsEstimator.prior/constant_.
    import math
    import numpy as np
    trees = []
    for est in clf.estimators_[:, 0]:
        t = est.tree_
        trees.append({
            "feature": [int(x) for x in t.feature],
            "threshold": [float(x) for x in t.threshold],
            "left": [int(x) for x in t.children_left],
            "right": [int(x) for x in t.children_right],
            "value": [float(v[0][0]) for v in t.value],
        })
    init_est = clf.init_
    cp = getattr(init_est, "class_prior_", None)
    if cp is not None and len(cp) == 2:
        p = float(cp[1])
        init = math.log(p / (1 - p))
    else:
        init = None
        for attr in ("constant_", "constant"):
            c = getattr(init_est, attr, None)
            if c is not None:
                arr = np.asarray(c, dtype=float).ravel()
                if arr.size == 1:
                    init = float(arr[0])
                    break
        if init is None:
            p = float(np.mean(ytr))
            init = math.log(p / (1 - p))
    return {
        "format": "gbdt",
        "features": FEATURES,
        "init": init,
        "learning_rate": float(clf.learning_rate),
        "trees": trees,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", action="append", required=True,
                    help="TRACE.jsonl M2 pairs (repeatable)")
    ap.add_argument("--dev", nargs=2, action="append", default=[],
                    help="DEV_TRACE.jsonl DEV.m2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--label", choices=["net", "clean"], default="net")
    ap.add_argument("--model", choices=["linear", "gbdt", "both"], default="both")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--freq", default="", help="embed freq table in gate JSON")
    args = ap.parse_args()

    traces = [pair[0] for pair in args.train] + [pair[0] for pair in args.dev]
    assert_features(traces)

    train_rows = []
    metas = []
    for trace, m2p in args.train:
        rows, meta = load_dataset(trace, m2p, args.label)
        train_rows.extend(rows)
        metas.append(meta)
    dev_sets = []
    for trace, m2p in args.dev:
        rows, meta = load_dataset(trace, m2p, args.label)
        dev_sets.append((rows, meta))

    lk = "label_net" if args.label == "net" else "label_clean"
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    Xtr = np.array(X_of(train_rows), dtype=float)
    ytr = np.array([r[lk] for r in train_rows], dtype=int)
    print(f"train rows {len(train_rows)} pos {ytr.sum()} ({ytr.mean():.3f})", flush=True)

    summary = {"train_meta": metas, "label": args.label,
               "dev": [], "models": {}}
    for rows, meta in dev_sets:
        summary["dev"].append({
            "trace": meta["trace"], "sentences": meta["sentences"],
            "edited_sentences": meta["edited_sentences"],
            "accept_all": meta["accept_all"],
            "pos_rate": round(meta[f"label_{args.label}_positive"] /
                              max(1, meta["edited_sentences"]), 4),
        })

    models = {}
    if args.model in ("linear", "both"):
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                                 random_state=args.seed)
        clf.fit(scaler.transform(Xtr), ytr)
        models["linear"] = (clf, scaler)
    if args.model in ("gbdt", "both"):
        clf = GradientBoostingClassifier(n_estimators=150, max_depth=3,
                                         learning_rate=0.05, subsample=0.8,
                                         random_state=args.seed)
        clf.fit(Xtr, ytr)
        models["gbdt"] = (clf, None)

    for name, (clf, scaler) in models.items():
        def prob_rows(rows, name=name, clf=clf, scaler=scaler):
            X = np.array(X_of(rows), dtype=float)
            if scaler is not None:
                X = scaler.transform(X)
            return clf.predict_proba(X)[:, 1]
        info = {
            "train": {"auc_insample": round(float(roc_auc_score(ytr, prob_rows(train_rows))), 4)},
            "dev": [],
        }
        for rows, meta in dev_sets:
            p = prob_rows(rows)
            y = [r[lk] for r in rows]
            info["dev"].append({
                "trace": meta["trace"],
                "auc": round(float(roc_auc_score(y, p)) if len(set(y)) > 1 else 0.0, 4),
                "acc_at_0.5": round(sum(1 for yi, pi in zip(y, p)
                                        if (pi >= 0.5) == bool(yi)) / max(1, len(y)), 4),
                "n": len(y), "pos": int(sum(y)),
            })
        if name == "linear":
            gate = export_linear(clf, scaler)
        else:
            gate = export_gbdt(clf, ytr)
        # self-check the exported model against sklearn's decision_function
        Xchk = Xtr[:20]
        if name == "linear":
            raw_sk = clf.decision_function(scaler.transform(Xchk))
            raw_me = np.array([
                gate["intercept"] + sum(
                    w * ((float(x) - m) / sc)
                    for w, x, m, sc in zip(gate["weights"], Xchk[i],
                                           gate["means"], gate["scales"]))
                for i in range(len(Xchk))])
        else:
            raw_sk = clf.decision_function(Xchk)
            raw_me = []
            for i in range(len(Xchk)):
                x = Xchk[i]
                sc = gate["init"]
                for tree in gate["trees"]:
                    node = 0
                    while tree["left"][node] >= 0:
                        f = tree["feature"][node]
                        node = (tree["left"][node]
                                if float(x[f]) <= tree["threshold"][node]
                                else tree["right"][node])
                    sc += gate["learning_rate"] * tree["value"][node]
                raw_me.append(sc)
            raw_me = np.array(raw_me)
        info["export_check"] = {
            "max_abs_diff": round(float(np.max(np.abs(raw_sk - raw_me))), 8)}
        if args.freq and os.path.exists(args.freq):
            with open(args.freq) as f:
                gate["freq"] = json.load(f)
        out_path = args.out.replace(".json", f".{name}.json") if args.model == "both" else args.out
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(gate, f, separators=(",", ":"))
        info["gate_path"] = out_path
        info["gate_size_bytes"] = os.path.getsize(out_path)
        summary["models"][name] = info
        print(name, json.dumps(info["dev"]), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"summary": args.summary, "models": list(models)}), flush=True)


if __name__ == "__main__":
    main()
