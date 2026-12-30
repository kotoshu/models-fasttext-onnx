"""Sentence-level accept-gate features (kotoshu/kotoshu#459) in Python.

Exact port of EnAcceptGate::FEATURES / EnAcceptGate.features and
EnAcceptGate.gate_probability from scripts/en_accept_gate_decode.rb,
operating on the applied-edit trace recorded by
scripts/en_stack_decode.rb. Validated to reproduce the Ruby feature
vector and gate probability on the #459 traces (max feature diff
3e-14 over the 4,384 W&I+LOCNESS dev + 1,312 CoNLL-14 sentences).
"""
import math, re, unicodedata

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

CLOSED_WORDS = set("""
a an the is are was were be been being am has have had do does did
this that these those in on at to of for with by from and or but not
no so as if than then there their they're its it's your you're his
her him he she it we they i you me my our us them who whom whose which
what when where why how will would can could should may might must
shall
""".split())

_PUNCT_CATS = {"Pc", "Pd", "Pe", "Pf", "Pi", "Po", "Ps"}

def is_punct(text):
    if not text:
        return False
    for ch in text:
        if not (unicodedata.category(ch) in _PUNCT_CATS):
            return False
    return True

def label_kind(label):
    if label.startswith("$REPLACE_"): return "replace"
    if label.startswith("$APPEND_"): return "append"
    if label == "$DELETE": return "delete"
    if label.startswith("$MERGE_"): return "merge"
    if label in ("$TRANSFORM_CASE_CAPITALIZE", "$TRANSFORM_CASE_LOWER"): return "transform_case"
    if label.startswith("$TRANSFORM_VERB_"): return "transform_verb"
    return "other"

def logfreq(word, freq):
    if freq is None or word is None:
        return 0.0
    return float(freq.get(word.lower(), 0.0))

def features(src, applied, freq):
    fs = {k: 0.0 for k in FEATURES}
    n = len(applied)
    if n == 0:
        return fs
    confs = [float(e.get("confidence", 0.0)) for e in applied]
    keeps = [float(e.get("keep_confidence", 0.0)) for e in applied]
    margins = [c - k for c, k in zip(confs, keeps)]
    n_tokens = max(len(src), 1)

    fs["n_edits"] = float(n)
    fs["log_n_edits"] = math.log(1 + n)
    rounds = [int(e.get("round", 1)) for e in applied]
    fs["n_rounds"] = float(len(set(rounds)))
    fs["max_round"] = float(max(rounds))
    fs["frac_round1"] = float(rounds.count(1)) / n

    fs["min_conf"] = min(confs)
    fs["mean_conf"] = sum(confs) / n
    fs["max_conf"] = max(confs)
    fs["sum_log_conf"] = sum(math.log(max(c, 1e-4)) for c in confs)
    fs["mean_log_conf"] = fs["sum_log_conf"] / n
    fs["min_keep_conf"] = min(keeps)
    fs["mean_keep_conf"] = sum(keeps) / n
    fs["max_keep_conf"] = max(keeps)
    fs["sum_log_keep"] = sum(math.log(max(k, 1e-4)) for k in keeps)
    fs["min_margin"] = min(margins)
    fs["mean_margin"] = sum(margins) / n
    fs["max_margin"] = max(margins)
    fs["sum_log_margin_ratio"] = sum(
        math.log(max(c, 1e-4)) - math.log(max(k, 1e-4))
        for c, k in zip(confs, keeps))

    kinds = [label_kind(e.get("label", "")) for e in applied]
    fs["n_replace"] = float(kinds.count("replace"))
    fs["n_append"] = float(kinds.count("append"))
    fs["n_delete"] = float(kinds.count("delete"))
    fs["n_transform_case"] = float(kinds.count("transform_case"))
    fs["n_transform_verb"] = float(kinds.count("transform_verb"))
    fs["n_merge"] = float(kinds.count("merge"))
    fs["has_delete"] = 1.0 if fs["n_delete"] > 0 else 0.0
    fs["has_append"] = 1.0 if fs["n_append"] > 0 else 0.0
    fs["has_merge"] = 1.0 if fs["n_merge"] > 0 else 0.0
    fs["has_transform"] = 1.0 if (fs["n_transform_case"] + fs["n_transform_verb"]) > 0 else 0.0

    src_lower_counts = {}
    for w in src:
        src_lower_counts[w.lower()] = src_lower_counts.get(w.lower(), 0) + 1

    n_punct = n_closed = n_open_replace = n_word_append = n_punct_append = 0
    n_lt03 = n_lt05 = n_lt07 = 0
    freq_before, freq_after, deltas = [], [], []
    n_after_zero = n_increased = n_case_only = n_repeat = 0
    len_before, len_after = [], []
    conf_replace, conf_append, conf_delete, gaps = [], [], [], []
    n_before_cap_midsent = 0

    for e, c in zip(applied, confs):
        c2 = e.get("second_confidence")
        if c2 is not None:
            gaps.append(float(c) - float(c2))
        before = e.get("before", "") or ""
        if int(e.get("index", 0)) > 0 and before[:1].isupper() and before[:1].isalpha():
            n_before_cap_midsent += 1
        if c < 0.3: n_lt03 += 1
        if c < 0.5: n_lt05 += 1
        if c < 0.7: n_lt07 += 1
        kind = label_kind(e.get("label", ""))
        after_tokens = list(e.get("after", []) or [])
        first_after = after_tokens[0] if after_tokens else ""
        all_punct = bool(after_tokens) and all(is_punct(t) for t in after_tokens)
        if all_punct:
            n_punct += 1
        if kind in ("replace", "merge") and first_after:
            if first_after.lower() in CLOSED_WORDS:
                n_closed += 1
            elif kind == "replace" and not all_punct:
                n_open_replace += 1
        if kind == "append":
            if all_punct:
                n_punct_append += 1
            else:
                n_word_append += 1

        fb = logfreq(before, freq)
        added_tokens = [t for t in after_tokens if t != ""]
        if kind == "delete" or not added_tokens:
            fa_mean = 0.0
        else:
            fa_mean = sum(logfreq(t, freq) for t in added_tokens) / len(added_tokens)
        freq_before.append(fb)
        freq_after.append(fa_mean)
        deltas.append(fa_mean - fb)
        if fa_mean == 0.0 and kind != "delete":
            n_after_zero += 1
        if fa_mean > fb:
            n_increased += 1
        if len(after_tokens) == 1 and before.lower() == first_after.lower() and before != first_after:
            n_case_only += 1
        if src_lower_counts.get(before.lower(), 0) > 1:
            n_repeat += 1
        len_before.append(len(before))
        len_after.append(len(first_after))
        if kind == "replace": conf_replace.append(c)
        if kind == "append": conf_append.append(c)
        if kind == "delete": conf_delete.append(c)

    fs["n_punct_edit"] = float(n_punct)
    fs["n_closed_edit"] = float(n_closed)
    fs["n_open_replace"] = float(n_open_replace)
    fs["n_word_append"] = float(n_word_append)
    fs["n_punct_append"] = float(n_punct_append)
    fs["n_conf_lt_03"] = float(n_lt03)
    fs["n_conf_lt_05"] = float(n_lt05)
    fs["n_conf_lt_07"] = float(n_lt07)
    fs["n_tokens"] = float(n_tokens)
    fs["edit_density"] = float(n) / n_tokens
    unk = sum(1 for w in src if logfreq(w, freq) == 0.0)
    fs["unk_rate_source"] = float(unk) / n_tokens

    fs["mean_freq_before"] = sum(freq_before) / n
    fs["min_freq_before"] = min(freq_before)
    fs["mean_freq_after"] = sum(freq_after) / n
    fs["min_freq_after"] = min(freq_after)
    fs["mean_delta_freq"] = sum(deltas) / n
    fs["min_delta_freq"] = min(deltas)
    fs["n_freq_before_zero"] = float(sum(1 for x in freq_before if x == 0.0))
    fs["n_freq_after_zero"] = float(n_after_zero)
    fs["n_freq_increased"] = float(n_increased)
    fs["n_case_only_change"] = float(n_case_only)
    fs["n_repeat_before_token"] = float(n_repeat)
    fs["mean_len_before"] = sum(len_before) / n
    fs["mean_len_after"] = sum(len_after) / n
    fs["mean_len_delta"] = sum(a - b for a, b in zip(len_after, len_before)) / n
    fs["mean_conf_replace"] = sum(conf_replace) / len(conf_replace) if conf_replace else 0.0
    fs["mean_conf_append"] = sum(conf_append) / len(conf_append) if conf_append else 0.0
    fs["mean_conf_delete"] = sum(conf_delete) / len(conf_delete) if conf_delete else 0.0
    fs["mean_conf_gap"] = sum(gaps) / len(gaps) if gaps else 0.0
    fs["min_conf_gap"] = min(gaps) if gaps else 0.0
    fs["n_before_cap_midsent"] = float(n_before_cap_midsent)
    return fs

def gate_probability(model, feat):
    if float(feat.get("n_edits", 0.0)) == 0.0:
        return 1.0
    fmt = model["format"]
    if fmt == "linear":
        score = float(model["intercept"])
        for name, w, mean, scale in zip(model["features"], model["weights"],
                                        model["means"], model["scales"]):
            x = float(feat.get(name, 0.0))
            score += float(w) * ((x - float(mean)) / float(scale))
    elif fmt == "gbdt":
        score = float(model["init"])
        lr = float(model["learning_rate"])
        for tree in model["trees"]:
            node = 0
            while int(tree["left"][node]) >= 0:
                f = model["features"][int(tree["feature"][node])]
                x = float(feat.get(f, 0.0))
                node = int(tree["left"][node]) if x <= float(tree["threshold"][node]) else int(tree["right"][node])
            score += lr * float(tree["value"][node])
    else:
        raise ValueError(fmt)
    return 1.0 / (1.0 + math.exp(-score))
