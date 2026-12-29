#!/usr/bin/env python3
"""Teacher-LLM ranking probe on the frozen real-word confusion slate (#455).

The real-word ladder (docs/realword-detection-design.md) tops out at the
PLL + channel-prior blend, 32.5% true-top @ FP 1% (gate: 60%). Every
scorer so far is a small encoder scoring candidates independently. This
probe asks an instruction teacher (DeepSeek-Flash, the same teacher path
as the corpus passes) to pick the intended word directly, given the
sentence and the confusion-table slate, and measures it on the same
FP-anchored operating points as the other probes.

Sampling mirrors scripts/eval_realword_detection.py (word-level branch):

- error side: covered instances of eval/realword/en.json (typo and
  correction in the fastText vocab, correction in confusion[typo]);
  a seeded sample of --n-error instances;
- clean side: eligible tokens of eval/realword/en.clean.jsonl
  (in-vocab, in the confusion table, >= 1 candidate), collected from a
  seeded sample of sentences up to --n-clean tokens.

Each call returns one line `<answer> | <confidence>` where <answer> is
OK (the marked word is already correct) or one of the slate words.

Scores (all in [0, 1]):
  error instance  score = confidence if answer == true correction else 0
  clean token     score = confidence if answer != OK else 0
Operating points are anchored on the clean-score quantiles (FP 0.5/1/2/
5/10%): tau = quantile(clean, q); true-top = share of error instances
with score > tau; flag rate likewise; fp = share of clean tokens with
score > tau. The natural (unthresholded) point is reported too.

Usage:
  python scripts/llm_realword_probe.py \
      --data eval/realword/en.json --clean eval/realword/en.clean.jsonl \
      --confusion eval/confusion/en.json \
      --vocab models/en/fasttext.en.vocab.json \
      --n-error 1500 --n-clean 4000 --conc 16 \
      --state /out/state.jsonl --out eval/realword/en.probe.llm.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_corpus import _clean_token  # noqa: E402

FP_ANCHORS = [0.995, 0.99, 0.98, 0.95, 0.90]  # clean-score quantiles
DEFAULT_MODEL = "deepseek-flash"
URL = "https://api.deepseek.com/chat/completions"
KEY_PATH = "/Users/mulgogi/.config/deepseek-api-key"

PROMPT = (
    "Read the sentence below. One word is marked with «...»: the marked "
    "word is spelled correctly but may be the wrong word in this context "
    "(a real-word error).\n\n"
    "Sentence:\n{sentence}\n\n"
    "The marked word is: {typo}\n\n"
    "If the marked word is already the right word in this sentence, answer OK.\n"
    "If another word is intended, answer with exactly one word from this "
    "candidate list:\n{candidates}\n\n"
    "Reply with exactly one line: <answer> | <confidence>\n"
    "where <answer> is OK or one candidate word verbatim, and <confidence> "
    "is a number between 0 and 1."
)


def api_key() -> str:
    env = os.environ.get("DEEPSEEK_KEY")
    if env:
        return env.strip()
    return open(KEY_PATH).read().strip()


def call_teacher(prompt: str, model: str, timeout: int = 120) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key(),
    })
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            return out["choices"][0]["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001 - retried, then raised
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"teacher call failed: {last}")


def build_prompt(sentence: str, idx: int, typo: str, candidates: list[str]) -> str:
    tokens = sentence.split()
    if 0 <= idx < len(tokens):
        marked = tokens[:]
        marked[idx] = "«" + marked[idx] + "»"
        shown = " ".join(marked)
    else:
        shown = sentence
    return PROMPT.format(sentence=shown, typo=typo,
                         candidates=", ".join(sorted(candidates)))


_ANS = re.compile(r"^(.*?)\s*\|\s*([0-9]*\.?[0-9]+)\s*$")


def parse_reply(raw: str, candidates: set[str]) -> tuple[str, float, bool]:
    """Return (choice, confidence, valid). choice is 'OK' or a candidate."""
    line = ""
    for part in raw.strip().splitlines():
        if part.strip():
            line = part.strip()
    m = _ANS.match(line)
    ans, conf = (line, 1.0) if not m else (m.group(1).strip(), float(m.group(2)))
    conf = max(0.0, min(1.0, conf))
    if conf > 1.0:  # e.g. "95" written for 95%
        conf = min(1.0, conf / 100.0)
    ans = ans.strip(" \t\"'`*«».,")
    if ans.upper() in ("OK", "CORRECT", "NONE"):
        return "OK", conf, True
    if ans in candidates:
        return ans, conf, True
    low = ans.lower()
    for c in candidates:
        if c.lower() == low:
            return c, conf, True
    return ans, conf, False


def sample_instances(data_path, clean_path, confusion_path, vocab_path,
                     n_error, n_clean, seed):
    vocab = set(json.loads(Path(vocab_path).read_text())["word_to_idx"])
    table = json.loads(Path(confusion_path).read_text())["table"]
    pairs = json.loads(Path(data_path).read_text())["pairs"]

    covered = []
    n_instances = 0
    for pair in pairs:
        typo, correction = pair["typo"], pair["correction"]
        if typo not in vocab or correction not in vocab:
            continue
        cands = [w for w in table.get(typo, {}) if w in vocab and w != typo]
        in_slate = correction in cands
        for ctx in pair["contexts"]:
            n_instances += 1
            if in_slate:
                covered.append({
                    "kind": "error", "typo": typo, "correction": correction,
                    "sentence": ctx["sentence"], "idx": ctx["idx"],
                    "candidates": cands,
                })
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(covered), size=min(n_error, len(covered)), replace=False)
    errors = [covered[i] for i in pick]

    clean_lines = Path(clean_path).read_text().splitlines()
    rngc = np.random.default_rng(seed)
    order = rngc.permutation(len(clean_lines))
    cleans = []
    scanned = 0
    for si in order:
        if len(cleans) >= n_clean:
            break
        scanned += 1
        sentence = clean_lines[int(si)]
        for idx, raw_tok in enumerate(sentence.split()):
            tok = _clean_token(raw_tok)
            if not tok or tok not in vocab or tok not in table:
                continue
            cands = [w for w in table[tok] if w in vocab and w != tok]
            if not cands:
                continue
            cleans.append({
                "kind": "clean", "typo": tok, "correction": None,
                "sentence": sentence, "idx": idx, "candidates": cands,
            })
            if len(cleans) >= n_clean:
                break
    stats = {
        "n_instances": n_instances,
        "table_covered_instances": len(covered),
        "error_sampled": len(errors),
        "clean_sampled": len(cleans),
        "clean_sentences_scanned": scanned,
    }
    return errors + cleans, stats


def item_id(item: dict) -> str:
    h = hashlib.sha256(
        (item["kind"] + "\x00" + item["typo"] + "\x00" + item["correction"].__str__()
         + "\x00" + item["sentence"] + "\x00" + str(item["idx"])).encode()
    ).hexdigest()
    return h[:20]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="eval/realword/en.json")
    ap.add_argument("--clean", default="eval/realword/en.clean.jsonl")
    ap.add_argument("--confusion", default="eval/confusion/en.json")
    ap.add_argument("--vocab", default="models/en/fasttext.en.vocab.json")
    ap.add_argument("--n-error", type=int, default=1500)
    ap.add_argument("--n-clean", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--state", default="/out/state.jsonl")
    ap.add_argument("--out", default="eval/realword/en.probe.llm.json")
    ap.add_argument("--smoke", type=int, default=0,
                    help="only run the first N items and print replies")
    a = ap.parse_args()

    items, stats = sample_instances(a.data, a.clean, a.confusion, a.vocab,
                                    a.n_error, a.n_clean, a.seed)
    if a.smoke:
        items = items[: a.smoke]
    for it in items:
        it["id"] = item_id(it)
    print(json.dumps(stats), flush=True)

    done: dict[str, dict] = {}
    if os.path.exists(a.state):
        for line in open(a.state, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            done[r["id"]] = r
    todo = [it for it in items if it["id"] not in done]
    print(f"items {len(items)} done {len(done)} todo {len(todo)}", flush=True)

    lock = threading.Lock()
    t0 = time.time()
    n_done = threading.local()

    def work(it):
        prompt = build_prompt(it["sentence"], it["idx"], it["typo"], it["candidates"])
        raw = call_teacher(prompt, a.model)
        choice, conf, valid = parse_reply(raw, set(it["candidates"]))
        rec = {"id": it["id"], "kind": it["kind"], "choice": choice,
               "conf": conf, "valid": valid, "raw": raw[:200]}
        with lock:
            with open(a.state, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[it["id"]] = rec
            k = getattr(n_done, "n", 0) + 1
            n_done.n = k
            if k % 200 == 0:
                print(f"[{time.time() - t0:.0f}s] {k}/{len(todo)}", flush=True)

    if a.smoke:
        it = items[0]
        p = build_prompt(it["sentence"], it["idx"], it["typo"], it["candidates"])
        print("--- prompt ---\n" + p[:1500], flush=True)
        work(it)
        print("reply:", done[it["id"]], flush=True)
        return 0

    with ThreadPoolExecutor(max_workers=a.conc) as ex:
        list(ex.map(work, todo))

    # score
    errs = [it for it in items if it["kind"] == "error"]
    clns = [it for it in items if it["kind"] == "clean"]
    for it in errs + clns:
        r = done[it["id"]]
        it["choice"] = r["choice"]
        it["conf"] = r["conf"]
        it["valid"] = r["valid"]
    e_choice_ok = np.array([it["choice"] == it["correction"] for it in errs])
    e_flag = np.array([it["choice"] != "OK" for it in errs])
    e_conf = np.array([it["conf"] for it in errs])
    c_flag = np.array([it["choice"] != "OK" for it in clns])
    c_conf = np.array([it["conf"] for it in clns])
    c_invalid = np.array([not it["valid"] for it in clns])
    e_invalid = np.array([not it["valid"] for it in errs])

    score_err = np.where(e_choice_ok, e_conf, 0.0)
    score_cln = np.where(c_flag, c_conf, 0.0)

    def at(tau: float) -> dict:
        return {
            "tau": round(float(tau), 4),
            "flag_rate_scoreable": round(float(((e_flag) & (e_conf > tau)).mean()), 4) if e_flag.size else None,
            "recall_true_correction_top": round(float((score_err > tau).mean()), 4) if score_err.size else None,
            "fp_rate": round(float((score_cln > tau).mean()), 4) if score_cln.size else None,
        }

    operating = [at(np.quantile(score_cln, q)) for q in FP_ANCHORS] if score_cln.size else []
    natural = {
        "flag_rate_error": round(float(e_flag.mean()), 4) if e_flag.size else None,
        "true_top": round(float(e_choice_ok.mean()), 4) if e_choice_ok.size else None,
        "fp_rate_clean": round(float(c_flag.mean()), 4) if c_flag.size else None,
    }
    doc = {
        "language": "en",
        "scorer": "llm",
        "model": a.model,
        "prompt_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sampling": {**stats, "seed": a.seed},
        "slate": {
            "mean_error": round(float(np.mean([len(it["candidates"]) for it in errs])), 1) if errs else None,
            "mean_clean": round(float(np.mean([len(it["candidates"]) for it in clns])), 1) if clns else None,
        },
        "invalid_replies": {"error": int(e_invalid.sum()), "clean": int(c_invalid.sum())},
        "natural": natural,
        "operating_points_fp_anchored": operating,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(natural), flush=True)
    for r in operating:
        print(json.dumps(r), flush=True)
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
