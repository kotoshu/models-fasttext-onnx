#!/usr/bin/env python3
"""Distillation training set for the real-word teacher reranker (#478).

Builds synthetic real-word error instances and clean-token instances from a
clean corpus slice (never the frozen eval set), asks the DeepSeek-Flash
teacher the same ranking prompt as the #455 probe (`llm_realword_probe`), and
saves a resumable state JSONL with the teacher's top choice, confidence and
API usage.

Instances mirror the cross-encoder training generator
(`train_realword_cross_encoder.scan_instances`) and the frozen harness
sampling:
  synthetic error — pick a clean corpus word w with a confusion slate, draw
    a confusable typo c0 (w in confusion[c0], the table is symmetric) and
    substitute it into the sentence (the model sees the erroneous sentence,
    as in the frozen set); the teacher slate is confusion[c0] ∩ vocab − {c0}.
    The draw mixes dl1 and non-dl1 pairs (--dl1-frac) and weights candidates by
    rank proximity to w (--typo-rank-sigma): the #456 generator's uniform
    pool draw produced typos a median 26k vocab ranks deep against evidence
    whose covered typos sit around rank 4k and whose corrections are 2k;
    corpus words are drawn with weight rank**gamma (--corpus-rank-gamma) so
    a handful of very common words do not dominate;
  clean token — pick an eligible token w (in vocab, in the confusion table,
    ≥ 1 in-vocab candidate); mark w; the teacher slate is
    confusion[w] ∩ vocab − {w}.

The corpus/confusion/vocab inputs are deterministic: the same seed and start
lines always regenerate the same instance list, so the state JSONL resumes
by instance id across job restarts. The teacher API budget is bounded by
--max-calls, --max-tokens and --max-usd; usage comes from the API response.

Usage (HF Jobs, needs DEEPSEEK_KEY secret):
  python scripts/realword_teacher_distill.py \
      --corpus /d2/base_en_xl.txt --confusion /d2/en.confusion.json \
      --vocab /d2/fasttext.en.vocab.json \
      --state /out/distill/teacher_state.jsonl \
      --instances /out/distill/instances.jsonl \
      --manifest /out/distill/manifest.json \
      --n-error-train 14500 --n-error-dev 1500 \
      --n-clean-train 12500 --n-clean-dev 1500 --conc 24
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_corpus import _clean_token  # noqa: E402
from llm_realword_probe import (DEFAULT_MODEL, PROMPT, URL, api_key,  # noqa: E402
                                build_prompt, parse_reply)
from realword_pll import locate_slot, match_surface  # noqa: E402

_NONSPACE = re.compile(r"\S+")
_CORE = re.compile(r"[A-Za-z]+")

# DeepSeek list-price assumptions for the cost meter (USD per 1M tokens).
# Conservative cache-miss input rate; the manifest records exact token counts
# so the estimate can be recomputed with any price sheet.
USD_PER_M_INPUT = 0.28
USD_PER_M_OUTPUT = 0.42


def eligible_tokens(sentence: str, confusion: dict, vocab: set) -> list[tuple[int, str]]:
    """Whitespace-token positions whose whole token is a lowercased
    in-vocab word in the confusion table with ≥ 1 in-vocab candidate."""
    out = []
    for idx, m in enumerate(_NONSPACE.finditer(sentence)):
        core = _CORE.search(sentence, m.start(), m.end())
        if core is None:
            continue
        w = core.group(0).lower()
        if w not in vocab or w not in confusion:
            continue
        if _clean_token(m.group(0)) != w:
            continue
        if any(c != w and c in vocab for c in confusion[w]):
            out.append((idx, w))
    return out


def error_sentence(sentence: str, idx: int, typo: str) -> str | None:
    """Replace the alphabetic core of the idx-th token with `typo`
    (case-matched to the clean word's surface), keeping its punctuation.
    Returns None when the result is not a clean token of the typo."""
    span = locate_slot(sentence, idx)
    if span is None:
        return None
    st, en = span
    surf = match_surface(typo, sentence[st:en])
    out = sentence[:st] + surf + sentence[en:]
    m = list(_NONSPACE.finditer(out))[idx]
    if _clean_token(m.group(0)) != typo:
        return None
    return out


def sample_errors(corpus_path, confusion, vocab, n, start_line, seed, dl1_frac,
                  typo_rank_sigma=1.0, corpus_rank_gamma=0.25,
                  window_lines=60000):
    """n synthetic real-word error instances from the corpus slice.

    A word w in its corpus sentence replaces a confusable typo c0 drawn from
    w's confusion pool. The draw weights match real-word slips better than a
    uniform draw over the pool (which is dominated by words much rarer than
    the clean word):
      - pool draw weight: dl1-class mix (`dl1_frac`) times rank proximity
        exp(-|log10(rank(c0)/rank(w))| / sigma) (`typo_rank_sigma`, 0 = off);
      - corpus word selection: weight (rank(w)+1)**gamma (`corpus_rank_gamma`,
        0 = token-frequency sampling, the #456 generator default), which
        offsets the heavy Zipf bias toward a handful of very common words.
    """
    rng = random.Random(seed)
    vset = set(vocab)
    rows = []
    with open(corpus_path) as f:
        for li, line in enumerate(f):
            if li < start_line:
                continue
            if window_lines and li - start_line >= window_lines:
                break
            if len(rows) >= max(2 * n, n + 5000):
                break
            s = line.rstrip("\n")
            if len(s) < 20:
                continue
            if len(list(_NONSPACE.finditer(s))) < 4:
                continue
            elig = eligible_tokens(s, confusion, vset)
            if not elig:
                continue
            idx, w = elig[rng.randrange(len(elig))]
            cands = [c for c in confusion[w] if c != w and c in vset]
            dl1 = [c for c in cands if "dl1" in confusion[w][c]]
            other = [c for c in cands if "dl1" not in confusion[w][c]]
            rows.append((li, s, idx, w, dl1, other))
    if len(rows) < n:
        raise SystemExit(f"only {len(rows)} eligible error rows in the slice")

    # Deterministic weighted sampling without replacement (Efraimidis-
    # Spirakis): keep the n rows with the largest u**(1/weight) keys.
    gamma = corpus_rank_gamma
    weighted = []
    for row in rows:
        w = row[3]
        wt = float(vocab[w] + 1) ** gamma if gamma else 1.0
        key = math.log(max(rng.random(), 1e-12)) / wt
        weighted.append((key, row[0], row))
    weighted.sort(key=lambda t: (-t[0], t[1]))
    picked = sorted((t[2] for t in weighted[:n]), key=lambda r: r[0])

    out = []
    for li, s, idx, w, dl1, other in picked:
        if dl1 and other:
            pool = dl1 if rng.random() < dl1_frac else other
        else:
            pool = dl1 or other
        weights = []
        for c in pool:
            wt = math.exp(-abs(math.log10((vocab[c] + 1.0) / (vocab[w] + 1.0)))
                          / typo_rank_sigma) if typo_rank_sigma else 1.0
            weights.append(max(wt, 1e-12))
        c0 = rng.choices(pool, weights=weights)[0]
        slate = [c for c in confusion[c0] if c in vset and c != c0]
        if w not in slate:
            continue
        err_s = error_sentence(s, idx, c0)
        if err_s is None:
            continue
        out.append({
            "kind": "error", "sentence": err_s, "idx": idx,
            "typo": c0, "correction": w, "candidates": slate,
            "corpus_line": li,
        })
    return out


def sample_clean(corpus_path, confusion, vocab, n, start_line, seed):
    """n clean-token instances: one eligible token per eligible corpus line."""
    rng = random.Random(seed)
    out = []
    with open(corpus_path) as f:
        for li, line in enumerate(f):
            if li < start_line:
                continue
            if len(out) >= n:
                break
            s = line.rstrip("\n")
            if len(s) < 20:
                continue
            if len(list(_NONSPACE.finditer(s))) < 4:
                continue
            elig = eligible_tokens(s, confusion, vocab)
            if not elig:
                continue
            idx, w = elig[rng.randrange(len(elig))]
            slate = [c for c in confusion[w] if c in vocab and c != w]
            out.append({
                "kind": "clean", "sentence": s, "idx": idx,
                "typo": w, "correction": None, "candidates": slate,
                "corpus_line": li,
            })
    return out


def item_id(inst: dict) -> str:
    h = hashlib.sha256(
        (inst["kind"] + "\x00" + inst["typo"] + "\x00"
         + str(inst["correction"]) + "\x00" + inst["sentence"]
         + "\x00" + str(inst["idx"])).encode()
    ).hexdigest()
    return h[:20]


def split_instances(insts, n_dev, seed):
    """Deterministic train/dev partition; returns the list with split set."""
    rng = random.Random(seed)
    idx = list(range(len(insts)))
    rng.shuffle(idx)
    dev = set(idx[:n_dev])
    for i, inst in enumerate(insts):
        inst["split"] = "dev" if i in dev else "train"
    return insts


def build_instances(a, confusion, vocab):
    err = sample_errors(a.corpus, confusion, vocab,
                        a.n_error_train + a.n_error_dev,
                        a.error_start_line, a.seed, a.dl1_frac,
                        typo_rank_sigma=a.typo_rank_sigma,
                        corpus_rank_gamma=a.corpus_rank_gamma)
    cln = sample_clean(a.corpus, confusion, vocab,
                       a.n_clean_train + a.n_clean_dev,
                       a.clean_start_line, a.seed)
    if len(err) < a.n_error_train + a.n_error_dev:
        raise SystemExit(f"only {len(err)} synthetic error instances from "
                         f"line {a.error_start_line}")
    if len(cln) < a.n_clean_train + a.n_clean_dev:
        raise SystemExit(f"only {len(cln)} clean instances from "
                         f"line {a.clean_start_line}")
    err = split_instances(err, a.n_error_dev, a.seed + 1)
    cln = split_instances(cln, a.n_clean_dev, a.seed + 2)
    for inst in err + cln:
        inst["id"] = item_id(inst)
    return err + cln


def dataset_hash(insts) -> str:
    h = hashlib.sha256()
    for it in insts:
        h.update((it["id"] + it["split"] + it["kind"] + it["typo"] + "\n").encode())
    return h.hexdigest()[:16]


def call_teacher(prompt: str, model: str, timeout: int = 180):
    """One teacher call; returns (content, usage_dict). Raises after retries."""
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
            content = out["choices"][0]["message"]["content"].strip()
            usage = out.get("usage") or {}
            return content, {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            }
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (400, 401, 403):
                raise RuntimeError(f"fatal HTTP {e.code}: {e.reason}")
            time.sleep(min(30.0, 2.0 ** attempt))
        except Exception as e:  # noqa: BLE001 - retried, then raised
            last = e
            time.sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"teacher call failed: {last}")


def load_state(path: str) -> dict:
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            done[r["id"]] = r
    return done


def estimate_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * USD_PER_M_INPUT
            + completion_tokens * USD_PER_M_OUTPUT) / 1e6


def write_instances(path, insts):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for it in insts:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--failures", default=None)
    ap.add_argument("--n-error-train", type=int, default=14500)
    ap.add_argument("--n-error-dev", type=int, default=1500)
    ap.add_argument("--n-clean-train", type=int, default=12500)
    ap.add_argument("--n-clean-dev", type=int, default=1500)
    ap.add_argument("--error-start-line", type=int, default=500000)
    ap.add_argument("--clean-start-line", type=int, default=530000)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--dl1-frac", type=float, default=0.83)
    ap.add_argument("--typo-rank-sigma", type=float, default=0.6,
                    help="rank-proximity weight sigma on log10 typo/word vocab rank "
                         "ratio (0 = uniform over the pool, the #456 generator)")
    ap.add_argument("--corpus-rank-gamma", type=float, default=0.25,
                    help="weight corpus words by (rank+1)**gamma (0 = token "
                         "frequency, the #456 generator)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--max-calls", type=int, default=27000,
                    help="cap on total labeled teacher calls (new calls)")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="cap on total prompt+completion tokens (0 = off)")
    ap.add_argument("--max-usd", type=float, default=15.0,
                    help="stop early when the token-based cost estimate exceeds this")
    ap.add_argument("--smoke", type=int, default=0,
                    help="only run the first N train items and print replies")
    ap.add_argument("--sample-only", action="store_true",
                    help="build the instance list, print stats and exit (no API calls)")
    ap.add_argument("--include-dev", action="store_true",
                    help="also label the dev split (ceiling analysis only; the "
                         "trainer never reads dev labels)")
    a = ap.parse_args()

    t0 = time.time()
    confusion = json.load(open(a.confusion))["table"]
    vocab = json.load(open(a.vocab))["word_to_idx"]

    inst_path = Path(a.instances)
    insts = None
    dh = None
    if inst_path.exists():
        # Reuse the persisted instance list when it matches this config
        # (deterministic regeneration is cheap, but reuse guarantees resume
        # consistency even if the script's sampler changes).
        loaded = [json.loads(l) for l in open(inst_path, encoding="utf-8")]
        if loaded and all(k in loaded[0] for k in ("id", "split", "candidates")):
            insts = loaded
            dh = dataset_hash(insts)
            print(f"reusing instances {inst_path} ({len(insts)}) hash {dh}", flush=True)
    if insts is None:
        insts = build_instances(a, confusion, vocab)
        dh = dataset_hash(insts)
        write_instances(inst_path, insts)
        print(f"built instances {inst_path} ({len(insts)}) hash {dh}", flush=True)

    counts = {
        "error_train": sum(1 for i in insts if i["split"] == "train" and i["kind"] == "error"),
        "error_dev": sum(1 for i in insts if i["split"] == "dev" and i["kind"] == "error"),
        "clean_train": sum(1 for i in insts if i["split"] == "train" and i["kind"] == "clean"),
        "clean_dev": sum(1 for i in insts if i["split"] == "dev" and i["kind"] == "clean"),
    }
    slate_sizes = [len(i["candidates"]) for i in insts]
    print(json.dumps(counts), flush=True)
    print(f"slate mean {sum(slate_sizes)/len(slate_sizes):.1f} "
          f"max {max(slate_sizes)}", flush=True)

    if a.sample_only:
        import numpy as np
        lens = sorted(len(i["sentence"]) for i in insts)
        pcs = sorted(len(build_prompt(i["sentence"], i["idx"], i["typo"],
                                      i["candidates"])) for i in insts)
        errs = [i for i in insts if i["kind"] == "error"]
        dl1 = sum(1 for i in errs if "dl1" in confusion[i["typo"]][i["correction"]])
        ratio = np.array([np.log10((vocab[i["typo"]] + 1.0) / (vocab[i["correction"]] + 1.0))
                          for i in errs])
        trank = np.array([vocab[i["typo"]] for i in errs])
        crank = np.array([vocab[i["correction"]] for i in errs])
        print(json.dumps({
            "dataset_hash": dh,
            "slate_mean": round(float(np.mean(slate_sizes)), 1),
            "slate_p50": float(np.percentile(slate_sizes, 50)),
            "slate_p95": float(np.percentile(slate_sizes, 95)),
            "slate_max": max(slate_sizes),
            "sentence_len_p50": lens[len(lens) // 2],
            "sentence_len_max": lens[-1],
            "error_dl1_frac": round(dl1 / max(1, len(errs)), 4),
            "error_ratio_p5_50_95": [round(float(x), 2) for x in
                                     np.percentile(ratio, [5, 50, 95])],
            "error_typo_rank_p25_50_75": [int(x) for x in
                                          np.percentile(trank, [25, 50, 75])],
            "error_corr_rank_p25_50_75": [int(x) for x in
                                          np.percentile(crank, [25, 50, 75])],
            "prompt_chars_mean": round(sum(pcs) / len(pcs), 1),
            "prompt_chars_p95": pcs[int(0.95 * len(pcs))],
            "prompt_chars_max": pcs[-1],
            "est_prompt_tokens_mean_chars4": round(sum(pcs) / len(pcs) / 4.0, 1),
        }, indent=1), flush=True)
        return 0

    # Teacher target set: train items only (dev stays teacher-free for
    # model selection on ground truth).
    todo_items = [i for i in insts
                  if i["split"] == "train" or a.include_dev]
    done = load_state(a.state)
    if a.smoke:
        todo_items = todo_items[: a.smoke]
    # drop state records for ids not in this dataset (stale resume)
    valid_ids = {i["id"] for i in insts}
    stale = [k for k in done if k not in valid_ids]
    todo = [i for i in todo_items if i["id"] not in done]
    print(f"target items {len(todo_items)} done {len(done)} stale {len(stale)} "
          f"todo {len(todo)}", flush=True)

    # Budget accounting from the existing state
    tot_prompt = sum(int(r.get("usage", {}).get("prompt_tokens", 0)) for r in done.values())
    tot_comp = sum(int(r.get("usage", {}).get("completion_tokens", 0)) for r in done.values())
    n_new = 0
    lock = threading.Lock()
    stop = threading.Event()
    failures = 0
    fail_path = a.failures or (a.state + ".errors.jsonl")
    Path(a.state).parent.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        it = todo[0]
        prompt = build_prompt(it["sentence"], it["idx"], it["typo"], it["candidates"])
        print("--- prompt ---\n" + prompt[:1500], flush=True)
        raw, usage = call_teacher(prompt, a.model)
        choice, conf, valid = parse_reply(raw, set(it["candidates"]))
        rec = {"id": it["id"], "split": it["split"], "kind": it["kind"],
               "typo": it["typo"], "correction": it["correction"],
               "choice": choice, "conf": conf, "valid": valid,
               "raw": raw[:200], "usage": usage, "model": a.model,
               "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with open(a.state, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("reply:", raw, "->", choice, conf, valid, "usage", usage, flush=True)
        print(f"prompt chars {len(prompt)}", flush=True)
        return 0

    Path(a.state).parent.mkdir(parents=True, exist_ok=True)
    n_done = threading.local()
    window_t0 = time.time()
    calls_window = 0

    def budget_exhausted() -> bool:
        if n_new >= a.max_calls:
            return True
        if a.max_tokens and (tot_prompt + tot_comp) >= a.max_tokens:
            return True
        if estimate_usd(tot_prompt, tot_comp) >= a.max_usd:
            return True
        return False

    def work(it):
        nonlocal n_new, tot_prompt, tot_comp, failures, calls_window, window_t0
        if stop.is_set():
            return
        with lock:
            if budget_exhausted():
                stop.set()
                return
            n_new += 1
        prompt = build_prompt(it["sentence"], it["idx"], it["typo"], it["candidates"])
        try:
            raw, usage = call_teacher(prompt, a.model)
        except Exception as e:  # noqa: BLE001
            with lock:
                failures += 1
                with open(fail_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"id": it["id"], "error": str(e)[:300]}) + "\n")
                if str(e).startswith("fatal") or failures >= 50:
                    stop.set()
            print(f"ERROR {it['id']}: {e}", flush=True)
            return
        choice, conf, valid = parse_reply(raw, set(it["candidates"]))
        rec = {"id": it["id"], "split": it["split"], "kind": it["kind"],
               "typo": it["typo"], "correction": it["correction"],
               "choice": choice, "conf": conf, "valid": valid,
               "raw": raw[:200], "usage": usage, "model": a.model,
               "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with lock:
            tot_prompt += usage["prompt_tokens"]
            tot_comp += usage["completion_tokens"]
            with open(a.state, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[it["id"]] = rec
            k = getattr(n_done, "n", 0) + 1
            n_done.n = k
            calls_window += 1
            now = time.time()
            if calls_window >= 200:
                dt = now - window_t0
                print(f"[{now - t0:.0f}s] new {n_new}/{len(todo)} calls "
                      f"(rate {calls_window / dt:.2f}/s) tokens "
                      f"{tot_prompt + tot_comp} est ${estimate_usd(tot_prompt, tot_comp):.2f}",
                      flush=True)
                calls_window = 0
                window_t0 = now

    with ThreadPoolExecutor(max_workers=a.conc) as ex:
        list(ex.map(work, todo))

    # ---- summary ------------------------------------------------------
    target_ids = {i["id"] for i in todo_items}
    labeled = [r for r in done.values() if r["id"] in target_ids]
    by_kind = {}
    for kind in ("error", "clean"):
        rs = [r for r in labeled if r["kind"] == kind]
        by_kind[kind] = {
            "n": len(rs),
            "ok_rate": round(sum(r["choice"] == "OK" for r in rs) / max(1, len(rs)), 4),
            "invalid": sum(not r["valid"] for r in rs),
        }
    manifest = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_hash": dh,
        "counts": counts,
        "slate": {
            "mean": round(sum(slate_sizes) / len(slate_sizes), 1),
            "max": max(slate_sizes),
        },
        "teacher": {
            "model": a.model,
            "prompt_version": 1,
            "max_calls": a.max_calls,
            "max_usd": a.max_usd,
            "conc": a.conc,
        },
        "state": {
            "labeled_total": len(labeled),
            "labeled_target": len(todo_items),
            "calls_this_run": n_new,
            "failures_this_run": failures,
            "prompt_tokens": tot_prompt,
            "completion_tokens": tot_comp,
            "total_tokens": tot_prompt + tot_comp,
            "est_usd": round(estimate_usd(tot_prompt, tot_comp), 4),
            "usd_price_assumption_per_m": {
                "input": USD_PER_M_INPUT, "output": USD_PER_M_OUTPUT},
            "elapsed_s": round(time.time() - t0, 1),
            "by_kind": by_kind,
        },
        "args": vars(a),
    }
    mpath = Path(a.manifest)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["state"], indent=1), flush=True)
    print(f"wrote {a.manifest}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
