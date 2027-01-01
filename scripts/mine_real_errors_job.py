#!/usr/bin/env python3
"""HF Jobs body for issue kotoshu/kotoshu#458 (R1 real-error corpus mining).

Runs the full mining pipeline inside an HF Job (network access is needed
for the Wikimedia API) and uploads every artifact to the private
kotoshu/kotoshu-code dataset under `realmining/`:

  1. mine-github     GitHub Typo Corpus v1.0.0 -> pairs_github.jsonl
  2. mine-wikipedia  English Wikipedia revision diffs (recentchanges census
                     of the fixed UTC window, batched revision-content fetch,
                     line diff) -> pairs_wikipedia.jsonl + manifest_wikipedia.json
                     (candidate edits: title/revid/old_revid/comment/user)
  3. build           contamination filters + GECToR rows + label-density gate
                     strict set (excludes en.json AND en.clean.jsonl overlap)
                     and enjson-only set (excludes en.json overlap only)
  4. record.json     sha256s + sizes + settings of every uploaded artifact

Job command (cpu-performance; ~30-40 min at the defaults):
  hf jobs run -d --timeout 24h --flavor cpu-performance -s HF_TOKEN \\
    -e GEC_DATA_ROOT=/ -e KOTOSHU_RECORD=1 \\
    -v /path/to/scripts:/app:ro -v /path/to/in:/in:ro \\
    -v /path/to/kotoshu:/kotoshu:ro \\
    --name realmining-en python:3.12 bash -c \\
    "pip install -q huggingface_hub && python /app/mine_real_errors_job.py"

Inputs under /in:
  github-typo-corpus.v1.0.0.jsonl.gz  GitHub Typo Corpus v1.0.0 (MIT)
  conll14_sources.txt                 CoNLL-14 official test sources
  en.realword.json                    frozen real-word eval (en.json)
  en.clean.jsonl                      frozen real-word eval FP probe
  fasttext.en.vocab.json              full-tier en vocab (edit classes)

Inputs under /kotoshu (kotoshu repo origin/main):
  scripts/gector_prep.py              canonical GECToR label extraction
  factory/run.py                      canonical _label_density_gate
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

REPO_ID = "kotoshu/kotoshu-code"
PREFIX = "realmining"
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "mine_real_errors.py")
IN = os.environ.get("REALMINING_IN", "/in")
OUT = os.environ.get("REALMINING_OUT", "/out")
KOTOSHU = os.environ.get("REALMINING_KOTOSHU", "/kotoshu")
WINDOW_START = os.environ.get("REALMINING_WINDOW_START", "2026-12-26T12:00:00Z")
WINDOW_END = os.environ.get("REALMINING_WINDOW_END", "2026-12-28T00:00:00Z")
MAX_CANDIDATES = int(os.environ.get("REALMINING_MAX_CANDIDATES", "8000"))
MIN_INTERVAL = float(os.environ.get("REALMINING_MIN_INTERVAL", "0.5"))
SEED = int(os.environ.get("REALMINING_SEED", "458"))
ENUMERATOR = os.environ.get("REALMINING_ENUMERATOR", "recentchanges")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def upload(path, name, record, api):
    remote = f"{PREFIX}/{name}"
    if not os.environ.get("REALMINING_DRY"):
        api.upload_file(path_or_fileobj=path, path_in_repo=remote,
                        repo_id=REPO_ID, repo_type="dataset",
                        commit_message=f"realmining {name}")
    record[name] = {
        "path": remote,
        "bytes": os.path.getsize(path),
        "sha256": sha256(path),
    }
    print(f"uploaded {remote} ({record[name]['bytes']} bytes)", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    api = None
    if not os.environ.get("REALMINING_DRY"):
        from huggingface_hub import HfApi
        api = HfApi()
    record = {
        "issue": "kotoshu/kotoshu#458",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {
            "wiki_window_start": WINDOW_START,
            "wiki_window_end": WINDOW_END,
            "wiki_max_candidates": MAX_CANDIDATES,
            "wiki_min_interval": MIN_INTERVAL,
            "wiki_seed": SEED,
            "wiki_enumerator": ENUMERATOR,
        },
        "files": {},
    }
    files = record["files"]

    # 1. GitHub Typo Corpus
    run([sys.executable, SCRIPT, "mine-github",
         "--corpus", f"{IN}/github-typo-corpus.v1.0.0.jsonl.gz",
         "--out-pairs", f"{OUT}/pairs_github.jsonl",
         "--stats", f"{OUT}/stats_github.json"])
    upload(f"{OUT}/pairs_github.jsonl", "pairs_github.jsonl", files, api)
    upload(f"{OUT}/stats_github.json", "stats_github.json", files, api)

    # 2. English Wikipedia revision diffs (recentchanges census of the window)
    run([sys.executable, SCRIPT, "mine-wikipedia",
         "--out-pairs", f"{OUT}/pairs_wikipedia.jsonl",
         "--stats", f"{OUT}/stats_wikipedia.json",
         "--manifest", f"{OUT}/manifest_wikipedia.json",
         "--window-start", WINDOW_START,
         "--window-end", WINDOW_END,
         "--max-candidates", str(MAX_CANDIDATES),
         "--min-interval", str(MIN_INTERVAL),
         "--enumerator", ENUMERATOR,
         "--seed", str(SEED)])
    upload(f"{OUT}/pairs_wikipedia.jsonl", "pairs_wikipedia.jsonl", files, api)
    upload(f"{OUT}/stats_wikipedia.json", "stats_wikipedia.json", files, api)
    upload(f"{OUT}/manifest_wikipedia.json", "manifest_wikipedia.json",
           files, api)

    # 3. build (strict: exclude en.json + en.clean.jsonl overlap)
    common = [
        sys.executable, SCRIPT, "build",
        "--pairs", f"{OUT}/pairs_github.jsonl",
        f"{OUT}/pairs_wikipedia.jsonl",
        "--source-stats", f"{OUT}/stats_github.json",
        f"{OUT}/stats_wikipedia.json",
        "--conll14", f"{IN}/conll14_sources.txt",
        "--realword", f"{IN}/en.realword.json",
        "--vocab", f"{IN}/fasttext.en.vocab.json",
        "--kotoshu-scripts", f"{KOTOSHU}/scripts",
        "--kotoshu-factory", f"{KOTOSHU}/factory",
    ]
    run(common + [
        "--realword-clean", f"{IN}/en.clean.jsonl",
        "--out-gector", f"{OUT}/mined_gector.jsonl",
        "--out-pairs", f"{OUT}/mined_pairs.jsonl",
        "--stats", f"{OUT}/stats.json",
    ])
    for name in ("mined_gector.jsonl", "mined_pairs.jsonl", "stats.json"):
        upload(f"{OUT}/{name}", name, files, api)

    # 3b. enjson-only alternative (FP-probe sentences included)
    run(common + [
        "--out-gector", f"{OUT}/mined_enjson_only_gector.jsonl",
        "--out-pairs", f"{OUT}/mined_enjson_only_pairs.jsonl",
        "--stats", f"{OUT}/stats_enjson_only.json",
    ])
    for name in ("mined_enjson_only_gector.jsonl",
                 "mined_enjson_only_pairs.jsonl",
                 "stats_enjson_only.json"):
        upload(f"{OUT}/{name}", name, files, api)

    with open(f"{OUT}/record.json", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1, sort_keys=True)
        fh.write("\n")
    upload(f"{OUT}/record.json", "record.json", files, api)
    print("REALMINING JOB DONE", flush=True)


if __name__ == "__main__":
    main()
