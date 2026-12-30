#!/usr/bin/env python3
"""Assemble eval/reports/real-learner-gaps.json from the per-benchmark
analysis outputs (kotoshu/kotoshu#482).

Usage:
  python3 scripts/real_learner_gaps_report.py \
      --nacgec  gaps/out/nacgec_gaps.json \
      --korlang8 gaps/out/korlang8_gaps.json \
      --uagec   gaps/out/uagec_gaps.json \
      --candidate gaps/out/candidate_uk.json \
      --out eval/reports/real-learner-gaps.json
"""
import argparse
import json
import os

LICENSES = {
    "nacgec": {
        "corpus": "NaCGEC — NLPCC 2023 Shared Task 1 Chinese GEC test set",
        "home": "github masr2000/NaCGEC (+ tcci.ccf.org.cn shared-task archive)",
        "test_license": "Not declared in the shared-task repository (sources registry: "
                        "spdx null, verify pending)",
        "training_archive_components": {
            "HSK": "shared-task distribution; terms not stated in archive",
            "CTC2021": "shared-task distribution; terms not stated in archive",
            "Lang8": "Lang-8 derived — research/educational use only (NAIST Lang-8 terms)",
            "MuCGEC": "shared-task distribution; terms not stated in archive",
            "YACLC": "shared-task distribution; terms not stated in archive",
            "CGED": "CC BY-NC-ND 4.0 (non-commercial, no derivatives) per its README",
        },
        "training_status": "FLAGGED for owner: mixed/undeclared terms; CGED is NC-ND, "
                           "Lang8 research-only. cjk-v14 (all NaCGEC-archive rows) scored "
                           "0.0169 and cjk-v15 (25% sample) 0.0125 on NaCGEC vs v11 0.0097; "
                           "neither was adopted. No new training in this lane.",
        "candidate_trained": False,
    },
    "korlang8": {
        "corpus": "Kor-Lang8 (Yoon et al., ACL 2023) — 13,079 pairs built with the "
                  "official Standard_Korean_GEC recipe over the NAIST Lang-8 corpus",
        "home": "private kotoshu/kor-lang8 (T1, research_only: true)",
        "test_license": "Research or educational use only (NAIST Lang-8 Learner Corpora; "
                        "no redistribution; commercial use requires a lang-8.com licence)",
        "training_archive_components": {
            "NAIST Lang-8 (ko)": "research/educational use only",
        },
        "training_status": "FLAGGED for owner: Lang-8-derived data is research-only. The "
                           "owner approved a research-only publication for the en-real model "
                           "(2026-12-16) and de/ru real-mix were trained from cLang-8; a "
                           "Korean real-lane training run needs the same owner decision. "
                           "No new training in this lane.",
        "candidate_trained": False,
    },
    "uagec": {
        "corpus": "UA-GEC (Syvokon et al., UNLP 2023), gec-only test split (2,696 sentences "
                  "+ 166 document headings in the M2 = 2,862 m2scorer lines)",
        "home": "github grammarly/ua-gec (data/gec-only/{train,test})",
        "test_license": "CC BY 4.0 (attribution: UA-GEC: Grammatical Error Correction and "
                        "Fluency Corpus for the Ukrainian Language, Grammarly)",
        "training_archive_components": {
            "UA-GEC gec-only train": "CC BY 4.0 — training permitted with attribution",
        },
        "training_status": "CLEARED: CC BY 4.0. Training split used for the first "
                           "measured candidate; 48 source sentences that also occur in the "
                           "test split were excluded, and the 1,706 `S # <doc_id>` "
                           "document-heading blocks carry no edits and produce no rows.",
        "candidate_trained": True,
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nacgec", required=True)
    ap.add_argument("--korlang8", required=True)
    ap.add_argument("--uagec", required=True)
    ap.add_argument("--candidate", default="")
    ap.add_argument("--reproduction", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {
        "issue": "kotoshu/kotoshu#482",
        "title": "Real-learner gap lanes: alphabet ceiling per test set",
        "decode": {"rounds": 4, "min_confidence": 0.5},
        "scorer_note": {
            "gold_score": "factory/gold_score.py matches a system edit to a gold edit by "
                          "span overlap; zero-length (insertion) spans never overlap, so "
                          "insertion gold edits cannot be matched and a system insertion is "
                          "always a false positive. The perfect-system ceiling on each "
                          "benchmark is therefore 1 - insertion_share.",
            "m2scorer": "official NUS m2scorer (max_unchanged_words=2, beta=0.5), as used for "
                        "the published UA-GEC number.",
        },
        "benchmarks": {},
        "licenses": LICENSES,
    }
    def scrub(obj):
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "labels_path":
                    out[k] = os.path.basename(v)
                else:
                    out[k] = scrub(v)
            return out
        if isinstance(obj, list):
            return [scrub(x) for x in obj]
        return obj

    for name in ("nacgec", "korlang8", "uagec"):
        path = getattr(a, name)
        rep["benchmarks"][name] = scrub(json.load(open(path, encoding="utf-8")))
    if a.reproduction and os.path.exists(a.reproduction):
        rep["reproduction"] = json.load(open(a.reproduction, encoding="utf-8"))
    if a.candidate and os.path.exists(a.candidate):
        rep["candidate"] = scrub(json.load(open(a.candidate, encoding="utf-8")))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
