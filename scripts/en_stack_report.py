#!/usr/bin/env python3
"""Issue #475: assemble eval/reports/en-nbest-accept-stack.json.

Reads the per-dataset eval JSONs written by scripts/en_stack_eval.py
(widev_<base>.eval.json, conll14_<base>.eval.json) plus the latency
JSONs written by its `latency` subcommand and emits the repo report.

Usage:
  python scripts/en_stack_report.py --eval-dir OUT/eval \
      --latency-dir OUT/latency --out eval/reports/en-nbest-accept-stack.json \
      --bases "mc03:0.3,mc00:0.0,mc05:0.5" --primary mc03
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DOD_TARGET = max(0.6088, 0.6029)
DESIGNS = ("nbest_then_gate", "gate_then_nbest", "gate_filtered_nbest")
REPO = Path(__file__).resolve().parent.parent


def load_json(path):
    return json.loads(Path(path).read_text())


def slim(m):
    return {"P": m["precision"], "R": m["recall"], "F05": m["f05"],
            "tp": m["tp"], "proposed": m["proposed"], "gold": m["gold"]}


def policy_slim(p):
    return {"name": p["name"], "filter": p["filter"], "signal": p["signal"],
            "alpha": p["alpha"]}


def combo_cfg(entry):
    out = {"policy": entry["policy"]["name"], "filter": entry["policy"]["filter"],
           "signal": entry["policy"]["signal"], "alpha": entry["policy"]["alpha"],
           "threshold": entry["threshold"], **slim(entry["metrics"])}
    if "changed_vs_greedy" in entry:
        out["changed_vs_greedy"] = entry["changed_vs_greedy"]
    return out


def sel_slim(sel):
    return {
        "nbest_policy": {"policy": policy_slim(sel["nbest_policy"]),
                         **slim(sel["nbest_policy"]["metrics"])},
        "gate_threshold": {g: {"threshold": v["threshold"], **slim(v["metrics"])}
                           for g, v in sel["gate_threshold"].items()},
        "independent": {d: {g: combo_cfg(v)
                            for g, v in sel["independent"][d].items()}
                        for d in DESIGNS},
        "joint": {d: {g: combo_cfg(v) for g, v in sel["joint"][d].items()}
                  for d in DESIGNS},
    }


def base_block(tag, mc, dev, conll, gates):
    applied = conll.get("dev_selection_applied", {})
    cv = conll.get("cv", {})
    gates = [g for g in gates if g in applied.get("accept_gate", {})]
    block = {
        "base": tag,
        "min_confidence": mc,
        "widev_dev": {
            "sentences": dev["n_sentences"],
            "edited_greedy": dev["n_edited_greedy"],
            "baselines": {k: slim(v) for k, v in dev["baselines"].items()},
            "selected_knobs_and_dev_scores": sel_slim(dev["selection"]),
            "greedy_oracles": dev["oracles"]["gate_on_greedy"]["linear"],
            "nbest_oracle": slim(dev["nbest"]["oracle"]),
            "nbest_best_grid": slim(dev["nbest"]["best_grid"]),
            "accept_gate_best_grid": {g: slim(dev["accept_gate"][g]["best_grid"])
                                      for g in gates},
        },
        "conll14": {
            "sentences": conll["n_sentences"],
            "edited_greedy": conll["n_edited_greedy"],
            "baselines": {k: slim(v) for k, v in conll["baselines"].items()},
            "nbest": {
                "dev_selected": {
                    "policy": policy_slim(applied["nbest"]["policy"]),
                    "changed_vs_greedy":
                        applied["nbest"].get("changed_vs_greedy"),
                    **slim(applied["nbest"]["metrics"]),
                },
                "cv_selected": {"fold_choice": cv["nbest"]["fold_choice"],
                                **slim(cv["nbest"]["metrics"])},
                "best_grid_tuned_on_test": slim(conll["nbest"]["best_grid"]),
                "oracle": slim(conll["nbest"]["oracle"]),
            },
            "accept_gate": {},
            "combination": {},
            "oracles": {
                "nbest_candidates": slim(conll["oracles"]["nbest_candidates"]),
                "gate_on_greedy": {
                    "clean": slim(conll["oracles"]["gate_on_greedy"]["linear"]["clean"]),
                    "net": slim(conll["oracles"]["gate_on_greedy"]["linear"]["net"]),
                },
                "gate_on_nbest_selected": {
                    "policy": conll["oracles"]["gate_on_nbest_selected"]["policy"]["name"],
                    "clean": slim(conll["oracles"]["gate_on_nbest_selected"]["clean"]),
                    "net": slim(conll["oracles"]["gate_on_nbest_selected"]["net"]),
                },
                "stack_oracle_dev_policy": {
                    "policy": applied["stack_oracle"]["policy"]["name"],
                    "clean": slim(applied["stack_oracle"]["clean"]),
                    "net": slim(applied["stack_oracle"]["net"]),
                } if "stack_oracle" in applied else None,
            },
        },
    }
    for g in gates:
        sweeps = conll["accept_gate"][g]["sweep"]
        block["conll14"]["accept_gate"][g] = {
            "dev_selected": {
                "threshold": applied["accept_gate"][g]["threshold"],
                "changed_vs_greedy":
                    applied["accept_gate"][g].get("changed_vs_greedy"),
                **slim(applied["accept_gate"][g]["metrics"]),
            },
            "cv_selected": {"fold_choice": cv["accept_gate"][g]["fold_choice"],
                            **slim(cv["accept_gate"][g]["metrics"])},
            "sweep": [{k: r[k] for k in ("threshold", "precision", "recall", "f05",
                                         "accepted_sentences", "edited_sentences")}
                      for r in sweeps],
            "best_grid_tuned_on_test": slim(conll["accept_gate"][g]["best_grid"]),
            "oracle_clean": slim(conll["accept_gate"][g]["oracle_clean"]),
            "oracle_net": slim(conll["accept_gate"][g]["oracle_net"]),
        }
    for d in DESIGNS:
        block["conll14"]["combination"][d] = {}
        for g in gates:
            c = conll["combination"][d][g]
            block["conll14"]["combination"][d][g] = {
                "dev_independent": combo_cfg(applied["independent"][d][g]),
                "dev_joint": combo_cfg(applied["joint"][d][g]),
                "cv_independent": {
                    "fold_choice": cv["independent"][d][g]["fold_choice"],
                    **slim(cv["independent"][d][g]["metrics"]),
                },
                "cv_joint": {
                    "fold_choice": cv["joint"][d][g]["fold_choice"],
                    **slim(cv["joint"][d][g]["metrics"]),
                },
                "best_grid_tuned_on_test": {
                    "policy": c["best_grid"]["name"],
                    "filter": c["best_grid"]["filter"],
                    "signal": c["best_grid"]["signal"],
                    "alpha": c["best_grid"]["alpha"],
                    "threshold": c["best_grid"]["threshold"],
                    "F05": c["best_grid"]["f05"],
                },
                "f05_total_revert_only": c["f05_total_revert_only"],
            }
    cross = conll.get("official_cross_check", {})
    block["conll14"]["official_cross_check"] = {
        "outputs_checked": len(cross),
        "all_match": all(v["match"] for v in cross.values()) if cross else None,
        "mismatches": [k for k, v in cross.items() if not v["match"]],
    }
    return block


def headline_rows(block):
    c = block["conll14"]
    g = "linear"
    rows = []

    def pick(m, extra=None):
        return {"P": m["P"], "R": m["R"], "F05": m["F05"],
                "tp": m["tp"], "proposed": m["proposed"], "gold": m["gold"],
                **(extra or {})}

    def add(group, name, m, extra=None):
        rows.append({"group": group, "name": name, **pick(m, extra)})

    add("baseline", "source (no edits)", c["baselines"]["source"])
    add("baseline", "greedy decode (single pass)", c["baselines"]["greedy"])
    add("n-best alone", "dev-selected policy", c["nbest"]["dev_selected"],
        {"policy": c["nbest"]["dev_selected"]["policy"]["name"]})
    add("n-best alone", "2-fold parity CV", c["nbest"]["cv_selected"],
        {"fold_choice": c["nbest"]["cv_selected"]["fold_choice"]})
    add("accept gate alone", f"{g}, dev-selected threshold",
        c["accept_gate"][g]["dev_selected"],
        {"threshold": c["accept_gate"][g]["dev_selected"]["threshold"]})
    add("accept gate alone", f"{g}, 2-fold parity CV",
        c["accept_gate"][g]["cv_selected"],
        {"fold_choice": c["accept_gate"][g]["cv_selected"]["fold_choice"]})
    for d in DESIGNS:
        cg = c["combination"][d][g]
        for mode, label in (
            ("dev_independent", "dev-selected (independent knobs)"),
            ("dev_joint", "dev-selected (joint)"),
            ("cv_independent", "2-fold parity CV (independent knobs)"),
            ("cv_joint", "2-fold parity CV (joint)"),
        ):
            entry = cg[mode]
            rows.append({"group": d, "name": f"{g}, {label}", **pick(entry),
                         "policy": entry.get("policy"),
                         "threshold": entry.get("threshold"),
                         "fold_choice": entry.get("fold_choice")})
    add("oracle", "n-best candidate set", c["oracles"]["nbest_candidates"])
    add("oracle", "gate on greedy (clean)", c["oracles"]["gate_on_greedy"]["clean"])
    add("oracle", "gate on greedy (net F0.5)", c["oracles"]["gate_on_greedy"]["net"])
    add("oracle", "gate on n-best selected (clean)",
        c["oracles"]["gate_on_nbest_selected"]["clean"])
    add("oracle", "gate on n-best selected (net F0.5)",
        c["oracles"]["gate_on_nbest_selected"]["net"])
    sto = c["oracles"].get("stack_oracle_dev_policy")
    if sto:
        add("oracle", "gate on dev-selected n-best (clean)", sto["clean"])
        add("oracle", "gate on dev-selected n-best (net F0.5)", sto["net"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--latency-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", default="mc03:0.3,mc00:0.0,mc05:0.5")
    ap.add_argument("--primary", default="mc03")
    ap.add_argument("--job-ids", default="")
    ap.add_argument("--flavor", default="l4x1 (8 vCPU, NVIDIA L4)")
    ap.add_argument("--latency-flavor-note", default="")
    args = ap.parse_args()
    eval_dir = Path(args.eval_dir)
    bases = []
    for spec in args.bases.split(","):
        tag, mc = spec.split(":")
        bases.append((tag, float(mc)))
    results = {}
    for tag, mc in bases:
        dev = load_json(eval_dir / f"widev_{tag}.eval.json")
        conll = load_json(eval_dir / f"conll14_{tag}.eval.json")
        gates = [g for g in dev.get("gates", []) if g in conll.get("gates", [])]
        results[tag] = base_block(tag, mc, dev, conll, gates)

    primary = args.primary
    pblock = results[primary]
    honest = []
    for d in DESIGNS:
        for g in ("linear", "gbdt"):
            if g not in pblock["conll14"]["combination"][d]:
                continue
            cg = pblock["conll14"]["combination"][d][g]
            for mode in ("dev_independent", "dev_joint", "cv_independent", "cv_joint"):
                honest.append({"design": d, "gate": g, "selection": mode,
                               "F05": cg[mode]["F05"],
                               "P": cg[mode]["P"],
                               "R": cg[mode]["R"],
                               "policy": cg[mode].get("policy") or "per-fold",
                               "threshold": cg[mode].get("threshold"),
                               "fold_choice": cg[mode].get("fold_choice")})
    primary_row = pblock["conll14"]["combination"]["nbest_then_gate"]["linear"]["dev_independent"]
    best_honest = max(honest, key=lambda r: r["F05"])
    verdict = {
        "dod_target": DOD_TARGET,
        "dod_target_note": "max(#460 CV 0.6088, #459 dev-selected 0.6029)",
        "primary_base": primary,
        "primary_config": "nbest_then_gate, linear head, dev-selected with "
                          "independent knobs (W&I+LOCNESS dev)",
        "primary_F05": primary_row["F05"],
        "primary_delta_vs_target": round(primary_row["F05"] - DOD_TARGET, 4),
        "result": "gain" if primary_row["F05"] >= DOD_TARGET else "null",
        "best_honest": best_honest,
        "n_honest_configs": len(honest),
        "honest_configs_at_or_above_target": sum(1 for r in honest
                                                 if r["F05"] >= DOD_TARGET),
    }

    latency = {}
    pll_timing = {}
    if args.latency_dir:
        latdir = Path(args.latency_dir)
        for p in sorted(latdir.glob("latency_t*.json")):
            lat = load_json(p)
            latency[p.stem.replace("latency_", "")] = {
                k: v for k, v in lat.items() if k != "rows"
            }
        for p in sorted(latdir.glob("pll_t*.timing.jsonl")):
            rows = [json.loads(l) for l in p.open()]
            ms = sorted(r["pll_ms"] for r in rows)
            if ms:
                n = len(ms)
                pll_timing[p.stem.replace(".timing", "")] = {
                    "median": round(ms[n // 2], 1),
                    "mean": round(sum(ms) / n, 1),
                    "p90": round(ms[min(n - 1, int(n * 0.9))], 1),
                    "mean_rows": round(sum(r["rows"] for r in rows) / n, 1),
                    "n": n,
                }

    report = {
        "issue": "kotoshu/kotoshu#475",
        "title": "R2: stack the post-decode wins — n-best rescoring x "
                 "sentence-level accept gate on one decode (en)",
        "date": "2026-12-30",
        "artifact": {
            "dataset": "kotoshu/gec-artifacts/deberta-en-real-mix",
            "tagger": "gec-tagger.int8.onnx",
            "gec_tagger_sha256":
                "6654604f940bbde025226c248abb7a1c90c70ec4b3bb084ba96289d1604641ac",
            "serving_min_confidence": 0.3,
            "rounds": 4,
            "gem": "kotoshu 1.0.21 (hoisted-softmax decode, #469)",
        },
        "protocol": {
            "eval_set": "CoNLL-14 official test (1,312 sentences), official "
                        "NUS M2 scorer, --max_unchanged_words 2, beta 0.5",
            "dev_set": "W&I+LOCNESS dev (ABCN.dev.gold.bea19.m2, 4,384 "
                       "sentences); all n-best policies, accept thresholds "
                       "and combos selected on dev only",
            "base_decodes": {tag: {"min_confidence": mc}
                             for tag, mc in bases},
            "base_roles": {
                "mc03": "shipped serving calibration (serving.json "
                        "min_confidence=0.3) — primary",
                "mc00": "#459 accept-head training decode (MIN_CONFIDENCE=0.0)",
                "mc05": "#460 n-best decode default "
                        "(grammar_gector_decode_nbest.rb MIN_CONFIDENCE=0.5)",
            },
            "nbest": {
                "candidates": "gem GectorDecoder#correct_nbest semantics "
                              "(baseline, round_stop, flip_keep, flip_label, "
                              "promote; top_k=3, gray_floor=0.05, "
                              "max_promote=2), recorded with per-candidate "
                              "applied-edit traces by scripts/en_stack_decode.rb",
                "lm": "distilroberta-base masked-PLL span margins "
                      "(scripts/nbest_rescore.py SpanPll, #460)",
                "score": "delta_channel + alpha * lm_{slot,total}",
                "policies": "signals {total, slot} x filters {all, no_promote, "
                            "revert_only} x alpha {0.05..10.0, lm_only} (78)",
            },
            "accept_gate": {
                "heads": "shipped #459 linear and gbdt heads "
                         "(eval/accept-gate/en.accept-gate.{linear,gbdt}.json)",
                "features": "59 sentence features over a candidate's applied "
                            "edit trace (scripts/en_stack_features.py, exact "
                            "port of EnAcceptGate.features in "
                            "scripts/en_accept_gate_decode.rb)",
                "decision": "keep candidate's edit set iff p(accept) >= threshold",
                "thresholds": "0.00..1.00 step 0.05",
            },
            "designs": {
                "nbest_then_gate": "select candidate under the #460 policy, "
                                   "then gate on the selected candidate's "
                                   "edit set (reject -> source)",
                "gate_then_nbest": "gate the greedy edit set first, then "
                                   "rerank accepted sentences with the #460 policy",
                "gate_filtered_nbest": "among candidates whose own edit set "
                                       "passes the gate, pick the best under "
                                       "the #460 policy; source if none passes",
            },
            "honest_selection": {
                "dev (independent knobs)": "n-best policy selected on n-best "
                    "alone dev F0.5, gate threshold on gate-alone dev F0.5, "
                    "then composed without joint tuning",
                "dev (joint)": "(policy, threshold) maximising the combined "
                               "dev F0.5 over the full grid",
                "2-fold parity CV": "as #460: even/odd sentence folds; every "
                    "knob chosen on the training half and applied to the "
                    "held-out half; combined output scored on all 1,312",
            },
            "oracles": "gold-knowledge ceilings: n-best candidate set "
                       "(per-sentence annotator-matched F0.5, verified against "
                       "m2scorer on the emitted output); gate clean/net masks "
                       "over the greedy and n-best-selected edit sets",
            "scorer_check": "every emitted output cross-checked against the "
                            "official m2scorer.py CLI (fast replay == CLI)",
            "selection_tiebreak": "first config reaching the best F05 within "
                                  "1e-12 in grid order (policies in "
                                  "build_policies order, thresholds ascending)",
        },
        "verdict": verdict,
        "headline_primary_base": {
            "base": primary,
            "rows": headline_rows(pblock),
        },
        "results": results,
        "latency": {
            "hardware": "cpu-performance (32 vCPU, 256 GB)",
            "note": "24-sentence sequential sample (every 32nd CoNLL-14 "
                    "source), warm-up 1. Single decode = gem kotoshu 1.0.21 "
                    "GectorDecoder#correct (ROUNDS=4, MIN_CONFIDENCE=0.3); "
                    "stack decode = en_stack_decode.rb MODE=nbest "
                    "(ROUNDS=4, MIN_CONFIDENCE=0.3, candidate generation + "
                    "applied-edit trace); PLL = distilroberta-base span "
                    "margins on CPU (batch 64, torch threads 32 or 1 as "
                    "labeled); gate = Python feature extraction + linear "
                    "head. Accuracy PLL scoring ran on an NVIDIA L4 (l4x1, "
                    "batch 32); latency PLL was measured on CPU on this box.",
            "measurements": latency,
            "pll_cpu_timing_samples": pll_timing,
        },
        "reproduce": {
            "job_ids": args.job_ids,
            "image": "ruby:3.4 + gem kotoshu 1.0.21 (onnxruntime gem); "
                     "python3 + torch 2.6.0 (cu124 on l4x1, cpu on "
                     "cpu-performance) + transformers 4.50.3 + numpy",
            "flavors": "l4x1 (8 vCPU + NVIDIA L4) for decode and GPU PLL "
                       "scoring; cpu-performance (32 vCPU) for eval + "
                       "latency",
            "mounts": "/repo/scripts (this repo); /data (W&I+LOCNESS dev "
                      "wi_dev_sources.txt + ABCN.dev.gold.bea19.m2, "
                      "gate.{linear,gbdt}.json, freq_en.json); /model "
                      "(kotoshu/gec-artifacts/deberta-en-real-mix); /code "
                      "(kotoshu/kotoshu-code: conll14_sources.txt, "
                      "official-2014.combined.m2, m2scorer); /out "
                      "(hf://buckets/rhtse/jobs-artifacts: stack/cands, "
                      "stack/scored, stack/eval, stack/latency)",
            "commands": [
                "STAGE=decode|score|latency|eval|eval_latency bash "
                "scripts/en_stack_job.sh (ENV and mounts in the script "
                "header; BASES=mc03:0.3 mc00:0.0 mc05:0.5)",
                "python scripts/en_stack_report.py --eval-dir OUT/eval "
                "--latency-dir OUT/latency --out eval/reports/"
                "en-nbest-accept-stack.json --bases mc03:0.3,mc00:0.0,"
                "mc05:0.5 --primary mc03",
            ],
            "bucket_outputs": "hf://buckets/rhtse/jobs-artifacts/stack/"
                              "(cands/, scored/, eval/, latency/; the "
                              "repo carries the primary decoded outputs "
                              "in eval/stack/)",
            "scripts": [
                "scripts/en_stack_decode.rb",
                "scripts/en_stack_score.py",
                "scripts/en_stack_eval.py",
                "scripts/en_stack_features.py",
                "scripts/en_stack_job.sh",
                "scripts/en_stack_report.py",
            ],
        },
        "reproduction_checks": {
            "mc03_greedy_vs_459": "greedy 0.5884 (P 0.6321 / R 0.4609) "
                "reproduces #459's shipped-calibration baseline; greedy "
                "outputs and baseline applied-edit traces are identical to "
                "the #459 artifacts for 1,312/1,312 sentences",
            "mc00_greedy_vs_459": "greedy 0.5835 (P 0.6235 / R 0.4644) "
                "reproduces #459's gate-instrument baseline; applied traces "
                "identical to #459 for 1,312/1,312 sentences",
            "mc05_nbest_vs_460": "candidate sets identical to #460 "
                "(9,918 candidates; kind/tokens/delta_channel/changes all "
                "equal); greedy 0.5854, best grid 0.6103 and CV-selected "
                "0.6088 reproduce #460 exactly",
            "dev_selection": "W&I+LOCNESS dev greedy 0.5371 at mc0.0 "
                "(matches #459's dev baseline) and 0.5419 at mc0.3; the "
                "dev-selected gate thresholds are linear 0.25 / gbdt 0.50 "
                "on mc0.3 (and 0.25 / 0.50 on mc0.0, matching #459)",
            "official_scorer": "33 emitted outputs per base (99 total) were "
                "scored by the official m2scorer.py CLI; all match the "
                "per-sentence replay to 4 decimals",
        },
        "caveats": [
            "Base-decode mismatch in the prior reports: #460 ran the n-best "
            "decoder script with its default MIN_CONFIDENCE=0.5 (the job did "
            "not set it; verified by comparing our mc0.5 candidate JSONL to "
            "#460's: identical), giving baseline 0.5854 -> CV 0.6088; #459's "
            "headline 0.6029 is on the shipped MIN_CONFIDENCE=0.3 decode "
            "(0.5884), and its head was trained on MIN_CONFIDENCE=0.0 traces "
            "(gate 0.5987 on that base). All three operating points are "
            "measured here; the shipped mc0.3 decode is the primary base.",
            "n-best oracle correction: the candidate-set oracle here uses "
            "the official M2 gold (noop annotations dropped, as "
            "m2scorer.load_annotation does). #460's oracle parser kept noop "
            "lines as unmatchable gold edits and reported 0.7060; on the "
            "same mc0.5 candidates our oracle chooses source for "
            "gold-clean sentences and the emitted output scores 0.7433 "
            "under the official m2scorer CLI (0.7402 mc0.0, 0.7441 mc0.3).",
            "Accept heads are the shipped #459 linear/gbdt models trained "
            "on greedy-decode traces (W&I train + synthetic, "
            "MIN_CONFIDENCE=0.0), not retrained on n-best-selected traces. "
            "In nbest_then_gate / gate_filtered_nbest the same 59 features "
            "are computed on the selected candidate's edit set (a mild "
            "distribution shift) and thresholds are selected on W&I dev: "
            "independent = the gate-alone dev optimum; joint = the combined "
            "dev optimum.",
            "Dev-selection noise: on mc0.3 the joint dev-selected threshold "
            "(T=0.20) scores 0.6132 on CoNLL while the independently "
            "selected T=0.25 scores 0.6182 (dev difference +0.0012 in the "
            "other direction); W&I dev sentences also come from a different "
            "learner corpus than CoNLL-14. The primary configuration uses "
            "independent knobs; 2-fold parity CV on CoNLL is reported as a "
            "second honest protocol and confirms the level (0.6163 "
            "independent / 0.6186 joint on mc0.3).",
            "At mc0.0 the dev-selected n-best policy (no_promote, alpha 0.3) "
            "transfers weakly to CoNLL (0.5902 vs 0.5998 for CV selection, "
            "best grid 0.6028), yet the combination still improves on both "
            "components there; on the shipped mc0.3 base the dev-selected "
            "policy transfers well (0.6057 CoNLL, 0.5520 dev).",
            "LM scoring for policy selection covers every candidate kind "
            "(as in #460; mean 50.2 masked rows/sentence on the latency "
            "sample); the latency figure uses the dev-selected revert_only "
            "policy, which needs 19.2 rows/sentence. Candidate generation "
            "plus applied-trace recording is 1.35x the single decode "
            "(median, 32 threads); the full stack is ~2.0x the single decode "
            "median (~2.4x mean with all-sentence PLL in nbest_then_gate; "
            "gate_then_nbest skips PLL on rejected sentences and lowers the "
            "mean to ~2.1x).",
            "Oracle ceilings are gold-knowledge bounds (per-sentence "
            "annotator-matched F0.5 for the candidate set; exact clean / "
            "net-F0.5 masks for the gate), not achievable operating points. "
            "The gate-on-nbest-selected oracle shown in the headline uses "
            "the dev-selected n-best policy (net F0.5 0.6715 on mc0.3); the "
            "candidate-set oracle (0.7441) is the ceiling for any "
            "per-sentence candidate choice.",
            "Threshold grid 0.00..1.00 step 0.05; policy grid 78 points "
            "(3 filters x 2 signals x 13 alpha values). The test-tuned "
            "'best_grid_tuned_on_test' rows in results are reported for "
            "reference only and were not used for any selection.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("REPORT_PATH", out)
    print("VERDICT", json.dumps(verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
