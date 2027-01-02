#!/usr/bin/env python3
"""Evaluate one or more exported student artifacts on CoNLL-14 through the
gem serving lane (serving_lane_bench.rb, kotoshu 1.0.25), scoring each
decoded output with the official M2 scorer.

Usage:
  python3 student_sweep.py --specs "full:0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9;cap48k:0.0,0.8;cap32k:0.0,0.8" \
    --artifact-root /ckvol/k27-sv2/student-base/export-1ep \
    --sources /data/conll14/conll14_sources.txt \
    --gold /data/conll14/official-2014.combined.m2 \
    --m2scorer /data/conll14/m2scorer/scripts/m2scorer.py \
    --out-dir /ckvol/k27-sv2/student-base/eval-1ep
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

M2_RE = re.compile(
    r"Precision\s*:\s*([\d.]+).*?Recall\s*:\s*([\d.]+).*?F_0\.5\s*:\s*([\d.]+)", re.S)


def score(m2scorer, sys_path, gold, tmp):
    proc = subprocess.run([sys.executable, m2scorer, "--max_unchanged_words", "2",
                           str(sys_path), gold], capture_output=True, text=True,
                          check=True)
    m = M2_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(proc.stdout[-1000:] + proc.stderr[-1000:])
    return {"P": float(m.group(1)), "R": float(m.group(2)),
            "F05": float(m.group(3))}


def run_lane(artifact, sources, out, res, mc, batch, sort, threads, rounds=4):
    env = os.environ.copy()
    env.update({"ROUNDS": str(rounds), "MIN_CONFIDENCE": mc,
                "BATCH_SIZE": str(batch), "ORT_THREADS": str(threads)})
    if sort:
        env["SORT_BATCH"] = "1"
    t0 = time.monotonic()
    subprocess.run(["ruby", "-rkotoshu", "/data/scripts/serving_lane_bench.rb",
                    artifact, sources, out, res], env=env, check=True,
                   capture_output=True, text=True)
    wall = round(time.monotonic() - t0, 1)
    j = json.loads(Path(res).read_text())
    j["wall_seconds"] = wall
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--artifact-root", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--m2scorer", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--sort", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--single", action="store_true",
                    help="also run a batch=1 default-thread lane on mc 0.0")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"sources": a.sources, "gold": a.gold, "artifacts": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for spec in a.specs.split(";"):
            if not spec.strip():
                continue
            name, mcs = spec.split(":", 1)
            art = os.path.join(a.artifact_root, f"art_{name}")
            onnx = os.path.join(art, "gec-tagger.int8.onnx")
            entry = {"artifact_dir": art,
                     "onnx_size_bytes": os.path.getsize(onnx) if os.path.exists(onnx) else None,
                     "rows": []}
            report["artifacts"][name] = entry
            for mc in [x.strip() for x in mcs.split(",") if x.strip()]:
                dec = out_dir / f"{name}_mc{mc}.txt"
                res = out_dir / f"{name}_mc{mc}.json"
                t = time.monotonic()
                info = run_lane(art, a.sources, str(dec), str(res), mc,
                                a.batch, a.sort, a.threads)
                met = score(a.m2scorer, dec, a.gold, tmp)
                row = {"mc": float(mc), **met,
                       "ms_per_sentence": info["ms_per_sentence"],
                       "ms_per_sentence_incl_load": info["ms_per_sentence_incl_load"],
                       "ms_per_sentence_p50": info["ms_per_sentence_p50"],
                       "ms_per_sentence_p95": info["ms_per_sentence_p95"],
                       "peak_rss_mb": info["peak_rss_mb"],
                       "output_sha256": info["output_sha256"],
                       "batch_size": info["batch_size"],
                       "ort_threads": info["ort_threads"]}
                entry["rows"].append(row)
                print(f"STUDENT {name} mc={mc}: P={met['P']:.4f} R={met['R']:.4f} "
                      f"F05={met['F05']:.4f} ms/sent={info['ms_per_sentence']} "
                      f"p95={info['ms_per_sentence_p95']} rss={info['peak_rss_mb']}MB "
                      f"size={entry['onnx_size_bytes']}", flush=True)
                (out_dir / f"report-{name}.json").write_text(
                    json.dumps(entry, indent=1) + "\n")
            best = max(entry["rows"], key=lambda r: r["F05"])
            entry["best_row"] = best
            print(f"STUDENT {name} BEST: mc={best['mc']} F05={best['F05']:.4f} "
                  f"P={best['P']:.4f} R={best['R']:.4f}", flush=True)
            (out_dir / f"report-{name}.json").write_text(
                json.dumps(entry, indent=1) + "\n")
        if a.single:
            name = "full"
            art = os.path.join(a.artifact_root, "art_full")
            dec = out_dir / "full_single_mc0.0.txt"
            res = out_dir / "full_single_mc0.0.json"
            info = run_lane(art, a.sources, str(dec), str(res), "0.0",
                            1, 0, 32)
            met = score(a.m2scorer, dec, a.gold, tmp)
            report["single_sentence_lane"] = {"mc": 0.0, **met,
                                              "ms_per_sentence": info["ms_per_sentence"],
                                              "peak_rss_mb": info["peak_rss_mb"]}
            print(f"STUDENT single mc=0.0: F05={met['F05']:.4f} "
                  f"ms/sent={info['ms_per_sentence']} rss={info['peak_rss_mb']}MB",
                  flush=True)
    (out_dir / "sweep-report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("STUDENT_SWEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
