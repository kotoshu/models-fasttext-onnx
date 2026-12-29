#!/usr/bin/env python3
"""Eval-job driver for the static-int8 quantization lane (issue #461, S6).

Runs inside the ruby:3.4 HF job after `gem install onnxruntime ...` and the
gem's SpmBpe serving path is mounted at --ruby-lib / --scripts. For the fp16
artifact and the static-int8 artifact it measures, through the shipped Ruby
decoder (no Python decode):

  1. raw gem-runtime probe (quant_static_probe.rb) — per-word top-5 logits
     on 3 sentences, separating model error from ORT-gem kernel error;
  2. perf slice (eval_perf.rb: load s, ms/sentence, peak RSS VmHWM);
  3. full CoNLL-14 decode, ROUNDS=4 MIN_CONFIDENCE=0.0 (the published
     v0.5.0-deberta-real-mix gate instrument: F0.5 0.5835), wall time and
     peak RSS, scored with the official m2scorer.

Results are written incrementally to OUT_DIR/REPORT so a timeout on the
second full decode still preserves the first. Static int8 is decoded first
(it is the new result); fp16 is re-measured in the same job as the control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

META_FILES = ("labels.json", "pieces.json", "charsmap.json", "serving.json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_timed(cmd, env=None, poll_rss=False):
    """Run cmd, capture combined output, wall seconds, peak RSS (VmHWM)."""
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    peak_kb = [0]

    def poll():
        status = f"/proc/{proc.pid}/status"
        while proc.poll() is None:
            try:
                with open(status, encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("VmHWM:"):
                            val = int(line.split()[1])
                            if val > peak_kb[0]:
                                peak_kb[0] = val
                            break
            except OSError:
                break
            time.sleep(0.2)

    watcher = None
    if poll_rss:
        watcher = threading.Thread(target=poll, daemon=True)
        watcher.start()
    out, _ = proc.communicate()
    if watcher:
        watcher.join(timeout=1)
    wall = time.monotonic() - t0
    return {"returncode": proc.returncode, "wall_seconds": round(wall, 1),
            "peak_rss_mb": round(peak_kb[0] / 1024.0, 1) if peak_kb[0] else None,
            "output": out}


def parse_eval_perf(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return None


def parse_m2(stdout):
    out = {}
    for key, pat in (("precision", r"Precision\s*:\s*([0-9.]+)"),
                     ("recall", r"Recall\s*:\s*([0-9.]+)"),
                     ("f0_5", r"F_0\.5\s*:\s*([0-9.]+)")):
        m = re.search(pat, stdout)
        if m:
            out[key] = float(m.group(1))
    return out


def changed_sentences(src_path, out_path):
    src = [l.split() for l in open(src_path, encoding="utf-8")]
    dec = [l.split() for l in open(out_path, encoding="utf-8")] \
        if os.path.exists(out_path) else []
    n = min(len(src), len(dec))
    changed = sum(1 for i in range(n) if src[i] != dec[i])
    return {"source_lines": len(src), "decoded_lines": len(dec),
            "changed_sentences": changed,
            "changed_rate": round(changed / n, 4) if n else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--rung", default="deberta-en-real-mix")
    ap.add_argument("--variant", default="qdq_sym_pct")
    ap.add_argument("--fp16-dir", default="/model")
    ap.add_argument("--int8-dir", required=True,
                    help="static-int8 model dir (bucket variant dir)")
    ap.add_argument("--perf-slice", required=True)
    ap.add_argument("--conll-sources", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--m2scorer", required=True)
    ap.add_argument("--ruby-lib", default="/app/lib")
    ap.add_argument("--scripts", default="/app/scripts")
    ap.add_argument("--probe-script", default="/repo/scripts/quant_static_probe.rb")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report-name", default="eval-en.json")
    ap.add_argument("--work-dir", default="/work")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--min-confidence", type=float, default=0.0)
    ap.add_argument("--smoke-sentences", type=int, default=3)
    ap.add_argument("--skip-perf", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    # Compose the static-int8 model dir: its own onnx + the artifact metadata
    int8_src = Path(a.int8_dir)
    int8_dir = work / "model_int8"
    int8_dir.mkdir(parents=True, exist_ok=True)
    for fname in META_FILES:
        src = int8_src / fname
        if not src.exists():
            src = Path(a.fp16_dir) / fname
        if src.exists():
            shutil.copy(src, int8_dir / fname)
    shutil.copy(int8_src / "gec-tagger.int8.onnx", int8_dir / "gec-tagger.int8.onnx")

    models = {
        "int8_static": int8_dir,
        "fp16_baseline": Path(a.fp16_dir),
    }
    env = os.environ.copy()
    env["ROUNDS"] = str(a.rounds)
    env["MIN_CONFIDENCE"] = str(a.min_confidence)

    report = {
        "issue": "kotoshu/kotoshu#461",
        "lang": a.lang,
        "rung": a.rung,
        "variant": a.variant,
        "platform": "x86-64 HF Jobs ruby:3.4 runner (cpu-performance)",
        "decode": {
            "decoder": "gem kotoshu GectorDecoder + SpmBpe via grammar_gector_decode.rb",
            "rounds": a.rounds,
            "min_confidence": a.min_confidence,
            "conll_sources": a.conll_sources,
            "gold": a.gold,
            "scorer": "m2scorer.py --max_unchanged_words 2",
        },
        "published_fp16_gate_f0_5": 0.5835,
        "models": {},
        "gem_runtime_probe": {},
        "perf": {},
        "gate": {},
        "errors": {},
    }
    for name, mdir in models.items():
        onnx = mdir / "gec-tagger.int8.onnx"
        report["models"][name] = {
            "model_dir": str(mdir),
            "onnx_size_bytes": onnx.stat().st_size if onnx.exists() else None,
            "onnx_sha256": sha256_file(onnx) if onnx.exists() else None,
        }
    report_path = out_dir / a.report_name

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n",
                               encoding="utf-8")

    save()
    print(f"[{time.strftime('%H:%M:%S')}] driver start: "
          f"rounds={a.rounds} mc={a.min_confidence} "
          f"int8={a.int8_dir} variant={a.variant}", flush=True)

    # 1. raw gem-runtime probe
    smoke_lines = [l.strip() for l in open(a.perf_slice, encoding="utf-8")
                   if l.strip()][:a.smoke_sentences]
    probe_ok = {}
    for name, mdir in models.items():
        rows = []
        try:
            for text in smoke_lines:
                r = run_timed(["ruby", "-I", a.ruby_lib, "-rkotoshu",
                               a.probe_script, str(mdir), text])
                if r["returncode"] != 0:
                    raise RuntimeError(r["output"][-2000:])
                rows.append(json.loads(r["output"].strip().splitlines()[-1]))
            probe_ok[name] = rows
            finite = all(x["finite"] for x in rows)
            print(f"[{time.strftime('%H:%M:%S')}] probe {name}: "
                  f"finite={finite} "
                  f"fwd_s={[x['forward_seconds'] for x in rows]}", flush=True)
        except Exception as exc:
            report["errors"][f"probe_{name}"] = str(exc)[:2000]
            probe_ok[name] = None
            print(f"[{time.strftime('%H:%M:%S')}] probe {name} FAILED: {exc}",
                  flush=True)
    if probe_ok.get("int8_static") and probe_ok.get("fp16_baseline"):
        agree = total = 0
        for fp, i8 in zip(probe_ok["fp16_baseline"], probe_ok["int8_static"]):
            for (_, ftop), (_, itop) in zip(fp["per_word_top5"],
                                            i8["per_word_top5"]):
                total += 1
                agree += int(bool(ftop) and bool(itop)
                             and ftop[0][0] == itop[0][0])
        report["gem_runtime_probe"] = {
            "sentences": smoke_lines,
            "fp16_baseline": probe_ok["fp16_baseline"],
            "int8_static": probe_ok["int8_static"],
            "word_top1_agreement": round(agree / max(1, total), 4),
        }
    # model-only forward benchmark (isolates ORT gem forward time from the
    # Ruby decoder's 5000-label softmax loop)
    bench_text = smoke_lines[-1] if smoke_lines else ""
    bench = {}
    for name, mdir in models.items():
        if not bench_text:
            break
        env_b = dict(env)
        env_b["PROBE_REPEAT"] = "10"
        r = run_timed(["ruby", "-I", a.ruby_lib, "-rkotoshu",
                       a.probe_script, str(mdir), bench_text], env=env_b)
        if r["returncode"] == 0:
            try:
                j = json.loads(r["output"].strip().splitlines()[-1])
                bench[name] = {"tokens": j["tokens"],
                               "median_forward_ms": round(
                                   j.get("median_forward_seconds", 0) * 1000, 1),
                               "mean_forward_ms": round(
                                   j.get("mean_forward_seconds", 0) * 1000, 1),
                               "repeats": j.get("repeats")}
            except Exception as exc:
                bench[name] = {"error": str(exc)[:500],
                               "output": r["output"][-1000:]}
        else:
            bench[name] = {"error": "exit", "output": r["output"][-1000:]}
        print(f"[{time.strftime('%H:%M:%S')}] forward bench {name}: "
              f"{bench[name]}", flush=True)
    report.setdefault("gem_runtime_probe", {})["forward_bench"] = bench
    save()

    # 2. perf slices (eval_perf.rb: load_seconds, ms_per_sentence, peak_rss_mb)
    if not a.skip_perf:
        for name, mdir in models.items():
            perf_json = work / f"perf_{name}.json"
            r = run_timed(["ruby", "-I", a.ruby_lib, "-rkotoshu",
                           f"{a.scripts}/eval_perf.rb", str(mdir),
                           a.perf_slice, str(perf_json)], env=env)
            entry = {"returncode": r["returncode"],
                     "wall_seconds": r["wall_seconds"],
                     "output": r["output"][-1500:]}
            pj = parse_eval_perf(perf_json)
            if pj:
                entry.update(pj)
            dec_tmp = Path("/tmp/perf_decoded.txt")
            if dec_tmp.exists():
                dec = work / f"perf_{name}.decoded.txt"
                shutil.copy(dec_tmp, dec)
                entry["changes"] = changed_sentences(a.perf_slice, dec)
            report["perf"][name] = entry
            print(f"[{time.strftime('%H:%M:%S')}] perf {name}: "
                  f"{pj.get('ms_per_sentence') if pj else None} ms/sent, "
                  f"peak {pj.get('peak_rss_mb') if pj else None} MB, "
                  f"changes {entry.get('changes')}", flush=True)
            save()

    # 3. full CoNLL-14 decode + official M2 score
    for name, mdir in models.items():
        decoded = work / f"{name}.conll14.txt"
        r = run_timed(["ruby", "-I", a.ruby_lib, "-rkotoshu",
                       f"{a.scripts}/grammar_gector_decode.rb", str(mdir),
                       a.conll_sources, str(decoded)],
                      env=env, poll_rss=True)
        entry = {"decode": {"returncode": r["returncode"],
                            "wall_seconds": r["wall_seconds"],
                            "peak_rss_mb": r["peak_rss_mb"],
                            "output": r["output"][-1500:]}}
        if r["returncode"] != 0 or not decoded.exists():
            entry["decode"]["error"] = "decode failed"
            report["gate"][name] = entry
            report["errors"][f"decode_{name}"] = r["output"][-2000:]
            print(f"[{time.strftime('%H:%M:%S')}] decode {name} FAILED",
                  flush=True)
            save()
            continue
        entry["changes"] = changed_sentences(a.conll_sources, decoded)
        entry["decoded_file"] = f"decoded-{a.lang}-{name}.txt"
        entry["decoded_sha256"] = sha256_file(decoded)
        shutil.copy(decoded, out_dir / entry["decoded_file"])
        print(f"[{time.strftime('%H:%M:%S')}] decode {name}: "
              f"{r['wall_seconds']}s, peak {r['peak_rss_mb']} MB, "
              f"changed {entry['changes']['changed_sentences']}/"
              f"{entry['changes']['source_lines']}", flush=True)
        save()
        sc = run_timed([sys.executable, a.m2scorer, "--max_unchanged_words",
                        "2", str(decoded), a.gold])
        metrics = parse_m2(sc["output"])
        entry["m2scorer"] = {"returncode": sc["returncode"],
                             "wall_seconds": sc["wall_seconds"],
                             "stdout": sc["output"][-4000:], **metrics}
        report["gate"][name] = entry
        print(f"[{time.strftime('%H:%M:%S')}] score {name}: "
              f"P={metrics.get('precision')} R={metrics.get('recall')} "
              f"F0.5={metrics.get('f0_5')}", flush=True)
        save()

    if (report["gate"].get("int8_static", {}).get("f0_5") is not None
            and report["gate"].get("fp16_baseline", {}).get("f0_5") is not None):
        report["delta_f0_5_int8_minus_fp16"] = round(
            report["gate"]["int8_static"]["f0_5"]
            - report["gate"]["fp16_baseline"]["f0_5"], 4)
        save()
    print("EVAL_JSON_BEGIN")
    print(json.dumps(report, indent=1))
    print("EVAL_JSON_END")


if __name__ == "__main__":
    main()
