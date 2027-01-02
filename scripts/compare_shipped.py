#!/usr/bin/env python3
"""Compare an artifact exported from the v0.6.0 checkpoint against the
shipped kotoshu/grammar-en artifact on clean sentences.

Usage:
  python3 compare_shipped.py ART_A ART_B CALIB_TXT LIMIT OUT_JSON
"""
import json
import sys

sys.path.insert(0, "/repo/scripts")
import quantize_static_lane as qsl  # noqa: E402


def main():
    art_a, art_b, calib, limit, out = sys.argv[1:6]
    sent = qsl.load_sentences(calib, int(limit))
    labels = json.load(open(f"{art_a}/labels.json"))
    keep_id = next(int(i) for i, l in labels.items() if l == "$KEEP")
    rows = {}
    for art in (art_a, art_b):
        tok = qsl.SpmBpePort(f"{art}/pieces.json", f"{art}/charsmap.json")
        rows[art] = qsl.tokenize_rows(sent, tok, 512)
    outs_a, load_a, ms_a, dt_a = qsl.evaluate_models(
        {"a": f"{art_a}/gec-tagger.int8.onnx"}, rows[art_a], labels, keep_id)
    outs_b, load_b, ms_b, dt_b = qsl.evaluate_models(
        {"b": f"{art_b}/gec-tagger.int8.onnx"}, rows[art_b], labels, keep_id)
    tok_eq = sum(1 for x, y in zip([r[1] for r in rows[art_a]],
                                   [r[1] for r in rows[art_b]]) if x == y)
    rep = {
        "exported": art_a,
        "shipped": art_b,
        "sentences": len(sent),
        "tokens": [sum(len(r[1]) for r in rows[a]) for a in (art_a, art_b)],
        "token_id_identical_sentences": tok_eq,
        "compare_exported_vs_shipped": qsl.compare_model(
            outs_a["a"], outs_b["b"], keep_id),
        "load_seconds": [load_a, load_b],
        "median_forward_ms": [ms_a, ms_b],
        "input_dtype": dt_a,
    }
    print(json.dumps(rep, indent=1))
    open(out, "w").write(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
