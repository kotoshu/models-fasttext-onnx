#!/bin/bash
# Static-int8 quantization lane launcher (kotoshu/kotoshu#461, S6).
#
#   launch_static_int8_lane.sh stage       # build calib/valid/perf slices
#   launch_static_int8_lane.sh quantize    # HF CPU job: quantize_static + parity
#   launch_static_int8_lane.sh eval        # HF ruby job: gem-path gate measure
#
# Every heavy step runs on HF Jobs. Local paths default to this workstation's
# cache and are overridable through the env vars below.
set -euo pipefail

: "${GEC_CACHE:=/Users/mulgogi/.cache/kotoshu-gec}"
: "${WT_QUANT:=$GEC_CACHE/wt-quant}"
: "${WT_GEM:=$GEC_CACHE/wt-lora}"
: "${GEM_REPO:=/Users/mulgogi/src/kotoshu/kotoshu}"
: "${STAGE:=$GEC_CACHE/quant-stage}"
: "${QLANG:=en}"
: "${RUNG:=deberta-${QLANG}-real-mix}"
: "${VARIANT:=qdq_sym_pct}"
: "${FLAVOR:=cpu-performance}"
: "${BUCKET:=hf://buckets/rhtse/jobs-artifacts}"
: "${OUT_PREFIX:=quant-$QLANG}"
: "${VARIANTS:=qdq_quint8_pct_pad,qdq_quint8_pct_pad_inonly,weight_only_int8,weight_only_gptq_int8,weight_only_outlier_int8,weight_only_outlier_int8_embfp16}"

if [ "$QLANG" = "en" ]; then
  BASE_CORPUS=${BASE_CORPUS:-$GEC_CACHE/deberta-en-real-mixpkg/base_en_xl.txt}
  CONLL_SOURCES=${CONLL_SOURCES:-$GEC_CACHE/conll14_gate/conll14_sources.txt}
else
  BASE_CORPUS=${BASE_CORPUS:-$GEC_CACHE/deberta-${QLANG}-real-mixpkg/base_${QLANG}.txt}
  CONLL_SOURCES=${CONLL_SOURCES:-}
fi

stage_slices() {
  # Deterministic clean slices from the factory base corpus (Wikipedia):
  # every 500th eligible line (6-45 words, <= 400 chars, not in CoNLL-14);
  # first 400 -> calib, next 150 -> valid, next 100 -> perf.
  mkdir -p "$STAGE/calib" "$STAGE/scripts"
  python3 - "$BASE_CORPUS" "$CONLL_SOURCES" "$STAGE/calib" "$QLANG" <<'PY'
import hashlib, sys
src, conll_path, out_dir, lang = sys.argv[1:5]
conll = set()
if conll_path:
    conll = set(open(conll_path, encoding="utf-8").read().splitlines())
calib, valid, perf, seen = [], [], [], set()
i = 0
for line in open(src, encoding="utf-8"):
    s = line.strip()
    if not s or s in seen or s in conll:
        continue
    w = s.split()
    if not (6 <= len(w) <= 45) or len(s) > 400:
        continue
    if i % 500 == 0:
        if len(calib) < 400:
            calib.append(s)
        elif len(valid) < 150:
            valid.append(s)
        elif len(perf) < 100:
            perf.append(s)
        else:
            break
        seen.add(s)
    i += 1
for name, rows in ((f"calib_{lang}.txt", calib), (f"valid_{lang}.txt", valid),
                   (f"perf_{lang}.txt", perf)):
    p = f"{out_dir}/{name}"
    open(p, "w", encoding="utf-8").write("\n".join(rows) + "\n")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    print(f"{name}: n={len(rows)} sha256={h}")
PY
  cp "$GEM_REPO/scripts/eval_perf.rb" "$STAGE/scripts/"
  cp "$WT_GEM/scripts/grammar_gector_decode.rb" "$STAGE/scripts/"
}

quantize_job() {
  hf jobs run -d --name "static-int8-quant-$QLANG" --flavor "$FLAVOR" \
    --timeout 24h -s HF_TOKEN -e PYTHONUNBUFFERED=1 \
    -v "$WT_QUANT/scripts:/repo/scripts:ro" \
    -v "$STAGE/calib:/calib:ro" \
    -v "hf://datasets/kotoshu/gec-artifacts/$RUNG:/model:ro" \
    -v "$BUCKET:/ckvol:rw" \
    python:3.12 bash -c "set -e; nproc; \
      pip install -q onnx onnxruntime numpy; \
      python /repo/scripts/quantize_static_lane.py --lang $QLANG --rung $RUNG \
        --artifact-dir /model \
        --calib-file /calib/calib_$QLANG.txt --valid-file /calib/valid_$QLANG.txt \
        --out-dir /ckvol/$OUT_PREFIX --variants $VARIANTS; \
      echo QUANT_JSON_BEGIN; cat /ckvol/$OUT_PREFIX/variants.json; \
      echo QUANT_JSON_END"
}

eval_job() {
  hf jobs run -d --name "static-int8-eval-$QLANG" --flavor "$FLAVOR" \
    --timeout 24h -s HF_TOKEN -e PYTHONUNBUFFERED=1 \
    -v "$WT_GEM/lib:/app/lib:ro" \
    -v "$STAGE/scripts:/app/scripts:ro" \
    -v "$WT_QUANT/scripts:/repo/scripts:ro" \
    -v "$STAGE/calib:/calib:ro" \
    -v "hf://datasets/kotoshu/gec-artifacts/$RUNG:/model:ro" \
    -v "hf://datasets/kotoshu/kotoshu-code:/code:ro" \
    -v "$BUCKET:/ckvol:rw" \
    ruby:3.4 bash -c "set -e; \
      gem install -q --no-document onnxruntime thor rubyzip \
        'lutaml:~> 0.12.48' 'moxml:~> 0.5' 'leptris:~> 1.9' 'yeptris:~> 0.6'; \
      (apt-get update -qq && apt-get install -y -qq python3-minimal python3-pip \
        >/dev/null 2>&1) || true; \
      python3 -m pip install -q --break-system-packages numpy 2>/dev/null || true; \
      python3 /repo/scripts/eval_static_int8_job.py --lang $QLANG --rung $RUNG \
        --variant $VARIANT \
        --fp16-dir /model --int8-dir /ckvol/$OUT_PREFIX/$VARIANT \
        --perf-slice /calib/perf_$QLANG.txt \
        --conll-sources /code/data/conll14_sources.txt \
        --gold /code/data/official-2014.combined.m2 \
        --m2scorer /code/data/m2scorer/scripts/m2scorer.py \
        --ruby-lib /app/lib --scripts /app/scripts \
        --probe-script /repo/scripts/quant_static_probe.rb \
        --out-dir /ckvol/$OUT_PREFIX --report-name eval-$QLANG.json"
}

case "${1:-}" in
  stage) stage_slices ;;
  quantize) quantize_job ;;
  eval) eval_job ;;
  *) echo "usage: $0 {stage|quantize|eval}" >&2; exit 2 ;;
esac
