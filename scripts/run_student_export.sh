#!/bin/bash
# k27-sv2-student-export: export the (possibly partial) deberta-v3-base
# student checkpoint (v0.6.0 recipe corpus) to servable fp16 artifacts:
# full corpus-keep vocab and frequency-capped vocab variants
# (--max-pieces 48000 / 32000 — the fp16 size lever).
#
# Mounts:
#   /repo/scripts   prune_export_hf.py cast_fp16_onnx.py rebuild_pruned_pieces.py
#   /data           base_en_xl.txt, charsmap_deberta.json
#   /model-shipped  hf://models/kotoshu/grammar-en (labels reference)
#   /ckvol          hf://buckets/rhtse/jobs-artifacts (rw)
# ENV: TAG (e.g. 1ep), SRC (checkpoint dir under /ckvol)
set -euo pipefail
t() { echo "[$(date -u +%H:%M:%S)] $*"; }
TAG=${TAG:-1ep}
SRC=${SRC:-/ckvol/k27-sv2/student-base/ckpt/r1s1/latest}
OUT=/ckvol/k27-sv2/student-base/export-$TAG
WORK=/work
mkdir -p "$OUT" "$WORK"

t "install python stack"
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq python3-minimal python3-pip >/dev/null 2>&1 || true
python3 -m pip install -q --break-system-packages --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0'
python3 -m pip install -q --break-system-packages 'transformers==4.50.3' sentencepiece protobuf onnx onnxruntime numpy safetensors huggingface_hub
python3 -c "import torch, transformers, onnx; print('torch', torch.__version__, 'transformers', transformers.__version__, 'onnx', onnx.__version__)"

# snapshot the checkpoint (the trainer rewrites latest/ on each 20k-step save)
ok=0
for attempt in $(seq 1 15); do
  rm -rf "$WORK/src"
  if cp -r "$SRC" "$WORK/src" 2>/dev/null && \
     python3 - <<'PY'
from safetensors import safe_open
import json, sys
f = safe_open("/work/src/model.safetensors", "pt")
keys = list(f.keys())
cfg = json.load(open("/work/src/config.json"))
assert "deberta" in cfg["model_type"], cfg["model_type"]
assert len(cfg.get("id2label", {})) == 5000, len(cfg.get("id2label", {}))
print(f"checkpoint ok: {len(keys)} tensors, {cfg['model_type']}, "
      f"hidden {cfg['hidden_size']}x{cfg['num_hidden_layers']}L")
PY
  then ok=1; break; fi
  t "checkpoint copy attempt $attempt incomplete (trainer save in progress?); retry"
  sleep 20
done
test "$ok" = "1"
cp "$WORK/src/config.json" "$OUT/checkpoint-config.json"
ls -la "$WORK/src" | tee "$OUT/checkpoint-ls.txt"
sha256sum "$WORK/src/model.safetensors" | tee "$OUT/checkpoint-sha256.txt"

# labels.json from the checkpoint config; compare with the v0.6.0 shipped map
python3 - "$WORK/src/config.json" "$OUT/labels.json" /model-shipped/labels.json "$OUT/labels-check.txt" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
id2 = cfg["id2label"]
labels = {str(i): id2[str(i)] for i in range(len(id2))}
with open(sys.argv[2], "w") as f:
    json.dump(labels, f, indent=1)
ref = json.load(open(sys.argv[3]))
same = labels == {str(k): v for k, v in ref.items()}
msg = f"labels: {len(labels)}; identical to v0.6.0 shipped map: {same}"
print(msg)
open(sys.argv[4], "w").write(msg + "\n")
PY

cd "$WORK"
for spec in full:"" cap48k:"--max-pieces 48000" cap32k:"--max-pieces 32000"; do
  name=${spec%%:*}; extra=${spec#*:}
  t "prune_export $name ($extra)"
  rm -rf "$WORK/exp_$name"
  mkdir -p "$WORK/exp_$name"
  cd "$WORK/exp_$name"
  # shellcheck disable=SC2086
  python3 /repo/scripts/prune_export_hf.py \
    --ckpt-dir "$WORK/src" \
    --labels "$OUT/labels.json" \
    --corpus /data/base_en_xl.txt \
    --charsmap /data/charsmap_deberta.json \
    --tokenizer microsoft/deberta-v3-base \
    --no-quantize $extra \
    --out-dir "$WORK/art_$name" > "$OUT/export-$name.log" 2>&1
  tail -n 6 "$OUT/export-$name.log"
  sha256sum "$WORK/art_$name/gec-tagger.int8.onnx" "$WORK/art_$name/pieces.json" \
    | tee "$OUT/hashes-$name.txt"
  python3 - "$WORK/art_$name/pieces.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print("pieces:", len(p))
PY
  rm -rf "$OUT/art_$name"
  mkdir -p "$OUT/art_$name"
  cp "$WORK/art_$name/gec-tagger.int8.onnx" "$WORK/art_$name/pieces.json" \
     "$WORK/art_$name/labels.json" "$WORK/art_$name/charsmap.json" "$OUT/art_$name/"
  ls -la "$OUT/art_$name" | tee -a "$OUT/ls-$name.txt"
done
t "K27_SV2_STUDENT_EXPORT_DONE $TAG"
