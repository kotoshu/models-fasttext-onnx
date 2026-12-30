#!/bin/bash
# Issue #475: n-best rescoring x sentence accept gate stack probe.
# Runs on HF Jobs (see launch notes in the PR / report).
#
# Mounts:
#   /repo/scripts  models-fasttext-onnx scripts (this repo)
#   /data          W&I+LOCNESS dev sources/m2 + accept-gate JSONs + freq
#   /model         kotoshu/gec-artifacts deberta-en-real-mix
#   /code          kotoshu/kotoshu-code (conll14 sources, official m2, m2scorer)
#   /out           writable bucket (rhtse/jobs-artifacts)
#
# ENV: STAGE=all|decode|score|latency|eval|smoke  (default all)
#      BASES="mc03:0.3 mc00:0.0 mc05:0.5"
#      DATASETS="conll14:/code/data/conll14_sources.txt widev:/data/wi_dev_sources.txt"
#      DECODE_SHARDS=auto PLL_DEVICE=auto SCORE_SHARDS=auto
#      PLL_BATCH=auto PLL_THREADS=auto TORCH_INDEX=<pip index-url>
set -euo pipefail

STAGE=${STAGE:-all}
BASES=${BASES:-"mc03:0.3 mc00:0.0 mc05:0.5"}
DATASETS=${DATASETS:-"conll14:/code/data/conll14_sources.txt widev:/data/wi_dev_sources.txt"}
DECODE_SHARDS=${DECODE_SHARDS:-auto}
PLL_DEVICE=${PLL_DEVICE:-auto}
SCORE_SHARDS=${SCORE_SHARDS:-auto}
PLL_BATCH=${PLL_BATCH:-auto}
PLL_THREADS=${PLL_THREADS:-auto}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}
N=$(nproc)
t() { echo "[$(date -u +%H:%M:%S)] $*"; }

install_deps() {
  t "install gems (kotoshu 1.0.21)"
  gem install -q --no-document onnxruntime thor rubyzip \
    'lutaml:~> 0.12.48' 'moxml:~> 0.5' 'leptris:~> 1.9' 'yeptris:~> 0.6' \
    'kotoshu:1.0.21'
  t "install python stack (torch from $TORCH_INDEX)"
  apt-get update -qq && apt-get install -y -qq python3-minimal python3-pip >/dev/null 2>&1
  python3 -m pip install -q --break-system-packages --index-url "$TORCH_INDEX" torch
  python3 -m pip install -q --break-system-packages 'transformers==4.50.3' numpy sentencepiece protobuf
  python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
PY
  ruby -e 'require "kotoshu"; puts "kotoshu #{Kotoshu::VERSION}"'
}

ensure_model() {
  if [ ! -f /tmp/model/gec-tagger.int8.onnx ]; then
    mkdir -p /tmp/model
    cp /model/gec-tagger.int8.onnx /model/labels.json /model/pieces.json \
       /model/charsmap.json /model/serving.json /tmp/model/
  fi
}

decode_one() {  # name src min_confidence
  local name=$1 src=$2 mc=$3
  local nsh=$DECODE_SHARDS
  if [ "$nsh" = "auto" ]; then
    nsh=$N
    [ "$nsh" -gt 16 ] && nsh=16
  fi
  local dir=/tmp/decode/$name
  rm -rf "$dir" && mkdir -p "$dir"
  t "decode $name mc=$mc shards=$nsh"
  local t0=$(date +%s)
  for i in $(seq 0 $((nsh - 1))); do
    ( ROUNDS=4 MIN_CONFIDENCE=$mc ORT_THREADS=1 \
      ruby /repo/scripts/en_stack_decode.rb /tmp/model "$src" \
        "$dir/shard_$i.jsonl" "$i" "$nsh" \
        > "$dir/shard_$i.log" 2>&1 ) &
  done
  wait
  tail -n 1 "$dir"/shard_*.log | tail -n 4
  python3 - "$name" "$src" "$nsh" <<'PY'
import json, sys
name, src, nsh = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = []
for i in range(nsh):
    with open(f"/tmp/decode/{name}/shard_{i}.jsonl") as f:
        rows += [json.loads(line) for line in f]
rows.sort(key=lambda r: r["id"])
src_lines = [line.split() for line in open(src)]
if len(rows) != len(src_lines):
    raise SystemExit(f"{name}: merged {len(rows)} expected {len(src_lines)}")
if [r["id"] for r in rows] != list(range(len(rows))):
    raise SystemExit(f"{name}: id mismatch")
for r, s in zip(rows, src_lines):
    if r["source"] != s:
        raise SystemExit(f"{name}: source mismatch at {r['id']}")
out = f"/out/stack/cands/{name}.jsonl"
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("merged", name, len(rows), "sentences,", sum(len(r["candidates"]) for r in rows),
      "candidates ->", out)
PY
  t "decoded $name in $(( $(date +%s) - t0 ))s"
}

decode_all() {
  mkdir -p /out/stack/cands /out/stack/logs
  for base in $BASES; do
    local tag=${base%%:*} mc=${base##*:}
    for ds in $DATASETS; do
      local dtag=${ds%%:*} dsrc=${ds#*:}
      decode_one "${dtag}_${tag}" "$dsrc" "$mc"
    done
  done
}

score_one() {  # name
  local name=$1
  local in=/out/stack/cands/$name.jsonl out=/out/stack/scored/$name.jsonl
  local use_gpu=0
  if [ "$PLL_DEVICE" != "cpu" ]; then
    if python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
      use_gpu=1
    fi
  fi
  if [ "$use_gpu" = "1" ]; then
    local batch=$PLL_BATCH
    [ "$batch" = "auto" ] && batch=32
    t "score $name on GPU batch=$batch"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      python3 /repo/scripts/en_stack_score.py --candidates "$in" --out "$out" \
      --kinds all --device cuda --batch "$batch" \
      --timing-out "/out/stack/scored/$name.pll_timing.jsonl"
  else
    local nsh=$SCORE_SHARDS
    if [ "$nsh" = "auto" ]; then
      nsh=$N
      [ "$nsh" -gt 16 ] && nsh=16
    fi
    local threads=$PLL_THREADS
    if [ "$threads" = "auto" ]; then
      threads=$((N / nsh))
      [ "$threads" -lt 1 ] && threads=1
    fi
    local batch=$PLL_BATCH
    [ "$batch" = "auto" ] && batch=64
    t "score $name on CPU shards=$nsh threads=$threads batch=$batch"
    local dir=/tmp/score/$name
    rm -rf "$dir" && mkdir -p "$dir"
    for i in $(seq 0 $((nsh - 1))); do
      ( OMP_NUM_THREADS=$threads python3 /repo/scripts/en_stack_score.py \
        --candidates "$in" --out "$dir/part_$i.jsonl" \
        --shard "$i" --shards "$nsh" --kinds all --device cpu \
        --batch "$batch" --threads "$threads" \
        --timing-out "$dir/timing_$i.jsonl" > "$dir/log_$i" 2>&1 ) &
    done
    wait
    tail -n 1 "$dir"/log_* | tail -n 4
    python3 - "$name" "$nsh" <<'PY'
import json, sys
name, nsh = sys.argv[1], int(sys.argv[2])
rows, timing = [], []
for i in range(nsh):
    with open(f"/tmp/score/{name}/part_{i}.jsonl") as f:
        rows += [json.loads(line) for line in f]
    with open(f"/tmp/score/{name}/timing_{i}.jsonl") as f:
        timing += [json.loads(line) for line in f]
rows.sort(key=lambda r: r["id"])
timing.sort(key=lambda r: r["id"])
if [r["id"] for r in rows] != list(range(len(rows))):
    raise SystemExit(f"{name}: scored id mismatch")
with open(f"/out/stack/scored/{name}.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(f"/out/stack/scored/{name}.pll_timing.jsonl", "w") as f:
    for r in timing:
        f.write(json.dumps(r) + "\n")
print("scored", name, len(rows), "sentences")
PY
  fi
}

score_all() {
  mkdir -p /out/stack/scored
  for base in $BASES; do
    local tag=${base%%:*}
    for ds in $DATASETS; do
      local dtag=${ds%%:*}
      score_one "${dtag}_${tag}"
    done
  done
}

latency_stage() {
  ensure_model
  local dir=${LATENCY_DIR:-/out/stack/latency}
  mkdir -p "$dir"
  awk 'NR % 32 == 1 { print; n += 1; if (n == 24) exit }' \
    /code/data/conll14_sources.txt > /tmp/timing_in.txt
  local threads_list=${LATENCY_THREADS:-"$N 1"}
  [ "$threads_list" = "auto" ] && threads_list="$N 1"
  for th in $threads_list; do
    t "latency threads=$th"
    MODE=baseline ORT_THREADS=$th WARMUP=1 ROUNDS=4 MIN_CONFIDENCE=0.3 \
      ruby /repo/scripts/en_stack_decode.rb /tmp/model /tmp/timing_in.txt \
        "$dir/baseline_t$th.jsonl" \
        > "$dir/baseline_t$th.log" 2>&1
    MODE=nbest ORT_THREADS=$th WARMUP=1 ROUNDS=4 MIN_CONFIDENCE=0.3 \
      ruby /repo/scripts/en_stack_decode.rb /tmp/model /tmp/timing_in.txt \
        "$dir/stack_t$th.jsonl" \
        > "$dir/stack_t$th.log" 2>&1
    for kinds in revert_only all; do
      python3 /repo/scripts/en_stack_score.py \
        --candidates "$dir/stack_t$th.jsonl" \
        --out "$dir/stack_t${th}_${kinds}.jsonl" \
        --kinds "$kinds" --device cpu --batch 64 --threads "$N" \
        --timing-out "$dir/pll_t${th}_${kinds}.timing.jsonl" \
        > "$dir/pll_t${th}_${kinds}.log" 2>&1
    done
    python3 - "$th" "$dir" <<'PY'
import json, sys
th, d = sys.argv[1], sys.argv[2]
base = {json.loads(l)["id"]: json.loads(l)
        for l in open(f"{d}/baseline_t{th}.jsonl")}
nb = {json.loads(l)["id"]: json.loads(l)
      for l in open(f"{d}/stack_t{th}.jsonl")}
assert sorted(base) == sorted(nb), "timing id mismatch"
for i in base:
    if base[i]["baseline"] != nb[i]["baseline"]:
        raise SystemExit(f"baseline differs at {i}")
print(f"latency t{th}: {len(base)} sentences, baselines agree")
PY
  done
}

latency_calc() {
  apt-get update -qq && apt-get install -y -qq python3-minimal python3-pip >/dev/null 2>&1
  python3 -m pip install -q --break-system-packages numpy
  local base=${LATENCY_BASE:-mc03}
  python3 - "$base" <<'PY' > /tmp/lat_cfg.sh
import json, sys
base = sys.argv[1]
r = json.load(open(f"/out/stack/eval/widev_{base}.eval.json"))
cfg = r["selection"]["independent"]["nbest_then_gate"]["linear"]
filt = cfg["policy"]["filter"]
print(f"POLICY='{cfg['policy']['name']}'")
print(f"THRESHOLD={cfg['threshold']}")
print(f"KINDS={'revert_only' if filt == 'revert_only' else 'all'}")
PY
  cat /tmp/lat_cfg.sh
  # shellcheck disable=SC1091
  source /tmp/lat_cfg.sh
  local dir=${LATENCY_DIR:-/out/stack/latency}
  local threads_list=${LATENCY_THREADS:-"$N 1"}
  [ "$threads_list" = "auto" ] && threads_list="$N 1"
  for th in $threads_list; do
    local stackf="$dir/stack_t${th}_${KINDS}.jsonl"
    [ -f "$stackf" ] || stackf="$dir/stack_t${th}_all.jsonl"
    t "latency calc t$th policy=$POLICY threshold=$THRESHOLD ($stackf)"
    python3 /repo/scripts/en_stack_eval.py latency \
      --baseline-timing "$dir/baseline_t${th}.jsonl" \
      --stack-timing "$stackf" \
      --gate /data/gate.linear.json --policy "$POLICY" --threshold "$THRESHOLD" \
      --out "$dir/latency_t${th}.json"
  done
}

eval_stage() {
  mkdir -p /out/stack/eval
  for base in $BASES; do
    local tag=${base%%:*}
    t "eval widev_$tag"
    python3 /repo/scripts/en_stack_eval.py eval \
      --candidates "/out/stack/scored/widev_${tag}.jsonl" \
      --m2 /data/ABCN.dev.gold.bea19.m2 --name "widev_${tag}" \
      --out-dir /out/stack/eval \
      --gate linear=/data/gate.linear.json --gate gbdt=/data/gate.gbdt.json \
      --workers "$N" --official-m2scorer /code/data/m2scorer/scripts/m2scorer.py
    t "eval conll14_$tag (dev-selected + CV)"
    python3 /repo/scripts/en_stack_eval.py eval \
      --candidates "/out/stack/scored/conll14_${tag}.jsonl" \
      --m2 /code/data/official-2014.combined.m2 --name "conll14_${tag}" \
      --out-dir /out/stack/eval \
      --gate linear=/data/gate.linear.json --gate gbdt=/data/gate.gbdt.json \
      --workers "$N" --cv \
      --dev-selection "/out/stack/eval/widev_${tag}.eval.json" \
      --write-outputs --official-m2scorer /code/data/m2scorer/scripts/m2scorer.py
  done
  latency_calc
}

smoke_stage() {
  ensure_model
  mkdir -p /out/stack/smoke
  head -n 12 /code/data/conll14_sources.txt > /tmp/smoke_in.txt
  ROUNDS=4 MIN_CONFIDENCE=0.3 ORT_THREADS=$N \
    ruby /repo/scripts/en_stack_decode.rb /tmp/model /tmp/smoke_in.txt \
      /out/stack/smoke/cands.jsonl
  python3 /repo/scripts/en_stack_score.py \
    --candidates /out/stack/smoke/cands.jsonl \
    --out /out/stack/smoke/scored.jsonl --kinds all --device auto --batch 64 \
    --timing-out /out/stack/smoke/pll_timing.jsonl
  python3 - <<'PY'
import json
recs = [json.loads(l) for l in open("/out/stack/smoke/scored.jsonl")]
assert len(recs) == 12
ncand = sum(len(r["candidates"]) for r in recs)
assert all("lm_total" in c and "applied" in c
           for r in recs for c in r["candidates"])
print("SMOKE_OK", ncand, "candidates scored",
      "first pll_ms", recs[0]["pll_ms"])
PY
}

case "$STAGE" in
  smoke) install_deps; smoke_stage ;;
  decode) install_deps; ensure_model; decode_all ;;
  score) install_deps; score_all ;;
  latency) install_deps; latency_stage ;;
  latency_calc) latency_calc ;;
  eval) install_deps; eval_stage ;;
  eval_latency) install_deps; ensure_model; latency_stage; eval_stage ;;
  all) install_deps; ensure_model; decode_all; score_all; latency_stage; eval_stage ;;
  *) echo "unknown STAGE=$STAGE" >&2; exit 1 ;;
esac
t "STAGE $STAGE done"
