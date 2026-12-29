#!/bin/bash
# N-best edit rescoring job (kotoshu/kotoshu#460) on HF Jobs (cpu-performance).
#
# Mounts expected:
#   /app/lib      gem lib tree (includes kotoshu/grammar/spm_bpe.rb for deberta)
#   /app/scripts  gem scripts (grammar_gector_decode_nbest.rb)
#   /repo/scripts models scripts (nbest_rescore.py, realword_pll.py)
#   /model        kotoshu/gec-artifacts/deberta-en-real-mix
#   /code         kotoshu/kotoshu-code dataset
#   /out          writable bucket dir
#
# ENV: SMOKE=1 LIMIT=12  quick end-to-end smoke run
#      SHARDS=12         parallel decode workers
set -euo pipefail

SMOKE=${SMOKE:-0}
LIMIT=${LIMIT:-12}
SHARDS=${SHARDS:-12}
ROUNDS=${ROUNDS:-4}
t() { echo "[$(date -u +%H:%M:%S)] $*"; }

t "install gems"
gem install -q --no-document onnxruntime thor rubyzip \
  'lutaml:~> 0.12.48' 'moxml:~> 0.5' 'leptris:~> 1.9' 'yeptris:~> 0.6'
t "install python stack"
apt-get update -qq && apt-get install -y -qq python3-minimal python3-pip >/dev/null 2>&1
python3 -m pip install -q --break-system-packages \
  --index-url https://download.pytorch.org/whl/cpu torch
python3 -m pip install -q --break-system-packages \
  'transformers==4.50.3' numpy sentencepiece protobuf

N=$(nproc)
t "nproc=$N"
mkdir -p /out/nbest/shards
if [ "$SMOKE" = "1" ]; then
  head -n "$LIMIT" /code/data/conll14_sources.txt > /tmp/in.txt
  EXTRA="--limit $LIMIT"
else
  cp /code/data/conll14_sources.txt /tmp/in.txt
  EXTRA=""
fi

THREADS=$(( N / SHARDS ))
[ "$THREADS" -lt 1 ] && THREADS=1
t "decode: shards=$SHARDS threads=$THREADS"
for i in $(seq 0 $((SHARDS - 1))); do
  ORT_THREADS=$THREADS ROUNDS=$ROUNDS ruby -I/app/lib -rkotoshu \
    /app/scripts/grammar_gector_decode_nbest.rb /model /tmp/in.txt \
    /out/nbest/shards/shard_$i.jsonl "$i" "$SHARDS" \
    > /out/nbest/shards/shard_$i.log 2>&1 &
done
wait
t "decode done"
tail -n 20 /out/nbest/shards/shard_*.log

cat /out/nbest/shards/shard_*.jsonl > /tmp/all_raw.jsonl
EXPECTED=$(wc -l < /tmp/in.txt)
python3 - "$EXPECTED" <<'PY'
import json, sys
expected = int(sys.argv[1])
rows = [json.loads(l) for l in open('/tmp/all_raw.jsonl')]
rows.sort(key=lambda r: r['id'])
ids = [r['id'] for r in rows]
assert len(rows) == expected and ids == list(range(expected)), \
    f"merged {len(rows)} expected {expected}"
with open('/out/nbest/candidates.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("merged candidates:", len(rows))
PY

t "sequential timing samples"
awk 'NR % 32 == 1 { print; n += 1; if (n == 24) exit }' /tmp/in.txt \
  > /tmp/timing_in.txt
ORT_THREADS=$N WARMUP=1 BASELINE_ONLY=1 ROUNDS=$ROUNDS ruby -I/app/lib -rkotoshu \
  /app/scripts/grammar_gector_decode_nbest.rb /model /tmp/timing_in.txt \
  /out/nbest/timing_baseline.jsonl \
  > /out/nbest/timing_baseline.log 2>&1
ORT_THREADS=$N WARMUP=1 GREEDY_FAST=1 ROUNDS=$ROUNDS ruby -I/app/lib -rkotoshu \
  /app/scripts/grammar_gector_decode_nbest.rb /model /tmp/timing_in.txt \
  /out/nbest/timing_greedy_fast.jsonl \
  > /out/nbest/timing_greedy_fast.log 2>&1
ORT_THREADS=$N WARMUP=1 ROUNDS=$ROUNDS ruby -I/app/lib -rkotoshu \
  /app/scripts/grammar_gector_decode_nbest.rb /model /tmp/timing_in.txt \
  /out/nbest/timing_nbest.jsonl \
  > /out/nbest/timing_nbest.log 2>&1
python3 - <<'PY'
import json
base = {r["id"]: r["baseline"] for r in map(json.loads, open("/out/nbest/timing_baseline.jsonl"))}
fast = {r["id"]: r["baseline"] for r in map(json.loads, open("/out/nbest/timing_greedy_fast.jsonl"))}
nb = {r["id"]: r["baseline"] for r in map(json.loads, open("/out/nbest/timing_nbest.jsonl"))}
assert base == fast == nb, "greedy baselines differ between latency modes"
print("latency modes agree on greedy baseline:", len(base), "sentences")
PY
t "timing done: $(wc -l < /out/nbest/timing_baseline.jsonl) baseline rows"

t "rescore"
python3 /repo/scripts/nbest_rescore.py \
  --candidates /out/nbest/candidates.jsonl \
  --m2 /code/data/official-2014.combined.m2 \
  --sources /code/data/conll14_sources.txt \
  --m2scorer /code/data/m2scorer/scripts/m2scorer.py \
  --out-dir /out/nbest --report /out/nbest/report.json \
  --timing-nbest /out/nbest/timing_nbest.jsonl \
  --timing-greedy-fast /out/nbest/timing_greedy_fast.jsonl \
  --timing-baseline /out/nbest/timing_baseline.jsonl \
  --scored-out /out/nbest/scored_candidates.jsonl \
  --workers 8 $EXTRA
t "done"
