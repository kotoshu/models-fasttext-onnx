# Static int8 quantization lane for the deberta GECToR rungs (kotoshu/kotoshu#461, S6)

The deberta rungs ship `quantize: false`: `package_job.py` passes
`--no-quantize` and `cast_fp16_onnx.py` writes an fp16-stored ONNX (fp16
weight bytes + Cast-to-fp32 nodes) under the serving filename
`gec-tagger.int8.onnx`. ONNX Runtime dynamic int8 (`quantize_dynamic`)
collapsed deberta activations (2026-11-20 deberta law: 0 edits on the whole
gate).

This lane builds the static int8 successor and measures it honestly on the
published English rung `deberta-en-real-mix` (kotoshu/grammar-en
v0.5.0-deberta-real-mix; gate F0.5 **0.5835**, P 0.6235 / R 0.4644, official
M² scorer on full CoNLL-14, 4 decode rounds, MIN_CONFIDENCE 0.0).

## Lane

| file | runs in | role |
|---|---|---|
| `scripts/quantize_static_lane.py` | python:3.12 CPU job | calibration, `quantize_static` (QDQ/QOperator) and weight-only variants, parity/sanity gates, single-forward timing, optimized-graph + per-op profiling, calibrated-range diagnostics |
| `scripts/quant_static_probe.rb` | ruby:3.4 job | gem-runtime (same ORT gem + SpmBpe path) per-word top-5 probe and repeated-forward bench |
| `scripts/eval_static_int8_job.py` | ruby:3.4 job | gem-path perf slice (`eval_perf.rb`), full CoNLL-14 decode (`grammar_gector_decode.rb` ROUNDS=4 MIN_CONFIDENCE=0.0) and official `m2scorer` for the fp16 artifact and the quantized artifact |
| `scripts/launch_static_int8_lane.sh` | workstation | `stage` / `quantize` / `eval` launchers for the HF Jobs |

Calibration and validation slices: clean Wikipedia sentences sampled
deterministically from the factory base corpus (`base_en_xl.txt`): every
500th eligible line (6-45 words, <=400 chars, never a CoNLL-14 line); first
400 -> `calib_en.txt`, next 150 -> `valid_en.txt`, next 100 -> `perf_en.txt`.
The CoNLL-14 test set is never used for calibration or variant selection.
Inputs are tokenized with the exact SpmBpe serving encoder
(`pieces.json` + `charsmap.json`, per-word metaspace, char-level Viterbi,
CLS=1/SEP=2) in the model's real batch=1 input format.

The quantized model dirs (onnx + labels/pieces/charsmap) live on the
`rhtse/jobs-artifacts` bucket at `quant-en/<variant>/`.

## What the sweep found

1. **Per-tensor int8 activation quantization collapses DeBERTa-v3 through
   massive activation outliers, not format bugs.** Calibrated activation
   ranges reach **490** (QInt8 symmetric) / **3498** (QUInt8 asymmetric) on
   `layer.2/output/dense/MatMul_output_0` and 120-250 across the 12 layers'
   attention/dense outputs, while typical hidden values are O(1-5). The
   quantized logits are attenuated (`logit_slope` 0.25-0.53 vs fp16) and the
   edit signal collapses: QDQ minmax 94.6% word agreement with 0-3% edit
   recall; excluding MatMul output quantization (`MatMulIntegerToFloat`)
   raises agreement to 98.3% but the residual attenuation still reduces the
   edit rate to 0.0005 (24/25 sentences collapse to all-$KEEP); excluding the
   non-constant-B attention MatMuls or the embedding Gather changes nothing
   material. Percentile (99.99, padded calibration) is identical to MinMax:
   the outliers are pervasive hidden dimensions, not rare tokens.
2. **QInt8 activations leave the QDQ graph unfused on ORT CPU.** The QDQ
   graph kept 556 DequantizeLinear nodes and ran at 260-300 ms/forward
   (fp16: 21 ms); ORT's default CPU activation type QUInt8 fuses the same
   graph to `QLinearMatMul` (145 fused, 28-35 ms/forward, `MatMulIntegerToFloat`
   for input-only quantization) — but accuracy is bounded by finding 1.
3. **Shared DeBERTa weights hide behind Identity nodes.** 24
   query_proj_1/key_proj_1 MatMuls consume their weights through an Identity
   in the torch export; the QDQ quantizer then treats the weight as an
   activation (per-tensor) instead of a per-channel weight. The lane strips
   those Identity nodes before quantization (exact graph rewrite).
4. **Weight-only W8A32 is the viable int8 form, but the same outlier dims
   amplify weight rounding.** Per-channel int8 MatMul weights + per-row int8
   embedding reach 1.976x size vs fp16 and logit corr 0.993, yet 97.5% of
   the weight-rounding output error comes from the few massive activation
   dimensions (x up to ~490 multiplies the weight rounding error). GPTQ-style
   error compensation (calibrated activation Hessian, `gptq_quantize_weights`)
   barely moves it (corr 0.994).
5. **Outlier-row protection fixes it.** For each MatMul weight, the input
   rows that feed massive activation dimensions (per-dim max |x| from the
   calibration slice > 4 x median) stay fp16 and are applied as a small
   correction MatMul over the gathered activation columns:

   `out = x @ DQ(W_main_int8) + Gather(x, outlier_dims) @ W_outlier_fp16`

   155 rows across 45 of 73 unique weights (+0.83 MB) cut mean abs logit
   diff from 0.425 to **0.091**, logit slope to **0.9986**, word argmax
   agreement to **99.81%**, and edit-set recall to **94.6%** (weight-only
   outlier-protected int8, 1.967x size vs fp16).

## Variant sweep (100 held-out clean sentences, 3015 tokens, 2147 words, 37 fp16 edits)

| variant | size MB | x vs fp16 | fwd ms (py ORT) | word agr | edit recall | edit prec | collapse | logit mad | corr | slope |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 shipped (reference) | 349.7 | 1.00 | 21.2 | 1.000 | 1.00 | 1.00 | 0 | 0.002 vs fp32 | 1.000 | 1.000 |
| qdq_sym_minmax (QInt8) | 177.2 | 1.97 | 298.2 | 0.946 | 0.00 | 0.00 | 14 | 6.40 | - | - |
| qdq_sym_pct_pad (QInt8, percentile) | 177.2 | 1.97 | 299.0 | 0.979 | 0.14 | 0.26 | 22 | 5.24 | 0.586 | 0.321 |
| qdq_constb_sym_pct_pad (no attn score MM) | 177.1 | 1.98 | 292.3 | 0.978 | 0.14 | 0.25 | 21 | 5.41 | - | - |
| qdq_sym_minmax_nogather (emb fp16) | 262.3 | 1.33 | 300.6 | 0.952 | 0.11 | 0.06 | 12 | 6.36 | - | - |
| qdq_quint8_minmax (QUInt8 asym) | 177.2 | 1.97 | 35.7 | 0.000 | 1.00 | 0.02 | 0 | 11.27 | -0.177 | -0.041 |
| qdq_quint8_pct_pad (QUInt8 asym) | 177.2 | 1.97 | 35.6 | 0.974 | 0.14 | 0.17 | 21 | 5.29 | 0.480 | 0.250 |
| qdq_quint8_pct_pad_constb | 177.1 | 1.98 | 31.4 | 0.973 | 0.14 | 0.17 | 19 | 5.45 | 0.534 | 0.260 |
| qdq_quint8_pct_pad_inonly (MatMulIntegerToFloat) | 177.1 | 1.98 | 96.8 | 0.983 | 0.03 | 1.00 | 24 | 3.04 | 0.826 | 0.533 |
| qdq_quint8_pct_pad_constb_inonly | 177.0 | 1.98 | 94.6 | 0.983 | 0.00 | 0.00 | 25 | 3.01 | 0.819 | 0.532 |
| qop_sym_minmax (QOperator, QUInt8) | 205.4 | 1.70 | 35.5 | 0.966 | 0.05 | 0.05 | 16 | 6.14 | - | - |
| qop_quint8_minmax | 177.1 | 1.98 | 28.1 | 0.000 | 1.00 | 0.02 | 0 | 11.22 | -0.167 | -0.039 |
| weight_only_int8 (W8A32, RTN) | 177.0 | 1.98 | 150.2 | 0.995 | 0.84 | 0.91 | 2 | 0.42 | 0.993 | 0.968 |
| weight_only_int8_embfp16 | 261.6 | 1.34 | 148.2 | 0.996 | 0.86 | 0.89 | 2 | 0.43 | 0.993 | 0.971 |
| weight_only_gptq_int8 (Hessian OBS) | 177.0 | 1.98 | 150.7 | 0.996 | 0.86 | 0.91 | 2 | 0.41 | 0.994 | 0.973 |
| **weight_only_outlier_int8** | **177.8** | **1.97** | **148.5** | **0.998** | **0.95** | **0.95** | **1** | **0.091** | **1.000** | **0.999** |
| weight_only_outlier_int8_t2 (2x threshold) | 183.4 | 1.91 | 154.7 | 0.999 | 0.95 | 0.97 | 1 | 0.084 | 1.000 | 0.998 |
| weight_only_outlier_int8_embfp16 | 262.5 | 1.33 | 147.4 | 0.999 | 0.97 | 0.95 | 0 | 0.086 | 1.000 | 1.000 |
| weight_only_outlier_int8_t2_embfp16 | 268.0 | 1.30 | 149.6 | 0.999 | 0.95 | 1.00 | 1 | 0.084 | 1.000 | 0.998 |

All fp16 vs fp32 reference parity: word agreement 1.0, mean abs logit diff
0.0022. "collapse" counts sentences where fp16 predicts edits and the
variant predicts none. Fwd ms is single-sentence forward, python ORT
CPUExecutionProvider on the HF cpu-performance runner (32 vCPU); the same
single-category ordering holds in the gem ORT runtime (probe below).

## Chosen variant: `weight_only_outlier_int8`

- size **177,830,118 bytes** = **1.967x** smaller than the shipped fp16
  artifact (349,733,531 bytes; 3.93x smaller than the 698.5 MB fp32 export).
  The pure int8 weight+embedding floor is 1 byte/param on 174.4 M params
  (174.4 MB = 1.996x vs 2-byte fp16); the remaining ~3.4 MB is per-channel
  scales, fp16 outlier rows, fp32 biases/LayerNorm gains and graph constants.
- algorithm: strip the 24 Identity weight wrappers; per-output-channel
  symmetric int8 MatMul weights with per-consumer DequantizeLinear (so ORT
  can fuse them to MatMulNBits); per-row symmetric int8 word-embedding table
  (Gather int8 -> Cast -> Mul with gathered row scales); fp16 rows for the
  massive-activation input dimensions (45 of 73 unique weights carry
  protected rows, 155 rows total, threshold 4x median of calibration
  per-dim max |x|).
- calibration: 400 clean sentences / 11,228 tokens from `calib_en.txt`
  (sha256 aacf4d19caaa1c3b). Weight-only needs no activation calibration;
  the slice only drives the outlier-dimension detection.

## Gem-path gate measurement (HF Jobs ruby:3.4, cpu-performance, x86-64)

Same artifact comparison, both decoded through the shipped Ruby decoder
(`scripts/grammar_gector_decode.rb`, gem `Kotoshu::Grammar::GectorDecoder` +
`SpmBpe`, ROUNDS=4, MIN_CONFIDENCE=0.0, official `m2scorer.py
--max_unchanged_words 2` on kotoshu-code `conll14_sources.txt` /
`official-2014.combined.m2`):

| artifact | size (bytes) | x vs fp16 | perf slice (100 sents) | peak RSS (perf / full) | gem forward (17 tok) | full CoNLL-14 decode | Precision | Recall | F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 shipped `gec-tagger.int8.onnx` | 349,733,531 | 1.000 | 4,967.3 ms/sent | 1345.2 / 1444.8 MB | 26.9 ms | 12,016.6 s (3.34 h) | 0.6235 | 0.4644 | 0.5835 |
| static int8 `weight_only_outlier_int8` | 177,830,118 | 1.967 | 5,182.8 ms/sent | 439.5 / 470.1 MB | 148.2 ms | 12,579.4 s (3.49 h) | 0.6232 | 0.4637 | 0.5830 |

- The fp16 rerun in the same job reproduces the published gate exactly
  (P 0.6235 / R 0.4644 / F0.5 0.5835).
- Int8 delta vs fp16: **F0.5 -0.0005** (P -0.0003, R -0.0007). The decoded
  outputs are token-identical on 1,275 / 1,312 sentences (97.18%); both change
  947 / 1,312 sentences vs the source.
- Gem-runtime probe: per-word top-1 agreement 1.0 on the 3 probe sentences,
  finite logits (the shipped ORT gem executes the quantized graph soundly).
- Peak RSS: 3.06x lower on the perf slice, 3.07x lower on the full decode
  (1,444.8 -> 470.1 MB).
- Model forward (gem ORT, 17 tokens): 148.2 ms vs 26.9 ms — 5.5x slower.
  ORT fuses only the 49 single-use weight DequantizeLinear nodes into
  MatMulNBits; the 48 shared-weight consumers stay as unfused DequantizeLinear
  (~108 ms/forward), plus 97 small outlier-correction MatMuls. End-to-end
  decode is Ruby-bound (the 5000-label softmax loop dominates: 4.97 vs 5.18
  s/sentence on the perf slice, 3.34 vs 3.49 h full decode), so the model
  forward cost shows up as ~+4-5% end-to-end.


## Verdict

- **Win on size and memory at gate parity.** `weight_only_outlier_int8` is
  177,830,118 bytes (1.967x smaller than the shipped fp16 349,733,531 B;
  3.93x smaller than the 698.5 MB fp32 export) and holds the published gate:
  F0.5 0.5830 vs 0.5835 (P 0.6232 / R 0.4637 vs P 0.6235 / R 0.4644), with
  the fp16 baseline reproduced exactly in the same job. Peak RSS drops
  3.06-3.07x (1,444.8 -> 470.1 MB full decode; 1,345.2 -> 439.5 MB perf
  slice). The 2x-size threshold (174.87 MB) is missed by 1.7%; 174.4 MB is
  the pure int8 floor for the rung's 174.4 M parameters at 1 byte/param
  before scales and graph metadata.
- **Latency is not a win.** Model forward in the gem runtime is 5.5x slower
  (148.2 vs 26.9 ms) because ORT leaves the 48 shared-weight DequantizeLinear
  nodes unfused and the outlier correction adds small fp32 MatMuls; end-to-end
  decode is Ruby-bound and ~4-5% slower (5.18 vs 4.97 s/sentence; 3.49 vs
  3.34 h). The DoD is met through the size arm, not the latency arm.
- **A8 static quantization stays a negative on DeBERTa-v3** (per-tensor
  activation quantization is destroyed by massive activation outliers); a
  QAT lane would be needed if true int8 activations are required.
- **Scope**: en rung measured; de rung and QAT variant not run.


## Wiring into `package_job.py` (kotoshu gem repo, for the owner)

Registry knob (e.g. `factory/registry/deberta-en-real-mix.yaml`):

```yaml
quantize: false            # keep the fp16 fallback path unchanged
static_quantize:
  variant: weight_only_outlier_int8
  calib_from_corpus: base_en_xl.txt    # already mounted at /corpora in package()
```

`factory/package_job.py` (after `prune_export_hf.py` writes the fp32 export
and before the parity gate):

```diff
     if reg.get("quantize") is False:
         # deberta law (2026-11-20): quantize_dynamic collapses deberta
         # activations — registries shipping deberta set quantize: false
         # and the fp16-cast export is shipped as gec-tagger.int8.onnx
         np += ["--no-quantize"]
+    static_q = reg.get("static_quantize")
+    if reg.get("quantize") is False and not static_q:
+        np += ["--no-quantize"]
```

```diff
     if marker:
         shutil.copy(marker, os.path.join(out, "prefix_space"))
+
+    if static_q:
+        # static-int8 lane (issue #461): calibrate from the mounted prune
+        # corpus and replace the fp16-cast onnx with the quantized model
+        qdir = os.path.join(out, "static-int8")
+        subprocess.run([sys.executable,
+                        os.path.join(scripts, "quantize_static_lane.py"),
+                        "--lang", lang, "--rung", lang,
+                        "--artifact-dir", out,
+                        "--calib-from-corpus",
+                        f"/corpora/{static_q.get('calib_from_corpus', prune_corpus)}",
+                        "--conll-exclude",
+                        "/code/data/conll14_sources.txt",
+                        "--out-dir", qdir,
+                        "--variants", static_q["variant"]], check=True)
+        variant_dir = os.path.join(qdir, static_q["variant"])
+        shutil.copy(os.path.join(variant_dir, "gec-tagger.int8.onnx"),
+                    os.path.join(out, "gec-tagger.int8.onnx"))
+        # keep the lane's parity report alongside parity.json
+        shutil.copy(os.path.join(qdir, "variants.json"),
+                    os.path.join(out, "static-int8.json"))
```

`quantize_static_lane.py --artifact-dir out` needs `gec-gector.onnx` (the
fp32 export `prune_export_hf.py` already writes), `pieces.json`,
`charsmap.json`, `labels.json` and the shipped fp16 `gec-tagger.int8.onnx`
(the `--no-quantize` export in `out`). The lane writes the variant model dir
plus `variants.json` (parity + size + diagnostics) and never touches the
registry or the hub.

## Reproduce

```bash
# 1. stage clean slices (400 calib / 150 valid / 100 perf) and ruby scripts
scripts/launch_static_int8_lane.sh stage
# 2. quantization + parity sweep on an HF CPU job
VARIANTS=weight_only_outlier_int8 scripts/launch_static_int8_lane.sh quantize
# 3. gem-path gate eval (perf slice + full CoNLL-14 + m2scorer) on ruby:3.4
VARIANT=weight_only_outlier_int8 scripts/launch_static_int8_lane.sh eval
```

Results JSON: `eval/reports/static-int8-en.json`.

## v0.6.0 large checkpoint re-measurement (2027-01-02, #517)

The earlier lane measured the base v0.5.0 artifact (349.7 MB fp16). For the
shipped English v0.6.0 rung (`grammar-en`, deberta-v3-large, 844,761,900 B
fp16) a training checkpoint is reachable in the jobs bucket:
`gec/deberta-en-large-merged/r1s2/final/model.safetensors` (1,756,597,704 B,
sha256 `7e6f99f9…e9745`; config sha256 `5a6f7768…b483f`). Re-running
`prune_export_hf.py` (corpus keep from `base_en_xl.txt`, fp16 cast) on it
gives 110,783 pieces with `pieces.json` sha256 `e7033113697d…5b39e` —
identical to the shipped file — and an fp16 export that is numerically
identical to the shipped ONNX on 50 clean sentences (word agreement 1.0,
row agreement 1.0, max abs logit diff 0.0; exported ONNX 844,797,706 B vs
shipped 844,761,900 B from graph metadata). The checkpoint is the v0.6.0
source weights (jobs `k27-sv2-quant` 6b38461e96fdc27e8a676f66 and
`k27-sv2-quant-eval*`).

Variant sweep on the deterministic clean slices (400 calib / 150 valid /
100 perf from `base_en_xl.txt`, CoNLL-14 excluded; fp16 reference 8 edits on
1,432 valid words):

| variant | size bytes | x vs fp16 | fwd ms (py ORT) | word agr | edit recall | collapse | logit mad | slope |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 export (reference) | 844,797,706 | 1.00 | 67.7 | 1.000 | 1.00 | 0 | 0.002 vs fp32 | 1.000 |
| `qdq_quint8_pct_pad_inonly` (static W8A8) | 427,032,480 | 1.978 | 308.7 | 0.9958 | 0.333 | 7 | 0.731 | 0.974 |
| `weight_only_outlier_int8` | 428,821,955 | 1.970 | 529.3 | 0.9995 | 0.917 | 0 | 0.061 | 1.004 |

Static W8A8 remains a negative on the large checkpoint (the same
activation-outlier collapse as v0.5.0: 7 of 100 sentences lose every edit;
the QDQ graph also fails `onnx.checker` topological ordering while still
running in ORT). Weight-only outlier-protected int8 keeps the edit signal
(99 of 145 weights carry 556 protected fp16 rows vs 155 rows on v0.5.0,
hence the larger forward slowdown).

Gem-path CoNLL-14 measurement (`grammar_gector_decode.rb`, kotoshu 1.0.24,
onnxruntime 0.11.9, SpmBpe, 4 rounds; perf slice = 100 clean sentences):

| artifact | mc | size bytes | Precision | Recall | F0.5 | full decode wall | peak RSS (full) | perf slice ms/sent | peak RSS (perf) | gem forward 17 tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 shipped | 0.0 (gate) | 844,761,900 | 0.6630 | 0.4570 | 0.6082 | 250.1 s | 3,255.7 MB | 122.5 | 3,256.7 MB | 87.8 ms |
| `weight_only_outlier_int8` | 0.0 (gate) | 428,821,955 | 0.6614 | 0.4545 | 0.6062 | 1,285.5 s | 1,046.8 MB | 656.3 | 987.7 MB | 498.6 ms |
| fp16 shipped | 0.8 (serving base) | 844,761,900 | 0.7069 | 0.4093 | 0.6172 | 206.1 s | 3,256.5 MB | 101.3 | 3,256.4 MB | 71.6 ms |
| `weight_only_outlier_int8` | 0.8 (serving base) | 428,821,955 | 0.7070 | 0.4116 | 0.6183 | 1,157.2 s | 1,045.2 MB | 632.3 | 1,016.4 MB | 544.0 ms |

- Gate parity: F0.5 −0.0020 (P −0.0016 / R −0.0025); serving-base parity
  +0.0011 (P +0.0001 / R +0.0023). Gem-runtime per-word top-1 agreement 1.0
  on the 3 probe sentences. The int8 and fp16 decodes differ on 25/1,312
  sentences at the gate and 17/1,312 at the serving base (changed vs the
  source: 890 vs 891 and 821 vs 821), the source of the ±0.1–0.2 pt drift.
  The gate rows were decoded with an explicit `MIN_CONFIDENCE=0.0` through
  the main-branch `grammar_gector_decode.rb`; the serving-base rows use the
  artifact `serving.json` value 0.8 (both models identical settings).
- Size 428,821,955 B = 1.970x smaller than 844,761,900 B, still 1.72x over
  the 250 MB ceiling (the int8 floor is ~422 MB for ~422M parameters).
  Peak RSS drops 3.11x to 1.02–1.05 GB (at the ~1 GB target). Decode is
  5.1–5.6x slower end to end (632–656 vs 101–122 ms/sentence on the perf
  slice), failing the <=100 ms target by ~6x.
- The 250 MB ceiling is unreachable at int8 for this encoder: QAT does not
  change the parameter count, and non-embedding weights alone are ~309 MB;
  reaching it needs a smaller/distilled encoder (see
  `eval/reports/en-student-base-v060.json` for the base-encoder prefix
  measurement).
