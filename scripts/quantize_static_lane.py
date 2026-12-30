#!/usr/bin/env python3
"""Static int8 quantization lane for the deberta GECToR rungs (issue #461, S6).

Quantizes the fp32 ONNX export (`gec-gector.onnx`) of a packaged deberta
artifact and gates every variant against the shipped fp16 artifact (and the
fp32 export) on a held-out clean slice. Two families of variants:

  * onnxruntime.quantization.quantize_static (QDQ / QOperator, int8
    activations + per-channel int8 weights) calibrated in the model's real
    serving input format — the gem's SpmBpe encoder over the artifact's
    `pieces.json` + `charsmap.json` (per-word metaspace, char-Viterbi,
    CLS=1 / SEP=2).
  * weight-only W8A32 (custom graph transform, no activation quantization):
    per-output-channel int8 MatMul weights + per-row int8 embedding, with
    protected fp16 weight rows for the massive-activation dimensions that
    calibration finds (`weight_only_outlier_int8` — the shipped candidate).

Gates on the validation slice:
  - finite logits (NaN/Inf check — the dynamic-int8 "scale issue" gate)
  - token / word / row argmax agreement vs fp16 and vs fp32
  - edit rate (non-$KEEP words) and edit-set recall/precision vs fp16
    (the 2026-11-20 collapse showed up as edit rate 0)
  - keep-collapse sentences (fp16 edits > 0, quantized edits == 0)
  - mean / max abs logit diff, logit correlation and linear slope vs fp16
  - single-forward latency, file size, optimized-graph op histogram and
    per-op time, calibrated activation range outliers

The calibration / validation slices are clean Wikipedia sentences sampled
deterministically from the factory base corpus (`base_en_xl.txt`), never the
CoNLL-14 test set (the gate instrument stays blind to calibration).

Usage (in an HF CPU job; artifact dir mounted, outputs on the rw bucket):
  python3 scripts/quantize_static_lane.py \
    --lang en --rung deberta-en-real-mix --artifact-dir /model \
    --calib-file /calib/calib_en.txt --valid-file /calib/valid_en.txt \
    --out-dir /ckvol/quant-en --variants weight_only_outlier_int8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

CLS, SEP = 1, 2
METASPACE = "\u2581"
MAX_PIECE_CHARS = 32

METADATA_FILES = ("labels.json", "pieces.json", "charsmap.json",
                  "serving.json")

# Forward-declared variant table. Each variant is a quantize_static config:
#   quant_format: QDQ | QOperator | weight_only (custom W8A32 transform)
#   calibrate:    minmax | percentile
#   op_types:     ONNX ops eligible for quantization
#   exclude_nonconst_matmul: leave activation x activation MatMuls in fp32
#   exclude_matmul_output: QDQ only: do not quantize MatMul outputs
#                 (OpTypesToExcludeOutputQuantization -> fp32 accumulation,
#                 MatMulIntegerToFloat fusion)
#   activation_symmetric: symmetric activation ranges (zp = 0)
#   activation_type: qint8 | quint8 (ORT's default CPU activation type is
#                 QUInt8; QInt8 activations are what left the QDQ graph
#                 unfused in the first sweep)
#   pad_calib:    pad calibration rows to a fixed length (the ORT percentile
#                 calibrator cannot merge ragged sequence shapes)
VARIANTS = {
    # --- QInt8-activation sweep (documented negatives; see docs note) ---
    "qdq_sym_minmax": dict(
        quant_format="QDQ", calibrate="minmax", percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=True, pad_calib=False),
    "qdq_constb_sym_minmax": dict(
        quant_format="QDQ", calibrate="minmax", percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=True,
        activation_symmetric=True, pad_calib=False),
    "qdq_sym_minmax_nogather": dict(
        quant_format="QDQ", calibrate="minmax", percentile=None,
        op_types=["MatMul"], exclude_nonconst_matmul=False,
        activation_symmetric=True, pad_calib=False),
    "qdq_constb_sym_minmax_nogather": dict(
        quant_format="QDQ", calibrate="minmax", percentile=None,
        op_types=["MatMul"], exclude_nonconst_matmul=True,
        activation_symmetric=True, pad_calib=False),
    "qdq_sym_pct_pad": dict(
        quant_format="QDQ", calibrate="percentile", percentile=99.99,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=True, pad_calib=True),
    "qdq_constb_sym_pct_pad": dict(
        quant_format="QDQ", calibrate="percentile", percentile=99.99,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=True,
        activation_symmetric=True, pad_calib=True),
    "qop_sym_minmax": dict(
        quant_format="QOperator", calibrate="minmax", percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=True, pad_calib=False,
        activation_type="quint8"),
    # --- ORT-default CPU activation type: QUInt8 asymmetric ---
    "qdq_quint8_minmax": dict(
        quant_format="QDQ", calibrate="minmax", percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=False, pad_calib=False,
        activation_type="quint8"),
    "qdq_quint8_pct_pad": dict(
        quant_format="QDQ", calibrate="percentile", percentile=99.99,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=False, pad_calib=True,
        activation_type="quint8"),
    "qdq_quint8_pct_pad_constb": dict(
        quant_format="QDQ", calibrate="percentile", percentile=99.99,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=True,
        activation_symmetric=False, pad_calib=True,
        activation_type="quint8"),
    "qdq_quint8_pct_pad_inonly": dict(
        quant_format="QDQ", calibrate="percentile", percentile=99.99,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        exclude_matmul_output=True, activation_symmetric=False,
        pad_calib=True, activation_type="quint8"),
    "qdq_quint8_pct_pad_constb_inonly": dict(
        quant_format="QDQ", calibrate="percentile", percentile=99.99,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=True,
        exclude_matmul_output=True, activation_symmetric=False,
        pad_calib=True, activation_type="quint8"),
    "qop_quint8_minmax": dict(
        quant_format="QOperator", calibrate="minmax", percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=False, pad_calib=False,
        activation_type="quint8"),
    # --- weight-only W8A32 (custom transform, no calibration) ---
    "weight_only_int8": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False),
    "weight_only_int8_embfp16": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False,
        quantize_embedding=False),
    "weight_only_int8_mse": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False, mse_scale=True),
    "weight_only_int8_mse_embfp16": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False, mse_scale=True,
        quantize_embedding=False),
    # GPTQ (OBS error-compensated) weight-only int8: per-channel weight
    # rounding compensates against the calibrated activation Hessian, which
    # is where the massive DeBERTa activation outliers do their damage
    "weight_only_gptq_int8": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False, gptq=True),
    "weight_only_gptq_int8_embfp16": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False, gptq=True,
        quantize_embedding=False),
    # weight-only int8 with protected fp16 outlier rows: the massive
    # activation dims (calibration max |x| > mult * median) keep their
    # weight rows in fp16 and are applied as a small correction MatMul
    "weight_only_outlier_int8": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False, outlier_rows=True,
        dim_threshold_mult=4.0, max_outlier_dims=128),
    "weight_only_outlier_int8_t2": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False, outlier_rows=True,
        dim_threshold_mult=2.0, max_outlier_dims=128),
    "weight_only_outlier_int8_embfp16": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False, outlier_rows=True,
        dim_threshold_mult=4.0, max_outlier_dims=128,
        quantize_embedding=False),
    "weight_only_outlier_int8_t2_embfp16": dict(
        quant_format="weight_only", calibrate=None, percentile=None,
        op_types=["MatMul", "Gather"], exclude_nonconst_matmul=False,
        activation_symmetric=None, pad_calib=False, outlier_rows=True,
        dim_threshold_mult=2.0, max_outlier_dims=128,
        quantize_embedding=False),
}


class SpmBpePort:
    """Exact Python port of lib/kotoshu/grammar/spm_bpe.rb (the mdeberta /
    deberta serving encoder — fixture-frozen vs DebertaV2TokenizerFast):
    charsmap-only normalization + NFC, per-word metaspace, char-level
    unigram Viterbi over piece scores, min-score unknowns fused into a
    single [UNK], CLS/SEP framing in encode_words."""

    def __init__(self, pieces_path, charsmap_path):
        self.piece_id = {}
        self.piece_score = {}
        scores = []
        for i, p in enumerate(json.load(open(pieces_path, encoding="utf-8"))):
            if p.get("type") == 6:
                continue
            self.piece_id[p["piece"]] = i
            self.piece_score[p["piece"]] = p["score"]
            scores.append(p["score"])
        self.unk_score = min(scores)
        self.unk = self.piece_id["[UNK]"]
        self.chars = json.load(open(charsmap_path, encoding="utf-8"))
        self.cache = {}

    def normalize(self, text):
        text = unicodedata.normalize("NFC", text)
        return "".join(self.chars.get(f"{ord(c):04X}", c) for c in text)

    def word_ids(self, word):
        if word not in self.cache:
            piece = METASPACE + self.normalize(word).replace(" ", METASPACE)
            self.cache[word] = self.segment_ids(piece)
        return self.cache[word]

    def encode_words(self, words):
        ids = [CLS]
        word_ids = [None]
        for i, w in enumerate(words):
            wids = self.word_ids(str(w))
            ids.extend(wids)
            word_ids.extend([i] * len(wids))
        ids.append(SEP)
        word_ids.append(None)
        return ids, word_ids

    def segment_ids(self, piece):
        whole = self.piece_id.get(piece)
        if whole is not None:
            return [whole]
        n = len(piece)
        best = [-math.inf] * (n + 1)
        best[0] = 0.0
        back = [None] * (n + 1)
        for end_i in range(1, n + 1):
            for start in range(max(end_i - MAX_PIECE_CHARS, 0), end_i):
                prev = best[start]
                if prev == -math.inf:
                    continue
                sub = piece[start:end_i]
                pid = self.piece_id.get(sub)
                if pid is not None:
                    score = self.piece_score[sub]
                elif end_i - start == 1:
                    score = self.unk_score
                else:
                    continue
                total = prev + score
                if total > best[end_i]:
                    best[end_i] = total
                    back[end_i] = end_i - start
        segs = []
        pos = n
        while pos > 0:
            ln = back[pos]
            segs.insert(0, piece[pos - ln:pos])
            pos -= ln
        out = []
        unknown_run = False
        for seg in segs:
            if seg in self.piece_id:
                out.append(self.piece_id[seg])
                unknown_run = False
            else:
                if not unknown_run:
                    out.append(self.unk)
                    unknown_run = True
        return out


def sha256_file(path, limit_bytes=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        read = 0
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            read += len(chunk)
            if limit_bytes and read >= limit_bytes:
                break
    return h.hexdigest()


def load_sentences(path, limit=None):
    rows = []
    for line in open(path, encoding="utf-8"):
        words = line.split()
        if words:
            rows.append(words)
            if limit and len(rows) >= limit:
                break
    return rows


def sample_corpus_slices(base_corpus, lang, slice_dir, conll_exclude_path=""):
    """Deterministic clean slices from the factory base corpus (Wikipedia):
    every 500th eligible line (6-45 words, <= 400 chars, never a line in the
    CoNLL-14 test set). First 400 -> calib_<lang>.txt, next 150 ->
    valid_<lang>.txt, next 100 -> perf_<lang>.txt. Same rule as the launcher
    `stage` step, so a package job can calibrate straight from the mounted
    prune corpus without extra mounts."""
    conll = set()
    if conll_exclude_path and os.path.exists(conll_exclude_path):
        conll = set(open(conll_exclude_path, encoding="utf-8").read()
                    .splitlines())
    calib, valid, perf, seen = [], [], [], set()
    i = 0
    for line in open(base_corpus, encoding="utf-8"):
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
    os.makedirs(slice_dir, exist_ok=True)
    paths = {}
    for name, rows in ((f"calib_{lang}.txt", calib),
                       (f"valid_{lang}.txt", valid),
                       (f"perf_{lang}.txt", perf)):
        p = os.path.join(slice_dir, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("\n".join(rows) + "\n")
        paths[name] = p
    return paths


def resolve_artifact_dir(artifact_dir, repo, rung):
    if artifact_dir and os.path.isdir(artifact_dir):
        return Path(artifact_dir)
    from huggingface_hub import snapshot_download
    snap = snapshot_download(repo_id=repo, repo_type="dataset",
                             allow_patterns=[f"{rung}/*"])
    return Path(snap) / rung


def model_input_dtype(sess):
    t = sess.get_inputs()[0].type
    return np.int64 if "int64" in t else np.int32


def tokenize_rows(sentences, tok, max_seq):
    rows = []
    for words in sentences:
        ids, word_ids = tok.encode_words(words)
        if len(ids) > max_seq:
            continue
        rows.append((words, ids, word_ids))
    return rows


def collect_constant_tensors(model):
    """Names of tensors whose value is compile-time constant: initializers,
    Constant nodes, and unary shape/type wrappers over constants."""
    inits = {i.name for i in model.graph.initializer}
    producers = {}
    for n in model.graph.node:
        for o in n.output:
            producers[o] = n
    cache = {}

    def is_const(name, depth=0):
        if name in inits:
            return True
        if name in cache:
            return cache[name]
        node = producers.get(name)
        if node is None or depth > 8:
            return False
        if node.op_type == "Constant":
            res = True
        elif node.op_type in ("Cast", "Identity", "Transpose", "Reshape",
                              "Squeeze", "Unsqueeze"):
            res = all(is_const(i, depth + 1) for i in node.input if i)
        else:
            res = False
        cache[name] = res
        return res

    return is_const


def make_calibration_reader(rows, dtype, pad_len=None, pad_id=0):
    """Rows are pre-tokenized into the model's serving input format:
    batch=1, real sentence length, no padding (pad_len is only set for the
    percentile calibrator, which needs homogeneous tensor shapes)."""
    from onnxruntime.quantization import CalibrationDataReader

    feeds = []
    for _words, ids, _wid in rows:
        if pad_len and len(ids) < pad_len:
            n_pad = pad_len - len(ids)
            feed_ids = list(ids) + [pad_id] * n_pad
            mask = [1] * len(ids) + [0] * n_pad
        else:
            feed_ids = list(ids)
            mask = [1] * len(ids)
        feeds.append({
            "input_ids": np.asarray([feed_ids], dtype=dtype),
            "attention_mask": np.asarray([mask], dtype=dtype),
        })

    class Reader(CalibrationDataReader):
        def __init__(self, items):
            self.items = items
            self.idx = 0

        def get_next(self):
            if self.idx >= len(self.items):
                return None
            item = self.items[self.idx]
            self.idx += 1
            return item

    return Reader(feeds)


def run_quantize_static(fp32_path, out_path, calib_rows, cfg, nodes_to_exclude,
                        pad_id=0):
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    extra = {
        "WeightSymmetric": True,
        "ActivationSymmetric": cfg["activation_symmetric"],
    }
    if cfg.get("exclude_matmul_output"):
        extra["OpTypesToExcludeOutputQuantization"] = ["MatMul"]
    method = CalibrationMethod.MinMax
    if cfg["calibrate"] == "percentile":
        method = CalibrationMethod.Percentile
        extra["CalibPercentile"] = cfg["percentile"]
    quant_format = (QuantFormat.QOperator
                    if cfg.get("quant_format") == "QOperator"
                    else QuantFormat.QDQ)
    activation_type = (QuantType.QUInt8
                       if cfg.get("activation_type") == "quint8"
                       else QuantType.QInt8)
    pad_len = None
    if cfg.get("pad_calib"):
        pad_len = max(len(r[1]) for r in calib_rows)
    reader = make_calibration_reader(calib_rows, np.int64, pad_len=pad_len,
                                     pad_id=pad_id)
    t0 = time.monotonic()
    quantize_static(
        str(fp32_path),
        str(out_path),
        reader,
        quant_format=quant_format,
        op_types_to_quantize=cfg["op_types"],
        per_channel=True,
        reduce_range=False,
        activation_type=activation_type,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=nodes_to_exclude,
        use_external_data_format=False,
        calibrate_method=method,
        extra_options=extra,
    )
    return round(time.monotonic() - t0, 2)


def cast_residual_fp32_to_fp16(path):
    """The quantizer leaves untouched fp32 initializers (biases, LayerNorm
    weights, the embedding table when Gather is excluded) in fp32. Store any
    float32 initializer >= 64 elements as fp16 + Cast-to-fp32 (the shipped
    deberta publish path, sound ops on x86 and arm64), protecting the
    QuantizeLinear/DequantizeLinear scale/zero-point initializers."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    protected = set()
    for node in graph.node:
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            for idx in (1, 2):
                if len(node.input) > idx and node.input[idx]:
                    protected.add(node.input[idx])

    before = os.path.getsize(path)
    casted = 0
    new_nodes = []
    new_inits = []
    removed = []
    for init in list(graph.initializer):
        if init.name in protected:
            continue
        arr = numpy_helper.to_array(init)
        if arr.dtype != np.float32 or arr.size < 64 or arr.ndim < 2:
            # 1-D initializers are biases / LayerNorm gains / QDQ and
            # QOperator scale+zero-point tables — never weight-shrink them
            continue
        stored = init.name + "_stored_fp16"
        removed.append(init.name)
        new_inits.append(numpy_helper.from_array(arr.astype(np.float16),
                                                 stored))
        new_nodes.append(helper.make_node(
            "Cast", [stored], [init.name], to=TensorProto.FLOAT,
            name=init.name + "_fp16cast"))
        casted += 1
    if not casted:
        return {"casted": 0, "bytes_before": before, "bytes_after": before}
    for name in removed:
        for init in [i for i in graph.initializer if i.name == name]:
            graph.initializer.remove(init)
    for init in new_inits:
        graph.initializer.append(init)
    # Cast nodes have no runtime inputs: prepending keeps topological order.
    for node in reversed(new_nodes):
        graph.node.insert(0, node)
    onnx.save(model, str(path))
    after = os.path.getsize(path)
    return {"casted": casted, "bytes_before": before, "bytes_after": after}


def word_predictions(logits, word_ids, n_words):
    """First-subtoken argmax per word (the gem GectorDecoder semantics)."""
    preds = {}
    for pos, w in enumerate(word_ids):
        if w is None or w in preds or w >= n_words:
            continue
        preds[w] = int(np.argmax(logits[pos]))
    return preds


def edit_set(preds, keep_id):
    return {w: lab for w, lab in preds.items() if lab != keep_id}


def compare_model(ref_out, cur_out, keep_id):
    """ref_out / cur_out: list of (word_preds, logits, finite)."""
    n = len(ref_out)
    tok_agree = tok_total = 0
    word_agree = word_total = 0
    row_agree = 0
    ref_edits = cur_edits = inter_exact = inter_any = 0
    collapse = 0
    logit_abs_sum = 0.0
    logit_n = 0
    logit_max = 0.0
    xs, ys = [], []
    finite = True
    total_words = 0
    ref_nonkeep = 0
    cur_nonkeep = 0
    for (r_preds, r_log, r_fin), (c_preds, c_log, c_fin) in zip(ref_out,
                                                               cur_out):
        finite = finite and r_fin and c_fin
        if r_log.shape != c_log.shape:
            c_log = None
        if c_log is not None:
            diff = np.abs(r_log.astype(np.float32) - c_log.astype(np.float32))
            logit_abs_sum += float(diff.sum())
            logit_n += int(diff.size)
            logit_max = max(logit_max, float(diff.max()))
            if len(xs) < 2:
                xs.append(r_log.astype(np.float32).ravel())
                ys.append(c_log.astype(np.float32).ravel())
        r_row = tuple(r_preds[w] for w in sorted(r_preds))
        c_row = tuple(c_preds[w] for w in sorted(c_preds))
        row_agree += int(r_row == c_row)
        for w in sorted(r_preds):
            if w in c_preds:
                word_total += 1
                word_agree += int(r_preds[w] == c_preds[w])
        total_words += len(r_preds)
        re = edit_set(r_preds, keep_id)
        ce = edit_set(c_preds, keep_id)
        ref_nonkeep += len(re)
        cur_nonkeep += len(ce)
        ref_edits += len(re)
        cur_edits += len(ce)
        inter_any += sum(1 for w in re if w in ce)
        inter_exact += sum(1 for w in re if ce.get(w) == re[w])
        if re and not ce:
            collapse += 1
    corr = slope = None
    if xs:
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        if x.size > 1 and x.std() > 0 and y.std() > 0:
            corr = round(float(np.corrcoef(x, y)[0, 1]), 4)
            slope = round(float(np.cov(x, y, bias=True)[0, 1]
                                / (np.var(x) + 1e-12)), 4)
    return {
        "sentences": n,
        "finite": finite,
        "word_argmax_agreement": round(word_agree / max(1, word_total), 5),
        "row_argmax_agreement": round(row_agree / max(1, n), 5),
        "ref_edit_rate": round(ref_nonkeep / max(1, total_words), 5),
        "cur_edit_rate": round(cur_nonkeep / max(1, total_words), 5),
        "edit_recall_any": round(inter_any / max(1, ref_edits), 5),
        "edit_recall_exact": round(inter_exact / max(1, ref_edits), 5),
        "edit_precision_any": round(inter_any / max(1, cur_edits), 5),
        "keep_collapse_sentences": collapse,
        "mean_abs_logit_diff": round(logit_abs_sum / max(1, logit_n), 5),
        "max_abs_logit_diff": round(logit_max, 4),
        "logit_corr": corr,
        "logit_slope": slope,
    }


def evaluate_models(models, rows, labels, keep_id):
    """models: {name: onnx_path}. Returns per-model outputs + latency."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sessions = {}
    load_secs = {}
    dtype = None
    for name, path in models.items():
        t0 = time.monotonic()
        sess = ort.InferenceSession(str(path), sess_options=opts,
                                    providers=["CPUExecutionProvider"])
        load_secs[name] = round(time.monotonic() - t0, 2)
        sessions[name] = sess
        if dtype is None:
            dtype = model_input_dtype(sess)

    outs = {}
    fwd_ms = {}
    for name, sess in sessions.items():
        name_outs = []
        for _words, ids, word_ids in rows:
            feed = {
                "input_ids": np.asarray([ids], dtype=dtype),
                "attention_mask": np.ones((1, len(ids)), dtype=dtype),
            }
            logits = sess.run(["logits"], feed)[0][0]
            finite = bool(np.isfinite(logits).all())
            preds = word_predictions(logits, word_ids, len(_words))
            name_outs.append((preds, logits, finite))
        outs[name] = name_outs
        # single-forward latency: 3 warmup passes, then median over up to 20
        n_lat = min(20, len(rows))
        for _ in range(min(3, len(rows))):
            _w, ids, _wid = rows[0]
            sess.run(["logits"], {
                "input_ids": np.asarray([ids], dtype=dtype),
                "attention_mask": np.ones((1, len(ids)), dtype=dtype)})
        times = []
        for _w, ids, _wid in rows[:n_lat]:
            t0 = time.perf_counter()
            sess.run(["logits"], {
                "input_ids": np.asarray([ids], dtype=dtype),
                "attention_mask": np.ones((1, len(ids)), dtype=dtype)})
            times.append((time.perf_counter() - t0) * 1000.0)
        fwd_ms[name] = round(float(np.median(times)), 2) if times else None
    return outs, load_secs, fwd_ms, str(dtype)


def strip_identity_nodes(model):
    """Redirect consumers of Identity(float initializer) to the initializer
    and drop the Identity node.

    The torch export wraps some shared DeBERTa weight initializers in
    Identity nodes (the 24 query_proj_1 / key_proj_1 MatMuls of the
    disentangled attention in deberta-en-real-mix). Left in place, the QDQ
    quantizer sees a runtime tensor rather than an initializer for MatMul
    input B and activation-quantizes the weight per-tensor instead of
    quantizing it per-channel as a weight. Stripping is semantically exact.
    Returns the number of Identity nodes removed."""
    g = model.graph
    inits = {i.name for i in g.initializer}
    rewrites = {}
    for n in g.node:
        if (n.op_type == "Identity" and n.input and n.output
                and n.input[0] in inits):
            rewrites[n.output[0]] = n.input[0]
    if not rewrites:
        return 0

    def resolve(name):
        seen = set()
        while name in rewrites and name not in seen:
            seen.add(name)
            name = rewrites[name]
        return name

    keep = []
    removed = 0
    for n in g.node:
        if (n.op_type == "Identity" and n.output
                and n.output[0] in rewrites):
            removed += 1
            continue
        for i, inp in enumerate(n.input):
            if inp in rewrites:
                n.input[i] = resolve(inp)
        keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    return removed


def _sym_int8_quant(arr, axis, mse_scale=False, n_steps=11):
    """Symmetric int8 quantization along per-channel `axis` (0 = per output
    column of a [K, N] MatMul weight; 1 = per row of a [V, H] embedding).
    With mse_scale the clipping factor is searched in [0.85, 1.0] x amax/127
    for minimum squared reconstruction error."""
    amax = np.abs(arr).max(axis=axis, keepdims=True)
    amax = np.where(amax > 0, amax, 1.0).astype(np.float32)
    if not mse_scale:
        scale = amax / 127.0
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return q, scale.reshape(-1)
    best_err = None
    best_scale = None
    best_q = None
    for k in np.linspace(1.0, 0.85, n_steps):
        scale = amax * (k / 127.0)
        q = np.clip(np.round(arr / scale), -127, 127)
        err = ((arr - q * scale) ** 2).sum(axis=axis, keepdims=True)
        if best_err is None:
            best_err, best_scale, best_q = err, scale, q
        else:
            mask = err < best_err
            best_err = np.where(mask, err, best_err)
            best_scale = np.where(mask, scale, best_scale)
            best_q = np.where(mask, q, best_q)
    return best_q.astype(np.int8), best_scale.astype(np.float32).reshape(-1)


def build_weight_only_int8(src_path, out_path, quantize_embedding=True,
                           mse_scale=False, gptq_weights=None):
    """W8A32: symmetric per-output-channel int8 MatMul weights
    (DequantizeLinear axis=1 -> MatMul) + per-row int8 word-embedding table
    (Gather int8 -> Cast -> Mul with the gathered row scales). Activations
    stay fp32; no calibration data is involved (gptq_weights may supply
    pre-compensated int8 weights from collect_matmul_hessians +
    gptq_quantize_weights). Each MatMul gets its own DequantizeLinear (a
    shared weight is dequantized by one DQ per consumer over the same int8
    initializer) so ORT can fuse every MatMul into MatMulNBits. Returns
    counts."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    used = set(inits)
    used.update(i.name for i in graph.input)
    used.update(o.name for o in graph.output)
    for n in graph.node:
        used.update(n.input)
        used.update(n.output)
        if n.name:
            used.add(n.name)

    def uniq(base):
        name, k = base, 1
        while name in used:
            k += 1
            name = f"{base}_{k}"
        used.add(name)
        return name

    new_inits = []
    removed = set()
    new_nodes = []
    weight_cache = {}
    emb_cache = {}
    mm_count = emb_count = 0
    dq_made = set()
    axes2 = None

    for node in list(graph.node):
        if node.op_type == "MatMul" and node.input[1] in inits:
            init = inits[node.input[1]]
            arr = numpy_helper.to_array(init)
            if arr.ndim != 2 or arr.dtype != np.float32:
                new_nodes.append(node)
                continue
            if init.name not in weight_cache:
                if gptq_weights and init.name in gptq_weights:
                    q, scale = gptq_weights[init.name]
                else:
                    q, scale = _sym_int8_quant(arr, axis=0,
                                               mse_scale=mse_scale)
                qname = uniq(init.name + "_q8")
                sname = uniq(init.name + "_s")
                zname = uniq(init.name + "_zp")
                new_inits.append(numpy_helper.from_array(q, qname))
                new_inits.append(numpy_helper.from_array(
                    scale.astype(np.float32), sname))
                new_inits.append(numpy_helper.from_array(
                    np.zeros(scale.shape, dtype=np.int8), zname))
                weight_cache[init.name] = (qname, sname, zname)
                removed.add(init.name)
                mm_count += 1
            qname, sname, zname = weight_cache[init.name]
            if init.name not in dq_made:
                dq_out = init.name
                dq_made.add(init.name)
            else:
                dq_out = uniq(init.name + "_dq")
                node.input[1] = dq_out
            new_nodes.append(helper.make_node(
                "DequantizeLinear", [qname, sname, zname], [dq_out],
                name=uniq(node.name + "_w_dq"), axis=1))
            new_nodes.append(node)
        elif node.op_type == "Gather" and node.input[0] in inits:
            init = inits[node.input[0]]
            arr = numpy_helper.to_array(init)
            if (not quantize_embedding or arr.ndim != 2
                    or arr.dtype != np.float32):
                new_nodes.append(node)
                continue
            if init.name not in emb_cache:
                q, scale = _sym_int8_quant(arr, axis=1, mse_scale=mse_scale)
                qname = uniq(init.name + "_q8")
                sname = uniq(init.name + "_s")
                new_inits.append(numpy_helper.from_array(q, qname))
                new_inits.append(numpy_helper.from_array(scale, sname))
                emb_cache[init.name] = (qname, sname)
                removed.add(init.name)
                emb_count += 1
            qname, sname = emb_cache[init.name]
            if axes2 is None:
                axes2 = uniq("qw_only_axes2")
                new_inits.append(numpy_helper.from_array(
                    np.asarray([2], dtype=np.int64), axes2))
            out = node.output[0]
            gq = uniq(out + "_q_gather")
            gcast = uniq(out + "_q_cast")
            gs = uniq(out + "_s_gather")
            gsu = uniq(out + "_s_unsqueeze")
            new_nodes.extend([
                helper.make_node("Gather", [qname, node.input[1]], [gq],
                                 name=uniq(node.name + "_q_gather")),
                helper.make_node("Cast", [gq], [gcast],
                                 to=TensorProto.FLOAT,
                                 name=uniq(node.name + "_q_cast")),
                helper.make_node("Gather", [sname, node.input[1]], [gs],
                                 name=uniq(node.name + "_s_gather")),
                helper.make_node("Unsqueeze", [gs, axes2], [gsu],
                                 name=uniq(node.name + "_s_unsqueeze")),
                helper.make_node("Mul", [gcast, gsu], [out],
                                 name=uniq(node.name + "_q_mul")),
            ])
        else:
            new_nodes.append(node)

    if not removed:
        raise RuntimeError("weight_only_int8: no float weights matched")
    kept_inits = [i for i in graph.initializer if i.name not in removed]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits + new_inits)
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.save(model, str(out_path))
    return {"matmul_weights_quantized": mm_count,
            "embedding_tables_quantized": emb_count,
            "bytes": os.path.getsize(out_path)}


def collect_matmul_stats(src_path, calib_rows, scratch, compute_hessian=True):
    """Collect per-MatMul-input statistics over the calibration slice through
    the fp32 graph (intermediate MatMul inputs are exposed as extra graph
    outputs on a scratch copy):
      - dim_amax[t]: per-input-dimension max |x| over the calibration data
        (finds the massive-activation dimensions of DeBERTa-v3);
      - hessians[w]: X^T X for each MatMul weight initializer (summed over
        its consumers; the OBS objective);
      - weight_consumers: {weight initializer: [(matmul node name, input
        tensor name), ...]}.
    """
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(src_path))
    g = model.graph
    inits = {i.name for i in g.initializer}
    targets = []
    target_set = set()
    weight_consumers = {}
    for n in g.node:
        if n.op_type != "MatMul" or n.input[1] not in inits:
            continue
        t = n.input[0]
        if t not in target_set:
            target_set.add(t)
            targets.append(t)
        weight_consumers.setdefault(n.input[1], [])
        entry = (n.name, t)
        if entry not in weight_consumers[n.input[1]]:
            weight_consumers[n.input[1]].append(entry)
    existing = {o.name for o in g.output}
    for t in targets:
        if t not in existing:
            g.output.append(onnx.helper.make_tensor_value_info(
                t, onnx.TensorProto.FLOAT, None))
    aug_path = scratch / "matmul_stats_aug.onnx"
    onnx.save(model, str(aug_path))
    del model
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(aug_path), sess_options=opts,
                                providers=["CPUExecutionProvider"])
    dtype = model_input_dtype(sess)
    collected = {t: [] for t in targets}
    dim_amax = {t: None for t in targets}
    for _words, ids, _wid in calib_rows:
        feed = {"input_ids": np.asarray([ids], dtype=dtype),
                "attention_mask": np.ones((1, len(ids)), dtype=dtype)}
        outs = sess.run(targets, feed)
        for t, arr in zip(targets, outs):
            x = arr.reshape(-1, arr.shape[-1]).astype(np.float32)
            cur = np.abs(x).max(axis=0)
            dim_amax[t] = (cur if dim_amax[t] is None
                           else np.maximum(dim_amax[t], cur))
            if compute_hessian:
                collected[t].append(x)
    hessians = {}
    if compute_hessian:
        hraw = {}
        tcount = {}
        for t in targets:
            x = np.concatenate(collected[t], axis=0).astype(np.float64)
            hraw[t] = x.T @ x
            tcount[t] = x.shape[0]
            collected[t] = None
        for w, uses in weight_consumers.items():
            ts = [t for _, t in uses]
            hessians[w] = (sum(hraw[t] for t in ts)
                           / max(1, sum(tcount[t] for t in ts)))
    return {
        "hessians": hessians,
        "weight_consumers": weight_consumers,
        "dim_amax": {t: v for t, v in dim_amax.items() if v is not None},
    }


def build_weight_only_outlier_int8(src_path, out_path, weight_consumers,
                                   dim_amax, dim_threshold_mult=4.0,
                                   max_outlier_dims=128,
                                   quantize_embedding=True):
    """Weight-only int8 with protected outlier weight rows.

    Every MatMul weight is quantized per output channel to int8 — except the
    input rows that consume massive activation dimensions (detected from the
    calibration dim_amax distribution: per-dim max |x| > mult * median). Those
    rows stay fp16 and are applied as a small correction MatMul over the
    gathered activation columns:

      out = x @ DQ(W_main_int8) + Gather(x, outlier_dims) @ W_outlier_fp16

    The massive activation dims are where the weight-rounding error is
    amplified by orders of magnitude (97% of the weight-only output error in
    the synthetic test); protecting a few rows costs only a few MB.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    used = set(inits)
    used.update(i.name for i in graph.input)
    used.update(o.name for o in graph.output)
    for n in graph.node:
        used.update(n.input)
        used.update(n.output)
        if n.name:
            used.add(n.name)

    def uniq(base):
        name, k = base, 1
        while name in used:
            k += 1
            name = f"{base}_{k}"
        used.add(name)
        return name

    new_inits = []
    removed = set()
    new_nodes = []
    weight_cache = {}
    emb_cache = {}
    axes2 = None
    stats = {"weights": 0, "embeddings": 0, "weights_with_outliers": 0,
             "protected_rows_total": 0, "protected_rows": {}}

    for node in list(graph.node):
        if node.op_type == "MatMul" and node.input[1] in inits:
            init = inits[node.input[1]]
            arr = numpy_helper.to_array(init)
            if arr.ndim != 2 or arr.dtype != np.float32:
                new_nodes.append(node)
                continue
            if init.name not in weight_cache:
                scores = None
                for _nm, t in weight_consumers.get(init.name, []):
                    s = dim_amax.get(t)
                    if s is not None and s.shape[0] == arr.shape[0]:
                        scores = s if scores is None else np.maximum(scores, s)
                P = np.array([], dtype=np.int64)
                if scores is not None and scores.size:
                    med = float(np.median(scores))
                    cand = np.where(scores > dim_threshold_mult
                                    * max(med, 1e-6))[0]
                    if cand.size > max_outlier_dims:
                        cand = np.sort(
                            cand[np.argsort(-scores[cand])[:max_outlier_dims]])
                    P = cand.astype(np.int64)
                W = arr.astype(np.float32)
                W_main = W.copy()
                if P.size:
                    W_main[P, :] = 0.0
                q, scale = _sym_int8_quant(W_main, axis=0)
                qname = uniq(init.name + "_q8")
                sname = uniq(init.name + "_s")
                zname = uniq(init.name + "_zp")
                new_inits.append(numpy_helper.from_array(q, qname))
                new_inits.append(numpy_helper.from_array(
                    scale.astype(np.float32), sname))
                new_inits.append(numpy_helper.from_array(
                    np.zeros(scale.shape, dtype=np.int8), zname))
                entry = {"dq": (qname, sname, zname), "outlier": None}
                if P.size:
                    oname = uniq(init.name + "_outlier_fp16")
                    pname = uniq(init.name + "_outlier_idx")
                    w32 = uniq(init.name + "_outlier_f32")
                    new_inits.append(numpy_helper.from_array(
                        W[P, :].astype(np.float16), oname))
                    new_inits.append(numpy_helper.from_array(P, pname))
                    entry["outlier"] = {"w16": oname, "idx": pname,
                                        "w32": w32, "cast_done": False,
                                        "dims": int(P.size)}
                    stats["weights_with_outliers"] += 1
                    stats["protected_rows_total"] += int(P.size)
                    stats["protected_rows"][init.name] = int(P.size)
                weight_cache[init.name] = entry
                removed.add(init.name)
                stats["weights"] += 1
            entry = weight_cache[init.name]
            qname, sname, zname = entry["dq"]
            wmain = uniq(node.name + "_wmain")
            new_nodes.append(helper.make_node(
                "DequantizeLinear", [qname, sname, zname], [wmain],
                name=uniq(node.name + "_w_dq"), axis=1))
            xname = node.input[0]
            if entry["outlier"] is None:
                node.input[1] = wmain
                new_nodes.append(node)
            else:
                out = entry["outlier"]
                if not out["cast_done"]:
                    new_nodes.append(helper.make_node(
                        "Cast", [out["w16"]], [out["w32"]],
                        to=TensorProto.FLOAT,
                        name=uniq(init.name + "_outlier_cast")))
                    out["cast_done"] = True
                xout = uniq(node.name + "_xout")
                mm_main = uniq(node.name + "_mm_main")
                mm_out = uniq(node.name + "_mm_out")
                new_nodes.extend([
                    helper.make_node("Gather", [xname, out["idx"]], [xout],
                                     name=uniq(node.name + "_x_outlier"),
                                     axis=-1),
                    helper.make_node("MatMul", [xname, wmain], [mm_main],
                                     name=uniq(node.name + "_mm_main")),
                    helper.make_node("MatMul", [xout, out["w32"]], [mm_out],
                                     name=uniq(node.name + "_mm_outlier")),
                    helper.make_node("Add", [mm_main, mm_out],
                                     [node.output[0]],
                                     name=uniq(node.name + "_outlier_add")),
                ])
        elif node.op_type == "Gather" and node.input[0] in inits:
            init = inits[node.input[0]]
            arr = numpy_helper.to_array(init)
            if (not quantize_embedding or arr.ndim != 2
                    or arr.dtype != np.float32):
                new_nodes.append(node)
                continue
            if init.name not in emb_cache:
                q, scale = _sym_int8_quant(arr, axis=1)
                qname = uniq(init.name + "_q8")
                sname = uniq(init.name + "_s")
                new_inits.append(numpy_helper.from_array(q, qname))
                new_inits.append(numpy_helper.from_array(scale, sname))
                emb_cache[init.name] = (qname, sname)
                removed.add(init.name)
                stats["embeddings"] += 1
            qname, sname = emb_cache[init.name]
            if axes2 is None:
                axes2 = uniq("qw_only_axes2")
                new_inits.append(numpy_helper.from_array(
                    np.asarray([2], dtype=np.int64), axes2))
            out = node.output[0]
            gq = uniq(out + "_q_gather")
            gcast = uniq(out + "_q_cast")
            gs = uniq(out + "_s_gather")
            gsu = uniq(out + "_s_unsqueeze")
            new_nodes.extend([
                helper.make_node("Gather", [qname, node.input[1]], [gq],
                                 name=uniq(node.name + "_q_gather")),
                helper.make_node("Cast", [gq], [gcast],
                                 to=TensorProto.FLOAT,
                                 name=uniq(node.name + "_q_cast")),
                helper.make_node("Gather", [sname, node.input[1]], [gs],
                                 name=uniq(node.name + "_s_gather")),
                helper.make_node("Unsqueeze", [gs, axes2], [gsu],
                                 name=uniq(node.name + "_s_unsqueeze")),
                helper.make_node("Mul", [gcast, gsu], [out],
                                 name=uniq(node.name + "_q_mul")),
            ])
        else:
            new_nodes.append(node)

    if not removed:
        raise RuntimeError("weight_only_outlier_int8: no float weights matched")
    kept_inits = [i for i in graph.initializer if i.name not in removed]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits + new_inits)
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.save(model, str(out_path))
    stats["bytes"] = os.path.getsize(out_path)
    return stats


def gptq_quantize_weights(src_path, hessians, damp=0.01):
    """GPTQ (OBS error-compensated) per-output-channel symmetric int8
    weight rounding. For each weight W [K, N]: quantize rows i in order,
    and push each rounding error into the not-yet-quantized rows weighted by
    the inverse activation Hessian H^{-1}, minimizing the layer output
    error ||X (W - Q)||^2. Returns {name: (Q int8 [K, N], scale [N])}."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(src_path), load_external_data=False)
    inits = {i.name: i for i in model.graph.initializer}
    out = {}
    for name, H in hessians.items():
        init = inits.get(name)
        if init is None or init.data_type != onnx.TensorProto.FLOAT:
            continue
        W = numpy_helper.to_array(init)
        if W.ndim != 2 or W.dtype != np.float32 or H.shape[0] != W.shape[0]:
            continue
        K, N = W.shape
        d = np.diag(H)
        mean_d = float(np.mean(d[d > 0])) if np.any(d > 0) else 1e-6
        Hd = H.copy()
        Hd[np.arange(K), np.arange(K)] += damp * mean_d
        Hinv = None
        for extra in (0.0, 1e-4, 1e-3, 1e-2):
            try:
                Hs = Hd.copy()
                if extra:
                    Hs[np.arange(K), np.arange(K)] += extra * mean_d
                np.linalg.cholesky(Hs)
                Hinv = np.linalg.inv(Hs)
                break
            except np.linalg.LinAlgError:
                continue
        if Hinv is None:
            raise RuntimeError(f"GPTQ: Hessian not PD for {name}")
        Hinv32 = Hinv.astype(np.float32)
        amax = np.abs(W).max(axis=0)
        scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
        Wt = W.T.astype(np.float32).copy()  # [N, K]
        Q = np.empty((N, K), dtype=np.int8)
        for i in range(K):
            wi = Wt[:, i]
            q = np.clip(np.round(wi / scale), -127, 127)
            Q[:, i] = q.astype(np.int8)
            if i + 1 < K:
                err = (wi - q * scale) / Hinv32[i, i]
                Wt[:, i + 1:] -= err[:, None] * Hinv32[i, i + 1:][None, :]
        out[name] = (Q.T.astype(np.int8), scale)
    return out


def quant_param_diagnostics(path):
    """Largest per-tensor activation ranges in a quantized graph (scalar
    Q/DQ scales only; per-channel weight scales are skipped). Outlier
    tensors crush int8 resolution across the whole tensor — this names
    them."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(path))
    inits = {i.name: i for i in m.graph.initializer}
    rows = []
    for n in m.graph.node:
        if n.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        if len(n.input) < 2:
            continue
        sc = inits.get(n.input[1])
        if sc is None:
            continue
        arr = numpy_helper.to_array(sc)
        if arr.size != 1:
            continue
        qtype = "int8"
        zpval = 0
        zp = inits.get(n.input[2]) if len(n.input) > 2 else None
        if zp is not None:
            zparr = numpy_helper.to_array(zp)
            zpval = int(zparr.reshape(-1)[0])
            if zparr.dtype == np.uint8:
                qtype = "uint8"
        scale = float(arr.reshape(-1)[0])
        rng = scale * (255.0 if qtype == "uint8" else 127.0)
        rows.append({"node": n.name, "op": n.op_type,
                     "tensor": n.input[0], "qtype": qtype,
                     "scale": round(scale, 6),
                     "range": round(rng, 3), "zp": zpval})
    rows.sort(key=lambda r: -r["range"])
    return {"scalar_qdq_nodes": len(rows), "largest_ranges": rows[:25]}


def ort_diagnostics(path, rows, dtype, opt_path, n_profile=5):
    """Optimized-graph op histogram + per-op time (ms per single-sentence
    forward, averaged over n_profile rows) for one ONNX file. Answers two
    questions the parity numbers cannot: did ORT actually fuse the QDQ graph
    into quantized kernels, and where does the forward time go."""
    import onnx
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_profiling = True
    opts.optimized_model_filepath = str(opt_path)
    t0 = time.monotonic()
    sess = ort.InferenceSession(str(path), sess_options=opts,
                                providers=["CPUExecutionProvider"])
    load_s = time.monotonic() - t0
    use_rows = rows[:n_profile]
    for _w, ids, _wid in use_rows:
        sess.run(["logits"], {
            "input_ids": np.asarray([ids], dtype=dtype),
            "attention_mask": np.ones((1, len(ids)), dtype=dtype)})
    prof = sess.end_profiling()
    events = json.load(open(prof, encoding="utf-8"))
    try:
        os.remove(prof)
    except OSError:
        pass
    per_op = {}
    for ev in events:
        if ev.get("cat") != "Node":
            continue
        op = ev.get("args", {}).get("op_name") or ev.get("name", "")
        per_op[op] = per_op.get(op, 0.0) + ev.get("dur", 0) / 1000.0
    n = max(1, len(use_rows))
    model = onnx.load(str(opt_path))
    hist = {}
    for node in model.graph.node:
        hist[node.op_type] = hist.get(node.op_type, 0) + 1
    return {
        "load_seconds": round(load_s, 2),
        "optimized_graph_ops": dict(sorted(hist.items(),
                                           key=lambda kv: -kv[1])),
        "per_op_ms_per_forward": {
            k: round(v / n, 2)
            for k, v in sorted(per_op.items(), key=lambda kv: -kv[1])},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--rung", default="deberta-en-real-mix")
    ap.add_argument("--repo", default="kotoshu/gec-artifacts")
    ap.add_argument("--artifact-dir", default="",
                    help="mounted artifact dir (or omit to download from hub)")
    ap.add_argument("--calib-file", default="")
    ap.add_argument("--valid-file", default="")
    ap.add_argument("--calib-from-corpus", default="",
                    help="sample the deterministic clean slices in-job from "
                         "this base corpus (e.g. the mounted prune corpus)")
    ap.add_argument("--conll-exclude", default="",
                    help="optional CoNLL-14 sources file excluded from slices")
    ap.add_argument("--slice-dir", default="",
                    help="where sampled slices are written (default: "
                         "<out-dir>/slices)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--calib-limit", type=int, default=400)
    ap.add_argument("--valid-limit", type=int, default=100)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--diagnose", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="profile optimized graph / per-op time for the "
                         "reference and each quantized variant")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.calib_from_corpus and (not a.calib_file or not a.valid_file):
        paths = sample_corpus_slices(
            a.calib_from_corpus, a.lang,
            a.slice_dir or str(out_dir / "slices"), a.conll_exclude)
        a.calib_file = a.calib_file or paths[f"calib_{a.lang}.txt"]
        a.valid_file = a.valid_file or paths[f"valid_{a.lang}.txt"]
        print(f"sampled slices from {a.calib_from_corpus}: "
              f"{a.calib_file} / {a.valid_file}", flush=True)
    if not a.calib_file or not a.valid_file:
        sys.exit("--calib-file/--valid-file (or --calib-from-corpus) required")
    art = resolve_artifact_dir(a.artifact_dir, a.repo, a.rung)
    fp32_src = art / "gec-gector.onnx"
    fp16_path = art / "gec-tagger.int8.onnx"
    if not fp16_path.exists():
        fp16_path = art / "gec-tagger.fp16.onnx"
    if not fp32_src.exists():
        sys.exit(f"fp32 source export missing: {fp32_src}")
    if not fp16_path.exists():
        sys.exit(f"shipped fp16 artifact missing under {art}")
    # ORT's load_model_with_shape_infer writes <stem>-inferred.onnx beside
    # the input; artifact mounts are read-only, so quantize from a writable
    # scratch copy (removed when the job container ends).
    import tempfile
    scratch = Path(tempfile.mkdtemp(prefix="quant_static_lane."))
    fp32_path = scratch / fp32_src.name
    shutil.copyfile(fp32_src, fp32_path)
    try:
        _run(a, art, scratch, fp32_path, fp16_path, out_dir)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _run(a, art, scratch, fp32_path, fp16_path, out_dir):
    import onnx
    import onnxruntime as ort

    pieces = art / "pieces.json"
    charsmap = art / "charsmap.json"
    labels_path = art / "labels.json"
    if not pieces.exists():
        sys.exit(f"pieces.json missing under {art} (deberta SpmBpe artifact required)")
    labels = json.load(open(labels_path, encoding="utf-8"))
    keep_id = next(int(i) for i, lab in labels.items() if lab == "$KEEP")

    tok = SpmBpePort(str(pieces), str(charsmap))
    pad_id = tok.piece_id.get("[PAD]", 0)
    calib_words = load_sentences(a.calib_file, a.calib_limit)
    valid_words = load_sentences(a.valid_file, a.valid_limit)
    calib_rows = tokenize_rows(calib_words, tok, a.max_seq)
    valid_rows = tokenize_rows(valid_words, tok, a.max_seq)
    print(f"calibration: {len(calib_rows)} sentences / "
          f"{sum(len(r[1]) for r in calib_rows)} tokens; "
          f"validation: {len(valid_rows)} sentences / "
          f"{sum(len(r[1]) for r in valid_rows)} tokens", flush=True)

    # Prepare the quantization source: strip Identity wrappers over float
    # weight initializers so every MatMul weight is seen as an initializer
    # (per-channel weight quantization) rather than a runtime activation.
    prep_model = onnx.load(str(fp32_path), load_external_data=False)
    removed_ident = strip_identity_nodes(prep_model)
    prepared_path = scratch / "gec-gector.prepared.onnx"
    onnx.save(prep_model, prepared_path)
    del prep_model
    print(f"identity nodes stripped: {removed_ident}", flush=True)

    # Constant-B analysis once on the prepared fp32 graph
    src_model = onnx.load(str(prepared_path), load_external_data=False)
    is_const = collect_constant_tensors(src_model)
    nonconst_mm = [n.name for n in src_model.graph.node
                   if n.op_type == "MatMul" and not is_const(n.input[1])]
    const_mm = [n.name for n in src_model.graph.node
                if n.op_type == "MatMul" and is_const(n.input[1])]
    del src_model
    print(f"matmuls: {len(const_mm)} const-B, {len(nonconst_mm)} non-const-B",
          flush=True)

    # Reference sessions (fp32 export and shipped fp16)
    refs = {"fp32_export": fp32_path, "fp16_shipped": fp16_path}
    ref_outs, ref_load, ref_ms, dtype = evaluate_models(refs, valid_rows,
                                                        labels, keep_id)
    print(f"references: load={ref_load} median_fwd_ms={ref_ms} "
          f"dtype={dtype}", flush=True)

    variant_names = [v.strip() for v in a.variants.split(",") if v.strip()]
    summary = {
        "issue": "kotoshu/kotoshu#461",
        "lang": a.lang,
        "rung": a.rung,
        "artifact_dir": str(art),
        "source_fp32": {
            "file": fp32_path.name,
            "size_bytes": fp32_path.stat().st_size,
            "sha256": sha256_file(fp32_path),
        },
        "fp16_shipped": {
            "file": fp16_path.name,
            "size_bytes": fp16_path.stat().st_size,
            "sha256": sha256_file(fp16_path),
        },
        "calibration": {
            "file": a.calib_file,
            "sha256": sha256_file(a.calib_file),
            "sentences_used": len(calib_rows),
            "tokens": sum(len(r[1]) for r in calib_rows),
            "words": sum(len(r[0]) for r in calib_rows),
            "max_seq": a.max_seq,
        },
        "validation": {
            "file": a.valid_file,
            "sha256": sha256_file(a.valid_file),
            "sentences_used": len(valid_rows),
            "tokens": sum(len(r[1]) for r in valid_rows),
            "words": sum(len(r[0]) for r in valid_rows),
        },
        "versions": {
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
        "input_dtype": dtype,
        "identity_nodes_stripped": removed_ident,
        "matmul_graph": {
            "const_b": len(const_mm),
            "non_const_b": len(nonconst_mm),
        },
        "references": {
            "load_seconds": ref_load,
            "median_forward_ms": ref_ms,
            "fp16_vs_fp32": compare_model(ref_outs["fp32_export"],
                                          ref_outs["fp16_shipped"], keep_id),
        },
        "diagnostics": {},
        "quant_params": {},
        "variants": {},
    }
    fp16_abs = np.abs(np.concatenate(
        [log.ravel() for _, log, _ in ref_outs["fp16_shipped"]]))
    summary["references"]["fp16_logit_scale"] = {
        "mean_abs": round(float(fp16_abs.mean()), 3),
        "p99_abs": round(float(np.percentile(fp16_abs, 99)), 3),
        "max_abs": round(float(fp16_abs.max()), 3),
    }
    if a.diagnose:
        summary["diagnostics"]["fp16_shipped"] = ort_diagnostics(
            fp16_path, valid_rows, np.int64,
            scratch / "opt_fp16.onnx")
        print(f"diagnostics fp16_shipped: "
              f"{summary['diagnostics']['fp16_shipped']['per_op_ms_per_forward']}",
              flush=True)
    report_path = out_dir / "variants.json"

    def save():
        report_path.write_text(json.dumps(summary, indent=2) + "\n",
                              encoding="utf-8")

    save()

    for name in variant_names:
        cfg = dict(VARIANTS[name])
        vdir = out_dir / name
        vdir.mkdir(parents=True, exist_ok=True)
        onnx_path = vdir / "gec-tagger.int8.onnx"
        fmt = cfg.get("quant_format", "QDQ")
        info = {"config": {k: cfg.get(k) for k in
                           ("quant_format", "calibrate", "percentile",
                            "op_types", "exclude_nonconst_matmul",
                            "exclude_matmul_output",
                            "activation_symmetric", "pad_calib",
                            "activation_type", "quantize_embedding",
                            "mse_scale", "gptq", "outlier_rows",
                            "dim_threshold_mult", "max_outlier_dims")},
                "quant_format": fmt,
                "activation_type": ("QUInt8"
                                    if cfg.get("activation_type") == "quint8"
                                    else "QInt8"),
                "weight_type": "QInt8",
                "per_channel": True}
        try:
            t0 = time.monotonic()
            if fmt == "weight_only":
                if cfg.get("outlier_rows"):
                    tq = time.monotonic()
                    mstats = collect_matmul_stats(
                        prepared_path, calib_rows, scratch,
                        compute_hessian=False)
                    info["outlier"] = build_weight_only_outlier_int8(
                        prepared_path, onnx_path,
                        mstats["weight_consumers"], mstats["dim_amax"],
                        dim_threshold_mult=cfg.get("dim_threshold_mult", 4.0),
                        max_outlier_dims=cfg.get("max_outlier_dims", 128),
                        quantize_embedding=cfg.get("quantize_embedding", True))
                    info["stats_seconds"] = round(time.monotonic() - tq, 2)
                    info["quantize_seconds"] = round(time.monotonic() - t0, 2)
                else:
                    gptq_weights = None
                    if cfg.get("gptq"):
                        tq = time.monotonic()
                        mstats = collect_matmul_stats(
                            prepared_path, calib_rows, scratch,
                            compute_hessian=True)
                        gptq_weights = gptq_quantize_weights(
                            prepared_path, mstats["hessians"])
                        info["gptq"] = {
                            "weights": len(gptq_weights),
                            "seconds": round(time.monotonic() - tq, 2),
                        }
                        del mstats
                    info["weight_only"] = build_weight_only_int8(
                        prepared_path, onnx_path,
                        quantize_embedding=cfg.get("quantize_embedding", True),
                        mse_scale=cfg.get("mse_scale", False),
                        gptq_weights=gptq_weights)
                    info["quantize_seconds"] = round(time.monotonic() - t0, 2)
            else:
                nodes_to_exclude = (nonconst_mm
                                    if cfg["exclude_nonconst_matmul"] else None)
                info["quantize_seconds"] = run_quantize_static(
                    prepared_path, onnx_path, calib_rows, cfg, nodes_to_exclude,
                    pad_id=pad_id)
            info["post_cast"] = cast_residual_fp32_to_fp16(onnx_path)
            try:
                onnx.checker.check_model(str(onnx_path))
                info["onnx_checker"] = "ok"
            except Exception as exc:
                info["onnx_checker"] = f"error: {exc}"
            info["size_bytes"] = onnx_path.stat().st_size
            info["size_vs_fp16"] = round(
                summary["fp16_shipped"]["size_bytes"] / info["size_bytes"], 3)
            for fname in METADATA_FILES:
                src = art / fname
                if src.exists():
                    shutil.copy(src, vdir / fname)
            q_out, q_load, q_ms, _ = evaluate_models(
                {name: onnx_path}, valid_rows, labels, keep_id)
            info["load_seconds"] = q_load[name]
            info["median_forward_ms"] = q_ms[name]
            info["parity_vs_fp16"] = compare_model(
                ref_outs["fp16_shipped"], q_out[name], keep_id)
            info["parity_vs_fp32"] = compare_model(
                ref_outs["fp32_export"], q_out[name], keep_id)
            if a.diagnose:
                summary["diagnostics"][name] = ort_diagnostics(
                    onnx_path, valid_rows, np.int64,
                    scratch / f"opt_{name}.onnx")
                if fmt != "weight_only":
                    summary["quant_params"][name] = quant_param_diagnostics(
                        onnx_path)
            print(f"variant {name}: size={info['size_bytes']} "
                  f"({info['size_vs_fp16']}x vs fp16) "
                  f"load={info['load_seconds']}s fwd={info['median_forward_ms']}ms "
                  f"word_agree={info['parity_vs_fp16']['word_argmax_agreement']} "
                  f"edit_rate={info['parity_vs_fp16']['cur_edit_rate']}/"
                  f"{info['parity_vs_fp16']['ref_edit_rate']} "
                  f"edit_recall={info['parity_vs_fp16']['edit_recall_any']} "
                  f"collapse={info['parity_vs_fp16']['keep_collapse_sentences']} "
                  f"logit_mad={info['parity_vs_fp16']['mean_abs_logit_diff']} "
                  f"corr={info['parity_vs_fp16']['logit_corr']} "
                  f"slope={info['parity_vs_fp16']['logit_slope']}",
                  flush=True)
        except Exception as exc:  # keep the remaining variants running
            import traceback
            traceback.print_exc()
            info["error"] = f"{type(exc).__name__}: {exc}"
            print(f"variant {name} FAILED: {info['error']}", flush=True)
        summary["variants"][name] = info
        save()

    print("QUANT_STATIC_JSON_BEGIN")
    print(json.dumps(summary, indent=1))
    print("QUANT_STATIC_JSON_END")


if __name__ == "__main__":
    main()
