#!/usr/bin/env python3
"""SSM ONNX export feasibility probe (kotoshu/kotoshu#434; S3 backbone, S6 lanes).

Question: can a small state-space causal LM be exported to ONNX and run on
onnxruntime's CPUExecutionProvider, and at what latency?

For each checkpoint the probe records every export route tried (optimum,
torch.onnx tracing, torch.onnx dynamo), the exact failure otherwise, the op
set, the artifact size, torch-vs-ORT logits agreement, and CPU latency at
several sequence lengths. One JSON document to stdout (and --out).

Usage (CPU runner; never the workstation):
  python scripts/ssm_onnx_probe.py --models state-spaces/mamba-130m-hf \
      AntonV/mamba2-130m-hf --out /out/ssm-onnx-probe.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import traceback
from collections import Counter
from pathlib import Path

SEQ_LENS = (16, 64, 256)
ROUNDS = 5


def _err(exc: BaseException) -> str:
    """Last 900 chars of the full traceback — chained causes included."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    text = re.sub(r"\x1b\[[0-9;]*m", "", text).strip()
    return text[-900:]


def load_torch(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id).eval()
    model.config.use_cache = False
    return torch, model


def export_optimum(model_id: str, outdir: Path) -> list[Path]:
    from optimum.exporters.onnx import main_export

    main_export(model_id, str(outdir), task="text-generation", trust_remote_code=True)
    files = sorted(p for p in outdir.glob("*.onnx") if "quant" not in p.name)
    if not files:
        raise RuntimeError("optimum produced no .onnx")
    return files


def export_torch_trace(torch, model, ids, outdir: Path, opset: int,
                       dynamic: bool = True) -> list[Path]:
    path = outdir / "model.onnx"
    kw = {"dynamic_axes": {"input_ids": {1: "seq"}, "logits": {1: "seq"}}} if dynamic else {}
    torch.onnx.export(
        model, (torch.tensor(ids),), str(path),
        input_names=["input_ids"], output_names=["logits"],
        opset_version=opset, **kw,
    )
    return [path]


def export_torch_dynamo(torch, model, ids, outdir: Path) -> list[Path]:
    path = outdir / "model.onnx"
    dim = torch.export.Dim("seq")
    torch.onnx.export(
        model, (torch.tensor(ids),), str(path),
        input_names=["input_ids"], output_names=["logits"],
        dynamo=True, dynamic_shapes={"input_ids": {1: dim}},
    )
    return [path]


def opset_summary(path: Path) -> dict:
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    ops = Counter(n.op_type for n in m.graph.node)
    return {
        "opset_import": {d.domain or "ai.onnx": d.version for d in m.opset_import},
        "n_nodes": len(m.graph.node),
        "ops": dict(ops.most_common(25)),
    }


def run_ort(path: Path, vocab_size: int, ref) -> dict:
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "4"))
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    res = {
        "inputs": [(i.name, i.shape, i.type) for i in sess.get_inputs()],
        "outputs": [(o.name, o.shape, o.type) for o in sess.get_outputs()],
        "latency_ms": {},
    }
    import numpy as np
    for length in SEQ_LENS:
        ids = np.random.default_rng(0).integers(0, vocab_size, size=(1, length)).astype(np.int64)
        try:
            out = sess.run(None, {"input_ids": ids})[0]
        except Exception as exc:  # noqa: BLE001 - the failure IS the finding
            res["latency_ms"][str(length)] = {"error": _err(exc)}
            continue
        if length == SEQ_LENS[0] and ref is not None:
            res["max_abs_diff_vs_torch"] = float(np.abs(out - ref).max())
        times = []
        for _ in range(ROUNDS):
            t0 = time.perf_counter()
            sess.run(None, {"input_ids": ids})
            times.append((time.perf_counter() - t0) * 1000)
        res["latency_ms"][str(length)] = round(statistics.median(times), 1)
    return res


def probe_mamba(model_id: str, workdir: Path) -> dict:
    rec = {"model": model_id, "routes": {}}
    import numpy as np

    torch, model = load_torch(model_id)
    vocab = int(getattr(model.config, "vocab_size", 50277))
    rec["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    rec["vocab_size"] = vocab
    # the SAME seeded draw run_ort feeds the session at length 16 — the
    # torch-vs-ORT diff is only meaningful on identical inputs
    ids = np.random.default_rng(0).integers(0, vocab, size=(1, SEQ_LENS[0]))
    with torch.no_grad():
        ref = model(input_ids=torch.tensor(ids)).logits.numpy()

    routes = {
        "optimum": lambda p: export_optimum(model_id, p),
        "torch_dynamo": lambda p: export_torch_dynamo(torch, model, ids, p),
        "torch_trace_dynamic": lambda p: export_torch_trace(torch, model, ids, p, 17, dynamic=True),
        "torch_trace_static": lambda p: export_torch_trace(torch, model, ids, p, 17, dynamic=False),
    }
    for name, fn in routes.items():
        entry = {}
        try:
            target = workdir / name
            target.mkdir(parents=True, exist_ok=True)
            files = fn(target)
            path = sorted(files, key=lambda p: p.stat().st_size)[-1]
            entry["file"] = path.name
            entry["size_mb"] = round(path.stat().st_size / 1e6, 1)
            entry["graph"] = opset_summary(path)
            entry["ort"] = run_ort(path, vocab, ref)
            entry["ok"] = True
        except Exception as exc:  # noqa: BLE001 - the failure IS the finding
            entry["ok"] = False
            entry["error"] = _err(exc)
        rec["routes"][name] = entry
        if entry.get("ok") and all(not isinstance(v, dict) for v in entry["ort"]["latency_ms"].values()):
            break  # first fully-working route is enough
    return rec


def probe_rwkv(model_id: str, workdir: Path) -> dict:
    """Best effort: the rwkv pip package carries the RWKV-7 'g1' CUDA kernel;
    record whether any CPU/ONNX path exists at all."""
    rec = {"model": model_id, "routes": {}}
    try:
        from huggingface_hub import hf_hub_download, list_repo_files

        files = [f for f in list_repo_files(model_id) if f.endswith(".pth")]
        small = sorted(f for f in files if "0.1b" in f)
        name = small[0] if small else files[0]
        rec["weights_file"] = name
        weights = hf_hub_download(model_id, name)
        rec["weights"] = weights
    except Exception as exc:  # noqa: BLE001
        rec["weights_error"] = _err(exc)
    try:
        import rwkv.model  # noqa: F401

        rec["rwkv_import"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["rwkv_import"] = _err(exc)
    try:
        from rwkv.onnx import export_onnx  # type: ignore

        rec["routes"]["rwkv_onnx"] = {"export_fn": str(export_onnx)}
    except Exception as exc:  # noqa: BLE001
        rec["routes"]["rwkv_onnx"] = {"ok": False, "error": _err(exc)}
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*", default=["state-spaces/mamba-130m-hf"])
    ap.add_argument("--rwkv", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    workdir = Path(args.workdir or os.environ.get("SSM_PROBE_DIR", "/tmp/ssm-probe"))
    workdir.mkdir(parents=True, exist_ok=True)
    doc = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "cpu_threads": os.cpu_count(), "models": []}
    try:
        import onnxruntime as ort

        doc["onnxruntime"] = ort.__version__
    except Exception as exc:  # noqa: BLE001
        doc["onnxruntime"] = _err(exc)
    try:
        import torch
        import transformers

        doc["torch"], doc["transformers"] = torch.__version__, transformers.__version__
    except Exception as exc:  # noqa: BLE001
        doc["torch"] = _err(exc)
    for mod in ("optimum", "optimum_onnx", "onnx", "onnxscript"):
        try:
            mod_obj = __import__(mod)
            doc[mod] = getattr(mod_obj, "__version__", "?")
        except Exception as exc:  # noqa: BLE001
            doc[mod] = _err(exc)

    for model_id in args.models:
        try:
            doc["models"].append(probe_mamba(model_id, workdir / model_id.replace("/", "__")))
        except Exception as exc:  # noqa: BLE001
            doc["models"].append({"model": model_id, "fatal": _err(exc)})
    for model_id in args.rwkv:
        doc["models"].append(probe_rwkv(model_id, workdir / model_id.replace("/", "__")))

    text = json.dumps(doc, indent=1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print("PROBE_JSON_BEGIN")
    print(text)
    print("PROBE_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
