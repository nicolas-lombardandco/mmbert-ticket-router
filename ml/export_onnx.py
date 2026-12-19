"""Offline ONNX export and multi-precision quantization (FP32, FP16, INT8 dynamic)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

from mmBert_router.infra.model_arch import build_model_from_head_config

OPSET_VERSION = 17
OUTPUT_NAMES = ["team_logits", "priority_logits", "flag_logits", "lang_logits"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class _OnnxTupleWrapper(nn.Module):
    """Wrap MultiHeadRouterModel dict output into a strict tuple for torch.onnx.export."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.inner(input_ids=input_ids, attention_mask=attention_mask)
        return (out["team"], out["priority"], out["flags"], out["lang"])


def _topological_sort_graph(model_proto: onnx.ModelProto) -> onnx.ModelProto:
    """Topologically sort graph nodes (fixes out-of-order graph_output_cast nodes from ORT FP16)."""
    from collections import deque

    graph = model_proto.graph
    nodes = list(graph.node)
    known: set[str] = {inp.name for inp in graph.input if inp.name}
    known.update(init.name for init in graph.initializer if init.name)

    producer_of: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer_of[out] = idx

    in_degree = [0] * len(nodes)
    dependents: list[list[int]] = [[] for _ in range(len(nodes))]
    for idx, node in enumerate(nodes):
        seen_deps: set[int] = set()
        for inp in node.input:
            if inp and inp not in known and inp in producer_of:
                p_idx = producer_of[inp]
                if p_idx not in seen_deps:
                    seen_deps.add(p_idx)
                    dependents[p_idx].append(idx)
                    in_degree[idx] += 1

    queue = deque(i for i, deg in enumerate(in_degree) if deg == 0)
    sorted_indices: list[int] = []
    while queue:
        cur = queue.popleft()
        sorted_indices.append(cur)
        for nxt in dependents[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(sorted_indices) != len(nodes):
        raise RuntimeError(
            f"Cycle detected while topologically sorting ONNX graph "
            f"({len(sorted_indices)}/{len(nodes)} nodes sorted)."
        )

    reordered = [nodes[i] for i in sorted_indices]
    del graph.node[:]
    graph.node.extend(reordered)
    return model_proto


def _verify_onnx_parity(
    onnx_path: Path,
    pt_model: nn.Module,
    sample_inputs: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    all_diffs: list[float] = []
    pt_model.eval()
    for ids_np, mask_np in sample_inputs:
        onnx_outs = sess.run(OUTPUT_NAMES, {"input_ids": ids_np, "attention_mask": mask_np})
        for arr in onnx_outs:
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite (NaN/Inf) output detected in {onnx_path}!")
        with torch.inference_mode():
            pt_out = pt_model(
                input_ids=torch.from_numpy(ids_np),
                attention_mask=torch.from_numpy(mask_np),
            )
            pt_tuple = (
                pt_out["team"].float().numpy(),
                pt_out["priority"].float().numpy(),
                pt_out["flags"].float().numpy(),
                pt_out["lang"].float().numpy(),
            )
        for o_arr, p_arr in zip(onnx_outs, pt_tuple, strict=True):
            diff = np.abs(o_arr.astype(np.float32) - p_arr.astype(np.float32))
            max_diff = max(max_diff, float(diff.max()))
            all_diffs.append(float(diff.mean()))

    return {
        "max_abs_logit_diff": round(max_diff, 6),
        "mean_abs_logit_diff": round(float(np.mean(all_diffs)), 6),
    }


def export_all_precisions(
    model_dir: Path,
    precisions: list[str],
    *,
    dataset_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    head_cfg = json.loads((model_dir / "head_config.json").read_text(encoding="utf-8"))
    manifest_path = model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    max_len = int(head_cfg.get("max_length", 256))

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
    enc_cfg = AutoConfig.from_pretrained(str(model_dir / "encoder"))
    encoder = AutoModel.from_config(enc_cfg)
    model = build_model_from_head_config(encoder, head_cfg)
    model.load_state_dict(load_file(str(model_dir / "model.safetensors"), device="cpu"), strict=True)
    model.eval()

    sample_texts = [
        "Bonjour, ma facture comporte une erreur.",
        "URGENT outage affecting all production API endpoints right now!",
        "Nous souhaitons exercer notre droit d'accès RGPD article 15.",
        "الموقع متوقف تماماً ولا يمكنني إصدار فاتورة",
        "ok",
    ]
    # Multi-length parity suite covering ModernBERT's 128-token local attention boundary
    sample_inputs: list[tuple[np.ndarray, np.ndarray]] = []
    for txt in sample_texts:
        enc = tokenizer(txt, truncation=True, max_length=max_len, return_tensors="np")
        sample_inputs.append(
            (enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64))
        )
    parity_lengths = [length for length in (16, 128, 256, 512, 1024) if length <= max_len]
    long_seed = "Bonjour, analyse technique et facturation multi-services sur notre compte. " * 60
    for length in parity_lengths:
        enc_l = tokenizer(
            long_seed,
            truncation=True,
            max_length=length,
            padding="max_length",
            return_tensors="np",
        )
        sample_inputs.append(
            (enc_l["input_ids"].astype(np.int64), enc_l["attention_mask"].astype(np.int64))
        )

    artifacts: dict[str, dict[str, Any]] = dict(manifest.get("onnx_artifacts", {}))

    # 1. FP32 base export (trace above ModernBERT's 128-token local window to avoid frozen masks)
    fp32_path = model_dir / "model_fp32.onnx"
    if "fp32" in precisions or not fp32_path.is_file():
        trace_len = min(256, max_len)
        trace_enc = tokenizer(
            long_seed,
            truncation=True,
            max_length=trace_len,
            padding="max_length",
            return_tensors="np",
        )
        dummy_ids = trace_enc["input_ids"].astype(np.int64)
        dummy_mask = trace_enc["attention_mask"].astype(np.int64)
        print(
            f"Exporting FP32 ONNX -> {fp32_path} "
            f"(opset={OPSET_VERSION}, trace_len={trace_len}, max_len={max_len}) ..."
        )
        wrapper = _OnnxTupleWrapper(model)
        torch.onnx.export(
            wrapper,
            (torch.from_numpy(dummy_ids), torch.from_numpy(dummy_mask)),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=OUTPUT_NAMES,
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "team_logits": {0: "batch_size"},
                "priority_logits": {0: "batch_size"},
                "flag_logits": {0: "batch_size"},
                "lang_logits": {0: "batch_size"},
            },
            opset_version=OPSET_VERSION,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx_model = onnx.load(str(fp32_path))
        onnx.checker.check_model(onnx_model)
        parity = _verify_onnx_parity(fp32_path, model, sample_inputs)
        artifacts["fp32"] = {
            "filename": fp32_path.name,
            "size_bytes": fp32_path.stat().st_size,
            "opset": OPSET_VERSION,
            "sha256": _sha256_file(fp32_path),
            **parity,
        }
        print(f"FP32 ready: {artifacts['fp32']}")

    # 2. FP16 conversion (onnxruntime.transformers.float16, disable_shape_infer=True)
    if "fp16" in precisions:
        from onnxruntime.transformers.float16 import convert_float_to_float16

        fp16_path = model_dir / "model_fp16.onnx"
        print(f"Converting FP32 -> FP16 ONNX -> {fp16_path} ...")
        model_fp32 = onnx.load(str(fp32_path))
        model_fp16 = convert_float_to_float16(
            model_fp32,
            keep_io_types=True,
            disable_shape_infer=True,
            op_block_list=[],
            node_block_list=[],
        )
        model_fp16 = _topological_sort_graph(model_fp16)
        onnx.save(model_fp16, str(fp16_path))
        onnx.checker.check_model(onnx.load(str(fp16_path)))
        parity = _verify_onnx_parity(fp16_path, model, sample_inputs)
        artifacts["fp16"] = {
            "filename": fp16_path.name,
            "size_bytes": fp16_path.stat().st_size,
            "opset": OPSET_VERSION,
            "sha256": _sha256_file(fp16_path),
            "keep_io_types": True,
            "disable_shape_infer": True,
            **parity,
        }
        print(f"FP16 ready: {artifacts['fp16']}")

    # 3. INT8 dynamic quantization (excluding final classification heads for calibration safety)
    if "int8_dynamic" in precisions:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = model_dir / "model_int8_dynamic.onnx"
        print(f"Quantizing FP32 -> INT8 dynamic ONNX -> {int8_path} ...")
        graph_nodes = [n.name for n in onnx.load(str(fp32_path)).graph.node]
        excluded_heads = [
            name
            for name in graph_nodes
            if any(h in name for h in ("team_head", "priority_head", "flag_head", "lang_head"))
        ]
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            nodes_to_exclude=excluded_heads,
            per_channel=False,
        )
        onnx.checker.check_model(onnx.load(str(int8_path)))
        parity = _verify_onnx_parity(int8_path, model, sample_inputs)
        artifacts["int8_dynamic"] = {
            "filename": int8_path.name,
            "size_bytes": int8_path.stat().st_size,
            "opset": OPSET_VERSION,
            "sha256": _sha256_file(int8_path),
            "excluded_head_nodes": len(excluded_heads),
            **parity,
        }
        print(f"INT8 dynamic ready: {artifacts['int8_dynamic']}")

    _ = dataset_path
    manifest["onnx_artifacts"] = artifacts
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Export multi-precision ONNX artifacts.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/mmBert-ticket-router-v1"))
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=["fp32", "fp16", "int8_dynamic"],
        choices=["fp32", "fp16", "int8_dynamic"],
    )
    args = parser.parse_args()
    export_all_precisions(args.model_dir, args.precisions, dataset_path=args.dataset)


if __name__ == "__main__":
    main()
