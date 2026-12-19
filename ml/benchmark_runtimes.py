"""Isolated subprocess benchmark comparing PyTorch FP32 vs ONNX FP32/FP16/INT8."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

from ml.questions import LANGUAGE_OPTIONS, PRIORITY_OPTIONS, TEAM_OPTIONS

TEAM_TO_IDX = {t: i for i, t in enumerate(TEAM_OPTIONS)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITY_OPTIONS)}
LANG_TO_IDX = {lang: i for i, lang in enumerate(LANGUAGE_OPTIONS)}


def _read_proc_mem_mb() -> tuple[float, float]:
    """Read (VmRSS_MB, VmHWM_MB) from /proc/self/status on Linux."""
    rss_kb = 0.0
    hwm_kb = 0.0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
    except OSError:
        pass
    return round(rss_kb / 1024.0, 1), round(hwm_kb / 1024.0, 1)


def _worker_main(runtime: str, model_dir: Path, dataset_path: Path, output_json: Path, max_samples: int) -> None:
    """Single isolated runtime worker (runs in its own subprocess for honest RAM/CPU metrics)."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    head_cfg = json.loads((model_dir / "head_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    max_len = int(head_cfg.get("max_length", 256))

    # Load test split
    test_rows: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("split", "")).lower() == "test":
            test_rows.append(row)
    if max_samples > 0:
        test_rows = test_rows[:max_samples]

    t_load_start = time.perf_counter()
    if runtime == "pytorch_fp32":
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        from mmBert_router.infra.model_arch import build_model_from_head_config

        torch.set_num_threads(2)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
        enc_cfg = AutoConfig.from_pretrained(str(model_dir / "encoder"))
        encoder = AutoModel.from_config(enc_cfg)
        model = build_model_from_head_config(encoder, head_cfg)
        model.load_state_dict(load_file(str(model_dir / "model.safetensors"), device="cpu"), strict=True)
        model.eval()
        disk_mb = round((model_dir / "model.safetensors").stat().st_size / (1024 * 1024), 1)

        def infer(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            enc = tok(text, truncation=True, max_length=max_len, return_tensors="pt")
            with torch.inference_mode():
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                return (
                    out["team"][0].float().numpy(),
                    out["priority"][0].float().numpy(),
                    out["flags"][0].float().numpy(),
                    out["lang"][0].float().numpy(),
                )

    else:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        precision = runtime.replace("onnx_", "")
        meta = manifest["onnx_artifacts"][precision]
        onnx_path = model_dir / str(meta["filename"])
        disk_mb = round(onnx_path.stat().st_size / (1024 * 1024), 1)

        tok = Tokenizer.from_file(str(model_dir / "tokenizer" / "tokenizer.json"))
        tok.enable_truncation(max_length=max_len)
        tok.no_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        def infer(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            enc = tok.encode(text)
            outs = sess.run(
                ["team_logits", "priority_logits", "flag_logits", "lang_logits"],
                {
                    "input_ids": np.array([enc.ids], dtype=np.int64),
                    "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
                },
            )
            return outs[0][0].astype(np.float32), outs[1][0].astype(np.float32), outs[2][0].astype(np.float32), outs[3][0].astype(np.float32)

    # Warmup (5 passes)
    for _ in range(5):
        infer("Bonjour, requête de préchauffage système.")
    cold_start_s = round(time.perf_counter() - t_load_start, 2)
    rss_idle_mb, _ = _read_proc_mem_mb()

    # Timed inference across test split
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    timings_ms: list[float] = []
    team_logits_all: list[list[float]] = []
    prio_logits_all: list[list[float]] = []
    flag_logits_all: list[list[float]] = []
    lang_logits_all: list[list[float]] = []

    for row in test_rows:
        t0 = time.perf_counter()
        tl, pl, fl, ll = infer(row["text"])
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        team_logits_all.append(tl.tolist())
        prio_logits_all.append(pl.tolist())
        flag_logits_all.append(fl.tolist())
        lang_logits_all.append(ll.tolist())

    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    cpu_used_s = (cpu_after.ru_utime - cpu_before.ru_utime) + (cpu_after.ru_stime - cpu_before.ru_stime)
    rss_after_mb, hwm_mb = _read_proc_mem_mb()

    # Idle CPU check (3s confirming allow_spinning=0)
    idle_before = resource.getrusage(resource.RUSAGE_SELF)
    time.sleep(3.0)
    idle_after = resource.getrusage(resource.RUSAGE_SELF)
    idle_cpu_pct = round(
        100.0 * ((idle_after.ru_utime - idle_before.ru_utime) + (idle_after.ru_stime - idle_before.ru_stime)) / 3.0,
        2,
    )

    tl_arr = np.array(team_logits_all)
    pl_arr = np.array(prio_logits_all)
    fl_arr = np.array(flag_logits_all)
    ll_arr = np.array(lang_logits_all)
    t_arr = np.array(timings_ms)

    team_true = [TEAM_TO_IDX[r["decisions"]["team"]] for r in test_rows]
    prio_true = [PRIO_TO_IDX[r["decisions"]["priority"]] for r in test_rows]
    lang_true = [LANG_TO_IDX[r["decisions"]["language"]] for r in test_rows]
    flag_true = np.array([[1 if r["decisions"][f] else 0 for f in ("churn_risk", "legal_escalation", "hostility_abuse")] for r in test_rows])

    team_pred = tl_arr.argmax(axis=1).tolist()
    prio_pred = pl_arr.argmax(axis=1).tolist()
    lang_pred = ll_arr.argmax(axis=1).tolist()
    flag_pred = (fl_arr >= 0.0).astype(int)

    team_acc = float(accuracy_score(team_true, team_pred))
    team_f1 = float(f1_score(team_true, team_pred, average="macro", zero_division=0))
    prio_acc = float(accuracy_score(prio_true, prio_pred))
    p1_rec = float(recall_score([1 if y == 0 else 0 for y in prio_true], [1 if y == 0 else 0 for y in prio_pred], zero_division=0))
    churn_f1 = float(f1_score(flag_true[:, 0], flag_pred[:, 0], zero_division=0))
    legal_rec = float(recall_score(flag_true[:, 1], flag_pred[:, 1], zero_division=0))
    host_f1 = float(f1_score(flag_true[:, 2], flag_pred[:, 2], zero_division=0))
    lang_acc = float(accuracy_score(lang_true, lang_pred))
    overall_acc = float(np.mean([team_acc, prio_acc, accuracy_score(flag_true[:, 0], flag_pred[:, 0]), accuracy_score(flag_true[:, 1], flag_pred[:, 1]), accuracy_score(flag_true[:, 2], flag_pred[:, 2]), lang_acc]))

    payload = {
        "runtime": runtime,
        "status": "OK",
        "samples": len(test_rows),
        "disk_mb": disk_mb,
        "cold_start_s": cold_start_s,
        "latency_p50_ms": round(float(np.percentile(t_arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(t_arr, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(t_arr, 99)), 2),
        "latency_mean_ms": round(float(np.mean(t_arr)), 2),
        "cpu_ms_per_req": round(cpu_used_s * 1000.0 / max(1, len(test_rows)), 2),
        "idle_cpu_pct": idle_cpu_pct,
        "rss_idle_mb": rss_idle_mb,
        "rss_after_mb": rss_after_mb,
        "rss_peak_hwm_mb": hwm_mb,
        "overall_accuracy": round(overall_acc, 4),
        "team_f1_macro": round(team_f1, 4),
        "p1_recall": round(p1_rec, 4),
        "legal_escalation_recall": round(legal_rec, 4),
        "churn_risk_f1": round(churn_f1, 4),
        "hostility_abuse_f1": round(host_f1, 4),
        "language_accuracy": round(lang_acc, 4),
        "_raw_team": team_logits_all,
        "_raw_prio": prio_logits_all,
        "_raw_flag": flag_logits_all,
        "_raw_lang": lang_logits_all,
    }
    output_json.write_text(json.dumps(payload), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated multi-precision CPU runtime benchmark.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/mmBert-ticket-router-v1"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_clean.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/runtime_benchmarks.json"))
    parser.add_argument(
        "--runtimes",
        nargs="+",
        default=["pytorch_fp32", "onnx_fp32", "onnx_int8_dynamic"],
    )
    parser.add_argument("--max-samples", type=int, default=0)
    # Internal worker mode
    parser.add_argument("--_worker", type=str, default=None)
    parser.add_argument("--_worker-out", type=Path, default=None)
    args = parser.parse_args()

    if args._worker is not None and args._worker_out is not None:
        _worker_main(args._worker, args.model_dir, args.dataset, args._worker_out, args.max_samples)
        return

    tmp_dir = Path("/tmp/runtime_bench")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_results: list[dict[str, Any]] = []

    worker_env = dict(os.environ)
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    existing_pp = worker_env.get("PYTHONPATH", "")
    worker_env["PYTHONPATH"] = f"{src_path}:{existing_pp}" if existing_pp else src_path

    for rt in args.runtimes:
        out_file = tmp_dir / f"{rt}.json"
        if out_file.exists():
            out_file.unlink()
        print(f"=== Benchmarking {rt} in isolated subprocess ===")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.benchmark_runtimes",
                "--model-dir",
                str(args.model_dir),
                "--dataset",
                str(args.dataset),
                "--max-samples",
                str(args.max_samples),
                "--_worker",
                rt,
                "--_worker-out",
                str(out_file),
            ],
            env=worker_env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not out_file.is_file():
            print(f"FAILED {rt}: {proc.stderr[-300:]}")
            raw_results.append({"runtime": rt, "status": "FAILED", "error": proc.stderr[-300:]})
            continue
        raw_results.append(json.loads(out_file.read_text(encoding="utf-8")))

    # Reference: prefer pytorch_fp32, fallback to onnx_fp32 (never fail-open!)
    ref = next(
        (r for r in raw_results if r["runtime"] == "pytorch_fp32" and r["status"] == "OK"),
        None,
    )
    if ref is None:
        ref = next(
            (r for r in raw_results if r["runtime"] == "onnx_fp32" and r["status"] == "OK"),
            None,
        )
    if ref is None:
        print("ERROR: Neither pytorch_fp32 nor onnx_fp32 succeeded; refusing to emit RECOMMENDED.")
        raise SystemExit(1)

    ref_name = ref["runtime"]
    clean_rows: list[dict[str, Any]] = []
    for r in raw_results:
        if r["status"] != "OK":
            clean_rows.append(r)
            continue
        reasons: list[str] = []
        gate = "QUALIFIED"
        rt_t = np.array(r["_raw_team"])
        rf_t = np.array(ref["_raw_team"])
        max_diff = float(np.abs(rt_t - rf_t).max())
        agree = float(np.mean(rt_t.argmax(axis=1) == rf_t.argmax(axis=1)))
        r["max_abs_logit_diff"] = round(max_diff, 5)
        r["team_agreement_pct"] = round(agree * 100.0, 2)
        r["reference_runtime"] = ref_name
        if r["runtime"] != ref_name:
            if (ref["team_f1_macro"] - r["team_f1_macro"]) > 0.005:
                reasons.append(f"team_f1 drop > 0.5pt ({r['team_f1_macro']} vs {ref['team_f1_macro']})")
            if (ref["churn_risk_f1"] - r["churn_risk_f1"]) > 0.005:
                reasons.append(f"churn_f1 drop > 0.5pt ({r['churn_risk_f1']} vs {ref['churn_risk_f1']})")
            if (ref["hostility_abuse_f1"] - r["hostility_abuse_f1"]) > 0.005:
                reasons.append(
                    f"hostility_f1 drop > 0.5pt ({r['hostility_abuse_f1']} vs {ref['hostility_abuse_f1']})"
                )
            if r["p1_recall"] < 0.95:
                reasons.append(f"p1_recall < 95% ({r['p1_recall']})")
            if r["legal_escalation_recall"] < 0.95:
                reasons.append(f"legal_recall < 95% ({r['legal_escalation_recall']})")
            if agree < 0.985:
                reasons.append(f"team_agreement < 98.5% ({agree * 100:.1f}%)")
            if r.get("idle_cpu_pct", 0.0) > 2.0:
                reasons.append(f"idle_cpu_pct > 2% ({r['idle_cpu_pct']}%)")
            if reasons:
                gate = "REJECTED"
        r["gate"] = gate
        r["gate_reasons"] = reasons
        clean_rows.append({k: v for k, v in r.items() if not k.startswith("_raw_")})

    # Pick RECOMMENDED among QUALIFIED: if within 10% or 5ms of fastest P95 with 100% agreement,
    # prefer the lowest peak RAM (VmHWM) — crucial on shared 0-swap hosts.
    qualified = [r for r in clean_rows if r.get("status") == "OK" and r.get("gate") == "QUALIFIED"]
    if qualified:
        min_p95 = min(r["latency_p95_ms"] for r in qualified)
        near_fastest = [
            r
            for r in qualified
            if (r["latency_p95_ms"] <= min_p95 + 5.0 or r["latency_p95_ms"] <= min_p95 * 1.10)
            and r.get("team_agreement_pct", 0.0) >= 100.0
        ]
        pool = near_fastest or qualified
        winner = min(pool, key=lambda x: (x["rss_peak_hwm_mb"], x["latency_p95_ms"]))
        winner["gate"] = "RECOMMENDED"

    report = {
        "cpu_threads": 2,
        "allow_spinning": False,
        "runtimes": clean_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
