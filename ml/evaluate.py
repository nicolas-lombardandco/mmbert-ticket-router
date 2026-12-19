"""Rigorous frozen-test evaluation: TF-IDF baseline vs fine-tuned mmBERT-base + hybrid pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer

from mmBert_router.core.domain import ALL_LANGUAGES, ALL_TEAMS, ModelPrediction, RoutingStatus
from mmBert_router.core.normalizer import preprocess_ticket
from mmBert_router.core.policy import load_routing_policy
from mmBert_router.core.arbiter import arbitrate_decision
from mmBert_router.core.rules import evaluate_stage1_rules
from mmBert_router.infra.model_arch import build_model_from_head_config
from ml.audit_dataset import compute_split_sha256
from ml.baseline import TfidfBaseline
from ml.questions import TEAM_OPTIONS
from ml.train_mmBert import (
    TicketDataset,
    evaluate_model,
    load_deduplicated_splits,
    make_collate_fn,
)


def _bench_latencies(
    model: torch.nn.Module,
    tokenizer: Any,
    sample_texts: list[str],
    *,
    device: torch.device,
    max_length: int = 256,
    cpu_threads: int | None = None,
) -> dict[str, float]:
    if device.type == "cpu" and cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    model = model.to(device)
    model.eval()

    warm = tokenizer(sample_texts[0], truncation=True, max_length=max_length, return_tensors="pt")
    warm = {k: v.to(device) for k, v in warm.items()}
    with torch.inference_mode():
        for _ in range(3):
            model(input_ids=warm["input_ids"], attention_mask=warm["attention_mask"])
        if device.type == "cuda":
            torch.cuda.synchronize()

    timings: list[float] = []
    with torch.inference_mode():
        for text in sample_texts:
            enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(input_ids=ids, attention_mask=mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(timings)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


def _evaluate_end_to_end_hybrid(
    test_rows: list[dict[str, Any]],
    raw_eval: dict[str, Any],
    policy_path: Path,
    model_version: str,
) -> dict[str, Any]:
    """Measure end-to-end hybrid pipeline (Stage 1 + Stage 2 + Stage 3 arbiter)."""
    policy = load_routing_policy(policy_path)
    status_counts = {s.value: 0 for s in RoutingStatus}
    auto_total = 0
    auto_correct = 0
    stage1_hits = 0

    for idx, row in enumerate(test_rows):
        ticket = preprocess_ticket(row["text"], max_model_tokens=256)
        hit = evaluate_stage1_rules(ticket.full_cleaned_text)
        if hit is not None and hit.short_circuit:
            stage1_hits += 1
            pred_team = hit.team.value
            status = (
                RoutingStatus.PRIORITY_ESCALATION
                if hit.priority.value == "P1" or hit.legal_escalation
                else RoutingStatus.AUTO_ROUTE
            )
        else:
            prio_weights = np.array([0.92, 0.68, 0.42, 0.15])
            prio_score = float(np.clip(np.dot(raw_eval["prio_probs"][idx], prio_weights), 0.0, 1.0))
            pred = ModelPrediction(
                team_probs={
                    t: float(raw_eval["team_probs"][idx, j]) for j, t in enumerate(ALL_TEAMS)
                },
                priority_score=prio_score,
                churn_risk_prob=float(raw_eval["flag_probs"][idx, 0]),
                legal_escalation_prob=float(raw_eval["flag_probs"][idx, 1]),
                hostility_abuse_prob=float(raw_eval["flag_probs"][idx, 2]),
                language_probs={
                    lang: float(raw_eval["lang_probs"][idx, j])
                    for j, lang in enumerate(ALL_LANGUAGES)
                },
            )
            dec = arbitrate_decision(
                request_id=f"eval-{idx}",
                ticket=ticket,
                prediction=pred,
                model_version=model_version,
                policy=policy,
                stage1_ms=0.0,
                queue_wait_ms=0.0,
                stage2_ms=0.0,
            )
            pred_team = dec.primary_team.value
            status = dec.status

        status_counts[status.value] += 1
        if status == RoutingStatus.AUTO_ROUTE:
            auto_total += 1
            if pred_team == row["decisions"]["team"]:
                auto_correct += 1

    n = max(1, len(test_rows))
    return {
        "stage1_short_circuit_rate": round(stage1_hits / n, 4),
        "auto_route_rate": round(status_counts["AUTO_ROUTE"] / n, 4),
        "human_triage_rate": round(status_counts["HUMAN_TRIAGE"] / n, 4),
        "priority_escalation_rate": round(status_counts["PRIORITY_ESCALATION"] / n, 4),
        "auto_route_team_accuracy": round(auto_correct / max(1, auto_total), 4),
        "auto_route_count": auto_total,
    }


def _run_real_adversarial_eval(
    model: torch.nn.Module,
    tokenizer: Any,
    baseline: TfidfBaseline,
    examples_path: Path,
    temperatures: dict[str, float],
    max_length: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run REAL predictions (TF-IDF baseline vs fine-tuned mmBERT-base) on curated scenarios."""
    if not examples_path.is_file():
        return []
    examples = json.loads(examples_path.read_text(encoding="utf-8"))
    model.eval()
    results: list[dict[str, Any]] = []
    for ex in examples:
        text = ex["text"]
        b_pred = baseline.predict_one(text)
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.inference_mode():
            out = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            )
            t_logits = out["team"][0].float().cpu().numpy() / max(temperatures.get("team", 1.0), 1e-3)
            t_logits -= t_logits.max()
            t_probs = np.exp(t_logits) / np.exp(t_logits).sum()
            top_idx = int(t_probs.argmax())
            p_idx = int(out["priority"][0].float().cpu().numpy().argmax())
            f_logits = out["flags"][0].float().cpu().numpy()
            churn_p = float(1.0 / (1.0 + np.exp(-f_logits[0] / max(temperatures.get("churn_risk", 1.0), 1e-3))))
            legal_p = float(1.0 / (1.0 + np.exp(-f_logits[1] / max(temperatures.get("legal_escalation", 1.0), 1e-3))))
            host_p = float(1.0 / (1.0 + np.exp(-f_logits[2] / max(temperatures.get("hostility_abuse", 1.0), 1e-3))))
        results.append(
            {
                "id": ex["id"],
                "title": ex["title"],
                "category": ex["category"],
                "baseline_team": b_pred["team"],
                "baseline_priority": b_pred["priority"],
                "model_team": TEAM_OPTIONS[top_idx],
                "model_team_prob": round(float(t_probs[top_idx]), 3),
                "model_priority": ["P1", "P2", "P3", "P4"][p_idx],
                "model_churn_prob": round(churn_p, 3),
                "model_legal_prob": round(legal_p, 3),
                "model_hostility_prob": round(host_p, 3),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned checkpoint and export benchmarks.json.")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_clean.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/mmBert-ticket-router-v1"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmarks.json"))
    parser.add_argument("--audit-report", type=Path, default=Path("artifacts/audit_report.json"))
    parser.add_argument("--policy", type=Path, default=Path("config/routing_policy.json"))
    parser.add_argument("--examples", type=Path, default=Path("config/examples.json"))
    parser.add_argument("--bench-samples", type=int, default=30)
    args = parser.parse_args()

    head_cfg = json.loads((args.model_dir / "head_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.model_dir / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads(args.audit_report.read_text(encoding="utf-8")) if args.audit_report.is_file() else {}
    temperatures: dict[str, float] = manifest["temperatures"]

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir / "tokenizer"))
    enc_cfg = AutoConfig.from_pretrained(str(args.model_dir / "encoder"))
    encoder = AutoModel.from_config(enc_cfg)
    model = build_model_from_head_config(encoder, head_cfg)
    model.load_state_dict(load_file(str(args.model_dir / "model.safetensors"), device="cpu"), strict=True)

    splits = load_deduplicated_splits(args.dataset)
    test_sha = compute_split_sha256(splits["test"])

    # 1. Scientific TF-IDF + LogisticRegression baseline on EXACT same splits
    baseline = TfidfBaseline()
    baseline.fit(splits["train"])
    baseline_metrics = baseline.evaluate(splits["test"])

    # 2. Evaluate fine-tuned mmBERT-base (uncalibrated vs calibrated)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_collate_fn(pad_id)
    test_ds = TicketDataset(splits["test"], tokenizer, max_length=int(head_cfg["max_length"]))
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    uncal_res = evaluate_model(model, test_loader, device, temperatures={})
    cal_res = evaluate_model(model, test_loader, device, temperatures=temperatures)
    raw = cal_res["_raw"]
    metrics = {k: v for k, v in cal_res.items() if not k.startswith("_") and k != "flags"}

    cm = confusion_matrix(raw["team_true"], raw["team_pred"], labels=list(range(len(TEAM_OPTIONS))))
    p_arr, r_arr, f_arr, s_arr = precision_recall_fscore_support(
        raw["team_true"],
        raw["team_pred"],
        labels=list(range(len(TEAM_OPTIONS))),
        average=None,
        zero_division=0,
    )
    per_team = {
        TEAM_OPTIONS[i]: {
            "precision": round(float(p_arr[i]), 4),
            "recall": round(float(r_arr[i]), 4),
            "f1": round(float(f_arr[i]), 4),
            "support": int(s_arr[i]),
        }
        for i in range(len(TEAM_OPTIONS))
    }

    # 3. End-to-end hybrid pipeline metrics
    hybrid_metrics = _evaluate_end_to_end_hybrid(
        splits["test"], raw, args.policy, manifest["model_version"]
    )

    # 4. Real live predictions on curated adversarial scenarios
    adversarial_cases = _run_real_adversarial_eval(
        model, tokenizer, baseline, args.examples, temperatures, int(head_cfg["max_length"]), device
    )

    # 5. Latency benchmarks (GPU + CPU 1/2/4 threads)
    bench_texts = [r["text"] for r in splits["test"][: args.bench_samples]]
    latency_benchmarks: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        gpu_lat = _bench_latencies(model, tokenizer, bench_texts, device=torch.device("cuda"), max_length=int(head_cfg["max_length"]))
        latency_benchmarks.append({"profile": f"GPU ({torch.cuda.get_device_name(0)})", **gpu_lat})
    for n_threads in (1, 2, 4):
        cpu_lat = _bench_latencies(
            model,
            tokenizer,
            bench_texts,
            device=torch.device("cpu"),
            max_length=int(head_cfg["max_length"]),
            cpu_threads=n_threads,
        )
        latency_benchmarks.append(
            {"profile": f"CPU local ({n_threads} thread{'s' if n_threads > 1 else ''})", **cpu_lat}
        )

    gain_pts = round((metrics["overall_accuracy"] - baseline_metrics["overall_accuracy"]) * 100.0, 1)
    artifacts = {
        "model_version": manifest["model_version"],
        "base_model": manifest["base_model"],
        "architecture": manifest.get("architecture", "multi-head PyTorch classifier"),
        "weights_sha256": manifest["weights_sha256"],
        "trained_at": manifest["trained_at"],
        "dataset": {
            "total_unique_train": len(splits["train"]),
            "total_unique_val": len(splits["val"]),
            "total_unique_test": len(splits["test"]),
            "test_sha256": test_sha,
            "languages": audit.get("language_counts", {}),
            "leakage_count": audit.get("exact_leakage_count", 0) + audit.get("near_leakage_count", 0),
        },
        "comparison": {
            "baseline_name": "TF-IDF (word+char) + LogisticRegression",
            "tfidf_baseline": {k: v for k, v in baseline_metrics.items() if k != "flags"},
            "fine_tuned": metrics,
            "overall_gain_points": gain_pts,
        },
        "calibration": {
            "temperatures": temperatures,
            "team_ece_before": uncal_res["team_ece"],
            "team_ece_after": cal_res["team_ece"],
            "flags_detail": cal_res["flags"],
        },
        "per_team": per_team,
        "hybrid_pipeline": hybrid_metrics,
        "confusion_matrix": {"labels": TEAM_OPTIONS, "matrix": cm.tolist()},
        "latency_benchmarks": latency_benchmarks,
        "adversarial_examples": adversarial_cases,
        "finops": {
            "dedicated_server_monthly_eur": 31.49,
            "marginal_cost_per_million_eur": 0.0,
            "reference_llm_cost_per_million_eur": 450.0,
            "note": "Coût fixe serveur dédié européen existant (31,49 € TTC/mois) vs API LLM estimée à ~450 € / M tickets.",
        },
    }

    # Optionally embed isolated runtime comparison (PyTorch FP32 vs ONNX FP32 vs INT8)
    runtime_bench_path = args.output.parent / "runtime_benchmarks.json"
    if runtime_bench_path.is_file():
        artifacts["runtime_benchmarks"] = json.loads(
            runtime_bench_path.read_text(encoding="utf-8")
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifacts, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TF-IDF baseline:", json.dumps({k: v for k, v in baseline_metrics.items() if k != "flags"}))
    print("Fine-tuned mmBERT-base:", json.dumps(metrics))
    print(f"Calibration team ECE: {uncal_res['team_ece']} -> {cal_res['team_ece']}")
    print("Hybrid pipeline:", json.dumps(hybrid_metrics))
    print(f"Test SHA-256: {test_sha}")
    _ = asyncio  # keep import clean if extended later


if __name__ == "__main__":
    main()
