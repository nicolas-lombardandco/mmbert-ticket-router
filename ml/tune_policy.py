"""Strictly val-only threshold tuning for config/routing_policy.json (v1.0.0 -> v1.1.0).

Uses the exported ONNX FP32 model and NEVER reads the frozen test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score, fbeta_score
from tokenizers import Tokenizer

from mmBert_router.core.arbiter import arbitrate_decision
from mmBert_router.core.domain import NormalizedTicket, Priority, RoutingStatus, Team
from mmBert_router.core.normalizer import preprocess_ticket
from mmBert_router.core.policy import (
    FlagThresholds,
    PriorityThresholds,
    RoutingPolicy,
    load_routing_policy,
)
from mmBert_router.infra.postprocess import logits_to_prediction
from ml.audit_dataset import SPLIT_MAP
from ml.questions import TEAM_OPTIONS

OUTPUT_NAMES = ["team_logits", "priority_logits", "flag_logits", "lang_logits"]


def _load_split_rows(dataset_path: Path, split: str) -> list[dict[str, Any]]:
    if split.lower() != "val":
        raise ValueError(
            f"Anti-leakage guard: policy tuning is allowed ONLY on 'val', got '{split}'."
        )
    rows: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        raw_sp = str(row.get("split", "")).strip()
        if SPLIT_MAP.get(raw_sp, raw_sp.lower()) == "val":
            rows.append(row)
    if not rows:
        raise ValueError(f"No 'val' rows found in {dataset_path}")
    return rows


def _run_onnx_val(
    model_dir: Path,
    rows: list[dict[str, Any]],
) -> tuple[list[NormalizedTicket], list[dict[str, np.ndarray]], dict[str, float]]:
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    head_cfg = json.loads((model_dir / "head_config.json").read_text(encoding="utf-8"))
    max_len = int(head_cfg.get("max_length", 256))
    temps: dict[str, float] = {
        k: float(v) for k, v in manifest.get("temperatures", {}).items()
    }
    onnx_meta = manifest.get("onnx_artifacts", {}).get("fp32")
    if not onnx_meta:
        raise FileNotFoundError(
            f"No fp32 ONNX artifact registered in {model_dir / 'manifest.json'}."
        )
    onnx_path = model_dir / str(onnx_meta["filename"])
    tok = Tokenizer.from_file(str(model_dir / "tokenizer" / "tokenizer.json"))
    tok.enable_truncation(max_length=max_len)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    tickets: list[NormalizedTicket] = []
    logits_list: list[dict[str, np.ndarray]] = []
    for row in rows:
        t = preprocess_ticket(str(row["text"]), max_model_tokens=max_len)
        enc = tok.encode(t.cleaned_text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        outs = sess.run(OUTPUT_NAMES, {"input_ids": ids, "attention_mask": mask})
        logits_list.append(
            {
                "team": outs[0][0],
                "priority": outs[1][0],
                "flags": outs[2][0],
                "lang": outs[3][0],
            }
        )
        tickets.append(t)
    return tickets, logits_list, temps


def _sweep_flag_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    beta: float = 1.0,
) -> tuple[float, float]:
    best_th = 0.50
    best_score = -1.0
    for th in np.linspace(0.20, 0.80, 61):
        preds = (probs >= th).astype(int)
        score = (
            float(f1_score(y_true, preds, zero_division=0))
            if beta == 1.0
            else float(fbeta_score(y_true, preds, beta=beta, zero_division=0))
        )
        if score > best_score:
            best_score = score
            best_th = float(round(th, 2))
    return best_th, round(best_score, 4)


def tune_policy_from_validation(
    *,
    val_team_probs: np.ndarray,
    val_team_true: np.ndarray,
    val_flag_probs: np.ndarray,
    val_flag_true: np.ndarray,
    split_name: str = "val",
    policy_version: str = "1.1.0",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Optimize routing policy thresholds strictly from validation probability arrays."""
    if split_name.lower() != "val":
        raise ValueError(
            f"Tuning on split '{split_name}' is forbidden: only 'val' is allowed."
        )
    churn_th, churn_f1 = _sweep_flag_threshold(val_flag_true[:, 0], val_flag_probs[:, 0], beta=1.0)
    legal_th, legal_f2 = _sweep_flag_threshold(val_flag_true[:, 1], val_flag_probs[:, 1], beta=2.0)
    host_th, host_f1 = _sweep_flag_threshold(val_flag_true[:, 2], val_flag_probs[:, 2], beta=1.0)

    top_idx = np.argmax(val_team_probs, axis=1)
    top_prob = np.max(val_team_probs, axis=1)
    sorted_p = np.sort(val_team_probs, axis=1)
    margin = sorted_p[:, -1] - sorted_p[:, -2]

    best_th = 0.70
    best_margin = 0.20
    best_score = -1.0
    for th in (0.65, 0.70, 0.75, 0.80, 0.85, 0.88):
        for mg in (0.15, 0.20, 0.25, 0.30, 0.35):
            auto_mask = (top_prob >= th) & (margin >= mg)
            cov = float(np.mean(auto_mask))
            acc = float(np.mean(top_idx[auto_mask] == val_team_true[auto_mask])) if cov > 0 else 0.0
            score = (acc * 2.0 + cov) if acc >= 0.97 else (acc + 0.1 * cov)
            if score > best_score:
                best_score = score
                best_th = th
                best_margin = mg

    policy = {
        "policy_version": policy_version,
        "taxonomy_version": "1.0.0",
        "team_confidence_thresholds": {t: best_th for t in TEAM_OPTIONS},
        "min_top_margin": best_margin,
        "min_language_confidence": 0.50,
        "flag_thresholds": {
            "churn_risk": churn_th,
            "legal_escalation": legal_th,
            "hostility_abuse": host_th,
        },
        "priority_thresholds": {"p3_min": 0.30, "p2_min": 0.55, "p1_min": 0.80},
        "escalate_on_p1": True,
        "escalate_on_legal": True,
        "escalate_on_hostility": True,
        "escalate_on_critical_security": True,
    }
    report = {
        "split": "val",
        "churn_risk": {"threshold": churn_th, "val_f1": churn_f1},
        "legal_escalation": {"threshold": legal_th, "val_f2": legal_f2},
        "hostility_abuse": {"threshold": host_th, "val_f1": host_f1},
        "team_confidence_threshold": best_th,
        "min_top_margin": best_margin,
    }
    return policy, report


def _eval_policy_on_val(
    rows: list[dict[str, Any]],
    tickets: list[NormalizedTicket],
    preds: list[Any],
    policy: RoutingPolicy,
) -> dict[str, Any]:
    auto_total = 0
    auto_correct = 0
    human_total = 0
    esc_total = 0
    p1_true = 0
    p1_hit = 0
    for row, ticket, pred in zip(rows, tickets, preds, strict=True):
        dec = arbitrate_decision(
            request_id="tune-val",
            ticket=ticket,
            prediction=pred,
            model_version="tune",
            policy=policy,
            stage1_ms=0.0,
            queue_wait_ms=0.0,
            stage2_ms=0.0,
            inference_backend="onnx_cpu_fp32",
        )
        true_team = str(row["decisions"]["team"])
        true_prio = str(row["decisions"]["priority"])
        if true_prio == Priority.P1.value:
            p1_true += 1
            if dec.priority == Priority.P1:
                p1_hit += 1
        if dec.status == RoutingStatus.AUTO_ROUTE:
            auto_total += 1
            if dec.primary_team.value == true_team:
                auto_correct += 1
        elif dec.status == RoutingStatus.HUMAN_TRIAGE:
            human_total += 1
        else:
            esc_total += 1

    n = len(rows)
    return {
        "n_val": n,
        "auto_route_count": auto_total,
        "auto_route_rate": round(auto_total / n, 4),
        "auto_route_team_accuracy": round(auto_correct / max(1, auto_total), 4),
        "human_triage_count": human_total,
        "human_triage_rate": round(human_total / n, 4),
        "priority_escalation_count": esc_total,
        "priority_escalation_rate": round(esc_total / n, 4),
        "p1_recall": round(p1_hit / max(1, p1_true), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune config/routing_policy.json strictly on val.")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_clean.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/mmBert-ticket-router-v1"))
    parser.add_argument("--policy-in", type=Path, default=Path("config/routing_policy.json"))
    parser.add_argument("--policy-out", type=Path, default=Path("config/routing_policy.json"))
    parser.add_argument(
        "--report-out", type=Path, default=Path("artifacts/policy_tuning_val.json")
    )
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--policy-version", type=str, default="1.1.0")
    args = parser.parse_args()

    # Anti-leakage guard runs first before loading any model
    rows = _load_split_rows(args.dataset, args.split)
    base_policy = load_routing_policy(args.policy_in)

    tickets, logits_list, temps = _run_onnx_val(args.model_dir, rows)
    preds = [
        logits_to_prediction(
            team_logits=lg["team"].tolist(),
            priority_logits=lg["priority"].tolist(),
            flag_logits=lg["flags"].tolist(),
            lang_logits=lg["lang"].tolist(),
            temperatures=temps,
        )
        for lg in logits_list
    ]

    # 1. Tune binary flag thresholds strictly on val
    y_churn = np.array([int(bool(r["decisions"].get("churn_risk", False))) for r in rows])
    y_legal = np.array([int(bool(r["decisions"].get("legal_escalation", False))) for r in rows])
    y_host = np.array([int(bool(r["decisions"].get("hostility_abuse", False))) for r in rows])

    p_churn = np.array([p.churn_risk_prob for p in preds])
    p_legal = np.array([p.legal_escalation_prob for p in preds])
    p_host = np.array([p.hostility_abuse_prob for p in preds])

    churn_th, churn_f1 = _sweep_flag_threshold(y_churn, p_churn, beta=1.0)
    legal_th, legal_f2 = _sweep_flag_threshold(y_legal, p_legal, beta=2.0)
    host_th, host_f1 = _sweep_flag_threshold(y_host, p_host, beta=1.0)

    tuned_flags = FlagThresholds(
        churn_risk=churn_th,
        legal_escalation=legal_th,
        hostility_abuse=host_th,
    )

    # 2. Sweep team confidence threshold + margin strictly on val
    before = _eval_policy_on_val(rows, tickets, preds, base_policy)
    grid_results: list[dict[str, Any]] = []
    best_cfg: tuple[float, float] = (0.75, 0.20)
    best_metrics: dict[str, Any] = before
    best_score = -1.0

    for team_th in (0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92):
        for margin in (0.15, 0.20, 0.25, 0.30, 0.35):
            candidate = RoutingPolicy(
                policy_version=args.policy_version,
                taxonomy_version=base_policy.taxonomy_version,
                team_confidence_thresholds={t: team_th for t in Team},
                min_top_margin=margin,
                min_language_confidence=base_policy.min_language_confidence,
                flag_thresholds=tuned_flags,
                priority_thresholds=PriorityThresholds(
                    p3_min=base_policy.priority_thresholds.p3_min,
                    p2_min=base_policy.priority_thresholds.p2_min,
                    p1_min=base_policy.priority_thresholds.p1_min,
                ),
                escalate_on_p1=base_policy.escalate_on_p1,
                escalate_on_legal=base_policy.escalate_on_legal,
                escalate_on_hostility=base_policy.escalate_on_hostility,
                escalate_on_critical_security=base_policy.escalate_on_critical_security,
            )
            m = _eval_policy_on_val(rows, tickets, preds, candidate)
            grid_results.append({"team_th": team_th, "min_top_margin": margin, **m})
            # Prefer configs with auto_route_team_accuracy >= 0.95 and human_triage_rate in [4%, 15%]
            acc = m["auto_route_team_accuracy"]
            cov = m["auto_route_rate"]
            htr = m["human_triage_rate"]
            if acc >= 0.95 and 0.04 <= htr <= 0.15:
                score = 3.0 + acc * 2.0 + cov
            elif acc >= 0.95:
                score = 2.0 + acc + 0.2 * cov
            else:
                score = acc + 0.05 * cov
            if score > best_score:
                best_score = score
                best_cfg = (team_th, margin)
                best_metrics = m

    best_team_th, best_margin = best_cfg
    out_payload = {
        "policy_version": args.policy_version,
        "taxonomy_version": base_policy.taxonomy_version,
        "team_confidence_thresholds": {t: best_team_th for t in TEAM_OPTIONS},
        "min_top_margin": best_margin,
        "min_language_confidence": base_policy.min_language_confidence,
        "flag_thresholds": {
            "churn_risk": churn_th,
            "legal_escalation": legal_th,
            "hostility_abuse": host_th,
        },
        "priority_thresholds": {
            "p3_min": base_policy.priority_thresholds.p3_min,
            "p2_min": base_policy.priority_thresholds.p2_min,
            "p1_min": base_policy.priority_thresholds.p1_min,
        },
        "escalate_on_p1": base_policy.escalate_on_p1,
        "escalate_on_legal": base_policy.escalate_on_legal,
        "escalate_on_hostility": base_policy.escalate_on_hostility,
        "escalate_on_critical_security": base_policy.escalate_on_critical_security,
    }

    report = {
        "split": "val",
        "n_val": len(rows),
        "flag_tuning": {
            "churn_risk": {"threshold": churn_th, "val_f1": churn_f1},
            "legal_escalation": {"threshold": legal_th, "val_f2": legal_f2},
            "hostility_abuse": {"threshold": host_th, "val_f1": host_f1},
        },
        "selected": {"team_th": best_team_th, "min_top_margin": best_margin, **best_metrics},
        "before_on_val": before,
        "grid_size": len(grid_results),
        "top_5_configs": sorted(
            grid_results,
            key=lambda x: (x["auto_route_team_accuracy"], x["auto_route_rate"]),
            reverse=True,
        )[:5],
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.policy_out.parent.mkdir(parents=True, exist_ok=True)
    args.policy_out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["selected"], indent=2))
    print(f"Wrote {args.policy_out} (version {args.policy_version}) and {args.report_out}")


if __name__ == "__main__":
    main()
