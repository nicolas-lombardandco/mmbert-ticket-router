"""Reproducible multi-head fine-tuning script for mmBERT-base on RTX 4070 Ti (Option A)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from mmBert_router.infra.model_arch import (
    ARCH_V2_MLP_WPOOL,
    PRIORITY_WEIGHTS,
    MultiHeadRouterModel,
)
from ml.audit_dataset import SPLIT_MAP, normalize_for_dedup
from ml.questions import LANGUAGE_OPTIONS, PRIORITY_OPTIONS, TEAM_OPTIONS
from ml.train_helpers import (
    ModelEMA,
    augment_ticket_text,
    build_llrd_param_groups,
    ordinal_priority_loss,
)

TEAM_TO_IDX = {t: i for i, t in enumerate(TEAM_OPTIONS)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITY_OPTIONS)}
LANG_TO_IDX = {lang: i for i, lang in enumerate(LANGUAGE_OPTIONS)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_cached_mmBert_multilingual() -> Path | None:
    """Locate an optional local cached mmBERT-base backbone snapshot if present."""
    hub_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--convaiinnovations--mmBert"
        / "snapshots"
    )
    if not hub_root.is_dir():
        return None
    candidates = sorted(
        (
            p / "multilingual"
            for p in hub_root.iterdir()
            if (p / "multilingual" / "model.safetensors").is_file()
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_deduplicated_splits(
    dataset_path: Path, *, extra_hard_negatives: Path | None = None
) -> dict[str, list[dict[str, Any]]]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen: set[str] = set()
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sp = SPLIT_MAP[row["split"]]
        norm = normalize_for_dedup(row["text"])
        if norm in seen:
            continue
        seen.add(norm)
        splits[sp].append(row)

    if extra_hard_negatives and extra_hard_negatives.is_file():
        added = 0
        for line in extra_hard_negatives.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            norm = normalize_for_dedup(row["text"])
            if norm in seen:
                continue
            seen.add(norm)
            splits["train"].append(row)
            added += 1
        print(f"Loaded {added} deduplicated hard negatives into train split.")
    return splits


class TicketDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 256,
        *,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        d = row["decisions"]
        text = augment_ticket_text(row["text"], self._rng, prob=0.20) if self.augment else row["text"]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "team": TEAM_TO_IDX[d["team"]],
            "priority": PRIO_TO_IDX[d["priority"]],
            "flags": [
                1.0 if d["churn_risk"] else 0.0,
                1.0 if d["legal_escalation"] else 0.0,
                1.0 if d["hostility_abuse"] else 0.0,
            ],
            "lang": LANG_TO_IDX[d["language"]],
        }


def make_collate_fn(pad_token_id: int) -> Any:
    """Dynamic padding per batch for faster training and lower VRAM."""

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = [
            item["input_ids"] + [pad_token_id] * (max_len - len(item["input_ids"]))
            for item in batch
        ]
        attention_mask = [
            item["attention_mask"] + [0] * (max_len - len(item["attention_mask"]))
            for item in batch
        ]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "team": torch.tensor([item["team"] for item in batch], dtype=torch.long),
            "priority": torch.tensor([item["priority"] for item in batch], dtype=torch.long),
            "flags": torch.tensor([item["flags"] for item in batch], dtype=torch.float32),
            "lang": torch.tensor([item["lang"] for item in batch], dtype=torch.long),
        }

    return _collate


def init_encoder(base_model: str) -> tuple[nn.Module, Any, int, Path | None]:
    """Load encoder either from local cached mmBert/mmBERT snapshot or directly from HF Hub."""
    cached = find_cached_mmBert_multilingual() if base_model == "auto" else None
    if cached is not None:
        tokenizer = AutoTokenizer.from_pretrained(str(cached / "tokenizer"))
        enc_cfg = AutoConfig.from_pretrained(str(cached / "encoder"))
        encoder = AutoModel.from_config(enc_cfg)
        raw_state = load_file(str(cached / "model.safetensors"), device="cpu")
        enc_state = {}
        for k, v in raw_state.items():
            if k.startswith("encoder."):
                enc_state[k[len("encoder.") :]] = v
            elif k.startswith("backbone."):
                enc_state[k[len("backbone.") :]] = v
        missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
        print(
            f"Loaded {len(enc_state) - len(unexpected)} encoder tensors from {cached} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})."
        )
        return encoder, tokenizer, int(enc_cfg.hidden_size), cached

    model_id = "jhu-clsp/mmBERT-base" if base_model == "auto" else base_model
    print(f"Loading encoder from Hugging Face Hub: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    enc_cfg = AutoConfig.from_pretrained(model_id)
    encoder = AutoModel.from_pretrained(model_id)
    return encoder, tokenizer, int(enc_cfg.hidden_size), None


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) for multiclass or binary probabilities."""
    if probs.ndim == 2:
        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
        accuracies = (predictions == targets).astype(float)
    else:
        confidences = np.where(probs >= 0.5, probs, 1.0 - probs)
        predictions = (probs >= 0.5).astype(int)
        accuracies = (predictions == targets).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        in_bin = (confidences > low) & (confidences <= high)
        if np.any(in_bin):
            ece += (in_bin.sum() / len(targets)) * abs(accuracies[in_bin].mean() - confidences[in_bin].mean())
    return round(float(ece), 4)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    temperatures: dict[str, float] | None = None,
) -> dict[str, Any]:
    model.eval()
    all_team_t: list[int] = []
    all_prio_t: list[int] = []
    all_lang_t: list[int] = []
    all_flag_t: list[list[float]] = []

    team_logits_list: list[np.ndarray] = []
    prio_logits_list: list[np.ndarray] = []
    lang_logits_list: list[np.ndarray] = []
    flag_logits_list: list[np.ndarray] = []

    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        out = model(input_ids=ids, attention_mask=mask)

        team_logits_list.append(out["team"].float().cpu().numpy())
        prio_logits_list.append(out["priority"].float().cpu().numpy())
        flag_logits_list.append(out["flags"].float().cpu().numpy())
        lang_logits_list.append(out["lang"].float().cpu().numpy())

        all_team_t.extend(batch["team"].numpy().tolist())
        all_prio_t.extend(batch["priority"].numpy().tolist())
        all_lang_t.extend(batch["lang"].numpy().tolist())
        all_flag_t.extend(batch["flags"].numpy().tolist())

    temps = temperatures or {}
    tl = np.concatenate(team_logits_list, axis=0)
    pl = np.concatenate(prio_logits_list, axis=0)
    fl = np.concatenate(flag_logits_list, axis=0)
    ll = np.concatenate(lang_logits_list, axis=0)

    def _softmax_np(x: np.ndarray, t: float) -> np.ndarray:
        s = x / max(t, 1e-3)
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)

    team_probs = _softmax_np(tl, temps.get("team", 1.0))
    prio_probs = _softmax_np(pl, temps.get("priority", 1.0))
    lang_probs = _softmax_np(ll, temps.get("language", 1.0))

    team_pred = team_probs.argmax(axis=1).tolist()
    prio_pred = prio_probs.argmax(axis=1).tolist()
    lang_pred = lang_probs.argmax(axis=1).tolist()

    flag_t_arr = np.array(all_flag_t, dtype=int)
    flag_names = ("churn_risk", "legal_escalation", "hostility_abuse")
    flag_metrics: dict[str, dict[str, float]] = {}
    flag_probs_all = np.zeros_like(fl)
    flag_accs: list[float] = []
    for idx, name in enumerate(flag_names):
        ft = temps.get(name, temps.get("flags", 1.0))
        probs = 1.0 / (1.0 + np.exp(-np.clip(fl[:, idx] / max(ft, 1e-3), -20, 20)))
        flag_probs_all[:, idx] = probs
        preds = (probs >= 0.5).astype(int)
        acc = float(accuracy_score(flag_t_arr[:, idx], preds))
        flag_accs.append(acc)
        flag_metrics[name] = {
            "accuracy": round(acc, 4),
            "precision": round(float(precision_score(flag_t_arr[:, idx], preds, zero_division=0)), 4),
            "recall": round(float(recall_score(flag_t_arr[:, idx], preds, zero_division=0)), 4),
            "f1": round(float(f1_score(flag_t_arr[:, idx], preds, zero_division=0)), 4),
            "ece": compute_ece(probs, flag_t_arr[:, idx]),
        }

    team_acc = float(accuracy_score(all_team_t, team_pred))
    team_f1 = float(f1_score(all_team_t, team_pred, average="macro", zero_division=0))
    prio_acc = float(accuracy_score(all_prio_t, prio_pred))
    p1_recall = float(
        recall_score(
            [1 if y == 0 else 0 for y in all_prio_t],
            [1 if y == 0 else 0 for y in prio_pred],
            zero_division=0,
        )
    )
    lang_acc = float(accuracy_score(all_lang_t, lang_pred))
    overall_acc = float(np.mean([team_acc, prio_acc, *flag_accs, lang_acc]))

    return {
        "overall_accuracy": round(overall_acc, 4),
        "team_accuracy": round(team_acc, 4),
        "team_f1_macro": round(team_f1, 4),
        "team_ece": compute_ece(team_probs, np.array(all_team_t)),
        "priority_accuracy": round(prio_acc, 4),
        "p1_recall": round(p1_recall, 4),
        "churn_risk_accuracy": flag_metrics["churn_risk"]["accuracy"],
        "churn_risk_f1": flag_metrics["churn_risk"]["f1"],
        "churn_risk_recall": flag_metrics["churn_risk"]["recall"],
        "legal_escalation_accuracy": flag_metrics["legal_escalation"]["accuracy"],
        "legal_escalation_f1": flag_metrics["legal_escalation"]["f1"],
        "legal_escalation_recall": flag_metrics["legal_escalation"]["recall"],
        "hostility_abuse_accuracy": flag_metrics["hostility_abuse"]["accuracy"],
        "hostility_abuse_f1": flag_metrics["hostility_abuse"]["f1"],
        "hostility_abuse_recall": flag_metrics["hostility_abuse"]["recall"],
        "language_accuracy": round(lang_acc, 4),
        "flags": flag_metrics,
        "_raw": {
            "team_true": all_team_t,
            "team_pred": team_pred,
            "team_probs": team_probs,
            "team_logits": tl,
            "prio_true": all_prio_t,
            "prio_probs": prio_probs,
            "prio_logits": pl,
            "lang_true": all_lang_t,
            "lang_probs": lang_probs,
            "lang_logits": ll,
            "flag_true": flag_t_arr,
            "flag_probs": flag_probs_all,
            "flag_logits": fl,
        },
    }


def _fit_temperature_multiclass(logits: np.ndarray, targets: list[int]) -> float:
    best_t = 1.0
    best_nll = float("inf")
    t_arr = np.array(targets)
    for cand in np.linspace(0.2, 4.0, 77):
        scaled = np.clip(logits / cand, -50.0, 50.0)
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(t_arr)), t_arr], 1e-7, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(cand)
    return round(best_t, 3)


def _fit_temperature_binary_1d(logits: np.ndarray, targets: np.ndarray) -> float:
    best_t = 1.0
    best_nll = float("inf")
    for cand in np.linspace(0.2, 4.0, 77):
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits / cand, -50.0, 50.0)))
        nll = -float(
            np.mean(
                targets * np.log(np.clip(probs, 1e-7, 1.0))
                + (1 - targets) * np.log(np.clip(1 - probs, 1e-7, 1.0))
            )
        )
        if nll < best_nll:
            best_nll = nll
            best_t = float(cand)
    return round(best_t, 3)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune mmBERT-base multi-head ticket router.")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_clean.jsonl"))
    parser.add_argument("--extra-hard-negatives", type=Path, default=None)
    parser.add_argument("--base-model", type=str, default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("models/mmBert-ticket-router-v1"))
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--arch-version", type=str, default=ARCH_V2_MLP_WPOOL)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-version", type=str, default="mmbert-ticket-router-v2.0.0")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    splits = load_deduplicated_splits(args.dataset, extra_hard_negatives=args.extra_hard_negatives)
    print(
        f"Unique split sizes: train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}"
    )

    encoder, tokenizer, hidden_size, cached_dir = init_encoder(args.base_model)
    if args.grad_checkpointing:
        if hasattr(encoder, "activation_checkpointing_enable"):
            encoder.activation_checkpointing_enable()
        elif hasattr(encoder, "gradient_checkpointing_enable"):
            encoder.gradient_checkpointing_enable()
    model = MultiHeadRouterModel(
        encoder, hidden_size, arch_version=args.arch_version, pool_last_n_layers=4, head_hidden_dim=256
    ).to(device)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_collate_fn(pad_id)

    train_ds = TicketDataset(
        splits["train"], tokenizer, max_length=args.max_length, augment=True, seed=args.seed
    )
    val_ds = TicketDataset(splits["val"], tokenizer, max_length=args.max_length, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn
    )

    # Moderate inverse-frequency class weights on team head to prevent collapse into majority class
    team_counts = Counter(TEAM_TO_IDX[r["decisions"]["team"]] for r in splits["train"])
    total_tr = sum(team_counts.values())
    team_w = [
        min(2.0, max(0.7, (total_tr / (len(TEAM_OPTIONS) * max(1, team_counts[i])))))
        for i in range(len(TEAM_OPTIONS))
    ]
    team_weights = torch.tensor(team_w, dtype=torch.float32, device=device)
    print("Team class weights:", {TEAM_OPTIONS[i]: round(team_w[i], 3) for i in range(len(TEAM_OPTIONS))})

    # Per-flag pos_weight for imbalanced binary heads (boost recall on churn_risk & legal_escalation)
    train_flags = np.array(
        [
            [1.0 if r["decisions"][f] else 0.0 for f in ("churn_risk", "legal_escalation", "hostility_abuse")]
            for r in splits["train"]
        ]
    )
    pos_counts = train_flags.sum(axis=0)
    neg_counts = len(train_flags) - pos_counts
    pos_weight = torch.tensor(
        np.clip(neg_counts / np.maximum(pos_counts, 1.0), 1.0, 6.0),
        dtype=torch.float32,
        device=device,
    )
    prio_weights = torch.tensor([1.5, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)

    team_criterion = nn.CrossEntropyLoss(weight=team_weights, label_smoothing=0.03)
    flag_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    lang_criterion = nn.CrossEntropyLoss()

    param_groups = build_llrd_param_groups(
        model, base_lr=args.lr, head_lr_mult=3.0, llrd_decay=0.90, weight_decay=0.01
    )
    optimizer = torch.optim.AdamW(param_groups)
    ema = ModelEMA(model, decay=0.995)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve_epochs = 0
    history: list[dict[str, Any]] = []
    use_amp = device.type == "cuda"
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, 1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            t_y = batch["team"].to(device, non_blocking=True)
            p_y = batch["priority"].to(device, non_blocking=True)
            f_y = batch["flags"].to(device, non_blocking=True)
            l_y = batch["lang"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(input_ids=ids, attention_mask=mask)
                raw_loss = (
                    1.8 * team_criterion(out["team"], t_y)
                    + 1.2 * ordinal_priority_loss(out["priority"], p_y, ce_weights=prio_weights)
                    + 1.5 * flag_criterion(out["flags"], f_y)
                    + 0.4 * lang_criterion(out["lang"], l_y)
                )
                loss = raw_loss / max(1, args.grad_accum)
            loss.backward()
            running_loss += float(raw_loss.item())

            if step_idx % max(1, args.grad_accum) == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                ema.update(model)
                optimizer.zero_grad(set_to_none=True)

        ema.apply_shadow(model)
        val_res = evaluate_model(model, val_loader, device)
        val_clean = {k: v for k, v in val_res.items() if not k.startswith("_") and k != "flags"}
        avg_loss = running_loss / max(len(train_loader), 1)
        composite = (
            0.30 * val_clean["team_f1_macro"]
            + 0.20 * val_clean["overall_accuracy"]
            + 0.15 * val_clean["churn_risk_f1"]
            + 0.15 * val_clean["legal_escalation_f1"]
            + 0.10 * val_clean["p1_recall"]
            + 0.10 * val_clean["legal_escalation_recall"]
        )
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_composite": round(composite, 4), **val_clean})
        print(
            f"Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | val_acc={val_clean['overall_accuracy']:.4f} "
            f"| team_f1={val_clean['team_f1_macro']:.4f} | churn_f1={val_clean['churn_risk_f1']:.4f} "
            f"| p1_rec={val_clean['p1_recall']:.4f} | legal_rec={val_clean['legal_escalation_recall']:.4f}"
        )
        if composite > best_score:
            best_score = composite
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
        ema.restore(model)
        if no_improve_epochs >= args.patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={args.patience}).")
            break

    train_seconds = round(time.perf_counter() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)

    # Fit PER-HEAD & PER-FLAG temperatures strictly on validation split
    val_uncal = evaluate_model(model, val_loader, device)
    vraw = val_uncal["_raw"]
    temperatures = {
        "team": _fit_temperature_multiclass(vraw["team_logits"], vraw["team_true"]),
        "priority": _fit_temperature_multiclass(vraw["prio_logits"], vraw["prio_true"]),
        "churn_risk": _fit_temperature_binary_1d(vraw["flag_logits"][:, 0], vraw["flag_true"][:, 0]),
        "legal_escalation": _fit_temperature_binary_1d(vraw["flag_logits"][:, 1], vraw["flag_true"][:, 1]),
        "hostility_abuse": _fit_temperature_binary_1d(vraw["flag_logits"][:, 2], vraw["flag_true"][:, 2]),
        "language": _fit_temperature_multiclass(vraw["lang_logits"], vraw["lang_true"]),
    }
    print("Calibrated per-head temperatures (val):", temperatures)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model.safetensors"
    save_file({k: v.contiguous() for k, v in best_state.items()}, str(weights_path))
    weights_sha = _sha256_file(weights_path)

    (out_dir / "head_config.json").write_text(
        json.dumps(
            {
                "arch_version": args.arch_version,
                "pool_last_n_layers": 4,
                "head_hidden_dim": 256,
                "hidden_size": hidden_size,
                "max_length": args.max_length,
                "priority_weights": list(PRIORITY_WEIGHTS),
                "team_options": TEAM_OPTIONS,
                "priority_options": PRIORITY_OPTIONS,
                "language_options": LANGUAGE_OPTIONS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    enc_dst = out_dir / "encoder"
    tok_dst = out_dir / "tokenizer"
    if enc_dst.exists():
        shutil.rmtree(enc_dst)
    if tok_dst.exists():
        shutil.rmtree(tok_dst)
    if cached_dir is not None:
        shutil.copytree(cached_dir / "encoder", enc_dst, symlinks=False)
        shutil.copytree(cached_dir / "tokenizer", tok_dst, symlinks=False)
    else:
        encoder.config.save_pretrained(str(enc_dst))
        tokenizer.save_pretrained(str(tok_dst))

    manifest = {
        "model_version": args.model_version,
        "taxonomy_version": "1.0.0",
        "base_model": "jhu-clsp/mmBERT-base (backbone mmBert)",
        "architecture": "multi-head PyTorch classifier (masked mean pooling)",
        "weights_sha256": weights_sha,
        "trained_at": datetime.now(UTC).isoformat(),
        "train_examples": len(splits["train"]),
        "val_examples": len(splits["val"]),
        "test_examples": len(splits["test"]),
        "train_seconds": train_seconds,
        "temperatures": temperatures,
        "expected_heads": [
            "team",
            "priority",
            "churn_risk",
            "legal_escalation",
            "hostility_abuse",
            "language",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "training_report.json").write_text(
        json.dumps(
            {
                "history": history,
                "temperatures": temperatures,
                "train_seconds": train_seconds,
                "val_ece_team_before": val_uncal["team_ece"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved checkpoint to {out_dir} (sha256={weights_sha[:16]}..., train_s={train_seconds})")


if __name__ == "__main__":
    main()
