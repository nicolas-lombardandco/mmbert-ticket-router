"""Reusable training utilities: EMA, LLRD, ordinal priority loss, and Arabic-safe typo augmentation."""

from __future__ import annotations

import random
import re
import unicodedata
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmBert_router.infra.model_arch import PRIORITY_WEIGHTS

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LAYER_IDX_RE = re.compile(r"\.(?:layers|layer)\.(\d+)\.")


def _strip_accents_latin(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def augment_ticket_text(text: str, rng: random.Random, *, prob: float = 0.20) -> str:
    """Apply realistic mobile typo/accent perturbations on Latin scripts only (never Arabic)."""
    if not text or len(text) < 8 or _ARABIC_RE.search(text):
        return text
    if rng.random() > prob:
        return text

    choice = rng.choice(("transpose", "strip_accents", "lowercase", "drop_punct"))
    if choice == "strip_accents":
        return _strip_accents_latin(text)
    if choice == "lowercase":
        return text.lower()
    if choice == "drop_punct":
        return text.rstrip(" .!?…") or text

    # Transpose two adjacent letters in a single Latin word of length >= 5
    words = text.split()
    candidates = [
        i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha() and w.isascii()
    ]
    if not candidates:
        return text
    idx = rng.choice(candidates)
    w = words[idx]
    pos = rng.randint(1, len(w) - 3)
    words[idx] = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
    return " ".join(words)


class ModelEMA:
    """Exponential Moving Average of trainable parameters with safe swap for validation."""

    def __init__(self, model: nn.Module, *, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self._backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow:
                self.shadow[name] = param.detach().clone()
            else:
                self.shadow[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    def apply_shadow(self, model: nn.Module) -> None:
        self._backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(param.device))

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name].to(param.device))
        self._backup = {}


def build_llrd_param_groups(
    model: nn.Module,
    *,
    base_lr: float = 2.5e-5,
    head_lr_mult: float = 3.0,
    llrd_decay: float = 0.90,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build layer-wise learning rate decay parameter groups covering 100% of parameters."""
    # Detect highest encoder layer index dynamically (21 for 22-layer mmBERT-base)
    max_layer = 0
    for name, _ in model.named_parameters():
        m = _LAYER_IDX_RE.search(name)
        if m:
            max_layer = max(max_layer, int(m.group(1)))

    no_decay = ("bias", "norm", "LayerNorm", "layer_weights")
    grouped: dict[tuple[float, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        if not name.startswith("encoder."):
            lr = base_lr * head_lr_mult
        elif "embeddings" in name:
            lr = base_lr * (llrd_decay ** (max_layer + 2))
        else:
            m = _LAYER_IDX_RE.search(name)
            if m:
                layer_idx = int(m.group(1))
                lr = base_lr * (llrd_decay ** (max_layer - layer_idx))
            else:
                lr = base_lr

        key = (round(lr, 12), wd)
        grouped.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1]))
    ]


def ordinal_priority_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ce_weights: torch.Tensor | None = None,
    smooth_l1_weight: float = 0.5,
) -> torch.Tensor:
    """Combine CrossEntropy with SmoothL1 on expected ordinal priority score (P1=0.92..P4=0.15)."""
    ce = F.cross_entropy(logits, targets, weight=ce_weights, label_smoothing=0.03)
    probs = torch.softmax(logits.float(), dim=-1)
    score_table = torch.tensor(PRIORITY_WEIGHTS, dtype=torch.float32, device=logits.device)
    expected_score = (probs * score_table).sum(dim=-1)
    target_score = score_table[targets]
    reg = F.smooth_l1_loss(expected_score, target_score)
    return ce + smooth_l1_weight * reg
