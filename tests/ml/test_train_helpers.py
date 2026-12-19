"""Unit tests for EMA, LLRD, ordinal priority loss, and Arabic-safe typo augmentation."""

from __future__ import annotations

import random

import torch
import torch.nn as nn
from ml.train_helpers import (
    ModelEMA,
    augment_ticket_text,
    build_llrd_param_groups,
    ordinal_priority_loss,
)


def test_llrd_groups_cover_all_params_and_increase_lr() -> None:
    class _Mini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.embeddings = nn.Linear(4, 4)
            self.encoder.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])
            self.team_head = nn.Linear(4, 6)

    m = _Mini()
    groups = build_llrd_param_groups(m, base_lr=1e-4, head_lr_mult=3.0, llrd_decay=0.9)
    total_grouped = sum(len(g["params"]) for g in groups)
    total_model = len(list(m.parameters()))
    assert total_grouped == total_model
    lrs = [g["lr"] for g in groups]
    assert lrs[0] < lrs[-1]


def test_ema_converges_and_restores() -> None:
    layer = nn.Linear(4, 4)
    ema = ModelEMA(layer, decay=0.5)
    orig = layer.weight.detach().clone()
    with torch.no_grad():
        layer.weight.add_(1.0)
    ema.update(layer)
    ema.apply_shadow(layer)
    assert not torch.equal(layer.weight, orig)
    ema.restore(layer)
    assert torch.allclose(layer.weight, orig + 1.0)


def test_ordinal_loss_penalizes_p1_vs_p4_more_than_p1_vs_p2() -> None:
    target_p1 = torch.tensor([0])
    logits_p2 = torch.tensor([[0.0, 5.0, 0.0, 0.0]])
    logits_p4 = torch.tensor([[0.0, 0.0, 0.0, 5.0]])
    loss_p2 = ordinal_priority_loss(logits_p2, target_p1)
    loss_p4 = ordinal_priority_loss(logits_p4, target_p1)
    assert float(loss_p4) > float(loss_p2)


def test_augment_preserves_arabic_and_handles_short_text() -> None:
    rng = random.Random(42)
    ar = "مرحباً نحتاج مساعدة فورية"
    assert augment_ticket_text(ar, rng, prob=1.0) == ar
    assert augment_ticket_text("ok", rng, prob=1.0) == "ok"
    fr = "Impossible de créer la facture mensuelle !"
    aug = augment_ticket_text(fr, rng, prob=1.0)
    assert isinstance(aug, str) and len(aug) > 5
