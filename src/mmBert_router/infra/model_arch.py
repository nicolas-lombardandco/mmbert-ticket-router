"""Unified versioned PyTorch architecture shared by training and CPU inference.

Supports:
- v1_linear: backward-compatible single-layer masked mean pooling + 4 linear heads.
- v2_mlp_wpool: Weighted Layer Pooling (last N hidden states) + Task-Specific MLP
  bottleneck + Multi-Sample Dropout (training only; identity single pass in eval).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

ARCH_V1_LINEAR = "v1_linear"
ARCH_V2_MLP_WPOOL = "v2_mlp_wpool"
SUPPORTED_ARCHITECTURES = frozenset({ARCH_V1_LINEAR, ARCH_V2_MLP_WPOOL})

NUM_TEAMS = 6
NUM_PRIORITIES = 4
NUM_FLAGS = 3
NUM_LANGUAGES = 4

# Canonical ordinal priority weights shared by training, evaluation, and CPU runtime
PRIORITY_WEIGHTS: tuple[float, float, float, float] = (0.92, 0.68, 0.42, 0.15)


class _TaskMlpHead(nn.Module):
    """LayerNorm -> Linear -> GELU -> Multi-Sample Dropout (train) -> Linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        hidden_dim: int = 256,
        dropout_rates: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30),
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.act = nn.GELU()
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in dropout_rates])
        self.fc2 = nn.Linear(hidden_dim, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        if self.training:
            # Multi-Sample Dropout averaged across branches (reduces variance & overfitting)
            logits_sum: torch.Tensor = self.fc2(self.dropouts[0](h))
            for drop in self.dropouts[1:]:
                logits_sum = logits_sum + self.fc2(drop(h))
            return logits_sum / float(len(self.dropouts))
        # Eval mode: single deterministic linear pass (zero overhead on CPU)
        out: torch.Tensor = self.fc2(h)
        return out


class MultiHeadRouterModel(nn.Module):
    """Single source-of-truth multi-head router built on top of mmBERT-base."""

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        *,
        arch_version: str = ARCH_V2_MLP_WPOOL,
        pool_last_n_layers: int = 4,
        head_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if arch_version not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported arch_version={arch_version!r}. "
                f"Expected one of {sorted(SUPPORTED_ARCHITECTURES)}."
            )
        if pool_last_n_layers < 1:
            raise ValueError(f"pool_last_n_layers must be >= 1, got {pool_last_n_layers}.")
        if head_hidden_dim < 16:
            raise ValueError(f"head_hidden_dim must be >= 16, got {head_hidden_dim}.")

        self.encoder = encoder
        self.arch_version = arch_version
        self.pool_last_n_layers = pool_last_n_layers
        self.head_hidden_dim = head_hidden_dim

        if arch_version == ARCH_V1_LINEAR:
            self.dropout: nn.Module = nn.Dropout(0.15)
            self.team_head: nn.Module = nn.Linear(hidden_size, NUM_TEAMS)
            self.priority_head: nn.Module = nn.Linear(hidden_size, NUM_PRIORITIES)
            self.flag_head: nn.Module = nn.Linear(hidden_size, NUM_FLAGS)
            self.lang_head: nn.Module = nn.Linear(hidden_size, NUM_LANGUAGES)
            self.layer_weights: nn.Parameter | None = None
        else:
            self.layer_weights = nn.Parameter(torch.zeros(pool_last_n_layers))
            self.dropout = nn.Identity()
            self.team_head = _TaskMlpHead(hidden_size, NUM_TEAMS, hidden_dim=head_hidden_dim)
            self.priority_head = _TaskMlpHead(
                hidden_size, NUM_PRIORITIES, hidden_dim=head_hidden_dim
            )
            self.flag_head = _TaskMlpHead(hidden_size, NUM_FLAGS, hidden_dim=head_hidden_dim)
            self.lang_head = _TaskMlpHead(hidden_size, NUM_LANGUAGES, hidden_dim=head_hidden_dim)

    def _masked_mean(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
        return (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.arch_version == ARCH_V1_LINEAR:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = self._masked_mean(outputs.last_hidden_state, attention_mask)
            x = self.dropout(pooled)
        else:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden_states = outputs.hidden_states
            n = min(self.pool_last_n_layers, len(hidden_states))
            selected = torch.stack(hidden_states[-n:], dim=0)  # [N, B, T, H]
            assert self.layer_weights is not None
            norm_w = torch.softmax(self.layer_weights[:n], dim=0).view(n, 1, 1, 1)
            weighted = (selected.float() * norm_w).sum(dim=0)  # [B, T, H]
            x = self._masked_mean(weighted, attention_mask)

        return {
            "team": self.team_head(x),
            "priority": self.priority_head(x),
            "flags": self.flag_head(x),
            "lang": self.lang_head(x),
        }


def build_model_from_head_config(
    encoder: nn.Module,
    head_config: dict[str, Any],
) -> MultiHeadRouterModel:
    """Instantiate MultiHeadRouterModel safely from a persisted head_config.json."""
    arch_version = str(head_config.get("arch_version", ARCH_V1_LINEAR))
    pool_n = int(head_config.get("pool_last_n_layers", 4))
    head_dim = int(head_config.get("head_hidden_dim", 256))
    hidden_size = int(head_config["hidden_size"])
    return MultiHeadRouterModel(
        encoder,
        hidden_size,
        arch_version=arch_version,
        pool_last_n_layers=pool_n,
        head_hidden_dim=head_dim,
    )
