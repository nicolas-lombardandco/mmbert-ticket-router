"""Unit tests for unified MultiHeadRouterModel (v1_linear and v2_mlp_wpool)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mmBert_router.infra.model_arch import (
    ARCH_V1_LINEAR,
    ARCH_V2_MLP_WPOOL,
    MultiHeadRouterModel,
    build_model_from_head_config,
)


class _DummyEncoder(nn.Module):
    def __init__(self, hidden_size: int = 32, num_layers: int = 6) -> None:
        super().__init__()
        self.proj = nn.Embedding(100, hidden_size)
        self.num_layers = num_layers

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        _ = attention_mask
        h = self.proj(input_ids)
        if output_hidden_states:
            return SimpleNamespace(
                last_hidden_state=h,
                hidden_states=tuple(h + 0.01 * i for i in range(self.num_layers)),
            )
        return SimpleNamespace(last_hidden_state=h)


def test_v2_mlp_wpool_shapes_and_deterministic_eval() -> None:
    enc = _DummyEncoder(hidden_size=32, num_layers=6)
    model = MultiHeadRouterModel(
        enc, 32, arch_version=ARCH_V2_MLP_WPOOL, pool_last_n_layers=4, head_hidden_dim=16
    )
    model.eval()
    ids = torch.randint(0, 50, (3, 10))
    mask = torch.ones((3, 10), dtype=torch.long)

    with torch.inference_mode():
        o1 = model(ids, mask)
        o2 = model(ids, mask)

    assert o1["team"].shape == (3, 6)
    assert o1["priority"].shape == (3, 4)
    assert o1["flags"].shape == (3, 3)
    assert o1["lang"].shape == (3, 4)
    for k in o1:
        assert torch.equal(o1[k], o2[k])


def test_arch_validation_and_mismatch_detection() -> None:
    enc = _DummyEncoder(hidden_size=32)
    with pytest.raises(ValueError, match="Unsupported arch_version"):
        build_model_from_head_config(enc, {"hidden_size": 32, "arch_version": "unknown"})

    with pytest.raises(ValueError, match="pool_last_n_layers"):
        MultiHeadRouterModel(enc, 32, pool_last_n_layers=0)

    v1 = MultiHeadRouterModel(enc, 32, arch_version=ARCH_V1_LINEAR)
    v2 = MultiHeadRouterModel(enc, 32, arch_version=ARCH_V2_MLP_WPOOL, head_hidden_dim=16)
    with pytest.raises(RuntimeError):
        v2.load_state_dict(v1.state_dict(), strict=True)
