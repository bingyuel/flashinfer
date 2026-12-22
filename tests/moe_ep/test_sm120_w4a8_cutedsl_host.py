"""Host-side contracts for the SM120 MXFP4 x MXFP8 MegaMoE backend."""

from __future__ import annotations

import torch

from flashinfer.moe_ep import BootstrapConfig, FleetParams
from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cutedsl import (
    Sm120Mxfp4Mxfp8CutedslMegaKernelBackend,
    Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
)
from flashinfer.moe_ep.shims.sm120.split_cutedsl.weights import (
    FP4_DTYPE,
    SCALE_DTYPE,
    interleave_gate_up_8,
    to_blocked,
    transform_prequantized_weights,
)


def test_config_uses_post_swiglu_intermediate() -> None:
    config = Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=2048,
        top_k=6,
    )
    assert config.intermediate_size == 2048
    assert config.kernel_name == "sm120_mxfp4_mxfp8_bf16_cutedsl"


def test_gate_up_interleave_is_grouped_in_eight_rows() -> None:
    rows = torch.arange(32, dtype=torch.int64).view(1, 32, 1)
    actual = interleave_gate_up_8(rows, full_width=32).flatten().tolist()
    assert actual == list(range(0, 8)) + list(range(16, 24)) + list(
        range(8, 16)
    ) + list(range(24, 32))


def test_scale_swizzle_preserves_all_bytes() -> None:
    scale = torch.arange(128 * 4, dtype=torch.int64).view(128, 4)
    blocked = to_blocked(scale)
    assert blocked.numel() == scale.numel()
    assert torch.equal(torch.sort(blocked).values, torch.sort(scale.flatten()).values)


def test_prequantized_weight_layout_preserves_packed_bytes() -> None:
    # A strided down projection and unaligned scale planes both require copies.
    hidden, intermediate = 96, 64
    w13 = torch.randint(256, (2, 128, 48), dtype=torch.uint8)
    w2 = torch.randint(256, (2, 96, 64), dtype=torch.uint8)[:, :, ::2]
    s13 = torch.randint(256, (2, 128, 3), dtype=torch.uint8)
    s2 = torch.randint(256, (2, 96, 2), dtype=torch.uint8)
    (up, up_scale), (down, down_scale) = transform_prequantized_weights(
        w13.view(FP4_DTYPE),
        w2.view(FP4_DTYPE),
        s13.view(SCALE_DTYPE),
        s2.view(SCALE_DTYPE),
        hidden=hidden,
        intermediate=intermediate,
    )
    assert up.dtype == down.dtype == FP4_DTYPE
    assert up_scale.dtype == down_scale.dtype == SCALE_DTYPE
    order = torch.arange(128).view(2, 8, 8).transpose(0, 1).flatten()
    assert torch.equal(up.view(torch.uint8), w13[:, order])
    assert down.is_contiguous() and torch.equal(down.view(torch.uint8), w2)
    for actual, raw in ((up_scale, s13[:, order]), (down_scale, s2)):
        expected = torch.stack([to_blocked(scale) for scale in raw])
        assert torch.equal(actual.view(torch.uint8), expected)


def test_workspace_pool_key_covers_geometry(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    fleet = FleetParams(
        num_experts=256,
        max_tokens_per_rank=8192,
        token_hidden_size=4096,
    )

    def key(*, intermediate: int = 4096, top_k: int = 6):
        backend = Sm120Mxfp4Mxfp8CutedslMegaKernelBackend(
            Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=intermediate,
                top_k=top_k,
            )
        )
        backend.bind_ep_bootstrap(
            BootstrapConfig(
                world_size=4,
                rank=1,
                auto_bootstrap=False,
            )
        )
        return backend._workspace_pool_key(fleet)

    assert key() == key()
    assert key(intermediate=2048) != key()
    assert key(top_k=8) != key()
