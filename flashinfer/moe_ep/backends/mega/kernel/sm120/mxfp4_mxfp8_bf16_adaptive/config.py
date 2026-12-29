# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""SM120 adaptive MegaMoE configuration."""

from dataclasses import dataclass, field

from ......core.validation.common import MoEEpConfigError
from ......tensors import MoEEpTensors


def validate_experts(world_size: int, local_experts: int) -> None:
    """The low byte of each route record encodes the rank-local expert ID."""
    if (
        type(world_size) is not int
        or world_size not in (4, 8)
        or type(local_experts) is not int
        or world_size * local_experts < 6
        or local_experts > 256
    ):
        raise MoEEpConfigError(
            "SM120 adaptive MegaMoE requires EP4 or EP8, at least 6 routed "
            "experts globally and at most 256 per rank"
        )


def validate_shared_inputs(t: MoEEpTensors) -> None:
    if t.shared_hidden_states is not None or t.shared_scales is not None:
        raise MoEEpConfigError(
            "adaptive MegaMoE uses the routed activations for the shared expert"
        )


def token_bound(
    t: MoEEpTensors, compile_tokens_per_rank: int | None, capacity: int
) -> int | None:
    """Resolve an explicit EP bucket before applying the layer's fallback."""
    bound, name = compile_tokens_per_rank, "compile_tokens_per_rank"
    if bound is None:
        bound, name = t.runtime_max_tokens_per_rank, "runtime_max_tokens_per_rank"
    if bound is None:
        return None
    if type(bound) is not int:
        raise MoEEpConfigError(f"{name} must be a Python integer")
    if not t.num_tokens <= bound <= capacity:
        raise MoEEpConfigError(
            f"{name}={bound} must be in [{t.num_tokens}, {capacity}]"
        )
    return bound


@dataclass(frozen=True)
class Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig:
    """Select tile sizes and lossless return compression using a common token bound.

    All ranks must agree on the bound. Staged calls prefer `compile_tokens_per_rank`,
    then `runtime_max_tokens_per_rank` on the inputs, then workspace capacity.
    CUDA graphs keep the captured schedule even as expert IDs change.

    Requires four or eight SM120 GPUs, hidden width 5120,
    intermediate width 2304 and six routes per token. Distribute at least
    six routed experts evenly across ranks, with at most 256 per rank. Set
    `shared_expert="fp8_in_kernel"` for one additional local MXFP8 expert.
    `swiglu_limit=0` disables clamping.

    `transport="nic"` uses NCCL GIN for every remote rank. `"p2p"`
    requires direct PCIe peer access between every pair on one host.
    `"hybrid"` uses direct stores for NCCL load/store peers and GIN for
    the other ranks. All three modes retain the same tile selector.

    To select this backend for a :class:`~flashinfer.moe_ep.MoEEpLayer`, pass::

        backend = MegaConfig(
            megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig(
                intermediate_size=2304, top_k=6
            ),
            quantize_input=True,
            preprocess_weights=True,
        )
    """

    intermediate_size: int
    top_k: int
    swiglu_limit: int = 10
    shared_expert: str | None = None
    transport: str = "nic"
    kernel_name: str = field(default="sm120_mxfp4_mxfp8_bf16_adaptive", init=False)

    def __post_init__(self) -> None:
        if self.transport not in ("nic", "p2p", "hybrid"):
            raise ValueError("transport must be 'nic', 'p2p' or 'hybrid'")
        if self.intermediate_size != 2304 or self.top_k != 6:
            raise ValueError(
                "SM120 adaptive MegaMoE requires intermediate_size=2304 and top_k=6"
            )
        if self.shared_expert not in (None, "fp8_in_kernel"):
            raise ValueError("shared_expert must be None or 'fp8_in_kernel'")
        if type(self.swiglu_limit) is not int or not 0 <= self.swiglu_limit < 2**31:
            raise ValueError("swiglu_limit must be a nonnegative int32")
