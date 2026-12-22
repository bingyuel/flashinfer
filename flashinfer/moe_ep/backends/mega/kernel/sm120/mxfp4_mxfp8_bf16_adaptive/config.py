# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""SM120 adaptive MegaMoE configuration."""

from dataclasses import dataclass, field

from ......core.validation.common import MoEEpConfigError
from ......tensors import MoEEpTensors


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

    Requires four or eight SM120 GPUs with NCCL GIN, 16 or 384 routed experts, hidden
    width 5120, intermediate width 2304 and six routes per token. Set
    `shared_expert="fp8_in_kernel"` for one additional local MXFP8 expert.
    `swiglu_limit=0` disables clamping.
    """

    intermediate_size: int
    top_k: int
    swiglu_limit: int = 10
    shared_expert: str | None = None
    kernel_name: str = field(default="sm120_mxfp4_mxfp8_bf16_adaptive", init=False)

    def __post_init__(self) -> None:
        if self.intermediate_size != 2304 or self.top_k != 6:
            raise ValueError(
                "SM120 adaptive MegaMoE requires intermediate_size=2304 and top_k=6"
            )
        if self.shared_expert not in (None, "fp8_in_kernel"):
            raise ValueError("shared_expert must be None or 'fp8_in_kernel'")
        if type(self.swiglu_limit) is not int or not 0 <= self.swiglu_limit < 2**31:
            raise ValueError("swiglu_limit must be a nonnegative int32")
