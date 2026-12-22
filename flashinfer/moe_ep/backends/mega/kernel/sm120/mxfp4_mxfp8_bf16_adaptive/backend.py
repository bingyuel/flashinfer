# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""MoE EP integration for adaptive SM120 W4A8 MegaMoE."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ......config import BootstrapConfig, FleetParams
from ......core.kernel.base import MegaKernelBackend
from ......core.kernel.registry import register_mega_kernel
from ......core.kernel.workspace_pool import acquire_collective_workspace
from ......core.validation.common import (
    MoEEpArchError,
    MoEEpConfigError,
    validate_mega_fleet_params,
)
from ......weights import MoEWeightPack
from ..mxfp4_mxfp8_bf16_cake.cake_staging import stage_inputs, validate_forward_inputs
from ..mxfp4_mxfp8_bf16_cake.cake_weights import (
    TransformedCakeMegaWeights,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)
from .config import (
    Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig,
    token_bound,
    validate_shared_inputs,
)
from .workspace import AdaptiveWorkspace

if TYPE_CHECKING:
    from ......tensors import MoEEpTensors

KERNEL_NAME = Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig.kernel_name


@register_mega_kernel(KERNEL_NAME)
class Sm120Mxfp4Mxfp8AdaptiveMegaKernelBackend(MegaKernelBackend):
    supports_output_view = True

    def __init__(self, config: Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig):
        if not isinstance(config, Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig):
            raise TypeError(f"Invalid {KERNEL_NAME} config: {type(config).__name__}")
        super().__init__(config)
        self._kernel_config = config

    @classmethod
    def kernel_name(cls) -> str:
        return KERNEL_NAME

    def validate_init(
        self, bootstrap: BootstrapConfig, fleet_params: FleetParams
    ) -> None:
        config = self._kernel_config
        validate_mega_fleet_params(
            fleet_params,
            bootstrap.world_size,
            intermediate_size=config.intermediate_size,
            top_k=config.top_k,
        )
        if (
            bootstrap.world_size not in (4, 8)
            or fleet_params.num_experts not in (16, 384)
            or fleet_params.token_hidden_size != 5120
        ):
            raise MoEEpConfigError(
                f"{KERNEL_NAME} requires EP4 or EP8, 16 or 384 routed experts and hidden size 5120"
            )
        capacity = fleet_params.max_tokens_per_rank
        if type(capacity) is not int or not 1 <= capacity <= 1 << 24:
            raise MoEEpConfigError(
                "max_tokens_per_rank must be an integer in [1, 2^24]"
            )
        if torch.cuda.is_available() and torch.cuda.get_device_capability() != (12, 0):
            raise MoEEpArchError(f"{KERNEL_NAME} requires compute capability 12.0")

    def preprocess_weights(
        self, weights: MoEWeightPack, fleet_params: FleetParams
    ) -> TransformedCakeMegaWeights:
        transformed = preprocess_mega_weights(
            weights,
            hidden_size=fleet_params.token_hidden_size,
            intermediate_size=self._kernel_config.intermediate_size,
            shared_expert=self._kernel_config.shared_expert,
        )

        # A contiguous slice can still have a misaligned storage offset.
        # Reject it before the first collective, just like a prepacked input.
        self.validate_transformed_weights(transformed, self._ep_bootstrap, fleet_params)
        return transformed

    def validate_transformed_weights(
        self,
        transformed_weights: TransformedCakeMegaWeights,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        validate_transformed_mega_weights(
            transformed_weights,
            hidden_size=fleet_params.token_hidden_size,
            intermediate_size=self._kernel_config.intermediate_size,
            local_experts=fleet_params.num_experts // bootstrap.world_size,
            shared_expert=self._kernel_config.shared_expert,
        )
        device = torch.device("cuda", torch.cuda.current_device())
        for name in ("w1_fp4", "w1_sfb", "w2_fp4", "w2_sfb", "w1_b8", "w2_b8"):
            tensor = getattr(transformed_weights, name)
            if tensor.device != device or tensor.data_ptr() % 16:
                raise MoEEpConfigError(
                    f"{name} must be 16-byte aligned and on {device}"
                )

    def _allocate_workspace(self, fleet_params: FleetParams) -> AdaptiveWorkspace:
        return AdaptiveWorkspace(self._ep_bootstrap, fleet_params, self._kernel_config)

    def prepare_workspace(
        self, bootstrap: BootstrapConfig, fleet_params: FleetParams
    ) -> AdaptiveWorkspace:
        self._ensure_ep_bootstrap(bootstrap)
        # A local pool hit must not skip a window registration that peers enter.
        # Agree on the allocation identity even when this layer reuses storage.
        return acquire_collective_workspace(
            self._workspace_pool_key(fleet_params),
            lambda: self._allocate_workspace(fleet_params),
            signature=(
                fleet_params.num_experts,
                fleet_params.max_tokens_per_rank,
                self._kernel_config,
            ),
            world_size=self.ep_world_size,
            process_group=self.ep_comm_group,
        )

    def _workspace_pool_key(self, fleet_params: FleetParams) -> tuple:
        return (
            KERNEL_NAME,
            torch.cuda.current_device(),
            self.ep_rank,
            self.ep_world_size,
            id(self.ep_comm_group),
            fleet_params.num_experts,
            fleet_params.max_tokens_per_rank,
            self._kernel_config,
        )

    def validate_forward(
        self, t: MoEEpTensors, fleet_params: FleetParams, *, quantize_input: bool
    ) -> None:
        x, ids, probs = t.hidden_states, t.topk_ids, t.topk_weights
        validate_shared_inputs(t)
        if (
            x.ndim != 2
            or x.shape[1] != 5120
            or ids.shape != (x.shape[0], 6)
            or probs.shape != ids.shape
        ):
            raise MoEEpConfigError(
                "adaptive MegaMoE expects [T,5120] activations and [T,6] routing"
            )
        validate_forward_inputs(
            x,
            ids,
            probs,
            fleet_params,
            top_k=self._kernel_config.top_k,
            quantize_input=quantize_input,
            scales=t.scales,
        )
        device = torch.device("cuda", torch.cuda.current_device())
        if (
            x.device != device
            or ids.device != device
            or probs.device != device
            or (not quantize_input and t.scales.device != device)
        ):
            raise MoEEpConfigError(f"adaptive MegaMoE inputs must be on {device}")

    def set_compile_tokens_per_rank(
        self, workspace: AdaptiveWorkspace, compile_tokens_per_rank: int | None
    ) -> None:
        workspace.compile_tokens_per_rank = compile_tokens_per_rank

    def stage_inputs(
        self, t: MoEEpTensors, workspace: AdaptiveWorkspace, *, quantize_input: bool
    ) -> None:
        ws = workspace
        self.validate_forward(t, ws.fleet, quantize_input=quantize_input)
        x = t.hidden_states
        rows = x.shape[0]
        bound = token_bound(t, ws.compile_tokens_per_rank, ws.capacity)
        if bound is None:
            bound = ws.capacity
        # An empty expanded view can keep zero strides. The rank still serves peers.
        if rows == 0:
            ws.staged_rows = 0
            ws.staged_bound = bound
            return
        if quantize_input and x.dtype == torch.bfloat16:
            x = x.contiguous()
            if x.data_ptr() % 16:
                x = x.clone()
            ws.stage_bf16(
                x,
                t.topk_ids.contiguous(),
                t.topk_weights.contiguous(),
                ws.x_fp8,
                ws.x_sf,
                ws.topk_idx,
                ws.topk_weights,
                torch.cuda.current_stream(ws.device).cuda_stream,
            )
        else:
            stage_inputs(
                x,
                t.topk_ids,
                t.topk_weights,
                x_fp8=ws.x_fp8,
                x_sf=ws.x_sf,
                topk_idx_out=ws.topk_idx,
                topk_weights_out=ws.topk_weights,
                quantize_input=quantize_input,
                scales=t.scales,
            )
        # A rejected restage must not change the previous exchange strides.
        ws.staged_rows = rows
        ws.staged_bound = bound

    def workspace_output(self, workspace: AdaptiveWorkspace) -> torch.Tensor:
        return workspace.output

    def compute(
        self,
        workspace: AdaptiveWorkspace,
        transformed_weights: TransformedCakeMegaWeights,
        *,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        ws = workspace
        rows = ws.staged_rows
        out = ws.output[:rows] if output is None else output[:rows]
        if (
            out.device != ws.device
            or out.dtype != torch.bfloat16
            or out.shape != (rows, 5120)
        ):
            raise MoEEpConfigError(
                f"output must hold [{rows},5120] BF16 values on {ws.device}"
            )
        if out.is_contiguous() and out.data_ptr() % 16 == 0:
            ws.launch(transformed_weights, out)
        else:
            ws.launch(transformed_weights, ws.output[:rows])
            out.copy_(ws.output[:rows])
        return out

    def protocol_error(self, workspace: AdaptiveWorkspace) -> int:
        """Read the sticky protocol error. Synchronizes with the device."""
        return int(workspace.counters[workspace.error_index].item())
