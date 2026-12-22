# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Pooled staging buffers and symmetric NCCL window for adaptive MegaMoE."""

from __future__ import annotations

import functools

import torch
import torch.distributed as dist

from ......config import BootstrapConfig, FleetParams
from ......core.selection import Collective
from ..mxfp4_mxfp8_bf16_cake.cake_session import TransportSession, nccl_comm_pointer
from ..mxfp4_mxfp8_bf16_cake.cake_weights import TransformedCakeMegaWeights
from .config import Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig


def _select_schedule(world_size: int, local_experts: int, bound: int) -> int:
    """Choose one wire format on every rank, independent of local rows and routes."""
    if world_size * local_experts == 16:
        small, medium = 128, 512
    elif world_size == 8:
        small, medium = 224, 512
    else:
        small, medium = 512, 960
    if bound <= small:
        return 0
    return 1 if bound <= medium else 2


@functools.cache
def _gin_module():
    from flashinfer.jit.megamoe import gen_megamoe_sm120_adaptive_gin_module

    return gen_megamoe_sm120_adaptive_gin_module().build_and_load()


@functools.cache
def _schedule(
    world_size: int,
    local_experts: int,
    capacity: int,
    limit: int,
    gin_type: int,
    choice: int,
):
    from flashinfer.jit.megamoe import gen_megamoe_sm120_adaptive_module

    return gen_megamoe_sm120_adaptive_module(
        world_size, local_experts, capacity, limit, gin_type, choice
    ).build_and_load()


class AdaptiveWorkspace:
    def __init__(
        self,
        bootstrap: BootstrapConfig,
        fleet: FleetParams,
        config: Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig,
    ):
        from flashinfer.moe_ep.shims.sm120.cake_mxfp4.cake_jit import (
            load_cake_sm120_megamoe_module,
        )

        collective = Collective(bootstrap)
        if bootstrap.world_size != collective.world:
            raise ValueError("Bootstrap world size must match the EP process group")
        self.rank, self.group = collective.rank, collective.group
        self.world_size = collective.world
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.fleet = fleet
        self.capacity = fleet.max_tokens_per_rank
        self.local_experts = fleet.num_experts // self.world_size
        self.staged_rows = 0
        self.staged_bound = self.capacity
        self.compile_tokens_per_rank: int | None = None

        # Initialize ProcessGroupNCCL before querying the actual communicator.
        dist.barrier(group=self.group)

        def transport():
            comm = nccl_comm_pointer(self.group)
            binding = load_cake_sm120_megamoe_module(device=self.device)
            gin = _gin_module().gin_type(comm, self.world_size)
            if gin not in (2, 3, 4):
                raise RuntimeError(
                    "adaptive MegaMoE requires an NCCL GIN-capable communicator"
                )
            return binding, comm, gin

        binding, comm, gin = collective.prepare(transport)
        collective.agree(gin, "adaptive MegaMoE GIN backend")
        # Complete local preparation on all ranks before collective window registration.
        size = collective.prepare(lambda: self._prepare(config.swiglu_limit, gin))
        with torch.device("cpu"):
            self.session = TransportSession(
                binding,
                group=self.group,
                comm_pointer=comm,
                rank=self.rank,
                world_size=self.world_size,
                device=self.device,
                windows=[("exchange", size)],
                gin_context_count=self.world_size - 1,
                gin_signal_count=17,
                gin_world_barrier_count=0,
                gin_strong_signals_required=True,
            )
        # NCCL may grant fewer contexts than requested. Reject the session
        # collectively before any rank starts polling the per-peer signals.
        provisioned = collective.gather(
            (
                self.session.gin_type,
                self.session.gin_context_count,
                self.session.gin_signal_count,
            )
        )
        if any(
            backend != gin or contexts < self.world_size - 1 or signals < 17
            for backend, contexts, signals in provisioned
        ):
            self.session.close()
            raise RuntimeError(
                f"adaptive MegaMoE needs GIN type {gin}, {self.world_size - 1} contexts "
                f"and 17 signals per rank, got {provisioned}"
            )

        self.window_handle = self.session.window_handle("exchange")
        self.window_pointer = self.session.window_pointer("exchange")
        self.window_bytes = size

    def _prepare(self, limit: int, gin: int) -> int:
        cap, local = self.capacity, self.local_experts
        modules = [
            _schedule(self.world_size, local, cap, limit, gin, choice)
            for choice in range(3)
        ]
        self.kernels = [(module, module.prepare()) for module in modules]
        self.stage_bf16 = modules[0].stage
        self.choice_index = modules[0].choice_index()
        self.error_index = modules[0].error_index()
        scratch = max(
            m.workspace_size(self.world_size, local, cap, False) for m in modules
        )
        self.scratch = torch.zeros(scratch, dtype=torch.uint8, device=self.device)
        self.counters = torch.zeros(
            max(m.counter_size() for m in modules),
            dtype=torch.int32,
            device=self.device,
        )
        self.x_fp8 = torch.empty((cap, 5120), dtype=torch.uint8, device=self.device)
        self.x_sf = torch.empty((cap, 160), dtype=torch.uint8, device=self.device)
        self.topk_idx = torch.empty((cap, 6), dtype=torch.int64, device=self.device)
        self.topk_weights = torch.empty(
            (cap, 6), dtype=torch.float32, device=self.device
        )
        self.output = torch.empty((cap, 5120), dtype=torch.bfloat16, device=self.device)
        return max(m.workspace_size(self.world_size, local, cap, True) for m in modules)

    def launch(self, weights: TransformedCakeMegaWeights, out: torch.Tensor) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        # Local row counts can differ, including zero. Only a common bound can
        # choose a compatible exchange layout without a per-call collective.
        bound = self.staged_bound
        choice = _select_schedule(self.world_size, self.local_experts, bound)
        module, grid = self.kernels[choice]
        module.launch(
            grid,
            self.rank,
            self.world_size,
            self.local_experts,
            self.session.dev_comm,
            self.window_handle,
            self.window_pointer,
            self.window_bytes,
            self.capacity,
            self.scratch,
            self.counters,
            self.x_fp8,
            self.x_sf,
            self.topk_idx,
            self.topk_weights,
            weights.w1_fp4,
            weights.w1_sfb,
            weights.w2_fp4,
            weights.w2_sfb,
            weights.w1_b8,
            weights.w2_b8,
            weights.has_shared_expert,
            out,
            max(1, bound),
            stream,
        )

    def choice(self) -> int:
        """Read the most recent schedule index. Synchronizes with the device."""
        return int(self.counters[self.choice_index].item())

    def destroy(self) -> None:
        self.session.close()
        self.scratch = self.counters = None
        self.x_fp8 = self.x_sf = self.topk_idx = self.topk_weights = self.output = None
