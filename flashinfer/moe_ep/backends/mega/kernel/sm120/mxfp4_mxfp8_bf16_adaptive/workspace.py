# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Pooled staging buffers and symmetric exchange window for adaptive MegaMoE."""

from __future__ import annotations

import functools

import torch
import torch.distributed as dist

from ......config import BootstrapConfig, FleetParams
from ......core.selection import Collective
from ..mxfp4_mxfp8_bf16_cake.cake_session import TransportSession
from ..mxfp4_mxfp8_bf16_cake.cake_weights import TransformedCakeMegaWeights
from .config import Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig


def _select_schedule(
    world_size: int, local_experts: int, bound: int, top_k: int = 6
) -> int:
    """Pick a common wire format from the estimated work, never the live routes."""
    # L = B * P * k / E = B * k / local_experts. Compare before division
    # so a fractional row above a cutoff switches schedules on every rank.
    routes = bound * top_k
    # Cold-L2 compute_staged measurements in benchmarks/results/sm120_adaptive_w4a8.md.
    # With few experts, keeping more independent M32 tiles helps even when
    # they are full. Cap this extension by both per-expert and per-rank work.
    if world_size == 8:
        small_rows, dense_rows, small_routes = 34, 144, 1344
    else:
        small_rows, dense_rows, small_routes = 30, 192, 1024
    if routes <= small_rows * local_experts or (
        routes <= small_routes and routes <= dense_rows * local_experts
    ):
        return 0

    # EP8 already compresses returns at 64/64. With little expert
    # parallelism, merging FC2 tiles can cost more than it saves.
    medium_routes = 62 * local_experts
    if local_experts <= 8:
        medium_routes = 12_288 if world_size == 8 else 1920
    return 1 if routes <= medium_routes else 2


@functools.cache
def _gin_module():
    from flashinfer.jit.megamoe import gen_megamoe_sm120_adaptive_gin_module

    return gen_megamoe_sm120_adaptive_gin_module().build_and_load()


def _nccl_comm_pointer(group: dist.ProcessGroup) -> int:
    """Read the initialized communicator after checking the NCCL Device API version."""
    backend = group._get_backend(torch.device("cuda"))
    if not hasattr(backend, "_comm_ptr"):
        raise RuntimeError("SM120 MegaMoE requires ProcessGroupNCCL with _comm_ptr")
    if hasattr(backend, "get_runtime_nccl_version"):
        version = tuple(int(v) for v in backend.get_runtime_nccl_version())
    else:
        from ......core.validation.common import _installed_nccl_version

        version = _installed_nccl_version()
    if version != (2, 30, 7):
        raise RuntimeError(f"SM120 MegaMoE requires NCCL 2.30.7, found {version}")
    pointer = int(backend._comm_ptr())
    if pointer <= 0:
        raise RuntimeError("ProcessGroupNCCL returned a null communicator pointer")
    return pointer


@functools.cache
def _schedule(
    world_size: int,
    local_experts: int,
    capacity: int,
    limit: int,
    gin_type: int,
    choice: int,
    peer_writes: bool,
):
    from flashinfer.jit.megamoe import gen_megamoe_sm120_adaptive_module

    return gen_megamoe_sm120_adaptive_module(
        world_size, local_experts, capacity, limit, gin_type, choice, peer_writes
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
        self.top_k = config.top_k
        self.transport = config.transport
        self.peer_ptrs = None
        self.session = None
        self._symm_handle = self._buffer = None
        self.staged_rows = 0
        self.staged_bound = self.capacity
        self.compile_tokens_per_rank: int | None = None

        # Initialize ProcessGroupNCCL before querying the actual communicator.
        dist.barrier(group=self.group)

        if self.transport == "p2p":
            self._init_p2p(collective, config.swiglu_limit)
            return

        def transport():
            comm = _nccl_comm_pointer(self.group)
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
        required_contexts = self.world_size - 1
        required_signals = 17
        with torch.device("cpu"):
            self.session = TransportSession(
                binding,
                group=self.group,
                comm_pointer=comm,
                rank=self.rank,
                world_size=self.world_size,
                device=self.device,
                windows=[("exchange", size)],
                gin_context_count=required_contexts,
                gin_signal_count=required_signals,
                gin_world_barrier_count=0,
                gin_strong_signals_required=True,
            )

        def check_gin_resources():
            # The native session reports the resources NCCL actually granted.
            props = torch.empty(8, dtype=torch.int64, device="cpu")
            binding.transport_session_properties(self.session.handle, props)
            backend, contexts, signals = int(props[2]), int(props[4]), int(props[5])
            if (
                backend != gin
                or contexts < required_contexts
                or signals < required_signals
            ):
                raise RuntimeError(
                    f"adaptive MegaMoE needs GIN type {gin}, {required_contexts} "
                    f"contexts and {required_signals} signals per rank, got type "
                    f"{backend}, {contexts} contexts and {signals} signals"
                )

        try:
            # Every rank must release the session if any peer cannot use it.
            collective.prepare(check_gin_resources)
        except Exception:
            self.session.close()
            raise

        self.window_handle = self.session.window_handle("exchange")
        self.window_pointer = self.session.window_pointer("exchange")
        self.window_bytes = size
        self.dev_comm = self.session.dev_comm
        if self.transport == "hybrid":
            try:
                peers = self.session.peer_pointers("exchange")
                collective.prepare(lambda: self.session.zero_window("exchange"))
                self._init_peers(collective, peers)
            except Exception:
                self.session.close()
                raise

    def _init_p2p(self, collective: Collective, limit: int) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        # Reuse the peer-capable GDAKI build. With every peer mapped the
        # kernel never touches a GIN communicator or a registered window.
        size = collective.prepare(lambda: self._prepare(limit, 3))
        buffer = collective.prepare(
            lambda: symm_mem.empty(size, dtype=torch.uint8, device=self.device)
        )
        handle = symm_mem.rendezvous(buffer, group=self.group)
        self._buffer, self._symm_handle = buffer, handle
        self.window_handle = self.dev_comm = 0
        self.window_pointer = buffer.data_ptr()
        self.window_bytes = size
        # PeerFlags occupies the first 256 bytes in every peer-capable layout.
        buffer[:256].zero_()
        self._init_peers(collective, list(handle.buffer_ptrs))

    def _init_peers(self, collective: Collective, peers: list[int]) -> None:
        # A zero remote address means GIN on both sides of that edge.
        mapped = collective.gather(tuple(map(bool, peers)))
        if any(len(row) != self.world_size for row in mapped):
            raise RuntimeError("Expected one peer address per EP rank")
        for src, row in enumerate(mapped):
            for dst, direct in enumerate(row):
                if src == dst:
                    continue
                if not direct and self.transport == "p2p":
                    raise RuntimeError(f"Missing PCIe peer mapping {src} -> {dst}")
                if direct != mapped[dst][src]:
                    raise RuntimeError(f"Asymmetric peer mapping {src} <-> {dst}")
        self.peer_ptrs = collective.prepare(
            lambda: torch.tensor(peers, device=self.device, dtype=torch.int64)
        )
        # No writer may publish its first epoch before all flags are clear.
        torch.cuda.current_stream(self.device).synchronize()
        dist.barrier(group=self.group)

    def _prepare(self, limit: int, gin: int) -> int:
        cap, local = self.capacity, self.local_experts
        modules = [
            _schedule(
                self.world_size, local, cap, limit, gin, choice, self.transport != "nic"
            )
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
        choice = _select_schedule(
            self.world_size, self.local_experts, bound, self.top_k
        )
        module, grid = self.kernels[choice]
        module.launch(
            grid,
            self.rank,
            self.world_size,
            self.local_experts,
            self.dev_comm,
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
            *((self.peer_ptrs,) if self.peer_ptrs is not None else ()),
        )

    def choice(self) -> int:
        """Read the most recent schedule index. Synchronizes with the device."""
        return int(self.counters[self.choice_index].item())

    def destroy(self) -> None:
        if self.session is not None:
            self.session.close()
        elif self._symm_handle is not None and dist.is_initialized():
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
        self._symm_handle = self._buffer = self.peer_ptrs = None
        self.scratch = self.counters = None
        self.x_fp8 = self.x_sf = self.topk_idx = self.topk_weights = self.output = None
