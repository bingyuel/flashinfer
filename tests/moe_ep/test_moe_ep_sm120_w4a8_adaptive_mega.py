# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""SM120 MXFP4 × MXFP8 adaptive MegaMoE on four or eight GIN-connected GPUs.

    FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 torchrun --standalone --nproc_per_node=4 \
        -m pytest -q tests/moe_ep/test_moe_ep_sm120_w4a8_adaptive_mega.py

Use --nproc_per_node=8 for the EP8 cases.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from tests.comm.test_helpers.distributed import gpu_cases
from tests.moe_ep.test_moe_ep_sm120_w4a8_cake_mega import (
    Oracle,
    Shape,
    check_close,
    decode_fp4,
    init_distributed,
    local_weights,
    make_inputs,
)

E16 = Shape("e16", 5120, 2304, 16, 6)
E384 = Shape("e384", 5120, 2304, 384, 6)


def _config(**overrides):
    from flashinfer.moe_ep import Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig

    params = dict(intermediate_size=2304, top_k=6, swiglu_limit=10)
    return Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig(**(params | overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"intermediate_size": 2048},
        {"top_k": 8},
        {"swiglu_limit": -1},
        {"swiglu_limit": True},
        {"shared_expert": "bf16"},
    ],
)
def test_reject_unsupported_config(overrides):
    with pytest.raises(ValueError):
        _config(**overrides)


@pytest.mark.parametrize(
    "world,experts,hidden",
    [(2, 384, 5120), (4, 256, 5120), (4, 384, 4096)],
)
def test_reject_unsupported_fleet(monkeypatch, world, experts, hidden):
    from flashinfer.moe_ep import BootstrapConfig, FleetParams, MoEEpConfigError
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    # Validate geometry independently of the machine running this test.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kernel = create_mega_kernel(_config())
    bootstrap = BootstrapConfig(world_size=world, rank=0)
    fleet = FleetParams(
        num_experts=experts, token_hidden_size=hidden, max_tokens_per_rank=8192
    )
    with pytest.raises(MoEEpConfigError):
        kernel.validate_init(bootstrap, fleet)


@pytest.mark.parametrize("experts", [384, 16])
def test_accept_ep8_fleet(monkeypatch, experts):
    from flashinfer.moe_ep import BootstrapConfig, FleetParams
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kernel = create_mega_kernel(_config())
    bootstrap = BootstrapConfig(world_size=8, rank=7)
    fleet = FleetParams(
        num_experts=experts, token_hidden_size=5120, max_tokens_per_rank=8192
    )
    kernel.validate_init(bootstrap, fleet)


def test_nccl_communicator_version(monkeypatch):
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.cake_session import (
        nccl_comm_pointer,
    )
    from flashinfer.moe_ep.core.validation import common

    backend = SimpleNamespace(_comm_ptr=lambda: 123)
    group = SimpleNamespace(_get_backend=lambda _: backend)
    monkeypatch.setattr(common, "_installed_nccl_version", lambda: (2, 30, 7))
    assert nccl_comm_pointer(group) == 123
    backend.get_runtime_nccl_version = lambda: (2, 30, 6)
    with pytest.raises(RuntimeError, match="requires NCCL"):
        nccl_comm_pointer(group)
    backend.get_runtime_nccl_version = lambda: (2, 30, 7)
    backend._comm_ptr = lambda: 0
    with pytest.raises(RuntimeError, match="null communicator"):
        nccl_comm_pointer(group)


@pytest.mark.parametrize("limit,expected", [(10, 10.0), (0, float("inf"))])
def test_nosync_reuses_adaptive_weights_and_limit(limit, expected):
    from flashinfer.moe_ep import MegaConfig
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync.weights import (
        shared_fp4,
    )
    from flashinfer.moe_ep.modes.nosync_layer import _configured_swiglu_limit

    config = _config(swiglu_limit=limit)
    assert _configured_swiglu_limit(MegaConfig(megakernel=config)) == expected
    weights = SimpleNamespace(
        w1_fp4=torch.empty((2, 16, 64), dtype=torch.uint8),
        w2_fp4=torch.empty((2, 128, 4), dtype=torch.uint8),
    )
    w13, w2 = shared_fp4(weights, config.kernel_name)
    assert w13.data_ptr() == weights.w1_fp4.data_ptr()
    assert w2.data_ptr() == weights.w2_fp4.data_ptr()


def _require_sm120():
    from flashinfer.utils import is_sm120a_supported

    if not torch.cuda.is_available() or not is_sm120a_supported(torch.device("cuda")):
        pytest.skip("SM120 required")


@pytest.mark.arch_sm120
def test_weight_alignment():
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MoEEpConfigError,
        PrequantizedMoEWeights,
    )
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    _require_sm120()
    kernel = create_mega_kernel(_config())
    kernel.bind_ep_bootstrap(BootstrapConfig(world_size=8, rank=0))
    fleet = FleetParams(num_experts=16, token_hidden_size=5120, max_tokens_per_rank=224)
    weights = local_weights(0, 8, seed=17, shared=False, shape=E16)
    packed = kernel.preprocess_weights(weights, fleet)
    assert packed.w2_fp4.data_ptr() == weights.w2.data_ptr()
    shifted = torch.empty(weights.w2.numel() + 1, dtype=torch.uint8, device="cuda")[1:]
    invalid = PrequantizedMoEWeights(
        w13=weights.w13,
        w2=shifted.view_as(weights.w2),
        w13_scale=weights.w13_scale,
        w2_scale=weights.w2_scale,
    )
    with pytest.raises(MoEEpConfigError, match="16-byte aligned"):
        kernel.preprocess_weights(invalid, fleet)


@pytest.mark.parametrize("field", ["shared_hidden_states", "shared_scales"])
def test_reject_separate_shared_inputs(field):
    from flashinfer.moe_ep import FleetParams, MoEEpConfigError, MoEEpTensors
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    kernel = create_mega_kernel(_config(shared_expert="fp8_in_kernel"))
    fleet = FleetParams(num_experts=384, token_hidden_size=5120, max_tokens_per_rank=1)
    inputs = MoEEpTensors(
        hidden_states=torch.zeros((1, 5120), dtype=torch.bfloat16),
        topk_ids=torch.arange(6).view(1, 6),
        topk_weights=torch.ones((1, 6)),
        **{field: torch.zeros(1)},
    )
    with pytest.raises(MoEEpConfigError, match="routed activations"):
        kernel.validate_forward(inputs, fleet, quantize_input=True)


@pytest.fixture(scope="module")
def _ep_group():
    if os.environ.get("FLASHINFER_TEST_MEGAMOE_SM120_NIC") != "1":
        pytest.skip("set FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 on a GIN-capable host")
    owned = not dist.is_initialized()
    rank, world = init_distributed()
    try:
        yield rank, world
    finally:
        if owned:
            dist.destroy_process_group()


@pytest.fixture
def ep_rank(request, _ep_group):
    rank, world = _ep_group
    required = request.node.get_closest_marker("gpu_resources").kwargs["ranks"]
    if world != required:
        pytest.skip(f"requires exactly {required} torchrun ranks")
    return rank


@contextmanager
def _layer(
    rank,
    shape,
    *,
    capacity,
    shared,
    seed=817,
    quantize_input=True,
    wide_range=False,
    swiglu_limit=10,
    nosync=None,
):
    from flashinfer.moe_ep import BootstrapConfig, FleetParams, MegaConfig, MoEEpLayer

    world = dist.get_world_size()
    weights = local_weights(
        rank,
        world,
        seed=seed,
        shape=shape,
        shared=shared,
        w13_exponent_shift=3 if swiglu_limit == 0 else 0,
    )
    if wide_range:
        # An exponent difference above 15 makes the codec keep the raw bits.
        # Alternating the channels exhausts every inline slot in both layouts.
        weights.w2_scale.view(torch.uint8)[:, ::2].sub_(24)
    oracle = Oracle(weights, shared, swiglu_limit)
    layer = MoEEpLayer(
        bootstrap=BootstrapConfig(
            rank=rank, world_size=world, device=torch.cuda.current_device()
        ),
        fleet_params=FleetParams(
            num_experts=shape.experts,
            token_hidden_size=shape.hidden,
            max_tokens_per_rank=capacity,
        ),
        backend=MegaConfig(
            megakernel=_config(
                swiglu_limit=swiglu_limit,
                shared_expert="fp8_in_kernel" if shared else None,
            ),
            quantize_input=quantize_input,
            preprocess_weights=True,
        ),
        weights=weights,
        nosync=nosync,
    )
    try:
        yield layer, oracle
    finally:
        torch.cuda.synchronize()
        layer.destroy()
        dist.barrier()


def _staged(layer, inputs, bound):
    layer.stage_inputs(inputs, compile_tokens_per_rank=bound)
    return layer.compute_staged(output=layer.output_buffer)


def _prefix(inputs, rows):
    from flashinfer.moe_ep import MoEEpTensors

    return MoEEpTensors(
        hidden_states=inputs.hidden_states[:rows],
        topk_ids=inputs.topk_ids[:rows],
        topk_weights=inputs.topk_weights[:rows],
    )


@pytest.mark.arch_sm120
@pytest.mark.parametrize("world", gpu_cases([4, 8], launcher="torchrun"))
@pytest.mark.parametrize("compact", [False, True])
def test_lossless_return_with_spills(ep_rank, world, compact):
    """The same rows must survive both plain BF16 and compressed transmission."""
    shape = E384 if compact else E16
    inputs = make_inputs(4097 if compact else 1025, seed=1000 + ep_rank, shape=shape)
    middle = 768 if compact and world == 4 else 512
    with _layer(
        ep_rank,
        shape,
        capacity=8192 if compact else 32768,
        shared=False,
        wide_range=True,
    ) as (
        layer,
        oracle,
    ):
        plain = _staged(layer, _prefix(inputs, 17), 17).clone()
        assert layer._workspace.choice() == 0
        middle_output = _staged(layer, _prefix(inputs, middle), middle).clone()
        assert layer._workspace.choice() == 1
        compressed = _staged(layer, inputs, inputs.num_tokens)
        assert layer._workspace.choice() == 2
        assert torch.equal(plain, middle_output[:17])
        assert torch.equal(middle_output, compressed[:middle])
        check_close(compressed, oracle(inputs))
        assert layer._kernel.protocol_error(layer._workspace) == 0


@pytest.mark.arch_sm120
@pytest.mark.parametrize("world", gpu_cases([4, 8], launcher="torchrun"))
def test_prefill_384_experts(ep_rank, world, request):
    """Run 384 routed experts at 8K per rank, or 64K with --full."""
    shape = E384
    capacity = 65536 if request.config.getoption("--full") else 8192
    inputs = make_inputs(capacity, seed=2502 + capacity + ep_rank, shape=shape)
    with _layer(ep_rank, shape, capacity=capacity, shared=False) as (layer, oracle):
        out = _staged(layer, inputs, capacity)
        assert layer._workspace.choice() == 2
        check_close(out, oracle(inputs))
        assert layer._kernel.protocol_error(layer._workspace) == 0


def _check_graph_buckets(ep_rank, shape, rows, *, shared):
    """Alternate bounds on one window, including a rank serving only its peers."""
    world = dist.get_world_size()
    local = shape.experts // world
    slots = torch.arange(shape.top_k, device="cuda")
    mixed = ((ep_rank + 1) * local - min(4, local) + slots) % shape.experts
    hot = shape.experts - shape.top_k + slots
    bounds = (128, 768 if world == 4 else 512, 1025)
    with _layer(ep_rank, shape, capacity=8192, shared=shared) as (layer, oracle):
        static = [
            make_inputs(min(rows[ep_rank], bound), seed=90 + ep_rank, shape=shape)
            for bound in bounds
        ]
        layer.warmup(static[-1])
        graphs = []
        try:
            for batch, bound in zip(static, bounds, strict=True):
                _staged(layer, batch, bound)
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = _staged(layer, batch, bound)
                graphs.append((graph, output))

            # Cover both directions of every transition. Each captured graph
            # sees new activations, probabilities, masks and destination ranks.
            cases = []
            for step, bucket in enumerate((2, 0, 1, 2, 1, 0, 2, 1, 0)):
                fresh = make_inputs(
                    static[bucket].num_tokens,
                    seed=100 + step * world + ep_rank,
                    shape=shape,
                )
                fresh.topk_ids.copy_(hot if step < 3 else mixed)
                if step >= 6:
                    # Nonzero probabilities in masked slots must be ignored.
                    active = 12 if step == 6 else 0
                    fresh.topk_ids[active:].fill_(-1)
                expected = layer.forward(fresh)
                check_close(expected, oracle(fresh))
                cases.append((bucket, fresh, expected, torch.empty_like(expected)))

            # A host read or collective between replays could hide a window
            # being overwritten while another rank still consumes the old epoch.
            ws = layer._workspace
            choices = torch.empty(len(cases), dtype=torch.int32, device="cuda")
            for step, (bucket, fresh, _, actual) in enumerate(cases):
                batch = static[bucket]
                batch.hidden_states.copy_(fresh.hidden_states)
                batch.topk_weights.copy_(fresh.topk_weights)
                batch.topk_ids.copy_(fresh.topk_ids)
                graph, output = graphs[bucket]
                graph.replay()
                actual.copy_(output)
                choices[step].copy_(ws.counters[ws.choice_index])

            assert choices.tolist() == [bucket for bucket, *_ in cases]
            assert layer._kernel.protocol_error(ws) == 0
            for _, _, expected, actual in cases:
                assert torch.equal(actual, expected)
        finally:
            torch.cuda.synchronize()
            for graph, _ in graphs:
                graph.reset()


@pytest.mark.arch_sm120
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4)
def test_graph_buckets_with_uneven_rows_and_empty_owner(ep_rank):
    _check_graph_buckets(ep_rank, E384, (257, 193, 129, 0), shared=True)


@pytest.mark.arch_sm120
@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
def test_ep8_graph_buckets(ep_rank):
    rows = (261, 259, 257, 255, 253, 251, 249, 0)
    _check_graph_buckets(ep_rank, E384, rows, shared=True)
    _check_graph_buckets(ep_rank, E16, rows, shared=False)


@pytest.mark.arch_sm120
@pytest.mark.parametrize("world", gpu_cases([4, 8], launcher="torchrun"))
def test_swapab_small_rows_and_graph_replay(ep_rank, world):
    """Compare short tiles with the next regular kernel on the same workspace."""
    local = E384.experts // world
    last_small = 224 if world == 8 else 96
    regular_bound = last_small + 1
    slots = torch.arange(E384.top_k, device="cuda")
    with _layer(ep_rank, E384, capacity=8192, shared=False) as (layer, oracle):
        # Each expert has a single source. Rank 1 receives exactly the requested
        # row count, even when it has no local tokens of its own.
        for bound in (1, 8, 9, 16, 17, 32, 33):
            rows = max(0, bound - ep_rank)
            batch = make_inputs(rows, seed=5000 + bound + ep_rank, shape=E384)
            batch.topk_ids.copy_(((ep_rank + 1) % world) * local + slots)
            regular = _staged(layer, batch, regular_bound).clone()
            actual = _staged(layer, batch, bound)
            assert torch.equal(actual, regular)
            check_close(actual, oracle(batch))

        # Concentrate every active slot on the last rank. Adding one route
        # crosses its load limit while each expert still has a short tile.
        for bound in (32, 33, last_small):
            rows = bound - int(ep_rank == world - 1)
            tokens = torch.arange(rows, device="cuda") * world + ep_rank
            routes = tokens[:, None] * E384.top_k + slots
            hot = (world - 1) * local + routes % local
            limit = (6 if bound == 32 else 8) * local
            cases = []
            for step, total in enumerate((limit, limit + 1, limit)):
                batch = make_inputs(
                    rows, seed=5100 + step * world + ep_rank, shape=E384
                )
                batch.topk_ids.copy_(hot.masked_fill(routes >= total, -1))
                cases.append((batch, _staged(layer, batch, regular_bound).clone()))

            static = make_inputs(rows, seed=5200 + ep_rank, shape=E384)
            _staged(layer, static, bound)
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    output = _staged(layer, static, bound)
                results = []
                for batch, _ in cases:
                    static.hidden_states.copy_(batch.hidden_states)
                    static.topk_ids.copy_(batch.topk_ids)
                    static.topk_weights.copy_(batch.topk_weights)
                    graph.replay()
                    results.append(output.clone())
                for result, (_, regular) in zip(results, cases, strict=True):
                    assert torch.equal(result, regular)
                assert layer._kernel.protocol_error(layer._workspace) == 0
            finally:
                torch.cuda.synchronize()
                graph.reset()


@pytest.mark.arch_sm120
@pytest.mark.parametrize("world", gpu_cases([4, 8], launcher="torchrun"))
def test_shared_expert_at_full_routed_capacity(ep_rank, world):
    """All routed slots and the shared expert need the same activation tail."""
    with _layer(ep_rank, E384, capacity=8192, shared=True) as (layer, oracle):
        for rows in (8, 129, 768 if world == 4 else 512, 1025):
            inputs = make_inputs(rows, seed=2000 + ep_rank, shape=E384)
            inputs.topk_ids.copy_(torch.arange(E384.top_k, device="cuda"))
            actual = _staged(layer, inputs, rows)
            check_close(actual, oracle(inputs))
            if rows == 129:
                expected = actual.clone()
                assert torch.equal(_staged(layer, inputs, 1025), expected)
                assert layer._workspace.choice() == 2
            assert layer._kernel.protocol_error(layer._workspace) == 0


@pytest.mark.arch_sm120
@pytest.mark.parametrize("world", gpu_cases([4, 8], launcher="torchrun"))
def test_unclamped_short_capacity(ep_rank, world):
    """Exercise 64- and 128-row FC2 tiles with a short capacity and wide spills."""
    inputs = make_inputs(1025, seed=3200 + ep_rank, shape=E384)
    with _layer(
        ep_rank, E384, capacity=2048, shared=False, wide_range=True, swiglu_limit=0
    ) as (layer, oracle):
        middle = 768 if world == 4 else 512
        small = _staged(layer, _prefix(inputs, 16), 16).clone()
        shorter = _staged(layer, _prefix(inputs, middle), middle).clone()
        assert layer._workspace.choice() == 1
        actual = _staged(layer, inputs, inputs.num_tokens)
        assert layer._workspace.choice() == 2
        assert torch.equal(small, actual[:16])
        assert torch.equal(shorter, actual[:middle])
        assert oracle.outside_clamp_fraction(inputs) > 0.1
        check_close(actual, oracle(inputs))
        assert layer._kernel.protocol_error(layer._workspace) == 0


def _require_sm120_nccl():
    from flashinfer.moe_ep.shims.sm120.cake_mxfp4.cake_jit import nccl_installation

    _require_sm120()
    try:
        nccl_installation()
    except RuntimeError as exc:
        pytest.skip(str(exc))


@pytest.mark.arch_sm120
def test_bf16_staging_replay():
    """Check fused quantization and route copies without a communicator."""
    from flashinfer.jit.megamoe import gen_megamoe_sm120_adaptive_module
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.cake_staging import (
        quantize_activations_k32,
    )

    _require_sm120_nccl()
    module = gen_megamoe_sm120_adaptive_module(
        world_size=8,
        local_experts=48,
        capacity=8192,
        swiglu_limit=10,
        gin_type=3,
        choice=0,
    ).build_and_load()
    rows = 37
    x = torch.zeros((rows, 5120), dtype=torch.bfloat16, device="cuda")
    ids = torch.full((rows, 6), -1, dtype=torch.int64, device="cuda")
    probs = torch.zeros_like(ids, dtype=torch.float32)
    codes = torch.empty_like(x, dtype=torch.uint8)
    scales = torch.empty((rows, 160), dtype=torch.uint8, device="cuda")
    staged_ids = torch.empty_like(ids)
    staged_probs = torch.empty_like(probs)

    def stage():
        module.stage(
            x,
            ids,
            probs,
            codes,
            scales,
            staged_ids,
            staged_probs,
            torch.cuda.current_stream().cuda_stream,
        )

    stage()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage()
    for random_inputs in (False, True):
        if random_inputs:
            x.normal_()
            ids.random_(0, 384)
            probs.uniform_()
        graph.replay()
        ref_codes, ref_scales = quantize_activations_k32(x)
        assert torch.equal(codes, ref_codes)
        assert torch.equal(scales, ref_scales)
        assert torch.equal(staged_ids, ids)
        assert torch.equal(staged_probs, probs)


@pytest.mark.parametrize(
    "world,experts,small,medium",
    [(4, 384, 512, 960), (8, 384, 224, 512), (4, 16, 128, 512), (8, 16, 128, 512)],
)
def test_schedule_boundaries(world, experts, small, medium):
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_adaptive.workspace import (
        _select_schedule,
    )

    bounds = (1, small, small + 1, medium, medium + 1, 65536)
    choices = [_select_schedule(world, experts // world, b) for b in bounds]
    assert choices == [0, 0, 1, 1, 2, 2]


@pytest.mark.arch_sm120
@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
def test_ep8_prefill_changes_fc1_dependencies(ep_rank):
    """A captured s2 grid must rebuild FC1 tile dependencies and the return map."""
    shape = E384
    bound = 4097
    inputs = make_inputs(bound - 17 * ep_rank, seed=2100 + ep_rank, shape=shape)
    original = inputs.topk_ids.clone()
    # Six routes share one activation on the next rank. All other remote
    # sources are empty, and most experts have no work in this replay.
    local = shape.experts // dist.get_world_size()
    slots = torch.arange(shape.top_k, device="cuda")
    narrow = (ep_rank + 1) % dist.get_world_size() * local + slots * (local // 8)
    with _layer(ep_rank, shape, capacity=8192, shared=False) as (layer, oracle):
        layer.warmup(inputs)
        _staged(layer, inputs, bound)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                output = _staged(layer, inputs, bound)
            first = None
            for step in range(3):
                inputs.topk_ids.copy_(narrow if step == 1 else original)
                inputs.topk_ids[::257, ::2].fill_(-1)
                graph.replay()
                actual = output.clone()
                assert layer._workspace.choice() == 2
                assert layer._kernel.protocol_error(layer._workspace) == 0
                if step == 2:
                    assert torch.equal(actual, first)
                else:
                    check_close(actual, oracle(inputs))
                    if step == 0:
                        first = actual
        finally:
            torch.cuda.synchronize()
            graph.reset()


@pytest.mark.arch_sm120
@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
def test_ep8_balanced_single_launch(ep_rank, monkeypatch):
    """Each expert receives exactly 64 rows, eight from each rank."""
    from flashinfer.moe_ep import MoEEpConfigError

    inputs = make_inputs(512, seed=600 + ep_rank, shape=E384)
    route = torch.arange(512 * E384.top_k, device="cuda").view_as(inputs.topk_ids)
    inputs.topk_ids.copy_(route % 8 * 48 + (route // 8) % 48)

    with _layer(ep_rank, E384, capacity=8192, shared=False) as (layer, oracle):
        layer.warmup(inputs)
        expected = oracle(inputs)
        ws = layer._workspace
        with monkeypatch.context() as patch:
            reduce = Mock(wraps=dist.all_reduce)
            patch.setattr(dist, "all_reduce", reduce)
            kernels = [
                (SimpleNamespace(launch=Mock(wraps=module.launch)), grid)
                for module, grid in ws.kernels
            ]
            patch.setattr(ws, "kernels", kernels)
            # No hint uses capacity, a runtime bound can narrow it, and an
            # explicit graph bucket takes precedence over the runtime bound.
            owned = layer.forward(inputs)
            assert ws.choice() == 2
            inputs.runtime_max_tokens_per_rank = 512
            hinted = layer.forward(inputs)
            assert ws.choice() == 1
            compiled = _staged(layer, inputs, 1025)
            assert ws.choice() == 2
            assert torch.equal(owned, hinted)
            assert torch.equal(owned, compiled)
            check_close(owned, expected)
            for invalid in (511, 8193, 512.0, True, torch.tensor(512, device="cuda")):
                inputs.runtime_max_tokens_per_rank = invalid
                with pytest.raises(
                    MoEEpConfigError, match="runtime_max_tokens_per_rank"
                ):
                    layer.stage_inputs(inputs)
            # Rejected hints must leave the previously staged launch intact.
            assert torch.equal(layer.compute_staged(output=None), owned)
            assert [module.launch.call_count for module, _ in kernels] == [0, 1, 3]
            reduce.assert_not_called()
            assert layer._kernel.protocol_error(ws) == 0


@pytest.mark.arch_sm120
@pytest.mark.parametrize("world", gpu_cases([4, 8], launcher="torchrun"))
def test_prefill_wide_return_slots_and_changing_bounds(ep_rank, world):
    """Six routes per token exceed 16-bit return slots on the large call."""
    from flashinfer.moe_ep import MoEEpConfigError

    shape = E16
    capacity = 32768
    large = make_inputs(16385, seed=700 + ep_rank, shape=shape)
    large.topk_ids[0].fill_(-1)
    large.topk_ids[1, ::2].fill_(-1)
    small = _prefix(large, 2049)
    with _layer(ep_rank, shape, capacity=capacity, shared=False) as (layer, oracle):
        empty = make_inputs(0, seed=900 + ep_rank, shape=shape)
        assert _staged(layer, empty, 0).shape == (0, shape.hidden)
        owned = layer.forward(small)
        for invalid in (small.num_tokens - 1, capacity + 1):
            with pytest.raises(MoEEpConfigError, match="compile_tokens_per_rank"):
                layer.stage_inputs(small, compile_tokens_per_rank=invalid)
        output = _staged(layer, large, large.num_tokens)
        assert layer._workspace.choice() == 2
        assert output.data_ptr() == layer.output_buffer.data_ptr()
        assert torch.count_nonzero(output[0]).item() == 0
        check_close(output, oracle(large))
        assert torch.equal(output[: small.num_tokens], owned)
        assert torch.equal(_staged(layer, small, small.num_tokens), owned)
        assert layer._kernel.protocol_error(layer._workspace) == 0


@pytest.mark.arch_sm120
@pytest.mark.parametrize("world", gpu_cases([4, 8], launcher="torchrun"))
def test_prequantized_pooled_workspace(ep_rank, world):
    """A surviving layer can restage and reuse MXFP8 inputs on another stream."""
    from flashinfer.moe_ep import MoEEpTensors
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.cake_staging import (
        quantize_activations_k32,
    )

    inputs = make_inputs(65, seed=900 + ep_rank, shape=E16)
    codes, scales = quantize_activations_k32(inputs.hidden_states)
    packed = MoEEpTensors(
        hidden_states=codes.view(torch.float8_e4m3fn),
        scales=scales.view(torch.float8_e8m0fnu),
        topk_ids=inputs.topk_ids,
        topk_weights=inputs.topk_weights,
    )
    options = dict(capacity=32768, shared=False, quantize_input=False)
    with _layer(ep_rank, E16, **options) as (layer, oracle):
        owned = layer.forward(packed)
        check_close(owned, oracle(inputs))
        choice = layer._workspace.choice()
        # Rank zero would reuse the pool while peers register new windows.
        # Fail collectively and retry without losing the first owner's session.
        with _layer(
            ep_rank, E16, capacity=32768 - ep_rank, shared=False, quantize_input=False
        ) as (bad, _):
            with pytest.raises(ValueError, match="ranks disagree"):
                bad.stage_inputs(packed)
            assert bad._workspace is None
        with _layer(ep_rank, E16, seed=818, **options) as (other, other_oracle):
            other_output = other.forward(packed)
            assert other._workspace is layer._workspace
            check_close(other_output, other_oracle(inputs))
            assert not torch.equal(owned, other_output)

        workspace = layer._workspace
        assert not workspace.session.closed
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # A caller-provided strided view must preserve its padding.
            storage = torch.zeros((*owned.shape, 2), device="cuda", dtype=owned.dtype)
            first = storage[..., 0]
            layer.stage_inputs(packed)
            layer.compute_staged(output=first)
            repeated = layer.compute_staged(output=None).clone()
            assert layer._workspace.choice() == choice
            # Reuse the nonzero output buffer with all routes masked.
            packed.topk_ids.fill_(-1)
            layer.stage_inputs(packed)
            masked = layer.compute_staged(output=None)
        stream.synchronize()
        assert torch.equal(owned, first)
        assert torch.count_nonzero(storage[..., 1]).item() == 0
        assert torch.equal(owned, repeated)
        assert torch.count_nonzero(masked).item() == 0
        assert layer._kernel.protocol_error(layer._workspace) == 0
    assert workspace.session.closed
    assert workspace.scratch is None


@pytest.mark.arch_sm120
@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
def test_ep8_nosync_switch(ep_rank, monkeypatch):
    """One rank crossing the 224-token limit must switch the entire group."""
    from flashinfer.moe_ep import MoEEpConfigError, NosyncOptions
    from tests.moe_ep.test_moe_ep_sm120_w4a8_nosync_mega import _reference, _rel

    small = make_inputs(224, seed=4100 + ep_rank, shape=E384)
    large = make_inputs(225 if ep_rank == 0 else 224, seed=4200 + ep_rank, shape=E384)
    with _layer(
        ep_rank,
        E384,
        capacity=8192,
        shared=False,
        nosync=NosyncOptions(),
    ) as (layer, oracle):
        assert layer.nosync is not None
        assert layer.nosync._megakernel_config.transport == "nic"
        packed = layer.base.get_transformed_weights()
        fast = layer.nosync.get_transformed_weights()
        assert fast.w13.data_ptr() == packed.w1_fp4.data_ptr()
        assert fast.w2.data_ptr() == packed.w2_fp4.data_ptr()

        # NoSync applies routing weights after FC2 and needs its own reference.
        local = E384.experts // dist.get_world_size()
        shard = slice(ep_rank * local, (ep_rank + 1) * local)
        expected = _reference(
            small.hidden_states.float(),
            small.topk_ids,
            small.topk_weights,
            decode_fp4(oracle.w13[shard], oracle.w13_scale[shard]),
            decode_fp4(oracle.w2[shard], oracle.w2_scale[shard]),
            ep_rank,
            local,
            small.num_tokens,
        )
        first = layer(small).clone()
        assert layer.last_call_nosync
        assert layer.nosync._kernel.protocol_error(layer.nosync._workspace) == 0
        assert _rel(first, expected) < 5e-3
        actual = layer(large)
        assert not layer.last_call_nosync
        assert layer.base._kernel.protocol_error(layer.base._workspace) == 0
        check_close(actual, oracle(large))
        with monkeypatch.context() as patch:
            reduce = Mock(wraps=dist.all_reduce)
            patch.setattr(dist, "all_reduce", reduce)
            # Without a common bound, NoSync still needs the largest live rank.
            assert torch.equal(layer(small), first)
            assert layer.last_call_nosync
            assert torch.equal(layer(large), actual)
            assert not layer.last_call_nosync
            assert layer.base._workspace.choice() == 1
            assert large.runtime_max_tokens_per_rank is None
            assert reduce.call_count == 2
            assert all(
                call.kwargs["op"] == dist.ReduceOp.MAX for call in reduce.call_args_list
            )

            reduce.reset_mock()
            for batch, bound, expected, fast_path in (
                (small, 224, first, True),
                (large, 225, actual, False),
            ):
                batch.runtime_max_tokens_per_rank = bound
                assert torch.equal(layer(batch), expected)
                assert layer.last_call_nosync == fast_path
                layer.stage_inputs(batch)
                assert layer.last_call_nosync == fast_path
                assert torch.equal(layer.compute_staged(output=None), expected)
            with pytest.raises(MoEEpConfigError, match="routed activations"):
                layer.stage_inputs(
                    replace(small, shared_hidden_states=small.hidden_states)
                )
            invalid = replace(small, hidden_states=small.hidden_states.float())
            with pytest.raises(MoEEpConfigError):
                layer.stage_inputs(invalid)
            assert not layer.last_call_nosync
            assert torch.equal(layer.compute_staged(output=None), actual)
            reduce.assert_not_called()
        assert layer.nosync._kernel.protocol_error(layer.nosync._workspace) == 0
        assert layer.base._kernel.protocol_error(layer.base._workspace) == 0
