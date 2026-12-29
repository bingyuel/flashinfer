"""Measure SM120 Adaptive W4A8 MegaMoE and its paired baselines with CUDA Graphs.

All variants stage the same inputs before timing. The events surround only the
staged MoE calls, including dispatch and combine. Each sample is the slowest
rank's time. The JSON retains every sample from each seed for aggregation.

Use --compare cake or nosync-only for the backend tables, --compare schedules
for the three fixed FC1/FC2 tile pairs, and --compare transports with --paths
for the PCIe and GIN sweeps.
"""

import argparse
import datetime
import json
import os
import random
import statistics
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
import torch.distributed as dist

from bench_megamoe_mxfp4_sm120 import SHAPES, _routes

SCHEDULES = ("32/32", "64/64", "64/128")
TRANSPORT_PATHS = (
    "adaptive-p2p",
    "adaptive-hybrid",
    "nosync-only-nic",
    "nosync-only-p2p",
    "nosync-only-hybrid",
)
NOSYNC_CAPACITY = 224


def _timing_event():
    try:
        event = torch.cuda.Event(enable_timing=True, external=True)
        return event, event.record
    except TypeError:
        # Older PyTorch builds need the external record flag via the CUDA
        # runtime. An ordinary record inside capture cannot time graph nodes.
        from cuda.bindings import runtime

        event = torch.cuda.Event(enable_timing=True)
        event.record()  # Materialize the handle before capture.

        def record():
            (status,) = runtime.cudaEventRecordWithFlags(
                event.cuda_event,
                torch.cuda.current_stream().cuda_stream,
                runtime.cudaEventRecordExternal,
            )
            if status != runtime.cudaError_t.cudaSuccess:
                raise RuntimeError(f"CUDA graph event recording failed: {status}")

        return event, record


def _capture(run, repeats, stream=None):
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    start, record_start = _timing_event()
    end, record_end = _timing_event()
    graph = torch.cuda.CUDAGraph()
    dist.barrier()
    torch.cuda.synchronize()

    def capture_body():
        dist.all_reduce(gate)
        record_start()
        for _ in range(repeats):
            run()
        record_end()

    if stream is None:
        with torch.cuda.graph(graph):
            capture_body()
    else:
        # A transport sweep captures thousands of short graphs. Avoid a
        # process-wide gc.collect and empty_cache on every graph context.
        with torch.cuda.stream(stream):
            graph.capture_begin()
            try:
                capture_body()
            finally:
                graph.capture_end()
    # The captured all-reduce uses this allocation on every replay.
    return graph, start, end, gate


def _compute_cake_tile(layer, tile, bound):
    """Pin Cake's row tile during eager warmup and capture only."""
    # Both instances share a pooled workspace. Restore its normal selection
    # threshold even if a launch fails. Replay keeps the captured instance.
    ws = layer._staged_workspace
    threshold = ws.m64_max_rows
    try:
        ws.m64_max_rows = bound if tile == "m64" else 0
        output = layer.compute_staged(output=layer.output_buffer)
        if bound and ws.last_launch["instance"] != ws.instances[tile].name:
            raise RuntimeError(f"Cake did not launch the requested {tile} instance")
        return output
    finally:
        ws.m64_max_rows = threshold


def _compute_adaptive_schedule(layer, choice):
    """Pin only the host decision during warmup/capture, keeping the real bound."""
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_adaptive import (
        workspace,
    )

    with patch.object(workspace, "_select_schedule", return_value=choice):
        return layer.compute_staged(output=layer.output_buffer)


def _make_layer(args, name, generator):
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        PrequantizedMoEWeights,
        Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig as Adaptive,
        Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig as Cake,
        Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig as NoSync,
    )

    hidden, intermediate, _, top_k = SHAPES["flash41"]
    local_experts = args.experts // args.ep

    def raw(n, k):
        packed = torch.randint(
            0,
            256,
            (local_experts, n, k // 2),
            device="cuda",
            generator=generator,
            dtype=torch.uint8,
        )
        scales = torch.randint(
            122, 125, (local_experts, n, k // 32), device="cuda", generator=generator
        ).to(torch.uint8)
        return packed, scales

    # Every variant draws identical MXFP4 bytes and UE8M0 scales on this rank.
    generator.manual_seed(7919 + dist.get_rank())
    p1, s1 = raw(2 * intermediate, hidden)
    p2, s2 = raw(hidden, intermediate)
    weights = PrequantizedMoEWeights(
        w13=p1.view(torch.float4_e2m1fn_x2),
        w2=p2.view(torch.float4_e2m1fn_x2),
        w13_scale=s1.view(torch.float8_e8m0fnu),
        w2_scale=s2.view(torch.float8_e8m0fnu),
    )
    capacity = args.capacity
    geometry = dict(intermediate_size=intermediate, top_k=top_k, swiglu_limit=10)
    if name == "cake":
        config = Cake(**geometry, transport_table="all_gin")
    elif name.startswith("adaptive"):
        transport = name.partition("-")[2] or "nic"
        config = Adaptive(**geometry, transport=transport)
    else:
        capacity = NOSYNC_CAPACITY
        transport = (
            "nic" if name == "nosync-only" else name.removeprefix("nosync-only-")
        )
        config = NoSync(
            **geometry, transport="auto" if transport == "hybrid" else transport
        )

    return MoEEpLayer(
        bootstrap=BootstrapConfig(
            world_size=args.ep,
            rank=dist.get_rank(),
            device=torch.cuda.current_device(),
            process_group=dist.group.WORLD,
        ),
        fleet_params=FleetParams(
            num_experts=args.experts,
            max_tokens_per_rank=capacity,
            token_hidden_size=hidden,
        ),
        weights=weights,
        backend=MegaConfig(
            megakernel=config, quantize_input=True, preprocess_weights=True
        ),
    )


def _measure(args, bound, seed, layers, inputs, flush, capture_stream):
    runs = {}
    for name, layer in layers.items():
        if name.startswith("nosync-only") and bound > NOSYNC_CAPACITY:
            continue
        layer.stage_inputs(inputs, compile_tokens_per_rank=bound)
        runs[name] = (partial(layer.compute_staged, output=layer.output_buffer), layer)

    if args.compare == "schedules":
        layer = layers["adaptive"]
        for index, tile in enumerate(SCHEDULES):
            runs[f"adaptive[{tile}]"] = (
                partial(_compute_adaptive_schedule, layer, index),
                layer,
            )
    elif args.compare == "cake":
        layer = layers["cake"]
        other = "m128" if bound <= layer._staged_workspace.m64_max_rows else "m64"
        runs[f"cake[{other}]"] = (
            partial(_compute_cake_tile, layer, other, bound),
            layer,
        )

    graphs, outputs, eager, instances = {}, {}, {}, {}
    for name, (run, layer) in runs.items():
        for _ in range(3):
            output = run()
        if args.compare:
            outputs[name] = output
            # Cake and all Adaptive variants match eager Adaptive bit for bit.
            # NoSync rounds differently; its transports share a NoSync reference.
            if name == "adaptive":
                eager["adaptive"] = output.clone()
            if name.startswith("nosync-only") and (
                "nosync" not in eager or name.endswith("-nic")
            ):
                eager["nosync"] = output.clone()
            if not torch.isfinite(output).all():
                raise RuntimeError(f"Nonfinite eager output for {name} at B={bound}")
        torch.cuda.synchronize()
        if name.startswith("adaptive"):
            choice = layer._staged_workspace.choice()
            if (
                name.startswith("adaptive[")
                and name != f"adaptive[{SCHEDULES[choice]}]"
            ):
                raise RuntimeError(f"Unexpected schedule {choice} for {name}")
            if name.startswith("adaptive-") and choice != instances["adaptive"]:
                raise RuntimeError(f"Transport changed the schedule for {name}")
            instances[name] = choice
        graphs[name] = _capture(run, args.repeats, capture_stream)
        if name.startswith("cake"):
            instances[name] = layer._staged_workspace.last_launch["instance"]
        for _ in range(args.graph_warmups):
            graphs[name][0].replay()

    order = list(runs)
    rng = random.Random((seed or 0) + bound)
    samples = {name: [] for name in order}
    for _ in range(args.rounds):
        rng.shuffle(order)  # Same order on all ranks, shuffled between rounds.
        for name in order:
            graph, start, end, _gate = graphs[name]
            if flush is not None:
                flush.fill_(1)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            us = start.elapsed_time(end) * 1e3 / args.repeats

            # Read the error word before another launch resets the shared workspace.
            layer = runs[name][1]
            workspace = layer._staged_workspace
            error = abs(layer._kernel.protocol_error(workspace))
            mismatch = False
            if args.compare:
                reference = eager[
                    "nosync" if name.startswith("nosync-only") else "adaptive"
                ]
                mismatch = not torch.equal(outputs[name], reference)
            if name.startswith("adaptive"):
                mismatch |= workspace.choice() != instances[name]
            status = torch.tensor([us, error, mismatch], device="cuda")
            dist.all_reduce(status, op=dist.ReduceOp.MAX)
            elapsed, protocol, mismatch = status.tolist()
            if protocol or mismatch or not 0 < elapsed < float("inf"):
                raise RuntimeError(
                    f"{name} at B={bound}: {elapsed=} us, {protocol=}, {mismatch=}"
                )
            samples[name].append(elapsed)
    return samples, instances


def _worker(local_rank, args):
    from flashinfer.moe_ep import MoEEpTensors

    hidden, _, _, top_k = SHAPES["flash41"]
    per_host = min(args.ep, torch.cuda.device_count())
    rank = int(os.environ.get("NODE_RANK", "0")) * per_host + local_rank
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=args.ep,
        device_id=torch.device("cuda", local_rank),
        timeout=datetime.timedelta(minutes=15),
    )
    with ExitStack() as cleanup:
        cleanup.callback(dist.destroy_process_group)
        generator = torch.Generator(device="cuda")
        names = ["adaptive"]
        capture_stream = None
        if args.compare == "transports":
            names.extend(args.paths)
            capture_stream = torch.cuda.Stream()
        elif args.compare in ("cake", "nosync-only"):
            names.append(args.compare)
        layers = {}
        for name in names:
            if name.startswith("nosync-only") and min(args.tokens) > NOSYNC_CAPACITY:
                continue
            layer = _make_layer(args, name, generator)
            cleanup.callback(layer.destroy)
            layers[name] = layer
        flush = (
            torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
            if args.cold_l2
            else None
        )
        results = []
        for seed in args.input_seed:
            for bound in args.tokens:
                if seed is not None:
                    generator.manual_seed(seed + 193 * bound + rank)
                x = torch.randn(
                    bound,
                    hidden,
                    device="cuda",
                    generator=generator,
                    dtype=torch.bfloat16,
                )
                ids, weights = _routes(
                    args, rank, bound, args.experts, top_k, generator
                )
                inputs = MoEEpTensors(
                    hidden_states=x, topk_ids=ids, topk_weights=weights
                )
                samples, instances = _measure(
                    args, bound, seed, layers, inputs, flush, capture_stream
                )
                for name, times in samples.items():
                    us = statistics.median(times)
                    result = dict(
                        tokens_per_rank=bound,
                        us=us,
                        backend=name,
                        samples_us=times,
                        input_seed=seed,
                    )
                    if name.startswith("adaptive"):
                        result["schedule"] = instances[name]
                        workspace = layers[name.split("[")[0]]._staged_workspace
                        result["gin_type"] = (
                            workspace.session.gin_type if workspace.session else None
                        )
                        if workspace.peer_ptrs is not None:
                            result["local_peer_mask"] = workspace.peer_ptrs.ne(
                                0
                            ).tolist()
                    elif name.startswith("nosync-only-"):
                        workspace = layers[name]._staged_workspace
                        result["local_peer_mask"] = [
                            bool(ptr) for ptr in workspace.peer_ptrs
                        ]
                    elif name in instances:
                        result["instance"] = instances[name]
                    if rank == 0:
                        results.append(result)
                        print(
                            f"{name} {args.shape} E={args.experts} EP{args.ep} B={bound} "
                            f"seed={seed} routing={args.routing}: {us:.1f} us",
                            flush=True,
                        )
        if rank == 0 and args.output:
            with open(args.output, "w") as output:
                json.dump(
                    {
                        "gpu": torch.cuda.get_device_name(),
                        "cuda": torch.version.cuda,
                        "traffic_class": {
                            k: os.environ.get(k)
                            for k in ("NCCL_IB_TC", "NCCL_GIN_IB_TC")
                        },
                        "args": vars(args),
                        "results": results,
                    },
                    output,
                    indent=2,
                )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["adaptive"], default="adaptive")
    parser.add_argument("--shape", choices=["h5120"], default="h5120")
    parser.add_argument("--ep", type=int, choices=[4, 8], default=4)
    parser.add_argument(
        "--experts",
        type=int,
        default=SHAPES["flash41"][2],
        help="Global routed expert count",
    )
    parser.add_argument("--capacity", type=int, default=224)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 2, 8, 16, 20, 32, 64],
        help="Input tokens per rank",
    )
    parser.add_argument(
        "--compare", choices=["cake", "nosync-only", "schedules", "transports"]
    )
    parser.add_argument(
        "--transport",
        choices=["all_gin"],
        default="all_gin",
        help="Transport for the Adaptive reference and Cake",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        choices=TRANSPORT_PATHS,
        help="Alternatives to Adaptive GIN for --compare transports",
    )
    parser.add_argument("--routing", choices=["random", "balanced"], default="random")
    parser.add_argument(
        "--input-seed",
        type=int,
        nargs="+",
        default=[None],
        help="Input seed(s), offset by 193 * B + rank",
    )
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--graph-warmups", type=int, default=0)
    parser.add_argument(
        "--output", default="", help="JSON file for per-rank-maximum timing samples"
    )
    # Generate synthetic routes with the existing SM120 helper.
    parser.set_defaults(load_routing="")
    args = parser.parse_args()
    if (
        args.experts < SHAPES["flash41"][3]
        or args.experts % args.ep
        or args.experts > args.ep * 256
    ):
        parser.error(
            "--experts must be at least top-k, divisible by EP and at most 256 per rank"
        )
    if args.experts != SHAPES["flash41"][2] and args.compare not in (None, "schedules"):
        parser.error(
            "custom expert counts require Adaptive alone or --compare schedules"
        )
    if min(args.tokens) < 1 or max(args.tokens) > args.capacity:
        parser.error("--tokens must be positive and fit --capacity")
    if args.rounds < 1 or args.repeats < 1 or args.graph_warmups < 0:
        parser.error(
            "--rounds and --repeats must be positive and --graph-warmups nonnegative"
        )
    if args.cold_l2 and args.repeats != 1:
        parser.error("cold L2 timing requires --repeats 1")
    if args.compare == "transports":
        if not args.paths or len(set(args.paths)) != len(args.paths):
            parser.error("--compare transports needs a list of distinct --paths")
        if args.ep > torch.cuda.device_count():
            parser.error("--compare transports requires a single host")
    elif args.paths:
        parser.error("--paths requires --compare transports")
    if args.compare == "nosync-only" and max(args.tokens) > NOSYNC_CAPACITY:
        parser.error(f"NoSync supports up to {NOSYNC_CAPACITY} input tokens per rank")
    return args


if __name__ == "__main__":
    args = _parse_args()
    per_host = min(args.ep, torch.cuda.device_count())
    if not per_host or args.ep % per_host:
        raise SystemExit("The EP size must span whole hosts with visible CUDA GPUs")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29651")
    torch.multiprocessing.spawn(_worker, args=(args,), nprocs=per_host)
