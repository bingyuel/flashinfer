"""Time the SM120 MXFP4 x MXFP8 MegaMoE backends through MoEEpLayer with CUDA graphs.
All backends use the same routed experts, inputs and routes.

Every backend takes BF16 activations; MoEEpLayer.stage_inputs quantizes them to MXFP8 once, outside the timed
region, and the timed call is compute_staged: the standalone MoE kernel(s), including the dispatch and combine
communication. Same method as bench_megamoe_fp4_sm90.py: each graph queues an unmeasured NCCL all-reduce gate,
then the timing events around `repeats` back-to-back calls; per round the time is the maximum over ranks, and the
median over rounds is reported. --cold-l2 writes 512 MB before every round (with --repeats 1), so the weights come from DRAM as
in a decode step that walks every layer. Routing: random top-k (--routing random) or balanced (--routing balanced): top-k slot s of global token g goes to
rank s * (EP / top-k) + g % (EP / top-k) when top-k divides EP, else rank (g * top-k + s) % EP, local expert
the destination rank's copies so far (over every rank's tokens, in (g, s) order) modulo E_local, so every
expert receives the same number of routes (± 1) and a token's copies go to different ranks when top-k <= EP.
--route-calls replays recorded routes instead: rank<r>.pt holds a list of (layer, rows of each rank, expert ids
[rows, top-k]) per MoE call (e.g. a serving engine's decode steps), one timed call each; --rows n keeps each call's
first n tokens per rank (the same routing at a smaller batch). Groups across hosts: run the command on every host with
NODE_RANK (0 on the host of MASTER_ADDR) and --ep = hosts x GPUs per host.

    python benchmarks/bench_megamoe_mxfp4_sm120.py --ep 4 --shape flash --cold-l2 --repeats 1 --tokens 1 8 32 128
    python benchmarks/bench_megamoe_mxfp4_sm120.py --backend adaptive --compare cake --shape h5120 --ep 8 --capacity 8192 --tokens 1024 2048
"""

import argparse
import datetime
import json
import os
import random
import statistics

import torch
import torch.distributed as dist

SHAPES = {  # hidden, intermediate, experts, top-k
    "flash": (4096, 2048, 256, 6),  # DeepSeek-V4-Flash routed experts
    "flash41": (5120, 2304, 384, 6),  # DeepSeek-V4.1-Flash routed experts
    "glm53flash": (4096, 2048, 288, 8),  # GLM-5.3-Flash routed experts
}


def _shape(name):
    return (5120, 2304, 384, 6) if name == "h5120" else SHAPES[name]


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


def _capture(run, repeats):
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    start, record_start = _timing_event()
    end, record_end = _timing_event()
    graph = torch.cuda.CUDAGraph()
    dist.barrier()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        dist.all_reduce(gate)
        record_start()
        for _ in range(repeats):
            run()
        record_end()
    # The captured all-reduce uses this allocation on every replay.
    return graph, start, end, gate


def _routes(args, rank, m, experts, topk, generator):
    if args.load_routing:
        r = torch.load(os.path.join(args.load_routing, f"routing_T{m}_r{rank}.pt"))
        return r["ids"].cuda().long(), r["w"].cuda().float()
    epr = experts // args.ep
    if args.routing == "balanced":
        g = torch.arange(m * args.ep, device="cuda")[:, None]  # every rank's tokens
        s = torch.arange(topk, device="cuda")[None, :]
        if args.ep % topk == 0:  # copy s of token g: rank s * stride + g % stride
            stride = args.ep // topk
            dest = s * stride + g % stride
        else:
            dest = (g * topk + s) % args.ep
        # the destination's local experts in turn, over the copies it receives in (g, s) order
        flat = dest.reshape(-1)
        seen = torch.nn.functional.one_hot(flat, args.ep).cumsum(0)
        turn = seen.gather(1, flat[:, None]).reshape(dest.shape) - 1
        idx = (dest * epr + turn % epr)[rank * m : (rank + 1) * m]
    else:
        idx = (
            torch.randn(m, experts, device="cuda", generator=generator)
            .topk(topk, dim=-1)
            .indices
        )
    return idx, torch.softmax(
        torch.randn(m, topk, device="cuda", generator=generator), -1
    )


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


def _moe_ep(args, h, ih, experts, topk, generator, raw):
    """The moe_ep SM120 MXFP4 x MXFP8 MegaMoE backends through MoEEpLayer: BF16 inputs staged (and quantized) once
    by stage_inputs, the timed call is compute_staged."""
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        PrequantizedMoEWeights,
    )

    p1, s1 = raw(2 * ih, h)
    p2, s2 = raw(h, ih)
    if args.backend == "nosync-only" and args.nosync_activation == "nvfp4":
        from flashinfer.moe_ep import Nvfp4MoEWeights

        def nv_scales(sf, k):  # UE4M3 per 16, magnitudes like the MXFP4 ones above
            shape = (*sf.shape[:2], k // 16)
            return (2.0 ** torch.randint(-5, -2, shape, device="cuda").float()).to(
                torch.float8_e4m3fn
            )

        weights = Nvfp4MoEWeights(
            w13=p1.view(torch.float4_e2m1fn_x2),
            w2=p2.view(torch.float4_e2m1fn_x2),
            w13_scale=nv_scales(s1, h),
            w2_scale=nv_scales(s2, ih),
            w13_global_scale=torch.ones(p1.shape[0], device="cuda"),
            w2_global_scale=torch.ones(p2.shape[0], device="cuda"),
        )
    else:
        weights = PrequantizedMoEWeights(
            w13=p1.view(torch.float4_e2m1fn_x2),
            w2=p2.view(torch.float4_e2m1fn_x2),
            w13_scale=s1.view(torch.float8_e8m0fnu),
            w2_scale=s2.view(torch.float8_e8m0fnu),
        )

    def fallback_config():
        if args.backend == "cutedsl" or (
            args.backend == "nosync" and args.fallback == "cutedsl"
        ):
            from flashinfer.moe_ep import (
                Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig as Config,
            )

            return Config(
                intermediate_size=ih,
                top_k=topk,
                gate_up_clamp=10.0,
                knobs=json.loads(args.knobs) if args.knobs else None,
            )
        from flashinfer.moe_ep import (
            Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig as Config,
        )

        return Config(
            intermediate_size=ih,
            top_k=topk,
            swiglu_limit=10,
            transport_table=args.transport,
        )

    nosync = None
    if (
        args.backend == "nosync-only"
    ):  # the kernel as a plain MegaMoE backend, no fallback
        from flashinfer.moe_ep import Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig

        cfg = Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig(
            intermediate_size=ih,
            top_k=topk,
            swiglu_limit=10,
            transport=args.nosync_transport or "p2p",
            tokens_per_item=args.tokens_per_item,
            activation=args.nosync_activation,
        )
    elif args.backend == "adaptive":
        from flashinfer.moe_ep import Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig

        cfg = Sm120_Mxfp4_Mxfp8_Bf16_Adaptive_MegaMoeConfig(
            intermediate_size=ih,
            top_k=topk,
            swiglu_limit=10,
            shared_expert=None,
        )
    else:
        cfg = fallback_config()
    if args.backend == "nosync":  # the configured backend plus the small-batch option
        from flashinfer.moe_ep import NosyncOptions

        nosync = NosyncOptions(
            max_tokens_per_rank=args.capacity,
            transport=args.nosync_transport,
            tokens_per_item=args.tokens_per_item,
            max_tokens_per_expert=args.max_tokens_per_expert,
            activation=args.nosync_activation,
        )
    layer = MoEEpLayer(
        bootstrap=BootstrapConfig(
            world_size=args.ep,
            rank=dist.get_rank(),
            device=torch.cuda.current_device(),
            process_group=dist.group.WORLD,
        ),
        fleet_params=FleetParams(
            num_experts=experts, max_tokens_per_rank=args.capacity, token_hidden_size=h
        ),
        weights=weights,
        backend=MegaConfig(
            megakernel=cfg, quantize_input=True, preprocess_weights=True
        ),
        nosync=nosync,
    )

    def setup(m, x_bf16, idx, weights_):
        t = MoEEpTensors(hidden_states=x_bf16, topk_ids=idx, topk_weights=weights_)
        layer.stage_inputs(t, compile_tokens_per_rank=m)
        tile = args.cake_tile
        if args.backend == "cake" and tile != "auto":
            return lambda: _compute_cake_tile(layer, tile, m)
        return lambda: layer.compute_staged(output=layer.output_buffer)

    return setup, layer


def _recorded_calls(args, rank, topk):
    """(tokens per rank to compile for, expert ids) of each recorded call this rank replays."""
    first, last = (int(v) for v in args.calls.split(":"))
    calls = torch.load(os.path.join(args.route_calls, f"rank{rank}.pt"))[first:last]
    items = []
    for _, rows, ids in calls:
        ids = ids.long().reshape(-1, topk)
        m = max(rows)  # every rank compiles for the largest rank's rows
        if args.rows:
            ids, m = ids[: args.rows], min(m, args.rows)
        items.append((m, ids.cuda()))
    return items


def _measure(args, m, seed, runs, flush):
    """Interleave graph replays in the same deterministic order on every rank."""
    graphs = {}
    samples = {label: [] for label in runs}
    outputs, expected, instances = {}, {}, {}
    for label, (run, layer) in runs.items():
        # CuTe DSL builds a separate graph per bucket and reuses peer buffers.
        # Finish warmup on every rank before capturing its parent graph.
        if label == "cutedsl":
            torch.cuda.synchronize()
            dist.barrier()
        for _ in range(3):
            output = run()
            if label == "cutedsl":
                torch.cuda.synchronize()
        if args.compare:
            # Cake and Adaptive share a numerical contract. CuTe DSL rounds
            # FC1 differently and NoSync applies the weights after FC2.
            # Compare those two paths with their own eager outputs.
            outputs[label] = output
            expected[label] = (
                expected["adaptive"] if label.startswith("cake") else output.clone()
            )
            if not torch.isfinite(expected[label]).all():
                raise RuntimeError(f"nonfinite eager output for {label} at M={m}")
        torch.cuda.synchronize()
        graphs[label] = _capture(run, args.repeats)
        if label.startswith("cake") and m:
            instances[label] = layer._staged_workspace.last_launch["instance"]
        for _ in range(args.graph_warmups):
            graphs[label][0].replay()

    order = list(runs)
    rng = random.Random((seed or 0) + m)
    for _ in range(args.rounds):
        rng.shuffle(order)
        for label in order:
            graph, start, end, gate = graphs[label]
            if flush is not None:
                flush.fill_(1)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            us = start.elapsed_time(end) * 1e3 / args.repeats
            layer = runs[label][1]
            # A timed-out kernel may skip subsequent work. Reject the entire
            # round on every rank before a shared error word can be reset.
            error = 0
            if label.startswith(("adaptive", "cake", "nosync-only")):
                error = layer._kernel.protocol_error(layer._staged_workspace)
            mismatch = args.compare is not None and not torch.equal(
                outputs[label], expected[label]
            )
            t = torch.tensor([us, abs(error), mismatch], device="cuda")
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            elapsed, protocol, mismatch = t.tolist()
            if protocol or mismatch or not 0 < elapsed < float("inf"):
                raise RuntimeError(
                    f"{label} at M={m}: {elapsed=} us, {protocol=}, {mismatch=}"
                )
            samples[label].append(elapsed)
    return samples, instances


def _worker(local, args):
    per_host = (
        torch.cuda.device_count() if args.ep > torch.cuda.device_count() else args.ep
    )
    rank = int(os.environ.get("NODE_RANK", "0")) * per_host + local
    torch.cuda.set_device(local)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=args.ep,
        device_id=torch.device("cuda", local),
        timeout=datetime.timedelta(minutes=15),
    )
    h, ih, experts, topk = _shape(args.shape)
    epr = experts // args.ep
    generator = torch.Generator(device="cuda").manual_seed(7919 + rank)

    def raw(n, k):  # MXFP4: packed E2M1 bytes, UE8M0 scales per 32
        packed = torch.randint(
            0,
            256,
            (epr, n, k // 2),
            device="cuda",
            generator=generator,
            dtype=torch.uint8,
        )
        sf = torch.randint(
            122, 125, (epr, n, k // 32), device="cuda", generator=generator
        ).to(torch.uint8)
        return packed, sf

    setup, layer = _moe_ep(args, h, ih, experts, topk, generator, raw)
    if args.compare:
        baseline = argparse.Namespace(**vars(args))
        baseline.backend = args.compare
        if args.compare == "nosync-only":
            baseline.capacity = 224
            baseline.nosync_transport = "nic"
        generator.manual_seed(7919 + rank)
        setup_base, base = _moe_ep(baseline, h, ih, experts, topk, generator, raw)
    flush = (
        torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
        if args.cold_l2
        else None
    )
    results = []
    if args.route_calls:
        items = _recorded_calls(args, rank, topk)
    else:
        items = [(m, None) for m in args.tokens]
    for seed in args.input_seed:
        for m, recorded in items:
            if seed is not None:
                generator.manual_seed(seed + 193 * m + rank)
            if recorded is None:
                x = torch.randn(
                    m, h, device="cuda", generator=generator, dtype=torch.bfloat16
                )
                idx, weights = _routes(args, rank, m, experts, topk, generator)
            else:
                idx = recorded
                weights = torch.full(idx.shape, 1.0 / topk, device="cuda")
                x = torch.randn(
                    idx.shape[0],
                    h,
                    device="cuda",
                    generator=generator,
                    dtype=torch.bfloat16,
                )
            if args.save_routing:  # for another backend's run on identical routes
                os.makedirs(args.save_routing, exist_ok=True)
                torch.save(
                    {"ids": idx.int().cpu(), "w": weights.cpu()},
                    os.path.join(args.save_routing, f"routing_T{m}_r{rank}.pt"),
                )
            label = args.backend
            if label == "cake" and args.cake_tile != "auto":
                label += f"[{args.cake_tile}]"
            runs = {label: (setup(m, x, idx, weights), layer)}
            if args.compare:
                runs[args.compare] = (setup_base(m, x, idx, weights), base)
                if args.compare == "cake":
                    # Measure the default heuristic and the other tile on the
                    # same weights, routes and transport in each round.
                    other = (
                        "m128" if m <= base._staged_workspace.m64_max_rows else "m64"
                    )
                    runs[f"cake[{other}]"] = (
                        lambda: _compute_cake_tile(base, other, m),
                        base,
                    )
            samples, instances = _measure(args, m, seed, runs, flush)
            routing = (
                "recorded"
                if args.route_calls
                else "saved"
                if args.load_routing
                else args.routing
            )
            for name, times in samples.items():
                us = statistics.median(times)
                result = {
                    "tokens_per_rank": m,
                    "us": us,
                    "backend": name,
                    "samples_us": times,
                    "input_seed": seed,
                }
                if name == "adaptive":
                    result["schedule"] = layer._staged_workspace.choice()
                    result["gin_type"] = layer._staged_workspace.session.gin_type
                if name in instances:
                    result["instance"] = instances[name]
                results.append(result)
                if rank == 0:
                    print(
                        f"{name} {args.shape} EP{args.ep} M={m} seed={seed} routing={routing} "
                        f"{'cold' if args.cold_l2 else 'warm'} L2: {us:.1f} us",
                        flush=True,
                    )
    if rank == 0 and args.route_calls:
        us = [r["us"] for r in results]
        print(
            f"{args.backend} {args.shape} EP{args.ep} recorded calls {args.calls}: mean "
            f"{statistics.mean(us):.1f} median {statistics.median(us):.1f} min {min(us):.1f} "
            f"max {max(us):.1f} us",
            flush=True,
        )
    if rank == 0 and args.output:
        with open(args.output, "w") as f:
            json.dump(
                {
                    "gpu": torch.cuda.get_device_name(),
                    "cuda": torch.version.cuda,
                    "traffic_class": {
                        key: os.environ.get(key)
                        for key in ("NCCL_IB_TC", "NCCL_GIN_IB_TC")
                    },
                    "args": vars(args),
                    "results": results,
                },
                f,
                indent=2,
            )
    if args.compare:
        base.destroy()
    layer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep", type=int, choices=[2, 4, 8, 16, 24, 32], default=4)
    parser.add_argument("--shape", choices=sorted([*SHAPES, "h5120"]), default="flash")
    parser.add_argument(
        "--route-calls",
        type=str,
        default="",
        help="directory of rank<r>.pt recorded routes (see the module docstring)",
    )
    parser.add_argument(
        "--calls", type=str, default="0:40", help="first:last recorded call to replay"
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=0,
        help="recorded calls: keep each call's first n tokens per rank (0: all)",
    )
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 2, 8, 16, 20, 32, 64]
    )
    parser.add_argument("--capacity", type=int, default=224)
    parser.add_argument("--routing", choices=["random", "balanced"], default="random")
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument(
        "--graph-warmups", type=int, default=0, help="untimed replays per shape"
    )
    parser.add_argument(
        "--input-seed",
        type=int,
        nargs="+",
        default=[None],
        help="seed each size independently with each value + 193 * M + rank",
    )
    parser.add_argument("--output", type=str, default="")
    parser.add_argument(
        "--save-routing",
        type=str,
        default="",
        help="directory for each rank's routes per M",
    )
    parser.add_argument(
        "--load-routing", type=str, default="", help="replay routes another run saved"
    )
    parser.add_argument(
        "--backend",
        choices=["nosync", "nosync-only", "cutedsl", "cake", "adaptive"],
        default="nosync",
        help="adaptive uses GIN with --shape h5120 and --ep 4 or 8. "
        "cutedsl / cake: that moe_ep backend; nosync: the --fallback backend with "
        "MoEEpLayer(nosync=NosyncOptions()), so calls up to 224 tokens per rank run "
        "sm120_mxfp4_mxfp8_bf16_nosync; nosync-only: that kernel alone (--nosync-transport)",
    )
    parser.add_argument(
        "--compare",
        choices=["cake", "cutedsl", "nosync-only"],
        help="interleave Adaptive with both Cake tiles, same-NUMA CuTe DSL over "
        "P2P, or NoSync over GIN (capacity 224)",
    )
    parser.add_argument(
        "--cake-tile",
        choices=["auto", "m64", "m128"],
        default="auto",
        help="with --backend cake, use the default row threshold or force a tile size",
    )
    parser.add_argument(
        "--fallback",
        choices=["cake", "cutedsl"],
        default="cake",
        help="nosync: the configured backend (its options: --transport for cake, --knobs for "
        "cutedsl)",
    )
    parser.add_argument("--knobs", type=str, default="", help="cutedsl: JSON knobs")
    parser.add_argument(
        "--nosync-activation",
        choices=["mxfp8", "mxfp4", "nvfp4"],
        default="mxfp8",
        help="nosync: the kernel's activation format (W4A8, or W4A4 as MXFP4 / NVFP4; nvfp4 "
        "only with --backend nosync-only: the cake and cutedsl weights are MXFP4)",
    )
    parser.add_argument(
        "--transport",
        type=str,
        help="transport table for cake (default all_lsa, including the nosync fallback) "
        "or adaptive (all_gin only)",
    )
    parser.add_argument(
        "--tokens-per-item",
        type=int,
        choices=[8, 16, 24, 32, 64],
        default=None,
        help="nosync: force the work-item width (default: by routed rows per local expert)",
    )
    parser.add_argument(
        "--max-tokens-per-expert",
        type=int,
        default=128,
        help="nosync: NosyncOptions.max_tokens_per_expert (larger calls run the --fallback backend)",
    )
    parser.add_argument(
        "--nosync-transport",
        choices=["p2p", "nic", "auto"],
        default=None,
        help="nosync: transport (default: the cake table, see --transport)",
    )
    args = parser.parse_args()
    if len(args.input_seed) > 1 and (
        args.route_calls or args.save_routing or args.load_routing
    ):
        parser.error(
            "multiple input seeds require synthetic routing without saved routes"
        )
    if args.compare:
        if args.backend != "adaptive" or args.route_calls:
            parser.error("--compare requires --backend adaptive with --tokens")
        if args.compare == "cutedsl" and args.ep > torch.cuda.device_count():
            parser.error("--compare cutedsl requires all ranks on one NUMA node")
        if args.compare == "nosync-only":
            if max(args.tokens) > 224 or args.nosync_transport not in (None, "nic"):
                parser.error(
                    "--compare nosync-only requires NIC transport and at most 224 tokens per rank"
                )
    if args.rounds < 1 or args.repeats < 1:
        parser.error("--rounds and --repeats must be positive")
    if args.cake_tile != "auto" and args.backend != "cake":
        parser.error("--cake-tile requires --backend cake")
    if args.graph_warmups < 0:
        parser.error("--graph-warmups must be nonnegative")
    if args.transport is None:
        args.transport = "all_gin" if args.backend == "adaptive" else "all_lsa"
    if args.backend == "adaptive":
        if _shape(args.shape) != _shape("h5120") or args.ep not in (4, 8):
            parser.error("--backend adaptive requires --shape h5120 and --ep 4 or 8")
        if args.transport != "all_gin":
            parser.error("--backend adaptive requires --transport all_gin")
        if not args.route_calls and max(args.tokens) > args.capacity:
            parser.error("--capacity must cover the largest value in --tokens")
    if args.cold_l2 and args.repeats != 1:
        parser.error("cold L2 timing requires --repeats 1")
    if (
        args.backend in ("cake", "cutedsl", "adaptive")
        and args.nosync_activation != "mxfp8"
    ):
        parser.error(
            f"--nosync-activation {args.nosync_activation!r} is not used with --backend {args.backend}"
        )
    if args.backend == "nosync" and args.nosync_activation == "nvfp4":
        parser.error(
            "--nosync-activation 'nvfp4' requires --backend nosync-only (the fallback weights are MXFP4)"
        )
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29651")
    torch.multiprocessing.spawn(
        _worker, args=(args,), nprocs=min(args.ep, torch.cuda.device_count())
    )
