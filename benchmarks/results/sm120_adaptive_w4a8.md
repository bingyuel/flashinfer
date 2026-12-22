# SM120 Adaptive W4A8 MegaMoE design and performance

## Kernel design

With the staged output buffer, `compute_staged` launches one cooperative
kernel per rank. Its persistent grid handles dispatch, both expert
projections, SwiGLU, return transfers and the final reduction. Each
block (CTA) has 256 threads. The whole grid fits on the GPU at once.
A CTA waiting for a plan or tile can rely on the producers being resident.

The routed path uses MXFP8 activations, MXFP4 weights, a hidden width of
5120, an intermediate width of 2304 and six top-k slots per token. Each
activation has one UE8M0 scale per 32 values. BF16 inputs are quantized
during staging, before the call measured below.

```text
Source rank                 Expert rank                         Source rank
token + top-k slots
  |-- route metadata -----> counts, row offsets, tile offsets
  |                               |
  +-- MXFP8 rows ---------> gather ready rows for FC1
                                  |
                            weighted SwiGLU -> MXFP8
                                  |
                            FC2 -> BF16 per route ------------> sum in slot order
                                                                    |
                                                                BF16 output
```

### Two levels of scheduling

The [host schedule](../../flashinfer/moe_ep/backends/mega/kernel/sm120/mxfp4_mxfp8_bf16_adaptive/workspace.py)
uses the EP size, expert count and common per-rank token bound `B`.
Ranks can have different live row counts, including zero. They must
agree on `B` because it sets the receive stride and selects the return
format. The host checks `compile_tokens_per_rank` first, then
`runtime_max_tokens_per_rank`, then the workspace capacity. A loose bound
can choose a larger schedule even for a small live batch. Selection
requires no routing histogram or all-reduce. The
[integration guide](../../docs/development/backend_notes.md#adaptive-w4a8-over-nccl-gin)
lists the exact cutoffs for the three FC1/FC2 row sizes.

- **32/32** keeps the row groups small when few routes reach each expert.
  A separate specialization within this schedule handles short batches
  as described below.
- **64/64** increases weight reuse and lets FC2 consume one FC1 row tile.
  **64/128** reuses the FC2 weights across twice as many rows, while FC1
  can start as soon as the first 64 rows are ready.

For 384 experts, the last bounds for 32/32 and 64/64 are 224 and 512
on EP8, or 512 and 960 on EP4. Larger bounds select 64/128. With 16
experts the two cutoffs are 128 and 512 on both group sizes.

The optional [NoSync wrapper](../../flashinfer/moe_ep/modes/nosync_layer.py)
makes a separate choice between backends. Either explicit bound avoids
a collective there too. Without a hint, the wrapper uses a MAX all-reduce
in eager mode to find the largest local row count. Under graph capture
it expects equally padded rows. The comparisons below select each
backend directly and supply the exact bound.

A graph captures the chosen entry point and buffer addresses. Inside the
kernel, each call rebuilds the expert ranges, dependencies and queues from
the current routes. Changing the route IDs or masks on replay can change
both the tile count and the arithmetic used by a short tile.

### Dispatch and route indexing

The [dispatch loop](../../include/flashinfer/megamoe/sm120_adaptive/kernel.cuh)
counts two things separately. Each distinct (token, destination rank)
needs one row of 5120 activation bytes plus 160 scale bytes. Each valid
(token, top-k slot) needs a route weight and its own output slot. If two
experts on a peer receive the same token, the source assigns both routes
the same dispatch row `ds` and different return slots. A masked slot
gets `pmap[token, k] = -1`.

The source groups return slots by destination and expert. For each peer,
a metadata header gives the route count and the first return slot.
Record `j` contains two 32-bit words, `(ds << 8) | local_expert` and the
FP32 routing weight bits. Its position identifies return slot `first + j`.
The source records that slot in `pmap` and also encodes the owner on
compressed paths. Local payloads bypass GIN.

Once the metadata arrives, the receiving rank counts the routes for
each (source, local expert). A prefix scan gives each expert a contiguous
range starting at `off[e]`. Within an expert, records are grouped by
source. For the i-th record from source `s` for expert `e`, counting from
zero, the destination computes

```text
pr = off[e] + sum(count[v, e] for v < s) + i
ptab[pr] = (s * max(1, B) + ds, bits(weight))
```

The scan precomputes the offset correction so the mapping pass only
needs `pr = j + shift[s, e]`. FC1 reads the 8-byte PTAB entry and gathers
the row and its scales directly from `recv1`. Each destination builds its
own PTAB with one entry per valid route. The row range identifies the expert. For
a remote result, `prw[pr]` gives FC2 the outgoing row. A negative value
encodes the bitwise complement of a local return slot.

### Starting work before dispatch finishes

For each FC1 row tile and remote source, the mapping pass records
`needs = max(ds + 1)` over its routes. Zero means the tile needs nothing
from that source. The CTAs publish the descriptors and dependencies with
a device fence and a grid-wide counter before claiming routed work.

Each peer sends a contiguous prefix of rows and advances a GIN signal.
A CTA checks the tile it actually claimed. For every nonzero dependency
it waits until the signal reaches `(epoch - 1) * capacity + needs`.
The final packet advances to the full capacity boundary, and an empty
peer sends a signal alone. Using the workspace capacity as the signal
increment keeps consecutive calls with different bounds in sync. Calls
sharing a workspace must be serialized. Each rank waits for the last
return checkpoint and retires its GIN writes before the next call.

The ordinary dispatch order groups rows by the earliest expert band
that consumes them. On compressed 384-expert paths the source orders
rows by the earliest local expert and issues metadata first. For example,
balanced EP8 at M=512 gives each source 384 rows per destination, eight
per local expert. A 64-row packet covers that source's part of the first
eight experts, so their FC1 tiles can start while later rows are in flight.

### Small batches and SwapAB

The [launcher](../../csrc/megamoe/sm120_adaptive/launch.cu) builds a
second 32/32 entry point only for 384 experts. It requires **no shared
expert** and **B ≤ 224 on EP8 or B ≤ 96 on EP4**. Larger bounds use the
regular entry point even if a rank happens to have few live rows. Both
entry points share the exchange layout, counters and a grid size safe
for both occupancy limits. This keeps the registers used by the swapped
MMA path out of the regular kernel. On EP8, the planner applies through
the end of the 32/32 schedule. A bound of 225 selects 64/64. On EP4,
a bound of 97 switches to the regular 32/32 planner. The bound counts
tokens **before** expansion. The following load check counts **routes
after** expansion on their destination.

For these short lists, [one sending CTA](../../include/flashinfer/megamoe/sm120_adaptive/small_route.cuh)
counts rows and routes in shared memory. A warp per destination scans
the expert counts and assigns slot offsets. The source sends at most
16 rows per packet. On the [receive side](../../include/flashinfer/megamoe/sm120_adaptive/small_incoming.cuh),
one CTA counts metadata with a warp per source and publishes the same
row and tile prefixes as the regular planner. Other CTAs can prefetch
FC1 weights for up to four locally known experts. After planning, they
use the first tile offsets to prefetch the leading weight cache lines.

The M32 work queues still assign **up to 32 routed rows per tile**. The
[SwapAB computation](../../include/flashinfer/megamoe/sm120_adaptive/small.cuh)
makes a second decision on the GPU for each FC1 and FC2 tile.

1. Let `EL` be the number of local experts and `R = off[EL]` the total
   number of incoming routes on this rank. Use the regular M32 GEMM if
   `R > 6 × EL` for `B ≤ 32`, or `R > 8 × EL` otherwise. This protects a
   busy rank without involving the other ranks in the decision.
2. For an eligible rank, use one group for 1–8 valid rows, two groups
   for 9–16 and the regular GEMM for 17–32. This test applies to the
   current tile, so a full tile and its short tail can take different
   paths. The two paths write the same intermediate and output layouts.

For example, balanced EP8 at M=32 places four routes on each of 48
local experts. A warp swaps the MMA operands, putting weights in A
and activations in B. The `m16n8k32` instruction then computes 16 output
channels for eight routed rows. Eight warps cover 128 channels. A
four-row expert needs one eight-row group. A twelve-row expert reuses
the weight fragments for two groups. Invalid rows use the last valid
input index for loads and never write results.

With balanced EP8 at M=64 and `B = M`, each rank receives 384 routes,
exactly `8 × 48`. Each expert gets eight rows and uses one group. At
M=128 the same rank gets 768 routes. Although each expert still has
only 16 rows, the rank uses regular M32 arithmetic with the small-batch
planner and packets.

Each group of four lanes loads packed weights, exchanges words with
warp shuffles and selects activation bytes in the same even-then-odd
order within each K32 block as the regular path. Two register buffers
let a warp load the next weight and scale fragments while it executes
the current K128 step. Each eight-row group issues four K32 operations
per step. Both paths consume the same packed weights.
FC1 transposes the activated values through shared memory so a half warp
can compute a scale over 32 channels. FC2 uses `stmatrix` with transpose
to recover contiguous BF16 output vectors before the regular return step.

### FC1, FC2 and completion order

[FC1](../../include/flashinfer/megamoe/sm120_adaptive/fc1.cuh) computes
gate and up in groups of eight channels each with FP32 accumulation.
It rounds both to BF16. For a positive limit `L`, the gate is capped
at `L` and up is clamped to `[-L, L]`. A zero limit disables clamping.
The epilogue evaluates `SiLU(gate) × up × route_weight` in FP32.
Each group of 32 intermediate values gets a power-of-two scale and is
quantized to MXFP8. Weighting before quantization affects rounding.
NoSync applies the route weight after FC2.

Prefix arrays `it1` and `it2` count work items per expert, including
column tiles. FC1 has 36 column tiles at M32 and 18 at M64. FC2 has
40 column tiles at every row size. In the 32/32 schedule,
for example, each FC1 tile computes 128 columns of the 4608-wide gate
and up projection, yielding 64 intermediate columns. A completion
counter for each FC2 row tile tracks only its contributing FC1 work.
In the 64/128 schedule a full FC2 tile needs 36 FC1 items. A final FC2 tile
with at most 64 rows needs only 18.

On both larger schedules, FC1 pads the intermediate activation rows
per expert to the FC2 tile height and stores scales densely. It issues
an async proxy fence before signaling completion so [FC2](../../include/flashinfer/megamoe/sm120_adaptive/fc2.cuh)
can use TMA for activation and weight reads. The scheduler gives priority
to the contiguous prefix of ready FC2 tiles. When that prefix runs out,
CTAs claim more FC1 work. Each peer can receive completed FC2 ranges
without waiting for all experts, but a send cannot cross an unfinished row.

### Returns and combine

Local FC2 results go straight to the BF16 receive slots. EP8 64/64 and
both 64/128 schedules use [lossless remote encoding](../../include/flashinfer/megamoe/sm120_adaptive/codec.cuh).
For a block of 64 BF16 values, a tag records the largest exponent. Each
value keeps its sign, seven mantissa bits and a four-bit exponent delta,
for a 96-byte body. If the exponent span exceeds 15 or the tag is
reserved, the kernel preserves the raw block in the body and a 32-byte
tail. The workspace allows every block to use this fallback.

A strong signal publishes each return checkpoint and all earlier puts
for that peer. The source follows `pmap` in top-k order, skips masked
slots, sums in FP32, adds the optional local shared expert and rounds
once to BF16. For compressed 384-expert calls with at least 1024 live
tokens, the kernel can [start combining early](../../include/flashinfer/megamoe/sm120_adaptive/overlap.cuh)
when a 64-bit bitmap per warp can track the pending work. A warp owns
512 output channels per task. On the first pass it can save an FP32
partial sum if at least the first two slots precede the first unavailable
result. It resumes from that slot once all remaining results are visible.
Other incomplete tasks wait intact. Calls outside these limits wait for
the final checkpoint before combining. The last CTA clears the per-call
counts and advances the epoch for the next launch.

### How tile choices affect work

Cake's default in this comparison uses M64 through 512 tokens per rank
and M128 above that. Consider two balanced EP8 calls with 384 experts
and an exact bound. At M=32, four routes reach each expert. One
eight-row group covers those rows, so the swapped instruction spends
four row positions on padding. M64 has 60 unused row positions. This
reduces arithmetic on short tiles, though the kernel still reads the
weights and exchanges the same number of valid routes.

At M=1024, each expert gets 128 rows. Adaptive divides FC1 into two
64-row tiles that can wait for different dispatch prefixes. FC2
consumes their combined 128 rows, preserving weight reuse across both
halves. This creates an opportunity to overlap the first FC1 tile with
the remaining dispatch. The timings below measure the combined effect
of planning, communication, both projections and combine. They do not
isolate the contribution of any single change.

## Test method

We used eight NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs on one
host with CUDA 13.0 and NCCL 2.30.7. EP4 used four GPUs on one NUMA
node. EP8 spanned two NUMA nodes. All runs set `NCCL_IB_TC=96` and
`NCCL_GIN_IB_TC=96`. Adaptive, Cake and NoSync used NCCL GIN. CuTe DSL
used direct P2P with NVSHMEM 3.7.0, nvshmem4py 0.3.1 and
`k2_tail_reclaim=false`. Its Green Context setup used `cuda-core` 1.3.1
and `cuda-bindings` 13.5.1. Timings include each backend's communication.

- **Problem.** Hidden width 5120, intermediate width 2304, 384 experts,
  top-k 6, MXFP4 weights, MXFP8 activations, BF16 output, SwiGLU limit 10
  and no shared expert. All ranks passed `compile_tokens_per_rank=M`.
  NoSync capacity was 224. The other backends used 8192.
- **Inputs.** Random routing takes the top six of 384 independent normal
  scores per token. Balanced routing cycles through ranks and then local
  experts. A token can visit the same rank twice on EP4. Both use a separate
  softmax for the route weights. Weight and input seeds are `7919 + rank`
  and `input_seed + 193 * M + rank`.
- **Timing.** Each path ran three eager warmups and four graph warmups.
  Each seed used 31 rounds with randomized backend order and a 512 MiB
  write per GPU before each replay to evict L2. CUDA events inside the
  graph timed one `compute_staged`, including dispatch, both projections,
  SwiGLU and combine. Input quantization and staging, compilation, graph
  capture, host schedule selection and result checks were outside the
  interval. The benchmark uses one all-reduce before the start event
  to align ranks and another after the end event to collect the maximum
  time and error flags. Neither feeds the schedule.
- **Aggregation.** Each baseline ran interleaved with Adaptive on identical
  weights and inputs in a separate sweep. We took the slowest rank per
  replay, then the median per seed and the median across four seeds.
  All gains use the displayed Adaptive column from the Cake sweep.
  The `cake` result is the default tile.
- **Correctness.** We checked every replay on all ranks. Cake matched
  Adaptive's eager BF16 output exactly. NoSync applies route weights after
  FC2 and CuTe DSL uses different FC1 rounding, so each was checked against
  its own eager output. All GIN paths checked protocol status.

## Full MoE performance

Adaptive was faster than default Cake at all 80 points. On balanced EP8
at M=512, Adaptive took **1013.8 µs** and Cake took **1079.4 µs** (+6.47%
throughput). Adaptive was faster than CuTe DSL at all 40 EP4 points.
For random routing through M=224, Adaptive beat NoSync at 2 of 21 EP8
sizes and 14 of 21 EP4 sizes. NoSync had its largest lead at M=1 on
both groups. The winners were unchanged when we used the Adaptive
timing from each baseline's own sweep.

On random EP8, latency rose from 845.8 µs at M=224 to 907.3 µs at M=225,
where Adaptive switches from 32/32 to 64/64 with compressed returns.
On EP4, leaving the small-batch planner at M=97 kept the 32/32 schedule.
Latency rose from 1355.8 µs at M=96 to 1368.6 µs at M=97.

M is the number of tokens per rank before top-k expansion. Times are in
**µs per staged call**. Each “vs” column gives Adaptive's throughput gain
over the named backend, calculated as `100 × (baseline time / Adaptive time − 1)`
from unrounded medians. Positive values favor Adaptive.

Cake uses its default tile, M64 through M=512 and M128 above 512. We
measured NoSync for random routes through M=224. CuTe DSL requires
same-NUMA P2P, available here on EP4 only. A dash marks an unmeasured
combination.

| EP | Routing | M | Adaptive | Cake | vs Cake | NoSync | vs NoSync | CuTe DSL | vs CuTe DSL |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | balanced | 256 | 925.7 | 1026.0 | +10.84% | — | — | — | — |
| 8 | balanced | 512 | 1013.8 | 1079.4 | +6.47% | — | — | — | — |
| 8 | balanced | 768 | 1318.9 | 1414.1 | +7.22% | — | — | — | — |
| 8 | balanced | 1024 | 1684.5 | 1797.2 | +6.69% | — | — | — | — |
| 8 | balanced | 2048 | 3244.6 | 3355.1 | +3.41% | — | — | — | — |
| 8 | balanced | 4096 | 6314.0 | 6509.2 | +3.09% | — | — | — | — |
| 8 | balanced | 8192 | 12465.6 | 12748.3 | +2.27% | — | — | — | — |
| 8 | random | 1 | 200.7 | 369.7 | +84.18% | 189.9 | -5.38% | — | — |
| 8 | random | 8 | 511.0 | 729.8 | +42.82% | 507.9 | -0.60% | — | — |
| 8 | random | 16 | 640.6 | 870.4 | +35.87% | 639.0 | -0.25% | — | — |
| 8 | random | 24 | 674.8 | 903.2 | +33.84% | 676.9 | +0.30% | — | — |
| 8 | random | 32 | 698.0 | 924.7 | +32.48% | 693.2 | -0.67% | — | — |
| 8 | random | 33 | 698.4 | 924.7 | +32.40% | 694.3 | -0.59% | — | — |
| 8 | random | 40 | 714.3 | 929.8 | +30.16% | 700.4 | -1.95% | — | — |
| 8 | random | 48 | 727.0 | 925.9 | +27.36% | 709.1 | -2.47% | — | — |
| 8 | random | 49 | 729.1 | 926.7 | +27.11% | 710.7 | -2.53% | — | — |
| 8 | random | 64 | 752.6 | 931.8 | +23.81% | 728.1 | -3.27% | — | — |
| 8 | random | 65 | 754.3 | 931.8 | +23.54% | 726.0 | -3.75% | — | — |
| 8 | random | 96 | 768.0 | 953.3 | +24.13% | 756.7 | -1.47% | — | — |
| 8 | random | 97 | 768.0 | 950.3 | +23.73% | 755.7 | -1.60% | — | — |
| 8 | random | 112 | 773.1 | 962.6 | +24.50% | 767.0 | -0.79% | — | — |
| 8 | random | 128 | 779.3 | 974.8 | +25.10% | 757.8 | -2.76% | — | — |
| 8 | random | 129 | 780.3 | 977.9 | +25.33% | 759.8 | -2.62% | — | — |
| 8 | random | 160 | 790.5 | 993.3 | +25.65% | 780.3 | -1.30% | — | — |
| 8 | random | 176 | 798.8 | 1001.5 | +25.38% | 795.2 | -0.45% | — | — |
| 8 | random | 192 | 811.5 | 1004.5 | +23.79% | 802.3 | -1.14% | — | — |
| 8 | random | 208 | 826.4 | 1010.2 | +22.24% | 821.8 | -0.55% | — | — |
| 8 | random | 224 | 845.8 | 1010.2 | +19.43% | 849.9 | +0.48% | — | — |
| 8 | random | 225 | 907.3 | 1011.7 | +11.51% | — | — | — | — |
| 8 | random | 256 | 920.1 | 1017.9 | +10.62% | — | — | — | — |
| 8 | random | 512 | 1058.3 | 1125.4 | +6.34% | — | — | — | — |
| 8 | random | 544 | 1072.6 | 1300.0 | +21.20% | — | — | — | — |
| 8 | random | 608 | 1120.6 | 1325.1 | +18.24% | — | — | — | — |
| 8 | random | 768 | 1187.8 | 1424.0 | +19.88% | — | — | — | — |
| 8 | random | 1024 | 1512.0 | 1744.9 | +15.40% | — | — | — | — |
| 8 | random | 1280 | 1871.3 | 2016.3 | +7.75% | — | — | — | — |
| 8 | random | 1408 | 2057.2 | 2154.0 | +4.71% | — | — | — | — |
| 8 | random | 2048 | 2910.7 | 3029.0 | +4.06% | — | — | — | — |
| 8 | random | 4096 | 5649.4 | 5845.5 | +3.47% | — | — | — | — |
| 8 | random | 8192 | 11144.2 | 11431.9 | +2.58% | — | — | — | — |
| 4 | balanced | 256 | 1426.4 | 1613.8 | +13.14% | — | — | 1901.0 | +33.27% |
| 4 | balanced | 512 | 1487.9 | 1667.1 | +12.05% | — | — | 2795.5 | +87.89% |
| 4 | balanced | 768 | 1607.7 | 1853.4 | +15.29% | — | — | 3352.5 | +108.53% |
| 4 | balanced | 1024 | 1749.0 | 1978.4 | +13.11% | — | — | 3940.4 | +125.30% |
| 4 | balanced | 2048 | 2445.8 | 2628.1 | +7.45% | — | — | 6955.0 | +184.36% |
| 4 | balanced | 4096 | 4757.6 | 5024.3 | +5.60% | — | — | 12740.1 | +167.78% |
| 4 | balanced | 8192 | 9352.7 | 10078.6 | +7.76% | — | — | 19956.2 | +113.37% |
| 4 | random | 1 | 190.5 | 341.6 | +79.35% | 175.1 | -8.06% | 232.0 | +21.80% |
| 4 | random | 8 | 590.4 | 807.9 | +36.85% | 600.1 | +1.64% | 676.4 | +14.57% |
| 4 | random | 16 | 924.7 | 1166.9 | +26.20% | 938.0 | +1.44% | 1008.7 | +9.09% |
| 4 | random | 24 | 1080.3 | 1327.6 | +22.89% | 1093.6 | +1.23% | 1159.2 | +7.30% |
| 4 | random | 32 | 1184.8 | 1450.4 | +22.42% | 1201.2 | +1.38% | 1279.5 | +8.00% |
| 4 | random | 33 | 1189.9 | 1452.0 | +22.03% | 1202.2 | +1.03% | 1312.4 | +10.29% |
| 4 | random | 40 | 1234.9 | 1498.1 | +21.31% | 1249.7 | +1.20% | 1357.8 | +9.95% |
| 4 | random | 48 | 1287.2 | 1545.8 | +20.09% | 1299.5 | +0.95% | 1407.0 | +9.31% |
| 4 | random | 49 | 1280.0 | 1542.1 | +20.48% | 1293.7 | +1.07% | 1411.1 | +10.24% |
| 4 | random | 64 | 1327.1 | 1586.7 | +19.56% | 1338.4 | +0.85% | 1470.5 | +10.80% |
| 4 | random | 65 | 1313.2 | 1569.8 | +19.54% | 1324.6 | +0.87% | 1592.9 | +21.30% |
| 4 | random | 96 | 1355.8 | 1592.9 | +17.49% | 1352.0 | -0.27% | 1634.9 | +20.59% |
| 4 | random | 97 | 1368.6 | 1594.8 | +16.53% | 1352.2 | -1.20% | 1636.8 | +19.60% |
| 4 | random | 112 | 1376.3 | 1593.3 | +15.77% | 1358.8 | -1.27% | 1650.7 | +19.94% |
| 4 | random | 128 | 1384.4 | 1595.9 | +15.27% | 1364.0 | -1.48% | 1656.3 | +19.64% |
| 4 | random | 129 | 1385.0 | 1595.4 | +15.19% | 1365.0 | -1.44% | 1672.6 | +20.77% |
| 4 | random | 160 | 1402.4 | 1605.6 | +14.49% | 1389.6 | -0.92% | 1693.3 | +20.75% |
| 4 | random | 176 | 1407.0 | 1602.0 | +13.86% | 1407.3 | +0.03% | 1707.5 | +21.36% |
| 4 | random | 192 | 1413.1 | 1605.6 | +13.63% | 1445.3 | +2.28% | 1718.2 | +21.59% |
| 4 | random | 208 | 1415.2 | 1608.3 | +13.64% | 1464.9 | +3.52% | 1731.1 | +22.32% |
| 4 | random | 224 | 1420.3 | 1611.8 | +13.48% | 1480.7 | +4.25% | 1742.8 | +22.71% |
| 4 | random | 225 | 1420.3 | 1609.7 | +13.34% | — | — | 1740.8 | +22.56% |
| 4 | random | 256 | 1429.5 | 1612.2 | +12.78% | — | — | 1767.4 | +23.64% |
| 4 | random | 512 | 1563.6 | 1679.4 | +7.40% | — | — | 2481.1 | +58.68% |
| 4 | random | 544 | 1547.9 | 1812.8 | +17.11% | — | — | 2293.8 | +48.19% |
| 4 | random | 608 | 1565.0 | 1841.2 | +17.64% | — | — | 2335.7 | +49.24% |
| 4 | random | 768 | 1627.6 | 1865.7 | +14.63% | — | — | 2516.5 | +54.62% |
| 4 | random | 1024 | 1745.9 | 1978.4 | +13.31% | — | — | 3052.0 | +74.81% |
| 4 | random | 1280 | 1866.2 | 2022.4 | +8.37% | — | — | 3749.5 | +100.91% |
| 4 | random | 1408 | 1889.3 | 2044.0 | +8.19% | — | — | 4070.4 | +115.45% |
| 4 | random | 2048 | 2401.8 | 2673.2 | +11.30% | — | — | 5846.1 | +143.40% |
| 4 | random | 4096 | 4492.3 | 4770.8 | +6.20% | — | — | 11263.5 | +150.73% |
| 4 | random | 8192 | 8825.9 | 9611.2 | +8.90% | — | — | 16379.5 | +85.58% |

## Reproduction

Use matching NCCL headers and runtime. Set `NCCL_HOME` to the installation
if needed. CuTe DSL also requires CUDA 13 Green Context support and NVSHMEM.
Its `cuda.core.Device` must expose `resources.sm`. Run the
[benchmark](../bench_megamoe_mxfp4_sm120.py) from the repository root. Select four GPUs on the same NUMA node for the final two commands.

```bash
set -e
export OMP_NUM_THREADS=1
export NCCL_IB_TC=96 NCCL_GIN_IB_TC=96
base=(python benchmarks/bench_megamoe_mxfp4_sm120.py --backend adaptive
      --shape h5120 --capacity 8192 --cold-l2 --repeats 1 --rounds 31
      --graph-warmups 4 --input-seed 103003 1103003 2103003 3103003)
random=(1 8 16 24 32 33 40 48 49 64 65 96 97 112 128 129 160 176 192 208 224 225 256 512 544 608 768 1024 1280 1408 2048 4096 8192)
balanced=(256 512 768 1024 2048 4096 8192)
for ep in 8 4; do
    run=("${base[@]}" --ep "$ep")
    "${run[@]}" --compare cake --tokens "${random[@]}" --output "cake_random$ep.json"
    "${run[@]}" --compare cake --routing balanced --tokens "${balanced[@]}" --output "cake_balanced$ep.json"
    "${run[@]}" --compare nosync-only --tokens 1 8 16 24 32 33 40 48 49 64 65 96 97 112 128 129 160 176 192 208 224 --output "nosync$ep.json"
done
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NVSHMEM_REMOTE_TRANSPORT=none NVSHMEM_BOOTSTRAP=UID NVSHMEM_SYMMETRIC_SIZE=10G
cute=("${base[@]}" --ep 4 --compare cutedsl --knobs '{"k2_tail_reclaim":false}')
"${cute[@]}" --routing balanced --tokens "${balanced[@]}" --output cu_balanced.json
"${cute[@]}" --tokens "${random[@]}" --output cu_random.json
```
