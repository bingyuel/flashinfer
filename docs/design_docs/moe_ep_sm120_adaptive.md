# SM120 Adaptive W4A8 MegaMoE

Adaptive runs one expert-parallel MoE layer on four or eight SM120 GPUs.
Each GPU launches a persistent grid that dispatches MXFP8 activations, runs
its local experts' gate and up projections (FC1) and down projection (FC2)
with MXFP4 weights, and returns their contributions. The GPU that owns the
input token combines those contributions into one BF16 output row.

## Kernel design

### Dispatch one activation per destination GPU

High-throughput prefill on RTX PRO 6000 is limited by cross-GPU communication.
When two of a token's top-k experts live on the same remote GPU, both need
the same input. The source sends the activation once to that GPU and writes
a separate route record for each expert slot. A row of width `H` carries
one MXFP8 byte per value and one scale byte per 32 values, so each avoided
copy saves `H + H/32` bytes of activation traffic. Each slot keeps its own
routing weight and return position. Cake also packs one activation per token
and destination rank. NoSync does this on its non-chunked GIN path. Its
chunked GIN and direct PCIe paths copy the activation per route. Adaptive
uses one activation per destination on both GIN and direct PCIe.
[Adaptive dispatch](../../include/flashinfer/megamoe/sm120_adaptive/kernel.cuh#L349)
· [Cake packer](../../flashinfer/moe_ep/kernels/cake/mxfp4_megamoe_sm120/cake_sm120_megamoe_kernel_part006.cuh#L2266)
· [NoSync dispatch paths](../../include/flashinfer/megamoe/sm120_mxfp4_mega_moe.cuh#L1471)

### Let FC1 gather from source-rank segments through PTAB

For each dispatch, the receiving GPU reserves one contiguous segment of
its local activation buffer per source rank. Each source pushes its MXFP8
rows and their scales into its assigned segment on this GPU. The receiver
groups PTAB entries by local expert. Each route has one 8-byte entry
containing a flat receive-row index and an FP32 routing weight. The index
is the source segment's starting row plus the row's offset in that segment.
[Receive layout and PTAB construction](../../include/flashinfer/megamoe/sm120_adaptive/kernel.cuh#L730)

For example, if a local expert receives tokens from ranks 0 and 1, FC1
walks that expert's PTAB entries and loads the rows directly from both
segments. If two local experts need the same token, their entries point
to the same row. When FC1 is bandwidth-bound, reading the rows in place
saves the full-row read and write per route that packing per-expert input
buffers would require. FC1 applies the route weight in the SwiGLU epilogue
before quantizing the intermediate for FC2.
[FC1 gather](../../include/flashinfer/megamoe/sm120_adaptive/fc1.cuh)

### Overlap incoming dispatch with FC1

All three backends can start FC1 while later GIN inputs are in flight.
Cake tracks how many rows have reached each FC1 task's expert buffer.
NoSync's gated, chunked GIN path tracks arrivals by group of experts.
When Adaptive builds PTAB, it records the last row each FC1 tile needs
from each GIN source. As soon as those sources report that the required
rows have landed, the tile can run while later packets are still arriving.
[Cake row counts](../../flashinfer/moe_ep/kernels/cake/mxfp4_megamoe_sm120/cake_sm120_megamoe_kernel_part008.cuh#L4025)
· [NoSync expert groups](moe_ep_sm120_nosync.md#transports)
· [Adaptive FC1 dependencies](../../include/flashinfer/megamoe/sm120_adaptive/kernel.cuh#L1003)

### Compress BF16 expert results before combine

Adaptive retains Cake's lossless compression of BF16 expert outputs on
the return path. NoSync sends its GIN return rows as raw BF16. Adaptive
compresses remote GIN returns on the 64/128 schedule for EP4 and EP8 and
the 64/64 schedule for EP8. Local and direct PCIe results use raw BF16.
For each block of 64 values, the encoder keeps the signs and mantissas
and stores four-bit exponent differences from the block maximum when they
fit the format. Other blocks retain all their raw bits. The source GPU
recovers the original BF16 values as it accumulates them in FP32.
[Cake return format](../../flashinfer/moe_ep/kernels/cake/mxfp4_megamoe_sm120/README.md#parameters)
· [NoSync GIN sends](../../include/flashinfer/megamoe/sm120_mxfp4_mega_moe.cuh#L1996)
· [Adaptive return codec](../../include/flashinfer/megamoe/sm120_adaptive/codec.cuh#L75)

### Overlap GIN returns with combine on the source GPU

Cake's M128 GIN workers can combine a token as soon as its required chunks
arrive, while results for other tokens are still in flight. Its M64 GIN
path synchronizes the grid before combine. NoSync sends finished rows
during FC2 and waits for all expert ranks before starting combine.
On the GIN schedules above, Adaptive enables token-level overlap
when the source GPU has at least 1,024 input tokens, at least eight local
experts, and enough resident warps to track the pending work.

After local FC2 finishes, the source GPU checks each peer's return progress
and can finish tokens whose contributions have arrived. Adaptive also
extends this to partially received tokens. If the first check finds a ready
prefix covering at least the first two top-k slots, it can sum that prefix
in slot order, save the FP32 partial sum, and resume once the remaining
slots arrive. In hybrid mode, direct PCIe returns must be complete before
this step.
[Cake per-token waits](../../flashinfer/moe_ep/kernels/cake/mxfp4_megamoe_sm120/cake_sm120_megamoe_kernel_part011.cuh#L4563)
· [NoSync combine](../../include/flashinfer/megamoe/sm120_mxfp4_mega_moe.cuh#L2036)
· [Adaptive eligibility](../../include/flashinfer/megamoe/sm120_adaptive/kernel.cuh#L248)
· [Adaptive partial sums](../../include/flashinfer/megamoe/sm120_adaptive/overlap.cuh)

### Adaptive tile selection

In `32/32`, `64/64` and `64/128`, the numbers are the FC1 and FC2 row
tile heights. Short tiles limit padding and give the GPU more independent
tasks when few rows reach an expert. At higher loads, `64/128` keeps FC1
work in 64-row tiles and lets FC2 reuse its weights across up to 128 rows.

Every rank selects the same schedule before launch. Let `B` be the common
upper bound on input tokens **per GPU before routing**, and `D` the number
of routed experts per GPU (total routed experts divided by the EP size).
`R = B × top_k` is the per-GPU route budget and `L = R / D` estimates rows
per expert under even routing. Actual input lengths and expert loads may
differ across ranks. If the caller supplies no common bound, the backend
uses the workspace capacity per GPU.

The selector takes the first matching row. The cutoffs are empirical.

| FC1 / FC2 | EP4 | EP8 |
| --- | --- | --- |
| 32/32 | L ≤ 30 | L ≤ 34 |
| 32/32 | L ≤ 192 and R ≤ 1024 | L ≤ 144 and R ≤ 1344 |
| 64/64 | D ≤ 8 and R ≤ 1920 | D ≤ 8 and R ≤ 12288 |
| 64/64 | D > 8 and L ≤ 62 | D > 8 and L ≤ 62 |
| 64/128 | Otherwise | Otherwise |

The same selector applies to all three transports. By default, remote
peers use NCCL GPU-initiated networking (GIN). Direct PCIe mode writes to
every remote peer, and hybrid mode uses direct writes for NCCL-mapped
peers and GIN for the rest.
[Schedule selector](../../flashinfer/moe_ep/backends/mega/kernel/sm120/mxfp4_mxfp8_bf16_adaptive/workspace.py)
· [Performance and transport measurements](../../benchmarks/results/sm120_adaptive_w4a8.md)
