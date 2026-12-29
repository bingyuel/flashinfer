# SM120 Adaptive W4A8 MegaMoE performance

With random routing and 384 experts, Adaptive had lower single-layer latency
than default Cake at all 44 batch sizes on both EP4 and EP8. The median
reduction across sizes was **12.22% on EP4** and **17.30% on EP8**. Within
NoSync’s capacity, Adaptive was faster at **14 of 21 sizes on EP4**.
NoSync was faster at **19 of 21 sizes on EP8**.

One host ran CUDA 13.0 and NCCL 2.30.7 with eight NVIDIA RTX PRO 6000
Blackwell Server Edition GPUs (SM120, PCIe Gen5 x16). EP4 used GPUs 0–3
on one NUMA node. EP8 used all eight GPUs across two NUMA nodes. All three
backends in the tables used NCCL GPU-initiated networking (GIN) over
NVIDIA ConnectX-8 (CX8) adapters.

## Paired single-layer latency

The paired runs used a hidden width of 5120, an intermediate width of 2304,
top-k 6 and no shared expert. `B` counts input
tokens per GPU before top-k expansion. Each timed CUDA Graph replay covered
one layer, from dispatch through FC1, SwiGLU and FC2 to the return and final
combine. Inputs were staged before timing.
Each GPU wrote 512 MiB before each replay to measure with **cold L2**.

We paired Adaptive separately with Cake and NoSync, using the same weights
and routes within each pair and shuffling replay order each round. Each
latency is the median of 33 slowest-rank times (three input seeds × 11 rounds).
**Bold** marks the fastest backend at that size based on the paired results.
The reduction is `100 × (1 − Adaptive / baseline)` using the unrounded times.
A dash marks sizes above NoSync’s capacity of 224 tokens per GPU.

### EP4 · one NUMA node

| B (tokens/GPU) | Adaptive / Cake (µs) | Reduction vs. Cake | Adaptive / NoSync (µs) | Reduction vs. NoSync |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 192.5 / 352.3 | +45.35% | 192.5 / **180.2** | -6.80% |
| 8 | **602.1** / 819.2 | +26.50% | **600.1** / 604.2 | +0.68% |
| 16 | **935.9** / 1186.8 | +21.14% | **935.9** / 951.4 | +1.62% |
| 32 | **1181.7** / 1443.8 | +18.16% | **1179.6** / 1196.0 | +1.37% |
| 64 | **1329.1** / 1590.5 | +16.43% | **1330.2** / 1339.4 | +0.68% |
| 128 | 1390.6 / 1603.6 | +13.28% | 1388.5 / **1368.1** | -1.50% |
| 256 | **1431.5** / 1615.9 | +11.41% | — | — |
| 512 | **1545.4** / 1685.5 | +8.31% | — | — |
| 1024 | **1767.2** / 1984.5 | +10.95% | — | — |
| 2048 | **2431.1** / 2690.0 | +9.62% | — | — |
| 4096 | **4489.2** / 4777.0 | +6.02% | — | — |
| 8192 | **8834.0** / 9619.5 | +8.16% | — | — |

### EP8 · two NUMA nodes

| B (tokens/GPU) | Adaptive / Cake (µs) | Reduction vs. Cake | Adaptive / NoSync (µs) | Reduction vs. NoSync |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 202.8 / 368.6 | +45.00% | 202.8 / **190.5** | -6.45% |
| 8 | **504.8** / 729.1 | +30.76% | **505.9** / 507.9 | +0.40% |
| 16 | 647.2 / 874.5 | +26.00% | 649.2 / **647.2** | -0.32% |
| 32 | 700.4 / 927.7 | +24.51% | 698.4 / **694.3** | -0.59% |
| 64 | 753.7 / 934.9 | +19.39% | 755.7 / **735.2** | -2.79% |
| 128 | 780.3 / 983.0 | +20.62% | 782.3 / **759.8** | -2.96% |
| 256 | **911.4** / 1024.0 | +11.00% | — | — |
| 512 | **1065.0** / 1148.9 | +7.31% | — | — |
| 1024 | **1518.6** / 1820.7 | +16.59% | — | — |
| 2048 | **2922.5** / 3029.1 | +3.52% | — | — |
| 4096 | **5652.5** / 5860.4 | +3.55% | — | — |
| 8192 | **11162.6** / 11446.3 | +2.48% | — | — |

## Transport and GPU placement

A separate cold-L2 sweep compared Adaptive GIN with direct writes to every
peer over PCIe. Each time is the median of three seed medians, with seven
rounds per seed. On EP4, direct writes won at all sizes from `B = 1` through `96`, with a
median latency reduction of **1.24%** versus GIN. At `B = 64` the times were
1327.1 µs (GIN) and 1318.9 µs (PCIe P2P).

On EP8, direct writes saved 16.4 µs at `B = 1`. At `B = 2`, each path
won on four of eight random seeds, including five additional validation
seeds. GIN was faster at every sampled size from `B = 3` through `1024` in
the main sweep. At `B = 64` the times were 751.6 µs (GIN) and 7821.3 µs
(PCIe P2P).

## Reproduce the paired tables

Run from the repository root on a GIN-capable host with eight SM120 GPUs.
For Cake, PyTorch’s `ProcessGroupNCCL` must expose `_comm_ptr()` and
`get_runtime_nccl_version()` with NCCL 2.30.7 loaded.
The commands use GPUs 0–3 for EP4 and 0–7 for EP8. For each size and backend,
pool the JSON `samples_us` values from the three seeds and take their median.
The `cake` entry uses Cake’s default tile policy.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1 NCCL_IB_TC=96 NCCL_GIN_IB_TC=96
run=(python benchmarks/bench_sm120_adaptive.py --backend adaptive --shape h5120
     --capacity 8192 --routing random --cold-l2 --repeats 1 --rounds 11
     --graph-warmups 4 --input-seed 103003 1103003 2103003)
small=(1 8 16 32 64 128)
for ep in 4 8; do
    "${run[@]}" --ep "$ep" --compare cake --tokens "${small[@]}" 256 512 1024 2048 4096 8192 \
        --output "cake-ep${ep}.json"
    "${run[@]}" --ep "$ep" --compare nosync-only --tokens "${small[@]}" \
        --output "nosync-ep${ep}.json"
done
```
