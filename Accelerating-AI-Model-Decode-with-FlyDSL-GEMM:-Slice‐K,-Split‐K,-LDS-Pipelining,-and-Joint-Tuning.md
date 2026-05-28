## Introduction

In the age of agentic AI, inference workloads are becoming increasingly decode-heavy. A single user request may trigger long chains of tool calls, reasoning steps, retrieval operations, code execution, and multi-turn interactions. As a result, the performance bottleneck is often no longer a single large prefill GEMM that looks like a textbook square matrix multiplication. Instead, many critical GEMMs appear in the decode path, where `M` is small or medium — often representing the number of active tokens, requests, or routed expert tokens — while `N` and `K` are determined by model-specific hidden sizes, FFN dimensions, attention projections, or MoE expert shapes.

This changes the optimization target.

For large square GEMMs, the goal is usually to maximize peak TFLOPS. But for AI model decode, peak TFLOPS alone is not enough. Many important shapes have small `M`, irregular `N`, large `K`, optional bias fusion, and limited grid-level parallelism. In these cases, the best kernel is not necessarily the one that looks best on a synthetic `4096 x 4096 x 4096` benchmark. The best kernel is the one that matches the actual model shape distribution.

The GEMM workloads collected from models such as DeepSeek V3, GPT-OSS, GLM5, Kimi K2, Llama 70B / 450B, and Qwen 32B show this clearly. Most shapes use BF16 input/output, many decode-oriented cases have `M <= 128`, and the dimensions are highly model-specific. Some models include bias fusion, while others do not. Some workloads are dominated by very small `M`; others sweep from decode to large prefill-like `M`. Therefore, optimizing decode GEMM requires a kernel design that can adapt to shape regimes instead of relying on one universal tile configuration.

This blog focuses on a FlyDSL-based BF16/F16 GEMM kernel optimized for these AI inference shapes. The key techniques are:

- **Slice-K**: split the K dimension inside a thread block to increase parallelism and improve utilization for small-`M` shapes.
- **Split-K**: split the K dimension across CTAs when the output grid is too small, then reduce partial results through atomic accumulation.
- **LDS pipelining**: stage matrix tiles through LDS with multi-stage buffering to overlap memory movement and MFMA compute.
- **Joint tuning with FlyDSL**: tune tile sizes, warp decomposition, pipeline stages, Split-K, Slice-K, and LDS usage together for each target shape family.

The goal is not to chase the highest possible peak TFLOPS on a single large GEMM. The goal is to make the decode path faster for real AI model workloads.

---

## Workload Analysis

The table below summarizes the listed GEMM shapes. The ratios are **shape-count based**, not runtime-weighted. Each row corresponds to one listed GEMM configuration.

| Model / Workload | # Shapes | Share of Total | `M <= 32` | `M <= 128` | Max `M` | Bias | DType / OutDType |
|---|---:|---:|---:|---:|---:|---|---|
| DeepSeek V3 | 58 | 7.0% | 44.8% | 91.4% | 256 | No | BF16 / BF16 |
| GPT-OSS | 89 | 10.7% | 47.2% | 94.4% | 256 | Yes | BF16 / BF16 |
| GLM5 | 88 | 10.6% | 55.7% | 83.0% | 16384 | No | BF16 / BF16 |
| Kimi K2 | 125 | 15.1% | 12.0% | 39.2% | 512 | No | BF16 / BF16 |
| Llama 450B | 156 | 18.8% | 23.1% | 38.5% | 32768 | No | BF16 / BF16 |
| Llama 70B | 156 | 18.8% | 23.1% | 38.5% | 32768 | No | BF16 / BF16 |
| Qwen 32B | 156 | 18.8% | 23.1% | 38.5% | 32768 | No | BF16 / BF16 |
| **Total** | **828** | **100%** | **29.0%** | **53.0%** | — | — | **100% BF16 / BF16** |

A key observation is that **53% of the listed shapes have `M <= 128`**. These are exactly the cases where a generic large-GEMM kernel may suffer from insufficient parallelism, poor occupancy, or inefficient memory movement. This is where Slice-K, Split-K, and careful LDS pipelining become especially useful.

| `M` Range | # Shapes | Ratio | Interpretation |
|---|---:|---:|---|
| `M <= 32` | 240 | 29.0% | Highly decode-oriented, very small token/request batch |
| `33 <= M <= 128` | 199 | 24.0% | Small-to-medium decode / continuous batching regime |
| `129 <= M <= 512` | 166 | 20.0% | Larger decode batches or short prefill-like workloads |
| `M > 512` | 223 | 26.9% | Prefill / large batch / long sequence regimes |
| **Total** | **828** | **100%** | — |

These ratios explain why decode GEMM optimization should be shape-driven.

For example:

- When `M` is tiny, a normal `M x N` tiling strategy may not launch enough CTAs.
- When `K` is large, Split-K can expose more parallelism even if `M` and `N` are small.
- When `BLOCK_K_WARPS > 1`, Slice-K allows multiple warp groups to cooperate along the K dimension inside one block.
- When global memory latency dominates, LDS pipelining and staged A/B loading become critical.
- When the shape distribution varies across models, tile sizes and warp layouts must be jointly tuned rather than fixed globally.

Therefore, the kernel should be designed as a tunable family instead of a single static implementation. FlyDSL makes this convenient: the same kernel template can generate specialized variants by changing parameters such as `TILE_M`, `TILE_N`, `TILE_K`, `STAGES`, `SPLIT_K`, `SLICE_K`, and whether matrix B is staged through LDS. In the following sections, we will walk through how this GEMM kernel uses Slice-K, Split-K, LDS pipelining, and FlyDSL-based joint tuning to accelerate AI model decode workloads.

---

## Benchmark Results

---

## Technical Details

This kernel is designed as a shape-specialized GEMM family rather than a single fixed GEMM. For decode-oriented workloads, the main challenge is often not raw peak compute, but how to expose enough parallelism when $M$ is small and $K$ is large.

At a high level, the kernel computes $C = A B^T + \text{bias}$, where

$$
A \in \mathbb{R}^{M \times K}, \qquad
B \in \mathbb{R}^{N \times K}, \qquad
C \in \mathbb{R}^{M \times N}.
$$

The output matrix is tiled as $C_{tile} \in \mathbb{R}^{T_M \times T_N}$ and each CTA is responsible for one $(M, N)$ tile, optionally further parallelized along $K$ through Slice-K and Split-K.

### Slice-K: Intra-CTA K Parallelism

When $M$ is small, the number of $M \times N$ output tiles may be limited, so the GPU may not get enough parallelism. Slice-K addresses this by splitting the $K$ dimension **inside one CTA** across multiple warp groups.

Inside the kernel, each K-slice produces its own MFMA accumulator. These partial accumulators are first written into LDS:

$$
\text{LDS}[s,m,n] = P_s[m,n]
$$

Then the CTA performs a local reduction:

$$
C[m,n]=
\sum_{s=0}^{S-1}
\text{LDS}[s,m,n]
$$

This is cheaper than inter-CTA Split-K because the reduction is local to one CTA and does not require global atomics.

The main benefit is for small M, large K decode shapes:

- more warp groups participate in one output tile;
- parallelism is extracted from the reduction dimension;
- the final reduction stays in LDS;
- GPU utilization improves when the $M \times N$ grid is small.

In short, Slice-K trades a small LDS reduction overhead for better intra-CTA parallelism, making it useful for decode-oriented GEMMs where $M$ is small but $K$ is large.

### Split-K: Inter-CTA K Parallelism

Slice-K is local to one CTA. Split-K goes further by splitting the $K$ dimension across multiple CTAs. Suppose Split-K uses $S_{\text{split}}$ partitions. Each partition computes:

$$P_p[m,n]=\sum_{k = pK_s}^{(p+1)K_s - 1}A[m,k] B[n,k],$$

where

$$K_s = \frac{K}{S_{\text{split}}}.$$

The final result is:

$$
C[m,n]=C_{\text{init}}[m,n]+
\sum_{p=0}^{S_{\text{split}}-1}
P_p[m,n].
$$

Here $C_{\text{init}}$ is either zero or bias:

$$
C_{\text{init}}[m,n]=
\begin{cases}
0, & \text{without bias}, \\
\text{bias}[n], & \text{with bias}.
\end{cases}
$$

Because multiple CTAs contribute to the same output tile, each Split-K partition accumulates its partial result into global memory using atomic add.

```text
Same C tile, multiple K partitions

K partition 0 ──► P0 ─┐
K partition 1 ──► P1 ─┤
K partition 2 ──► P2 ─┼─► atomic add ─► C tile
K partition 3 ──► P3 ─┘
```

Split-K is especially useful when $M$ is very small. In that case, the number of normal output CTAs may be too small to fully occupy the GPU. Split-K increases the grid size by adding parallelism along $K$. The main challenge of Split-K is correctness. Before any Split-K CTA performs atomic accumulation, the output tile must be initialized: $$C \leftarrow C_{\text{init}}.$$ Otherwise, an initialization store could race with an atomic add.
To avoid this, the kernel uses a lightweight Split-K barrier with two global arrays: $$semaphore_t$$ and $$signal_t$$. Where $t$ is the output tile id.

The protocol is:

1. The first Split-K partition initializes $C$ to zero or bias.
2. The first Split-K partition triggers the signal.
3. Other Split-K partitions spin-wait until the signal is triggered.
4. After the signal is visible, all partitions are allowed to atomic-add their partial results.
5. A semaphore counts how many Split-K CTAs have reached the safe point.
6. The last arriving CTA resets the state for reuse:

### LDS Pipeline

The LDS pipeline is responsible for overlapping global memory movement with MFMA compute. For each $K$ tile, the kernel loads tiles of $A$ and optionally $B$ into LDS:

$$
A_{\text{LDS}}
\in
\mathbb{R}^{S_{\text{stage}} \times T_M \times T_K},
$$

$$
B_{\text{LDS}}
\in
\mathbb{R}^{S_{\text{stage}} \times T_N \times T_K}.
$$

Here:

$$S_{\text{stage}} = \text{STAGES}.$$

The pipeline uses a circular buffer over LDS stages. At any time, one stage is being consumed by MFMA, while another stage is being filled with the next global-memory tile.

The pipeline has three phases:

#### 1. Prologue

The kernel preloads the first few $K$ tiles into LDS:

$$K_0, K_1, \dots, K_{S_{\text{stage}}-2}.$$

This prepares data before the main compute loop starts.

#### 2. Steady State

During the main loop, the kernel overlaps:

$$
\text{load } K_{i+S_{\text{stage}}-1}
\quad
\text{with}
\quad
\text{compute } K_i.
$$

The steady-state pipeline looks like:

```text
Time ─────────────────────────────────────────►

Stage 0:  load K0      compute K0      load K2      compute K2
Stage 1:  load K1      compute K1      load K3      compute K3
```

For more stages:

```text
Time ─────────────────────────────────────────────────────►

Stage 0:  load K0        compute K0        load K4        ...
Stage 1:  load K1        compute K1        load K5        ...
Stage 2:  load K2        compute K2        load K6        ...
Stage 3:  load K3        compute K3        load K7        ...
```

The LDS stage index is advanced as a ring buffer:

$$stage_{next}=(stage_{current}+1)\bmod stages.$$

Each compute step performs:

$$
C_{frag}
\leftarrow
C_{frag}
+
A_{\text{LDS}}^{(i)}
\left(B_{\text{LDS}}^{(i)}\right)^T.
$$

When $B$ is not staged through LDS, the kernel uses a mixed path:

```text
A: Global ──► LDS ──► MFMA
B: Global ──► registers ──► MFMA
```

When $B$ is staged through LDS, both operands use LDS:

```text
A: Global ──► LDS ──┐
                    ├──► MFMA
B: Global ──► LDS ──┘
```

Staging $B$ through LDS can improve data reuse and scheduling flexibility, especially for larger tiles, but it also increases LDS usage.

#### 3. Epilogue

After the last global-memory loads are issued, the kernel drains the remaining LDS stages:

$$
K_{last - S_{\text{stage}} + 1},
\dots,
K_{last}.
$$

No new loads are issued in this phase; the kernel only consumes already-loaded LDS tiles.

---

## Summary
