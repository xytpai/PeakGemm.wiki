==== SYSTEM ==== MODEL_NAME:GPT-5.5

# Mixed Split-K + Slice-K GEMM for LLM Decode on AMD GPUs

This kernel was not written to win a peak-TFLOPS benchmark.

It was written for a much less glamorous, but much more important, problem in production LLM serving: **decode-time GEMMs with small `M`, large `N/K`, BF16 inputs, optional bias, and shapes that repeat across real models**.

In large-model decode, GEMM often looks like:

```text
C[M, N] = A[M, K] @ B[N, K]^T
```

where `M` is the number of active tokens in a decode step or micro-batch. For serving workloads, `M` is frequently small: `1`, `2`, `4`, `8`, `16`, `32`, sometimes up to `128` or `256`. At the same time, `N` and `K` are model-hidden-size dimensions and can be thousands or tens of thousands.

That shape regime is awkward for general GEMM libraries. A conventional large-tile GEMM wants enough `M x N` work per block to keep all compute units busy. Decode GEMM often does not provide that naturally. The result is under-occupancy, poor wave utilization, and too much overhead relative to useful math.

The kernel discussed here — a FlyDSL BF16/FP16 GEMM with **mixed Split-K and Slice-K** — targets exactly that regime.

---

## Why This Kernel Exists

The motivation came directly from model shape traces, not from synthetic square GEMMs.

Across current LLMs, decode GEMM shapes repeatedly show the same pattern:

| Model family | Typical decode GEMM pattern |
|---|---|
| DeepSeek V3 | `M = 1–256`, `N = 256 / 2112 / 3072 / 7168 / 16160`, `K = 1536 / 2048 / 7168` |
| GPT-OSS | `M = 1–256`, `N = 128 / 640 / 2560 / 2880 / 5120`, `K = 512 / 2048 / 2880 / 4096` |
| GLM5 | `M = 1–256`, plus prefill-like large `M`, with `N/K` around `6144`, `4096`, `2048`, etc. |
| Kimi K2 | many skinny decode shapes such as `M = 8–512`, `N = 384 or 1024`, `K = 7168` |
| Llama 70B / 450B | `M = 1–32768`, but decode-critical cases include `M = 1/16/32/64`, with large `N/K` |
| Qwen32B | `M = 1–32768`, with decode-heavy skinny projections such as `N = 100/200/800`, `K = 5120` |

The important observation is not just “small `M` exists.” It is that **small-`M`, large-`K` GEMMs occur everywhere in decode paths**, and they affect end-to-end serving throughput.

So the design target is:

```text
small M
large K
moderate-to-large N
BF16/FP16 input
BF16 output
optional bias
low launch overhead
good occupancy even when M is tiny
```

---

## The Core Idea: Combine Split-K and Slice-K

The kernel uses two related but different forms of K parallelism:

1. **Split-K**: split the full K dimension across multiple CTAs / workgroups.
2. **Slice-K**: split one CTA’s K tile across multiple warp groups inside the block.

They solve different problems.

### Split-K: More CTAs for Small-M GEMM

When `M` is small, the normal `M x N` tile grid may not launch enough CTAs to saturate the GPU.

Split-K expands the grid along K:

```text
grid = [M/N tiles, split_k]
```

Each Split-K block computes a partial sum over a different K range. The partial results are accumulated into the same output tile.

This is especially useful for decode shapes like:

```text
M = 1, 2, 4, 8, 16
N = 2560 / 2880 / 5120
K = 2880 / 4096 / 7168
```

Without Split-K, there may simply not be enough independent work.

### Slice-K: More Intra-CTA Parallelism

Split-K increases the number of CTAs. Slice-K increases useful work inside one CTA.

The kernel assigns multiple warp groups to different K slices of the same tile. Each group computes a partial accumulation. At the end of the CTA, those partial results are reduced through LDS before writing back.

This helps in two ways:

- It increases parallelism for K-heavy tiles.
- It controls register pressure by distributing work across warp groups.

### Why Mix Them?

For decode GEMM, neither technique alone is sufficient.

- Split-K alone gives more CTAs, but each CTA may still be inefficient.
- Slice-K alone improves intra-block work, but cannot fix global under-occupancy when `M` is tiny.
- Combining them gives both:
  - more CTAs across the GPU,
  - more useful parallelism inside each CTA.

That is the reason for the mixed Split-K + Slice-K design.

---

## The Synchronization Problem

Split-K creates a correctness problem: multiple CTAs contribute to the same output tile.

This kernel uses a lightweight global synchronization protocol with two global buffers:

```text
signal[]
semaphore[]
```

The flow is:

1. The first Split-K partition initializes the output tile.
   - If bias is enabled, it writes bias into `C`.
   - Otherwise, it zeroes `C`.

2. After initialization, it writes a `signal`.

3. Other Split-K partitions spin-wait on that signal before accumulating.

4. Each Split-K partition computes its partial result.

5. The partial result is accumulated into global `C` with atomic add.

6. A semaphore counts how many Split-K partitions have arrived.

7. The last arriving partition resets both `signal` and `semaphore`.

Conceptually:

```text
Split-K group:
    partition 0:
        initialize C
        signal ready

    all partitions:
        wait until C is ready
        compute partial C
        atomic_add partial into C

    last partition:
        reset synchronization state
```

This avoids a separate initialization kernel and keeps the entire operation inside one GEMM launch.

That matters for decode, where launch overhead and small-kernel overhead are visible at the model level.

---

## LDS Reduction for Slice-K

Slice-K happens inside a CTA.

Each K-slice warp group produces partial `C` fragments. Instead of immediately writing each partial to global memory, the kernel stages the partial results through LDS:

```text
partial C from slice 0
partial C from slice 1
...
partial C from slice K
        ↓
LDS reduction
        ↓
global store or global atomic
```

When Split-K is disabled, the CTA reduces Slice-K partials and stores the final result.

When Split-K is enabled, the CTA first reduces its local Slice-K partials, then participates in the Split-K global accumulation.

So the full reduction hierarchy is:

```text
MFMA fragments
    → per-warp accumulation
        → Slice-K reduction in LDS
            → Split-K accumulation through global atomic
```

This hierarchy is the key design choice.

---

## Memory Pipeline

The kernel uses a conventional high-performance GEMM pipeline, but tuned for skinny decode shapes:

- A is staged through LDS.
- B can either be loaded directly or staged through LDS depending on tuning.
- Global-to-LDS async copy is used on newer architectures.
- LDS layout uses XOR swizzling to reduce bank conflicts.
- MFMA instructions compute FP32 accumulators from BF16/FP16 inputs.
- The epilogue converts to BF16/FP16 output.
- Bias can be fused into initialization or final store.

The kernel supports two MFMA paths:

| Architecture path | MFMA shape |
|---|---|
| gfx942-style path | `m16n16k16` |
| newer path, e.g. gfx950 | `m16n16k32` |

For decode tuning on gfx950, the `m16n16k32` BF16/FP16 path is the main target.

---

## Why FlyDSL Helps

This kernel would be painful to maintain as hand-written C++/HIP or raw assembly.

The design has many compile-time parameters:

```text
TILE_M
TILE_N
TILE_K
SPLIT_K
BLOCK_M_WARPS
BLOCK_N_WARPS
BLOCK_K_WARPS
B_TO_LDS
HAS_BIAS
dtype
architecture
```

For decode GEMM, no single configuration wins everywhere. The best choice depends heavily on `M`, `N`, `K`, bias, and dtype.

FlyDSL makes this practical because:

1. **The kernel is generated as a family of specialized kernels.**  
   Each shape can JIT to the right tile, Split-K, Slice-K, and LDS policy.

2. **The synchronization logic stays readable.**  
   Split-K initialization, signal wait, semaphore reset, LDS reduction, and epilogue logic are expressed structurally instead of as scattered low-level assembly.

3. **The compiler can specialize aggressively.**  
   Branches like `HAS_BIAS`, `B_TO_LDS`, `SPLIT_K > 1`, and architecture-specific MFMA paths become compile-time constants.

4. **Tuning is faster than C++ template iteration.**  
   For model-serving kernels, this matters. We need to test many real model shapes, not just one benchmark shape.

In other words, FlyDSL is not only a productivity tool here. It is what makes shape-specialized decode GEMM practical.

---

## Kernel-Level Results on GPT-OSS Shapes

The following examples show why the mixed strategy matters. These are selected GPT-OSS BF16 GEMM shapes on gfx950 with 256 CUs.

The baseline is the best previously selected implementation for that row, often an ASM Split-K kernel. The optimized path may select FlyDSL, ASM, Triton, Torch, or a skinny kernel depending on the shape. The point is not that FlyDSL wins every row; the point is that the tuned dispatch table improves the decode-relevant shape set.

| Shape `(M,N,K)` | Before | After | Latency speedup |
|---:|---:|---:|---:|
| `(1,128,2880)` | 4.956 us | 4.391 us | 1.13x |
| `(4,128,2880)` | 4.969 us | 4.618 us | 1.08x |
| `(96,128,2880)` | 5.717 us | 5.543 us | 1.03x |
| `(1,640,2880)` | 7.874 us | 6.957 us | 1.13x |
| `(16,640,2880)` | 7.953 us | 6.978 us | 1.14x |
| `(1,2560,2880)` | 9.677 us | 7.900 us | 1.23x |
| `(8,2560,2880)` | 9.904 us | 8.548 us | 1.16x |
| `(1,2880,2048)` | 9.092 us | 6.097 us | 1.49x |
| `(8,2880,2048)` | 9.232 us | 6.441 us | 1.43x |
| `(1,2880,4096)` | 10.087 us | 7.827 us | 1.29x |
| `(8,2880,4096)` | 11.465 us | 8.551 us | 1.34x |
| `(1,5120,2880)` | 11.551 us | 9.421 us | 1.23x |

The strongest gains appear exactly where expected:

```text
small M
large K
moderate or large N
```

That is the decode regime.

---

## Comparison with hipBLAS on Selected GFX950 Shapes

Against hipBLAS, the kernel is not universally faster — and that is an important point.

This is a shape-specialized decode GEMM path, not a replacement for a full GEMM library.

Selected speedups:

| Mode | dtype | M | N | K | Speedup |
|---|---|---:|---:|---:|---:|
| eager | fp16 | 32 | 384 | 7168 | 1.606x |
| eager | bf16 | 32 | 384 | 7168 | 1.709x |
| eager | fp16 | 32 | 384 | 16384 | 1.240x |
| eager | bf16 | 32 | 384 | 16384 | 1.272x |
| eager | fp16 | 8 | 5120 | 2880 | 1.139x |
| eager | bf16 | 8 | 5120 | 2880 | 1.111x |
| graph | fp16 | 32 | 384 | 7168 | 2.393x |
| graph | bf16 | 32 | 384 | 7168 | 1.770x |
| graph | fp16 | 32 | 384 | 16384 | 1.470x |
| graph | bf16 | 32 | 384 | 16384 | 1.439x |

There are also shapes where hipBLAS remains faster, for example:

| Mode | dtype | M | N | K | Speedup |
|---|---|---:|---:|---:|---:|
| eager | fp16 | 32 | 7168 | 2048 | 0.849x |
| eager | bf16 | 32 | 7168 | 2048 | 0.895x |
| graph | fp16 | 32 | 7168 | 2048 | 0.871x |
| graph | bf16 | 32 | 7168 | 2048 | 0.896x |

This is expected. The dispatch policy should choose the specialized kernel only where the shape benefits from it.

---

## End-to-End GPT-OSS-120B Impact

The most important result is not the microbenchmark.

The important result is that the tuned GEMM path improves real serving throughput.

For GPT-OSS-120B, the optimized path improved total token throughput across several tensor-parallel and concurrency configurations:

| Config | Ref Avg tok/s | Opt Avg tok/s | Speedup |
|---|---:|---:|---:|
| TP1-MCC4 | 8,262.16 | 8,482.45 | 1.027x |
| TP1-MCC8 | 13,980.48 | 14,446.98 | 1.033x |
| TP1-MCC16 | 21,636.85 | 22,067.23 | 1.020x |
| TP1-MCC32 | 31,782.37 | 31,884.19 | 1.003x |
| TP2-MCC4 | 9,286.73 | 9,963.61 | 1.073x |
| TP2-MCC8 | 16,117.64 | 16,415.76 | 1.018x |
| TP2-MCC16 | 27,030.60 | 27,897.37 | 1.032x |
| TP2-MCC32 | 35,261.69 | 36,825.58 | 1.044x |

Average speedup across these configurations is about **3.1%**, with a maximum observed gain of **7.29%**.

For one TP2-MCC4 serving run, latency also improved:

| Metric | Before | After |
|---|---:|---:|
| Mean TTFT | 94.98 ms | 79.05 ms |
| Mean TPOT | 3.82 ms | 3.62 ms |
| Mean ITL | 3.82 ms | 3.62 ms |
| Mean E2E latency | 473.21 ms | 437.30 ms |
| Total token throughput | 9,287 tok/s | 10,050 tok/s |

This is why the kernel exists.

A few percent at model level is meaningful in serving, especially when the change is localized to GEMM dispatch and does not alter model quality or numerics beyond normal BF16 tolerance.

---

## Design Takeaways

The main lessons are:

1. **Decode GEMM is not square GEMM.**  
   Optimizing for peak TFLOPS on large square matrices misses the serving bottleneck.

2. **Small `M` needs more parallelism.**  
   Split-K increases global work when the `M x N` tile grid is too small.

3. **K-heavy tiles need better intra-block utilization.**  
   Slice-K lets multiple warp groups cooperate on one output tile.

4. **The two techniques compose.**  
   Split-K handles GPU occupancy; Slice-K handles block-level parallelism and register pressure.

5. **Synchronization must be integrated into the kernel.**  
   The signal/semaphore protocol avoids separate initialization kernels and keeps decode overhead low.

6. **Shape-specialized JIT matters.**  
   FlyDSL makes it practical to generate many tuned variants for real model shapes.

7. **The right answer is dispatch, not one universal kernel.**  
   Some shapes prefer FlyDSL, some ASM, some Triton, some Torch or hipBLAS. The serving stack should pick the best one.

---

## Summary

This mixed Split-K + Slice-K GEMM kernel targets the real shape distribution of LLM decode: small `M`, large `K`, BF16/FP16 inputs, optional bias, and many repeated model-specific projection sizes.

The key design is a two-level K parallelization strategy:

```text
Split-K across CTAs
Slice-K inside each CTA
```

with a lightweight global signal/semaphore protocol for Split-K correctness and LDS-based partial reduction for Slice-K.

On GPT-OSS BF16 decode GEMM shapes, selected kernel-level speedups reach around **1.2x–1.5x** over previous choices, including ASM baselines on important skinny shapes. At the model level, GPT-OSS-120B serving improves by up to **7.29%**, with an average gain around **3.1%** across the tested TP/MCC configurations.

The point is not to chase peak TFLOPS. The point is to make the GEMMs that actually appear in LLM decode run faster.  
That is where this kernel wins.