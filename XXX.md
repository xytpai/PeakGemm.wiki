==== SYSTEM ==== MODEL_NAME:GPT-5.5

# Mixed Split-K + Slice-K GEMM for LLM Decode on AMD GPUs

This kernel was not written to win a peak-TFLOPS chart.

It was written for a more practical problem: **BF16/FP16 GEMMs in large-model decode**, where `M` is often tiny, `N` is irregular, `K` is large, and a conventional “large square GEMM” optimization strategy leaves many CUs underutilized.

In decode, the GEMM shapes are very different from the 4096×4096 benchmark shapes usually used to advertise peak throughput. Across models we see patterns like:

| Model family | Typical decode / small-batch GEMM shapes |
|---|---|
| DeepSeek V3 | `M=1..256`, `N={256, 2112, 3072, 7168, 16160}`, `K={1536, 2048, 7168}` |
| GPT-OSS-120B | `M=1..256`, `N={128, 640, 2560, 2880, 5120}`, `K={512, 2048, 2880, 4096}` |
| GLM-5 | `M={1,2,4,...,256,16384}`, `N={32,128,256,2624,4096,6144,38720}`, `K={2048,3072,4096,6144}` |
| Kimi K2 | many narrow-M cases such as `M=8..512`, `N=384/1024/2112/7168`, `K=512/7168` |
| Llama 70B / 450B | `M=1..32768`, but decode-critical cases include `M=1,16,32,64`, with large `N,K` such as `8192`, `16384`, `26624`, `57344` |
| Qwen 32B | `M=1..32768`, `N={100,200,800,5120,6400,12800,51200}`, `K={640,1280,3200,5120,6400,25600}` |

The key observation is simple:

> In decode, `M` is often too small to expose enough parallelism with a normal block-tiled GEMM.  
> We need to manufacture parallelism along `K`, while keeping reduction overhead under control.

That is the motivation behind this **mixed Split-K + Slice-K GEMM**.

---

## What the Kernel Does

At a high level, the kernel computes:

```text
C[M, N] = A[M, K] x B[N, K]^T
```

for FP16/BF16 inputs, with optional bias.

The implementation is written in **FlyDSL**, targeting AMD ROCm GPUs. The kernel uses:

- MFMA instructions for FP16/BF16 matrix compute.
- LDS staging for A and optionally B.
- async global-to-LDS copies on newer architectures.
- LDS swizzling to reduce bank conflicts.
- software pipelining between global loads, LDS reads, and MFMA.
- **Split-K** across workgroups.
- **Slice-K** inside a workgroup.
- atomic accumulation when Split-K is enabled.

The important part is not just that Split-K exists. The important part is how Split-K and Slice-K are combined.

---

## Why Split-K?

For a normal GEMM, the grid is usually distributed over the `M × N` tile space.

That works well when `M` is large.

But decode often has shapes such as:

```text
M=1,  N=2560, K=2880
M=8,  N=5120, K=2880
M=32, N=384,  K=7168
M=32, N=2880, K=2048
```

If `M` is small, the number of `M × N` tiles is small. The GPU may not receive enough workgroups to fill all CUs.

Split-K solves this by splitting the reduction dimension:

```text
K = K0 + K1 + ... + Ksplit-1
```

Each Split-K workgroup computes a partial result:

```text
C_partial = A[:, K_i] x B[:, K_i]^T
```

Then the partial results are accumulated into `C`.

This increases parallelism, especially for small `M`.

But Split-K introduces two problems:

1. The output must be initialized only once.
2. Multiple workgroups need to safely accumulate into the same `C` tile.

The kernel solves both with a lightweight semaphore/signal protocol.

---

## The Split-K Barrier Mechanism

The Split-K path has three phases.

### 1. Zero or initialize C once

Only the `ks_idx == 0` Split-K group initializes the output tile.

If bias is enabled, initialization writes bias into `C`; otherwise it writes zero.

This is important because all later Split-K groups use atomic add into `C`.

Conceptually:

```text
if split_k_id == 0:
    C = bias or 0
    signal[tile_id] = 1
```

### 2. Other Split-K groups wait

Other Split-K groups spin on the signal before accumulating.

```text
while signal[tile_id] == 0:
    wait
```

This prevents a race where one Split-K group atomically adds into `C` before the first group has finished clearing or bias-initializing it.

### 3. Last Split-K group cleans up

Each Split-K group increments a semaphore when it reaches the accumulation phase.

The last arriving group resets both:

```text
semaphore[tile_id] = 0
signal[tile_id] = 0
```

This makes the semaphore buffer reusable across launches or across tiles without requiring a separate cleanup kernel.

The result is a self-contained Split-K protocol:

```text
zero/init C once
wait for init
atomic accumulate partial C
last group resets state
```

This is one of the most important pieces of the design.

---

## Why Slice-K?

Split-K creates parallelism across workgroups.

Slice-K creates parallelism **inside** a workgroup.

The kernel parameter:

```text
BLOCK_K_WARPS
```

controls how many warp groups split the `K` tile inside one CTA.

For example, if `BLOCK_K_WARPS=2`, two warp groups compute different slices of the same `BLOCK_K`.

Each warp group accumulates its own partial `C` fragment. Before writing back to global memory, the kernel reduces those partial results through LDS:

```text
cs_[slice_k_id, m, n] = partial C
```

Then the slices are summed:

```text
C_tile = sum_k_slices cs_[k_slice, :, :]
```

So Slice-K gives us another level of K-parallelism without immediately going to global atomics.

---

## Why Mix Split-K and Slice-K?

They solve different problems.

| Technique | Scope | Purpose |
|---|---|---|
| Split-K | across workgroups | increase grid-level parallelism for small `M` |
| Slice-K | inside one workgroup | increase warp-level parallelism and improve occupancy/useful work per CTA |
| Split-K + Slice-K | both | expose more K parallelism while reducing global atomic pressure |

When both are enabled, the reduction hierarchy is:

```text
MFMA accumulators
    ↓
intra-workgroup Slice-K reduction in LDS
    ↓
inter-workgroup Split-K accumulation with global atomic add
```

This is why the design is called “mixed Split-K + Slice-K”.

It is especially useful for decode shapes where:

- `M` is small,
- `K` is large,
- `N` may be medium or large,
- there are not enough `M × N` tiles to saturate the GPU.

---

## The Hot Loop

The inner loop follows a conventional high-performance GEMM pipeline:

1. Load A from global memory.
2. Optionally load B into LDS.
3. Read A/B fragments from LDS or global.
4. Issue MFMA.
5. Prefetch the next K block.
6. Overlap global memory, LDS reads, and MFMA.

The kernel supports two paths:

### B staged through LDS

This path loads both A and B into LDS.

It improves reuse and regularizes the memory access pattern, but uses more LDS.

### B loaded directly from global

This path stages only A in LDS and loads B fragments directly from global memory.

For some skinny decode shapes, this can be better because it reduces LDS footprint and avoids unnecessary staging.

The autotuning space includes both choices.

---

## LDS Layout and Swizzling

The kernel applies an XOR-based LDS swizzle:

```text
col_in_bytes ^= (row % k_blocks16) * 16
```

The goal is to reduce LDS bank conflicts when MFMA operand fragments are read by the warp.

This matters because once global memory latency is hidden, LDS bandwidth and bank conflicts often become the next bottleneck.

The swizzle is applied consistently for:

- global-to-LDS stores,
- async copies,
- LDS reads for MFMA fragments.

---

## Why FlyDSL Helps

This kernel would be painful to maintain as handwritten C++/HIP or assembly.

FlyDSL gives us three practical advantages.

### 1. JIT specialization

The kernel is compiled with parameters such as:

```text
dtype
N
K
TILE_M / TILE_N / TILE_K
SPLIT_K
BLOCK_M_WARPS
BLOCK_N_WARPS
BLOCK_K_WARPS
B_TO_LDS
HAS_BIAS
```

This is important because decode GEMM is shape-sensitive.

A shape like:

```text
M=1, N=5120, K=2880
```

needs a different strategy from:

```text
M=128, N=2880, K=2048
```

With FlyDSL, the same source can generate multiple specialized kernels.

### 2. Split-K/Slice-K logic stays readable

The Split-K semaphore protocol, LDS Slice-K reduction, and global atomic accumulation are all expressed at the DSL level.

That means the code can still be reasoned about as a tiled GEMM, instead of becoming a maze of pointer arithmetic and inline assembly.

### 3. Low-level control is still available

The kernel still uses low-level AMD operations where needed:

- MFMA intrinsics.
- async global-to-LDS copy.
- explicit scheduling hints.
- inline global load/store instructions.
- atomic add for Split-K accumulation.

So FlyDSL gives a useful middle ground:

```text
higher-level structure + low-level hardware control
```

That is exactly what this kind of decode GEMM needs.

---

## Kernel-Level Results

On GPT-OSS BF16 GEMM shapes, the tuned path mixes several backends: existing ASM kernels, Triton/native kernels, and the new FlyDSL skinny/Split-K kernels.

The important point is not that FlyDSL wins every shape. It does not. The important point is that it fills holes in the existing solution space, especially for small-`M`, large-`K` decode GEMMs.

Representative improvements include:

| Shape `(M,N,K)` | Before | After | Latency improvement |
|---|---:|---:|---:|
| `(1,128,2880)` | ASM 4.956 us | skinny 4.391 us | **1.13×** |
| `(1,640,2880)` | ASM 7.874 us | FlyDSL 6.957 us | **1.13×** |
| `(1,2560,2880)` | ASM 9.677 us | FlyDSL 7.900 us | **1.23×** |
| `(1,2880,2048)` | ASM 9.092 us | FlyDSL 6.097 us | **1.49×** |
| `(1,2880,4096)` | Triton 10.087 us | FlyDSL 7.827 us | **1.29×** |
| `(1,5120,2880)` | ASM 11.551 us | FlyDSL 9.421 us | **1.23×** |
| `(32,2880,2048)` | ASM 9.267 us | FlyDSL 7.948 us | **1.17×** |

There are also shapes where ASM or Triton remains better, so the final system uses tuning and dispatch selection rather than forcing one kernel everywhere.

That is the right strategy for decode: use the best implementation per shape.

---

## Comparison with hipBLAS / Reference Paths

For several GFX950 decode-oriented shapes, the optimized path improves over the reference path, especially in graph mode and small-`M` cases.

Selected results:

| Mode | dtype | M | N | K | Speedup |
|---|---|---:|---:|---:|---:|
| eager | FP16 | 32 | 384 | 7168 | **1.606×** |
| eager | BF16 | 32 | 384 | 7168 | **1.709×** |
| eager | FP16 | 32 | 384 | 16384 | **1.240×** |
| eager | BF16 | 32 | 384 | 16384 | **1.272×** |
| eager | FP16 | 8 | 5120 | 2880 | **1.139×** |
| eager | BF16 | 8 | 5120 | 2880 | **1.111×** |
| graph | FP16 | 32 | 384 | 7168 | **2.393×** |
| graph | BF16 | 32 | 384 | 7168 | **1.770×** |
| graph | FP16 | 32 | 384 | 16384 | **1.470×** |
| graph | BF16 | 32 | 384 | 16384 | **1.439×** |

Not every shape improves. For example, wide-`N` shapes such as `M=32, N=7168, K=2048` are still better handled by other kernels in the current tuning set.

That is expected. Mixed Split-K + Slice-K is aimed primarily at the skinny/small-`M` decode regime.

---

## End-to-End GPT-OSS-120B Result

The kernel-level improvements translate into measurable serving gains.

For GPT-OSS-120B, the optimized GEMM dispatch improves total token throughput across several tensor-parallel and max-concurrency settings:

| Config | Ref Avg tok/s | Opt Avg tok/s | Speedup |
|---|---:|---:|---:|
| TP1-MCC4 | 8,262.16 | 8,482.45 | **1.027×** |
| TP1-MCC8 | 13,980.48 | 14,446.98 | **1.033×** |
| TP1-MCC16 | 21,636.85 | 22,067.23 | **1.020×** |
| TP1-MCC32 | 31,782.37 | 31,884.19 | **1.003×** |
| TP2-MCC4 | 9,286.73 | 9,963.61 | **1.073×** |
| TP2-MCC8 | 16,117.64 | 16,415.76 | **1.018×** |
| TP2-MCC16 | 27,030.60 | 27,897.37 | **1.032×** |
| TP2-MCC32 | 35,261.69 | 36,825.58 | **1.044×** |

A concrete TP2-MCC4 run improved:

| Metric | Before | After |
|---|---:|---:|
| Total token throughput | 9,287 tok/s | 10,050 tok/s |
| Output token throughput | 844 tok/s | 914 tok/s |
| Mean TTFT | 94.98 ms | 79.05 ms |
| Mean TPOT | 3.82 ms | 3.62 ms |
| Mean E2E latency | 473.21 ms | 437.30 ms |

This is the key result: the optimization is visible at the model-serving level, not just in isolated GEMM microbenchmarks.

---

## Takeaways

The main lesson is that decode GEMM needs a different optimization target from peak GEMM.

For large square GEMMs, the goal is usually to maximize MFMA efficiency inside a large, regular tile.

For decode GEMMs, the challenge is different:

```text
small M
large K
irregular N
not enough workgroups
high launch/overhead sensitivity
shape-specific best kernels
```

The mixed Split-K + Slice-K design addresses this by adding K-parallelism at two levels:

```text
Split-K: across workgroups
Slice-K: inside a workgroup
```

The Split-K barrier protocol makes global accumulation safe.  
The Slice-K LDS reduction reduces intra-block partials before global writeback.  
FlyDSL makes the design easier to specialize, tune, and maintain than a pure C++/assembly implementation.

This is not a universal GEMM replacement. It is a targeted decode GEMM path.

And that is exactly why it matters.# Mixed Split-K + Slice-K GEMM: Optimizing for LLM Decode, Not Peak TFLOPS

Most GEMM optimization stories start with a large square benchmark and end with a peak-TFLOPS number.

This one does not.

The motivation for this kernel is **large language model decode**, where GEMM shapes are often skinny, irregular, and dominated by small `M`. In decode, we frequently see `M=1`, `2`, `8`, `16`, `32`, or `64`, while `K` remains large and `N` varies by projection type. A kernel that is excellent for `4096×4096×8192` may still underutilize the GPU badly on these shapes.

The kernel discussed here is a **mixed Split-K + Slice-K FP16/BF16 GEMM** written in **FlyDSL** for AMD GPUs. Its purpose is to improve decode-oriented GEMMs by creating more parallelism along the reduction dimension while keeping synchronization and accumulation overhead controlled.

---

## The Real Target: Decode GEMM Shapes

In LLM decode, the matrix multiply usually looks like:

```text
C[M, N] = A[M, K] × B[N, K]^T
```

The problem is that `M` is often small.

Across real model workloads, the shape distribution looks very different from large square GEMM benchmarks:

| Model | Representative decode GEMM shapes |
|---|---|
| DeepSeek V3 | `M=1..256`, `N={256, 2112, 3072, 7168, 16160}`, `K={1536, 2048, 7168}` |
| GPT-OSS-120B | `M=1..256`, `N={128, 640, 2560, 2880, 5120}`, `K={512, 2048, 2880, 4096}`, often with bias |
| GLM-5 | `M={1,2,4,...,256}`, `N={32,128,256,2624,4096,6144,38720}`, `K={2048,3072,4096,6144}` |
| Kimi K2 | many small or medium `M` cases such as `M=8..512`, with `N=384/1024/2112/7168`, `K=512/7168` |
| Llama 70B / 450B | decode-critical cases include `M=1,16,32,64`, with large `N,K` such as `8192`, `16384`, `26624`, `57344` |
| Qwen 32B | `M=1..32768`, `N={100,200,800,5120,6400,12800,51200}`, `K={640,1280,3200,5120,6400,25600}` |

The key issue is GPU occupancy.

For small `M`, a normal `M×N` tiling strategy may not launch enough workgroups to fill the GPU. Even if each workgroup is efficient, the whole device can be underutilized.

So the design goal is:

> Create more useful parallelism for small-`M`, large-`K` decode GEMMs without turning reduction overhead into the new bottleneck.

That is where **Split-K** and **Slice-K** come in.

---

## Design Overview

The kernel combines two levels of K-dimension parallelism:

| Technique | Scope | Purpose |
|---|---|---|
| Split-K | Across workgroups | Increase grid-level parallelism when `M×N` does not provide enough work |
| Slice-K | Inside one workgroup | Split the K tile across warp groups and reduce partials in LDS |
| Mixed Split-K + Slice-K | Both | Improve small-`M` utilization while limiting global atomic pressure |

The reduction hierarchy is:

```text
MFMA accumulators
    ↓
Slice-K partial reduction inside LDS
    ↓
Split-K global accumulation
```

This is the core idea.

Instead of immediately sending every partial result to global memory, the kernel first reduces multiple K slices inside the workgroup through LDS. Only after that does Split-K accumulation happen globally.

---

## Split-K: More Workgroups for Small M

Split-K divides the reduction dimension across workgroups:

```text
K = K0 + K1 + ... + Ksplit-1
```

Each Split-K workgroup computes a partial output tile:

```text
C_partial_i = A[:, Ki] × B[:, Ki]^T
```

Then all partial results are accumulated into the final `C`.

This helps decode shapes such as:

```text
M=1,  N=2560, K=2880
M=8,  N=5120, K=2880
M=32, N=384,  K=7168
M=32, N=2880, K=2048
```

where the normal tile grid is too small to saturate the GPU.

However, Split-K introduces a correctness problem: multiple workgroups write to the same output tile. The kernel therefore needs a safe initialization and accumulation protocol.

---

## The Split-K Barrier Protocol

The kernel uses two global buffers:

```text
signal[tile_id]
semaphore[tile_id]
```

They implement a lightweight Split-K barrier.

The protocol has three stages.

### 1. Initialize C once

Only the first Split-K partition initializes the output tile.

If bias is enabled, it writes bias. Otherwise, it writes zero.

```text
if split_k_id == 0:
    C = bias or 0
    signal[tile_id] = 1
```

This avoids a race where another Split-K workgroup performs atomic add before `C` has been initialized.

### 2. Other Split-K partitions wait

All Split-K partitions wait until initialization is complete:

```text
while signal[tile_id] == 0:
    spin
```

After the signal is visible, each partition can safely accumulate its partial result.

### 3. The last partition resets the state

Each Split-K workgroup increments the semaphore when it reaches the accumulation phase.

The last arriving partition resets both buffers:

```text
semaphore[tile_id] = 0
signal[tile_id] = 0
```

This keeps the protocol self-contained. No separate cleanup kernel is required.

The resulting flow is:

```text
initialize C once
wait for initialization
atomic-add Split-K partials
last Split-K partition cleans up
```

This barrier is one of the most important parts of the design. It makes Split-K usable inside a tuned decode GEMM path without adding extra launches.

---

## Slice-K: Reducing Inside the Workgroup

Split-K works across workgroups. Slice-K works inside a workgroup.

The kernel allows multiple warp groups to split the local `BLOCK_K` tile. Each K-slice computes a partial accumulator. These partials are written to LDS:

```text
LDS[slice_k_id, m, n] = partial C
```

Then the workgroup reduces them:

```text
C_tile = sum over slice_k_id
```

If Split-K is disabled, this reduced value is written directly to global memory.

If Split-K is enabled, this reduced value becomes the workgroup’s Split-K partial and is accumulated globally with atomic add.

This design is useful because it avoids sending every intra-workgroup K partial to global memory. LDS handles the first level of reduction, and global atomics are only used at the Split-K boundary.

---

## Memory Pipeline and LDS Layout

The kernel follows a standard high-performance GEMM pipeline:

1. Load A from global memory.
2. Optionally stage B through LDS.
3. Load MFMA fragments.
4. Execute MFMA.
5. Prefetch the next K block.
6. Overlap global loads, LDS reads, and MFMA where possible.

There are two main data paths:

| Path | Description | When useful |
|---|---|---|
| A to LDS, B from global | Lower LDS usage, often good for skinny decode shapes |
| A and B to LDS | More regular reuse, useful for selected shapes |

The kernel also uses an XOR-based LDS swizzle to reduce bank conflicts. This matters because once the global-memory latency is hidden, LDS conflicts can become a major limiter.

---

## Why FlyDSL?

The kernel is implemented in FlyDSL rather than handwritten C++/HIP for three reasons.

### 1. Shape-specialized JIT

Decode GEMM is highly shape-sensitive. A good kernel for:

```text
M=1, N=5120, K=2880
```

is not necessarily good for:

```text
M=128, N=2880, K=2048
```

FlyDSL lets us specialize on parameters such as:

```text
dtype
N, K
TILE_M, TILE_N, TILE_K
SPLIT_K
BLOCK_M_WARPS
BLOCK_N_WARPS
BLOCK_K_WARPS
B_TO_LDS
HAS_BIAS
```

This makes it practical to generate tuned variants for different decode shapes.

### 2. Split-K and Slice-K remain readable

The Split-K semaphore protocol, Slice-K LDS reduction, optional B-to-LDS path, and bias handling are all expressed at the DSL level.

In handwritten C++ or assembly, this kind of kernel quickly becomes hard to modify. In FlyDSL, the high-level tiled structure remains visible while still allowing low-level control.

### 3. Low-level AMD control is still available

The implementation still uses architecture-specific operations where needed:

- MFMA intrinsics.
- async global-to-LDS copy.
- LDS swizzling.
- explicit scheduling hints.
- inline global load/store operations.
- atomic add for Split-K accumulation.

So FlyDSL gives a useful compromise:

```text
JIT-friendly structure + explicit GPU control
```

That is especially valuable for a shape-diverse decode workload.

---

## Kernel-Level Results on GPT-OSS BF16 GEMMs

The optimized path does not replace every existing kernel. Instead, it fills gaps in the current dispatch space.

For GPT-OSS BF16 shapes, the best backend after tuning may be ASM, Triton, native torch, skinny kernels, or FlyDSL. The important point is that the mixed Split-K/Slice-K FlyDSL kernels improve several small-`M` decode-critical cases.

Representative before/after results on GFX950:

| Shape `(M,N,K)` | Before | After | Speedup |
|---|---:|---:|---:|
| `(1,128,2880)` | ASM 4.956 us | skinny 4.391 us | **1.13×** |
| `(1,640,2880)` | ASM 7.874 us | FlyDSL 6.957 us | **1.13×** |
| `(1,2560,2880)` | ASM 9.677 us | FlyDSL 7.900 us | **1.23×** |
| `(1,2880,2048)` | ASM 9.092 us | FlyDSL 6.097 us | **1.49×** |
| `(1,2880,4096)` | Triton 10.087 us | FlyDSL 7.827 us | **1.29×** |
| `(1,5120,2880)` | ASM 11.551 us | FlyDSL 9.421 us | **1.23×** |
| `(32,2880,2048)` | ASM 9.267 us | FlyDSL 7.948 us | **1.17×** |

This is the intended use case: not a universal replacement, but a targeted kernel family that improves important decode shapes.

---

## Comparison with Reference / hipBLAS-Oriented Paths

On GFX950, the optimized dispatch path also improves several decode-oriented shapes compared with the reference path.

Selected results:

| Mode | dtype | M | N | K | Speedup |
|---|---|---:|---:|---:|---:|
| eager | FP16 | 32 | 384 | 7168 | **1.606×** |
| eager | BF16 | 32 | 384 | 7168 | **1.709×** |
| eager | FP16 | 32 | 384 | 16384 | **1.240×** |
| eager | BF16 | 32 | 384 | 16384 | **1.272×** |
| eager | FP16 | 8 | 5120 | 2880 | **1.139×** |
| eager | BF16 | 8 | 5120 | 2880 | **1.111×** |
| graph | FP16 | 32 | 384 | 7168 | **2.393×** |
| graph | BF16 | 32 | 384 | 7168 | **1.770×** |
| graph | FP16 | 32 | 384 | 16384 | **1.470×** |
| graph | BF16 | 32 | 384 | 16384 | **1.439×** |

There are also shapes where the optimized path is not faster, for example some wider-`N` cases. That is expected. The final system should dispatch per shape rather than force one implementation everywhere.

---

## End-to-End GPT-OSS-120B Impact

The kernel-level improvements also show up in model serving.

For GPT-OSS-120B, the optimized GEMM dispatch improves total token throughput across multiple tensor-parallel and concurrency settings:

| Config | Ref Avg tok/s | Opt Avg tok/s | Speedup |
|---|---:|---:|---:|
| TP1-MCC4 | 8,262.16 | 8,482.45 | **1.027×** |
| TP1-MCC8 | 13,980.48 | 14,446.98 | **1.033×** |
| TP1-MCC16 | 21,636.85 | 22,067.23 | **1.020×** |
| TP1-MCC32 | 31,782.37 | 31,884.19 | **1.003×** |
| TP2-MCC4 | 9,286.73 | 9,963.61 | **1.073×** |
| TP2-MCC8 | 16,117.64 | 16,415.76 | **1.018×** |
| TP2-MCC16 | 27,030.60 | 27,897.37 | **1.032×** |
| TP2-MCC32 | 35,261.69 | 36,825.58 | **1.044×** |

A concrete TP2-MCC4 serving run improved:

| Metric | Before | After |
|---|---:|---:|
| Total token throughput | 9,287 tok/s | 10,050 tok/s |
| Output token throughput | 844 tok/s | 914 tok/s |
| Mean TTFT | 94.98 ms | 79.05 ms |
| Mean TPOT | 3.82 ms | 3.62 ms |
| Mean E2E latency | 473.21 ms | 437.30 ms |

This is the real success criterion. The goal was not to maximize standalone GEMM TFLOPS. The goal was to improve decode throughput in an actual serving stack.

---

## Takeaways

Decode GEMM is not peak GEMM.

The important workload properties are:

```text
small M
large K
irregular N
bias in some models
shape-specific best kernels
insufficient M×N tile parallelism
```

The mixed Split-K + Slice-K kernel addresses this by adding K-parallelism at two levels:

```text
Split-K: across workgroups
Slice-K: inside a workgroup
```

The Split-K barrier ensures safe initialization and accumulation.  
The Slice-K LDS reduction reduces intra-workgroup partials before global atomics.  
FlyDSL makes the kernel easier to specialize and tune than a pure C++/assembly implementation while still exposing low-level AMD GPU controls.

The result is a practical decode GEMM path: not a universal GEMM replacement, but a targeted optimization that improves real model-serving throughput.# Mixed Split-K + Slice-K GEMM for LLM Decode on AMD GPUs

Most GEMM optimization stories are written around peak TFLOPS: large square matrices, high arithmetic intensity, and enough `M × N` tiles to saturate the whole GPU.

This kernel was built for a different target.

Our motivation is **large language model decode**, where GEMMs are often skinny, irregular, and dominated by small `M`. In decode, `M` can be `1`, `2`, `8`, `16`, `32`, or `64`, while `K` remains large and `N` depends on the projection. A kernel optimized only for large square GEMMs can leave many CUs underutilized in this regime.

The kernel discussed here is a **mixed Split-K + Slice-K FP16/BF16 GEMM** implemented in **FlyDSL** for AMD GPUs. Its goal is not to maximize standalone peak TFLOPS, but to improve the real decode GEMMs that appear in modern LLM serving.

---

## The Real Target: Decode GEMM Shapes

The GEMM computed by the kernel is:

```text
C[M, N] = A[M, K] × B[N, K]^T
```

The important detail is the shape distribution. Across real model workloads, decode GEMMs look like this:

| Model family | Representative GEMM shapes |
|---|---|
| DeepSeek V3 | `M=1..256`, `N={256, 2112, 3072, 7168, 16160}`, `K={1536, 2048, 7168}` |
| GPT-OSS-120B | `M=1..256`, `N={128, 640, 2560, 2880, 5120}`, `K={512, 2048, 2880, 4096}`, often with bias |
| GLM-5 | `M={1,2,4,...,256}`, `N={32,128,256,2624,4096,6144,38720}`, `K={2048,3072,4096,6144}` |
| Kimi K2 | Many small/medium `M` cases, for example `M=8..512`, `N=384/1024/2112/7168`, `K=512/7168` |
| Llama 70B / 450B | Decode-critical cases include `M=1,16,32,64`, with large `N,K` such as `8192`, `16384`, `26624`, `57344` |
| Qwen 32B | `M=1..32768`, `N={100,200,800,5120,6400,12800,51200}`, `K={640,1280,3200,5120,6400,25600}` |

The common pattern is:

```text
small M
large K
irregular N
shape-specific best kernel choice
```

For these shapes, a normal block GEMM may not generate enough workgroups from the `M × N` tile space. Even if each CTA is efficient, the whole GPU can be underfilled.

So the design goal becomes:

> Create more useful parallelism along `K` for small-`M` decode GEMMs, while keeping reduction overhead low.

That is why the kernel combines **Split-K** and **Slice-K**.

---

## Design Overview

The kernel introduces two levels of K-dimension parallelism:

| Technique | Scope | Purpose |
|---|---|---|
| Split-K | Across workgroups | Increase grid-level parallelism when `M × N` is too small |
| Slice-K | Inside one workgroup | Split the local K tile across warp groups |
| Mixed Split-K + Slice-K | Both | Improve decode-shape utilization while reducing global atomic pressure |

The reduction hierarchy is:

```text
MFMA accumulators
    ↓
Slice-K reduction inside LDS
    ↓
Split-K accumulation across workgroups
```

This is the central idea. Instead of sending every partial K result directly to global memory, the kernel first reduces multiple K slices inside the workgroup through LDS. Only the final per-workgroup partial participates in Split-K global accumulation.

---

## Split-K: Creating More Workgroups

Split-K partitions the reduction dimension:

```text
K = K0 + K1 + ... + Ksplit-1
```

Each Split-K workgroup computes a partial result:

```text
C_partial_i = A[:, Ki] × B[:, Ki]^T
```

The partial results are then accumulated into the same output tile.

This is useful for shapes such as:

```text
M=1,  N=2560, K=2880
M=8,  N=5120, K=2880
M=32, N=384,  K=7168
M=32, N=2880, K=2048
```

where the `M × N` tile grid alone may not expose enough parallelism.

But Split-K introduces a correctness problem: multiple workgroups write to the same output tile. The kernel solves this with a lightweight global barrier protocol.

---

## The Split-K Barrier Protocol

The kernel uses two global buffers:

```text
signal[tile_id]
semaphore[tile_id]
```

They coordinate initialization, accumulation, and cleanup.

### 1. Initialize C once

Only the first Split-K partition initializes the output tile.

If bias is enabled, it writes bias. Otherwise, it writes zero.

```text
if split_k_id == 0:
    C = bias or 0
    signal[tile_id] = 1
```

This prevents another Split-K partition from atomically adding into `C` before `C` has been initialized.

### 2. Other partitions wait

All Split-K partitions wait until initialization is visible:

```text
while signal[tile_id] == 0:
    spin
```

After that, each partition can safely accumulate its partial result.

### 3. The last partition resets the state

Each Split-K workgroup increments a semaphore when it reaches the accumulation phase.

The last arriving partition resets both buffers:

```text
semaphore[tile_id] = 0
signal[tile_id] = 0
```

This makes the protocol self-contained. No separate cleanup kernel is required.

The full flow is:

```text
initialize C once
wait for initialization
atomic-add Split-K partials
last Split-K partition cleans up
```

This mechanism is critical for using Split-K inside a production decode path, where extra launches or host-side synchronization would be too expensive.

---

## Slice-K: Reducing Inside the Workgroup

Split-K works across workgroups. Slice-K works inside one workgroup.

The kernel allows multiple warp groups to split a local `BLOCK_K` tile. Each K-slice computes its own partial accumulator. These partials are written into LDS:

```text
LDS[slice_k_id, m, n] = partial C
```

Then the workgroup reduces them:

```text
C_tile = sum over slice_k_id
```

If Split-K is disabled, this reduced value is written directly to global memory.

If Split-K is enabled, this value becomes the workgroup’s Split-K partial and is accumulated globally.

This gives a two-stage reduction:

```text
intra-workgroup reduction: LDS
inter-workgroup reduction: global atomic add
```

That is cheaper than pushing every K-slice partial directly to global memory.

---

## Memory Pipeline and LDS Layout

The kernel follows a standard high-performance GEMM pipeline:

1. Load A from global memory.
2. Optionally stage B through LDS.
3. Load MFMA fragments.
4. Execute MFMA.
5. Prefetch the next K block.
6. Overlap global loads, LDS reads, and MFMA.

There are two major data paths:

| Path | Description | Why it exists |
|---|---|---|
| A to LDS, B from global | Lower LDS usage | Often good for skinny decode shapes |
| A and B to LDS | More regular reuse | Better for some larger or reuse-heavy shapes |

The kernel also uses an XOR-style LDS swizzle to reduce bank conflicts. Once global latency is hidden, LDS bank conflicts can become a significant limiter, so the shared-memory layout matters.

---

## Why FlyDSL?

The kernel is implemented in FlyDSL rather than handwritten C++/HIP for three practical reasons.

### 1. Shape-specialized JIT

Decode GEMM is highly shape-sensitive. A good strategy for:

```text
M=1, N=5120, K=2880
```

is not necessarily good for:

```text
M=128, N=2880, K=2048
```

FlyDSL lets the kernel specialize on:

```text
dtype
N, K
TILE_M, TILE_N, TILE_K
SPLIT_K
BLOCK_M_WARPS
BLOCK_N_WARPS
BLOCK_K_WARPS
B_TO_LDS
HAS_BIAS
```

That makes it practical to generate and tune multiple variants for different decode shapes.

### 2. Split-K and Slice-K remain readable

The Split-K semaphore protocol, Slice-K LDS reduction, optional B-to-LDS path, and bias handling remain visible at the DSL level.

In handwritten C++ or assembly, this logic quickly becomes hard to maintain. FlyDSL keeps the tiled GEMM structure explicit while still allowing low-level control.

### 3. Low-level AMD control is still available

The implementation still uses hardware-specific mechanisms where needed:

- MFMA instructions.
- Async global-to-LDS copy.
- LDS swizzling.
- Explicit scheduling hints.
- Inline global load/store operations.
- Atomic add for Split-K accumulation.

So FlyDSL gives a useful middle ground:

```text
JIT-friendly structure + low-level GPU control
```

That combination is especially valuable for decode workloads with many shape-specific kernels.

---

## Kernel-Level Results on GPT-OSS BF16 GEMMs

The optimized dispatch path does not force this kernel everywhere. Instead, it selects among existing ASM kernels, Triton/native kernels, skinny kernels, and FlyDSL variants.

The mixed Split-K/Slice-K FlyDSL kernels improve several GPT-OSS BF16 decode-critical shapes on GFX950.

| Shape `(M,N,K)` | Before | After | Speedup |
|---|---:|---:|---:|
| `(1,128,2880)` | ASM 4.956 us | skinny 4.391 us | **1.13×** |
| `(1,640,2880)` | ASM 7.874 us | FlyDSL 6.957 us | **1.13×** |
| `(1,2560,2880)` | ASM 9.677 us | FlyDSL 7.900 us | **1.23×** |
| `(1,2880,2048)` | ASM 9.092 us | FlyDSL 6.097 us | **1.49×** |
| `(1,2880,4096)` | Triton 10.087 us | FlyDSL 7.827 us | **1.29×** |
| `(1,5120,2880)` | ASM 11.551 us | FlyDSL 9.421 us | **1.23×** |
| `(32,2880,2048)` | ASM 9.267 us | FlyDSL 7.948 us | **1.17×** |

The important point is not that FlyDSL wins every case. It does not. The important point is that it fills holes in the existing kernel set, especially for small-`M`, large-`K` decode GEMMs.

---

## Comparison with Reference / hipBLAS-Oriented Paths

On GFX950, the optimized path improves several decode-oriented shapes compared with the reference path.

| Mode | dtype | M | N | K | Speedup |
|---|---|---:|---:|---:|---:|
| eager | FP16 | 32 | 384 | 7168 | **1.606×** |
| eager | BF16 | 32 | 384 | 7168 | **1.709×** |
| eager | FP16 | 32 | 384 | 16384 | **1.240×** |
| eager | BF16 | 32 | 384 | 16384 | **1.272×** |
| eager | FP16 | 8 | 5120 | 2880 | **1.139×** |
| eager | BF16 | 8 | 5120 | 2880 | **1.111×** |
| graph | FP16 | 32 | 384 | 7168 | **2.393×** |
| graph | BF16 | 32 | 384 | 7168 | **1.770×** |
| graph | FP16 | 32 | 384 | 16384 | **1.470×** |
| graph | BF16 | 32 | 384 | 16384 | **1.439×** |

There are also shapes where the optimized path is not faster, for example some wide-`N` cases. That is expected. Decode GEMM needs shape-based dispatch, not a single universal kernel.

---

## End-to-End GPT-OSS-120B Impact

The kernel-level improvements translate into measurable serving gains.

For GPT-OSS-120B, the optimized GEMM dispatch improves total token throughput across multiple tensor-parallel and concurrency settings:

| Config | Ref Avg tok/s | Opt Avg tok/s | Speedup |
|---|---:|---:|---:|
| TP1-MCC4 | 8,262.16 | 8,482.45 | **1.027×** |
| TP1-MCC8 | 13,980.48 | 14,446.98 | **1.033×** |
| TP1-MCC16 | 21,636.85 | 22,067.23 | **1.020×** |
| TP1-MCC32 | 31,782.37 | 31,884.19 | **1.003×** |
| TP2-MCC4 | 9,286.73 | 9,963.61 | **1.073×** |
| TP2-MCC8 | 16,117.64 | 16,415.76 | **1.018×** |
| TP2-MCC16 | 27,030.60 | 27,897.37 | **1.032×** |
| TP2-MCC32 | 35,261.69 | 36,825.58 | **1.044×** |

A concrete TP2-MCC4 serving run improved:

| Metric | Before | After |
|---|---:|---:|
| Total token throughput | 9,287 tok/s | 10,050 tok/s |
| Output token throughput | 844 tok/s | 914 tok/s |
| Mean TTFT | 94.98 ms | 79.05 ms |
| Mean TPOT | 3.82 ms | 3.62 ms |
| Mean E2E latency | 473.21 ms | 437.30 ms |

This is the real success criterion: the optimization is visible at the model-serving level, not just in isolated GEMM benchmarks.