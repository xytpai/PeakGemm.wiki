# Mixed Split-K + Slice-K HGEMM on AMD GPUs: A Practical Kernel Design Walkthrough

On modern AMD GPUs, high-performance GEMM is rarely about a single trick. Once the basic tiling and MFMA mapping are in place, the hard part becomes orchestrating data movement, register pressure, synchronization, and reduction strategy so the matrix core stays busy without collapsing occupancy or flooding memory. This post walks through a concrete example of that balancing act: a mixed **Split-K + Slice-K** half-precision GEMM kernel implemented in FlyDSL for ROCm GPUs.

The kernel targets FP16 and BF16 input types, accumulates in FP32, supports an optional bias epilogue, and adapts its implementation depending on GPU architecture. More importantly, it combines two orthogonal ideas:

- **Split-K** to expose more grid-level parallelism and improve utilization when M/N parallelism is limited.
- **Slice-K** to partition the K dimension across warps inside a thread block, reducing per-warp working set and shaping the inner MFMA schedule.

Those two techniques are common individually. What makes this kernel interesting is how they are composed into one implementation without turning the reduction path into a bottleneck. The result is a kernel structure that scales across different shapes and hardware generations while staying close to the machine model.

---

## Why Mix Split-K and Slice-K?

A conventional GEMM kernel parallelizes over M and N tiles: each thread block computes one output tile `C[block_m, block_n]`. That works well when the output matrix is large enough to provide enough independent tiles to saturate the GPU. But there are two cases where that breaks down.

The first is **insufficient grid parallelism**. If M is small, or if tile sizes are large, the number of `(M, N)` tiles may not be enough to keep all compute units busy. In that case, splitting the K dimension across multiple workgroups lets several blocks cooperate on the same output tile. Each block computes a partial sum over a subset of K and then contributes to the final result through a reduction.

The second is **inner-loop pressure**. Even within a single block, the K dimension can be too large to feed efficiently into MFMA if each warp has to carry too much operand state. Slice-K addresses this by assigning different K slices to different warps in the block. Each warp computes a partial accumulation for the same M×N tile, and the block reduces those partial tiles before writing out.

These two ideas solve different problems:

- **Split-K** improves **inter-block parallelism**.
- **Slice-K** reshapes **intra-block work distribution**.

Combining them gives the kernel another degree of freedom. The cost, of course, is that now there are two reduction layers to manage:

1. **Across warps within a block** for Slice-K.
2. **Across blocks within a Split-K group** for Split-K.

This kernel handles both, using LDS for the warp-level partial reduction and atomics plus a lightweight signal/semaphore protocol for the block-level reduction.

---

## Kernel Overview

The core entry point is `compile_hgemm_kernel(...)`, which JIT-compiles a GEMM kernel specialized by shape and configuration:

- `dtype`: `fp16` or `bf16`
- `TILE_M`, `TILE_N`, `TILE_K`
- `SPLIT_K`
- `BLOCK_M_WARPS`, `BLOCK_N_WARPS`, `BLOCK_K_WARPS`
- `B_TO_LDS`: whether B is staged in LDS or loaded directly from global memory into registers
- `HAS_BIAS`: whether to fuse bias into the epilogue

The generated kernel computes:

\[
C_{m,n} = \sum_k A_{m,k} \cdot B_{n,k}
\]

with `B` stored in `(n, k)` layout, and optionally adds a bias vector over N.

Internally the kernel is specialized for the target ROCm architecture:

- On **gfx942**, it uses `mfma_f32_16x16x16bf16_1k` for BF16 or `mfma_f32_16x16x16f16` for FP16.
- On newer architectures, it uses the `16x16x32` MFMA forms and enables async global-to-LDS copy.

That architecture split is important. It changes:

- MFMA instruction shape
- DMA granularity
- Whether async copy is enabled
- How many MFMA operations are needed per warp-K step

So although the algorithmic structure stays the same, the exact pipeline is hardware-dependent.

---

## The Compute Decomposition

The kernel is built around a hierarchical tile mapping.

### Block tile

A thread block computes a tile:

- `BLOCK_M × BLOCK_N`

with a reduction depth of `BLOCK_K`.

### Warp decomposition

The block contains:

- `BLOCK_M_WARPS × BLOCK_N_WARPS × BLOCK_K_WARPS` warps

The M and N warp dimensions divide the output tile spatially. The K warp dimension is the Slice-K dimension: multiple warps cooperate on the same output tile but cover different K slices.

This means:

- each `(warp_m, warp_n)` identifies a spatial output sub-tile,
- each `warp_k` identifies a different K slice contributing to that same sub-tile.

After compute, the partial outputs from different `warp_k` warps are reduced.

### MFMA atom

At the lowest level, the kernel uses a `16×16×16` or `16×16×32` MFMA primitive. These define:

- `WMMA_M`
- `WMMA_N`
- `WMMA_K`

Each warp computes a grid of such MFMA atoms across its assigned M×N tile and iterates over K in `WARP_K_STEPS`.

This layered decomposition is what enables Slice-K cleanly. `BLOCK_K_WARPS` changes only the K partitioning inside a block, while the M/N warp structure and MFMA mapping remain stable.

---

## Architecture-Adaptive MFMA Abstraction

The kernel wraps MFMA behind two small classes:

- `WmmaHalf_m16n16k16`
- `WmmaHalf_m16n16k32`

Both expose the same interface: given `a_frag`, `b_frag`, and `c_frag`, they return the updated FP32 accumulator fragment. That abstraction hides the ISA difference between architectures while preserving explicit control over fragment layout.

For BF16, the code bitcasts fragments to the integer representation expected by the ROCm intrinsic. For FP16, it calls the FP16 MFMA path directly.

This abstraction is small, but it matters. It lets the rest of the kernel reason in terms of:

- fragment lengths
- warp steps
- pipeline structure

instead of scattering architecture-specific MFMA details throughout the inner loop.

---

## LDS Layout and Swizzle

One of the most important implementation details is the LDS layout for A and B. The kernel stores tiles in shared memory using a simple XOR swizzle:

```python
def swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)
```

This swizzle changes the column address based on the row index, effectively redistributing accesses across LDS banks. Without this, the warp-level vector loads feeding MFMA would often collide on banks and reduce throughput. The kernel applies the same swizzle when storing into LDS and when loading matrix fragments back from LDS, so the transformation is transparent to the compute path.

The key point is that the swizzle is not cosmetic. In a GEMM hot loop, LDS is often the difference between “MFMA-fed” and “MFMA-starved.” If the operand fetch path develops bank conflicts, the matrix engine goes idle even if global memory bandwidth is fine. This kernel explicitly encodes the LDS mapping rather than hoping lower layers infer one.

---

## Two Dataflow Modes: B in LDS or B Direct from Global

The kernel supports two main dataflow variants.

### 1. `B_TO_LDS = True`

Both A and B tiles are staged into LDS. This is the more symmetric path:

- A tile loaded from global → LDS
- B tile loaded from global → LDS
- warp fragments loaded from LDS
- MFMA on both operands from LDS-backed fragments

This usually improves operand reuse for B and can make the compute phase cleaner, especially when async copy is available.

### 2. `B_TO_LDS = False`

Only A is staged in LDS. B is loaded directly from global memory into warp registers during the loop.

This design trades some reuse for lower LDS consumption. It can be attractive when:

- LDS capacity is constrained
- the B access pattern is already efficient
- or the register/LDS tradeoff comes out better on a given architecture

The compile-time specialization means the kernel does not pay a runtime abstraction tax. Each variant generates a different hot loop.

---

## Async Copy and Software Pipelining

On architectures where async copy is enabled, the kernel uses `raw_ptr_buffer_load_lds` to move data directly from global memory into LDS. That avoids an intermediate register staging step and reduces instruction pressure in the hot loop.

The implementation uses **double buffering** with `STAGES = 2`:

- one LDS stage is consumed by the current iteration,
- the other is filled with data for the next K block.

The loop structure follows a standard steady-state pipeline:

1. Load current fragments from LDS.
2. Launch async copies for next stage.
3. Perform MFMA on current fragments.
4. Barrier.
5. Advance to next stage.

For A and B, this becomes a producer-consumer pipeline between global memory, LDS, and MFMA.

The non-async path still uses software pipelining, but with explicit register loads followed by LDS stores. The code keeps both paths because hardware generation changes the right tradeoff. On some GPUs the async route is clearly superior; on others the older path is still appropriate.

---

## Scheduling the Hot Loop

A notable part of the implementation is that the kernel doesn’t just issue loads and MFMA blindly. It has an explicit scheduling model through the small `OnlineScheduler` helper.

This scheduler tracks how many events remain in different instruction categories and emits scheduling hints such as:

- `rocdl.sched_vmem(...)`
- `rocdl.sched_dsrd(...)`
- `rocdl.sched_dswr(...)`
- `rocdl.sched_mfma(...)`
- `rocdl.sched_barrier(...)`

This is not a full scheduler in the compiler-theory sense. It is a practical mechanism for shaping the instruction mix and reducing long idle gaps in the matrix pipeline.

For example, in the `B_TO_LDS=True` path, the scheduler estimates:

- total MFMA count in the iteration
- number of A async-copy operations
- number of B async-copy operations

Then it interleaves them so memory instructions and MFMA progress together. In the `B_TO_LDS=False` path, it similarly balances A loads/stores, B global loads, and MFMA.

This matters because once you are close to peak, “correct” instruction order is not enough. The matrix engine can still go underfed if dependent instructions cluster badly. Making scheduling explicit is one of the core ideas behind this kernel.

---

## Slice-K Inside the Block

Now let’s look at the first of the two reduction dimensions.

When `BLOCK_K_WARPS > 1`, the block is in **Slice-K mode**. Each K-warp computes a partial accumulation over a disjoint slice of the K range. All K-warps target the same logical output tile.

The implementation does not try to fuse these partial sums in registers across warps. Instead, after the MFMA loop, each warp writes its FP16/BF16-converted partial tile into LDS:

```python
cs_[wid_k, lds_m_idx, lds_n_idx] = val
```

The LDS tensor `cs_` is shaped as:

- `(BLOCK_K_WARPS, BLOCK_M, BLOCK_N)`

So Slice-K reduction becomes a simple per-element sum across the first dimension in the epilogue. Each thread responsible for a vector of C values loads the partial value from `cs_[0, ...]` and adds contributions from `cs_[1, ...]`, `cs_[2, ...]`, and so on.

This design is straightforward and robust:

- MFMA stays local to each warp.
- Warp cooperation happens only at the end.
- Reduction cost scales with output writeback, not with the full K loop.

In other words, Slice-K changes the structure of compute without contaminating the hot loop with cross-warp coordination.

---

## Split-K Across Blocks

The second reduction dimension is **Split-K**, enabled when `SPLIT_K > 1`.

Here the K dimension is divided across the grid’s Y dimension. Each block at `(block_idx.x, block_idx.y)` computes only a fraction of the K range:

```python
ks = k // SPLIT_K
ks_begin = block_idx.y * ks
```

Each Split-K block produces a partial result for the same output tile. Those partial results must be combined across blocks.

The kernel chooses a pragmatic strategy:

- the first arriving Split-K block initializes the C tile,
- later blocks atomically accumulate into C.

But because initialization must happen exactly once, the kernel uses a lightweight **signal + semaphore** mechanism.

### `zero_c()`

If Split-K is enabled, blocks in the same Split-K group cooperate to zero the destination tile before accumulation. The first K-slice block (`ks_idx == 0`) writes zeros, or bias values if bias fusion is enabled.

After initialization, thread 0 writes a signal value to indicate that C is ready for accumulation.

### `split_k_barrier()`

Other Split-K blocks spin until that signal is visible. Once the tile is initialized, each block reduces its Slice-K partials from LDS and atomically adds them into global C.

At the end, thread 0 performs an atomic increment on the semaphore. The last Split-K block to arrive resets both semaphore and signal for future reuse.

This protocol avoids a full device-wide synchronization primitive while preserving correctness. It is simple enough to implement with existing atomics and global memory polling, and localized enough that it scales naturally with the tile grid.

---

## Why This Split-K Design Is Reasonable

Split-K reductions can easily become the ugliest part of a GEMM kernel. You typically have three options:

1. Write each partial result to a workspace, then launch a second reduction kernel.
2. Atomically accumulate everything directly into C.
3. Use a more elaborate software synchronization scheme to initialize and accumulate in one pass.

This kernel chooses option 3, but in a restrained way.

It avoids an external workspace and second kernel launch, which reduces overhead and simplifies integration. At the same time, it does not atomically update every scalar accumulation during the MFMA loop—that would be disastrous for performance. Instead, it keeps the hot loop purely local and performs atomic updates only in the final writeback phase, after the full tile partial has been formed.

That is the right granularity. Expensive synchronization is pushed out of the steady-state math loop and into the epilogue, where its amortized cost is much lower.

---

## Epilogue and Bias Fusion

The kernel has two epilogue paths.

### Non-Split-K path

When Split-K is disabled, the epilogue is straightforward:

1. reduce Slice-K partials from LDS if needed,
2. optionally add bias,
3. store the result to global C.

### Split-K path

When Split-K is enabled:

1. wait until zero/bias initialization is complete,
2. reduce Slice-K partials from LDS,
3. atomically add the final vector into global C.

The atomic accumulation is done in packed vector pairs (`vec2`) using LLVM atomic RMW with floating-point add. That reduces atomic granularity overhead relative to scalar updates while staying aligned with the output datatype.

Bias handling is also nicely integrated. In non-Split-K mode, bias is added during the final store. In Split-K mode, bias is injected during the initialization phase so it appears exactly once, not once per K-split.

That is a subtle but important correctness detail. If bias were added in every Split-K block’s epilogue, the output would be wrong by a factor of `SPLIT_K`.

---

## Resource Model: Registers, LDS, and Threads

The kernel’s configuration logic contains a lot of assertions, and they are worth paying attention to. They encode the operating envelope of the design:

- maximum thread-block size
- valid tile divisibility
- K-step consistency
- LDS capacity bounds
- vectorization constraints

This is not defensive programming for its own sake. GEMM kernels are fundamentally resource-constrained designs. If a tile shape violates one of these relationships, performance usually degrades before correctness does. The assertions keep the generated kernel inside a region where:

- LDS fits,
- vector loads are aligned,
- MFMA mapping is complete,
- and block-level work decomposition remains balanced.

The most important tradeoffs are:

### Larger tiles
Pros:
- more data reuse
- less scheduling overhead
- fewer prologue/epilogue costs

Cons:
- more LDS
- more registers
- lower occupancy

### More K-warps (Slice-K)
Pros:
- reduced per-warp K working set
- more flexible inner-loop scheduling
- better use of large blocks in some shapes

Cons:
- more partial-tile reduction in LDS
- more shared-memory traffic in epilogue

### More Split-K
Pros:
- more grid parallelism
- better utilization for small-M or limited tile count

Cons:
- atomic reduction overhead
- synchronization cost
- more pressure on output memory path

This kernel is valuable because it exposes all three knobs in one design rather than hardcoding one fixed tradeoff.

---

## What the Kernel Gets Right

From a kernel-design perspective, several things stand out.

### 1. The hot loop stays clean
The MFMA loop is not polluted by Split-K synchronization or cross-warp reduction logic. All of that is deferred to the epilogue. That is exactly what you want.

### 2. Slice-K is implemented at the right level
It partitions warp work without changing the fundamental M/N tile structure. That keeps the compute mapping regular.

### 3. Split-K initialization is fused
Using the signal/semaphore path avoids a separate reduction or initialization kernel, which is particularly valuable for inference-style workloads where launch overhead matters.

### 4. The implementation is architecture-aware but not architecture-fragmented
The `gfx942` versus non-`gfx942` behavior changes the MFMA primitive and copy pipeline, but the overall structure remains unified.

### 5. LDS layout is explicit
The swizzle is encoded directly in the operand movement path, which is how high-performance GEMM kernels should be written.

---

## Where This Design Is Most Useful

A mixed Split-K + Slice-K kernel is not always the best default for every GEMM shape. But it is particularly useful in several common scenarios.

### Small or moderate M
When M is not large enough to produce enough block tiles, Split-K recovers parallelism by adding work along the reduction dimension.

### Deep K
Large-K GEMMs benefit from both techniques:
- Split-K creates more blocks,
- Slice-K controls per-warp workload and can improve inner-loop structure.

### Throughput-critical inference kernels
Many inference workloads have awkward aspect ratios and strict launch overhead constraints. A one-pass kernel with fused initialization, optional bias, and no external reduction workspace is operationally attractive.

### Architecture-tuned backends
This design works well inside a compiler or DSL stack where the autotuner can select:
- tile size,
- Slice-K degree,
- Split-K degree,
- and B staging policy.

The kernel is clearly written with that use case in mind.

---

## What to Measure When Tuning It

If you are tuning this kernel or adapting the design, the most important measurements are not just TFLOPS.

You should watch:

- **MFMA utilization**: is the matrix engine continuously fed?
- **LDS throughput and bank conflicts**: is the swizzle doing its job?
- **VGPR pressure and occupancy**: are larger tiles or more staging causing spills?
- **atomic throughput in Split-K epilogue**: is output accumulation becoming dominant?
- **global-load efficiency for B** in the direct-load path
- **barrier overhead** when `BLOCK_K_WARPS` or `SPLIT_K` increases

The right Split-K value is shape-dependent. Too small, and you leave utilization on the table. Too large, and atomic overhead erases the gain. The same is true for Slice-K: a moderate value can help balance the block, but an excessive one turns the epilogue into a reduction kernel.

So this is a classic tuning problem: the kernel exposes the right knobs, but the best point must be measured.

---

## A Good Mental Model for the Kernel

One useful way to think about this implementation is as a **two-level reduction GEMM**:

- **Level 1: warp-local GEMM fragments**
  - each warp performs MFMA over its assigned K slice

- **Level 2: block-local Slice-K reduction**
  - partial tiles are reduced through LDS across K-warps

- **Level 3: grid-level Split-K reduction**
  - partial block results are accumulated into global C with atomics

The key design principle is that each reduction level is handled at the cheapest reasonable memory scope:

- warp-local in registers,
- block-local in LDS,
- grid-local in global memory atomics.

That hierarchy is exactly what makes the combined design practical.

---

## Final Thoughts

This mixed Split-K + Slice-K HGEMM kernel is a strong example of what explicit block-level kernel programming enables on AMD GPUs. It does not rely on a single magical optimization. Instead, it composes several hardware-conscious decisions:

- MFMA-specialized warp decomposition
- architecture-adaptive async copy
- swizzled LDS layout
- software-pipelined operand staging
- warp-partitioned Slice-K compute
- block-cooperative Split-K initialization and reduction
- optional fused bias

The result is a kernel that is not only fast, but structurally extensible. You can imagine this design growing in several directions:

- more epilogues such as activation or scaling
- better workgroup swizzling for cache reuse
- autotuned Split-K / Slice-K selection
- architecture-specific scheduling refinements
- support for quantized operand formats

For developers building compiler-generated or template-generated GEMM kernels, that is the real value of this implementation. It shows how to combine two forms of K-partitioning in one coherent design without sacrificing the integrity of the hot loop.

If plain tiled GEMM is the starting point, this kernel is the next step: not just computing matrix products, but managing the reduction hierarchy as a first-class performance problem.

---

## Summary

This post explained an AMD GPU HGEMM kernel that combines **Split-K** and **Slice-K** in one implementation. **Slice-K** partitions the K dimension across warps within a block and reduces partial results in LDS. **Split-K** partitions K across blocks and reduces partial block results through a signal/semaphore protocol plus atomic accumulation into C. Around that reduction structure, the kernel uses architecture-specific MFMA selection, optional async global-to-LDS copy, software pipelining, and a swizzled LDS layout to keep the matrix core fed efficiently. The main lesson is that mixed K-partitioning works well when each reduction layer is handled at the right scope: registers for warp-local math, LDS for block-local partial sums, and global atomics only in the final epilogue.