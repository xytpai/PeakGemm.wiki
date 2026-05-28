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