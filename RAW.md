把这个mixed spk slicek 写一篇技术blog

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
from abc import ABC, abstractmethod

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm, memref, scf
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import (
    arith,
    buffer_ops,
    const_expr,
    gpu,
    range_constexpr,
    rocdl,
    vector,
)
from flydsl.expr.typing import T
from flydsl.runtime.device import get_rocm_arch
from flydsl.utils.smem_allocator import SMEM_CAPACITY_MAP, SmemAllocator, SmemPtr

from .tensor_shim import GTensor, STensor, get_dtype_in_kernel

SPLIT_K_SEMAPHORE_MAX_LEN = 256


def swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


class WmmaHalfBase(ABC):
    @abstractmethod
    def __init__(self, dtype: str):
        pass

    @abstractmethod
    def __call__(self, a_frag, b_frag, c_frag):
        pass


class WmmaHalf_m16n16k16(WmmaHalfBase):
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    WMMA_A_FRAG_VALUES = 4
    WMMA_B_FRAG_VALUES = 4
    WMMA_C_FRAG_VALUES = 4

    def __init__(self, dtype: str):
        self.dtype = dtype

    def __call__(self, a_frag, b_frag, c_frag):
        if self.dtype == "bf16":
            a_frag_vi16 = vector.bitcast(T.vec(self.WMMA_A_FRAG_VALUES, T.i16), a_frag)
            b_frag_vi16 = vector.bitcast(T.vec(self.WMMA_B_FRAG_VALUES, T.i16), b_frag)
            return rocdl.mfma_f32_16x16x16bf16_1k(
                T.f32x4, [a_frag_vi16, b_frag_vi16, c_frag, 0, 0, 0]
            )
        return rocdl.mfma_f32_16x16x16f16(
            T.vec(self.WMMA_C_FRAG_VALUES, T.f32), [a_frag, b_frag, c_frag, 0, 0, 0]
        )


class WmmaHalf_m16n16k32(WmmaHalfBase):
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 32
    WMMA_A_FRAG_VALUES = 8
    WMMA_B_FRAG_VALUES = 8
    WMMA_C_FRAG_VALUES = 4

    def __init__(self, dtype: str):
        self.dtype = dtype

    def __call__(self, a_frag, b_frag, c_frag):
        if self.dtype == "bf16":
            return rocdl.mfma_f32_16x16x32_bf16(
                T.vec(self.WMMA_C_FRAG_VALUES, T.f32), [a_frag, b_frag, c_frag, 0, 0, 0]
            )
        return rocdl.mfma_f32_16x16x32_f16(
            T.vec(self.WMMA_C_FRAG_VALUES, T.f32), [a_frag, b_frag, c_frag, 0, 0, 0]
        )


class OnlineScheduler:
    def __init__(self, total_signals: int, init_count: int = 0):
        self.total_signals = total_signals
        self.current_signal_id = init_count
        self.remaining = init_count

    def release(self, count: int):
        count = min(count, self.total_signals - self.current_signal_id)
        self.current_signal_id += count
        self.remaining += count

    def consume(self, count: int):
        count = min(count, self.remaining)
        self.remaining -= count
        return count


@functools.lru_cache(maxsize=1024)
def compile_hgemm_kernel(
    dtype: str,
    n: int,
    k: int,
    TILE_M: int = 128,
    TILE_N: int = 128,
    TILE_K: int = 64,
    SPLIT_K: int = 1,
    BLOCK_M_WARPS: int = 2,
    BLOCK_N_WARPS: int = 2,
    BLOCK_K_WARPS: int = 1,
    B_TO_LDS: bool = False,
    HAS_BIAS: bool = False,
):
    assert BLOCK_M_WARPS * BLOCK_N_WARPS * BLOCK_K_WARPS <= 8
    assert TILE_M * TILE_N * TILE_K <= 256 * 256 * 64
    if (TILE_M == 256) and (TILE_N == 256):
        assert (TILE_K == 64) and (SPLIT_K == 1)
    N_BLOCKS = n // TILE_N
    assert (N_BLOCKS >= 1) and (n % TILE_N == 0)
    IS_SPLIT_K = SPLIT_K > 1
    IS_SLICE_K = BLOCK_K_WARPS > 1
    BLOCK_K = TILE_K
    assert (k % SPLIT_K == 0) and (k // SPLIT_K >= 1)
    ks = k // SPLIT_K
    assert (ks % BLOCK_K == 0) and (ks // BLOCK_K >= 1)
    assert BLOCK_K >= 32
    GPU_ARCH = get_rocm_arch()
    if GPU_ARCH == "gfx942":
        WMMA_IMPL = WmmaHalf_m16n16k16(dtype)
        DMA_BYTES = 4
        MFMA_PER_WARP_K = 2
        ASYNC_COPY = False
    else:
        WMMA_IMPL = WmmaHalf_m16n16k32(dtype)
        DMA_BYTES = 16
        MFMA_PER_WARP_K = 1
        ASYNC_COPY = True

    # Fixed parameters:
    WARP_SIZE = 64
    DTYPE_BYTES = 2
    LDG_VEC_SIZE = 8
    STAGES = 2

    # Propagated parameters:
    WMMA_M = WMMA_IMPL.WMMA_M
    WMMA_N = WMMA_IMPL.WMMA_N
    WMMA_K = WMMA_IMPL.WMMA_K
    WMMA_A_FRAG_VALUES = WMMA_IMPL.WMMA_A_FRAG_VALUES
    WMMA_B_FRAG_VALUES = WMMA_IMPL.WMMA_B_FRAG_VALUES
    WMMA_C_FRAG_VALUES = WMMA_IMPL.WMMA_C_FRAG_VALUES
    WARP_ATOM_M = WMMA_M
    WARP_ATOM_N = WMMA_N
    WARP_ATOM_K = WMMA_K * MFMA_PER_WARP_K
    BLOCK_K_LOOPS = ks // BLOCK_K
    WARP_GROUP_K = BLOCK_K_WARPS * WARP_ATOM_K
    WARP_K_STEPS = BLOCK_K // WARP_GROUP_K
    assert (BLOCK_K % WARP_GROUP_K == 0) and (WARP_K_STEPS >= 1)
    K_SLICE = BLOCK_K // BLOCK_K_WARPS
    assert K_SLICE % WARP_ATOM_K == 0
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * BLOCK_K_WARPS * WARP_SIZE
    BLOCK_MN_WARPS = BLOCK_M_WARPS * BLOCK_N_WARPS
    WARP_M_STEPS = TILE_M // BLOCK_M_WARPS // WARP_ATOM_M
    WARP_N_STEPS = TILE_N // BLOCK_N_WARPS // WARP_ATOM_N
    assert (WARP_M_STEPS >= 1) and (WARP_N_STEPS >= 1)
    assert TILE_M % (BLOCK_M_WARPS * WARP_ATOM_M) == 0
    assert TILE_N % (BLOCK_N_WARPS * WARP_ATOM_N) == 0
    WARP_M = WARP_M_STEPS * WARP_ATOM_M
    WARP_N = WARP_N_STEPS * WARP_ATOM_N
    BLOCK_M = BLOCK_M_WARPS * WARP_M
    BLOCK_N = BLOCK_N_WARPS * WARP_N
    assert (n >= BLOCK_N) and (n % BLOCK_N == 0)
    BLOCK_MK_SIZE = BLOCK_M * BLOCK_K
    BLOCK_NK_SIZE = BLOCK_N * BLOCK_K
    BLOCK_MN_SIZE = BLOCK_M * BLOCK_N
    LDG_A_X_THREADS = BLOCK_K // LDG_VEC_SIZE
    LDG_B_X_THREADS = BLOCK_K // LDG_VEC_SIZE
    LDG_C_X_THREADS = BLOCK_N // LDG_VEC_SIZE
    BLOCK_VECS = LDG_VEC_SIZE * BLOCK_THREADS
    LDG_REG_A_COUNT = BLOCK_MK_SIZE // BLOCK_VECS
    LDG_REG_B_COUNT = BLOCK_NK_SIZE // BLOCK_VECS
    LDG_REG_C_COUNT = BLOCK_MN_SIZE // BLOCK_VECS
    assert (LDG_REG_A_COUNT >= 1) and (LDG_REG_B_COUNT >= 1) and (LDG_REG_C_COUNT >= 1)
    assert BLOCK_MK_SIZE % BLOCK_VECS == 0
    assert BLOCK_NK_SIZE % BLOCK_VECS == 0
    assert BLOCK_MN_SIZE % BLOCK_VECS == 0
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES

    # LDS parameters:
    allocator = SmemAllocator(None, arch=GPU_ARCH, global_sym_name="smem")
    smem_a_offset = allocator._align(allocator.ptr, 16)
    AS_BYTES = STAGES * BLOCK_M * BLOCK_K * DTYPE_BYTES
    allocator.ptr = smem_a_offset + AS_BYTES
    SMEM_USE = AS_BYTES
    if B_TO_LDS:
        smem_b_offset = allocator._align(allocator.ptr, 16)
        allocator.ptr = smem_b_offset + STAGES * BLOCK_N * BLOCK_K * DTYPE_BYTES
        SMEM_USE += STAGES * BLOCK_N * BLOCK_K * DTYPE_BYTES
    SMEM_USE_ = max(SMEM_USE, BLOCK_K_WARPS * BLOCK_M * BLOCK_N * DTYPE_BYTES)
    allocator.ptr += SMEM_USE_ - SMEM_USE
    assert SMEM_USE_ <= SMEM_CAPACITY_MAP[GPU_ARCH]
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_A_COUNT_AS = BLOCK_MK_SIZE // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_B_COUNT_AS = BLOCK_NK_SIZE // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS

    KERNEL_NAME = f"hgemm_{dtype}_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_W{BLOCK_M_WARPS}x{BLOCK_N_WARPS}x{BLOCK_K_WARPS}_S{STAGES}_BT_BLDS{int(B_TO_LDS)}"
    KERNEL_NAME += "_AS0" if not ASYNC_COPY else "_AS1"
    KERNEL_NAME += f"_SPK{SPLIT_K}"
    if HAS_BIAS:
        KERNEL_NAME += "_BIAS"

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def hgemm_kernel(
        C: fx.Tensor,
        A: fx.Tensor,
        B: fx.Tensor,
        BIAS: fx.Tensor,
        m: fx.Int32,
        semaphore: fx.Tensor,
        signal: fx.Tensor,
    ):
        dtype_ = get_dtype_in_kernel(dtype)
        c_zero_d = arith.constant(0.0, type=dtype_)
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))

        A_ = GTensor(A, dtype=dtype_, shape=(-1, k))
        B_ = GTensor(B, dtype=dtype_, shape=(n, k))
        C_ = GTensor(C, dtype=dtype_, shape=(-1, n))
        if const_expr(HAS_BIAS):
            BIAS_ = GTensor(BIAS, dtype=dtype_, shape=(n,))
        base_ptr = allocator.get_base()
        smem_a_ptr = SmemPtr(
            base_ptr, smem_a_offset, dtype_, shape=(STAGES * BLOCK_M * BLOCK_K,)
        )
        as_ = STensor(smem_a_ptr, dtype_, shape=(STAGES, BLOCK_M, BLOCK_K))
        if const_expr(B_TO_LDS):
            smem_b_ptr = SmemPtr(
                base_ptr, smem_b_offset, dtype_, shape=(STAGES * BLOCK_N * BLOCK_K,)
            )
            bs_ = STensor(smem_b_ptr, dtype_, shape=(STAGES, BLOCK_N, BLOCK_K))
        smem_c_ptr = SmemPtr(
            base_ptr, smem_a_offset, dtype_, shape=(BLOCK_K_WARPS * BLOCK_M * BLOCK_N,)
        )
        cs_ = STensor(smem_c_ptr, dtype_, shape=(BLOCK_K_WARPS, BLOCK_M, BLOCK_N))
        if const_expr(IS_SPLIT_K):
            semaphore_ = GTensor(semaphore, dtype=T.i32, shape=(-1,))
            signal_ = GTensor(signal, dtype=T.i32, shape=(-1,))
            signal_idx = fx.Int32(fx.block_idx.x)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        wid_mn = wid % BLOCK_MN_WARPS
        wid_k = wid // BLOCK_MN_WARPS
        w_tid = tid % WARP_SIZE

        def swizzle_for_cache_reuse(pid):
            # Do nothing currently
            return pid // N_BLOCKS, pid % N_BLOCKS

        block_m_idx, block_n_idx = swizzle_for_cache_reuse(fx.block_idx.x)
        ks_idx = fx.Index(fx.block_idx.y)
        ks_begin = arith.index_cast(T.i32, ks_idx * ks)

        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)

        warp_m_idx = wid_mn // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid_mn % BLOCK_N_WARPS * WARP_N
        ldmatrix_a_m_idx = w_tid % WMMA_M
        ldmatrix_a_k_vec_idx = w_tid // WMMA_M * WMMA_A_FRAG_VALUES * MFMA_PER_WARP_K
        ldmatrix_b_n_idx = w_tid % WMMA_N
        ldmatrix_b_k_vec_idx = w_tid // WMMA_N * WMMA_B_FRAG_VALUES * MFMA_PER_WARP_K
        warp_k_slice_base = wid_k * K_SLICE
        A_FRAGS_LEN = WARP_K_STEPS * WARP_M_STEPS
        B_FRAGS_LEN = WARP_K_STEPS * WARP_N_STEPS
        C_FRAGS_LEN = WARP_M_STEPS * WARP_N_STEPS
        c_frags = [acc_init] * C_FRAGS_LEN

        def get_llvm_ptr(
            ptr, offset, dtype_bytes, ptr_type=ir.Type.parse("!llvm.ptr<1>")
        ):
            base_ptr = fly.extract_aligned_pointer_as_index(ptr_type, ptr)
            base_ptr = llvm.PtrToIntOp(T.i64, base_ptr).result
            byte_offset = arith.index_cast(
                T.i64, fx.Index(offset) * fx.Index(dtype_bytes)
            )
            llvm_ptr = llvm.AddOp(
                base_ptr, byte_offset, llvm.IntegerOverflowFlags(0)
            ).result
            llvm_ptr = llvm.IntToPtrOp(ptr_type, llvm_ptr).result
            ptr_v = (
                llvm_ptr._value if const_expr(hasattr(llvm_ptr, "_value")) else llvm_ptr
            )
            return ptr_v

        def zero_c():
            # zero c if current block is the first block
            is_t0_cond = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(tid), fx.Index(0))
            cond_ks0 = arith.cmpi(arith.CmpIPredicate.eq, ks_idx, fx.Index(0))
            cond_ks0_if = scf.IfOp(cond_ks0, results_=[], has_else=False)
            with ir.InsertionPoint(cond_ks0_if.then_block):
                zero_vec = vector.broadcast(T.vec(LDG_VEC_SIZE, dtype_), c_zero_d)
                for i in range_constexpr(LDG_REG_C_COUNT):
                    global_tid = BLOCK_THREADS * i + tid
                    m_local_idx = global_tid // LDG_C_X_THREADS
                    n_local_idx = global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE
                    row_idx = m_offset + fx.Index(m_local_idx)
                    init_vec = zero_vec
                    if const_expr(HAS_BIAS):
                        init_vec = BIAS_.vec_load(
                            (n_offset + n_local_idx,), LDG_VEC_SIZE
                        )
                    cond_boundary = arith.cmpi(
                        arith.CmpIPredicate.ult, row_idx, fx.Index(m)
                    )
                    cond_boundary_if = scf.IfOp(
                        cond_boundary, results_=[], has_else=False
                    )
                    with ir.InsertionPoint(cond_boundary_if.then_block):
                        bytes_offset = C_.linear_offset(
                            (row_idx, n_offset + n_local_idx)
                        )
                        bytes_offset_i32 = arith.index_cast(T.i32, bytes_offset)
                        c_ptr = get_llvm_ptr(C, bytes_offset_i32, DTYPE_BYTES)
                        llvm.InlineAsmOp(
                            None,
                            [c_ptr, init_vec],
                            "global_store_dwordx4 $0, $1, off sc0 sc1",
                            "v,v",
                            has_side_effects=True,
                        )
                        scf.YieldOp([])
                gpu.barrier()
                # trigger signal when zeroc is done by the first arrived block
                is_t0_cond_if = scf.IfOp(is_t0_cond, results_=[], has_else=False)
                with ir.InsertionPoint(is_t0_cond_if.then_block):
                    signal_ptr = get_llvm_ptr(signal, signal_idx, 4)
                    llvm.InlineAsmOp(
                        None,
                        [signal_ptr, arith.constant(1, type=T.i32)],
                        "global_store_dword $0, $1, off sc0 sc1",
                        "v,v",
                        has_side_effects=True,
                    )
                    scf.YieldOp([])
                gpu.barrier()
                scf.YieldOp([])

        def split_k_barrier():
            # spin-wait until signal triggered
            is_t0_cond = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(tid), fx.Index(0))
            is_t0_cond_if = scf.IfOp(is_t0_cond, results_=[], has_else=False)
            with ir.InsertionPoint(is_t0_cond_if.then_block):
                init_cur = arith.constant(0, type=T.i32)
                w = scf.WhileOp([T.i32], [init_cur])
                before = ir.Block.create_at_start(w.before, [T.i32])
                after = ir.Block.create_at_start(w.after, [T.i32])
                with ir.InsertionPoint(before):
                    cur = before.arguments[0]
                    need_wait = arith.CmpIOp(
                        arith.CmpIPredicate.eq, cur, arith.constant(0, type=T.i32)
                    ).result
                    scf.ConditionOp(need_wait, [cur])
                with ir.InsertionPoint(after):
                    signal_ptr = get_llvm_ptr(signal, signal_idx, 4)
                    data = llvm.InlineAsmOp(
                        T.i32,
                        [signal_ptr],
                        "global_load_dword $0, $1, off sc1",
                        "=v,v",
                        has_side_effects=True,
                    ).result
                    rocdl.s_waitcnt(0)
                    scf.YieldOp([data])
                scf.YieldOp([])
            rocdl.sched_barrier(0)
            gpu.barrier()
            # clean semaphore and signal if this is the last block within split-k group
            is_t0_cond_if = scf.IfOp(is_t0_cond, results_=[], has_else=False)
            with ir.InsertionPoint(is_t0_cond_if.then_block):
                semaphore_ptr = get_llvm_ptr(semaphore, signal_idx, 4)
                arrive_idx = llvm.AtomicRMWOp(
                    llvm.AtomicBinOp.add,
                    semaphore_ptr,
                    arith.constant(1, type=T.i32),
                    llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                    alignment=4,
                ).result
                cond_ksl = arith.cmpi(
                    arith.CmpIPredicate.eq, fx.Index(arrive_idx), fx.Index(SPLIT_K - 1)
                )
                cond_ksl_if = scf.IfOp(cond_ksl, results_=[], has_else=False)
                with ir.InsertionPoint(cond_ksl_if.then_block):
                    semaphore_[signal_idx] = arith.constant(0, type=T.i32)
                    signal_[signal_idx] = arith.constant(0, type=T.i32)
                    scf.YieldOp([])
                scf.YieldOp([])
            gpu.barrier()

        def ldg_a(k_offset):
            vecs = []
            for i in range_constexpr(LDG_REG_A_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                m_local_idx = global_tid // LDG_A_X_THREADS
                k_local_idx = global_tid % LDG_A_X_THREADS * LDG_VEC_SIZE
                row_idx = m_offset + fx.Index(m_local_idx)
                safe_row_idx = arith.select(
                    arith.cmpi(arith.CmpIPredicate.ult, row_idx, fx.Index(m)),
                    row_idx,
                    fx.Index(0),
                )
                col_idx = fx.Index(k_offset + k_local_idx)
                vec = A_.vec_load((safe_row_idx, col_idx), LDG_VEC_SIZE)
                vecs.append(vec)
            return vecs

        def sts_a(vecs, lds_stage):
            for i in range_constexpr(LDG_REG_A_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                m_local_idx = global_tid // LDG_A_X_THREADS
                k_local_idx = global_tid % LDG_A_X_THREADS * LDG_VEC_SIZE
                col_in_bytes = k_local_idx * DTYPE_BYTES
                col_in_bytes = swizzle_xor16(m_local_idx, col_in_bytes, k_blocks16)
                as_.vec_store(
                    (fx.Index(lds_stage), m_local_idx, col_in_bytes // DTYPE_BYTES),
                    vecs[i],
                    LDG_VEC_SIZE,
                )

        def ldg_b(k_offset):
            vecs = []
            for i in range_constexpr(LDG_REG_B_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                n_local_idx = global_tid // LDG_B_X_THREADS
                k_local_idx = global_tid % LDG_B_X_THREADS * LDG_VEC_SIZE
                row_idx = n_offset + fx.Index(n_local_idx)
                safe_row_idx = arith.select(
                    arith.cmpi(arith.CmpIPredicate.ult, row_idx, fx.Index(n)),
                    row_idx,
                    fx.Index(0),
                )
                col_idx = fx.Index(k_offset + k_local_idx)
                vec = B_.vec_load((safe_row_idx, col_idx), LDG_VEC_SIZE)
                vecs.append(vec)
            return vecs

        def sts_b(vecs, lds_stage):
            for i in range_constexpr(LDG_REG_B_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                n_local_idx = global_tid // LDG_B_X_THREADS
                k_local_idx = global_tid % LDG_B_X_THREADS * LDG_VEC_SIZE
                col_in_bytes = k_local_idx * DTYPE_BYTES
                col_in_bytes = swizzle_xor16(n_local_idx, col_in_bytes, k_blocks16)
                bs_.vec_store(
                    (fx.Index(lds_stage), n_local_idx, col_in_bytes // DTYPE_BYTES),
                    vecs[i],
                    LDG_VEC_SIZE,
                )

        def get_dma_copy_warp_offset():
            warp_offset = rocdl.readfirstlane(
                T.i64,
                arith.index_cast(
                    T.i64,
                    fx.Index(wid) * arith.constant(WARP_SIZE * DMA_BYTES, index=True),
                ),
            )
            return warp_offset

        def ldg_sts_a_async(k_offset, lds_stage):
            for i in range_constexpr(LDG_REG_A_COUNT_AS):
                global_tid = BLOCK_THREADS * i + tid
                m_local_idx = global_tid // LDG_A_X_THREADS_AS
                k_local_idx = global_tid % LDG_A_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
                col_in_bytes = k_local_idx * DTYPE_BYTES
                col_in_bytes = swizzle_xor16(m_local_idx, col_in_bytes, k_blocks16)
                row_idx = m_offset + fx.Index(m_local_idx)
                safe_row_idx = arith.select(
                    arith.cmpi(arith.CmpIPredicate.ult, row_idx, fx.Index(m)),
                    row_idx,
                    fx.Index(0),
                )
                col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
                # get offset
                global_offset = A_.linear_offset((safe_row_idx, col_idx)) * DTYPE_BYTES
                global_offset = arith.index_cast(T.i32, global_offset)
                # get lds ptr
                if const_expr(i == 0):
                    lds_offset = (
                        as_.linear_offset((fx.Index(lds_stage), 0, 0)) * DTYPE_BYTES
                    )
                    lds_base = (
                        memref.extract_aligned_pointer_as_index(as_.memptr) + lds_offset
                    )
                    lds_ptr_base = buffer_ops.create_llvm_ptr(
                        arith.index_cast(T.i64, lds_base), address_space=3
                    )
                    lds_ptr = buffer_ops.get_element_ptr(lds_ptr_base, warp_offset)
                else:
                    lds_ptr = buffer_ops.get_element_ptr(
                        lds_ptr,
                        static_byte_offset=BLOCK_THREADS * DMA_BYTES,
                    )
                # dma copy
                rocdl.raw_ptr_buffer_load_lds(
                    A_.rsrc,
                    lds_ptr,
                    arith.constant(DMA_BYTES, type=T.i32),
                    global_offset,
                    arith.constant(0, type=T.i32),
                    arith.constant(0, type=T.i32),
                    arith.constant(1, type=T.i32),
                )

        def ldg_sts_b_async(k_offset, lds_stage):
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                global_tid = BLOCK_THREADS * i + tid
                n_local_idx = global_tid // LDG_B_X_THREADS_AS
                k_local_idx = global_tid % LDG_B_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
                col_in_bytes = k_local_idx * DTYPE_BYTES
                col_in_bytes = swizzle_xor16(n_local_idx, col_in_bytes, k_blocks16)
                row_idx = n_offset + fx.Index(n_local_idx)
                safe_row_idx = arith.select(
                    arith.cmpi(arith.CmpIPredicate.ult, row_idx, fx.Index(n)),
                    row_idx,
                    fx.Index(0),
                )
                col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
                # get offset
                global_offset = B_.linear_offset((safe_row_idx, col_idx)) * DTYPE_BYTES
                global_offset = arith.index_cast(T.i32, global_offset)
                # get lds ptr
                if const_expr(i == 0):
                    lds_offset = (
                        bs_.linear_offset((fx.Index(lds_stage), 0, 0)) * DTYPE_BYTES
                    )
                    lds_base = (
                        memref.extract_aligned_pointer_as_index(bs_.memptr) + lds_offset
                    )
                    lds_ptr_base = buffer_ops.create_llvm_ptr(
                        arith.index_cast(T.i64, lds_base), address_space=3
                    )
                    lds_ptr = buffer_ops.get_element_ptr(lds_ptr_base, warp_offset)
                else:
                    lds_ptr = buffer_ops.get_element_ptr(
                        lds_ptr,
                        static_byte_offset=BLOCK_THREADS * DMA_BYTES,
                    )
                # dma copy
                rocdl.raw_ptr_buffer_load_lds(
                    B_.rsrc,
                    lds_ptr,
                    arith.constant(DMA_BYTES, type=T.i32),
                    global_offset,
                    arith.constant(0, type=T.i32),
                    arith.constant(0, type=T.i32),
                    arith.constant(1, type=T.i32),
                )

        def lds_matrix_a(lds_stage):
            s = fx.Index(lds_stage)
            a_frags = [0] * (WARP_K_STEPS * WARP_M_STEPS)
            for ii in range_constexpr(WARP_M_STEPS):
                warp_atom_m_idx = warp_m_idx + ii * WARP_ATOM_M
                for kk in range_constexpr(WARP_K_STEPS):
                    warp_atom_k_idx = warp_k_slice_base + kk * WARP_ATOM_K
                    row = warp_atom_m_idx + ldmatrix_a_m_idx
                    col_in_bytes = (
                        warp_atom_k_idx + ldmatrix_a_k_vec_idx
                    ) * DTYPE_BYTES
                    col_in_bytes = swizzle_xor16(row, col_in_bytes, k_blocks16)
                    vec = as_.vec_load(
                        (s, row, col_in_bytes // DTYPE_BYTES),
                        WMMA_A_FRAG_VALUES * MFMA_PER_WARP_K,
                    )
                    a_frags[kk * WARP_M_STEPS + ii] = vec
            return a_frags

        def lds_matrix_b(lds_stage):
            s = fx.Index(lds_stage)
            b_frags = [0] * (WARP_K_STEPS * WARP_N_STEPS)
            for ii in range_constexpr(WARP_N_STEPS):
                warp_atom_n_idx = warp_n_idx + ii * WARP_ATOM_N
                for kk in range_constexpr(WARP_K_STEPS):
                    warp_atom_k_idx = warp_k_slice_base + kk * WARP_ATOM_K
                    row = warp_atom_n_idx + ldmatrix_b_n_idx
                    col_in_bytes = (
                        warp_atom_k_idx + ldmatrix_b_k_vec_idx
                    ) * DTYPE_BYTES
                    col_in_bytes = swizzle_xor16(row, col_in_bytes, k_blocks16)
                    vec = bs_.vec_load(
                        (s, row, col_in_bytes // DTYPE_BYTES),
                        WMMA_B_FRAG_VALUES * MFMA_PER_WARP_K,
                    )
                    b_frags[kk * WARP_N_STEPS + ii] = vec
            return b_frags

        def ldg_matrix_b(k_offset):
            vecs = []
            for kk in range_constexpr(WARP_K_STEPS):
                for ii in range_constexpr(WARP_N_STEPS):
                    warp_atom_n_idx = warp_n_idx + ii * WARP_ATOM_N
                    warp_atom_k_idx = warp_k_slice_base + kk * WARP_ATOM_K
                    n_idx = n_offset + warp_atom_n_idx + ldmatrix_b_n_idx
                    k_idx = k_offset + warp_atom_k_idx + ldmatrix_b_k_vec_idx
                    vec = B_.vec_load(
                        (n_idx, k_idx), WMMA_B_FRAG_VALUES * MFMA_PER_WARP_K
                    )
                    vecs.append(vec)
            return vecs

        def block_mma_sync(a_frags, b_frags, c_frags):
            # wmma
            c_frags_new = [cx for cx in c_frags]
            for kk in range_constexpr(WARP_K_STEPS):
                for ii in range_constexpr(WARP_M_STEPS):
                    a_frag = a_frags[kk * WARP_M_STEPS + ii]
                    for jj in range_constexpr(WARP_N_STEPS):
                        b_frag = b_frags[kk * WARP_N_STEPS + jj]
                        if const_expr(MFMA_PER_WARP_K == 2):
                            # split a
                            a_i64x2 = vector.bitcast(T.i64x2, a_frag)
                            a0_i64 = vector.extract(
                                a_i64x2, static_position=[0], dynamic_position=[]
                            )
                            a1_i64 = vector.extract(
                                a_i64x2, static_position=[1], dynamic_position=[]
                            )
                            a_v0 = vector.bitcast(
                                T.f16x4, vector.from_elements(T.vec(1, T.i64), [a0_i64])
                            )
                            a_v1 = vector.bitcast(
                                T.f16x4, vector.from_elements(T.vec(1, T.i64), [a1_i64])
                            )
                            # split b
                            b_i64x2 = vector.bitcast(T.i64x2, b_frag)
                            b0_i64 = vector.extract(
                                b_i64x2, static_position=[0], dynamic_position=[]
                            )
                            b1_i64 = vector.extract(
                                b_i64x2, static_position=[1], dynamic_position=[]
                            )
                            b_v0 = vector.bitcast(
                                T.f16x4, vector.from_elements(T.vec(1, T.i64), [b0_i64])
                            )
                            b_v1 = vector.bitcast(
                                T.f16x4, vector.from_elements(T.vec(1, T.i64), [b1_i64])
                            )
                            # wmma
                            c_idx = ii * WARP_N_STEPS + jj
                            acc_in = c_frags_new[c_idx]
                            acc_mid = WMMA_IMPL(a_v0, b_v0, acc_in)
                            c_frags_new[c_idx] = WMMA_IMPL(a_v1, b_v1, acc_mid)
                        elif const_expr(MFMA_PER_WARP_K == 1):
                            c_idx = ii * WARP_N_STEPS + jj
                            c_frags_new[c_idx] = WMMA_IMPL(
                                a_frag, b_frag, c_frags_new[c_idx]
                            )
                        else:
                            raise NotImplementedError(
                                f"MFMA_PER_WARP_K={MFMA_PER_WARP_K} not supported"
                            )
            return c_frags_new

        warp_offset = get_dma_copy_warp_offset()

        if const_expr(IS_SPLIT_K):
            zero_c()

        if const_expr(B_TO_LDS):

            ldg_sts_a_async(ks_begin, 0)
            ldg_sts_b_async(ks_begin, 0)
            gpu.barrier()
            b_frags_next = lds_matrix_b(0)
            rocdl.sched_barrier(0)

            def hot_loop_scheduler():
                MFMA_TOTAL = (
                    WARP_K_STEPS * WARP_M_STEPS * WARP_N_STEPS * MFMA_PER_WARP_K
                )
                LDG_REG_A_COUNT_ = (
                    LDG_REG_A_COUNT_AS if const_expr(ASYNC_COPY) else LDG_REG_A_COUNT
                )
                LDG_REG_B_COUNT_ = (
                    LDG_REG_B_COUNT_AS if const_expr(ASYNC_COPY) else LDG_REG_B_COUNT
                )
                mfma_ = OnlineScheduler(MFMA_TOTAL, MFMA_TOTAL)
                # ================ Ordered ================
                for i in range_constexpr(WARP_K_STEPS * WARP_M_STEPS):
                    rocdl.sched_dsrd(1)  # lds_matrix_a current
                for i in range_constexpr(LDG_REG_A_COUNT_):
                    rocdl.sched_vmem(1)  # ldg_sts_a_async next
                    rocdl.sched_mfma(mfma_.consume(2))
                for i in range_constexpr(LDG_REG_B_COUNT_):
                    rocdl.sched_vmem(1)  # ldg_sts_b_async next
                    rocdl.sched_mfma(mfma_.consume(2))
                for i in range_constexpr(mfma_.remaining):
                    rocdl.sched_mfma(1)
                # ================ Reordered ================
                rocdl.sched_barrier(0)

            init_state = (
                [ks_begin, arith.constant(0, index=True)] + c_frags + b_frags_next
            )
            for bki, state in range(0, BLOCK_K_LOOPS - 1, 1, init=init_state):
                k_offset = state[0]
                current_stage = fx.Index(state[1])
                next_stage = 1 - current_stage
                c_frags = state[2 : 2 + C_FRAGS_LEN]
                b_frags = state[2 + C_FRAGS_LEN : 2 + C_FRAGS_LEN + B_FRAGS_LEN]
                a_frag = lds_matrix_a(current_stage)
                ldg_sts_a_async(k_offset + BLOCK_K, next_stage)
                ldg_sts_b_async(k_offset + BLOCK_K, next_stage)
                c_frags_new = block_mma_sync(a_frag, b_frags, c_frags)
                hot_loop_scheduler()
                gpu.barrier()
                b_frags_next = lds_matrix_b(next_stage)
                k_offset_next = k_offset + fx.Int32(BLOCK_K)
                rocdl.sched_barrier(0)
                results = yield [k_offset_next, next_stage] + c_frags_new + b_frags_next
            current_stage = fx.Index(results[1])
            c_frags = results[2 : 2 + C_FRAGS_LEN]
            b_frags = results[2 + C_FRAGS_LEN : 2 + C_FRAGS_LEN + B_FRAGS_LEN]
            a_frag = lds_matrix_a(current_stage)
            c_frags = block_mma_sync(a_frag, b_frags, c_frags)

        else:

            sts_a(ldg_a(ks_begin), 0)
            gpu.barrier()
            a_frags = lds_matrix_a(0)
            b_frags = ldg_matrix_b(ks_begin)
            rocdl.sched_barrier(0)

            def hot_loop_scheduler():
                MFMA_TOTAL = (
                    WARP_K_STEPS * WARP_M_STEPS * WARP_N_STEPS * MFMA_PER_WARP_K
                )
                LDG_REG_A_COUNT_ = (
                    LDG_REG_A_COUNT_AS if const_expr(ASYNC_COPY) else LDG_REG_A_COUNT
                )
                LDG_TOTAL = LDG_REG_A_COUNT_ + WARP_K_STEPS * WARP_N_STEPS
                mfma_ = OnlineScheduler(MFMA_TOTAL, MFMA_TOTAL)
                ldg_ = OnlineScheduler(LDG_TOTAL, LDG_TOTAL)
                # ================ Ordered ================
                # for i in range_constexpr(LDG_REG_A_COUNT_AS or LDG_REG_A_COUNT):
                #     rocdl.sched_vmem(1) # ldg_sts_a_async next
                # for i in range_constexpr(WARP_K_STEPS * WARP_N_STEPS):
                #     rocdl.sched_vmem(1) # ldg_matrix_b next
                # for i in range_constexpr(WARP_K_STEPS * WARP_M_STEPS * WARP_N_STEPS * MFMA_PER_WARP_K):
                #     rocdl.sched_mfma(1)
                # ================ Reordered ================
                if const_expr(ASYNC_COPY):
                    AVG_MFMA_COUNT = (MFMA_TOTAL + LDG_TOTAL - 1) // LDG_TOTAL
                    for i in range_constexpr(LDG_TOTAL):
                        rocdl.sched_vmem(ldg_.consume(1))
                        rocdl.sched_mfma(mfma_.consume(AVG_MFMA_COUNT))
                else:
                    LDG_STS_TOTAL = LDG_TOTAL + LDG_REG_A_COUNT_
                    AVG_MFMA_COUNT = (MFMA_TOTAL + LDG_STS_TOTAL - 1) // LDG_STS_TOTAL
                    for i in range_constexpr(LDG_TOTAL):
                        rocdl.sched_vmem(ldg_.consume(1))
                        rocdl.sched_mfma(mfma_.consume(AVG_MFMA_COUNT))
                    for i in range_constexpr(LDG_REG_A_COUNT_):
                        rocdl.sched_dswr(1)
                        rocdl.sched_mfma(mfma_.consume(AVG_MFMA_COUNT))
                rocdl.sched_barrier(0)

            init_state = (
                [ks_begin, arith.constant(0, index=True)] + c_frags + a_frags + b_frags
            )
            for bki, state in range(1, BLOCK_K_LOOPS, init=init_state):
                k_offset = state[0]
                current_stage = fx.Index(state[1])
                next_stage = 1 - current_stage
                c_frags = state[2 : 2 + C_FRAGS_LEN]
                a_frags = state[2 + C_FRAGS_LEN : 2 + C_FRAGS_LEN + A_FRAGS_LEN]
                b_frags = state[
                    2
                    + C_FRAGS_LEN
                    + A_FRAGS_LEN : 2
                    + C_FRAGS_LEN
                    + A_FRAGS_LEN
                    + B_FRAGS_LEN
                ]
                if const_expr(ASYNC_COPY):
                    ldg_sts_a_async(k_offset + BLOCK_K, next_stage)
                else:
                    a_regs_next = ldg_a(k_offset + BLOCK_K)
                b_frags_next = ldg_matrix_b(k_offset + BLOCK_K)
                c_frags = block_mma_sync(a_frags, b_frags, c_frags)
                if const_expr(not ASYNC_COPY):
                    sts_a(a_regs_next, next_stage)
                hot_loop_scheduler()
                gpu.barrier()
                a_frags_next = lds_matrix_a(next_stage)
                k_offset = k_offset + fx.Int32(BLOCK_K)
                rocdl.sched_barrier(0)
                results = (
                    yield [k_offset, next_stage] + c_frags + a_frags_next + b_frags_next
                )
            c_frags = results[2 : 2 + C_FRAGS_LEN]
            a_frags = results[2 + C_FRAGS_LEN : 2 + C_FRAGS_LEN + A_FRAGS_LEN]
            b_frags = results[
                2
                + C_FRAGS_LEN
                + A_FRAGS_LEN : 2
                + C_FRAGS_LEN
                + A_FRAGS_LEN
                + B_FRAGS_LEN
            ]
            c_frags = block_mma_sync(a_frags, b_frags, c_frags)

        # write to lds
        stmatrix_c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
        stmatrix_c_n_idx = w_tid % WMMA_N
        gpu.barrier()
        for ii in range_constexpr(WARP_M_STEPS):
            warp_atom_m_idx = warp_m_idx + ii * WARP_ATOM_M
            for jj in range_constexpr(WARP_N_STEPS):
                warp_atom_n_idx = warp_n_idx + jj * WARP_ATOM_N
                for kk in range_constexpr(WMMA_C_FRAG_VALUES):
                    lds_m_idx = fx.Index(warp_atom_m_idx + stmatrix_c_m_vec_idx + kk)
                    lds_n_idx = fx.Index(warp_atom_n_idx + stmatrix_c_n_idx)
                    val = vector.extract(
                        c_frags[ii * WARP_N_STEPS + jj],
                        static_position=[kk],
                        dynamic_position=[],
                    )
                    val = val.truncf(dtype_)
                    if const_expr(IS_SLICE_K):
                        cs_[wid_k, lds_m_idx, lds_n_idx] = val
                    else:
                        cs_[0, lds_m_idx, lds_n_idx] = val

        # write back to global
        if const_expr(IS_SPLIT_K):
            split_k_barrier()
            for i in range_constexpr(LDG_REG_C_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                m_local_idx = fx.Index(global_tid // LDG_C_X_THREADS)
                n_local_idx = fx.Index(global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE)
                m_global_idx = m_offset + m_local_idx
                n_global_idx = n_offset + n_local_idx
                cond_boundary = arith.cmpi(
                    arith.CmpIPredicate.ult, m_global_idx, fx.Index(m)
                )
                cond_boundary_if = scf.IfOp(cond_boundary, results_=[], has_else=False)
                with ir.InsertionPoint(cond_boundary_if.then_block):
                    pk_val = cs_.vec_load((0, m_local_idx, n_local_idx), LDG_VEC_SIZE)
                    for ksi in range_constexpr(1, BLOCK_K_WARPS):
                        pk_val += cs_.vec_load(
                            (ksi, m_local_idx, n_local_idx), LDG_VEC_SIZE
                        )
                    linear_offset_c = C_.linear_offset((m_global_idx, n_global_idx))
                    # split to vec2s
                    vec2_ty = T.vec(2, dtype_)
                    for vec_idx in range_constexpr(LDG_VEC_SIZE // 2):
                        e0 = vector.extract(
                            pk_val, static_position=[vec_idx * 2], dynamic_position=[]
                        )
                        e1 = vector.extract(
                            pk_val,
                            static_position=[vec_idx * 2 + 1],
                            dynamic_position=[],
                        )
                        pair = vector.from_elements(vec2_ty, [e0, e1])
                        pair_v = (
                            pair._value if const_expr(hasattr(pair, "_value")) else pair
                        )
                        pair_ptr_v = get_llvm_ptr(
                            C, fx.Int32(linear_offset_c + vec_idx * 2), DTYPE_BYTES
                        )
                        llvm.AtomicRMWOp(
                            llvm.AtomicBinOp.fadd,
                            pair_ptr_v,
                            pair_v,
                            llvm.AtomicOrdering.monotonic,
                            syncscope="agent",
                            alignment=4,
                        )
                    scf.YieldOp([])
        else:
            gpu.barrier()
            for i in range_constexpr(LDG_REG_C_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                m_local_idx = fx.Index(global_tid // LDG_C_X_THREADS)
                n_local_idx = fx.Index(global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE)
                m_global_idx = m_offset + m_local_idx
                cond_boundary = arith.cmpi(
                    arith.CmpIPredicate.ult, m_global_idx, fx.Index(m)
                )
                cond_boundary_if = scf.IfOp(cond_boundary, results_=[], has_else=False)
                with ir.InsertionPoint(cond_boundary_if.then_block):
                    vec = cs_.vec_load((0, m_local_idx, n_local_idx), LDG_VEC_SIZE)
                    for ksi in range_constexpr(1, BLOCK_K_WARPS):
                        vec += cs_.vec_load(
                            (ksi, m_local_idx, n_local_idx), LDG_VEC_SIZE
                        )
                    if const_expr(HAS_BIAS):
                        bias_vec = BIAS_.vec_load(
                            (n_offset + n_local_idx,), LDG_VEC_SIZE
                        )
                        vec = vec + bias_vec
                    C_.vec_store(
                        (m_global_idx, n_offset + n_local_idx), vec, LDG_VEC_SIZE
                    )
                    scf.YieldOp([])
        return

    @flyc.jit
    def launch_hgemm_kernel(
        C: fx.Tensor,
        A: fx.Tensor,
        B: fx.Tensor,
        BIAS: fx.Tensor,
        m: fx.Int32,
        semaphore: fx.Tensor,
        signal: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()

        bm = (m + BLOCK_M - 1) // BLOCK_M
        hgemm_kernel._func.__name__ = KERNEL_NAME
        hgemm_kernel(C, A, B, BIAS, m, semaphore, signal).launch(
            grid=(bm * N_BLOCKS, SPLIT_K, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    return launch_hgemm_kernel

一下是技术blog的实例:

On a single MI355, our most-optimized FP16 GEMM kernel runs at 99% MFMA efficiency — the matrix engine sits idle for a handful of cycles per loop. Getting there took ten versions, a regression along the way, and a profiler open for the whole time. This post is a tour of that path: from a 520 TFLOPS naive baseline to a 1489 TFLOPS near-peak kernel (~3× speedup), then the same design carried forward to BF8 (3257 TFLOPS, 99.72%) and MXFP4 (5255 TFLOPS, 92.41%) for low-precision AI workloads.

The companion repository gfx950-gluon-tutorials is the full tutorial; this post is the map. It is for kernel developers, ML compiler engineers, and performance specialists who want to see how a near-peak kernel is constructed step by step on AMD MI350/MI355 GPUs (gfx950, CDNA4). Triton’s strength is hardware-portable productivity; Gluon is the tool when you need to extract every last percent on a target architecture.

Why Another GEMM Tutorial?
This isn’t a replacement for production libraries like hipBLASLt; it’s the path through the bottlenecks those libraries hide. The tutorial does not start with the final kernel — it starts with a simple FP16 GEMM that is correct but far from optimal, then builds performance one measured bottleneck at a time. Each version isolates one idea so readers can connect code structure to hardware behavior.

Three kernels on AMD MI350/MI355 (gfx950, CDNA4) span the data types most relevant to modern AI workloads:

Kernel

Data type

Shape used in the summary

Documented result

a16w16

FP16

4096x4096x8192

1489 TFLOPS, 98.75% MFMA efficiency

a8w8

BF8

4096x4096x16384

3257 TFLOPS, 99.72% MFMA efficiency

a4w4

MXFP4

4096x4096x32768

5255 TFLOPS, 92.41% MFMA efficiency

These numbers reproduce against the tutorial’s pinned ROCm and Triton versions (documented in the disclaimer) and the runners shipped in scripts/run_perf_table.py. The value of the tutorial is not only the final number, but the path from baseline to that number. The bar chart below visualizes that path version by version, with the regression at v6 and the recovery through v7–v9 both visible on the same scale.

Bar chart of FP16 GEMM TFLOPS across tutorial versions v0 to v9 with each version's measured configurations. A visible drop at v6 with llirSched shows the spill regression discussed in Act III. v9 with llirSched and the amdgcnas peephole pass reaches 1489 TFLOPS (~3x the 520 TFLOPS v0 baseline). MFMA efficiency is overlaid as a red line.
FP16 GEMM performance across the v0–v9 tutorial versions on MI355 (each version shown for the configurations measured for it). Bars are TFLOPS; the red line tracks MFMA efficiency. The visible drop at v6 with llirSched is real — a 73% regression that exposes a register-pressure problem that v7’s slicing then resolves. It is one of the tutorial’s most useful lessons, discussed in Act III. v0 (naive) runs at 520 TFLOPS and 25% MFMA efficiency; v9 (with llirSched and the amdgcnas peephole pass) reaches 1489 TFLOPS and 99% — roughly 2.9× faster than the baseline.

What Gluon Makes Explicit
Gluon is a block-level programming model in Triton. Where conventional thread-level kernels leave the compiler to recover scheduling, register allocation, and memory-movement opportunities from low-level IR, Gluon raises the authoring level to tiles. Layouts are explicit. Pipeline stages are explicit. Register budgeting becomes part of the kernel design, not something discovered after the backend lowers the code. The compiler’s job narrows to faithful lowering and throughput-aware interleaving; the hard problems of traditional GPU compilation (NP-hard scheduling, graph-coloring register allocation) become design problems the kernel author owns.

That explicit control is the central teaching point of the repository. The tutorial repeatedly asks:

Which instruction should move this data?

Which layout avoids LDS bank conflicts?

Which pipeline stage hides global memory or LDS latency?

How many registers are live at the MFMA boundary?

What does the trace show after the change?

Hardware reasoning, source code, generated code, and profiler data stay connected throughout.

The FP16 Path: One Bottleneck at a Time
The a16w16 tutorial is the recommended starting point. It is organized as a versioned optimization journey from v0_naive to v9_beyond_hotloop in four acts.

Act I — Getting the basics right (v0–v3). v0_naive establishes a correct FP16 GEMM with explicit layouts. v1_buffer_load switches masked loads to AMD buffer operations so out-of-bounds handling moves into hardware and 140 control-flow branches collapse to 4. v2_async_copy routes data directly from global memory into LDS, eliminating register staging and every ds_write in the inner loop. v3_lds then eliminates LDS bank conflicts by comparing raw, swizzled, and padded shared layouts at the instruction level and picking the one that hits the steady-state ds_read issue rate.

Act II — Hiding latency (v4–v5). v4_global_prefetch adds a two-stage software pipeline so the next K iteration’s data is in flight while the current iteration computes. v5_local_prefetch adds a third stage so MFMA, LDS reads, and global-memory loads can all overlap. At that point instruction ordering becomes a first-class performance problem, so the tutorial introduces llirSched, a Triton-level pass that interleaves MFMA with memory operations according to the hardware throughput model.

Act III — Taming the hardware (v6–v8). This is the act where the tutorial earns its keep — and it does so with a regression.

v6_loop_unroll double-buffers the operand registers so consecutive K iterations swap which register set the MFMA consumes. The per-iteration copy disappears as planned, but TFLOPS crashes to a quarter of v5. The unroll forces both register sets to live concurrently; the working set blows past the 512-VGPR budget and the compiler spills 99 values to scratch on every iteration. Each spill is a scratch_load followed by an s_waitcnt vmcnt(0) that llirSched cannot hide.

The fix isn’t to revert. The right response is to look one layer deeper, identify what changed (here: the live-range overlap that the original copy was silently masking), and resolve that.

v7_sliceN fixes the spill by design — cut the B-tile register footprint in half by computing the output tile in two N-halves rather than one. The live-range overlap dissolves; spills go to zero; v7 + llirSched runs at 87.68% MFMA efficiency, structurally healthy again. This is the most useful lesson in the tutorial: a clean local fix can introduce a regression two layers down, and a methodology — not a hunch — is what stops you from blaming the wrong thing.

The remaining gap from 87.68% to peak is a different problem now that the spills are gone: the register allocator schedules residual AGPR↔VGPR copies inside the loop. amdgcnas (a post-assembly peephole pass over the generated AMDGCN assembly) closes that traffic and brings v7 to 98.65% MFMA efficiency. v8_sliceMN then slices A along M as well, dropping register pressure further and resolving a buffer-load throughput stall that v7 hits at large K. The figure below shows the resulting four-quadrant tile layout.

v8 M-and-N slicing design used by the optimized FP16 Gluon GEMM kernel
v8 slicing along both M and N. v7 sliced only N (halving the B tile); v8 also slices A along M, dropping register pressure further and structuring the pipeline around four 128×128 quadrants.

Act IV — Beyond the hot loop (v9). With the inner loop already at near-peak MFMA utilization, v9_beyond_hotloop shifts focus to the structural quirk that distinguishes MI350-class hardware: MI350 is a chiplet GPU with 8 XCDs, each carrying its own L2 cache. Workgroups dispatched to different XCDs read from different L2s, so tile pairs that should reuse data instead trigger redundant DRAM traffic — bandwidth and power lost to a hardware structure that doesn’t exist on monolithic dies.

The fix is XCD-aware workgroup remapping plus a GROUP_SIZE_M-based swizzle: assign adjacent tiles to the same XCD so they share L2 lines, then choose the swizzle that minimizes a closed-form objective f(GM) = GM + ⌈P/GM⌉ where P is workgroups per XCD. For P=32, the optimum is GM ∈ {4, 6, 8}. Hardware counters confirm: L2 misses drop from ~5.3M to ~4.1M, power drops with them, and sustained clock — and therefore TFLOPS — lifts the last few percent on top of v8.

This is the kind of insight unique to MI350’s chiplet architecture; it doesn’t transfer from a monolithic-die GPU. The mechanism is unusual; the recipe is open.

Profiling Drives the Tutorial
The tutorial is intentionally measurement-heavy. Instead of treating TFLOPS as the only signal, it tracks the evidence needed to explain a result:

MFMA efficiency from thread traces

VGPR usage and spills

generated LLVM IR and generated AMDGCN assembly

rocprof kernel timing

hardware counters for cache and memory behavior

ATT (Advanced Thread Trace) screenshots for instruction-level bottleneck analysis

This matters because the same end-to-end runtime can hide very different problems. A kernel can be limited by LDS bank conflicts, global memory latency, register copies, spilled values, missing interleaving, or L2 locality. The fix depends on identifying the real bottleneck.

The tutorial uses MFMA efficiency as its primary signal because it is clock-independent and reproducible across runs in a way raw TFLOPS isn’t. It’s a cycle-level metric measured from the thread trace — the fraction of inner-loop cycles in which the MFMA unit is busy. 98% means the matrix engine is essentially never idle inside the hot loop. (End-to-end TFLOPS — which also captures epilogue, prologue, and multi-CU dispatch — is reported alongside it.) The thread trace below shows what near-peak utilization looks like in practice.

Thread trace of the optimized v7 kernel showing densely packed MFMA instructions with negligible gaps
Thread trace of the v7 kernel after llirSched and the amdgcnas peephole. MFMA instructions are tightly packed across the iteration boundary, with buffer loads and LDS reads interleaved between them — the visual signature of a kernel running at 98% MFMA efficiency.

The repository includes helper scripts for this workflow. scripts/run_perf_table.py runs selected kernel versions under different scheduler configurations and reports TFLOPS, VGPRs, spills, and MFMA efficiency. scripts/process_json.py parses ATT output and computes loop timing breakdowns. The goal is to make the optimization process reproducible, not only the final kernel.

Applying the Design to BF8 and MXFP4
After the FP16 path, the repository shows how the same design transfers to lower precision formats.

BF8. The BF8 kernel keeps the same high-level structure but changes the tile shape, MFMA instruction, K width, and LDS padding. This part of the tutorial is a checklist proof: if you understand the FP16 design, the BF8 design follows from the changed instruction shape and data type. End result: 3257 TFLOPS at 99.72% MFMA efficiency on MI355 — essentially saturated.

MXFP4. The MXFP4 chapter is where the methodology earns the most. MXFP4 stores two 4-bit values per byte and uses a per-group 8-bit scale factor for every 32 elements. That single design choice — group-scaled 4-bit tensors — is the format every modern weight-quantization pipeline (W4A8, W4A16, GPTQ, AWQ-style) is converging on, and CDNA4 implements it natively on gfx950 with hardware scaled-MFMA instructions (v_mfma_scale_f32_16x16x128_f8f6f4, exposed at the Gluon level as gl.amd.cdna4.mfma_scaled).

The kernel needs an entire scale pipeline in addition to the tile pipeline. The scale pipeline is a three-step round trip:

GR → LW → LR: Global Read of scales into registers, LDS Write to convert their layout, then LDS Read to feed the scaled MFMA instruction.

The scale layout that global memory delivers is not the layout that the MFMA scaled instruction consumes, and there is no instruction that reads scales from registers into the right MFMA layout directly. So the scales make a round trip through LDS to perform a hardware-assisted layout conversion (using ds_read_tr, the transpose variant of ds_read). The tutorial schedules this extra dataflow alongside the tile pipeline so neither one stalls the MFMA, and hits 5255 TFLOPS at 92.41% MFMA efficiency end-to-end. The figure below shows how the scale pipeline interleaves with the tile pipeline.

MXFP4 scale pipeline used by the Gluon GEMM tutorial
The MXFP4 tutorial adds a scale pipeline on top of the inherited tile pipeline.

What makes the MXFP4 chapter useful for an AI-inference reader is that the scale pipeline isn’t an MXFP4-only artifact. It is the general pattern for any quantized data path where the on-disk layout differs from the MFMA-consumable layout. If you are building a W4 inference kernel, an MoE expert with quantized weights, or a kernel for any future format that group-scales its tensors, you will end up with the same dataflow shape — and the tutorial’s analysis of how to schedule it without stalling MFMA is the kind of recipe that transfers.

From Kernel to Model
GEMM is the building block. To set expectations on how this work bridges to real AI workloads:

Where the techniques apply directly. The pipeline structure, register budgeting, and LDS layout discipline transfer straight to any compute-bound kernel — fully-connected layers, expert MLPs in an MoE, the matmul half of attention, KV-cache projections. If your inference stack has a kernel sitting at 70–80% MFMA efficiency on MI350, the tutorial’s diagnostic process is the fastest way to identify what’s missing.

What’s coming next. The same team is extending the tutorial to memory-bound GEMM, FlashAttention prefill and decode, and an MXFP4 MoE kernel — the kernels that dominate LLM inference and MoE inference today. The roadmap is public; the pace and direction are visible in the repo.

Why this matters for evaluating MI350 for AI. The kernel source, the llirSched Triton-level pass, the amdgcnas post-assembly peephole, the run_perf_table.py reproducer, and the pinned Triton commit all ship under MIT in the same repository. The kernel that produced 99% MFMA efficiency is the same kernel you can read, run, modify, and benchmark on your own hardware — no black box, no vendor secrets.

Where to Look in docs/
The tutorial includes four standalone documents that are often more valuable than the kernel walkthrough itself:

performance_philosophy.md — why block-level programming makes the compiler’s hard problems tractable, and how that motivates llirSched and amdgcnas.

mfma_efficiency.md — the cycle-level metric, how to measure it, and how to read an ATT trace.

lds_throughput.md — the bank-conflict model behind the v3 layout choice.

memory_bandwidth_model.md — request count, request size, concurrency, and HBM bandwidth — the basis for every pipelining decision from v4 onward.

If you only have time for one read, pick the document that matches the bottleneck in your own kernel.

This post is the map. The repository is the full tutorial.

Try the Tutorial
What you’ll see: a ~3× speedup in two commands, plus a perf-table sweep that confirms the same numbers across the configurations documented in the tutorial. Setup is ~30 minutes (Triton built from source against a pinned tag); after that, two commands reproduce the journey. The peak numbers reproduce against the gfx950-tutorial-v0.1 annotated tag in triton-lang/triton, which pins a specific commit on the gfx950-tutorial branch.

The reference environment is the ROCm 7.0 PyTorch image used by the Triton CI, rocm/pytorch:rocm7.0_ubuntu22.04_py3.10_pytorch_release_2.8.0. Start a container with the GPU passthrough and ptrace permissions that rocprofv3 --att needs:

docker run -it --rm \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --shm-size=16G \
    rocm/pytorch:rocm7.0_ubuntu22.04_py3.10_pytorch_release_2.8.0
Inside the container, replace the bundled Triton with the tutorial’s pinned build:

pip uninstall -y pytorch-triton-rocm
git clone https://github.com/triton-lang/triton.git
cd triton
git checkout gfx950-tutorial-v0.1
pip install -e .
cd ..
Then clone the tutorial repository:

git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
Run the naive baseline and the optimized v9 back-to-back to see the journey the tutorial walks through:

cd kernels/gemm/a16w16
# Naive baseline (~520 TFLOPS, 25% MFMA efficiency on MI355)
python bench.py --version 0 --K 8192 --dtype fp16
# Final optimized kernel (~1490 TFLOPS, 99% MFMA efficiency on MI355)
TRITON_ENABLE_LLIR_SCHED=1 TRITON_ENABLE_AMDGCN_AS=1 \
    python bench.py --version 9 --K 8192 --dtype fp16
bench.py reports do_bench (cache-warm) numbers by default. For accurate cold-cache TFLOPS that match the table and chart in this post, pass --rocprof to run_perf_table.py (shown below) — it wraps rocprofv3 --kernel-trace, runs 1000 dispatches with rotating buffers, and averages the last 100.

For a broader performance table that compares scheduler configurations across several versions, run from the repository root:

python scripts/run_perf_table.py \
  --kernel a16w16 \
  --versions 5 6 7 8 9 \
  --configs base llir llir+amdgcnas \
  --K 8192 \
  --dtype fp16 \
  --rocprof
The recommended reading order is:

Start with kernels/gemm/a16w16/README.md.

Read each version README from v0_naive through v9_beyond_hotloop (each linked from Acts I–IV above).

Compare the code changes with the profiler evidence.

Move to a8w8 for BF8 and a4w4 for MXFP4.

Dip into docs/ (see “Where to Look in docs/” above) whenever a particular bottleneck — bank conflicts, MFMA efficiency, HBM bandwidth — comes up.

Summary
In this blog you explored how a series of Gluon GEMM kernels reach near-peak matrix-engine utilization on AMD MI350/MI355 (gfx950, CDNA4) — and, just as importantly, why each step works. You walked through the FP16 path from a 520 TFLOPS naive baseline to a 1489 TFLOPS, 99% MFMA efficiency kernel, saw the v6 regression that exposes a real register-pressure problem, and followed v7–v9 as they resolve it through slicing, a post-assembly peephole pass, and XCD-aware workgroup remapping. You then saw the same design carry forward to BF8 (3257 TFLOPS, 99.72%) and MXFP4 (5255 TFLOPS, 92.41%), with the MXFP4 chapter generalizing into the scale-pipeline pattern any quantized inference kernel will eventually need.

Near-peak GEMM performance isn’t one trick. Gluon makes the sequence of design decisions explicit, the tutorial reproduces them, and the methodology transfers.

What’s next from this team. The same approach is being extended to the kernels that dominate modern AI workloads: memory-bound GEMM, FlashAttention prefill and decode, and an MXFP4 MoE kernel. The roadmap is public, the pace is visible in the repository, and future ROCm Blogs posts will dig into those kernels with the same profiler-driven methodology used here. If you are building inference kernels on MI350, follow the repo and the blog — and if you find a bottleneck the tutorial doesn’t cover yet, open an issue. The next time someone tells you AMD GPUs need vendor secrets to hit peak, you’ll know exactly where to look.

Disclaimers
The TFLOPS and MFMA-efficiency numbers in this blog were measured on a single MI355 with ROCm 7.0 and Triton built from the gfx950-tutorial-v0.1 tag. Performance varies based on hardware configuration, software versions, system topology, thermal state, and workload characteristics, and may shift as ROCm and Triton evolve. Treat the numbers as reproducible reference points for the documented setup, not as universal performance claims.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED “AS IS” WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.


注意重要要求：
- 要求用英文
- 一定要明确我们的动机：我们不是在为peak tflops而优化，而是为了大模型decode的场景的gemm而优化，（加以数据证明，各模型gemmshape数据如下）
deepseek v3
M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle
1,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
1,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
1,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
1,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
1,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
2,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
2,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
2,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
2,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
2,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
4,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
4,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
4,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
4,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
8,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
8,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
8,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
8,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
16,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
16,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
16,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
16,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
32,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
32,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
32,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
32,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
48,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
48,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
48,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
48,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
64,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
64,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
64,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
64,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
80,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
80,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
80,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
80,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
80,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
96,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
96,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
96,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
96,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
112,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
112,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
112,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
112,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
112,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
128,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
128,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
128,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
128,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
128,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False
256,256,7168,False,torch.bfloat16,torch.bfloat16,False,False
256,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
256,3072,1536,False,torch.bfloat16,torch.bfloat16,False,False
256,7168,2048,False,torch.bfloat16,torch.bfloat16,False,False
256,16160,7168,False,torch.bfloat16,torch.bfloat16,False,False


gptoss
M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle
1,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
1,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
1,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
1,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
1,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
1,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
1,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
2,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
2,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
2,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
2,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
2,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
2,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
2,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
4,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
4,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
4,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
4,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
4,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
4,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
4,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
8,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
8,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
8,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
8,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
8,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
8,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
8,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
16,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
16,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
16,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
16,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
16,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
16,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
16,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
32,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
32,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
32,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
32,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
32,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
32,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
32,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
48,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
48,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
48,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
48,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
48,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
48,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
48,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
64,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
64,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
64,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
64,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
64,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
64,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
64,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
80,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
80,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
80,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
80,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
80,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
80,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
80,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
96,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
96,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
96,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
96,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
96,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
96,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
96,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
112,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
112,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
112,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
112,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
112,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
112,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
112,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
128,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
128,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
128,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
128,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
128,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False
128,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False
128,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False
256,128,2880,True,torch.bfloat16,torch.bfloat16,False,False
256,640,2880,True,torch.bfloat16,torch.bfloat16,False,False
256,2880,512,True,torch.bfloat16,torch.bfloat16,False,False
256,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False
256,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False


glm5

M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle
128,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
128,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
128,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
128,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
128,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
128,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
128,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
128,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
16384,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
16384,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
16384,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
16384,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
16384,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
16384,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
16384,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
16,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
16,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
16,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
16,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
16,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
16,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
16,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
16,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
1,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
1,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
1,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
1,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
1,38720,6144,False,torch.bfloat16,torch.bfloat16,False,False
1,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
1,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
1,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
1,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
256,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
256,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
256,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
256,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
256,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
256,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
256,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
256,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
2,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
2,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
2,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
2,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
2,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
2,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
2,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
2,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
32,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
32,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
32,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
32,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
32,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
32,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
32,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
32,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
48,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
48,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
48,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
48,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
48,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
48,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
48,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
48,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
4,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
4,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
4,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
4,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
4,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
4,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
4,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
4,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
64,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
64,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
64,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
64,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
64,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
64,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
64,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
64,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False
8,128,6144,False,torch.bfloat16,torch.bfloat16,False,False
8,256,6144,False,torch.bfloat16,torch.bfloat16,False,False
8,2624,6144,False,torch.bfloat16,torch.bfloat16,False,False
8,32,6144,False,torch.bfloat16,torch.bfloat16,False,False
8,4096,2048,False,torch.bfloat16,torch.bfloat16,False,False
8,6144,3072,False,torch.bfloat16,torch.bfloat16,False,False
8,6144,4096,False,torch.bfloat16,torch.bfloat16,False,False
8,6144,6144,False,torch.bfloat16,torch.bfloat16,False,False

kimik2

M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle
8,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
16,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
24,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
32,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
40,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
48,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
56,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
64,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
72,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
80,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
88,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
96,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
104,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
112,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
120,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
128,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
136,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
144,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
168,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
176,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
184,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
192,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
200,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
208,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
216,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
224,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
232,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
240,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
248,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
256,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
264,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
272,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
280,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
288,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
296,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
304,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
312,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
320,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
328,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
336,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
344,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
352,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
360,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
368,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
376,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
384,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
392,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
400,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
408,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
416,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
424,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
432,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
440,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
448,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
456,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
464,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
472,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
480,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
488,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
496,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
504,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
512,384,7168,False,torch.bfloat16,torch.bfloat16,False,False
1,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
2,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
8,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
16,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
24,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
40,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
48,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
56,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
64,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
72,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
80,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
88,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
96,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
104,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
112,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
120,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
128,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
136,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
144,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
152,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
160,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
168,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
176,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
184,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
192,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
200,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
208,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
216,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
224,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
232,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
240,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
248,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
256,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
264,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
272,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
280,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
288,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
296,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
304,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
312,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
320,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
328,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
336,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
344,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
376,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
384,1024,7168,False,torch.bfloat16,torch.bfloat16,False,False
4,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
8,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
16,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
24,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
32,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
40,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
48,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
56,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
72,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
88,2112,7168,False,torch.bfloat16,torch.bfloat16,False,False
360,4096,512,False,torch.bfloat16,torch.bfloat16,False,False
1,7168,512,False,torch.bfloat16,torch.bfloat16,False,False
48,7168,512,False,torch.bfloat16,torch.bfloat16,False,False
72,7168,512,False,torch.bfloat16,torch.bfloat16,False,False
80,7168,512,False,torch.bfloat16,torch.bfloat16,False,False
120,7168,512,False,torch.bfloat16,torch.bfloat16,False,False
128,7168,512,False,torch.bfloat16,torch.bfloat16,False,False

llama 450b
M,N,K,bias,dtype,outdtype,scaleAB
1,2304,16384,False,torch.bfloat16,torch.bfloat16,False
16,2304,16384,False,torch.bfloat16,torch.bfloat16,False
32,2304,16384,False,torch.bfloat16,torch.bfloat16,False
64,2304,16384,False,torch.bfloat16,torch.bfloat16,False
128,2304,16384,False,torch.bfloat16,torch.bfloat16,False
256,2304,16384,False,torch.bfloat16,torch.bfloat16,False
512,2304,16384,False,torch.bfloat16,torch.bfloat16,False
1024,2304,16384,False,torch.bfloat16,torch.bfloat16,False
2048,2304,16384,False,torch.bfloat16,torch.bfloat16,False
4096,2304,16384,False,torch.bfloat16,torch.bfloat16,False
8192,2304,16384,False,torch.bfloat16,torch.bfloat16,False
16384,2304,16384,False,torch.bfloat16,torch.bfloat16,False
32768,2304,16384,False,torch.bfloat16,torch.bfloat16,False

1,4608,16384,False,torch.bfloat16,torch.bfloat16,False
16,4608,16384,False,torch.bfloat16,torch.bfloat16,False
32,4608,16384,False,torch.bfloat16,torch.bfloat16,False
64,4608,16384,False,torch.bfloat16,torch.bfloat16,False
128,4608,16384,False,torch.bfloat16,torch.bfloat16,False
256,4608,16384,False,torch.bfloat16,torch.bfloat16,False
512,4608,16384,False,torch.bfloat16,torch.bfloat16,False
1024,4608,16384,False,torch.bfloat16,torch.bfloat16,False
2048,4608,16384,False,torch.bfloat16,torch.bfloat16,False
4096,4608,16384,False,torch.bfloat16,torch.bfloat16,False
8192,4608,16384,False,torch.bfloat16,torch.bfloat16,False
16384,4608,16384,False,torch.bfloat16,torch.bfloat16,False
32768,4608,16384,False,torch.bfloat16,torch.bfloat16,False

1,9216,16384,False,torch.bfloat16,torch.bfloat16,False
16,9216,16384,False,torch.bfloat16,torch.bfloat16,False
32,9216,16384,False,torch.bfloat16,torch.bfloat16,False
64,9216,16384,False,torch.bfloat16,torch.bfloat16,False
128,9216,16384,False,torch.bfloat16,torch.bfloat16,False
256,9216,16384,False,torch.bfloat16,torch.bfloat16,False
512,9216,16384,False,torch.bfloat16,torch.bfloat16,False
1024,9216,16384,False,torch.bfloat16,torch.bfloat16,False
2048,9216,16384,False,torch.bfloat16,torch.bfloat16,False
4096,9216,16384,False,torch.bfloat16,torch.bfloat16,False
8192,9216,16384,False,torch.bfloat16,torch.bfloat16,False
16384,9216,16384,False,torch.bfloat16,torch.bfloat16,False
32768,9216,16384,False,torch.bfloat16,torch.bfloat16,False

1,16384,2048,False,torch.bfloat16,torch.bfloat16,False
16,16384,2048,False,torch.bfloat16,torch.bfloat16,False
32,16384,2048,False,torch.bfloat16,torch.bfloat16,False
64,16384,2048,False,torch.bfloat16,torch.bfloat16,False
128,16384,2048,False,torch.bfloat16,torch.bfloat16,False
256,16384,2048,False,torch.bfloat16,torch.bfloat16,False
512,16384,2048,False,torch.bfloat16,torch.bfloat16,False
1024,16384,2048,False,torch.bfloat16,torch.bfloat16,False
2048,16384,2048,False,torch.bfloat16,torch.bfloat16,False
4096,16384,2048,False,torch.bfloat16,torch.bfloat16,False
8192,16384,2048,False,torch.bfloat16,torch.bfloat16,False
16384,16384,2048,False,torch.bfloat16,torch.bfloat16,False
32768,16384,2048,False,torch.bfloat16,torch.bfloat16,False

1,16384,4096,False,torch.bfloat16,torch.bfloat16,False
16,16384,4096,False,torch.bfloat16,torch.bfloat16,False
32,16384,4096,False,torch.bfloat16,torch.bfloat16,False
64,16384,4096,False,torch.bfloat16,torch.bfloat16,False
128,16384,4096,False,torch.bfloat16,torch.bfloat16,False
256,16384,4096,False,torch.bfloat16,torch.bfloat16,False
512,16384,4096,False,torch.bfloat16,torch.bfloat16,False
1024,16384,4096,False,torch.bfloat16,torch.bfloat16,False
2048,16384,4096,False,torch.bfloat16,torch.bfloat16,False
4096,16384,4096,False,torch.bfloat16,torch.bfloat16,False
8192,16384,4096,False,torch.bfloat16,torch.bfloat16,False
16384,16384,4096,False,torch.bfloat16,torch.bfloat16,False
32768,16384,4096,False,torch.bfloat16,torch.bfloat16,False

1,16384,8192,False,torch.bfloat16,torch.bfloat16,False
16,16384,8192,False,torch.bfloat16,torch.bfloat16,False
32,16384,8192,False,torch.bfloat16,torch.bfloat16,False
64,16384,8192,False,torch.bfloat16,torch.bfloat16,False
128,16384,8192,False,torch.bfloat16,torch.bfloat16,False
256,16384,8192,False,torch.bfloat16,torch.bfloat16,False
512,16384,8192,False,torch.bfloat16,torch.bfloat16,False
1024,16384,8192,False,torch.bfloat16,torch.bfloat16,False
2048,16384,8192,False,torch.bfloat16,torch.bfloat16,False
4096,16384,8192,False,torch.bfloat16,torch.bfloat16,False
8192,16384,8192,False,torch.bfloat16,torch.bfloat16,False
16384,16384,8192,False,torch.bfloat16,torch.bfloat16,False
32768,16384,8192,False,torch.bfloat16,torch.bfloat16,False

1,13312,16384,False,torch.bfloat16,torch.bfloat16,False
16,13312,16384,False,torch.bfloat16,torch.bfloat16,False
32,13312,16384,False,torch.bfloat16,torch.bfloat16,False
64,13312,16384,False,torch.bfloat16,torch.bfloat16,False
128,13312,16384,False,torch.bfloat16,torch.bfloat16,False
256,13312,16384,False,torch.bfloat16,torch.bfloat16,False
512,13312,16384,False,torch.bfloat16,torch.bfloat16,False
1024,13312,16384,False,torch.bfloat16,torch.bfloat16,False
2048,13312,16384,False,torch.bfloat16,torch.bfloat16,False
4096,13312,16384,False,torch.bfloat16,torch.bfloat16,False
8192,13312,16384,False,torch.bfloat16,torch.bfloat16,False
16384,13312,16384,False,torch.bfloat16,torch.bfloat16,False
32768,13312,16384,False,torch.bfloat16,torch.bfloat16,False

1,26624,16384,False,torch.bfloat16,torch.bfloat16,False
16,26624,16384,False,torch.bfloat16,torch.bfloat16,False
32,26624,16384,False,torch.bfloat16,torch.bfloat16,False
64,26624,16384,False,torch.bfloat16,torch.bfloat16,False
128,26624,16384,False,torch.bfloat16,torch.bfloat16,False
256,26624,16384,False,torch.bfloat16,torch.bfloat16,False
512,26624,16384,False,torch.bfloat16,torch.bfloat16,False
1024,26624,16384,False,torch.bfloat16,torch.bfloat16,False
2048,26624,16384,False,torch.bfloat16,torch.bfloat16,False
4096,26624,16384,False,torch.bfloat16,torch.bfloat16,False
8192,26624,16384,False,torch.bfloat16,torch.bfloat16,False
16384,26624,16384,False,torch.bfloat16,torch.bfloat16,False
32768,26624,16384,False,torch.bfloat16,torch.bfloat16,False

1,53248,16384,False,torch.bfloat16,torch.bfloat16,False
16,53248,16384,False,torch.bfloat16,torch.bfloat16,False
32,53248,16384,False,torch.bfloat16,torch.bfloat16,False
64,53248,16384,False,torch.bfloat16,torch.bfloat16,False
128,53248,16384,False,torch.bfloat16,torch.bfloat16,False
256,53248,16384,False,torch.bfloat16,torch.bfloat16,False
512,53248,16384,False,torch.bfloat16,torch.bfloat16,False
1024,53248,16384,False,torch.bfloat16,torch.bfloat16,False
2048,53248,16384,False,torch.bfloat16,torch.bfloat16,False
4096,53248,16384,False,torch.bfloat16,torch.bfloat16,False
8192,53248,16384,False,torch.bfloat16,torch.bfloat16,False
16384,53248,16384,False,torch.bfloat16,torch.bfloat16,False
32768,53248,16384,False,torch.bfloat16,torch.bfloat16,False

1,16384,6656,False,torch.bfloat16,torch.bfloat16,False
16,16384,6656,False,torch.bfloat16,torch.bfloat16,False
32,16384,6656,False,torch.bfloat16,torch.bfloat16,False
64,16384,6656,False,torch.bfloat16,torch.bfloat16,False
128,16384,6656,False,torch.bfloat16,torch.bfloat16,False
256,16384,6656,False,torch.bfloat16,torch.bfloat16,False
512,16384,6656,False,torch.bfloat16,torch.bfloat16,False
1024,16384,6656,False,torch.bfloat16,torch.bfloat16,False
2048,16384,6656,False,torch.bfloat16,torch.bfloat16,False
4096,16384,6656,False,torch.bfloat16,torch.bfloat16,False
8192,16384,6656,False,torch.bfloat16,torch.bfloat16,False
16384,16384,6656,False,torch.bfloat16,torch.bfloat16,False
32768,16384,6656,False,torch.bfloat16,torch.bfloat16,False

1,16384,13312,False,torch.bfloat16,torch.bfloat16,False
16,16384,13312,False,torch.bfloat16,torch.bfloat16,False
32,16384,13312,False,torch.bfloat16,torch.bfloat16,False
64,16384,13312,False,torch.bfloat16,torch.bfloat16,False
128,16384,13312,False,torch.bfloat16,torch.bfloat16,False
256,16384,13312,False,torch.bfloat16,torch.bfloat16,False
512,16384,13312,False,torch.bfloat16,torch.bfloat16,False
1024,16384,13312,False,torch.bfloat16,torch.bfloat16,False
2048,16384,13312,False,torch.bfloat16,torch.bfloat16,False
4096,16384,13312,False,torch.bfloat16,torch.bfloat16,False
8192,16384,13312,False,torch.bfloat16,torch.bfloat16,False
16384,16384,13312,False,torch.bfloat16,torch.bfloat16,False
32768,16384,13312,False,torch.bfloat16,torch.bfloat16,False

1,16384,26624,False,torch.bfloat16,torch.bfloat16,False
16,16384,26624,False,torch.bfloat16,torch.bfloat16,False
32,16384,26624,False,torch.bfloat16,torch.bfloat16,False
64,16384,26624,False,torch.bfloat16,torch.bfloat16,False
128,16384,26624,False,torch.bfloat16,torch.bfloat16,False
256,16384,26624,False,torch.bfloat16,torch.bfloat16,False
512,16384,26624,False,torch.bfloat16,torch.bfloat16,False
1024,16384,26624,False,torch.bfloat16,torch.bfloat16,False
2048,16384,26624,False,torch.bfloat16,torch.bfloat16,False
4096,16384,26624,False,torch.bfloat16,torch.bfloat16,False
8192,16384,26624,False,torch.bfloat16,torch.bfloat16,False
16384,16384,26624,False,torch.bfloat16,torch.bfloat16,False
32768,16384,26624,False,torch.bfloat16,torch.bfloat16,False

llama 70b

M,N,K,bias,dtype,outdtype,scaleAB
1,1280,8192,False,torch.bfloat16,torch.bfloat16,False
16,1280,8192,False,torch.bfloat16,torch.bfloat16,False
32,1280,8192,False,torch.bfloat16,torch.bfloat16,False
64,1280,8192,False,torch.bfloat16,torch.bfloat16,False
128,1280,8192,False,torch.bfloat16,torch.bfloat16,False
256,1280,8192,False,torch.bfloat16,torch.bfloat16,False
512,1280,8192,False,torch.bfloat16,torch.bfloat16,False
1024,1280,8192,False,torch.bfloat16,torch.bfloat16,False
2048,1280,8192,False,torch.bfloat16,torch.bfloat16,False
4096,1280,8192,False,torch.bfloat16,torch.bfloat16,False
8192,1280,8192,False,torch.bfloat16,torch.bfloat16,False
16384,1280,8192,False,torch.bfloat16,torch.bfloat16,False
32768,1280,8192,False,torch.bfloat16,torch.bfloat16,False

1,2560,8192,False,torch.bfloat16,torch.bfloat16,False
16,2560,8192,False,torch.bfloat16,torch.bfloat16,False
32,2560,8192,False,torch.bfloat16,torch.bfloat16,False
64,2560,8192,False,torch.bfloat16,torch.bfloat16,False
128,2560,8192,False,torch.bfloat16,torch.bfloat16,False
256,2560,8192,False,torch.bfloat16,torch.bfloat16,False
512,2560,8192,False,torch.bfloat16,torch.bfloat16,False
1024,2560,8192,False,torch.bfloat16,torch.bfloat16,False
2048,2560,8192,False,torch.bfloat16,torch.bfloat16,False
4096,2560,8192,False,torch.bfloat16,torch.bfloat16,False
8192,2560,8192,False,torch.bfloat16,torch.bfloat16,False
16384,2560,8192,False,torch.bfloat16,torch.bfloat16,False
32768,2560,8192,False,torch.bfloat16,torch.bfloat16,False

1,10240,8192,False,torch.bfloat16,torch.bfloat16,False
16,10240,8192,False,torch.bfloat16,torch.bfloat16,False
32,10240,8192,False,torch.bfloat16,torch.bfloat16,False
64,10240,8192,False,torch.bfloat16,torch.bfloat16,False
128,10240,8192,False,torch.bfloat16,torch.bfloat16,False
256,10240,8192,False,torch.bfloat16,torch.bfloat16,False
512,10240,8192,False,torch.bfloat16,torch.bfloat16,False
1024,10240,8192,False,torch.bfloat16,torch.bfloat16,False
2048,10240,8192,False,torch.bfloat16,torch.bfloat16,False
4096,10240,8192,False,torch.bfloat16,torch.bfloat16,False
8192,10240,8192,False,torch.bfloat16,torch.bfloat16,False
16384,10240,8192,False,torch.bfloat16,torch.bfloat16,False
32768,10240,8192,False,torch.bfloat16,torch.bfloat16,False

1,8192,1024,False,torch.bfloat16,torch.bfloat16,False
16,8192,1024,False,torch.bfloat16,torch.bfloat16,False
32,8192,1024,False,torch.bfloat16,torch.bfloat16,False
64,192,1024,False,torch.bfloat16,torch.bfloat16,False
128,8192,1024,False,torch.bfloat16,torch.bfloat16,False
256,8192,1024,False,torch.bfloat16,torch.bfloat16,False
512,8192,1024,False,torch.bfloat16,torch.bfloat16,False
1024,8192,1024,False,torch.bfloat16,torch.bfloat16,False
2048,8192,1024,False,torch.bfloat16,torch.bfloat16,False
4096,8192,1024,False,torch.bfloat16,torch.bfloat16,False
8192,8192,1024,False,torch.bfloat16,torch.bfloat16,False
16384,8192,1024,False,torch.bfloat16,torch.bfloat16,False
32768,8192,1024,False,torch.bfloat16,torch.bfloat16,False

1,8192,2048,False,torch.bfloat16,torch.bfloat16,False
16,8192,2048,False,torch.bfloat16,torch.bfloat16,False
32,8192,2048,False,torch.bfloat16,torch.bfloat16,False
64,8192,2048,False,torch.bfloat16,torch.bfloat16,False
128,8192,2048,False,torch.bfloat16,torch.bfloat16,False
256,8192,2048,False,torch.bfloat16,torch.bfloat16,False
512,8192,2048,False,torch.bfloat16,torch.bfloat16,False
1024,8192,2048,False,torch.bfloat16,torch.bfloat16,False
2048,8192,2048,False,torch.bfloat16,torch.bfloat16,False
4096,8192,2048,False,torch.bfloat16,torch.bfloat16,False
8192,8192,2048,False,torch.bfloat16,torch.bfloat16,False
16384,8192,2048,False,torch.bfloat16,torch.bfloat16,False
32768,8192,2048,False,torch.bfloat16,torch.bfloat16,False

1,8192,8192,False,torch.bfloat16,torch.bfloat16,False
16,8192,8192,False,torch.bfloat16,torch.bfloat16,False
32,8192,8192,False,torch.bfloat16,torch.bfloat16,False
64,8192,8192,False,torch.bfloat16,torch.bfloat16,False
128,8192,8192,False,torch.bfloat16,torch.bfloat16,False
256,8192,8192,False,torch.bfloat16,torch.bfloat16,False
512,8192,8192,False,torch.bfloat16,torch.bfloat16,False
1024,8192,8192,False,torch.bfloat16,torch.bfloat16,False
2048,8192,8192,False,torch.bfloat16,torch.bfloat16,False
4096,8192,8192,False,torch.bfloat16,torch.bfloat16,False
8192,8192,8192,False,torch.bfloat16,torch.bfloat16,False
16384,8192,8192,False,torch.bfloat16,torch.bfloat16,False
32768,8192,8192,False,torch.bfloat16,torch.bfloat16,False

1,7168,8192,False,torch.bfloat16,torch.bfloat16,False
16,7168,8192,False,torch.bfloat16,torch.bfloat16,False
32,7168,8192,False,torch.bfloat16,torch.bfloat16,False
64,7168,8192,False,torch.bfloat16,torch.bfloat16,False
128,7168,8192,False,torch.bfloat16,torch.bfloat16,False
256,7168,8192,False,torch.bfloat16,torch.bfloat16,False
512,7168,8192,False,torch.bfloat16,torch.bfloat16,False
1024,7168,8192,False,torch.bfloat16,torch.bfloat16,False
2048,7168,8192,False,torch.bfloat16,torch.bfloat16,False
4096,7168,8192,False,torch.bfloat16,torch.bfloat16,False
8192,7168,8192,False,torch.bfloat16,torch.bfloat16,False
16384,7168,8192,False,torch.bfloat16,torch.bfloat16,False
32768,7168,8192,False,torch.bfloat16,torch.bfloat16,False

1,14336,8192,False,torch.bfloat16,torch.bfloat16,False
16,14336,8192,False,torch.bfloat16,torch.bfloat16,False
32,14336,8192,False,torch.bfloat16,torch.bfloat16,False
64,14336,8192,False,torch.bfloat16,torch.bfloat16,False
128,14336,8192,False,torch.bfloat16,torch.bfloat16,False
256,14336,8192,False,torch.bfloat16,torch.bfloat16,False
512,14336,8192,False,torch.bfloat16,torch.bfloat16,False
1024,14336,8192,False,torch.bfloat16,torch.bfloat16,False
2048,14336,8192,False,torch.bfloat16,torch.bfloat16,False
4096,14336,8192,False,torch.bfloat16,torch.bfloat16,False
8192,14336,8192,False,torch.bfloat16,torch.bfloat16,False
16384,14336,8192,False,torch.bfloat16,torch.bfloat16,False
32768,14336,8192,False,torch.bfloat16,torch.bfloat16,False

1,57344,8192,False,torch.bfloat16,torch.bfloat16,False
16,57344,8192,False,torch.bfloat16,torch.bfloat16,False
32,57344,8192,False,torch.bfloat16,torch.bfloat16,False
64,57344,8192,False,torch.bfloat16,torch.bfloat16,False
128,57344,8192,False,torch.bfloat16,torch.bfloat16,False
256,57344,8192,False,torch.bfloat16,torch.bfloat16,False
512,57344,8192,False,torch.bfloat16,torch.bfloat16,False
1024,57344,8192,False,torch.bfloat16,torch.bfloat16,False
2048,57344,8192,False,torch.bfloat16,torch.bfloat16,False
4096,57344,8192,False,torch.bfloat16,torch.bfloat16,False
8192,57344,8192,False,torch.bfloat16,torch.bfloat16,False
16384,57344,8192,False,torch.bfloat16,torch.bfloat16,False
32768,57344,8192,False,torch.bfloat16,torch.bfloat16,False

1,8192,3584,False,torch.bfloat16,torch.bfloat16,False
16,8192,3584,False,torch.bfloat16,torch.bfloat16,False
32,8192,3584,False,torch.bfloat16,torch.bfloat16,False
64,8192,3584,False,torch.bfloat16,torch.bfloat16,False
128,8192,3584,False,torch.bfloat16,torch.bfloat16,False
256,8192,3584,False,torch.bfloat16,torch.bfloat16,False
512,8192,3584,False,torch.bfloat16,torch.bfloat16,False
1024,8192,3584,False,torch.bfloat16,torch.bfloat16,False
2048,8192,3584,False,torch.bfloat16,torch.bfloat16,False
4096,8192,3584,False,torch.bfloat16,torch.bfloat16,False
8192,8192,3584,False,torch.bfloat16,torch.bfloat16,False
16384,8192,3584,False,torch.bfloat16,torch.bfloat16,False
32768,8192,3584,False,torch.bfloat16,torch.bfloat16,False

1,8192,7168,False,torch.bfloat16,torch.bfloat16,False
16,8192,7168,False,torch.bfloat16,torch.bfloat16,False
32,8192,7168,False,torch.bfloat16,torch.bfloat16,False
64,8192,7168,False,torch.bfloat16,torch.bfloat16,False
128,8192,7168,False,torch.bfloat16,torch.bfloat16,False
256,8192,7168,False,torch.bfloat16,torch.bfloat16,False
512,8192,7168,False,torch.bfloat16,torch.bfloat16,False
1024,8192,7168,False,torch.bfloat16,torch.bfloat16,False
2048,8192,7168,False,torch.bfloat16,torch.bfloat16,False
4096,8192,7168,False,torch.bfloat16,torch.bfloat16,False
8192,8192,7168,False,torch.bfloat16,torch.bfloat16,False
16384,8192,7168,False,torch.bfloat16,torch.bfloat16,False
32768,8192,7168,False,torch.bfloat16,torch.bfloat16,False

1,8192,28672,False,torch.bfloat16,torch.bfloat16,False
16,8192,28672,False,torch.bfloat16,torch.bfloat16,False
32,8192,28672,False,torch.bfloat16,torch.bfloat16,False
64,8192,28672,False,torch.bfloat16,torch.bfloat16,False
128,8192,28672,False,torch.bfloat16,torch.bfloat16,False
256,8192,28672,False,torch.bfloat16,torch.bfloat16,False
512,8192,28672,False,torch.bfloat16,torch.bfloat16,False
1024,8192,28672,False,torch.bfloat16,torch.bfloat16,False
2048,8192,28672,False,torch.bfloat16,torch.bfloat16,False
4096,8192,28672,False,torch.bfloat16,torch.bfloat16,False
8192,8192,28672,False,torch.bfloat16,torch.bfloat16,False
16384,8192,28672,False,torch.bfloat16,torch.bfloat16,False
32768,8192,28672,False,torch.bfloat16,torch.bfloat16,False

qwen32B

M,N,K,bias,dtype,outdtype,scaleAB
1,100,5120,False,torch.bfloat16,torch.bfloat16,False
16,100,5120,False,torch.bfloat16,torch.bfloat16,False
32,100,5120,False,torch.bfloat16,torch.bfloat16,False
64,100,5120,False,torch.bfloat16,torch.bfloat16,False
128,100,5120,False,torch.bfloat16,torch.bfloat16,False
256,100,5120,False,torch.bfloat16,torch.bfloat16,False
512,100,5120,False,torch.bfloat16,torch.bfloat16,False
1024,100,5120,False,torch.bfloat16,torch.bfloat16,False
2048,100,5120,False,torch.bfloat16,torch.bfloat16,False
4096,100,5120,False,torch.bfloat16,torch.bfloat16,False
8192,100,5120,False,torch.bfloat16,torch.bfloat16,False
16384,100,5120,False,torch.bfloat16,torch.bfloat16,False
32768,100,5120,False,torch.bfloat16,torch.bfloat16,False

1,200,5120,False,torch.bfloat16,torch.bfloat16,False
16,200,5120,False,torch.bfloat16,torch.bfloat16,False
32,200,5120,False,torch.bfloat16,torch.bfloat16,False
64,200,5120,False,torch.bfloat16,torch.bfloat16,False
128,200,5120,False,torch.bfloat16,torch.bfloat16,False
256,200,5120,False,torch.bfloat16,torch.bfloat16,False
512,200,5120,False,torch.bfloat16,torch.bfloat16,False
1024,200,5120,False,torch.bfloat16,torch.bfloat16,False
2048,200,5120,False,torch.bfloat16,torch.bfloat16,False
4096,200,5120,False,torch.bfloat16,torch.bfloat16,False
8192,200,5120,False,torch.bfloat16,torch.bfloat16,False
16384,200,5120,False,torch.bfloat16,torch.bfloat16,False
32768,200,5120,False,torch.bfloat16,torch.bfloat16,False

1,800,5120,False,torch.bfloat16,torch.bfloat16,False
16,800,5120,False,torch.bfloat16,torch.bfloat16,False
32,800,5120,False,torch.bfloat16,torch.bfloat16,False
64,800,5120,False,torch.bfloat16,torch.bfloat16,False
128,800,5120,False,torch.bfloat16,torch.bfloat16,False
256,800,5120,False,torch.bfloat16,torch.bfloat16,False
512,800,5120,False,torch.bfloat16,torch.bfloat16,False
1024,800,5120,False,torch.bfloat16,torch.bfloat16,False
2048,800,5120,False,torch.bfloat16,torch.bfloat16,False
4096,800,5120,False,torch.bfloat16,torch.bfloat16,False
8192,800,5120,False,torch.bfloat16,torch.bfloat16,False
16384,800,5120,False,torch.bfloat16,torch.bfloat16,False
32768,800,5120,False,torch.bfloat16,torch.bfloat16,False

1,5120,640,False,torch.bfloat16,torch.bfloat16,False
16,5120,640,False,torch.bfloat16,torch.bfloat16,False
32,5120,640,False,torch.bfloat16,torch.bfloat16,False
64,5120,640,False,torch.bfloat16,torch.bfloat16,False
128,5120,640,False,torch.bfloat16,torch.bfloat16,False
256,5120,640,False,torch.bfloat16,torch.bfloat16,False
512,5120,640,False,torch.bfloat16,torch.bfloat16,False
1024,5120,640,False,torch.bfloat16,torch.bfloat16,False
2048,5120,640,False,torch.bfloat16,torch.bfloat16,False
4096,5120,640,False,torch.bfloat16,torch.bfloat16,False
8192,5120,640,False,torch.bfloat16,torch.bfloat16,False
16384,5120,640,False,torch.bfloat16,torch.bfloat16,False
32768,5120,640,False,torch.bfloat16,torch.bfloat16,False

1,5120,1280,False,torch.bfloat16,torch.bfloat16,False
16,5120,1280,False,torch.bfloat16,torch.bfloat16,False
32,5120,1280,False,torch.bfloat16,torch.bfloat16,False
64,5120,1280,False,torch.bfloat16,torch.bfloat16,False
128,5120,1280,False,torch.bfloat16,torch.bfloat16,False
256,5120,1280,False,torch.bfloat16,torch.bfloat16,False
512,5120,1280,False,torch.bfloat16,torch.bfloat16,False
1024,5120,1280,False,torch.bfloat16,torch.bfloat16,False
2048,5120,1280,False,torch.bfloat16,torch.bfloat16,False
4096,5120,1280,False,torch.bfloat16,torch.bfloat16,False
8192,5120,1280,False,torch.bfloat16,torch.bfloat16,False
16384,5120,1280,False,torch.bfloat16,torch.bfloat16,False
32768,5120,1280,False,torch.bfloat16,torch.bfloat16,False

1,5120,5120,False,torch.bfloat16,torch.bfloat16,False
16,5120,5120,False,torch.bfloat16,torch.bfloat16,False
32,5120,5120,False,torch.bfloat16,torch.bfloat16,False
64,5120,5120,False,torch.bfloat16,torch.bfloat16,False
128,5120,5120,False,torch.bfloat16,torch.bfloat16,False
256,5120,5120,False,torch.bfloat16,torch.bfloat16,False
512,5120,5120,False,torch.bfloat16,torch.bfloat16,False
1024,5120,5120,False,torch.bfloat16,torch.bfloat16,False
2048,5120,5120,False,torch.bfloat16,torch.bfloat16,False
4096,5120,5120,False,torch.bfloat16,torch.bfloat16,False
8192,5120,5120,False,torch.bfloat16,torch.bfloat16,False
16384,5120,5120,False,torch.bfloat16,torch.bfloat16,False
32768,5120,5120,False,torch.bfloat16,torch.bfloat16,False

1,6400,5120,False,torch.bfloat16,torch.bfloat16,False
16,6400,5120,False,torch.bfloat16,torch.bfloat16,False
32,6400,5120,False,torch.bfloat16,torch.bfloat16,False
64,6400,5120,False,torch.bfloat16,torch.bfloat16,False
128,6400,5120,False,torch.bfloat16,torch.bfloat16,False
256,6400,5120,False,torch.bfloat16,torch.bfloat16,False
512,6400,5120,False,torch.bfloat16,torch.bfloat16,False
1024,6400,5120,False,torch.bfloat16,torch.bfloat16,False
2048,6400,5120,False,torch.bfloat16,torch.bfloat16,False
4096,6400,5120,False,torch.bfloat16,torch.bfloat16,False
8192,6400,5120,False,torch.bfloat16,torch.bfloat16,False
16384,6400,5120,False,torch.bfloat16,torch.bfloat16,False
32768,6400,5120,False,torch.bfloat16,torch.bfloat16,False

1,12800,5120,False,torch.bfloat16,torch.bfloat16,False
16,12800,5120,False,torch.bfloat16,torch.bfloat16,False
32,12800,5120,False,torch.bfloat16,torch.bfloat16,False
64,12800,5120,False,torch.bfloat16,torch.bfloat16,False
128,12800,5120,False,torch.bfloat16,torch.bfloat16,False
256,12800,5120,False,torch.bfloat16,torch.bfloat16,False
512,12800,5120,False,torch.bfloat16,torch.bfloat16,False
1024,12800,5120,False,torch.bfloat16,torch.bfloat16,False
2048,12800,5120,False,torch.bfloat16,torch.bfloat16,False
4096,12800,5120,False,torch.bfloat16,torch.bfloat16,False
8192,12800,5120,False,torch.bfloat16,torch.bfloat16,False
16384,12800,5120,False,torch.bfloat16,torch.bfloat16,False
32768,12800,5120,False,torch.bfloat16,torch.bfloat16,False

1,51200,5120,False,torch.bfloat16,torch.bfloat16,False
16,51200,5120,False,torch.bfloat16,torch.bfloat16,False
32,51200,5120,False,torch.bfloat16,torch.bfloat16,False
64,51200,5120,False,torch.bfloat16,torch.bfloat16,False
128,51200,5120,False,torch.bfloat16,torch.bfloat16,False
256,51200,5120,False,torch.bfloat16,torch.bfloat16,False
512,51200,5120,False,torch.bfloat16,torch.bfloat16,False
1024,51200,5120,False,torch.bfloat16,torch.bfloat16,False
2048,51200,5120,False,torch.bfloat16,torch.bfloat16,False
4096,51200,5120,False,torch.bfloat16,torch.bfloat16,False
8192,51200,5120,False,torch.bfloat16,torch.bfloat16,False
16384,51200,5120,False,torch.bfloat16,torch.bfloat16,False
32768,51200,5120,False,torch.bfloat16,torch.bfloat16,False

1,5120,3200,False,torch.bfloat16,torch.bfloat16,False
16,5120,3200,False,torch.bfloat16,torch.bfloat16,False
32,5120,3200,False,torch.bfloat16,torch.bfloat16,False
64,5120,3200,False,torch.bfloat16,torch.bfloat16,False
128,5120,3200,False,torch.bfloat16,torch.bfloat16,False
256,5120,3200,False,torch.bfloat16,torch.bfloat16,False
512,5120,3200,False,torch.bfloat16,torch.bfloat16,False
1024,5120,3200,False,torch.bfloat16,torch.bfloat16,False
2048,5120,3200,False,torch.bfloat16,torch.bfloat16,False
4096,5120,3200,False,torch.bfloat16,torch.bfloat16,False
8192,5120,3200,False,torch.bfloat16,torch.bfloat16,False
16384,5120,3200,False,torch.bfloat16,torch.bfloat16,False
32768,5120,3200,False,torch.bfloat16,torch.bfloat16,False

1,5120,6400,False,torch.bfloat16,torch.bfloat16,False
16,5120,6400,False,torch.bfloat16,torch.bfloat16,False
32,5120,6400,False,torch.bfloat16,torch.bfloat16,False
64,5120,6400,False,torch.bfloat16,torch.bfloat16,False
128,5120,6400,False,torch.bfloat16,torch.bfloat16,False
256,5120,6400,False,torch.bfloat16,torch.bfloat16,False
512,5120,6400,False,torch.bfloat16,torch.bfloat16,False
1024,5120,6400,False,torch.bfloat16,torch.bfloat16,False
2048,5120,6400,False,torch.bfloat16,torch.bfloat16,False
4096,5120,6400,False,torch.bfloat16,torch.bfloat16,False
8192,5120,6400,False,torch.bfloat16,torch.bfloat16,False
16384,5120,6400,False,torch.bfloat16,torch.bfloat16,False
32768,5120,6400,False,torch.bfloat16,torch.bfloat16,False

1,5120,25600,False,torch.bfloat16,torch.bfloat16,False
16,5120,25600,False,torch.bfloat16,torch.bfloat16,False
32,5120,25600,False,torch.bfloat16,torch.bfloat16,False
64,5120,25600,False,torch.bfloat16,torch.bfloat16,False
128,5120,25600,False,torch.bfloat16,torch.bfloat16,False
256,5120,25600,False,torch.bfloat16,torch.bfloat16,False
512,5120,25600,False,torch.bfloat16,torch.bfloat16,False
1024,5120,25600,False,torch.bfloat16,torch.bfloat16,False
2048,5120,25600,False,torch.bfloat16,torch.bfloat16,False
4096,5120,25600,False,torch.bfloat16,torch.bfloat16,False
8192,5120,25600,False,torch.bfloat16,torch.bfloat16,False
16384,5120,25600,False,torch.bfloat16,torch.bfloat16,False
32768,5120,25600,False,torch.bfloat16,torch.bfloat16,False


- 下面是gptoss的模型e2e结果对比
## GPT-OSS-120B Throughput Summary

| Config | Ref Avg (tok/s) | Opt Avg (tok/s) | Speedup |
|---|---:|---:|---:|
| TP1-MCC4  | 8,262.16 | 8,482.45 | **1.027x** (+2.67%) |
| TP1-MCC8  | 13,980.48 | 14,446.98 | **1.033x** (+3.34%) |
| TP1-MCC16 | 21,636.85 | 22,067.23 | **1.020x** (+1.99%) |
| TP1-MCC32 | 31,782.37 | 31,884.19 | **1.003x** (+0.32%) |
| TP2-MCC4  | 9,286.73 | 9,963.61 | **1.073x** (+7.29%) |
| TP2-MCC8  | 16,117.64 | 16,415.76 | **1.018x** (+1.85%) |
| TP2-MCC16 | 27,030.60 | 27,897.37 | **1.032x** (+3.21%) |
| TP2-MCC32 | 35,261.69 | 36,825.58 | **1.044x** (+4.44%) |

#### GPTOSS TP2 Results

```bash
MODEL=/shared/data/amd_int/models/gpt-oss-120b
vllm bench serve \
    --backend vllm \
    --base-url http://127.0.0.1:8900 \
    --endpoint /v1/completions \
    --model ${MODEL} \
    --dataset-name random \
    --random-input-len 1000 \
    --random-output-len 100 \
    --max-concurrency 4 \
    --num-prompts 40 \
    --trust_remote_code \
    --num-warmups 8 \
    --request-rate inf \
    --ignore-eos \
    --disable-tqdm \
    --save-result \
    --percentile-metrics ttft,tpot,itl,e2el
```

before

```txt
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     3|exact_match|↑  |0.8984|±  |0.0083|
|     |       |strict-match    |     3|exact_match|↑  |0.5042|±  |0.0138|
============ Serving Benchmark Result ============
Successful requests:                     40        
Failed requests:                         0         
Maximum request concurrency:             4         
Benchmark duration (s):                  4.74      
Total input tokens:                      40000     
Total generated tokens:                  4000      
Request throughput (req/s):              8.44      
Output token throughput (tok/s):         844.30    
Peak output token throughput (tok/s):    860.00    
Peak concurrent requests:                12.00     
Total token throughput (tok/s):          9287.28   
---------------Time to First Token----------------
Mean TTFT (ms):                          94.98     
Median TTFT (ms):                        104.38    
P99 TTFT (ms):                           120.87    
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          3.82      
Median TPOT (ms):                        3.71      
P99 TPOT (ms):                           4.21      
---------------Inter-token Latency----------------
Mean ITL (ms):                           3.82      
Median ITL (ms):                         3.73      
P99 ITL (ms):                            4.43      
----------------End-to-end Latency----------------
Mean E2EL (ms):                          473.21    
Median E2EL (ms):                        472.28    
P99 E2EL (ms):                           485.53    
==================================================
```

after

```txt
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     3|exact_match|↑  |0.8893|±  |0.0086|
|     |       |strict-match    |     3|exact_match|↑  |0.5231|±  |0.0138|
============ Serving Benchmark Result ============
Successful requests:                     40        
Failed requests:                         0         
Maximum request concurrency:             4         
Benchmark duration (s):                  4.38      
Total input tokens:                      40000     
Total generated tokens:                  4000      
Request throughput (req/s):              9.14      
Output token throughput (tok/s):         913.61    
Peak output token throughput (tok/s):    948.00    
Peak concurrent requests:                16.00     
Total token throughput (tok/s):          10049.67  
---------------Time to First Token----------------
Mean TTFT (ms):                          79.05     
Median TTFT (ms):                        86.55     
P99 TTFT (ms):                           104.74    
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          3.62      
Median TPOT (ms):                        3.52      
P99 TPOT (ms):                           3.97      
---------------Inter-token Latency----------------
Mean ITL (ms):                           3.62      
Median ITL (ms):                         3.54      
P99 ITL (ms):                            4.15      
----------------End-to-end Latency----------------
Mean E2EL (ms):                          437.30    
Median E2EL (ms):                        436.06    
P99 E2EL (ms):                           456.54    
==================================================
```

- 下面是gptoss的bf16 gemm tune前后数据对比 (着重对比和asm的增速)：
 gfx,cu_num,M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle,libtype,solidx,splitK,us,kernelName,err_ratio,tflops,bw
-gfx950,256,1,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,14,4.9558,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0234,0.15,149.99
-gfx950,256,2,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,13,4.9466,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0195,0.3,151.48
-gfx950,256,4,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,14,4.9687,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0156,0.59,153.23
-gfx950,256,8,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,14,4.9927,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0176,1.18,157.31
-gfx950,256,16,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,13,5.031,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0171,2.34,165.68
-gfx950,256,32,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,13,4.6354,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0203,5.09,200.59
-gfx950,256,48,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,14,5.2547,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0212,6.73,195.26
-gfx950,256,64,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,13,5.3561,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.021,8.81,209.54
-gfx950,256,80,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,13,5.6419,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0218,10.45,215.98
-gfx950,256,96,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,9,5.7166,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0163,12.38,230.0
-gfx950,256,112,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,9,5.9183,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0165,13.95,238.43
-gfx950,256,128,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,9,5.97,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0172,15.81,252.48
-gfx950,256,256,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,6,7.0187,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0126,26.89,324.47
-gfx950,256,1,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.6772,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0105,1.52,1524.87
-gfx950,256,2,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.8371,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0107,3.0,1501.19
-gfx950,256,4,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.8551,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0118,5.98,1500.66
-gfx950,256,8,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.9035,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0101,11.91,1497.72
-gfx950,256,16,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,10.0897,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.01,23.38,1478.7
-gfx950,256,32,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,10.2307,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.01,46.12,1475.34
-gfx950,256,48,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,10.7334,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0073,65.94,1422.46
-gfx950,256,64,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,10.6753,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0074,88.4,1446.51
-gfx950,256,128,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,3,11.6504,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0074,162.01,1385.21
-gfx950,256,256,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,2,15.3742,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.0041,245.53,1140.28
-gfx950,256,1,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.0917,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0083,1.3,1298.58
-gfx950,256,1,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,10.0871,auto,0.0,2.34,2340.31
-gfx950,256,2,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,9.2607,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0056,2.55,1275.95
-gfx950,256,2,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,9.6663,auto,0.0,4.88,2443.63
-gfx950,256,4,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.1797,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0091,5.14,1289.36
:
-gfx950,256,112,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,9,5.9183,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0165,13.95,238.43
-gfx950,256,128,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,9,5.97,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0172,15.81,252.48
-gfx950,256,256,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,6,7.0187,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0126,26.89,324.47
-gfx950,256,1,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.6772,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0105,1.52,1524.87
-gfx950,256,2,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.8371,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0107,3.0,1501.19
-gfx950,256,4,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.8551,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0118,5.98,1500.66
-gfx950,256,8,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.9035,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0101,11.91,1497.72
-gfx950,256,16,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,10.0897,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.01,23.38,1478.7
-gfx950,256,32,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,10.2307,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.01,46.12,1475.34
-gfx950,256,48,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,10.7334,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0073,65.94,1422.46
-gfx950,256,64,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,10.6753,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0074,88.4,1446.51
-gfx950,256,128,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,3,11.6504,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0074,162.01,1385.21
-gfx950,256,256,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,2,15.3742,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.0041,245.53,1140.28
-gfx950,256,1,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.0917,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0083,1.3,1298.58
-gfx950,256,1,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,10.0871,auto,0.0,2.34,2340.31
-gfx950,256,2,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,9.2607,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0056,2.55,1275.95
-gfx950,256,2,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,9.6663,auto,0.0,4.88,2443.63
-gfx950,256,4,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.1797,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0091,5.14,1289.36
-gfx950,256,4,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,10.1637,auto,0.0,9.29,2326.79
-gfx950,256,8,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.2315,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0092,10.22,1286.39
-gfx950,256,8,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,5,11.4653,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0132,16.46,2067.51
-gfx950,256,16,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,9.3253,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0062,20.24,1281.91
-gfx950,256,16,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,5,11.591,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0136,32.57,2054.71
-gfx950,256,32,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,9.2671,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0065,40.73,1306.98
-gfx950,256,32,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,5,11.7821,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0137,64.08,2040.33
-gfx950,256,48,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,4,9.8145,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.009,57.69,1250.15
-gfx950,256,48,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,5,12.1519,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0136,93.19,1996.61
-gfx950,256,64,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,4,10.1075,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.009,74.69,1229.51
-gfx950,256,64,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,5,12.6689,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0137,119.19,1932.76
-gfx950,256,80,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,5,13.1447,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0137,143.59,1879.78
-gfx950,256,96,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,5,13.5787,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.0136,166.8,1836.14
-gfx950,256,112,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,2,17.4374,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0048,151.54,1442.62
-gfx950,256,128,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,2,11.3635,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0035,132.88,1149.12
-gfx950,256,128,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,2,17.3233,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0048,174.33,1465.01
-gfx950,256,256,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,6,1,15.5453,_ZN5aiter37bf16gemm_fp32bf16_tn_64x64_pf3_splitkE,0.0,194.26,921.15
-gfx950,256,1,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,11.5513,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0078,2.55,2554.45
-gfx950,256,2,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,11.4061,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0075,5.17,2588.37
-gfx950,256,4,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,12.0536,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0075,9.79,2451.98
-gfx950,256,8,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,11.96,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0077,19.73,2476.52
-gfx950,256,16,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,12.2044,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0077,38.66,2437.42
-gfx950,256,32,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,12.3457,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0078,76.44,2430.26
-gfx950,256,48,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,3,13.0203,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0076,108.72,2324.0
-gfx950,256,64,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,3,13.4435,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0077,140.4,2269.89
-gfx950,256,80,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,3,14.2374,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0076,165.71,2161.29
-gfx950,256,96,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,3,14.4747,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.0076,195.59,2143.55
-gfx950,256,112,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,4,1,19.1801,_ZN5aiter37bf16gemm_fp32bf16_tn_48x64_pf3_splitkE,0.0,172.21,1631.02
-gfx950,256,128,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,4,1,19.3026,_ZN5aiter37bf16gemm_fp32bf16_tn_48x64_pf3_splitkE,0.0,195.56,1633.94
-gfx950,256,1,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,6,7.8743,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0141,0.47,469.05
-gfx950,256,2,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,6,7.8652,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0148,0.94,470.49
-gfx950,256,4,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,6,7.7813,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0141,1.9,477.37
-gfx950,256,8,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,7,7.9497,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0166,3.71,470.8
-gfx950,256,16,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,6,7.9534,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0144,7.42,477.66
-gfx950,256,32,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,6,8.0289,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0145,14.69,487.2
-gfx950,256,48,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,6,8.2966,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0147,21.33,485.06
-gfx950,256,64,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,8.6344,auto,0.0,27.32,479.13
-gfx950,256,80,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,8,9.0799,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0177,32.48,468.02
-gfx950,256,96,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,5,9.1847,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0126,38.53,474.95
-gfx950,256,112,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.4523,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0107,43.68,473.42
-gfx950,256,128,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.4726,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0105,49.81,484.29
-gfx950,256,256,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,10.1055,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0075,93.39,543.13
-gfx950,256,80,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,3,11.2541,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0073,104.82,1387.58
-gfx950,256,96,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,3,11.2805,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0074,125.49,1399.77
-gfx950,256,112,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,3,11.8435,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0075,139.44,1347.93
-gfx950,256,1,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,3.6698,auto,0.0,0.8,805.47
-gfx950,256,2,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.2591,auto,0.0,1.38,695.61
-gfx950,256,4,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.3198,auto,0.0,2.73,688.98
-gfx950,256,8,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.1251,auto,0.0,5.72,728.08
-gfx950,256,16,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.0261,auto,0.0,11.72,759.46
-gfx950,256,32,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.1461,auto,0.0,22.76,763.66
-gfx950,256,48,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,26,1,5.0181,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k1_block_m_warp1_block_n_warp4_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gfx950,0.0,28.21
,652.59
-gfx950,256,64,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.9656,auto,0.0,38.01,681.35
-gfx950,256,80,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,67,1,5.0507,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k1_block_m_warp1_block_n_warp4_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gfx950,0.0,46.71
,691.36
-gfx950,256,80,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,4,10.2424,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0088,92.14,1228.71
-gfx950,256,96,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,67,1,5.1203,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k1_block_m_warp1_block_n_warp4_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gfx950,0.0,55.29
,703.16
-gfx950,256,96,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,4,10.752,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.009,105.33,1185.14
-gfx950,256,112,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,67,1,5.3155,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k1_block_m_warp1_block_n_warp4_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gfx950,0.0,62.1
4,697.76
-gfx950,256,112,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,10.7172,native,0.0,123.28,1203.71
-gfx950,256,128,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.7044,auto,0.0,80.24,811.47
-gfx950,256,256,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,6.291,auto,0.0,120.01,744.85
+gfx950,256,1,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,skinny,2,0,4.3907,sol2,0.0,0.17,169.29
+gfx950,256,2,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,13,4.9474,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0195,0.3,151.46
+gfx950,256,4,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,9,4.6178,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0059,0.64,164.87
+gfx950,256,8,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,13,4.6295,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0166,1.27,169.65
+gfx950,256,16,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,14,4.7001,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0259,2.51,177.34
+gfx950,256,32,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,13,5.02,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0195,4.7,185.22
+gfx950,256,48,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,13,4.851,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0213,7.3,211.51
+gfx950,256,64,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,15,5.0677,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0262,9.31,221.46
+gfx950,256,80,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,14,5.3256,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0227,11.08,228.81
+gfx950,256,96,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,456,9,5.5433,flydsl_gemm2_abf16_wbf16_bf16_t32x64x64_split_k9_block_m_warp1_block_n_warp4_block_k_warp1_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0171,12.77,237.19
+gfx950,256,112,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,9,5.7119,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0171,14.46,247.04
+gfx950,256,128,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,9,5.9016,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0177,15.99,255.41
+gfx950,256,256,128,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,5,7.2795,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0125,25.93,312.85
+gfx950,256,1,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,46,9,6.957,flydsl_gemm2_abf16_wbf16_bf16_t16x64x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_gfx9
50,0.0125,0.53,530.9
+gfx950,256,2,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,46,9,6.7037,flydsl_gemm2_abf16_wbf16_bf16_t16x64x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_gfx
950,0.0164,1.1,552.01
+gfx950,256,4,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,46,9,6.6585,flydsl_gemm2_abf16_wbf16_bf16_t16x64x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_gfx
950,0.0168,2.21,557.87
+gfx950,256,8,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,46,9,6.9713,flydsl_gemm2_abf16_wbf16_bf16_t16x64x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_gfx
950,0.0154,4.23,536.88
+gfx950,256,16,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,47,9,6.9779,flydsl_gemm2_abf16_wbf16_bf16_t16x64x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gfx
950,0.0188,8.45,544.44
+gfx950,256,32,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,191,9,7.6226,flydsl_gemm2_abf16_wbf16_bf16_t32x64x64_split_k9_block_m_warp2_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0184,15.48,513.17
+gfx950,256,48,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,7.7828,auto,0.0,22.74,517.08
+gfx950,256,64,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,7.6829,auto,0.0,30.71,538.46
+gfx950,256,80,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,7,8.9311,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0159,33.02,475.82
+gfx950,256,96,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,5,9.1914,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0122,38.5,474.6
+gfx950,256,112,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.4149,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0105,43.85,475.3
+gfx950,256,128,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,9.3631,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0104,50.4,489.96
+gfx950,256,256,640,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,4,10.1489,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0104,92.99,540.81
+gfx950,256,1,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,22,9,7.8998,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0223,1.87,1867.96
+gfx950,256,2,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,20,9,7.9753,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp1_block_k_warp2_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0242,3.7,1851.64
+gfx950,256,4,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,22,9,8.0194,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0198,7.35,1844.17
+gfx950,256,8,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,20,9,8.5477,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp1_block_k_warp2_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0252,13.8,1735.28
+gfx950,256,16,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,22,9,9.1875,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsFalse_b_preshuffleFalse_c_to_ldsFalse_
gfx950,0.0178,25.68,1623.91
+gfx950,256,32,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,4,10.1658,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0099,46.42,1484.76
+gfx950,256,48,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,10.7413,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0073,65.89,1421.41
+gfx950,256,64,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,10.5517,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0074,89.44,1463.45
+gfx950,256,80,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,3,11.2081,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0073,105.25,1393.28
+gfx950,256,96,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,3,11.3114,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0074,125.15,1395.94
+gfx950,256,112,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,3,11.8801,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0075,139.01,1343.77
+gfx950,256,128,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,3,11.8203,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0074,159.68,1365.3
+gfx950,256,256,2560,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,2,15.4704,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.0041,244.01,1133.19
+gfx950,256,1,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.2083,auto,0.0,0.7,702.4
+gfx950,256,1,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,39,4,6.0971,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k4_block_m_warp1_block_n_warp1_block_k_warp2_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0156,1.93,1936.39
+gfx950,256,1,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,47,8,7.827,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k8_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gfx
950,0.0194,3.01,3016.09
+gfx950,256,2,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.216,auto,0.0,1.4,702.72
+gfx950,256,2,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,37,4,6.4071,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k4_block_m_warp1_block_n_warp1_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0089,3.68,1844.23
+gfx950,256,2,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,43,8,8.1896,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k8_block_m_warp1_block_n_warp1_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.02,5.76,2884.25
+gfx950,256,4,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,3.7233,auto,0.0,3.17,799.36
+gfx950,256,4,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,41,4,6.5059,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k4_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0089,7.25,1819.26
+gfx950,256,4,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,43,8,8.2683,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k8_block_m_warp1_block_n_warp1_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0211,11.41,2860.17
+gfx950,256,8,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.2713,auto,0.0,5.52,703.16
+gfx950,256,8,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,41,4,6.4413,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k4_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.009,14.65,1843.62
+gfx950,256,8,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,47,8,8.5513,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k8_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0202,22.07,2772.04
+gfx950,256,16,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,3.7647,auto,0.0,12.53,812.19
+gfx950,256,16,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,41,4,6.6168,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k4_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0101,28.52,1806.64
+gfx950,256,16,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,8.8274,native,0.0,42.76,2697.98
+gfx950,256,32,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,3.7529,auto,0.0,25.15,843.67
+gfx950,256,32,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,189,4,7.948,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k4_block_m_warp1_block_n_warp2_block_k_warp2_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0167,47.49,1523.89
+gfx950,256,32,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,9.7821,native,0.0,77.18,2457.49
+gfx950,256,48,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,21,1,4.6087,flydsl_gemm2_abf16_wbf16_bf16_t16x64x256_split_k1_block_m_warp1_block_n_warp1_block_k_warp2_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0012,30.72,710.56
+gfx950,256,48,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,179,2,9.4277,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k2_block_m_warp2_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_
gfx950,0.0051,60.06,1301.44
+gfx950,256,48,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,3,5,12.142,_ZN5aiter39bf16gemm_fp32bf16_tn_48x64_splitk_cleanE,0.0134,93.27,1998.24
+gfx950,256,64,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.3978,auto,0.0,42.92,769.32
+gfx950,256,64,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,9.7603,native,0.0,77.35,1273.25
+gfx950,256,64,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,5,12.6368,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0136,119.49,1937.67
+gfx950,256,80,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,397,1,5.1248,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k1_block_m_warp2_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0,46.04,681.36
+gfx950,256,80,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,4,10.4093,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0091,90.66,1209.01
+gfx950,256,80,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,5,13.1591,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0138,143.43,1877.72
+gfx950,256,96,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,397,1,5.1325,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k1_block_m_warp2_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0,55.16,701.49
+gfx950,256,96,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,4,10.8637,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.0091,104.24,1172.96
+gfx950,256,96,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,5,13.2729,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.0138,170.64,1878.44
+gfx950,256,112,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,389,1,5.2924,flydsl_gemm2_abf16_wbf16_bf16_t32x64x256_split_k1_block_m_warp1_block_n_warp2_block_k_warp2_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_
gfx950,0.0011,62.41,700.8
+gfx950,256,112,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,9.9645,native,0.0,132.59,1294.63
+gfx950,256,112,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,15.6168,native,0.0,169.2,1610.8
+gfx950,256,128,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,4.9845,auto,0.0,75.73,765.87
+gfx950,256,128,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,10.6636,native,0.0,141.6,1224.54
+gfx950,256,128,2880,4096,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,15.2181,native,0.0,198.44,1667.67
+gfx950,256,256,2880,512,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,6.1785,auto,0.0,122.19,758.41
+gfx950,256,256,2880,2048,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,13.9059,native,0.0,217.17,1029.75
+gfx950,256,1,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,23,9,9.4214,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0197,3.13,3131.93
+gfx950,256,2,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,23,9,9.2631,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0181,6.37,3187.18
+gfx950,256,4,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,23,9,9.8631,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_gf
x950,0.0192,11.96,2996.54
+gfx950,256,8,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,flydsl,23,9,10.3673,flydsl_gemm2_abf16_wbf16_bf16_t16x128x64_split_k9_block_m_warp1_block_n_warp2_block_k_warp1_async_copyTrue_b_to_ldsTrue_b_preshuffleFalse_c_to_ldsFalse_g
fx950,0.0199,22.76,2856.98
+gfx950,256,16,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,1,3,12.0709,_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE,0.0077,39.09,2464.37
+gfx950,256,32,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,triton,0,0,12.1987,auto,0.0,77.36,2459.54
+gfx950,256,48,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,13.0914,native,0.0,108.13,2311.38
+gfx950,256,64,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,5,3,13.5011,_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE,0.0077,139.8,2260.2
+gfx950,256,80,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,7,3,13.9425,_ZN5aiter39bf16gemm_fp32bf16_tn_80x64_splitk_cleanE,0.0076,169.22,2207.01
+gfx950,256,96,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,asm,8,3,14.5578,_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE,0.0076,194.48,2131.31
+gfx950,256,112,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,17.0959,native,0.0,193.21,1829.87
+gfx950,256,128,5120,2880,True,torch.bfloat16,torch.bfloat16,False,False,torch,0,0,17.1302,native,0.0,220.36,1841.15

- 一些在和hipblas对比的数据如下，也说明下:
### Key-Results  for GFX950:

| mode  | dtype | m  | n    | k     | speedup |
|-------|-------|----|------|-------|---------|
| eager | fp16  | 32 | 384  | 7168  | 1.606   |
| eager | bf16  | 32 | 384  | 7168  | 1.709   |
| eager | fp16  | 32 | 7168 | 2048  | 0.849   |
| eager | bf16  | 32 | 7168 | 2048  | 0.895   |
| eager | fp16  | 32 | 384  | 16384 | 1.240   |
| eager | bf16  | 32 | 384  | 16384 | 1.272   |
| eager | fp16  | 8  | 5120 | 2880  | 1.139   |
| eager | bf16  | 8  | 5120 | 2880  | 1.111   |
| eager | fp16  | 32 | 2880 | 2048  | 1.059   |
| eager | bf16  | 32 | 2880 | 2048  | 1.132   |
| graph | fp16  | 32 | 384  | 7168  | 2.393   |
| graph | bf16  | 32 | 384  | 7168  | 1.770   |
| graph | fp16  | 32 | 7168 | 2048  | 0.871   |
| graph | bf16  | 32 | 7168 | 2048  | 0.896   |
| graph | fp16  | 32 | 384  | 16384 | 1.470   |
| graph | bf16  | 32 | 384  | 16384 | 1.439   |
| graph | fp16  | 8  | 5120 | 2880  | 1.139   |
| graph | bf16  | 8  | 5120 | 2880  | 1.118   |
| graph | fp16  | 32 | 2880 | 2048  | 1.104   |
| graph | bf16  | 32 | 2880 | 2048  | 1.095   |

- design 设计着重说明下 split-k 的barrier机制和slice k叠加，着重强调下flydsl如何简化逻辑并且有利于jit(相比cpp)
