# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The FlashMask Authors. All rights reserved.

"""Token-index sparse MLA backward, SM100.

One CTA owns one ``(query, 64-column slice)`` pair and, in a *single* pass over
the Top-K slot list, produces all three gradients:

    dQ[query, slice]        written once, no atomics: the slice owns its columns
    dKV[token, slice]       fp32 atomics: a token is selected by many queries
    dSink[head]             fp32 atomics, split 0 only

Why slices: ``dq`` must persist across all KV tiles, and a full ``[64, Dqk]``
fp32 accumulator does not fit next to the gathered K rows at Dqk=576. Slicing
the *output* columns keeps the accumulator at ``[64, 64]``; the price is that
the score GEMM (which needs whole K rows) and ``dP`` (which needs all 512 V
columns) are recomputed once per slice. That is the same trade the forward
makes with its V-split, and the tensor-core version is expected to replace
both with a TMEM accumulator instead.

The math, with ``p_j = exp2(s_j - lse)`` over the selected slots only and
``D = sum_j p_j dP_j``:

    dP_j  = dO . v_j
    dS_j  = p_j * (dP_j - D)          # dL/ds in natural-log units
    dQ   += scale * dS @ K
    dV_j += p_j * dO                  # folded into dKV below
    dK_j += scale * dS^T @ Q
    dSink = -p_sink * D

``lse`` here is the softmax normaliser *including* the sink: the sink adds a
term to the same denominator, so the KV weights are ``exp(s - lse)`` and not
``exp(s - lse_kv)``. With no sink the two statistics coincide, which is why the
kernel takes the one that always exists.

``dKV`` is one gradient: the same latent row is both K and V, so the K part
(``scale * dS^T Q``) and the V part (``p^T dO``) are summed into the same row,
exactly like the forward reads the same rows for both roles.

Layout/numerics follow `flash_sparse_mla_fwd_sm100`:
- ``s`` is kept in log2 units and stacked with ``exp2``, so ``p`` matches the
  forward bit for bit up to the sum order;
- ``p_sink = exp2(sink*log2(e) - lse*log2(e))`` is only needed for ``dSink``;
- an all-invalid row yields zero gradients everywhere.

Determinism: the fp32 ``dKV``/``dSink`` atomics accumulate in arrival order, so
repeated runs are not bit-identical (cuDNN's conflict-rank mode is the
reference for a deterministic variant; it needs a conflict-free scatter, which
this first version does not have).
"""

from __future__ import annotations

import math
from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

from . import utils
from .sparse_mla_metadata import (
    SPARSE_BWD_DPART,
    SPARSE_BWD_VCHUNK,
    SPARSE_TILE_K,
    slot_is_valid,
)


class FlashSparseMlaBwdSm100:
    """Scalar correctness baseline for token-index sparse MLA backward."""

    def __init__(
        self,
        head_dim: int,
        num_heads: int = 64,
        head_dim_v: int = 512,
        topk: int = 512,
        is_causal: bool = False,
        has_sink: bool = False,
        has_lengths: bool = False,
        num_threads: int = 128,
        dsplit: int = SPARSE_BWD_DPART,
    ):
        assert head_dim in (512, 576), f"head_dim must be 512 or 576, got {head_dim}"
        assert num_heads == 64, f"this version serves 64 query heads, got {num_heads}"
        assert head_dim_v == 512, f"head_dim_v must be 512, got {head_dim_v}"
        assert topk % SPARSE_TILE_K == 0, f"topk must be a multiple of {SPARSE_TILE_K}, got {topk}"
        assert num_threads == 128, "the scalar baseline uses 128 threads"
        assert dsplit == SPARSE_BWD_DPART, f"dsplit is fixed at {SPARSE_BWD_DPART}"
        assert head_dim % dsplit == 0, (
            f"a uniform slice needs head_dim ({head_dim}) divisible by {dsplit}"
        )

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.head_dim_v = head_dim_v
        self.topk = topk
        self.is_causal = is_causal
        self.has_sink = has_sink
        self.has_lengths = has_lengths
        self.num_threads = num_threads
        self.dsplit = dsplit

        self.num_d_splits = head_dim // dsplit
        self.v_chunk = SPARSE_BWD_VCHUNK
        self.num_v_chunks = head_dim_v // self.v_chunk
        self.num_tiles = topk // SPARSE_TILE_K
        assert (head_dim_v % self.v_chunk) == 0

    # -- shared-memory budget ------------------------------------------------

    def _smem_bytes(self) -> int:
        def al(n):
            return (n + 127) // 128 * 128

        total = 0
        total += al(SPARSE_TILE_K * self.head_dim * 2)  # K rows (K and V share)
        total += al(self.num_heads * self.dsplit * 2)  # Q slice / score chunk
        total += al(self.num_heads * self.v_chunk * 2)  # dO chunk
        total += al(self.num_heads * SPARSE_TILE_K * 4)  # S, reused for dS
        total += al(self.num_heads * SPARSE_TILE_K * 4)  # P
        total += al(self.num_heads * SPARSE_TILE_K * 4)  # dP
        total += al(self.num_heads * self.dsplit * 4)  # dQ slice accumulator
        total += al(self.num_heads * 4 * 4)  # D, lse, dSink
        total += al(SPARSE_TILE_K * 4)  # per-slot validity
        return total

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # [B, S, H, D]
        mKV: cute.Tensor,  # [B, S_kv, D]
        mIdx: cute.Tensor,  # [B, S, K] int32
        mDO: cute.Tensor,  # [B, S, H, Dv]
        mDq: cute.Tensor,  # [B, S, H, D]
        mDkv: cute.Tensor,  # [B, S_kv, D] fp32 accumulate
        mLse: cute.Tensor,  # [B, H, S] fp32, sink-inclusive softmax normaliser
        mSink: Optional[cute.Tensor],  # [H] fp32 or None
        mDsi: Optional[cute.Tensor],  # [H] fp32 or None
        mLen: Optional[cute.Tensor],  # [B, S] int32 or None
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        dtype = mQ.element_type
        if cutlass.const_expr(dtype not in [cutlass.Float16, cutlass.BFloat16]):
            raise TypeError("q must be Float16 or BFloat16")
        if cutlass.const_expr(mKV.element_type != dtype):
            raise TypeError("kv dtype must match q")
        if cutlass.const_expr(mDO.element_type != dtype):
            raise TypeError("dO dtype must match q")
        if cutlass.const_expr(mDq.element_type != dtype):
            raise TypeError("dQ dtype must match q")
        if cutlass.const_expr(mDkv.element_type != Float32):
            raise TypeError("dKV accumulate buffer must be Float32")
        if cutlass.const_expr(mIdx.element_type != Int32):
            raise TypeError("indices must be Int32")
        if cutlass.const_expr(mLse.element_type != Float32):
            raise TypeError("lse must be Float32")
        if cutlass.const_expr(self.has_sink):
            if cutlass.const_expr(mSink is None or mDsi is None):
                raise TypeError("has_sink requires sink and dSink buffers")
            if cutlass.const_expr(mSink.element_type != Float32):
                raise TypeError("sink must be Float32")
            if cutlass.const_expr(mDsi.element_type != Float32):
                raise TypeError("dSink buffer must be Float32")
        if cutlass.const_expr(self.has_lengths and mLen is None):
            raise TypeError("has_lengths requires a lengths tensor")

        batch = mQ.shape[0]
        seqlen_q = mQ.shape[1]

        self.kernel(
            mQ,
            mKV,
            mIdx,
            mDO,
            mDq,
            mDkv,
            mLse,
            mSink,
            mDsi,
            mLen,
            softmax_scale,
        ).launch(
            grid=(batch * seqlen_q, self.num_d_splits, 1),
            block=[self.num_threads, 1, 1],
            smem=self._smem_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mIdx: cute.Tensor,
        mDO: cute.Tensor,
        mDq: cute.Tensor,
        mDkv: cute.Tensor,
        mLse: cute.Tensor,
        mSink: Optional[cute.Tensor],
        mDsi: Optional[cute.Tensor],
        mLen: Optional[cute.Tensor],
        softmax_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        qidx, split, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        sK = smem.allocate_tensor(
            mKV.element_type,
            cute.make_layout((SPARSE_TILE_K, self.head_dim), stride=(self.head_dim, 1)),
            byte_alignment=128,
        )
        sQc = smem.allocate_tensor(
            mQ.element_type,
            cute.make_layout((self.num_heads, self.dsplit), stride=(self.dsplit, 1)),
            byte_alignment=128,
        )
        sDOc = smem.allocate_tensor(
            mQ.element_type,
            cute.make_layout((self.num_heads, self.v_chunk), stride=(self.v_chunk, 1)),
            byte_alignment=128,
        )
        sS = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_heads, SPARSE_TILE_K), stride=(SPARSE_TILE_K, 1)),
            byte_alignment=128,
        )
        sP = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_heads, SPARSE_TILE_K), stride=(SPARSE_TILE_K, 1)),
            byte_alignment=128,
        )
        sDP = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_heads, SPARSE_TILE_K), stride=(SPARSE_TILE_K, 1)),
            byte_alignment=128,
        )
        sDq = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_heads, self.dsplit), stride=(self.dsplit, 1)),
            byte_alignment=128,
        )
        sD = smem.allocate_tensor(Float32, cute.make_layout((self.num_heads,), stride=(1,)), byte_alignment=32)
        sLse = smem.allocate_tensor(Float32, cute.make_layout((self.num_heads,), stride=(1,)), byte_alignment=32)
        sDsi = smem.allocate_tensor(Float32, cute.make_layout((self.num_heads,), stride=(1,)), byte_alignment=32)
        sValid = smem.allocate_tensor(Int32, cute.make_layout((SPARSE_TILE_K,), stride=(1,)), byte_alignment=32)

        LOG2_E = Float32(math.log2(math.e))

        seqlen_q = mQ.shape[1]
        seqlen_k = mKV.shape[1]
        b = qidx // seqlen_q
        q_pos = qidx % seqlen_q
        seqlen_k_minus_q = seqlen_k - seqlen_q

        c0 = split * self.dsplit

        if cutlass.const_expr(self.has_lengths):
            valid_len = mLen[b, q_pos]
        else:
            valid_len = Int32(self.topk)

        # ---- zero the dQ slice and the sink accumulator ---------------------
        for it in cutlass.range((self.num_heads * self.dsplit) // self.num_threads):
            flat = it * self.num_threads + tidx
            sDq[flat // self.dsplit, flat % self.dsplit] = Float32(0.0)

        if tidx < self.num_heads:
            sDsi[tidx] = Float32(0.0)
            sLse[tidx] = mLse[b, tidx, q_pos] * LOG2_E
        cute.arch.sync_threads()

        for tile in cutlass.range(self.num_tiles):
            # ---- gather 64 selected rows ------------------------------------
            kv_elems = SPARSE_TILE_K * self.head_dim
            for it in cutlass.range(kv_elems // self.num_threads):
                flat = it * self.num_threads + tidx
                j = flat // self.head_dim
                d = flat % self.head_dim
                slot = tile * SPARSE_TILE_K + j
                idx = mIdx[b, q_pos, slot]
                valid = slot_is_valid(
                    idx,
                    slot,
                    valid_len,
                    seqlen_k,
                    q_pos,
                    seqlen_k_minus_q,
                    self.is_causal,
                )
                if valid:
                    sK[j, d] = mKV[b, idx, d]
                else:
                    sK[j, d] = mKV.element_type(0.0)
                if d == 0:
                    if valid:
                        sValid[j] = Int32(1)
                    else:
                        sValid[j] = Int32(0)
            cute.arch.sync_threads()

            # ---- zero S and dP ---------------------------------------------
            score_elems = self.num_heads * SPARSE_TILE_K
            for it in cutlass.range(score_elems // self.num_threads):
                flat = it * self.num_threads + tidx
                sS[flat // SPARSE_TILE_K, flat % SPARSE_TILE_K] = Float32(0.0)
                sDP[flat // SPARSE_TILE_K, flat % SPARSE_TILE_K] = Float32(0.0)
            cute.arch.sync_threads()

            # ---- S = Q K^T over the whole Dqk, one 64-wide chunk at a time --
            for c in range(self.num_d_splits):
                dc0 = c * self.dsplit
                for it in cutlass.range((self.num_heads * self.dsplit) // self.num_threads):
                    flat = it * self.num_threads + tidx
                    sQc[flat // self.dsplit, flat % self.dsplit] = mQ[
                        b, q_pos, flat // self.dsplit, dc0 + flat % self.dsplit
                    ]
                cute.arch.sync_threads()
                h_s = tidx % self.num_heads
                jh_s = tidx // self.num_heads
                for jj in cutlass.range(SPARSE_TILE_K // 2):
                    j = jh_s * (SPARSE_TILE_K // 2) + jj
                    acc = Float32(0.0)
                    for dd in cutlass.range(self.dsplit):
                        acc += Float32(sQc[h_s, dd]) * Float32(sK[j, dc0 + dd])
                    sS[h_s, j] = sS[h_s, j] + acc
                cute.arch.sync_threads()

            h_s = tidx % self.num_heads
            jh_s = tidx // self.num_heads
            for jj in cutlass.range(SPARSE_TILE_K // 2):
                j = jh_s * (SPARSE_TILE_K // 2) + jj
                sS[h_s, j] = sS[h_s, j] * (softmax_scale * LOG2_E)
            cute.arch.sync_threads()

            # ---- P = exp2(S - lse) -----------------------------------------
            # lse is the sink-inclusive normaliser: the sink shares the
            # denominator with the slots, so it must be in it here too.
            if tidx < self.num_heads:
                row = tidx
                lse = sLse[row]
                for j in cutlass.range(SPARSE_TILE_K):
                    p = Float32(0.0)
                    if sValid[j] != 0:
                        p = cute.arch.exp2(sS[row, j] - lse)
                    sP[row, j] = p
            cute.arch.sync_threads()

            # ---- dP = dO . V, over all 512 V columns ------------------------
            for c in range(self.num_v_chunks):
                vc0 = c * self.v_chunk
                for it in cutlass.range((self.num_heads * self.v_chunk) // self.num_threads):
                    flat = it * self.num_threads + tidx
                    sDOc[flat // self.v_chunk, flat % self.v_chunk] = mDO[
                        b, q_pos, flat // self.v_chunk, vc0 + flat % self.v_chunk
                    ]
                cute.arch.sync_threads()
                h_d = tidx % self.num_heads
                jh_d = tidx // self.num_heads
                for jj in cutlass.range(SPARSE_TILE_K // 2):
                    j = jh_d * (SPARSE_TILE_K // 2) + jj
                    acc = Float32(0.0)
                    for dd in cutlass.range(self.v_chunk):
                        acc += Float32(sDOc[h_d, dd]) * Float32(sK[j, vc0 + dd])
                    sDP[h_d, j] = sDP[h_d, j] + acc
                cute.arch.sync_threads()

            # ---- D = sum_j P dP --------------------------------------------
            if tidx < self.num_heads:
                row = tidx
                acc = Float32(0.0)
                for j in cutlass.range(SPARSE_TILE_K):
                    acc += sP[row, j] * sDP[row, j]
                sD[row] = acc
            cute.arch.sync_threads()

            # ---- dS = P (dP - D), stored over S -----------------------------
            h_ds = tidx % self.num_heads
            jh_ds = tidx // self.num_heads
            for jj in cutlass.range(SPARSE_TILE_K // 2):
                j = jh_ds * (SPARSE_TILE_K // 2) + jj
                sS[h_ds, j] = sP[h_ds, j] * (sDP[h_ds, j] - sD[h_ds])
            cute.arch.sync_threads()

            # ---- dSink += -p_sink * D (one split owns it) -------------------
            if cutlass.const_expr(self.has_sink):
                if split == 0:
                    if tidx < self.num_heads:
                        row = tidx
                        sink_log2 = Float32(mSink[row]) * LOG2_E
                        p_sink = Float32(0.0)
                        if sink_log2 > -Float32.inf:
                            if sLse[row] > -Float32.inf:
                                p_sink = cute.arch.exp2(sink_log2 - sLse[row])
                        sDsi[row] = sDsi[row] - p_sink * sD[row]
                    cute.arch.sync_threads()

            # ---- dQ[:, c0:c0+dsplit] += scale * dS @ K ----------------------
            for it in cutlass.range((self.num_heads * self.dsplit) // self.num_threads):
                flat = it * self.num_threads + tidx
                h_q = flat // self.dsplit
                d_q = flat % self.dsplit
                acc = Float32(0.0)
                for j in cutlass.range(SPARSE_TILE_K):
                    acc += Float32(sS[h_q, j]) * Float32(sK[j, c0 + d_q])
                sDq[h_q, d_q] = sDq[h_q, d_q] + acc * softmax_scale
            cute.arch.sync_threads()

            # ---- dKV[token, c0:c0+dsplit] += scale * dS^T Q + P^T dO --------
            # The same latent row is K and V, so both terms land on one row.
            # Only the first head_dim_v columns have a V role; the tail of a
            # 576-wide head (the rope channels) takes the K term alone.
            for it in cutlass.range((self.num_heads * self.dsplit) // self.num_threads):
                flat = it * self.num_threads + tidx
                sQc[flat // self.dsplit, flat % self.dsplit] = mQ[
                    b, q_pos, flat // self.dsplit, c0 + flat % self.dsplit
                ]
            if c0 < self.head_dim_v:
                for it in cutlass.range((self.num_heads * self.dsplit) // self.num_threads):
                    flat = it * self.num_threads + tidx
                    sDOc[flat // self.dsplit, flat % self.dsplit] = mDO[
                        b, q_pos, flat // self.dsplit, c0 + flat % self.dsplit
                    ]
            cute.arch.sync_threads()
            for it in cutlass.range((SPARSE_TILE_K * self.dsplit) // self.num_threads):
                flat = it * self.num_threads + tidx
                j = flat // self.dsplit
                d_k = flat % self.dsplit
                if sValid[j] != 0:
                    acc_k = Float32(0.0)
                    for h_k in cutlass.range(self.num_heads):
                        acc_k += Float32(sS[h_k, j]) * Float32(sQc[h_k, d_k])
                    acc_k = acc_k * softmax_scale
                    acc_v = Float32(0.0)
                    if c0 < self.head_dim_v:
                        for h_v in cutlass.range(self.num_heads):
                            acc_v += Float32(sP[h_v, j]) * Float32(sDOc[h_v, d_k])
                    idx = mIdx[b, q_pos, tile * SPARSE_TILE_K + j]
                    cute.arch.atomic_add(
                        utils.elem_pointer(mDkv, (b, idx, c0 + d_k)),
                        acc_k + acc_v,
                        sem="relaxed",
                        scope="gpu",
                    )
            cute.arch.sync_threads()

        # ---- write dQ slice ------------------------------------------------
        for it in cutlass.range((self.num_heads * self.dsplit) // self.num_threads):
            flat = it * self.num_threads + tidx
            mDq[b, q_pos, flat // self.dsplit, c0 + flat % self.dsplit] = mDq.element_type(
                sDq[flat // self.dsplit, flat % self.dsplit]
            )

        # ---- publish dSink -------------------------------------------------
        if cutlass.const_expr(self.has_sink):
            if split == 0:
                if tidx < self.num_heads:
                    cute.arch.atomic_add(
                        utils.elem_pointer(mDsi, (tidx,)),
                        sDsi[tidx],
                        sem="relaxed",
                        scope="gpu",
                    )


class SparseMlaDkvPostprocess:
    """fp32 dKV accumulator -> q dtype.

    The scatter above accumulates in fp32 so that many queries contributing to
    the same latent row do not lose bits to a bf16 read-modify-write. This pass
    is the only place the value is rounded, once.
    """

    def __init__(self, dtype, num_threads: int = 256, elems_per_thread: int = 4):
        self.dtype = dtype
        self.num_threads = num_threads
        self.elems_per_thread = elems_per_thread

    @cute.jit
    def __call__(
        self,
        mAccum: cute.Tensor,  # [B, S_kv, D] fp32
        mOut: cute.Tensor,  # [B, S_kv, D] dtype
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(mAccum.element_type != Float32):
            raise TypeError("dKV accumulator must be Float32")
        if cutlass.const_expr(mOut.element_type != self.dtype):
            raise TypeError("dKV output dtype mismatch")

        total = mAccum.shape[0] * mAccum.shape[1] * mAccum.shape[2]
        per_block = self.num_threads * self.elems_per_thread
        blocks = (total + per_block - 1) // per_block

        self.kernel(mAccum, mOut).launch(
            grid=(blocks, 1, 1),
            block=[self.num_threads, 1, 1],
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mAccum: cute.Tensor, mOut: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        seqlen_k = mAccum.shape[1]
        head_dim = mAccum.shape[2]
        total = mAccum.shape[0] * seqlen_k * head_dim
        per_block = self.num_threads * self.elems_per_thread

        for it in cutlass.range(self.elems_per_thread):
            flat = bidx * per_block + it * self.num_threads + tidx
            if flat < total:
                bi = flat // (seqlen_k * head_dim)
                rem = flat % (seqlen_k * head_dim)
                si = rem // head_dim
                di = rem % head_dim
                mOut[bi, si, di] = mOut.element_type(mAccum[bi, si, di])
