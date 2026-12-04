# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The FlashMask Authors. All rights reserved.

"""Token-index sparse MLA forward, SM100.

One CTA handles one (query, V-split):

    Q:  [64 heads, Dqk]        one query's heads fill the MMA M dimension
    K:  [64 slots, Dqk]        gathered by `indices`, one tile at a time
    V:  [64 slots, 128]        the V-split's 128 columns of the same latent rows

so one KV gather feeds all 64 heads. The softmax runs over the selected slots
only; a slot is dropped either because its id is out of range / absent, because
it is past `lengths`, or because causal hides it.

Why a scalar mainloop first: the tensor-core version needs a TMEM budget that
only works with a 2-CTA folded accumulator at Dv=512 (see
`FlashAttentionForwardSm100.tmem_*`), which is a much larger bring-up. This file
keeps the contract, the gather, the validity predicate and the sink/LSE
semantics identical, so a tensor-core tile loop can replace the one below
without touching the API or the tests.

Layout/numerics:
- scores are scaled by `softmax_scale * log2(e)` and kept in log2 units; the
  softmax uses `exp2`.
- `lse` includes `learnable_sink`; `lse_kv` excludes it. Both are natural-log.
- an all-invalid row gives `O = 0`; `lse = -inf` without a sink, `lse = sink`
  with a finite one.
"""

from __future__ import annotations

import math
from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

from .sparse_mla_metadata import SPARSE_TILE_K, SPARSE_V_SPLIT, slot_is_valid


class FlashSparseMlaFwdSm100:
    """Scalar correctness baseline for token-index sparse MLA forward."""

    def __init__(
        self,
        head_dim: int,
        num_heads: int = 64,
        head_dim_v: int = 512,
        topk: int = 512,
        is_causal: bool = False,
        has_sink: bool = False,
        has_lengths: bool = False,
        has_lse: bool = False,
        has_lse_kv: bool = False,
        num_threads: int = 128,
    ):
        assert head_dim in (512, 576), f"head_dim must be 512 or 576, got {head_dim}"
        assert num_heads == 64, f"this version serves 64 query heads, got {num_heads}"
        assert head_dim_v == 512, f"head_dim_v must be 512, got {head_dim_v}"
        assert topk % SPARSE_TILE_K == 0, f"topk must be a multiple of {SPARSE_TILE_K}, got {topk}"
        assert num_threads == 128, "the scalar baseline uses 128 threads"

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.head_dim_v = head_dim_v
        self.topk = topk
        self.is_causal = is_causal
        self.has_sink = has_sink
        self.has_lengths = has_lengths
        self.has_lse = has_lse
        self.has_lse_kv = has_lse_kv
        self.num_threads = num_threads

        self.num_v_splits = (head_dim_v + SPARSE_V_SPLIT - 1) // SPARSE_V_SPLIT
        self.v_width = SPARSE_V_SPLIT
        self.num_tiles = topk // SPARSE_TILE_K

    # -- shared-memory budget ------------------------------------------------

    def _smem_bytes(self) -> int:
        def al(n):
            return (n + 127) // 128 * 128

        total = 0
        total += al(self.num_heads * self.head_dim * 2)  # Q, fp16/bf16
        total += al(SPARSE_TILE_K * self.head_dim * 2)  # K rows
        total += al(self.num_heads * self.v_width * 4)  # O, fp32
        total += al(self.num_heads * SPARSE_TILE_K * 4)  # S, fp32
        total += al(self.num_heads * SPARSE_TILE_K * 4)  # P, fp32
        total += al(self.num_heads * 4 * 3)  # m, l, correction
        total += al(SPARSE_TILE_K * 4)  # per-slot validity
        return total

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # [B, S, H, D]
        mKV: cute.Tensor,  # [B, S_kv, D]
        mIdx: cute.Tensor,  # [B, S, K] int32
        mOut: cute.Tensor,  # [B, S, H, Dv]
        mLse: Optional[cute.Tensor],  # [B, H, S] fp32 or None
        mLseKv: Optional[cute.Tensor],  # [B, H, S] fp32 or None
        mSink: Optional[cute.Tensor],  # [H] fp32 or None
        mLen: Optional[cute.Tensor],  # [B, S] int32 or None
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(mQ.element_type not in [cutlass.Float16, cutlass.BFloat16]):
            raise TypeError("q must be Float16 or BFloat16")
        if cutlass.const_expr(mKV.element_type != mQ.element_type):
            raise TypeError("kv dtype must match q")
        if cutlass.const_expr(mIdx.element_type != Int32):
            raise TypeError("indices must be Int32")
        if cutlass.const_expr(mOut.element_type != mQ.element_type):
            raise TypeError("out dtype must match q")
        if cutlass.const_expr(self.has_lse):
            if cutlass.const_expr(mLse.element_type != Float32):
                raise TypeError("lse must be Float32")
        if cutlass.const_expr(self.has_lse_kv):
            if cutlass.const_expr(mLseKv.element_type != Float32):
                raise TypeError("lse_kv must be Float32")
        if cutlass.const_expr(self.has_sink and mSink is None):
            raise TypeError("has_sink requires a sink tensor")
        if cutlass.const_expr(self.has_lengths and mLen is None):
            raise TypeError("has_lengths requires a lengths tensor")

        batch = mQ.shape[0]
        seqlen_q = mQ.shape[1]
        grid = (batch * seqlen_q, self.num_v_splits, 1)

        self.kernel(
            mQ,
            mKV,
            mIdx,
            mOut,
            mLse,
            mLseKv,
            mSink,
            mLen,
            softmax_scale,
        ).launch(
            grid=grid,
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
        mOut: cute.Tensor,
        mLse: Optional[cute.Tensor],
        mLseKv: Optional[cute.Tensor],
        mSink: Optional[cute.Tensor],
        mLen: Optional[cute.Tensor],
        softmax_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        qidx, vsplit, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        sQ = smem.allocate_tensor(
            mQ.element_type,
            cute.make_layout((self.num_heads, self.head_dim), stride=(self.head_dim, 1)),
            byte_alignment=128,
        )
        sK = smem.allocate_tensor(
            mKV.element_type,
            cute.make_layout((SPARSE_TILE_K, self.head_dim), stride=(self.head_dim, 1)),
            byte_alignment=128,
        )
        sO = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_heads, self.v_width), stride=(self.v_width, 1)),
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
        sM = smem.allocate_tensor(Float32, cute.make_layout((self.num_heads,), stride=(1,)), byte_alignment=32)
        sL = smem.allocate_tensor(Float32, cute.make_layout((self.num_heads,), stride=(1,)), byte_alignment=32)
        sCorr = smem.allocate_tensor(Float32, cute.make_layout((self.num_heads,), stride=(1,)), byte_alignment=32)
        sValid = smem.allocate_tensor(Int32, cute.make_layout((SPARSE_TILE_K,), stride=(1,)), byte_alignment=32)

        LOG2_E = Float32(math.log2(math.e))
        LN2 = Float32(math.log(2.0))

        batch = mQ.shape[0]
        seqlen_q = mQ.shape[1]
        seqlen_k = mKV.shape[1]
        b = qidx // seqlen_q
        q_pos = qidx % seqlen_q
        seqlen_k_minus_q = seqlen_k - seqlen_q

        if cutlass.const_expr(self.has_lengths):
            valid_len = mLen[b, q_pos]
        else:
            valid_len = Int32(self.topk)

        # ---- Q: 64 heads of this query -----------------------------------
        q_elems = self.num_heads * self.head_dim
        for it in cutlass.range(q_elems // self.num_threads):
            flat = it * self.num_threads + tidx
            h = flat // self.head_dim
            d = flat % self.head_dim
            sQ[h, d] = mQ[b, q_pos, h, d]

        # ---- O = 0, m = -inf, l = 0 ---------------------------------------
        o_elems = self.num_heads * self.v_width
        for it in cutlass.range(o_elems // self.num_threads):
            flat = it * self.num_threads + tidx
            sO[flat // self.v_width, flat % self.v_width] = Float32(0.0)

        if tidx < self.num_heads:
            sM[tidx] = -Float32.inf
            sL[tidx] = Float32(0.0)
            sCorr[tidx] = Float32(1.0)
        cute.arch.sync_threads()

        v_base = vsplit * self.v_width

        for tile in cutlass.range(self.num_tiles):
            # ---- gather 64 selected rows ---------------------------------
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

            # ---- S = Q K^T, scaled into log2 units -----------------------
            h = tidx % self.num_heads
            j_half = tidx // self.num_heads
            for jj in cutlass.range(SPARSE_TILE_K // 2):
                j = j_half * (SPARSE_TILE_K // 2) + jj
                acc = Float32(0.0)
                for d in cutlass.range(self.head_dim):
                    acc += Float32(sQ[h, d]) * Float32(sK[j, d])
                sS[h, j] = acc * (softmax_scale * LOG2_E)
            cute.arch.sync_threads()

            # ---- online softmax ------------------------------------------
            if tidx < self.num_heads:
                row = tidx
                m_old = sM[row]
                row_max = -Float32.inf
                for j in cutlass.range(SPARSE_TILE_K):
                    if sValid[j] != 0:
                        score = sS[row, j]
                        if score > row_max:
                            row_max = score
                m_new = m_old
                if row_max > m_new:
                    m_new = row_max
                corr = Float32(0.0)
                if m_new == -Float32.inf:
                    corr = Float32(0.0)
                else:
                    corr = cute.arch.exp2(m_old - m_new)
                l = sL[row] * corr
                for j in cutlass.range(SPARSE_TILE_K):
                    p = Float32(0.0)
                    if sValid[j] != 0:
                        p = cute.arch.exp2(sS[row, j] - m_new)
                        l += p
                    sP[row, j] = p
                sM[row] = m_new
                sL[row] = l
                sCorr[row] = corr
            cute.arch.sync_threads()

            # ---- O += P V -------------------------------------------------
            row = tidx % self.num_heads
            d_half = tidx // self.num_heads
            corr = sCorr[row]
            for dd in cutlass.range(self.v_width // 2):
                d = d_half * (self.v_width // 2) + dd
                acc = sO[row, d] * corr
                for j in cutlass.range(SPARSE_TILE_K):
                    acc += Float32(sP[row, j]) * Float32(sK[j, v_base + d])
                sO[row, d] = acc
            cute.arch.sync_threads()

        # ---- sink merge ----------------------------------------------------
        if tidx < self.num_heads:
            row = tidx
            m_kv = sM[row]
            l_kv = sL[row]
            lse_kv = -Float32.inf
            if l_kv > Float32(0.0):
                lse_kv = (m_kv + cute.math.log2(l_kv, fastmath=True)) * LN2
            if cutlass.const_expr(self.has_lse_kv):
                if vsplit == 0:
                    mLseKv[b, row, q_pos] = lse_kv

            m_total = m_kv
            l_total = l_kv
            sink_scale = Float32(1.0)
            if cutlass.const_expr(self.has_sink):
                sink_log2 = Float32(mSink[row]) * LOG2_E
                if sink_log2 > m_total:
                    if m_total == -Float32.inf:
                        sink_scale = Float32(0.0)
                    else:
                        sink_scale = cute.arch.exp2(m_total - sink_log2)
                    l_total = l_total * sink_scale + Float32(1.0)
                    m_total = sink_log2
                else:
                    l_total += cute.arch.exp2(sink_log2 - m_total)
            # Always publish the O rescale: the last KV tile may have left a
            # correction < 1 in sCorr, and without a sink the epilogue must not
            # apply it again.
            sCorr[row] = sink_scale
            sM[row] = m_total
            sL[row] = l_total
        cute.arch.sync_threads()

        # ---- write O and LSE ----------------------------------------------
        for it in cutlass.range(o_elems // self.num_threads):
            flat = it * self.num_threads + tidx
            row = flat // self.v_width
            d = flat % self.v_width
            l_total = sL[row]
            scale = Float32(0.0)
            if l_total > Float32(0.0):
                scale = sCorr[row] / l_total
            mOut[b, q_pos, row, v_base + d] = mQ.element_type(sO[row, d] * scale)

        if vsplit == 0:
            if tidx < self.num_heads:
                row = tidx
                l_total = sL[row]
                if cutlass.const_expr(self.has_lse):
                    if l_total > Float32(0.0):
                        mLse[b, row, q_pos] = (
                            sM[row] + cute.math.log2(l_total, fastmath=True)
                        ) * LN2
                    else:
                        mLse[b, row, q_pos] = -Float32.inf
