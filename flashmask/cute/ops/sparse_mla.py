# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The FlashMask Authors. All rights reserved.

"""Host side of token-index sparse MLA.

This layer owns the contract, the allocations and the compile cache. It does
not generate ids: callers pass the result of their indexer / Top-K, and the
meaning of an id is defined once in `sparse_mla_metadata`.

Scope: 64 query heads, Dqk in {512, 576}, Dv 512, fp16/bf16, dense layout.
Anything else declines with a ValueError instead of silently running a
different function. Forward is v1; backward is a second entry point here
(`sparse_mla_backward`) so the two share `validate`, the allocator and the
compile cache.
"""

from __future__ import annotations

import math
from typing import Optional

import cuda.bindings.driver as cuda

import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from ...backend import get_backend
from ..flash_sparse_mla_bwd_sm100 import FlashSparseMlaBwdSm100, SparseMlaDkvPostprocess
from ..flash_sparse_mla_fwd_sm100 import FlashSparseMlaFwdSm100
from ..sparse_mla_metadata import SPARSE_TILE_K, describe, validate

__all__ = ["sparse_mla_attention", "sparse_mla_backward"]

# (dtype, config) -> compiled launchable. Shapes are part of the key in this
# first version: the kernel indexes tensors with static extents.
_compile_cache: dict = {}


def _cute_tensor(x, align: int = 16):
    return from_dlpack(x.detach(), assumed_align=align)


def _check_grad(be, *tensors, allow: bool = False) -> None:
    if allow:
        return
    for t in tensors:
        if t is not None and be.requires_grad(t):
            raise NotImplementedError(
                "sparse_mla_attention is forward-only when called directly; "
                "call it through the frontend so the autograd wiring runs"
            )


def sparse_mla_attention(
    q,
    kv,
    indices,
    *,
    lengths=None,
    learnable_sink=None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    return_kv_lse: bool = False,
    out=None,
    lse=None,
    _allow_grad: bool = False,
):
    """Sparse MLA forward over a per-query Top-K slot list.

    Args:
        q: ``[B, S, 64, Dqk]`` fp16/bf16.
        kv: ``[B, S_kv, Dqk]``, the same latent used as K and V.
        indices: ``[B, S, K]`` int32, batch-local ids. ``-1`` is invalid.
            ``K`` must already be a multiple of 64 (the frontend pads).
        lengths: optional ``[B, S]`` int32, valid prefix length per query row.
        learnable_sink: optional ``[64]`` fp32 additive logit per head. It only
            enters the denominator; ``lse`` includes it, ``lse_kv`` does not.
        causal: adds ``id <= q_pos + (S_kv - S)`` as one more validity
            predicate. It does not change the iteration.
        return_lse: also return ``lse`` ``[B, 64, S]`` fp32.
        return_kv_lse: also return ``lse_kv`` (KV-only, excludes the sink).
        out, lse: optional pre-allocated outputs.
        _allow_grad: set by the autograd wrappers, which run this under a
            no-grad scope on purpose.

    Returns:
        ``out``, or ``(out, lse)``, or ``(out, lse, lse_kv)``.
    """
    be = get_backend(q, kv, kv)
    _check_grad(be, q, kv, allow=_allow_grad)

    # Baseline staging: the scalar kernel indexes every operand with static
    # strides. Keeping this explicit is cheaper to reason about than a hidden
    # layout assumption; revisit when the tensor-core mainloop lands.
    q = be.contiguous(q)
    kv = be.contiguous(kv)
    indices = be.contiguous(indices)
    if lengths is not None:
        lengths = be.contiguous(lengths)
    if learnable_sink is not None:
        learnable_sink = be.contiguous(learnable_sink)

    if len(q.shape) != 4:
        raise ValueError(f"q must be [B, S, H, D], got {tuple(q.shape)}")
    if len(kv.shape) != 3:
        raise ValueError(f"kv must be [B, S_kv, D], got {tuple(kv.shape)}")
    if len(indices.shape) != 3:
        raise ValueError(f"indices must be [B, S, K], got {tuple(indices.shape)}")

    batch, seqlen_q, num_heads, head_dim = q.shape
    seqlen_k = kv.shape[1]
    topk = indices.shape[2]
    head_dim_v = 512

    if topk % SPARSE_TILE_K != 0:
        raise ValueError(
            f"indices last dim {topk} must be a multiple of {SPARSE_TILE_K}; "
            "pad with -1 before calling"
        )

    validate(
        q_shape=tuple(q.shape),
        q_dtype=q.dtype,
        kv_shape=tuple(kv.shape),
        kv_dtype=kv.dtype,
        idx_shape=tuple(indices.shape),
        idx_dtype=indices.dtype,
        sink_shape=None if learnable_sink is None else tuple(learnable_sink.shape),
        sink_dtype=None if learnable_sink is None else learnable_sink.dtype,
        lengths_shape=None if lengths is None else tuple(lengths.shape),
        lengths_dtype=None if lengths is None else lengths.dtype,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        num_heads=num_heads,
        supported_dtypes=(be.float16, be.bfloat16),
        int32_dtype=be.int32,
        float32_dtype=be.float32,
    )

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    if out is None:
        out = be.empty([batch, seqlen_q, num_heads, head_dim_v], dtype=q.dtype)
    if return_lse and lse is None:
        lse = be.empty([batch, num_heads, seqlen_q], dtype=be.float32)
    if not return_lse:
        lse = None
    lse_kv = (
        be.empty([batch, num_heads, seqlen_q], dtype=be.float32)
        if return_kv_lse
        else None
    )

    cfg = describe(
        batch=batch,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        num_heads=num_heads,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        topk=topk,
        has_lengths=lengths is not None,
        has_sink=learnable_sink is not None,
        is_causal=bool(causal),
    )

    stream = cuda.CUstream(be.cuda_stream())
    q_t = _cute_tensor(q)
    kv_t = _cute_tensor(kv)
    idx_t = _cute_tensor(indices, align=4)
    out_t = _cute_tensor(out)
    lse_t = _cute_tensor(lse, align=4) if lse is not None else None
    lse_kv_t = _cute_tensor(lse_kv, align=4) if lse_kv is not None else None
    sink_t = _cute_tensor(learnable_sink, align=4) if learnable_sink is not None else None
    len_t = _cute_tensor(lengths, align=4) if lengths is not None else None

    key = (
        cfg.key(),
        str(q.dtype),
        str(be.device_of(q)),
        lse is not None,
        lse_kv is not None,
    )
    compiled = _compile_cache.get(key)
    if compiled is None:
        kernel = FlashSparseMlaFwdSm100(
            head_dim=head_dim,
            num_heads=num_heads,
            head_dim_v=head_dim_v,
            topk=topk,
            is_causal=bool(causal),
            has_sink=learnable_sink is not None,
            has_lengths=lengths is not None,
            has_lse=lse is not None,
            has_lse_kv=lse_kv is not None,
        )
        compiled = cute.compile(
            kernel,
            q_t,
            kv_t,
            idx_t,
            out_t,
            lse_t,
            lse_kv_t,
            sink_t,
            len_t,
            float(softmax_scale),
            stream=stream,
        )
        _compile_cache[key] = compiled

    compiled(
        q_t,
        kv_t,
        idx_t,
        out_t,
        lse_t,
        lse_kv_t,
        sink_t,
        len_t,
        float(softmax_scale),
        stream=stream,
    )

    if return_lse and return_kv_lse:
        return out, lse, lse_kv
    if return_lse:
        return out, lse
    if return_kv_lse:
        return out, lse_kv
    return out


def sparse_mla_backward(
    q,
    kv,
    indices,
    do,
    lse,
    *,
    lengths=None,
    learnable_sink=None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
    dq=None,
    dkv=None,
):
    """Sparse MLA backward over the same Top-K slot list as the forward.

    One fused kernel pass produces all three gradients; ``dKV`` is gathered
    through ``indices`` into an fp32 buffer with atomics and rounded once by a
    postprocess pass, matching the cuDNN DSA layout.

    Args:
        q, kv, indices, lengths, learnable_sink, causal: must be the exact
            values the forward saw, with ``indices`` already padded to a
            multiple of 64.
        do: ``[B, S, 64, Dv]`` dQ-side gradient, same dtype as ``q``.
        lse: ``[B, 64, S]`` fp32, the forward's softmax normaliser. With a sink
            it must be the sink-inclusive ``lse`` (the sink shares the
            denominator with the slots), which is also what a sink-free
            forward returns, so ``lse`` is always the right argument.
        deterministic: refused. ``dKV``/``dSink`` accumulate with fp32 atomics,
            so repeated runs differ in the last bits; a conflict-free scatter
            (cuDNN's conflict-rank mode) is not implemented in this version.
        dq, dkv: optional pre-allocated outputs.

    Returns:
        ``(dq, dkv, dsink)`` where ``dsink`` is ``None`` without a sink.
    """
    if deterministic:
        raise NotImplementedError(
            "sparse_mla_backward has no deterministic mode yet: dKV and dSink "
            "are accumulated with fp32 atomics (cuDNN's conflict-rank "
            "determinism needs a conflict-free scatter)"
        )

    be = get_backend(q, kv, do)

    q = be.contiguous(q)
    kv = be.contiguous(kv)
    indices = be.contiguous(indices)
    do = be.contiguous(do)
    lse = be.contiguous(lse)
    if lengths is not None:
        lengths = be.contiguous(lengths)
    if learnable_sink is not None:
        learnable_sink = be.contiguous(learnable_sink)

    batch, seqlen_q, num_heads, head_dim = q.shape
    seqlen_k = kv.shape[1]
    topk = indices.shape[2]
    head_dim_v = 512

    if topk % SPARSE_TILE_K != 0:
        raise ValueError(
            f"indices last dim {topk} must be a multiple of {SPARSE_TILE_K}; "
            "pad with -1 before calling"
        )
    if tuple(do.shape) != (batch, seqlen_q, num_heads, head_dim_v):
        raise ValueError(
            f"do must be [B, S, H, {head_dim_v}], got {tuple(do.shape)}"
        )

    validate(
        q_shape=tuple(q.shape),
        q_dtype=q.dtype,
        kv_shape=tuple(kv.shape),
        kv_dtype=kv.dtype,
        idx_shape=tuple(indices.shape),
        idx_dtype=indices.dtype,
        sink_shape=None if learnable_sink is None else tuple(learnable_sink.shape),
        sink_dtype=None if learnable_sink is None else learnable_sink.dtype,
        lengths_shape=None if lengths is None else tuple(lengths.shape),
        lengths_dtype=None if lengths is None else lengths.dtype,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        num_heads=num_heads,
        supported_dtypes=(be.float16, be.bfloat16),
        int32_dtype=be.int32,
        float32_dtype=be.float32,
    )

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    has_sink = learnable_sink is not None

    if dq is None:
        dq = be.empty([batch, seqlen_q, num_heads, head_dim], dtype=q.dtype)
    if dkv is None:
        dkv = be.empty([batch, seqlen_k, head_dim], dtype=q.dtype)

    # dKV and dSink are cross-query reductions, so they accumulate in fp32.
    dkv_accum = be.zeros([batch, seqlen_k, head_dim], dtype=be.float32)
    dsink_accum = be.zeros([num_heads], dtype=be.float32) if has_sink else None

    cfg = describe(
        batch=batch,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        num_heads=num_heads,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        topk=topk,
        has_lengths=lengths is not None,
        has_sink=has_sink,
        is_causal=bool(causal),
    )

    stream = cuda.CUstream(be.cuda_stream())
    q_t = _cute_tensor(q)
    kv_t = _cute_tensor(kv)
    idx_t = _cute_tensor(indices, align=4)
    do_t = _cute_tensor(do)
    dq_t = _cute_tensor(dq)
    dkv_accum_t = _cute_tensor(dkv_accum, align=4)
    dkv_t = _cute_tensor(dkv)
    lse_t = _cute_tensor(lse, align=4)
    sink_t = _cute_tensor(learnable_sink, align=4) if has_sink else None
    dsink_accum_t = _cute_tensor(dsink_accum, align=4) if has_sink else None
    len_t = _cute_tensor(lengths, align=4) if lengths is not None else None

    key = (
        "bwd",
        cfg.key(),
        str(q.dtype),
        str(be.device_of(q)),
        has_sink,
    )
    compiled = _compile_cache.get(key)
    if compiled is None:
        kernel = FlashSparseMlaBwdSm100(
            head_dim=head_dim,
            num_heads=num_heads,
            head_dim_v=head_dim_v,
            topk=topk,
            is_causal=bool(causal),
            has_sink=has_sink,
            has_lengths=lengths is not None,
        )
        compiled = cute.compile(
            kernel,
            q_t,
            kv_t,
            idx_t,
            do_t,
            dq_t,
            dkv_accum_t,
            lse_t,
            sink_t,
            dsink_accum_t,
            len_t,
            float(softmax_scale),
            stream=stream,
        )
        _compile_cache[key] = compiled

    compiled(
        q_t,
        kv_t,
        idx_t,
        do_t,
        dq_t,
        dkv_accum_t,
        lse_t,
        sink_t,
        dsink_accum_t,
        len_t,
        float(softmax_scale),
        stream=stream,
    )

    pkey = ("dkv_post", str(q.dtype), str(be.device_of(q)), tuple(dkv.shape))
    post = _compile_cache.get(pkey)
    if post is None:
        post = cute.compile(
            SparseMlaDkvPostprocess(be.to_cute_dtype(q.dtype)),
            dkv_accum_t,
            dkv_t,
            stream=stream,
        )
        _compile_cache[pkey] = post
    post(dkv_accum_t, dkv_t, stream=stream)

    return dq, dkv, dsink_accum
