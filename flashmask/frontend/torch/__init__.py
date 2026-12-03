# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The FlashMask Authors. All rights reserved.

"""Torch-facing public API.

    from flashmask.frontend.torch import flashmask_attention

Deliberately narrower than the paddle signatures. The paddle entry points carry
``dropout`` / ``window_size`` / ``return_seed_offset`` / ``fixed_seed_offset`` /
``rng_name`` / ``training`` / ``name`` / ``block_mask``, which exist only to be
asserted at their defaults -- they were parameters of the
`paddle.nn.functional` op this package used to fall back to. That fallback is
gone, so they are not part of the torch surface. Varlen is not exposed either:
the kernels do not support it.

There is no fallback here either. An unsupported device or head-dim combination
raises from `_check_cutedsl_supported`, with the same text the paddle frontend
produces.
"""

from typing import Optional

import torch

# Bind the adapters here so get_backend / get_dist never import at call time.
from ...backend import _torch as _backend_adapter  # noqa: F401
from ...backend import get_backend
from ...distributed import _torch as _dist_adapter  # noqa: F401
from ...cute.ops._common import _check_cutedsl_supported, _dist_world_size
from .autograd import FlashMaskFunc, SparseMlaFunction

__all__ = [
    "flashmask_attention",
    "sparse_mla_attention",
    "sparse_mla_backward",
]


def _pad_indices(indices):
    """Append ``-1`` slots until the Top-K capacity hits the kernel's tile.

    ``-1`` is the invalid sentinel, so padding never changes the result; it
    only lets the kernel walk whole tiles. Both entry points pad identically,
    which is what lets a caller hand the backward its original tensor.
    """
    from ...cute.sparse_mla_metadata import SPARSE_TILE_K

    topk = indices.shape[-1]
    aligned = (topk + SPARSE_TILE_K - 1) // SPARSE_TILE_K * SPARSE_TILE_K
    if aligned == topk:
        return indices
    padded = torch.full(
        (*indices.shape[:-1], aligned),
        -1,
        dtype=torch.int32,
        device=indices.device,
    )
    padded[..., :topk] = indices
    return padded


def flashmask_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    startend_row_indices: Optional[torch.Tensor] = None,
    *,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    group=None,
):
    """FlashMask attention.

    Args:
        q, k, v: (batch, seqlen, num_heads, head_dim).
        startend_row_indices: int32 (batch, num_heads_k or 1, seqlen_k, n) mask
            description. ``n`` is 1 or 2 when ``causal``, 2 or 4 otherwise.
            ``None`` runs dense attention.
        causal: apply the causal mask on top of ``startend_row_indices``.
        softmax_scale: defaults to ``1 / sqrt(head_dim)``.
        learnable_sink: (num_heads,) additive sink logit per head.
        return_lse: also return the log-sum-exp, (batch, num_heads, seqlen_q).
        group: context-parallel group; world size > 1 enables the overlap path.
            k/v are then local shards, and the mask key axis spans all ranks'
            chunks (S_local * group_size) in group-rank order, unshifted.

    Returns:
        ``out``, or ``(out, lse)`` when ``return_lse``.

    A call with seqlen_q = 1 whose inputs do not require grad runs the SwapAB decode kernel
    on SM100 / SM103 when it supports the shapes (see ``_flash_attn_fwd``); the result is
    the same.
    """
    be = get_backend(q, k, v)
    _check_cutedsl_supported(q, k, v, be)

    if startend_row_indices is not None:
        assert startend_row_indices.dtype == torch.int32, (
            f"startend_row_indices.dtype must be torch.int32, but got {startend_row_indices.dtype}"
        )
        assert startend_row_indices.dim() == 4, (
            f"startend_row_indices rank must be 4, but got {list(startend_row_indices.shape)}"
        )
        assert startend_row_indices.shape[0] == k.shape[0], (
            "startend_row_indices.shape[0] must equal batch_size, but got "
            f"{startend_row_indices.shape[0]} and {k.shape[0]}"
        )
        # With a CP group the mask spans the full key length.
        group_size = _dist_world_size(be, group) if group is not None else 1
        seqlen_k = k.shape[1] * group_size
        assert startend_row_indices.shape[2] == seqlen_k, (
            "startend_row_indices.shape[2] must equal seqlen_k (S_local * group_size "
            f"with a CP group), but got {startend_row_indices.shape[2]} and {seqlen_k}"
        )
        assert startend_row_indices.shape[1] in (1, k.shape[2]), (
            "startend_row_indices head_num must equal 1 (broadcast) or head_num_k."
        )
        last = startend_row_indices.shape[-1]
        expected = (1, 2) if causal else (2, 4)
        assert last in expected, (
            f"invalid startend_row_indices last dimension {last}; with causal="
            f"{causal} it must be one of {expected}"
        )

    # apply() passes positionally: torch.autograd.Function does not take keywords.
    out, lse = FlashMaskFunc.apply(
        q, k, v, causal, softmax_scale, learnable_sink, startend_row_indices, group
    )
    return (out, lse) if return_lse else out


def sparse_mla_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    *,
    lengths: Optional[torch.Tensor] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    return_kv_lse: bool = False,
):
    """Token-index sparse MLA forward.

    Args:
        q: (batch, seqlen, 64, head_dim) fp16/bf16.
        kv: (batch, seqlen_kv, head_dim) of q's dtype. The same latent is K and
            V; V reads the first 512 channels.
        indices: (batch, seqlen, topk) int32, **batch-local** token ids. ``-1``
            is an invalid slot. ``topk`` may be any value; a non-multiple of 64
            is padded with ``-1`` here.
        lengths: optional (batch, seqlen) int32 valid prefix per row.
        learnable_sink: optional (64,) fp32. Enters the denominator only;
            ``lse`` includes it and ``lse_kv`` does not.
        causal: additionally hides ``id > q_pos + (seqlen_kv - seqlen)``.
        return_lse: also return ``lse`` (batch, 64, seqlen) fp32.
        return_kv_lse: also return ``lse_kv``, the KV-only log-sum-exp.

    Returns:
        ``out``, or ``(out, lse)``, or ``(out, lse, lse_kv)``.

    Differentiable through ``q``, ``kv`` and ``learnable_sink``. The backward
    runs one fused kernel (dQ written once, dKV scattered with fp32 atomics) and
    is not bit-deterministic: repeated calls may differ in the last bits of
    dKV/dSink.
    """
    from ...cute.ops.sparse_mla import sparse_mla_attention as _impl

    if indices.dtype != torch.int32:
        raise ValueError(f"indices must be torch.int32, got {indices.dtype}")
    if indices.dim() != 3:
        raise ValueError(f"indices must be (batch, seqlen, topk), got {tuple(indices.shape)}")

    indices = _pad_indices(indices)

    needs_grad = any(
        t is not None and t.requires_grad for t in (q, kv, learnable_sink)
    )
    if not needs_grad:
        return _impl(
            q,
            kv,
            indices,
            lengths=lengths,
            learnable_sink=learnable_sink,
            causal=causal,
            softmax_scale=softmax_scale,
            return_lse=return_lse,
            return_kv_lse=return_kv_lse,
        )

    out, lse, lse_kv = SparseMlaFunction.apply(
        q, kv, indices, lengths, learnable_sink, causal, softmax_scale
    )
    if return_lse and return_kv_lse:
        return out, lse, lse_kv
    if return_lse:
        return out, lse
    if return_kv_lse:
        return out, lse_kv
    return out


def sparse_mla_backward(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    do: torch.Tensor,
    lse: torch.Tensor,
    *,
    lengths: Optional[torch.Tensor] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
    dq=None,
    dkv=None,
):
    """Gradients of `sparse_mla_attention` with respect to its inputs.

    Bypasses autograd for callers that drive their own training loop; the
    autograd path calls the same kernel.

    q/kv/indices must be the values the forward saw, and `indices` is padded
    here exactly as the forward pads it, so the caller's original tensor is
    fine. do is dO, shaped like the forward output. lse is the forward's
    sink-inclusive log-sum-exp -- with a sink it is *not* `lse_kv`, because the
    sink shares the softmax denominator with the selected slots.

    Returns (dq, dkv, dsink); dsink is None when the forward had no sink.
    deterministic is refused: dKV and dSink accumulate with fp32 atomics, so
    repeated runs are not bit-identical.
    """
    from ...cute.ops.sparse_mla import sparse_mla_backward as _impl

    if indices.dtype != torch.int32:
        raise ValueError(f"indices must be torch.int32, got {indices.dtype}")
    if indices.dim() != 3:
        raise ValueError(f"indices must be (batch, seqlen, topk), got {tuple(indices.shape)}")

    return _impl(
        q,
        kv,
        _pad_indices(indices),
        do,
        lse,
        lengths=lengths,
        learnable_sink=learnable_sink,
        causal=causal,
        softmax_scale=softmax_scale,
        deterministic=deterministic,
        dq=dq,
        dkv=dkv,
    )
