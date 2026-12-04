# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The FlashMask Authors. All rights reserved.

"""Paddle-facing public API.

Signatures are unchanged from when these lived in `cute/interface.py`, including
the keyword arguments that exist only to be asserted at their defaults
(``dropout``, ``rng_name``, ``training`` and friends). They are kept for the
existing callers that pass them; the torch frontend starts from a clean
signature instead.

Kernel orchestration is shared with the torch frontend via `flashmask.cute.ops`.
"""

import paddle

# Bind the adapters here so get_backend / get_dist never import at call time.
from ...backend import _paddle as _backend_adapter  # noqa: F401
from ...backend import get_backend
from ...distributed import _paddle as _dist_adapter  # noqa: F401
from ...cute.ops._common import _check_cutedsl_supported, _dist_world_size
from .autograd import FlashMaskFunc, SparseMlaFunc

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
    pad = paddle.full_like(indices[..., :1], -1)
    pad = paddle.expand(pad, [*indices.shape[:-1], aligned - topk])
    return paddle.concat([indices, pad], axis=-1)


# TODO: align the parameters with paddle.nn.functional.flashmask_attention?
def flashmask_attention(
    query: paddle.Tensor,
    key: paddle.Tensor,
    value: paddle.Tensor,
    startend_row_indices: paddle.Tensor | None = None,
    *,
    dropout: float = 0.0,
    causal: bool = False,
    window_size: int | tuple | None = None,
    return_softmax_lse: bool = False,
    return_seed_offset: bool = False,
    fixed_seed_offset: paddle.Tensor | None = None,
    rng_name: str = "",
    training: bool = True,
    name: str | None = None,
    softmax_scale: float | None = None,
    block_mask: paddle.Tensor | None = None,
    learnable_sink: paddle.Tensor | None = None,
    group=None,
):
    """FlashMask attention.

    group: context-parallel group; world size > 1 enables the overlap path. key/value
    are then local shards, and the mask key axis spans all ranks' chunks
    (S_local * group_size) in group-rank order, unshifted.
    """
    be = get_backend(query, key, value)
    _check_cutedsl_supported(query, key, value, be)
    assert dropout == 0.0, (
        "flashmask v4 does not support dropout"
    )
    # TODO: support sliding-window mask generation when a window_size is given
    assert window_size is None, (
        "flashmask v4 does not support generate sliding window mask automatically"
    )
    assert not return_seed_offset, (
        "flashmask v4 does not support return seed_offset"
    )
    assert fixed_seed_offset is None, (
        "flashmask v4 does not support setting seed_offset"
    )
    assert rng_name == "", (
        "flashmask v4 does not support setting rng_name"
    )
    assert training, (
        "flashmask v4 does not support setting training to False"
    )
    assert name is None, (
        "flashmask v4 does not support setting training name"
    )
    assert block_mask is None, (
        "flashmask v4 does not support block mask"
    )

    if startend_row_indices is not None:
        assert startend_row_indices.dtype == paddle.int32, (
            f"startend_row_indices.dtype must be paddle.int32, but got {startend_row_indices.dtype}"
        )
        assert len(startend_row_indices.shape) == 4, (
            f"startend_row_indices rank must be 4,but got {startend_row_indices.shape}"
        )
        assert startend_row_indices.shape[0] == key.shape[0], (
            f"startend_row_indices.shape[0] must be equal to batch_size, but got {startend_row_indices.shape[0]} and {key.shape[0]}"
        )
        # With a CP group the mask spans the full key length.
        group_size = _dist_world_size(be, group) if group is not None else 1
        seqlen_k = key.shape[1] * group_size
        assert startend_row_indices.shape[2] == seqlen_k, (
            f"startend_row_indices.shape[2] must be equal to seqlen_k (S_local * group_size with a CP group), but got {startend_row_indices.shape[2]} and {seqlen_k}"
        )
        assert startend_row_indices.shape[1] in [
            1,
            key.shape[2],
        ], (
            "startend_row_indices head_num must be equal to 1(broadcast) or head_num_k."
        )

        # has_end is not required; it is kept only to make the code easier to reason about
        if causal:
            if startend_row_indices.shape[-1] == 1:
                has_end = False
            elif startend_row_indices.shape[-1] == 2:
                has_end = True
            else:
                raise ValueError(
                    f"Invalid shape of startend_row_indices, when causal is True, the last dimension should be either 1 or 2 but got {startend_row_indices.shape[-1]}"
                )
        else:
            if startend_row_indices.shape[-1] == 2:
                has_end = False
            elif startend_row_indices.shape[-1] == 4:
                has_end = True
            else:
                raise ValueError(
                    f"Invalid shape of startend_row_indices, when causal is False, the last dimension should be either 2 or 4 but got {startend_row_indices.shape[-1]}"
                )

    # when softmax_scale is None, it is set to 1.0 / math.sqrt(head_dim) inside _flash_attn_fwd
    out, lse = FlashMaskFunc.apply(
        query,
        key,
        value,
        causal=causal,
        softmax_scale=softmax_scale,
        learnable_sink=learnable_sink,
        startend_row_indices=startend_row_indices,
        group=group,
    )
    if return_softmax_lse:
        return [out, lse]
    else:
        return out


def sparse_mla_attention(
    query: paddle.Tensor,
    kv: paddle.Tensor,
    indices: paddle.Tensor,
    *,
    lengths: paddle.Tensor | None = None,
    learnable_sink: paddle.Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
    return_lse: bool = False,
    return_kv_lse: bool = False,
):
    """Token-index sparse MLA forward.

    query: (batch, seqlen, 64, head_dim) fp16/bf16.
    kv: (batch, seqlen_kv, head_dim) of query's dtype; the same latent is K and
        V, and V reads the first 512 channels.
    indices: (batch, seqlen, topk) int32, batch-local token ids. ``-1`` is an
        invalid slot. ``topk`` is padded with ``-1`` here when it is not a
        multiple of 64.
    lengths: optional (batch, seqlen) int32 valid prefix per row.
    learnable_sink: optional (64,) fp32; ``lse`` includes it, ``lse_kv`` does not.
    causal: additionally hides ``id > q_pos + (seqlen_kv - seqlen)``.
    return_lse / return_kv_lse: append the corresponding FP32 statistics.

    Differentiable through ``query``, ``kv`` and ``learnable_sink``. The
    backward runs one fused kernel (dQ written once, dKV scattered with fp32
    atomics) and is not bit-deterministic: repeated calls may differ in the
    last bits of dKV/dSink.
    """
    from ...cute.ops.sparse_mla import sparse_mla_attention as _impl

    if indices.dtype != paddle.int32:
        raise ValueError(f"indices must be paddle.int32, but got {indices.dtype}")
    if len(indices.shape) != 3:
        raise ValueError(
            f"indices must be (batch, seqlen, topk), but got {indices.shape}"
        )
    indices = _pad_indices(indices)

    needs_grad = (
        not query.stop_gradient
        or not kv.stop_gradient
        or (learnable_sink is not None and not learnable_sink.stop_gradient)
    )
    if not needs_grad:
        return _impl(
            query,
            kv,
            indices,
            lengths=lengths,
            learnable_sink=learnable_sink,
            causal=causal,
            softmax_scale=softmax_scale,
            return_lse=return_lse,
            return_kv_lse=return_kv_lse,
        )

    out, lse, lse_kv = SparseMlaFunc.apply(
        query, kv, indices, lengths, learnable_sink, causal, softmax_scale
    )
    if return_lse and return_kv_lse:
        return out, lse, lse_kv
    if return_lse:
        return out, lse
    if return_kv_lse:
        return out, lse_kv
    return out


def sparse_mla_backward(
    query: paddle.Tensor,
    kv: paddle.Tensor,
    indices: paddle.Tensor,
    do: paddle.Tensor,
    lse: paddle.Tensor,
    *,
    lengths: paddle.Tensor | None = None,
    learnable_sink: paddle.Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
    deterministic: bool = False,
    dq=None,
    dkv=None,
):
    """Gradients of `sparse_mla_attention` with respect to its inputs.

    Bypasses autograd for callers that drive their own training loop; the
    autograd path calls the same kernel.

    query/kv/indices must be the values the forward saw, and `indices` is padded
    here exactly as the forward pads it, so the caller's original tensor is
    fine. do is dO, shaped like the forward output. lse is the forward's
    sink-inclusive log-sum-exp -- with a sink it is *not* `lse_kv`, because the
    sink shares the softmax denominator with the selected slots.

    Returns (dq, dkv, dsink); dsink is None when the forward had no sink.
    deterministic is refused: dKV and dSink accumulate with fp32 atomics, so
    repeated runs are not bit-identical.
    """
    from ...cute.ops.sparse_mla import sparse_mla_backward as _impl

    if indices.dtype != paddle.int32:
        raise ValueError(f"indices must be paddle.int32, but got {indices.dtype}")
    if len(indices.shape) != 3:
        raise ValueError(
            f"indices must be (batch, seqlen, topk), but got {indices.shape}"
        )
    return _impl(
        query,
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
