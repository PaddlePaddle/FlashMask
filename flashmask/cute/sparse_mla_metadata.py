# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 The FlashMask Authors. All rights reserved.

"""Token-index sparse MLA: the index contract.

One place defines what an ``indices`` tensor means, so the forward and the
backward cannot drift apart:

- shape ``[B, S, K]`` (dense) or ``[T, K]`` (packed). ``K`` is the slot
  capacity; only the valid prefix is consumed.
- ``int32`` ids into the KV pool **of the same batch element** when dense, and
  into the flat packed pool when ``cu_seqlens`` is given. The id space follows
  from the layout; there is no runtime switch.
- ``-1`` and ids outside ``[0, seqlen_k)`` are invalid slots. They must load as
  zeros and be masked to ``-inf`` in the softmax; a zero-filled row alone is a
  zero logit, not a masked one.
- duplicate ids are distinct softmax slots. Nothing here sorts, dedups or
  merges them.
- ``lengths`` (optional, ``[B, S]`` / ``[T]``) truncates the valid prefix. A
  slot at or past ``lengths`` is invalid regardless of its id.
- ``causal`` adds one predicate, ``id <= q_pos + (seqlen_k - seqlen_q)``,
  following the bottom-right alignment used by ``flashmask_attention``. It does
  not change the iteration structure.

This module only validates and describes. It does not generate ids and does not
touch device memory.
"""

from __future__ import annotations

from typing import Tuple

import cutlass

# The kernel walks one 64-slot tile at a time.
SPARSE_TILE_K = 64
# V is processed in equal splits so the output accumulator fits in shared
# memory on a first, scalar implementation.
SPARSE_V_SPLIT = 128
# Backward slices dQ/dKV by 64 columns. 64 divides both head dims in scope
# (512 -> 8 slices, 576 -> 9), so every CTA runs the same code with no tail.
SPARSE_BWD_DPART = 64
# Backward stages dO 256 V columns at a time while building dP.
SPARSE_BWD_VCHUNK = 256


class SparseMlaConfig:
    """Static facts that a compiled kernel specialises on.

    Everything here is derived from declarations (dtypes, head counts, head
    dims, flags, aligned K), never from runtime values such as a specific id.
    """

    __slots__ = (
        "batch",
        "seqlen_q",
        "seqlen_k",
        "num_heads",
        "head_dim",
        "head_dim_v",
        "topk",
        "has_lengths",
        "has_sink",
        "is_causal",
        "num_v_splits",
    )

    def __init__(
        self,
        *,
        batch: int,
        seqlen_q: int,
        seqlen_k: int,
        num_heads: int,
        head_dim: int,
        head_dim_v: int,
        topk: int,
        has_lengths: bool,
        has_sink: bool,
        is_causal: bool,
    ):
        self.batch = batch
        self.seqlen_q = seqlen_q
        self.seqlen_k = seqlen_k
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v
        self.topk = topk
        self.has_lengths = has_lengths
        self.has_sink = has_sink
        self.is_causal = is_causal
        self.num_v_splits = (head_dim_v + SPARSE_V_SPLIT - 1) // SPARSE_V_SPLIT

    def key(self) -> Tuple:
        """Compile-cache key. Shapes are static in this first version."""
        return (
            self.batch,
            self.seqlen_q,
            self.seqlen_k,
            self.num_heads,
            self.head_dim,
            self.head_dim_v,
            self.topk,
            self.has_lengths,
            self.has_sink,
            self.is_causal,
        )


def align_topk(topk: int) -> int:
    """Round the slot capacity up to the kernel's tile."""
    return (topk + SPARSE_TILE_K - 1) // SPARSE_TILE_K * SPARSE_TILE_K


def validate(
    *,
    q_shape,
    q_dtype,
    kv_shape,
    kv_dtype,
    idx_shape,
    idx_dtype,
    sink_shape,
    sink_dtype,
    lengths_shape,
    lengths_dtype,
    head_dim: int,
    head_dim_v: int,
    num_heads: int,
    supported_dtypes,
    int32_dtype,
    float32_dtype,
    max_heads: int = 64,
    supported_head_dims=(512, 576),
    supported_head_dim_v=512,
) -> None:
    """Check one declaration. Raises ``ValueError`` with the offending field.

    ``supported_dtypes`` is passed in because dtype objects belong to the
    framework, not to this module.
    """

    def need(cond, msg):
        if not cond:
            raise ValueError(msg)

    need(len(q_shape) == 4, f"q must be [B, S, H, D], got {q_shape}")
    need(len(kv_shape) == 3, f"kv must be [B, S_kv, D], got {kv_shape}")
    need(len(idx_shape) == 3, f"indices must be [B, S, K], got {idx_shape}")

    need(q_dtype in supported_dtypes, f"q/kv must be fp16 or bf16, got {q_dtype}")
    need(kv_dtype == q_dtype, f"kv dtype {kv_dtype} must equal q dtype {q_dtype}")
    need(
        idx_dtype is int32_dtype,
        f"indices must be int32, got {idx_dtype}",
    )

    need(
        num_heads == max_heads,
        f"this version serves exactly {max_heads} query heads, got {num_heads}",
    )
    need(
        head_dim in supported_head_dims,
        f"head_dim must be one of {supported_head_dims}, got {head_dim}",
    )
    need(
        head_dim_v == supported_head_dim_v,
        f"head_dim_v must be {supported_head_dim_v}, got {head_dim_v}",
    )
    need(q_shape[1] == idx_shape[1], f"q seqlen {q_shape[1]} != indices seqlen {idx_shape[1]}")
    need(q_shape[3] == kv_shape[2] == head_dim, "q and kv head_dim disagree")
    need(idx_shape[0] == q_shape[0], "indices batch must match q")

    if sink_shape is not None:
        need(
            sink_dtype is float32_dtype,
            f"learnable_sink must be fp32, got {sink_dtype}",
        )
        need(tuple(sink_shape) == (num_heads,), f"learnable_sink must be [{num_heads}], got {sink_shape}")

    if lengths_shape is not None:
        need(
            lengths_dtype is int32_dtype,
            f"lengths must be int32, got {lengths_dtype}",
        )
        need(
            tuple(lengths_shape) == (q_shape[0], q_shape[1]),
            f"lengths must be [B={q_shape[0]}, S={q_shape[1]}], got {lengths_shape}",
        )


def describe(
    *,
    batch: int,
    seqlen_q: int,
    seqlen_k: int,
    num_heads: int,
    head_dim: int,
    head_dim_v: int,
    topk: int,
    has_lengths: bool,
    has_sink: bool,
    is_causal: bool,
) -> SparseMlaConfig:
    return SparseMlaConfig(
        batch=batch,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        num_heads=num_heads,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        topk=topk,
        has_lengths=has_lengths,
        has_sink=has_sink,
        is_causal=is_causal,
    )


def slot_is_valid(
    idx: cutlass.Int32,
    slot: cutlass.Int32,
    valid_len: cutlass.Int32,
    seqlen_k: cutlass.Int32,
    q_pos: cutlass.Int32,
    seqlen_k_minus_q: cutlass.Int32,
    is_causal: cutlass.Constexpr,
):
    """The one validity predicate shared by loading and masking.

    A zero fill is not a mask: the loader uses this to decide whether to read at
    all, and softmax uses it to write ``-inf``.
    """
    ok = (slot < valid_len) & (idx >= 0) & (idx < seqlen_k)
    if cutlass.const_expr(is_causal):
        ok = ok & (idx <= q_pos + seqlen_k_minus_q)
    return ok
