# Copyright (c) 2026 Intel Corporation. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""The sparse-sweep benchmark for the sparse operators registered on XPU.

It times the XPU sparse operators driven by the cases of upstream FBGEMM's
``fbgemm_gpu/bench/sparse_ops_benchmark.py`` (v1.10.0), at the shapes of
those cases' defaults, followed by rows at other shapes (a family's
``shapes``) and by the operators of the inference path that upstream does not
time: ``bounds_check_indices`` and ``block_bucketize_sparse_features_inference``.
Each case is checked against FBGEMM's CPU kernel for
the same operator before it is timed, so an incorrect result cannot be
recorded as a fast one. Run it with::

    python -m fbgemm_xpu.bench.sparse_sweep --output sparse_ops.csv

The CSV holds the timings only. The command, date, device, driver, versions
and workload definitions go to a Markdown file next to it, ``sparse_ops.md``
here, as for jagged-sweep. The upstream cases left out, and the XPU operators
with no case, are listed with their reasons in ``SKIPPED``.
"""

import csv
import functools
import logging
import math
import os
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import click
import torch

from fbgemm_xpu.bench.bench_utils import benchmark_torch_function
from fbgemm_xpu.bench.run_notes import notes_markdown, notes_path, run_metadata
from fbgemm_xpu.bench.tensors import assert_close_chunked, nbytes, to_device

_MODULE = "fbgemm_xpu.bench.sparse_sweep"

FIELDS = [
    "family",
    "direction",
    "dtype",
    "index_dtype",
    "batch_size",
    "num_segments",
    "max_len",
    "embedding_dim",
    "total_lengths",
    "time_us",
    "bytes",
    "gb_per_s",
]

# Upstream sparse_ops_benchmark.py cases not ported, and XPU sparse operators
# with no case, with the reason.
SKIPPED: dict[str, str] = {
    "batch_reuse_index_select_device": "index_select_dim0 has no XPU implementation",
    "group_index_select_2d_bench": "group_index_select_dim0 has no XPU implementation",
    "index_select_bench": "batch_index_select_dim0 has no XPU implementation",
    "reorder_batched_sequence_embeddings_bench": "reorder_batched_sequence_embeddings has no XPU implementation",
    "cat_reorder_batched_ad_indices_bench": "cat_reorder_batched_ad_indices has no XPU implementation",
    "pack_segments_bench": "pack_segments has no XPU implementation",
    "asynchronous_inclusive_cumsum": "no upstream case; not on a hot path of the DLRM v3 XPU workload",
    "asynchronous_exclusive_cumsum": "no upstream case in isolation; not on a hot path of the DLRM v3 XPU workload",
    "invert_permute": "no upstream case; not on a hot path of the DLRM v3 XPU workload",
    "populate_bucketized_permute": "no upstream case; not on a hot path of the DLRM v3 XPU workload",
    "get_infos_metadata": "no upstream case; not on a hot path of the DLRM v3 XPU workload",
    "permute_2D_sparse_preallocated_out": "no upstream case; permute_2D_sparse_data, which is timed, runs its kernel without preallocated outputs",
}


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _shuffled(n: int, dtype: torch.dtype) -> torch.Tensor:
    permute = list(range(n))
    random.shuffle(permute)
    return torch.tensor(permute, dtype=dtype)


def _tensors(value: Any) -> list[torch.Tensor]:
    """The tensors in an argument or output: a tensor, or a list or tuple of them."""
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _tensors(v)]
    return []


def _all_bytes(args: tuple, out: Any) -> int:
    # Every tensor read plus every tensor written, as the upstream permute and
    # expand_into_jagged_permute cases count them. Upstream's block_bucketize
    # case leaves out block_sizes and always counts block_bucketize_pos.
    return sum(nbytes(t) for t in _tensors(args) + _tensors(out))


def _to_xpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return to_device(value, torch.device("xpu"))
    if isinstance(value, list):
        return [_to_xpu(v) for v in value]
    return value


@dataclass
class SparseFamily:
    """An operator timed by sparse-sweep, with the workload of an upstream case.

    ``build`` maps a shape (``full`` or ``smoke``, updated with one of
    ``variants``) to the operator's CPU arguments and the shape columns of its
    CSV row. A variant is named by the suffix it adds to the family name; a
    dtype variant adds none, as the dtype has its own column.
    """

    op: Callable[..., Any]
    build: Callable[[dict[str, Any]], tuple[tuple, dict[str, Any]]]
    full: dict[str, Any]
    smoke: dict[str, Any]
    variants: list[tuple[str, dict[str, Any]]] = field(
        default_factory=lambda: [("", {})]
    )
    nbytes: Callable[[tuple, Any], int] = _all_bytes
    # Extra rows at other shapes, as (suffix, overrides of ``full``, overrides
    # of ``smoke``). Each is built on the first variant only, so the rows of
    # ``variants`` stay as they were when a shape is added.
    shapes: list[tuple[str, dict[str, Any], dict[str, Any]]] = field(
        default_factory=list
    )
    # The operator updates its inputs in place instead of returning outputs:
    # the inputs of both devices are compared after the call.
    inplace: bool = False

    def cases(self, smoke: bool) -> list[tuple[str, dict[str, Any]]]:
        """The rows of this family: a name suffix and the shape for each."""
        base = self.smoke if smoke else self.full
        first_suffix, first = self.variants[0]
        return [(suffix, {**base, **variant}) for suffix, variant in self.variants] + [
            (
                first_suffix + suffix,
                {**base, **first, **(smoke_shape if smoke else full_shape)},
            )
            for suffix, full_shape, smoke_shape in self.shapes
        ]


def _cumsum_2d(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    x = torch.randint(
        0, 100, (p["num_vecs"], p["num_entries_per_vec"]), dtype=p["index_dtype"]
    )
    return (x,), {
        "index_dtype": p["index_dtype"],
        "num_segments": p["num_vecs"],
        "batch_size": p["num_entries_per_vec"],
        "total_lengths": int(x.sum()),
    }


def _device_inputs(p: dict[str, Any]) -> dict[str, Any]:
    # Upstream's `device` case. Its lengths are int64, like its permutation.
    num_segments = p["num_tables"] * p["world_size"]
    lengths = torch.randint(p["min_len"], p["max_len"], (num_segments,))
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    permute = _shuffled(num_segments, torch.int64)
    permuted_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
        torch.index_select(lengths, 0, permute)
    )
    columns = {
        "index_dtype": torch.int64,
        "num_segments": num_segments,
        "max_len": p["max_len"],
        "total_lengths": int(offsets[-1]),
    }
    return {
        "lengths": lengths,
        "offsets": offsets,
        "permute": permute,
        "permuted_offsets": permuted_offsets,
        "columns": columns,
    }


def _expand_into_jagged_permute(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    i = _device_inputs(p)
    total = i["columns"]["total_lengths"]
    return (i["permute"], i["offsets"], i["permuted_offsets"], total), i["columns"]


def _device_cumsum(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    # Upstream computes these offsets on CPU; here they are timed on XPU.
    i = _device_inputs(p)
    return (i["lengths"],), i["columns"]


def _permute_sparse_data(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    # Upstream's permute_1d and permute_2d cases: lengths in
    # [max_len / 2, max_len) scaled by emb_dim, 1D int32 lengths over the
    # segments, or 2D int64 [T, B] lengths, permuted over T.
    shape = (
        (p["num_segments"], p["batch_size"])
        if "batch_size" in p
        else (p["num_segments"],)
    )
    lengths_dtype = torch.int64 if "batch_size" in p else torch.int32
    lengths = (
        torch.randint(p["max_len"] // 2, p["max_len"], shape, dtype=lengths_dtype)
        * p["emb_dim"]
    )
    total = int(lengths.sum())
    indices = torch.rand(total, dtype=p["dtype"])
    weights = torch.rand(total) if p["weighted"] else None
    permute = _shuffled(p["num_segments"], torch.int32)
    # permuted_lengths_sum lets the operator skip reading the permuted
    # lengths back to the host to size its output.
    permuted_lengths_sum = total if p.get("with_sum") else None
    return (permute, lengths, indices, weights, permuted_lengths_sum), {
        "dtype": p["dtype"],
        "index_dtype": lengths_dtype,
        "batch_size": p.get("batch_size", ""),
        "num_segments": p["num_segments"],
        "max_len": p["max_len"],
        "embedding_dim": p["emb_dim"],
        "total_lengths": total,
    }


def _block_bucketize(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    # Upstream's case, whose --batch-size is the number of features: one
    # block size, and one block_bucketize_pos for the uneven variant, each.
    dtype = p["index_dtype"]
    num_features, indices_num, row_size = (
        p["batch_size"],
        p["indices_num"],
        p["row_size"],
    )
    lengths_num = p["lengths_num"] // num_features * num_features
    avg_len = indices_num // lengths_num
    indices = torch.randint(0, row_size, (indices_num,), dtype=dtype)
    weights = torch.randint(0, row_size, (indices_num,), dtype=torch.float)
    # Upstream draws each length from a normal around avg_len, 1 at the
    # default shape, without clamping; its negative lengths make FBGEMM's CPU
    # kernel write out of bounds. They are clamped at 0 here.
    lengths = [0] * lengths_num
    total = 0
    for i in range(lengths_num):
        length = max(0, int(random.gauss(mu=avg_len, sigma=1.0)))
        lengths[i] = min(length, indices_num - total)
        total += lengths[i]
    if total < indices_num:
        lengths[-1] += indices_num - total
    bucket_size = math.ceil(row_size / p["bucket_num"])
    block_sizes = torch.tensor([bucket_size] * num_features, dtype=dtype)
    bucket_pos = torch.tensor(
        [j * bucket_size for j in range(p["bucket_num"] + 1)], dtype=dtype
    )
    pos = [bucket_pos] * num_features if p.get("uneven") else None
    args = (
        torch.tensor(lengths, dtype=dtype),
        indices,
        False,
        p["sequence"],
        block_sizes,
        p["bucket_num"],
        weights,
        None,
        -1,
        pos,
    )
    return args, {
        "dtype": torch.float32,
        "index_dtype": dtype,
        "num_segments": lengths_num,
        "total_lengths": indices_num,
    }


def _block_bucketize_inference(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    # The inference operator takes return_bucket_mapping after
    # block_bucketize_pos. It is set with `sequence`, the only mode that fills
    # the mapping, as TorchRec row-wise sharding calls it.
    args, columns = _block_bucketize(p)
    return (*args, p["sequence"]), columns


def _bounds_check(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    # The check TBE runs on every lookup: num_tables tables of batch_size bags
    # whose lengths are uniform in [0, 2 * mean_len]. A thousandth of the
    # indices, at least one, are out of range, half of them negative, so the
    # in-place fix and the warning count are compared as well; they happen on
    # the first call only, and every timed call sees valid indices.
    index_t, num_tables, batch_size = (
        p["index_dtype"],
        p["num_tables"],
        p["batch_size"],
    )
    lengths = torch.randint(0, 2 * p["mean_len"] + 1, (num_tables * batch_size,))
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths).to(index_t)
    total = int(lengths.sum())
    indices = torch.randint(0, p["rows"], (total,), dtype=index_t)
    bad = torch.randperm(total)[: max(1, total // 1000)]
    indices[bad] = torch.where(
        torch.arange(bad.numel()) % 2 == 0,
        torch.tensor(-1, dtype=index_t),
        torch.tensor(p["rows"], dtype=index_t),
    )
    rows_per_table = torch.full((num_tables,), p["rows"], dtype=torch.int64)
    warning = torch.zeros(1, dtype=torch.int64)
    # bounds_check_mode 1 is WARNING.
    args = (rows_per_table, indices, offsets, 1, warning)
    return args, {
        "index_dtype": index_t,
        "batch_size": batch_size,
        "num_segments": num_tables,
        "max_len": p["mean_len"],
        "total_lengths": total,
    }


def _bounds_check_op(
    rows_per_table: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    mode: int,
    warning: torch.Tensor,
) -> None:
    torch.ops.fbgemm.bounds_check_indices(
        rows_per_table,
        indices,
        offsets,
        mode,
        warning,
        None,
        None,
        -1,
        None,
        -1,
        -1,
        1,
        False,
    )


def _ad_lengths(p: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, int]:
    # Upstream's reorder cases with --broadcast-indices: one length per
    # request and table, broadcast to num_ads ads.
    batch_size, num_ads = p["batch_size"], p["num_ads"]
    cat_ad_lengths = torch.full(
        (batch_size * p["table_size"],), p["length"], dtype=torch.int32
    )
    batch_offsets = torch.tensor(
        [num_ads * b for b in range(batch_size + 1)], dtype=torch.int32
    )
    return cat_ad_lengths, batch_offsets, batch_size * num_ads


def _ad_columns(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "index_dtype": torch.int32,
        "batch_size": p["batch_size"],
        "num_segments": p["table_size"],
        "max_len": p["length"],
        "total_lengths": p["batch_size"] * p["table_size"] * p["num_ads"] * p["length"],
    }


def _reorder_lengths(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    cat_ad_lengths, batch_offsets, num_ads_in_batch = _ad_lengths(p)
    return (cat_ad_lengths, batch_offsets, num_ads_in_batch, True), _ad_columns(p)


def _reorder_indices_args(
    cat_ad_lengths: torch.Tensor,
    batch_offsets: torch.Tensor,
    num_ads_in_batch: int,
    broadcast: bool,
    dtype: torch.dtype,
    itype: torch.dtype,
) -> tuple:
    # Upstream draws the indices in [0, 100), as int32 cast to the data type.
    num_indices = int(cat_ad_lengths.sum())
    cat_ad_indices = torch.randint(0, 100, (num_indices,), dtype=torch.int32).to(dtype)
    reordered_lengths = torch.ops.fbgemm.reorder_batched_ad_lengths(
        cat_ad_lengths, batch_offsets, num_ads_in_batch, broadcast
    )
    num_after_broadcast = int(reordered_lengths.sum())
    return (
        torch.ops.fbgemm.asynchronous_complete_cumsum(cat_ad_lengths).to(itype),
        cat_ad_indices,
        torch.ops.fbgemm.asynchronous_complete_cumsum(reordered_lengths).to(itype),
        batch_offsets,
        num_ads_in_batch,
        broadcast,
        num_after_broadcast,
    )


def _reorder_indices(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    args = _reorder_indices_args(*_ad_lengths(p), True, p["dtype"], p["itype"])
    return args, {**_ad_columns(p), "dtype": p["dtype"], "index_dtype": p["itype"]}


def _reorder_indices_skew(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    # Upstream's skew case: hot_fraction of the indices in hot_tables tables,
    # not broadcast.
    table_size, hot_tables = p["table_size"], p["hot_tables"]
    hot_len = int(p["total_indices"] * p["hot_fraction"]) // hot_tables
    cold_len = max(
        1,
        int(p["total_indices"] * (1.0 - p["hot_fraction"]))
        // (table_size - hot_tables),
    )
    per_table = [hot_len] * hot_tables + [cold_len] * (table_size - hot_tables)
    batch_size, num_ads = p["batch_size"], p["num_ads"]
    cat_ad_lengths = torch.tensor(
        [le for _ in range(batch_size) for le in per_table for _ in range(num_ads)],
        dtype=torch.int32,
    )
    batch_offsets = torch.tensor(
        [num_ads * b for b in range(batch_size + 1)], dtype=torch.int32
    )
    args = _reorder_indices_args(
        cat_ad_lengths,
        batch_offsets,
        batch_size * num_ads,
        False,
        p["dtype"],
        p["itype"],
    )
    return args, {
        "dtype": p["dtype"],
        "index_dtype": p["itype"],
        "batch_size": batch_size,
        "num_segments": table_size,
        "max_len": hot_len,
        "total_lengths": args[-1],
    }


def _jagged_index_select_2d(p: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    # Upstream's case drives the jagged_index_select autograd function. Its
    # forward runs on XPU, but each call also computes the offsets (an
    # index_select and two cumsums) and reads the output size back to the
    # host. To time the kernel alone, its forward operator is called here
    # with the offsets that function computes (JaggedIndexSelect2dOp):
    # Tensor.cumsum of the input lengths and of the selected lengths, which
    # is int64 whatever the index dtype. Its backward needs
    # jagged_index_add_2d_forward, which has no XPU implementation, so there
    # is no backward row.
    index_t, rows, batch_size = (
        p["index_dtype"],
        p["num_jagged_tensor_rows"],
        p["batch_size"],
    )
    lengths = torch.randint(0, p["max_seq_length"], (rows,), dtype=index_t)
    indices, _ = torch.sort(torch.randint(0, rows, (batch_size,), dtype=index_t))
    indices[batch_size - p["num_zero_padding"] :] = 0
    values = torch.rand(int(lengths.sum()), p["num_cols"], dtype=p["dtype"])
    output_offsets = torch.index_select(lengths, 0, indices).cumsum(0)
    num_output_rows = int(output_offsets[-1])
    args = (
        values,
        indices,
        lengths.cumsum(0),
        output_offsets,
        num_output_rows,
    )
    return args, {
        "dtype": p["dtype"],
        "index_dtype": index_t,
        "batch_size": batch_size,
        "num_segments": rows,
        "max_len": p["max_seq_length"],
        "embedding_dim": p["num_cols"],
        "total_lengths": num_output_rows,
    }


def _jagged_index_select_bytes(args: tuple, out: torch.Tensor) -> int:
    # Reads the selected rows and writes them, so the output counts twice.
    _, indices, input_offsets, output_offsets, _ = args
    return (
        nbytes(indices)
        + nbytes(input_offsets)
        + nbytes(output_offsets)
        + 2 * nbytes(out)
    )


Axis = list[tuple[str, dict[str, Any]]]


def _product(*axes: Axis) -> Axis:
    """A variant per combination of one option of each axis; suffixes concatenate."""
    variants: Axis = [("", {})]
    for axis in axes:
        variants = [
            (name + suffix, {**params, **extra})
            for name, params in variants
            for suffix, extra in axis
        ]
    return variants


def _dtypes(key: str, *dtypes: torch.dtype) -> Axis:
    # The dtype has its own CSV column, so it adds no suffix.
    return [("", {key: dtype}) for dtype in dtypes]


def _flag(key: str, suffix: str) -> Axis:
    return [("", {key: False}), (suffix, {key: True})]


_PERMUTE_VARIANTS = _product(
    _dtypes("dtype", torch.float32), _flag("weighted", "_weighted")
)
_DEVICE_FULL = {"world_size": 128, "num_tables": 10, "min_len": 10000, "max_len": 20000}
_DEVICE_SMOKE = {"world_size": 4, "num_tables": 2, "min_len": 10, "max_len": 20}
# Fewer, longer segments and more, shorter ones than the default's 1280
# segments of 10k to 20k.
_DEVICE_SHAPES = [
    ("_seg20", {"world_size": 2}, {"world_size": 2}),
    (
        "_seg10240",
        {"world_size": 1024, "min_len": 100, "max_len": 200},
        {"world_size": 8},
    ),
    (
        "_seg81920",
        {"world_size": 8192, "min_len": 10, "max_len": 20},
        {"world_size": 16},
    ),
]
# Batch-1 inference (a few long rows), and the row counts either side of the
# serial/chunked selection rule of block_bucketize: at most 8192 rows, and a
# mean row length of at least 128, takes the chunked kernels. Rows are
# normally distributed around the mean length, so the first is a few long rows
# and the others near-uniform ones. batch_size is the number of features.
_BUCKETIZE_SHAPES = [
    (
        "_batch1",
        {"batch_size": 14, "lengths_num": 14, "indices_num": 234500, "bucket_num": 8},
        {"batch_size": 2, "lengths_num": 2, "indices_num": 64},
    ),
    (
        "_rows8k_len256",
        {"batch_size": 2048, "lengths_num": 8192, "indices_num": 8192 * 256},
        {"batch_size": 4, "lengths_num": 8, "indices_num": 8 * 40},
    ),
    (
        "_rows53k_len128",
        {"batch_size": 2048, "lengths_num": 53248, "indices_num": 53248 * 128},
        {"batch_size": 4, "lengths_num": 12, "indices_num": 12 * 40},
    ),
]
_BUCKETIZE_FULL = {
    "row_size": 2560000,
    "batch_size": 2048,
    "indices_num": 300000,
    "lengths_num": 300000,
    "bucket_num": 16,
}
_BUCKETIZE_SMOKE = {
    "row_size": 1000,
    "batch_size": 4,
    "indices_num": 64,
    "lengths_num": 32,
    "bucket_num": 4,
}
_AD_FULL = {"batch_size": 8192, "table_size": 20, "length": 50, "num_ads": 100}
_AD_SMOKE = {"batch_size": 4, "table_size": 3, "length": 5, "num_ads": 2}
# Ads inference: one request ranking many ads, many requests of few ads, and
# long per-ad rows.
_AD_SHAPES = [
    ("_b1_ads512", {"batch_size": 1, "num_ads": 512}, {"batch_size": 1}),
    ("_b64_ads16", {"batch_size": 64, "num_ads": 16}, {"batch_size": 5}),
    (
        "_b64_len500",
        {"batch_size": 64, "length": 500},
        {"batch_size": 5, "length": 9},
    ),
]

# Full shapes are the defaults of the upstream case at v1.10.0, except
# permute_2d_sparse_data's batch_size, 32 instead of 128: upstream's default
# needs about 32 GB of device memory with weights, more than a B60 has.
SPARSE_FAMILIES: dict[str, SparseFamily] = {
    "asynchronous_complete_cumsum_2d": SparseFamily(
        op=torch.ops.fbgemm.asynchronous_complete_cumsum,
        build=_cumsum_2d,
        full={"num_vecs": 2048, "num_entries_per_vec": 1024},
        smoke={"num_vecs": 4, "num_entries_per_vec": 16},
        variants=_dtypes("index_dtype", torch.int32, torch.int64),
    ),
    # The two operators of upstream's `device` case.
    "expand_into_jagged_permute": SparseFamily(
        op=torch.ops.fbgemm.expand_into_jagged_permute,
        build=_expand_into_jagged_permute,
        full=_DEVICE_FULL,
        smoke=_DEVICE_SMOKE,
        shapes=_DEVICE_SHAPES,
    ),
    "asynchronous_complete_cumsum": SparseFamily(
        op=torch.ops.fbgemm.asynchronous_complete_cumsum,
        build=_device_cumsum,
        full=_DEVICE_FULL,
        smoke=_DEVICE_SMOKE,
    ),
    "permute_1d_sparse_data": SparseFamily(
        op=torch.ops.fbgemm.permute_1D_sparse_data,
        build=_permute_sparse_data,
        full={"num_segments": 100, "max_len": 10000, "emb_dim": 256},
        smoke={"num_segments": 4, "max_len": 8, "emb_dim": 2},
        variants=_PERMUTE_VARIANTS,
        shapes=[
            ("_with_sum", {"with_sum": True}, {"with_sum": True}),
            ("_seg10", {"num_segments": 10}, {"num_segments": 2}),
            (
                "_seg1000",
                {"num_segments": 1000, "max_len": 1000},
                {"num_segments": 8},
            ),
            (
                "_short",
                {"num_segments": 4096, "max_len": 16, "emb_dim": 16},
                {"num_segments": 16},
            ),
        ],
    ),
    "permute_2d_sparse_data": SparseFamily(
        op=torch.ops.fbgemm.permute_2D_sparse_data,
        build=_permute_sparse_data,
        full={"num_segments": 40, "batch_size": 32, "max_len": 2000, "emb_dim": 256},
        smoke={"num_segments": 4, "batch_size": 3, "max_len": 8, "emb_dim": 2},
        variants=_PERMUTE_VARIANTS,
        shapes=[
            ("_with_sum", {"with_sum": True}, {"with_sum": True}),
            ("_t8_b256", {"num_segments": 8, "batch_size": 256}, {"batch_size": 5}),
            ("_t200_b8", {"num_segments": 200, "batch_size": 8}, {"num_segments": 9}),
            (
                "_short",
                {"num_segments": 40, "batch_size": 1024, "max_len": 8, "emb_dim": 16},
                {"batch_size": 7},
            ),
        ],
    ),
    "block_bucketize_sparse_features": SparseFamily(
        op=torch.ops.fbgemm.block_bucketize_sparse_features,
        build=_block_bucketize,
        full=_BUCKETIZE_FULL,
        smoke=_BUCKETIZE_SMOKE,
        variants=_product(
            _dtypes("index_dtype", torch.int32, torch.int64),
            _flag("sequence", "_sequence"),
            _flag("uneven", "_uneven"),
        ),
        shapes=_BUCKETIZE_SHAPES,
    ),
    # The inference operator, which TorchRec row-wise sharding calls with a
    # batch of 1. Not timed by upstream.
    "block_bucketize_sparse_features_inference": SparseFamily(
        op=torch.ops.fbgemm.block_bucketize_sparse_features_inference,
        build=_block_bucketize_inference,
        full=_BUCKETIZE_FULL,
        smoke=_BUCKETIZE_SMOKE,
        variants=_product(
            _dtypes("index_dtype", torch.int32, torch.int64),
            _flag("sequence", "_sequence"),
        ),
        shapes=_BUCKETIZE_SHAPES,
    ),
    "reorder_batched_ad_lengths": SparseFamily(
        op=torch.ops.fbgemm.reorder_batched_ad_lengths,
        build=_reorder_lengths,
        full=_AD_FULL,
        smoke=_AD_SMOKE,
        shapes=_AD_SHAPES,
    ),
    "reorder_batched_ad_indices": SparseFamily(
        op=torch.ops.fbgemm.reorder_batched_ad_indices,
        build=_reorder_indices,
        full=_AD_FULL,
        smoke=_AD_SMOKE,
        variants=_product(
            _dtypes("dtype", torch.float32, torch.int64),
            _dtypes("itype", torch.int32, torch.int64),
        ),
        shapes=_AD_SHAPES,
    ),
    "reorder_batched_ad_indices_skew": SparseFamily(
        op=torch.ops.fbgemm.reorder_batched_ad_indices,
        build=_reorder_indices_skew,
        full={
            "batch_size": 2,
            "table_size": 14,
            "num_ads": 1,
            "total_indices": 234500,
            "hot_tables": 2,
            "hot_fraction": 0.992,
        },
        smoke={
            "batch_size": 2,
            "table_size": 4,
            "num_ads": 2,
            "total_indices": 100,
            "hot_tables": 1,
            "hot_fraction": 0.9,
        },
        variants=_product(_dtypes("dtype", torch.int64), _dtypes("itype", torch.int32)),
    ),
    "jagged_index_select_2d": SparseFamily(
        op=torch.ops.fbgemm.jagged_index_select_2d_forward,
        build=_jagged_index_select_2d,
        full={
            "max_seq_length": 500,
            "batch_size": 4096,
            "num_cols": 256,
            "num_jagged_tensor_rows": 4096,
            "num_zero_padding": 1024,
        },
        smoke={
            "max_seq_length": 6,
            "batch_size": 8,
            "num_cols": 4,
            "num_jagged_tensor_rows": 5,
            "num_zero_padding": 2,
        },
        variants=_product(
            _dtypes("dtype", torch.float32, torch.float16),
            _dtypes("index_dtype", torch.int32, torch.int64),
        ),
        nbytes=_jagged_index_select_bytes,
        # Short rows of few columns, and long rows of many.
        shapes=[
            (
                "_short_rows",
                {"max_seq_length": 8, "batch_size": 65536, "num_cols": 128},
                {"max_seq_length": 3},
            ),
            (
                "_cols16",
                {"max_seq_length": 64, "batch_size": 16384, "num_cols": 16},
                {"num_cols": 2},
            ),
            (
                "_long_rows",
                {
                    "max_seq_length": 4000,
                    "batch_size": 256,
                    "num_cols": 256,
                    "num_jagged_tensor_rows": 512,
                    "num_zero_padding": 64,
                },
                {"max_seq_length": 12},
            ),
        ],
    ),
    # TBE runs this on every lookup; it is not timed by upstream.
    "bounds_check_indices": SparseFamily(
        op=_bounds_check_op,
        build=_bounds_check,
        full={"num_tables": 20, "batch_size": 2048, "mean_len": 20, "rows": 1000000},
        smoke={"num_tables": 3, "batch_size": 4, "mean_len": 5, "rows": 100},
        variants=_dtypes("index_dtype", torch.int32, torch.int64),
        shapes=[
            (
                "_b1_long",
                {"batch_size": 1, "mean_len": 4096},
                {"batch_size": 1, "mean_len": 40},
            ),
            (
                "_t8_b4096_l4",
                {"num_tables": 8, "batch_size": 4096, "mean_len": 4},
                {"num_tables": 2},
            ),
            (
                "_t100_b512_l64",
                {"num_tables": 100, "batch_size": 512, "mean_len": 64},
                {"num_tables": 4},
            ),
        ],
        inplace=True,
    ),
}


def check_against_cpu(
    name: str, family: SparseFamily, args: tuple, xpu_args: tuple
) -> Any:
    """Run the operator on both devices and require every output to match.

    Integer outputs must be equal; float outputs, which these operators only
    move, are compared at assert_close's default tolerances. Returns the XPU
    output.
    """
    out_cpu = family.op(*args)
    out_xpu = family.op(*xpu_args)
    outs_cpu, outs_xpu = _tensors(out_cpu), _tensors(out_xpu)
    if len(outs_cpu) != len(outs_xpu):
        raise AssertionError(
            f"{name}: {len(outs_xpu)} outputs on XPU, {len(outs_cpu)} on CPU"
        )
    for k, (o_xpu, o_cpu) in enumerate(zip(outs_xpu, outs_cpu)):
        assert_close_chunked(o_xpu.cpu(), o_cpu, f"{name} output {k}")
    if family.inplace:
        for k, (a_xpu, a_cpu) in enumerate(zip(_tensors(xpu_args), _tensors(args))):
            assert_close_chunked(a_xpu.cpu(), a_cpu, f"{name} input {k} after the call")
    return out_xpu


def _workloads(families: dict[str, SparseFamily], smoke: bool) -> str:
    return "; ".join(
        f"{name}: "
        + ", ".join(f"{k}={v}" for k, v in (f.smoke if smoke else f.full).items())
        for name, f in families.items()
    )


@click.command(name="sparse-sweep")
@click.option("--families", type=str, default=",".join(SPARSE_FAMILIES))
@click.option("--iters", type=int, default=100)
@click.option("--seed", type=int, default=0)
@click.option(
    "--smoke",
    is_flag=True,
    default=False,
    help="Tiny shapes and few iterations: exercises every case, timings are not meaningful.",
)
@click.option("--output", type=click.Path(dir_okay=False), default="sparse_sweep.csv")
def sparse_sweep(
    families: str, iters: int, seed: int, smoke: bool, output: str
) -> None:
    if not torch.xpu.is_available():
        raise click.UsageError("sparse-sweep requires an XPU device.")
    unknown = [f for f in families.split(",") if f not in SPARSE_FAMILIES]
    if unknown:
        raise click.UsageError(f"Unknown families: {', '.join(unknown)}")
    if smoke:
        iters = 5
    sweep_families = {f: SPARSE_FAMILIES[f] for f in families.split(",")}

    metadata = run_metadata(
        _MODULE,
        workloads=_workloads(sweep_families, smoke),
        smoke=smoke,
        cpu_check="FBGEMM's CPU kernel for the same operator; integer outputs "
        "equal, float outputs within assert_close's default tolerances",
        families=families,
        iters=iters,
        seed=seed,
    )
    rows = []
    for name, family in sweep_families.items():
        for suffix, params in family.cases(smoke):
            # Seeded per row, so a run of some families reproduces their rows.
            torch.manual_seed(seed)
            random.seed(seed)
            args, columns = family.build(params)
            xpu_args = tuple(_to_xpu(a) for a in args)
            out = check_against_cpu(name + suffix, family, args, xpu_args)
            del args
            num_bytes = family.nbytes(xpu_args, out)
            del out
            seconds, _ = benchmark_torch_function(
                functools.partial(family.op, *xpu_args),
                (),
                iters=iters,
                name=name + suffix,
            )
            row = {k: "" for k in FIELDS}
            row.update(
                {
                    k: _dtype_name(v) if isinstance(v, torch.dtype) else v
                    for k, v in columns.items()
                }
            )
            row.update(
                {
                    "family": name + suffix,
                    "direction": "fwd",
                    "time_us": f"{seconds * 1e6:.2f}",
                    "bytes": num_bytes,
                    "gb_per_s": f"{num_bytes / seconds / 1e9:.1f}",
                }
            )
            logging.info(", ".join(f"{k}={v}" for k, v in row.items()))
            rows.append(row)

    # Written only after every case passed its CPU check.
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    notes = notes_path(output)
    notes.write_text(
        notes_markdown(
            os.path.basename(output), "the XPU sparse operators", metadata, FIELDS
        )
    )
    logging.info(f"Wrote {len(rows)} rows to {output} and the run's notes to {notes}")


if __name__ == "__main__":
    # Like jagged-sweep: an import already installs a root handler, so
    # basicConfig would be a no-op.
    logging.getLogger().setLevel(logging.INFO)
    sparse_sweep(prog_name=f"python -m {_MODULE}")
