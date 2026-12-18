# Intel XPU Plugin for FBGEMM

## Overview

[FBGEMM] is an optimized library for GEMMs and low-precision training. The Intel® XPU plugin for [FBGEMM] enables hardware acceleration for specific [FBGEMM] operators on Intel GPUs using SYCL kernels. Currently, acceleration is primarily targeted for DLRM v3 workloads.

To use Intel® XPU plugin for [FBGEMM], load it in your Python script and ensure
tensors are on an XPU device:

```python
import torch
import fbgemm_xpu
```

## FBGEMM CPU version compatibility

Each `fbgemm-xpu` release is built and tested against exactly one FBGEMM (CPU)
release and one PyTorch release. Other combinations are not supported.

| `fbgemm-xpu` | `fbgemm-gpu-cpu` (FBGEMM) | PyTorch (XPU build) |
| ------------ | ------------------------- | ------------------- |
| 0.10.0       | `==1.10.0`                | `~=2.15.0`          |

These pins are declared in `pyproject.toml`, so installing `fbgemm-xpu`
pulls in the matching `fbgemm-gpu-cpu` automatically. Install PyTorch from the
XPU wheel index (`https://download.pytorch.org/whl/xpu`). When you upgrade
PyTorch or FBGEMM, upgrade `fbgemm-xpu` to the release that matches them.

## Supported operators

This plugin provides Intel® XPU (SYCL) implementations for the following
operators, registered under the `torch.ops.fbgemm` namespace.

* Implemented [FBGEMM sparse operators][fbgemm-sparse-ops]:

  - [`asynchronous_complete_cumsum`][op-asynchronous_complete_cumsum]
  - [`block_bucketize_sparse_features`][op-block_bucketize_sparse_features]
  - [`expand_into_jagged_permute`][op-expand_into_jagged_permute]
  - [`permute_1D_sparse_data`][op-permute_1D_sparse_data]
  - [`permute_2D_sparse_data`][op-permute_2D_sparse_data]

* Training lookup operators supported through direct calls (see the
  [FBGEMM TBE training documentation][fbgemm-tbe-training]):

  - `torch.ops.fbgemm.dense_embedding_codegen_lookup_function`: no-bag,
    unweighted lookup with dense autograd;
  - `torch.ops.fbgemm.split_embedding_codegen_lookup_rowwise_adagrad_function_pt2`:
    no-bag, unweighted lookup with rowwise-Adagrad in-place update.

  Both entry points are validated with:

  - one- and two-table layouts with one or two batches per table and a uniform
    embedding dimension;
  - FP32 and FP16 weight storage;
  - small and general forward kernels (`D=4` and `D=36`);
  - warp and CTA backward/update paths, including 32 repeated indices for one
    embedding row.

  These lookup paths are currently validated in eager mode only. FakeTensor
  tracing and `torch.compile` are not supported.

* Quantized inference lookup implementation:

  - `torch.ops.fbgemm.int_nbit_split_embedding_codegen_lookup_function`:
    eager, unweighted, no-bag INT4/INT8 with uniform dimensions and DEVICE
    storage. CPU-prepared rows use the FBGEMM packed INT4/INT8 layout.
  - Supports positive dimensions divisible by four, int32/int64 indices and
    offsets, FP32/FP16/BF16 output shaped `[indices.numel(), D]`, and
    power-of-two row alignment from 1 through 128 (default 16).
  - Does not support pruning/index remapping, mixed dimensions, `torch.compile`,
    or FakeTensor execution.

The following operators are also implemented. Some are documented on FBGEMM's
jagged tensor operators page; the rest are internal variants, helpers, and
utility operators. You can find their exact signatures in
`src/fbgemm_xpu/ops_registry.cpp` source file of Intel XPU Plugin for FBGEMM:

- `asynchronous_exclusive_cumsum`
- `asynchronous_inclusive_cumsum`
- `block_bucketize_sparse_features_inference`
- `bounds_check_indices`
- `dense_to_jagged`
- `dense_to_jagged_forward`
- `get_infos_metadata`
- `invert_permute`
- `jagged_2d_to_dense`
- `jagged_dense_elementwise_add_jagged_output`
- `jagged_index_select_2d_forward`
- `jagged_to_padded_dense`
- `jagged_to_padded_dense_backward`
- `jagged_to_padded_dense_forward`
- `permute_2D_sparse_preallocated_out`
- `populate_bucketized_permute`
- `reorder_batched_ad_indices`
- `reorder_batched_ad_lengths`
- `all_to_one_device`
- `jagged_dense_elementwise_add`
- `jagged_dense_elementwise_mul`
- `jagged_dense_elementwise_mul_forward`
- `jagged_dense_elementwise_mul_backward`

## Supported hardware

Currently, this package is tested on Intel® Data Center GPU Max Series
(Ponte Vecchio, PVC) GPUs and in CI on BMG hardware.

## Installation

Pre-built release wheels are available at [PyPI](https://pypi.org/project/fbgemm-xpu). Installation requires PyTorch with enabled XPU support which can be fetched from https://download.pytorch.org/whl/xpu:

```
pip install fbgemm-xpu \
  --extra-index-url https://download.pytorch.org/whl/xpu
```

## Benchmarks

See `BENCHMARKS.md` for the benchmarks, how to run them and the committed baselines.

## Environment variables

* `FBGEMM_XPU_BLOCK_BUCKETIZE_KERNEL` selects the kernel used by
  `block_bucketize_sparse_features` and
  `block_bucketize_sparse_features_inference`. Both kernels return identical
  results.

  - `auto` (default, also when unset or empty): whichever of the two kernels
    a cost model fitted on an Arc Pro B60 predicts is faster, from the row
    count, the number of indices and the longest row. The chunked kernel
    processes chunks of a row in parallel; the serial kernel processes each
    row with one work-item. The longest row is read back from the device
    (one synchronisation) only when the row count and the total alone do not
    decide.
  - `serial`: always the serial kernel.
  - `chunked`: always the chunked kernel.

  With `auto` and `chunked`, inputs whose chunk counts would need more than
  128 MiB take the serial kernel. Any other value raises an error.

* `FBGEMM_XPU_WG_<SITE>` sets the work-group size of one kernel launch, for
  measuring how performance depends on it. Results do not change. Each
  variable is read once per process; when it is unset or empty, the launch
  uses its built-in size. The value is `N` for the sites with one dimension
  and `N0xN1` for those with two, in the launch's `nd_range` order. The total
  must not exceed the device's maximum work-group size, and a value that is
  not valid for the site raises an error.

  | `<SITE>` | Operator, kernel | Default |
  | --- | --- | --- |
  | `INT_NBIT_LOOKUP` | `int_nbit_split_embedding_codegen_lookup_function`: rows × lanes (four columns each) | by embedding dimension, `256x1` to `8x32` |
  | `TBE_FWD_SMALL_ROWS` | TBE lookups, forward, D ≤ 32: bags per work-group (32 lanes each) | `16` |
  | `TBE_FWD_ROWS` | TBE lookups, forward, D > 32: bags per work-group (32 lanes each) | `16` |
  | `TBE_BWD_WARP_ROWS` | TBE lookups, nobag backward, warp-per-row kernel: rows per work-group (32 lanes each); an explicit value that does not fit in local memory raises an error instead of being reduced | `16` |
  | `BB_COUNT`, `BB_SCATTER` | `block_bucketize_sparse_features(_inference)`, serial kernel: count, scatter | `256` |
  | `BB_CHUNK`, `BB_CHUNK_LENGTHS` | the same, chunked kernel: count and scatter (a multiple of 32), lengths | `256` |
  | `BB_LENGTH_TO_FEATURE` | the same, variable batch sizes per feature | `256` |
  | `BB_POPULATE_PERMUTE` | `populate_bucketized_permute` | `256` |
  | `BOUNDS_CHECK_OFFSETS` | `bounds_check_indices`, offsets check | `256` |
  | `BOUNDS_CHECK_INDICES` | `bounds_check_indices`, indices check: bags × lanes | by mean bag length, `128x2` to `4x64` |
  | `REORDER_AD_LENGTHS` | `reorder_batched_ad_lengths`: rows × lanes | `32x32` up to 512 rows, else by ads per batch, `256x1` to `32x8` |
  | `REORDER_AD_INDICES` | `reorder_batched_ad_indices`: rows × lanes | by mean segment length, `256x1` to `1x256` |
  | `REORDER_AD_NARROW_BROADCAST`, `REORDER_AD_NARROW_BATCHED` | `reorder_batched_ad_indices`, broadcast with T ≤ 320 and B = 1 or 1 < B < 64 (a multiple of 32) | `512` |
  | `PERMUTE_1D_LENGTHS`, `PERMUTE_2D_LENGTHS` | `permute_1D_sparse_data`, `permute_2D_sparse_data`: lengths | `256` |
  | `PERMUTE_1D_DATA` | `permute_1D_sparse_data`: segments × work-items per segment | by mean segment length, `16x16` to `1x256` |
  | `PERMUTE_2D_DATA` | `permute_2D_sparse_data`, `permute_2D_sparse_preallocated_out`: segments × work-items per segment | by mean segment length, `16x16` to `1x256` |
  | `EXPAND_JAGGED_PERMUTE` | `expand_into_jagged_permute`: segments × work-items per segment | by mean segment length, `256x1` to `1x256` |
  | `JAGGED_INDEX_SELECT` | `jagged_index_select_2d_forward`: rows × lanes per row | `256/L`×`L` with `L` = columns rounded up to a power of two, at most 16 up to 128 columns and 32 above |
  | `JAGGED_ROWS` | jagged ↔ dense operators and `jagged_dense_elementwise_*`: rows per work-group (the lanes follow the embedding dimension) | `32` |
  | `JAGGED_OPT_SEARCH`, `JAGGED_OPT_GATHER` | the same, FP16 jagged-output fast path: row search, gather (rows × lanes) | `1024`, `16x16` |
  | `INVERT_PERMUTE` | `invert_permute` | `256` |

## Known limitations

The lookup operators do not currently support:

- pooled lookup (`PoolingMode.SUM` or `PoolingMode.MEAN`);
- weighted lookup;
- variable batch embeddings (VBE);
- global weight decay (GWD);
- cache-backed lookup.

FBGEMM 1.10 adds `ComputeDevice.XPU` to the high-level training frontend, but
`SplitTableBatchedEmbeddingBagsCodegen` still takes its device from
`torch.cuda.current_device()` unless `device=` is given.

`bounds_check_indices` implements version 1 only, with the `FATAL`, `WARNING`
and `IGNORE` modes. Version 2, `prefetch_pipeline=True` and the
`WARNING_ALLOW_TRAILING_INDICES` mode of FBGEMM 1.10 are not implemented on
XPU.

`all_to_one_device` copies between XPU devices of one process. The pooled
merge operators (`merge_pooled_embeddings`, `sum_reduce_to_one`) are not
implemented on XPU.

[FBGEMM]: https://github.com/pytorch/FBGEMM
[fbgemm-sparse-ops]: https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/sparse_ops.html
[fbgemm-tbe-training]: https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_training.html
[op-asynchronous_complete_cumsum]: https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/sparse_ops.html#torch.ops.fbgemm.asynchronous_complete_cumsum
[op-permute_1D_sparse_data]: https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/sparse_ops.html#torch.ops.fbgemm.permute_1D_sparse_data
[op-permute_2D_sparse_data]: https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/sparse_ops.html#torch.ops.fbgemm.permute_2D_sparse_data
[op-block_bucketize_sparse_features]: https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/sparse_ops.html#torch.ops.fbgemm.block_bucketize_sparse_features
[op-expand_into_jagged_permute]: https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/sparse_ops.html#torch.ops.fbgemm.expand_into_jagged_permute
