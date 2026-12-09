# Benchmarks

This is the entry point for the `fbgemm-xpu` performance benchmarks: what is
benchmarked, how to run it, and where the committed results are.

## Overview

| Benchmark | Operators | Direction | Command |
| --- | --- | --- | --- |
| Jagged operators | `jagged_to_padded_dense`, `jagged_2d_to_dense`, `dense_to_jagged`, `jagged_dense_elementwise_add_jagged_output` | forward and backward | `python -m fbgemm_xpu.bench.jagged_sweep` |
| TBE training lookups | `dense_embedding_codegen_lookup_function`, `split_embedding_codegen_lookup_rowwise_adagrad_function_pt2` | forward and backward, no-bag, unweighted path | `python -m fbgemm_xpu.bench.tbe_training` |
| Sparse operators | `asynchronous_complete_cumsum`, `expand_into_jagged_permute`, `permute_1D_sparse_data`, `permute_2D_sparse_data`, `block_bucketize_sparse_features`, `reorder_batched_ad_lengths`, `reorder_batched_ad_indices`, `jagged_index_select_2d_forward` | forward only | `python -m fbgemm_xpu.bench.sparse_sweep` |

### Jagged operators

Benchmarked, forward and backward, with `jagged_sweep`. The upstream FBGEMM
jagged tensor benchmark is also patched for XPU.

### TBE training lookups

Benchmarked forward and backward on the no-bag, unweighted path with
`tbe_training`. It loads its workload shapes from the `TBEDataConfig` files in
`bench/tbe/configs` (`small`, `medium`, `large` and `skewed`), and calls the
operators directly, so it measures the operators rather than
`SplitTableBatchedEmbeddingBagsCodegen`.

### Sparse operators

Benchmarked, forward only, with `sparse_sweep`, at the workloads of the cases
of upstream FBGEMM's `sparse_ops_benchmark.py`.

## Running the benchmarks

Install the package with its test dependencies, then run a benchmark on an
idle machine, pinned to one device:

```bash
uv pip install -e "packages/fbgemm-xpu[test]" \
  --index https://download.pytorch.org/whl/xpu
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.jagged_sweep \
  --output jagged_tensor.csv
```

In a container with a CPU limit, also set `OMP_NUM_THREADS` to that limit.
Each benchmark checks its results against a CPU reference before timing, and
writes a CSV with the timings and a Markdown file with the run notes (command,
date, device, driver, versions and benchmark definition). Compare two runs
only if those match.

The exact commands, options and requirements of each benchmark are in the
baselines README.

## Committed baselines

Baselines were recorded on an Intel® Arc™ Pro B60 Graphics (BMG) GPU. They are
in `bench/baselines/bmg-b60`.

| Benchmark | Timings | Run notes |
| --- | --- | --- |
| Jagged operators | [jagged_tensor.csv](bench/baselines/bmg-b60/jagged_tensor.csv) | [jagged_tensor.md](bench/baselines/bmg-b60/jagged_tensor.md) |
| TBE training lookups | [tbe_training.csv](bench/baselines/bmg-b60/tbe_training.csv) | [tbe_training.md](bench/baselines/bmg-b60/tbe_training.md) |
| Sparse operators | [sparse_ops.csv](bench/baselines/bmg-b60/sparse_ops.csv) | [sparse_ops.md](bench/baselines/bmg-b60/sparse_ops.md) |

## Further reading

- [Baselines README](bench/baselines/README.md): how to reproduce each
  baseline, what each benchmark measures, how to read the numbers, and which
  cases are not benchmarked on XPU.
- [CONTRIBUTING.md](../../CONTRIBUTING.md): contribution guidelines.
