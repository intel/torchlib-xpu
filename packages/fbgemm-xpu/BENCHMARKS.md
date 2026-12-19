# Benchmarks

This is the entry point for the `fbgemm-xpu` performance benchmarks: what is
benchmarked, how to run it, and where the committed results are.

## Overview

| Benchmark | Operators | Direction | Command |
| --- | --- | --- | --- |
| Jagged operators | `jagged_to_padded_dense`, `jagged_2d_to_dense`, `dense_to_jagged`, `jagged_dense_elementwise_add_jagged_output` | forward and backward | `python -m fbgemm_xpu.bench.jagged_sweep` |
| TBE training lookups | `dense_embedding_codegen_lookup_function`, `split_embedding_codegen_lookup_rowwise_adagrad_function_pt2` | forward and backward, no-bag, unweighted path | `python -m fbgemm_xpu.bench.tbe_training` |
| Sparse operators | `asynchronous_complete_cumsum`, `expand_into_jagged_permute`, `permute_1D_sparse_data`, `permute_2D_sparse_data`, `block_bucketize_sparse_features`, `reorder_batched_ad_lengths`, `reorder_batched_ad_indices`, `jagged_index_select_2d_forward` | forward only | `python -m fbgemm_xpu.bench.sparse_sweep` |
| TBE inference lookups | `int_nbit_split_embedding_codegen_lookup_function` (INT4, INT8) | forward only, no-bag | `python -m fbgemm_xpu.bench.tbe_inference` |

### Jagged operators

Benchmarked, forward and backward, with `jagged_sweep`. The upstream FBGEMM
jagged tensor benchmark is also patched for XPU, see
[Upstream jagged benchmark](#upstream-jagged-benchmark).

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

Install the package with its test dependencies, then run a benchmark from the
root of the repository on an idle machine, pinned to one device:

```bash
uv pip install -e "packages/fbgemm-xpu[test]" \
  --index https://download.pytorch.org/whl/xpu
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.jagged_sweep \
  --output jagged_tensor.csv
```

`ZE_AFFINITY_MASK=0` pins the run to one device. In a container with a CPU
limit, also set `OMP_NUM_THREADS` to that limit. Each benchmark checks its
results against a CPU reference before timing, and writes a CSV with the
timings and a Markdown file with the run notes (command, date, device, driver,
versions and benchmark definition). Compare two runs only if those match.

All three benchmarks take these options:

| Option | Default | Effect |
| --- | --- | --- |
| `--output` | `jagged_sweep.csv`, `tbe_training.csv` or `sparse_sweep.csv` | CSV to write. The run notes are written beside it, with the `.md` suffix. |
| `--iters` | `100` | Timed iterations per case. |
| `--seed` | `0` | Seed of the generated inputs. |
| `--smoke` | off | Quick check that every case runs, see [Smoke runs](#smoke-runs). |

Options that take several values take them comma-separated, as in
`--dtypes float32,float16`.

### Jagged sweep

```bash
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.jagged_sweep \
  --output jagged_tensor.csv
```

Narrow the sweep with:

| Option | Default |
| --- | --- |
| `--batch-sizes` | `32,128,512,2048` |
| `--max-lens` | `16,64,200,256,512,1024` |
| `--embedding-dim` | `128` |
| `--dtypes` | `float32,bfloat16,float16` |
| `--families` | `jagged_to_padded_dense,jagged_2d_to_dense,dense_to_jagged,jagged_dense_elementwise_add_jagged_output` |

### TBE training benchmark

The workloads are `TBEDataConfig` JSON files, passed as arguments. The
committed ones are in `bench/tbe/configs`:

```bash
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.tbe_training \
  packages/fbgemm-xpu/bench/tbe/configs/{small,medium,large,skewed}.json \
  --output tbe_training.csv
```

Narrow the run by passing fewer configs, or with:

| Option | Default |
| --- | --- |
| `--dtypes` | `float32,float16` |
| `--families` | `dense,split` |

The `large` config needs 18.7 GiB of device memory and about 30 GiB of host
memory. On a device with less memory, pass only the configs that fit. A full
run takes about 7 minutes on a B60 with 4 CPUs.

### Sparse sweep

```bash
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.sparse_sweep \
  --output sparse_ops.csv
```

Narrow the sweep with `--families`, which defaults to all of:

- `asynchronous_complete_cumsum_2d`
- `expand_into_jagged_permute`
- `asynchronous_complete_cumsum`
- `permute_1d_sparse_data`
- `permute_2d_sparse_data`
- `block_bucketize_sparse_features`
- `reorder_batched_ad_lengths`
- `reorder_batched_ad_indices`
- `reorder_batched_ad_indices_skew`
- `jagged_index_select_2d`

The largest case, `reorder_batched_ad_indices` with int64 values, takes about
13.4 GB of device memory and about as much host memory.

### Smoke runs

The `--smoke` flag selects tiny shapes and few iterations, to check quickly
that every case runs and matches the CPU reference. Its timings are not
meaningful. CI runs these on every pull request:

```bash
python -m fbgemm_xpu.bench.jagged_sweep --smoke \
  --output jagged_sweep_smoke.csv
python -m fbgemm_xpu.bench.tbe_training --smoke \
  packages/fbgemm-xpu/bench/tbe/configs/{small,medium,large,skewed}.json \
  --output tbe_training_smoke.csv
python -m fbgemm_xpu.bench.sparse_sweep --smoke \
  --output sparse_sweep_smoke.csv
python -m fbgemm_xpu.bench.tbe_inference --smoke \
  --output tbe_inference_smoke.csv
```

### Upstream jagged benchmark

The upstream FBGEMM jagged tensor benchmark script is patched to time on XPU.
Apply both FBGEMM patches to the pinned FBGEMM release, with
`TORCHLIB_XPU_PATH` set to the root of this repository. If you already
prepared the FBGEMM checkout for
[testing](../../CONTRIBUTING.md#how-to-test-intel-plugin-for-fbgemm), apply
only the second patch:

```bash
export FBGEMM_XPU_PATH=$TORCHLIB_XPU_PATH/packages/fbgemm-xpu/
git clone --branch v1.10.0 https://github.com/pytorch/FBGEMM.git && cd FBGEMM
git am $FBGEMM_XPU_PATH/patches/0001-Add-XPU-support-to-fbgemm-tests.patch
git am $FBGEMM_XPU_PATH/patches/0002-Add-XPU-support-to-fbgemm-jagged-benchmark.patch
```

The [benchmark patch](patches/0002-Add-XPU-support-to-fbgemm-jagged-benchmark.patch)
changes only `fbgemm_gpu/bench/`, and CI enforces this. The patch only edits
existing upstream code. New functions and classes go in the
[`fbgemm_xpu.bench`](src/fbgemm_xpu/bench/) package, which the patched script
imports: the timing helper (`bench_utils`) and the XPU skips (`skips`).

The patch enables the upstream `device` benchmark on XPU. It only runs the
sub-benchmarks whose operators have XPU implementations, and logs a reason for
each one it skips:

```bash
ZE_AFFINITY_MASK=0 python fbgemm_gpu/bench/jagged_tensor_benchmark.py device \
  --batch-size 8 --max-len 16
```

The other upstream benchmark cases don't use any XPU-implemented operator, so
they are skipped on XPU. Run
`python fbgemm_gpu/bench/jagged_tensor_benchmark.py --help` to list all cases
and their options. The skipped cases and sub-benchmarks are listed, with their
reasons, in the [baselines README](bench/baselines/README.md#not-benchmarked-on-xpu).

## Committed baselines

Baselines were recorded on an Intel® Arc™ Pro B60 Graphics (BMG) GPU. They are
in `bench/baselines/bmg-b60`.

| Benchmark | Timings | Run notes |
| --- | --- | --- |
| Jagged operators | [jagged_tensor.csv](bench/baselines/bmg-b60/jagged_tensor.csv) | [jagged_tensor.md](bench/baselines/bmg-b60/jagged_tensor.md) |
| TBE training lookups | [tbe_training.csv](bench/baselines/bmg-b60/tbe_training.csv) | [tbe_training.md](bench/baselines/bmg-b60/tbe_training.md) |
| Sparse operators | [sparse_ops.csv](bench/baselines/bmg-b60/sparse_ops.csv) | [sparse_ops.md](bench/baselines/bmg-b60/sparse_ops.md) |
| TBE inference lookups | [tbe_inference.csv](bench/baselines/bmg-b60/tbe_inference.csv) | [tbe_inference.md](bench/baselines/bmg-b60/tbe_inference.md) |

## Further reading

- [Baselines README](bench/baselines/README.md): how to reproduce each
  baseline, what each benchmark measures, how to read the numbers, and which
  cases are not benchmarked on XPU.
- [CONTRIBUTING.md](../../CONTRIBUTING.md): contribution guidelines.
