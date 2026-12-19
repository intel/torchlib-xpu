# Benchmark baselines

Committed performance baselines for the fbgemm-xpu benchmarks:

- [Jagged operators](#jagged-operators), timed by `jagged-sweep`;
- [TBE training lookups](#tbe-training-lookups), timed by `tbe-training`;
- [Sparse operators](#sparse-operators), timed by `sparse-sweep`;
- [TBE inference lookups](#tbe-inference-lookups), timed by `tbe_inference`.

Each CSV is a plain table, so GitHub renders it. The command, date, device,
driver, versions and benchmark definition of the run that produced it are in
the Markdown file of the same name beside it, as the benchmark writes them.
Compare two runs only if those match.

## Jagged operators

Committed performance baselines for the XPU jagged operators, forward and
backward:

- `jagged_to_padded_dense`
- `jagged_2d_to_dense`
- `dense_to_jagged`
- `jagged_dense_elementwise_add_jagged_output`
- `jagged_dense_elementwise_add` and `jagged_dense_elementwise_mul` (dense
  output; added after the first recording)

| Hardware | Timings | Run notes |
| --- | --- | --- |
| Intel® Arc™ Pro B60 Graphics (BMG) | [bmg-b60/jagged_tensor.csv](bmg-b60/jagged_tensor.csv) | [bmg-b60/jagged_tensor.md](bmg-b60/jagged_tensor.md) |

### Reproduce

```
uv pip install -e "$TORCHLIB_XPU_PATH/packages/fbgemm-xpu[test]" \
  --index https://download.pytorch.org/whl/xpu
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.jagged_sweep \
  --output jagged_tensor.csv
```

Run on an idle machine. `ZE_AFFINITY_MASK=0` pins the run to one device. In a
container with a CPU limit, also set `OMP_NUM_THREADS` to that limit: PyTorch
otherwise starts a thread per host core, and the container is throttled.

The sweep writes two files: `jagged_tensor.csv` with the timings, and
`jagged_tensor.md` with the run's command, date, device, driver, versions and
sweep definition.

The BMG baseline was recorded on one B60 in a Kubernetes pod limited to 4
CPUs and 32 GiB of memory, with `OMP_NUM_THREADS=4`. Three more runs on the
same pod agreed with it within the noise given under Reading the numbers. An
earlier recording, taken with upstream's zero fill in place of the flush
described under Timing below, showed that on a B60 the two flushes time
alike.

### What the sweep measures

- **Shapes:** batch size B ∈ {32, 128, 512, 2048} × max sequence length
  max_len ∈ {16, 64, 200, 256, 512, 1024}. The embedding dimension D is fixed
  at 128, the DLRM v3 XPU `hstu_transducer_embedding_dim`.
- **Lengths:** each of the B lengths is drawn uniformly from [0, max_len]
  with seed 0, one draw per shape. The `total_lengths` column records the
  resulting number of jagged rows.
- **Dtypes:** float32, bfloat16 and float16.
- **Correctness first:** for each shape, the forward output and the input
  gradients are compared against the CPU implementation with
  `torch.testing.assert_close` before anything is timed. If any shape
  mismatches, the run fails and no CSV is written.
- **Timing:** the median of 100 iterations, timed with XPU events, after 2
  warm-ups. Before each iteration, outside the timed region, a buffer twice
  the size of the device's last-level cache, holding random data, is negated
  in place, and then a second buffer of the same size is read, so operands
  start in device memory rather than L2 and L2 holds clean lines. Without the
  read, the flush leaves L2 dirty and the timed call pays for the write-back;
  the docstring of `benchmark_torch_function` in
  [`bench_utils.py`](../../src/fbgemm_xpu/bench/bench_utils.py) explains the
  flush. Events time the GPU timeline, so the GPU must not wait for the host
  inside the timed window.
  GPU work lasting twice the host submission time is therefore queued ahead
  of each start event: a `torch.xpu._sleep` spin where the driver supports
  it, otherwise further passes of the flush. An iteration that may still have
  waited is repeated with more work, and a warning is logged if it persists.
  The forward times the operator call. The backward times
  `torch.autograd.grad` on a graph built once. All four backwards run XPU
  kernels:
  - `jagged_to_padded_dense` and `jagged_2d_to_dense` use
    `jagged_to_padded_dense_backward`;
  - `dense_to_jagged` and `jagged_dense_elementwise_add_jagged_output` use
    `jagged_to_padded_dense_forward`.

The notes beside each CSV record the command, date, device, driver, versions
and the sweep definition. Compare two runs only if the device, driver,
versions and sweep definition match.

#### Bandwidth

`gb_per_s` is effective bandwidth, the logical bytes read plus written by one
call divided by its time. A jagged tensor counts its values and offsets. A
dense tensor counts the full B × max_len × D, padding included.

| Family | Forward bytes | Backward bytes |
| --- | --- | --- |
| `jagged_to_padded_dense`, `jagged_2d_to_dense` | values + offsets + dense out | the same |
| `dense_to_jagged` | dense + values out + offsets | the same |
| `jagged_dense_elementwise_add_jagged_output` | offsets + 3 × values | values grad + offsets + dense grad |

The forward formulas follow the upstream `device` sub-benchmarks. Kernels that
read a dense input only touch its valid rows, which is about half of them with
these lengths. `dense_to_jagged` can therefore report more than a plain copy
achieves.

#### Reading the numbers

- Small shapes are latency-bound. Below a few MB of traffic the time floors,
  at about 4 to 6 µs on BMG, whatever the size, and their GB/s does not
  reflect bandwidth. Use them to catch kernel latency regressions.
- Shapes whose operands fit in the last-level cache (18 MB on B60) start from
  device memory, as the flush evicts them.
- Over four runs on one B60, rows under 60 µs varied by a median of 0.8%, a
  95th percentile of 5.6% and at most 8.6%, which is at most 0.6 µs; rows of
  60 µs or more varied by at most 0.7%. Treat changes smaller than that as
  noise.
- For reference, a large (2 GB) `copy_` streams at about 400 GB/s on a B60
  with this helper, against the 456 GB/s its memory is rated at.
- BMG compresses memory traffic: the same `copy_` of zeros reports about
  1.8 TB/s. The sweep's inputs are random, but the zero padding of dense
  outputs can compress, which is one reason some BMG rows exceed the rated
  bandwidth.

### Not benchmarked on XPU

The patched script runs only on XPU. The cases below log
`SKIPPED ... on xpu: <reason>` and return.

| Case | Reason |
| --- | --- |
| `batched_dense_vec_jagged_2d_mul` | `batched_dense_vec_jagged_2d_mul_forward` has no XPU implementation |
| `jagged_1d_to_truncated_values` | no XPU implementation; CPU-only case upstream |
| `masked_select_jagged_1d` | no XPU implementation; CPU-only case upstream |
| `keyed_jagged_index_select_dim1` | no XPU implementation, and its backward needs `jagged_index_add_2d_forward`, which has none |
| `jagged_slice_cpu` | CPU-only by design; `jagged_slice_forward` has no XPU implementation |
| `permute_pooled_embs_bench` | `permute_pooled_embs` and `permute_multi_embedding` have no XPU implementation |
| `jagged_acc_weights_and_counts_bench` | no XPU implementation |

The `device` case runs `jagged_2d_to_dense`, `dense_to_jagged` (2D) and
`jagged_dense_elementwise_add_jagged_output`, with their NestedTensor
references. It skips these sub-benchmarks:

- `dense_dense_add`: no XPU forward;
- `1d_to_dense`: not an XPU-registered operator, and the kernel it reaches is
  already timed by `jagged-sweep`;
- `dense_to_jagged_1d`: the D = 1 form of `dense_to_jagged`;
- the `jagged_dense_elementwise_mul` half of the elementwise sub-benchmark:
  no XPU implementation (the `jagged-sweep` mul family times the operator
  that has one).

Trace export (`--export-trace`) is not supported on XPU.

## TBE training lookups

Committed performance baselines for the XPU table batched embedding (TBE)
training lookups, forward and backward, on the no-bag, unweighted path:

- `dense`: `dense_embedding_codegen_lookup_function`. Its backward returns the
  gradient of the whole embedding table.
- `split`: `split_embedding_codegen_lookup_rowwise_adagrad_function_pt2`. Its
  backward also applies the rowwise Adagrad update to the weights and the
  momentum in place.

| Hardware | Timings | Run notes |
| --- | --- | --- |
| Intel® Arc™ Pro B60 Graphics (BMG) | [bmg-b60/tbe_training.csv](bmg-b60/tbe_training.csv) | [bmg-b60/tbe_training.md](bmg-b60/tbe_training.md) |

### Reproduce

From the root of the repository:

```
uv pip install -e "packages/fbgemm-xpu[test]" \
  --index https://download.pytorch.org/whl/xpu
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.tbe_training \
  packages/fbgemm-xpu/bench/tbe/configs/{small,medium,large,skewed}.json \
  --output tbe_training.csv
```

The advice for the jagged sweep applies: run on an idle machine, pin one
device with `ZE_AFFINITY_MASK=0`, and in a container with a CPU limit set
`OMP_NUM_THREADS` to that limit. Like the jagged sweep, the benchmark writes
`tbe_training.csv` with the timings and `tbe_training.md` with the run notes,
in the same format. The notes also record the workloads, a SHA-256 prefix of
each config file and the peak device memory. Select lookups with `--families`
(`dense`, `split`) and weight dtypes with `--dtypes` (`float32`, `float16`).

A run takes 7 to 9 minutes on a B60 with 4 CPUs, most of it in the CPU
checks and in starting the timing processes. The `large` config needs
18.7 GiB of device memory, for the FP32
dense backward, and about 30 GiB of host memory for the CPU check. On a
device with less memory, pass only the configs that fit, and say so in the
notes you commit.

The weights and momentum are copied to the device in 128 MiB slices. On the
B60 nodes used for the baseline (compute-runtime 26.31, host kernel
7.0.0-38), a single pageable copy of the 8.2 GB `large` table failed
intermittently, with `UR_RESULT_ERROR_DEVICE_LOST`, or with
`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` after which later allocations of the
table failed in the same process, also with a plain `tensor.to("xpu")` and
no benchmark code. Copies in 128 MiB and 1 GiB slices never failed.
[intel/torch-xpu-ops#5867](https://github.com/intel/torch-xpu-ops/issues/5867)
reports the same failure with the same driver, and a comment in
[intel/compute-runtime#948](https://github.com/intel/compute-runtime/issues/948)
traces it to copies of 512 MiB or more being mapped for the copy engine as
an external host pointer.

The BMG baseline was recorded on one B60 in a Kubernetes pod limited to 4
CPUs and 32 GiB of memory, with `OMP_NUM_THREADS=4`. Three more runs of
each config with the same timing code on the same pod, and four on a second
pod with the same hardware and limits, agreed with it within the noise given
under Reading the numbers below.

### What the benchmark measures

- **Workloads:** each config in [`../tbe/configs`](../tbe/configs) is a
  `TBEDataConfig`, loaded with `TBEDataConfig.from_json`. Indices and offsets
  come from upstream's `generate_requests`, seeded with `--seed`, and are
  moved to XPU. All four use D = 128, the DLRM v3 XPU
  `hstu_transducer_embedding_dim`, a fixed bag length L, and int64 indices
  and offsets. `small`, `medium` and `large` use upstream's default
  near-uniform Zipf distribution, q = 0.1 and s = 0.1, under which a row is
  read at most 4, 6 and 11 times. Real indices are skewed: at GR's default
  MovieLens batch of 128, the sex feature puts about 64 samples on each of
  its two rows. `skewed` therefore uses q = 1 and s = 1.05. Its most read row
  is read 10,339 times, 964 rows 32 to 1,024 times and 31 rows more often,
  so it reaches the paths of the XPU backward for repeated rows: a CTA per
  row from 32 lookups, and several work-groups with atomics above 1,024.

  | Config | `num_tables` (T) | `num_embeddings` (E) | `batch_size` (B) | `bag_size` (L) | `total_lengths` (lookups) | FP32 weights |
  | --- | --- | --- | --- | --- | --- | --- |
  | `small` | 4 | 100,000 | 512 | 20 | 40,960 | 205 MB |
  | `medium` | 8 | 1,000,000 | 2,048 | 20 | 327,680 | 4.1 GB |
  | `large` | 16 | 1,000,000 | 4,096 | 50 | 3,276,800 | 8.2 GB |
  | `skewed` | 4 | 1,000,000 | 2,048 | 50 | 409,600 | 2.0 GB |

  Every config sets `use_cpu` to true: otherwise `generate_requests` places
  its tensors on CUDA or MTIA. The benchmark rejects configs the XPU kernels
  cannot run: weighted, mixed dimensions or variable batch sizes (VBE). It
  also rejects per-table `Es`, `embedding_specs` and `feature_table_map`,
  which this harness does not lay out. Variable bag lengths are accepted,
  either drawn around L with `sigma_L` or set per table with `Ls`, as in
  DLRM-v3's mix of a jagged history and single-ID features: the kernels read
  the length of each bag from the offsets. `bag_size` is then the mean bag
  length.
- **Precisions:** FP32 and FP16 weights, FP32 output.
- **Optimiser and initialisation:** the optimiser is upstream
  `tbe_training_benchmark.py`'s default: rowwise Adagrad with a learning rate
  of 0.1 and eps of 0.1, and no stochastic rounding. Weights are drawn
  uniformly from [-0.0003, 0.0003] for every precision, the range upstream
  uses for INT8 weights. Upstream, by contrast, keeps each FP32 and FP16
  module's own initialisation: zeros for the split module and standard
  normal for the dense one. The output gradient is standard normal.
- **Correctness first:** for each config, precision and lookup, one forward
  and one backward on XPU are compared against CPU with
  `torch.testing.assert_close` before anything is timed. Both start from the
  same initial state. The split lookup is compared with FBGEMM's own CPU
  kernel for the operator, on the output and the updated weights and
  momentum. The dense lookup is compared with a plain torch gather and a
  float64 `index_add_`, on the output and the gradient of the whole table,
  because FBGEMM's CPU dense kernel sum-pools whatever the pooling mode. A
  gradient element sums the output gradients of every lookup of its row,
  and the rounding of a float32 sum of n terms grows like √n, so the
  gradient's absolute tolerance is the default 1e-5 times the square root
  of the most read row's lookups: 1.0e-3 for `skewed`, where the XPU
  gradient is 4.8e-5 from float64. A float32 reference was further from
  float64 than the XPU kernel, 1.2e-3, and failed it. A lookup left out of
  the gradient moves its row by about 1 and still fails the check. If any
  case mismatches, the run fails and no CSV is written.
- **Timing:** the median of 100 iterations, with the same XPU event timing,
  cache flush and GPU lead as the jagged sweep, described under
  [What the sweep measures](#what-the-sweep-measures). The forward times one
  operator call, which also builds the autograd graph, as in training. The
  backward times the backward of a graph built once, as upstream's
  `bwd_only` mode does. The dense lookup differentiates its weights with
  `torch.autograd.grad`, so the gradient is not accumulated into `.grad`. The
  split lookup runs `torch.autograd.backward`, whose in-place update moves
  the weights at every iteration, as in training.
- **One process per case:** each case is timed in a newly spawned process,
  after its CPU check in the benchmark's own process. The process rebuilds
  the batch and the initial state from `--seed`, and the benchmark fails if
  the batch differs from the one it checked. In one shared process, the
  forward time depends on the device allocations of the earlier cases: on a
  B60, the small FP32 dense forward took 92.6 µs in a fresh process,
  140.8 µs after the dense CPU check and 190.6 µs after an earlier dense
  timing. With a process per case, the rows do not depend on the case order,
  so a run with `--families`, `--dtypes` or fewer configs reproduces the
  same rows of the full run.

The operators are called directly through `torch.ops.fbgemm`, not through
`SplitTableBatchedEmbeddingBagsCodegen` or
`DenseTableBatchedEmbeddingBagsCodegen`. The times are those of the operators
alone, and exclude the module's own work, such as index casts, bounds checks
and Python dispatch.

#### Bandwidth

`gb_per_s` follows upstream `tbe_training_benchmark.py` for no-bag lookups,
so it can be compared with upstream's figures:

- forward bytes = `total_lengths` × D × (weight bytes + output bytes);
- backward bytes = 2 × forward bytes.

The formula counts the embedding rows read and the output written. With a
fixed L, `total_lengths` is B × T × L, upstream's count; with variable bag
lengths it is the number of indices actually drawn, where upstream would
still use L.

#### Reading the numbers

- Every XPU backward synchronises with the host once. Run-length encoding of
  the sorted indices reads the number of runs back to the host
  (`run_positions[-1].item()` in
  [`backward_utils.cpp`](../../src/fbgemm_xpu/fbgemm_utils/backward_utils.cpp)),
  and the GPU idles for that round trip. The timing helper therefore logs, for
  each backward, that the GPU may have waited for the host. The backward
  times include that wait, which is part of the operator's cost.
- The dense backward also zero-fills and writes its gradient of the whole
  table, T × E × D values, whatever the batch. It is therefore slower than
  the split backward: in FP32, 7.9 ms against 4.0 ms at `medium` and 29.3 ms
  against 23.6 ms at `large` on a B60.
- FP16 weights cut the `medium` and `large` forward times by about 20%, close
  to the 25% fewer bytes the bandwidth formula counts.
- The `skewed` forward reports about 506 GB/s in FP32 on a B60, above the
  456 GB/s its memory is rated at. The formula counts every lookup as a
  row read from memory, but the most read rows, thousands of lookups each,
  stay in the cache.
- Over eight runs of each config, four on each of two pods with the same
  hardware, forward times varied by at most 0.6% and the `large` backwards
  by at most 1.1%. The other backwards, where the host round trip weighs
  most, varied by up to 22% at `medium`, 31% at `skewed` and 52% at `small`,
  and their largest deviations were mostly runs faster than the others.
  Treat changes smaller than that as noise.

### Not benchmarked on XPU

- Pooled lookups (`PoolingMode.SUM`, `PoolingMode.MEAN`), weighted lookups,
  VBE, mixed embedding dimensions and cache- or UVM-backed placements: they
  have no XPU kernels.
- Optimisers other than rowwise Adagrad: they have no XPU split lookup.
- The module path, `SplitTableBatchedEmbeddingBagsCodegen` and
  `DenseTableBatchedEmbeddingBagsCodegen`. In FBGEMM 1.10.0, which these
  baselines use, the dense module hard-codes CPU, MTIA or CUDA. The split
  module takes `ComputeDevice.XPU`, new in 1.10, but still takes its device
  from `torch.cuda.current_device()` unless `device=` is given. The benchmark
  calls the operators directly instead.
- Upstream's `tbe_training_benchmark.py` is not patched. It is not in the
  `fbgemm-gpu` wheel, its helpers are imported from the installed wheel, so
  patching the checkout would change nothing that runs, and it builds the
  modules above.

For the same reason, the upstream TBE training tests
(`fbgemm_gpu/test/tbe/training/`) do not run on XPU.

## Sparse operators

Committed performance baselines for the XPU sparse operators, forward only,
at the workloads of upstream FBGEMM's `fbgemm_gpu/bench/sparse_ops_benchmark.py`
(v1.10.0):

- `asynchronous_complete_cumsum`
- `expand_into_jagged_permute`
- `permute_1D_sparse_data` and `permute_2D_sparse_data`
- `block_bucketize_sparse_features`
- `reorder_batched_ad_lengths` and `reorder_batched_ad_indices`
- `jagged_index_select_2d_forward`
- `bounds_check_indices` and `block_bucketize_sparse_features_inference`
  (no upstream case; added for the inference path)

Every family also has extra shapes beyond upstream's default (tiny batches,
short rows, narrow columns, long rows) so that a launch-geometry change shows
in the rows it affects. The rows of the original shapes are unchanged.

| Hardware | Timings | Run notes |
| --- | --- | --- |
| Intel® Arc™ Pro B60 Graphics (BMG) | [bmg-b60/sparse_ops.csv](bmg-b60/sparse_ops.csv) | [bmg-b60/sparse_ops.md](bmg-b60/sparse_ops.md) |

### Reproduce

From the root of the repository:

```
uv pip install -e "packages/fbgemm-xpu[test]" \
  --index https://download.pytorch.org/whl/xpu
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.sparse_sweep \
  --output sparse_ops.csv
```

The advice for the jagged sweep applies: run on an idle machine, pin one
device with `ZE_AFFINITY_MASK=0`, and in a container with a CPU limit set
`OMP_NUM_THREADS` to that limit. The benchmark writes `sparse_ops.csv` with
the timings and `sparse_ops.md` with the run notes, in the same format as
the other two. Select operators with `--families`. The largest case,
`reorder_batched_ad_indices` with int64 values, writes a 6.6 GB output; with
the previous iteration's output still alive while timing, its tensors take
about 13.4 GB of device memory, and the CPU check about as much host memory.
These are sums of tensor sizes, not measured peaks.

The script is a module of this package rather than a patch to upstream's
`sparse_ops_benchmark.py`, so it does not need re-anchoring when the FBGEMM
pin moves. The workloads follow that script's case of the same name; when the
pin moves, compare them with the new upstream defaults.

The BMG baseline was recorded on one B60 in a Kubernetes pod limited to 4
CPUs and 32 GiB of memory, with `OMP_NUM_THREADS=4`. Three more runs with
the same timing code on the same pod agreed with it within the noise given
under Reading the numbers below.

### What the sweep measures

- **Workloads:** each family is the operator call of one upstream case, at
  that case's default shape. `reorder_batched_ad_indices_skew` is upstream's
  `reorder_batched_ad_indices_skew_bench`, new in v1.10.0. The `workloads`
  row of the run notes lists every parameter. The departures from upstream
  are:
  - `permute_2d_sparse_data` uses `batch_size` 32 instead of 128. Upstream's
    default needs about 32 GB of device memory with weights, more than a B60
    has.
  - `block_bucketize_sparse_features` clamps each drawn length at 0.
    Upstream draws them from a normal around 1 at its default shape, and its
    negative lengths make FBGEMM's CPU kernel write out of bounds.
  - Upstream's `device` case is split into two families:
    `expand_into_jagged_permute`, which it times, and
    `asynchronous_complete_cumsum` of its lengths, which it computes on CPU
    and which is timed here on XPU.
  - `jagged_index_select_2d` calls `jagged_index_select_2d_forward` with the
    offsets the `jagged_index_select` autograd function computes, instead of
    that function, to time the kernel alone. The function's forward runs on
    XPU, but each call also runs an `index_select` and two cumsums and reads
    the output size back to the host. Its backward needs
    `jagged_index_add_2d_forward`, which has no XPU implementation, so there
    is no backward row.
- **Variants:** a variant that is not a dtype is a suffix of the family name:
  `_weighted` (permute), `_sequence` and `_uneven` (block_bucketize, the
  latter with `block_bucketize_pos`). The value and index dtypes have their
  own columns. Shape columns that do not apply to a family are empty.
- **Correctness first:** each row's inputs are built on CPU, seeded with
  `--seed`, and copied to XPU. The operator runs on both, and every output is
  compared with `torch.testing.assert_close` before anything is timed:
  integer outputs must be equal, and float outputs, which these operators
  only move, are compared at the default tolerances. If any row mismatches,
  the run fails and no CSV is written.
- **Timing:** the same as the jagged sweep, with the same helper, described
  there. Every row is timed through XPU events; there is no wall-clock path.

#### Bandwidth

`gb_per_s` is effective bandwidth, the logical bytes read plus written by one
call divided by its time. Every family except one counts every tensor
argument and every tensor output, which is how the upstream permute and
`expand_into_jagged_permute` cases count. Upstream's block_bucketize case
counts within 1% of that: it leaves out `block_sizes`, and counts the
`block_bucketize_pos` tensors even when it does not pass them. A broadcast
input is counted once. `jagged_index_select_2d` counts the indices, both
offsets and twice the output, as it reads only the selected rows.

#### Reading the numbers

- Over four runs on one B60, a row's time varied by a median of 0.15%, a
  95th percentile of 1.9% and at most 3.0%. The 3.0% is the only row under
  60 µs, `asynchronous_complete_cumsum` at about 9 µs, where it is 0.26 µs.
  The permute rows, which include a host round trip, varied by up to 1.9%,
  and the other rows of 60 µs or more by at most 0.3%. Treat changes smaller
  than that as noise.
- `asynchronous_complete_cumsum` (the `device` lengths) moves 20 KB in about
  9 µs and is latency-bound: use it to catch kernel latency regressions, not
  bandwidth ones. `reorder_batched_ad_indices_skew` moves 7.5 MB in about
  400 µs. Upstream built that case to expose load imbalance, as a couple of
  its segments hold almost all the indices, so its GB/s reflects the
  imbalance rather than memory bandwidth.
- The `permute_1d_sparse_data` and `permute_2d_sparse_data` rows include a
  host round trip. Like upstream, they pass no `permuted_lengths_sum`, so the
  operator reads the output size back to the host inside the timed call. The
  run logs `the GPU may have waited for the host` for these rows only.
  Callers that pass the sum avoid the wait, so these rows overstate their
  kernel time, more so at small shapes. The baseline does not separate the
  wait from the kernel time.
  The data kernels used to run with the lane index as the slower work-item
  dimension, so neighbouring lanes copied different segments; the first
  baseline's 56 GB/s for `permute_1d_sparse_data` against 150 GB/s for
  `permute_2d_sparse_data` came from that. They now index consecutive
  elements with the fastest dimension and size the work-group from the mean
  segment length, and the default-shape rows take 2.3 to 5.6 times less time.
- `block_bucketize_sparse_features` takes 4.8 to 5.1 ms on a B60 for 300,000
  indices (5 to 10 GB/s), still far from bandwidth-bound.
  Before the selection rule used the longest row, the same rows took 72 to
  133 ms (under 1 GB/s), because the serial kernel gave the one 95,130-index
  row to a single work-item. The shape is 299,008 lengths over 2,048
  features, and it is not uniform: at seed 0, half the lengths are 0, the
  rest are 1 to 5, and the last one is 95,130, as the generator, like
  upstream's, gives it the indices the draws leave over.
- `reorder_batched_ad_indices` with int64 values reports about 450 GB/s on a
  B60, above the roughly 400 GB/s a large `copy_` reaches with this helper
  (see the jagged sweep's Reading the numbers). Its values lie in [0, 100),
  so their upper bytes are zero, and BMG compresses memory traffic: the int64
  rows move twice the bytes of the float32 rows in only 10% more time. Read
  their GB/s as inflated by compression, not as near-peak bandwidth.
- `total_lengths` is the number of jagged elements the lengths describe: for
  the reorder families, after broadcasting to the ads. For
  `jagged_index_select_2d` it is the rows selected, 808,126 of the input's
  1,019,729.

### Not benchmarked on XPU

Upstream cases with no XPU implementation:

| Case | Reason |
| --- | --- |
| `batch_reuse_index_select_device` | `index_select_dim0` has no XPU implementation |
| `group_index_select_2d_bench` | `group_index_select_dim0` has no XPU implementation |
| `index_select_bench` | `batch_index_select_dim0` has no XPU implementation |
| `reorder_batched_sequence_embeddings_bench` | `reorder_batched_sequence_embeddings` has no XPU implementation |
| `cat_reorder_batched_ad_indices_bench` | `cat_reorder_batched_ad_indices` has no XPU implementation |
| `pack_segments_bench` | `pack_segments` has no XPU implementation |

XPU sparse operators with no upstream case, for which no case was added:

| Operator | Reason |
| --- | --- |
| `asynchronous_inclusive_cumsum` | no upstream case; not on a hot path of the DLRM v3 XPU workload |
| `asynchronous_exclusive_cumsum` | no upstream case in isolation; not on a hot path of the DLRM v3 XPU workload |
| `invert_permute` | no upstream case; not on a hot path of the DLRM v3 XPU workload |
| `populate_bucketized_permute` | no upstream case; not on a hot path of the DLRM v3 XPU workload |
| `get_infos_metadata` | no upstream case; not on a hot path of the DLRM v3 XPU workload |
| `permute_2D_sparse_preallocated_out` | no upstream case; `permute_2D_sparse_data`, which is timed, runs its kernel without preallocated outputs |

The same lists are `SKIPPED` in
[`sparse_sweep.py`](../../src/fbgemm_xpu/bench/sparse_sweep.py).

## TBE inference lookups

Committed performance baseline for the INT4 and INT8 embedding lookup,
`int_nbit_split_embedding_codegen_lookup_function` on the no-bag path, over
bit rate, embedding dimension, table count and batch. Each case is checked
against FBGEMM's CPU kernel before it is timed.

| Hardware | Timings | Run notes |
| --- | --- | --- |
| Intel® Arc™ Pro B60 Graphics (BMG) | [bmg-b60/tbe_inference.csv](bmg-b60/tbe_inference.csv) | [bmg-b60/tbe_inference.md](bmg-b60/tbe_inference.md) |

### Reproduce

From the root of the repository:

```
uv pip install -e "packages/fbgemm-xpu[test]" \
  --index https://download.pytorch.org/whl/xpu
ZE_AFFINITY_MASK=0 python -m fbgemm_xpu.bench.tbe_inference \
  --output tbe_inference.csv
```

The same advice applies as for the other sweeps: an idle machine, one device
pinned, and `OMP_NUM_THREADS` set to the CPU limit in a container. The run
takes about a minute. This baseline is a single recording on one B60 in the
same pod as the others; its noise has not been measured, so do not read
small differences as changes.

### Reading the numbers

- The operator is called directly, so the timings include its host work: it
  reads the metadata and the error flag back to the host, and the
  timing helper logs `the GPU may have waited for the host` for every case.
- Time is nearly flat at small sizes (about 1.5 to 1.8 ms even at batch 1),
  so GB/s there reflects that fixed cost, not memory bandwidth. Most of it is
  the timing helper, not the operator: it queues a spin on the GPU before each
  timed call, and an operator that reads back from the device waits for that
  spin. Timed back to back, the same batch-1 calls take 55 to 90 microseconds.
  The rows that move with the kernel are the large ones (batch 4096 and
  dimension 512); small-case differences between recordings are not changes.

### Launches against table count

The lookup submits one kernel per bit rate present, so host time no longer
grows with the number of tables. Time of back-to-back calls timed by the host
(median of 5 repeats of 100 calls, spread under 3% except for a few outliers),
INT4 and INT8 alike to within 5%, embedding dimension 128, one B60. "Per
table" is the previous implementation, one launch per table.

| Tables | Batch 1, per table | Batch 1, now | Batch 64, per table | Batch 64, now |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 54 µs | 55 µs | 60 µs | 54 µs |
| 2 | 60 µs | 54 µs | 69 µs | 61 µs |
| 8 | 85 µs | 52 µs | 138 µs | 98 µs |
| 32 | 200 µs | 55 µs | 431 µs | 260 µs |
| 128 | 633 µs | 77 µs | 1590 µs | 1000 µs |

A single table at batch 1 is about 2 µs slower than before, the cost of the
extra metadata the device reads. A lookup mixing INT4 and INT8 tables
launches twice and each launch visits every row, so 128 mixed tables at batch
64 are 5% slower than before (1.68 ms against 1.59 ms); with 2 or 16 mixed
tables it is 4 to 9% faster.
