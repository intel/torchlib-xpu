# Copyright (c) 2026 Intel Corporation. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Work-group size overrides, FBGEMM_XPU_WG_<SITE>.

A launch site reads its variable once per process, so every case runs in a
fresh interpreter. With every site set to a non-default size, the CPU-checked
sweep smoke runs, the operator tests that cover further sites and a direct
check of the rest must still pass. Invalid values must raise.
"""

import os
import subprocess  # nosec B404
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="requires an XPU device"
)

TESTS = Path(__file__).parent

# A non-default size for every site: sizes that are not powers of two, 2D
# shapes with a dimension of 1, and lane dimensions narrower than a sub-group
# where the site allows it. Every work-group stays at or below 512 work-items.
OVERRIDES = {
    "INT_NBIT_LOOKUP": "8x16",
    "BB_CHUNK": "64",
    "BB_CHUNK_LENGTHS": "96",
    "BB_LENGTH_TO_FEATURE": "32",
    "BB_COUNT": "64",
    "BB_SCATTER": "96",
    "BB_POPULATE_PERMUTE": "32",
    "BOUNDS_CHECK_OFFSETS": "64",
    "BOUNDS_CHECK_INDICES": "4x16",
    "REORDER_AD_LENGTHS": "8x16",
    "REORDER_AD_NARROW_BROADCAST": "64",
    "REORDER_AD_NARROW_BATCHED": "128",
    "REORDER_AD_INDICES": "8x16",
    "PERMUTE_1D_LENGTHS": "64",
    "PERMUTE_1D_DATA": "1x128",
    "PERMUTE_2D_LENGTHS": "32",
    "PERMUTE_2D_DATA": "8x16",
    "JAGGED_ROWS": "4",
    "JAGGED_OPT_SEARCH": "128",
    "JAGGED_OPT_GATHER": "8x4",
    "EXPAND_JAGGED_PERMUTE": "4x64",
    "JAGGED_INDEX_SELECT": "3x16",
    "INVERT_PERMUTE": "96",
    "TBE_FWD_SMALL_ROWS": "4",
    "TBE_FWD_ROWS": "8",
    "TBE_BWD_WARP_ROWS": "4",
}

# invert_permute, populate_bucketized_permute and the B = 1 broadcast branch of
# reorder_batched_ad_indices have no single-device test or smoke case that
# reaches them; compare them with FBGEMM's CPU kernels directly.
DIRECT_CHECK = """
import fbgemm_xpu  # noqa: F401
import torch

permute = torch.randperm(1000, generator=torch.Generator().manual_seed(2)).int()
actual = torch.ops.fbgemm.invert_permute(permute.xpu()).cpu()
torch.testing.assert_close(actual, torch.ops.fbgemm.invert_permute(permute), rtol=0, atol=0)

generator = torch.Generator().manual_seed(0)
lengths = torch.randint(0, 9, (300,), generator=generator, dtype=torch.int32)
indices = torch.randint(0, 1000, (int(lengths.sum()),), generator=generator, dtype=torch.int32)
block_sizes = torch.full((3,), 250, dtype=torch.int32)
bucketized = torch.ops.fbgemm.block_bucketize_sparse_features_inference(
    lengths, indices, False, True, block_sizes, 4, None, return_bucket_mapping=True
)
inputs = [lengths, bucketized[0], bucketized[5]]
actual = torch.ops.fbgemm.populate_bucketized_permute(*[t.xpu() for t in inputs]).cpu()
expected = torch.ops.fbgemm.populate_bucketized_permute(*inputs)
torch.testing.assert_close(actual, expected, rtol=0, atol=0)

# One request (B = 1), 3 tables of 70 indices each, broadcast to 5 ads.
table_size, num_ads = 3, 5
cat_ad_lengths = torch.full((table_size,), 70, dtype=torch.int32)
batch_offsets = torch.tensor([0, num_ads], dtype=torch.int32)
reordered_lengths = torch.ops.fbgemm.reorder_batched_ad_lengths(
    cat_ad_lengths, batch_offsets, num_ads, True
)
inputs = [
    torch.ops.fbgemm.asynchronous_complete_cumsum(cat_ad_lengths),
    torch.randint(0, 100, (int(cat_ad_lengths.sum()),), generator=generator),
    torch.ops.fbgemm.asynchronous_complete_cumsum(reordered_lengths),
    batch_offsets,
]
args = [num_ads, True, int(reordered_lengths.sum())]
actual = torch.ops.fbgemm.reorder_batched_ad_indices(*[t.xpu() for t in inputs], *args).cpu()
expected = torch.ops.fbgemm.reorder_batched_ad_indices(*inputs, *args)
torch.testing.assert_close(actual, expected, rtol=0, atol=0)
"""


def _run(args, overrides, extra_env=None):
    env = dict(os.environ)
    env.update({f"FBGEMM_XPU_WG_{site}": value for site, value in overrides.items()})
    env.update(extra_env or {})
    # Runs this repo's own modules and tests with sys.executable and fixed args.
    return subprocess.run(  # nosec B603
        [sys.executable, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )


@pytest.mark.parametrize(
    "module", ["fbgemm_xpu.bench.sparse_sweep", "fbgemm_xpu.bench.jagged_sweep"]
)
def test_sweep_smoke_with_overrides(module, tmp_path):
    result = _run(
        ["-m", module, "--smoke", "--output", str(tmp_path / "out.csv")], OVERRIDES
    )
    assert result.returncode == 0, result.stderr[-4000:]  # nosec B101


def test_operator_tests_with_overrides():
    files = [
        "test_int_nbit_lookup.py",
        "test_bounds_check_indices.py",
        "test_lookup_ops.py",
        "test_block_bucketize_long_rows.py",
    ]
    result = _run(
        ["-m", "pytest", "-q", "-p", "no:cacheprovider", *[str(TESTS / f) for f in files]],
        OVERRIDES,
    )
    assert result.returncode == 0, result.stdout[-4000:]  # nosec B101


def test_direct_check_with_overrides():
    result = _run(["-c", DIRECT_CHECK], OVERRIDES)
    assert result.returncode == 0, result.stderr[-4000:]  # nosec B101


def test_unset_and_empty_keep_defaults():
    # An empty value keeps the site's default, like an unset variable.
    result = _run(["-c", DIRECT_CHECK], {"INVERT_PERMUTE": "", "BB_POPULATE_PERMUTE": ""})
    assert result.returncode == 0, result.stderr[-4000:]  # nosec B101


INVALID_CHECK = """
import fbgemm_xpu  # noqa: F401
import torch

lengths = torch.tensor([3000, 0, 1500], dtype=torch.int64, device="xpu")
indices = torch.randint(0, 1000, (4500,), dtype=torch.int64, device="xpu")
block_sizes = torch.full((3,), 250, dtype=torch.int64, device="xpu")
torch.ops.fbgemm.block_bucketize_sparse_features(
    lengths, indices, False, True, block_sizes, 4, None
)
torch.ops.fbgemm.permute_1D_sparse_data(
    torch.tensor([1, 0], dtype=torch.int32, device="xpu"),
    torch.tensor([2, 1], dtype=torch.int32, device="xpu"),
    torch.arange(3, dtype=torch.int32, device="xpu"),
)
torch.xpu.synchronize()
"""


@pytest.mark.parametrize(
    "site, value, message",
    [
        ("PERMUTE_1D_DATA", "0x16", "dimensions must be positive"),
        ("PERMUTE_1D_DATA", "abc", "must be N0xN1 with positive integers"),
        ("PERMUTE_1D_DATA", "64", "must be N0xN1 with positive integers"),
        ("PERMUTE_1D_DATA", "64x16x2", "must be N0xN1 with positive integers"),
        ("PERMUTE_1D_DATA", "4096x4096", "above the device's maximum"),
        ("BB_CHUNK", "48", "multiples of 32"),
    ],
)
def test_invalid_override_raises(site, value, message):
    result = _run(
        ["-c", INVALID_CHECK],
        {site: value},
        {"FBGEMM_XPU_BLOCK_BUCKETIZE_KERNEL": "chunked"},
    )
    assert result.returncode != 0  # nosec B101
    assert f"FBGEMM_XPU_WG_{site}" in result.stderr  # nosec B101
    assert message in result.stderr, result.stderr[-4000:]  # nosec B101


BACKWARD_CHECK = """
import fbgemm_xpu  # noqa: F401
import torch

# The dense lookup's backward launches the warp-per-row kernel.
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import PoolingMode

T, E, D, B = 2, 50, 32, 4
weights = torch.randn(T * E * D, device="xpu", requires_grad=True)
indices = torch.randint(0, E, (T * B * 3,), device="xpu")
offsets = torch.arange(0, T * B * 3 + 1, 3, device="xpu")
table = torch.arange(T + 1, dtype=torch.int64)
out = torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
    dev_weights=weights,
    weights_offsets=(table[:-1] * E * D).to("xpu"),
    D_offsets=(table * D).to(device="xpu", dtype=torch.int32),
    total_D=T * D,
    max_D=D,
    hash_size_cumsum=(table * E).to("xpu"),
    total_hash_size_bits=(T * E).bit_length(),
    indices=indices,
    offsets=offsets,
    pooling_mode=PoolingMode.NONE.value,
    indice_weights=None,
    feature_requires_grad=None,
    output_dtype=SparseType.FP32.as_int(),
    mixed_D=False,
)
out.sum().backward()
torch.xpu.synchronize()
"""


@pytest.mark.parametrize(
    "value, passes",
    [("4", True), ("33", False), ("0", False)],
)
def test_backward_warp_rows_override(value, passes):
    result = _run(["-c", BACKWARD_CHECK], {"TBE_BWD_WARP_ROWS": value})
    if passes:
        assert result.returncode == 0, result.stderr[-4000:]  # nosec B101
    else:
        assert result.returncode != 0  # nosec B101
        assert "FBGEMM_XPU_WG_TBE_BWD_WARP_ROWS" in result.stderr, result.stderr[-4000:]  # nosec B101


# 2**21 one-element segments with 1024 lanes each would need 2**31 work-items,
# one over DPC++'s int32 limit; the permute data launches must cap their grid
# and still cover every segment.
PERMUTE_LARGE_GRID_CHECK = """
import fbgemm_xpu  # noqa: F401
import torch

segments = 2**21
generator = torch.Generator().manual_seed(0)
values = torch.randint(0, 1000, (segments,), generator=generator, dtype=torch.int32)

permute = torch.randperm(segments, generator=generator, dtype=torch.int32)
lengths = torch.ones(segments, dtype=torch.int32)
inputs = [permute, lengths, values]
actual = torch.ops.fbgemm.permute_1D_sparse_data(*[t.xpu() for t in inputs])
expected = torch.ops.fbgemm.permute_1D_sparse_data(*inputs)
torch.testing.assert_close(actual[1].cpu(), expected[1], rtol=0, atol=0)

T = 2
permute = torch.tensor([1, 0], dtype=torch.int32)
lengths = torch.ones(T, segments // T, dtype=torch.int32)
inputs = [permute, lengths, values]
actual = torch.ops.fbgemm.permute_2D_sparse_data(*[t.xpu() for t in inputs])
expected = torch.ops.fbgemm.permute_2D_sparse_data(*inputs)
torch.testing.assert_close(actual[1].cpu(), expected[1], rtol=0, atol=0)
"""


@pytest.mark.skipif(
    torch.xpu.is_available()
    and torch.xpu.get_device_properties(0).max_work_group_size < 1024,
    reason="needs a maximum work-group size of at least 1024",
)
def test_permute_data_grid_is_capped():
    result = _run(
        ["-c", PERMUTE_LARGE_GRID_CHECK],
        {"PERMUTE_1D_DATA": "1x1024", "PERMUTE_2D_DATA": "1x1024"},
    )
    assert result.returncode == 0, result.stderr[-4000:]  # nosec B101
