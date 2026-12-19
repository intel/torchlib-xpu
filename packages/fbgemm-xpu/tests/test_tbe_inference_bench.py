# Copyright (c) 2026 Intel Corporation. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the TBE inference benchmark of the INT4 and INT8 lookup."""

import csv

import pytest
import torch
from click.testing import CliRunner
from fbgemm_xpu.bench import tbe_inference


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires an XPU device")
def test_smoke_writes_one_row_per_case(tmp_path):
    output = tmp_path / "tbe_inference.csv"
    result = CliRunner().invoke(
        tbe_inference.tbe_inference, ["--smoke", f"--output={output}"]
    )
    assert result.exit_code == 0, result.output  # nosec B101
    rows = list(csv.DictReader(output.read_text().splitlines()))
    assert len(rows) == len(tbe_inference._grid(smoke=True))  # nosec B101
    assert all(float(r["time_us"]) > 0 for r in rows)  # nosec B101
    assert (tmp_path / "tbe_inference.md").exists()  # nosec B101
