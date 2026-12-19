# Copyright (c) 2026 Intel Corporation. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the sparse-sweep benchmark of the XPU sparse operators."""

import csv
import dataclasses
import subprocess  # nosec B404
import sys

import pytest
import torch
from click.testing import CliRunner
from fbgemm_xpu.bench import sparse_sweep
from fbgemm_xpu.bench.sparse_sweep import FIELDS, SKIPPED, SPARSE_FAMILIES

requires_xpu = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="requires an XPU device"
)


def test_skipped_names_are_not_timed():
    assert not set(SKIPPED) & set(SPARSE_FAMILIES)  # nosec B101


def test_variant_names_are_unique_per_dtype():
    # A dtype variant adds no suffix, so (family, dtypes) must identify a row.
    for name, family in SPARSE_FAMILIES.items():
        keys = [
            (suffix, tuple(sorted((k, str(v)) for k, v in params.items())))
            for suffix, params in family.variants
        ]
        assert len(keys) == len(set(keys)), name  # nosec B101


def test_row_names_are_unique():
    # A row is identified by its family name, which carries the variant and
    # the shape; dtypes are the only columns a name leaves out.
    for name, family in SPARSE_FAMILIES.items():
        keys = [
            (suffix, tuple(sorted((k, str(v)) for k, v in params.items() if k in ("dtype", "index_dtype", "itype"))))
            for suffix, params in family.cases(smoke=False)
        ]
        assert len(keys) == len(set(keys)), name  # nosec B101


@requires_xpu
def test_writes_metadata_and_one_row_per_case(tmp_path):
    output = tmp_path / "sparse_ops.csv"
    result = CliRunner().invoke(
        sparse_sweep.sparse_sweep, ["--smoke", f"--output={output}"]
    )
    assert result.exit_code == 0, result.output  # nosec B101

    # The CSV is a plain table: no comment lines, so GitHub renders it.
    lines = output.read_text().splitlines()
    assert lines[0] == ",".join(FIELDS)  # nosec B101
    assert not any(line.startswith("#") for line in lines)  # nosec B101

    # The run's metadata goes to a Markdown table next to it.
    notes = (tmp_path / "sparse_ops.md").read_text().splitlines()
    assert notes[0] == "# sparse_ops.csv"  # nosec B101
    metadata = {}
    for line in notes:
        if line.startswith("| ") and not line.startswith("| ---"):
            _, key, value, _ = line.split("|")
            metadata[key.strip()] = value.strip()
    assert metadata["device"] == torch.xpu.get_device_name()  # nosec B101
    assert metadata["smoke"] == "True"  # nosec B101
    assert "so the GPU does not wait for the host" in metadata["timing"]  # nosec B101

    rows = list(csv.DictReader(lines))
    assert len(rows) == sum(len(f.cases(smoke=True)) for f in SPARSE_FAMILIES.values())  # nosec B101
    for r in rows:
        assert r["direction"] == "fwd"  # nosec B101
        assert float(r["time_us"]) > 0  # nosec B101
        assert int(r["bytes"]) > 0  # nosec B101


@requires_xpu
def test_rejects_unknown_family(tmp_path):
    result = CliRunner().invoke(
        sparse_sweep.sparse_sweep,
        ["--families=nope", f"--output={tmp_path / 'x.csv'}"],
    )
    assert result.exit_code != 0  # nosec B101
    assert not (tmp_path / "x.csv").exists()  # nosec B101


@requires_xpu
def test_wrong_xpu_result_fails_before_any_csv(tmp_path, monkeypatch):
    family = SPARSE_FAMILIES["asynchronous_complete_cumsum"]

    def off_by_one_on_xpu(t):
        out = family.op(t)
        return out + 1 if out.is_xpu else out

    monkeypatch.setitem(
        SPARSE_FAMILIES,
        "asynchronous_complete_cumsum",
        dataclasses.replace(family, op=off_by_one_on_xpu),
    )
    output = tmp_path / "x.csv"
    result = CliRunner().invoke(
        sparse_sweep.sparse_sweep,
        ["--smoke", "--families=asynchronous_complete_cumsum", f"--output={output}"],
    )
    assert isinstance(result.exception, AssertionError)  # nosec B101
    assert not output.exists()  # nosec B101


@requires_xpu
def test_runs_as_module(tmp_path):
    output = tmp_path / "smoke.csv"
    # Runs this repo's own module with sys.executable and a fixed arg list.
    result = subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "fbgemm_xpu.bench.sparse_sweep",
            "--smoke",
            "--families=expand_into_jagged_permute",
            f"--output={output}",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr  # nosec B101
    assert "family=expand_into_jagged_permute" in result.stderr  # nosec B101
    assert output.read_text().startswith("family,direction,")  # nosec B101
    assert (  # nosec B101
        "`python -m fbgemm_xpu.bench.sparse_sweep --smoke"
        in (tmp_path / "smoke.md").read_text()
    )
