# Copyright (c) 2026 Intel Corporation. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""The TBE inference benchmark for the INT4 and INT8 embedding lookup on XPU.

It times ``int_nbit_split_embedding_codegen_lookup_function`` on the no-bag
path, which is what the XPU build registers for quantized inference, over a
grid of bit rate, embedding dimension, table count and batch. Each case is
checked against FBGEMM's CPU kernel for the same operator before it is timed,
so an incorrect result cannot be recorded as a fast one. Run it with::

    python -m fbgemm_xpu.bench.tbe_inference --output tbe_inference.csv

The operator is called directly, not through
``IntNBitTableBatchedEmbeddingBagsCodegen``: the timings exclude the module's
own work, such as index casts, the bounds check (timed by sparse-sweep as
``bounds_check_indices``) and Python dispatch. The call itself is timed as a
host would see it, so it includes what the operator does on the host, such as
the reads of the offsets back to size each table's launch. ``benchmark_torch_function``
logs a warning for that wait on every case.

The quantized rows are random bytes with random float16 scale and bias, which
is enough to time a lookup and to compare it with CPU; BMG compresses memory
traffic, so zeros would time a different workload. The CSV holds the timings
only; the run's command, date, device, driver, versions and case definitions go
to a Markdown file next to it, as for the other benchmarks.
"""

import csv
import functools
import logging
import os
import random
from dataclasses import dataclass
from typing import Any

import click
import torch

from fbgemm_xpu.bench.bench_utils import benchmark_torch_function
from fbgemm_xpu.bench.run_notes import notes_markdown, notes_path, run_metadata
from fbgemm_xpu.bench.tensors import nbytes, to_device

_MODULE = "fbgemm_xpu.bench.tbe_inference"

FIELDS = [
    "family",
    "bits",
    "output_dtype",
    "index_dtype",
    "num_tables",
    "batch_size",
    "mean_len",
    "embedding_dim",
    "rows",
    "total_lengths",
    "time_us",
    "bytes",
    "gb_per_s",
]

FAMILY = "int_nbit_split_embedding_codegen_lookup_nobag"
_ALIGNMENT = 16
# The operator's output_dtype codes, and the element sizes they give.
_OUTPUT_DTYPES = {"float32": (0, torch.float32), "float16": (1, torch.float16)}
_CHECK_CHUNK = 1 << 24
# weights_tys codes of INT8 and INT4 rows.
_WEIGHTS_TY = {8: 2, 4: 3}


@dataclass(frozen=True)
class Case:
    """One lookup: ``bits`` holds the bit rate of each table, 4 or 8."""

    bits: tuple[int, ...]
    embedding_dim: int
    batch_size: int
    mean_len: int
    rows: int = 50000
    index_dtype: torch.dtype = torch.int32
    output_dtype: str = "float16"

    @property
    def num_tables(self) -> int:
        return len(self.bits)

    @property
    def bits_label(self) -> str:
        return (
            str(self.bits[0])
            if len(set(self.bits)) == 1
            else "mixed" + "".join(str(b) for b in self.bits[:2])
        )


def _grid(smoke: bool) -> list[Case]:
    if smoke:
        return [
            Case((4,), 8, 3, 5, rows=64),
            Case((8,), 8, 3, 5, rows=64),
            Case((4, 8), 8, 3, 5, rows=64, index_dtype=torch.int64),
            Case((8, 8), 8, 3, 5, rows=64, output_dtype="float32"),
        ]
    cases: list[Case] = []
    # Bit rate and embedding dimension, at 8 tables of 512 bags of about 32.
    for bits in (4, 8):
        for dim in (32, 128, 512):
            cases.append(Case((bits,) * 8, dim, 512, 32))
    cases.append(Case((4, 8) * 4, 128, 512, 32))
    # Table count: the host work that grows with it.
    for bits in (4, 8):
        cases.append(Case((bits,) * 1, 128, 512, 32))
        cases.append(Case((bits,) * 32, 128, 512, 32))
    # Batch: a request of one (TorchRec row-wise inference), and a large one.
    for bits in (4, 8):
        cases.append(Case((bits,) * 8, 128, 1, 64))
        cases.append(Case((bits,) * 8, 128, 4096, 32))
    # Other output and index types.
    cases.append(Case((8,) * 8, 128, 512, 32, output_dtype="float32"))
    cases.append(Case((8,) * 8, 128, 512, 32, index_dtype=torch.int64))
    return cases


def _row_bytes(bits: int, dim: int) -> int:
    return dim * bits // 8 + 4


def _stride(bits: int, dim: int) -> int:
    return (_row_bytes(bits, dim) + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


def build(case: Case) -> dict[str, Any]:
    """The operator's arguments for ``case``, on CPU, with the CPU placement."""
    storage, table_offsets, size = [], [], 0
    for bits in case.bits:
        stride = _stride(bits, case.embedding_dim)
        rows = torch.randint(0, 256, (case.rows, stride), dtype=torch.uint8)
        scale_bias = torch.rand(case.rows, 2).half().view(torch.uint8)
        rows[:, :4] = scale_bias.reshape(case.rows, 4)
        table_offsets.append(size)
        storage.append(rows.flatten())
        size += rows.numel()
    num_bags = case.num_tables * case.batch_size
    lengths = torch.randint(0, 2 * case.mean_len + 1, (num_bags,))
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    indices = torch.randint(0, case.rows, (int(offsets[-1]),))
    return {
        "dev_weights": torch.cat(storage),
        "uvm_weights": torch.empty(0, dtype=torch.uint8),
        "weights_placements": torch.full((case.num_tables,), 3, dtype=torch.int32),
        "weights_offsets": torch.tensor(table_offsets, dtype=torch.int64),
        "weights_tys": torch.tensor(
            [_WEIGHTS_TY[b] for b in case.bits], dtype=torch.uint8
        ),
        "D_offsets": torch.arange(case.num_tables + 1, dtype=torch.int32)
        * case.embedding_dim,
        "total_D": case.embedding_dim * case.num_tables,
        "max_int2_D": 0,
        "max_int4_D": case.embedding_dim if 4 in case.bits else 0,
        "max_int8_D": case.embedding_dim if 8 in case.bits else 0,
        "max_float16_D": 0,
        "max_float32_D": 0,
        "indices": indices.to(case.index_dtype),
        "offsets": offsets.to(case.index_dtype),
        "pooling_mode": 2,
        "indice_weights": None,
        "output_dtype": _OUTPUT_DTYPES[case.output_dtype][0],
        "row_alignment": _ALIGNMENT,
    }


def _to_xpu(arguments: dict[str, Any]) -> dict[str, Any]:
    result = {
        k: to_device(v, torch.device("xpu")) if isinstance(v, torch.Tensor) else v
        for k, v in arguments.items()
    }
    # Placement 0 is the device; the CPU kernel is run with 3.
    result["weights_placements"] = torch.zeros_like(result["weights_placements"])
    return result


def lookup(arguments: dict[str, Any]) -> torch.Tensor:
    return torch.ops.fbgemm.int_nbit_split_embedding_codegen_lookup_function(
        **arguments
    )


def check_against_cpu(
    name: str, arguments: dict[str, Any], xpu_arguments: dict[str, Any]
) -> torch.Tensor:
    """Run the lookup on both devices and require the outputs to match.

    The kernels dequantize and round the same way, so float32 outputs match to
    rounding and float16 outputs to one unit in the last place. Returns the XPU
    output.
    """
    expected = lookup(arguments)
    actual = lookup(xpu_arguments)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{name}: XPU gives {actual.dtype} {tuple(actual.shape)}, "
            f"CPU {expected.dtype} {tuple(expected.shape)}"
        )
    tolerance = (
        {"rtol": 1e-5, "atol": 1e-6}
        if expected.dtype == torch.float32
        else {"rtol": 1e-2, "atol": 1e-3}
    )
    flat_actual, flat_expected = actual.reshape(-1), expected.reshape(-1)
    for start in range(0, flat_actual.numel(), _CHECK_CHUNK):
        end = start + _CHECK_CHUNK
        torch.testing.assert_close(
            flat_actual[start:end].cpu(),
            flat_expected[start:end],
            msg=lambda m, start=start: f"{name}, from flat element {start}: {m}",
            **tolerance,
        )
    return actual


def logical_bytes(case: Case, arguments: dict[str, Any], out: torch.Tensor) -> int:
    """Bytes a lookup moves: each looked-up row, the indices and offsets, the output."""
    bounds = arguments["offsets"]
    per_table = case.batch_size
    num_bytes = nbytes(arguments["indices"]) + nbytes(bounds) + nbytes(out)
    for table, bits in enumerate(case.bits):
        start = int(bounds[table * per_table])
        end = int(bounds[(table + 1) * per_table])
        num_bytes += (end - start) * _row_bytes(bits, case.embedding_dim)
    return num_bytes


def _describe(cases: list[Case]) -> str:
    return "; ".join(
        f"{c.bits_label}bit D={c.embedding_dim} T={c.num_tables} B={c.batch_size} "
        f"L~{c.mean_len} rows={c.rows}"
        for c in cases
    )


@click.command(name="tbe-inference")
@click.option("--iters", type=int, default=100)
@click.option("--seed", type=int, default=0)
@click.option(
    "--smoke",
    is_flag=True,
    default=False,
    help="Tiny cases and few iterations: exercises every case, timings are not meaningful.",
)
@click.option("--output", type=click.Path(dir_okay=False), default="tbe_inference.csv")
def tbe_inference(iters: int, seed: int, smoke: bool, output: str) -> None:
    if not torch.xpu.is_available():
        raise click.UsageError("tbe-inference requires an XPU device.")
    if smoke:
        iters = 5
    cases = _grid(smoke)

    metadata = run_metadata(
        _MODULE,
        cases=_describe(cases),
        smoke=smoke,
        cpu_check="FBGEMM's CPU kernel for the same operator; float32 outputs "
        "within rtol 1e-5, float16 within rtol 1e-2",
        iters=iters,
        seed=seed,
    )
    rows = []
    for case in cases:
        # Seeded per row, so a run of some cases reproduces their rows.
        torch.manual_seed(seed)
        random.seed(seed)
        name = f"{case.bits_label}_D{case.embedding_dim}_T{case.num_tables}"
        arguments = build(case)
        xpu_arguments = _to_xpu(arguments)
        out = check_against_cpu(name, arguments, xpu_arguments)
        num_bytes = logical_bytes(case, xpu_arguments, out)
        total = int(arguments["offsets"][-1])
        del arguments, out
        seconds, _ = benchmark_torch_function(
            functools.partial(lookup, xpu_arguments),
            (),
            iters=iters,
            name=name,
        )
        row = {
            "family": FAMILY,
            "bits": case.bits_label,
            "output_dtype": case.output_dtype,
            "index_dtype": str(case.index_dtype).removeprefix("torch."),
            "num_tables": case.num_tables,
            "batch_size": case.batch_size,
            "mean_len": case.mean_len,
            "embedding_dim": case.embedding_dim,
            "rows": case.rows,
            "total_lengths": total,
            "time_us": f"{seconds * 1e6:.2f}",
            "bytes": num_bytes,
            "gb_per_s": f"{num_bytes / seconds / 1e9:.1f}",
        }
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
            os.path.basename(output),
            "the INT4 and INT8 embedding lookup on XPU",
            metadata,
            FIELDS,
        )
    )
    logging.info(f"Wrote {len(rows)} rows to {output} and the run's notes to {notes}")


if __name__ == "__main__":
    # Like the other benchmarks: an import already installs a root handler, so
    # basicConfig would be a no-op.
    logging.getLogger().setLevel(logging.INFO)
    tbe_inference(prog_name=f"python -m {_MODULE}")
