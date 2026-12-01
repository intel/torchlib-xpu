# Copyright (c) 2026 Intel Corporation. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tensor helpers shared by the fbgemm_xpu benchmarks.

Copying large inputs to the device, comparing large outputs against CPU, and
counting the bytes a call reads and writes.
"""

import torch

# Bytes copied to the device at once. With compute-runtime 26.31 on BMG, a
# host-to-device copy of 512 MiB or more from pageable memory is mapped for the
# copy engine as an external host pointer, and the copy can then fault the
# engine: UR_RESULT_ERROR_DEVICE_LOST, intermittently. Copies of 128 MiB are not
# mapped that way. See intel/torch-xpu-ops#5867 and intel/compute-runtime#948.
_COPY_BYTES = 128 << 20

# Elements compared at once. assert_close makes several temporaries the size
# of its inputs, which for a whole table in the large config would double the
# host memory the check needs.
_CHECK_CHUNK = 1 << 24

# assert_close's default tolerances, as it takes both or neither.
DEFAULT_ATOL = 1e-5
_DEFAULT_RTOL = {torch.float32: 1.3e-6, torch.float16: 1e-3, torch.bfloat16: 1.6e-2}


def nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """A copy of ``tensor`` on ``device``, made in slices of ``_COPY_BYTES``.

    One allocation of the full size, so it takes no more memory than
    ``tensor.to(device, copy=True)``.
    """
    out = torch.empty_like(tensor, device=device)
    step = max(1, _COPY_BYTES // tensor.element_size())
    for dst, src in zip(out.view(-1).split(step), tensor.view(-1).split(step)):
        dst.copy_(src)
    return out


def assert_close_chunked(
    actual: torch.Tensor,
    expected: torch.Tensor,
    what: str,
    atol: float | None = None,
) -> None:
    """assert_close in chunks; ``atol`` replaces the default, rtol stays."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        # Fails on the metadata before comparing any values.
        torch.testing.assert_close(actual, expected, msg=lambda m: f"{what}: {m}")
    tolerance = (
        {} if atol is None else {"atol": atol, "rtol": _DEFAULT_RTOL[expected.dtype]}
    )
    actual, expected = actual.reshape(-1), expected.reshape(-1)
    for start in range(0, actual.numel(), _CHECK_CHUNK):
        end = start + _CHECK_CHUNK
        torch.testing.assert_close(
            actual[start:end],
            expected[start:end],
            msg=lambda m, start=start: f"{what}, from flat element {start}: {m}",
            **tolerance,
        )
