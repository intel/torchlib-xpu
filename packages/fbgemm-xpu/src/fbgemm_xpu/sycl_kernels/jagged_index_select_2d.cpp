/*
 * Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
 * Copyright (c) 2026 Intel Corporation. All Rights Reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

////////////////////////////////////////////////////////////////////////////////
// SYCL PORT MAPPING TO FBGEMM CUDA SOURCE - JAGGED INDEX SELECT 2D KERNELS
////////////////////////////////////////////////////////////////////////////////
//
// This file contains SYCL kernel and host implementations for the
// jagged_index_select_2d forward operator, ported from FBGEMM CUDA.
//
// ORIGINAL CUDA SOURCE:
//   File: fbgemm_gpu/src/jagged_tensor_ops/jagged_index_select_2d_forward.cu
//
// KERNEL MAPPING:
//   JaggedIndexSelect2dKernel<index_t, offset_t, scalar_t>
//     → jagged_index_select_2d_kernel (CUDA)
//
// HOST FUNCTION MAPPING:
//   jagged_index_select_2d_forward_xpu
//     → jagged_index_select_2d_forward_cuda (CUDA)
//     CUDA File: fbgemm_gpu/src/jagged_tensor_ops/jagged_index_select_2d_forward.cu
//
////////////////////////////////////////////////////////////////////////////////

#include <algorithm>

#include <ATen/Dispatch.h>

#include "jagged_index_select_2d.h"
#include "fbgemm_utils/tensor_utils.h"
#include "fbgemm_utils/utils.h"

namespace fbgemm_xpu {

namespace {

// Helper for binary search (upper_bound)
// Finds the first index i such that data[i] > target
// range: [0, n)
template <typename T>
inline int binary_search_upper_bound(const T* data, int n, T target) {
    int left = 0;
    int right = n;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (data[mid] <= target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

}  // namespace

// ============================================================================
// SYCL Kernel Functor Implementation
// ============================================================================

////////////////////////////////////////////////////////////////////////////////
// JaggedIndexSelect2dKernel::operator() - Device Kernel
////////////////////////////////////////////////////////////////////////////////
//
// CUDA SOURCE MAPPING:
//   CUDA Kernel: jagged_index_select_2d_kernel
//   CUDA File: fbgemm_gpu/src/jagged_tensor_ops/jagged_index_select_2d_forward.cu
//
// DESCRIPTION:
//   Copies sequences from the input jagged tensor into the output tensor
//   according to the indices tensor. A group of local dimension 1 (the fastest
//   varying one) lanes copies one dense output row, and the work-group holds
//   several such groups, so rows narrower than the work-group do not leave
//   lanes idle. Every lane of a group searches for the source sequence
//   itself (the lanes read the same address), so there is no work-group
//   barrier per row. The rows are covered by a grid-stride loop.
//
////////////////////////////////////////////////////////////////////////////////
template <typename index_t, typename offset_t, typename scalar_t>
void JaggedIndexSelect2dKernel<index_t, offset_t, scalar_t>::operator()(
    sycl::nd_item<2> item) const {
    const int64_t rows_per_group = item.get_local_range(0);
    const int64_t row_stride = item.get_group_range(0) * rows_per_group;
    const int64_t lane = item.get_local_id(1);
    const int64_t lanes = item.get_local_range(1);

    for (offset_t dense_output_offset =
             item.get_group(0) * rows_per_group + item.get_local_id(0);
         dense_output_offset < num_dense_output_rows_;
         dense_output_offset += row_stride) {
        const int index_pos = binary_search_upper_bound(
            output_offsets_,
            static_cast<int>(num_output_rows_),
            dense_output_offset);

        // Compute source/destination row offsets.
        const offset_t prev_offset =
            (index_pos == 0) ? offset_t(0) : output_offsets_[index_pos - 1];
        const offset_t rel_index = dense_output_offset - prev_offset;

        const index_t index = indices_[index_pos];
        const offset_t input_start_offset =
            (index == 0) ? offset_t(0) : input_offsets_[index - 1];
        const offset_t input_offset = input_start_offset + rel_index;

        // Strided copy across columns.
        for (int64_t i = lane; i < num_cols_; i += lanes) {
            output_[dense_output_offset * num_cols_ + i] =
                values_[input_offset * num_cols_ + i];
        }
    }
}

// ============================================================================
// Host Function - XPU Implementation
// ============================================================================

////////////////////////////////////////////////////////////////////////////////
// jagged_index_select_2d_forward_xpu - Host Function
////////////////////////////////////////////////////////////////////////////////
//
// CUDA SOURCE MAPPING:
//   CUDA Function: jagged_index_select_2d_forward_cuda
//   CUDA File: fbgemm_gpu/src/jagged_tensor_ops/jagged_index_select_2d_forward.cu
//
// DESCRIPTION:
//   Validates inputs, allocates the dense output tensor, and dispatches the
//   templated JaggedIndexSelect2dKernel over all standard scalar types plus
//   Half and BFloat16, and over index types. Launches at most 65535
//   work-groups of 256 items, each copying 256 / lanes rows at a time.
//
////////////////////////////////////////////////////////////////////////////////
at::Tensor jagged_index_select_2d_forward_xpu(
    const at::Tensor& values,
    const at::Tensor& indices,
    const at::Tensor& input_offsets,
    const at::Tensor& output_offsets,
    int64_t num_dense_output_rows) {

    TENSORS_ON_SAME_SYCL_XPU_IF_NOT_OPTIONAL(
        values, indices, input_offsets, output_offsets);
    SYCL_DEVICE_GUARD(values);

    TORCH_CHECK(values.dim() == 2, "values must be a 2D tensor");
    TORCH_CHECK(indices.dim() == 1, "indices must be a 1D tensor");
    TORCH_CHECK(input_offsets.dim() == 1, "input_offsets must be a 1D tensor");
    TORCH_CHECK(output_offsets.dim() == 1, "output_offsets must be a 1D tensor");

    const int64_t num_cols = values.size(1);
    const int64_t num_output_rows = indices.size(0);

    auto output =
        at::empty({num_dense_output_rows, num_cols}, values.options());

    if (num_dense_output_rows == 0) {
        return output;
    }

    // The kernel indexes inputs as raw row-major buffers, so materialize
    // contiguous copies for any non-contiguous input to match the CUDA
    // reference (which uses PackedTensorAccessor and honors strides).
    const auto values_contig = values.contiguous();
    const auto indices_contig = indices.contiguous();
    const auto input_offsets_contig = input_offsets.contiguous();
    const auto output_offsets_contig = output_offsets.contiguous();

    // Kernel configuration: rows per work-group x lanes per row. A row gets
    // as many lanes as it has columns, up to 16 for rows of at most 128
    // columns and 32 above that. On an Arc Pro B60, 16 lanes were up to 1.9x
    // faster than 32 at 32 to 128 columns, and 1.1 to 1.5x slower from 256.
    const int64_t max_lanes = num_cols <= 128 ? 16 : 32;
    int64_t default_lanes = 1;
    while (default_lanes < max_lanes && default_lanes < num_cols) {
        default_lanes *= 2;
    }
    const auto work_group = xpu_work_group_size<2>(
        "JAGGED_INDEX_SELECT", {256 / default_lanes, default_lanes});
    const int64_t rows_per_group = work_group[0];
    const int64_t lanes = work_group[1];
    const int64_t num_groups = std::min(
        static_cast<int64_t>(65535), div_round_up(num_dense_output_rows, rows_per_group));

    sycl::queue& queue = c10::xpu::getCurrentXPUStream().queue();

    AT_DISPATCH_ALL_TYPES_AND2(
        at::kHalf, at::kBFloat16,
        values.scalar_type(), "jagged_index_select_2d_forward_xpu", [&] {
            AT_DISPATCH_INDEX_TYPES(
                indices.scalar_type(),
                "jagged_index_select_2d_forward_xpu_indices",
                [&] {
                    using offset_t = int64_t;

                    queue.submit([&](sycl::handler& cgh) {
                        cgh.parallel_for<
                            JaggedIndexSelect2dKernel<index_t, offset_t, scalar_t>>(
                            sycl::nd_range<2>(
                                sycl::range<2>(num_groups * rows_per_group, lanes),
                                sycl::range<2>(rows_per_group, lanes)),
                            JaggedIndexSelect2dKernel<index_t, offset_t, scalar_t>(
                                output.data_ptr<scalar_t>(),
                                values_contig.data_ptr<scalar_t>(),
                                indices_contig.data_ptr<index_t>(),
                                input_offsets_contig.data_ptr<offset_t>(),
                                output_offsets_contig.data_ptr<offset_t>(),
                                num_dense_output_rows,
                                num_output_rows,
                                num_cols));
                    });
                });
        });

    return output;
}

/**
 * Register XPU implementation with PyTorch dispatch system.
 *
 * Binds the SYCL/XPU implementation to the operator schema defined in
 * ops_registry.cpp. When an XPU tensor is passed to the operator, this
 * implementation is invoked.
 */
TORCH_LIBRARY_IMPL(fbgemm, XPU, m) {
    m.impl(
        "jagged_index_select_2d_forward",
        &jagged_index_select_2d_forward_xpu);
}

}  // namespace fbgemm_xpu
