/*
 * Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
 * Copyright (c) 2026 Intel Corporation. All Rights Reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

////////////////////////////////////////////////////////////////////////////////
// SYCL PORT MAPPING TO FBGEMM CUDA SOURCE - INT4/INT8 NO-BAG LOOKUP
////////////////////////////////////////////////////////////////////////////////
//
// ORIGINAL CUDA SOURCE:
//   Template:
//     fbgemm_gpu/codegen/inference/
//       embedding_forward_quantized_split_nbit_kernel_template.cu
//   Generated kernels:
//     INT4_split_embedding_nobag_codegen_forward_unweighted_kernel_small_L
//     INT8_split_embedding_nobag_codegen_forward_unweighted_kernel_small_L
//
// KERNEL MAPPING:
//   LookupInt4NobagKernel
//     -> INT4_split_embedding_nobag_codegen_forward_unweighted_kernel_small_L
//   LookupInt8NobagKernel
//     -> INT8_split_embedding_nobag_codegen_forward_unweighted_kernel_small_L
//
// INTENTIONAL XPU SUBSET AND STRUCTURAL DIFFERENCES:
//   - Uses a group of lanes per output row, each lane dequantizing four
//     consecutive columns, rather than the CUDA warp-per-bag vectorized
//     kernel. The embedding dimension is a multiple of four.
//   - Covers every table of its bit rate in one launch: a lane group finds its
//     table by binary search over the tables' first positions, and skips rows
//     of tables of the other bit rate, so a mixed lookup launches twice.
//   - Supports DEVICE placement, unweighted no-bag lookup, prefix FP16
//     scale/bias parameters, and uniform dimensions only.
//   - Uses a capped two-dimensional launch with a grid-stride loop over rows;
//     the lane index is the last, fastest-varying dimension.
//   - Reports negative or physical out-of-storage rows through a device error
//     bitmask instead of a device assertion.
//
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace fbgemm_xpu {

// Table metadata, as packed by the host launcher into one int64 buffer:
// D_offsets [T + 1], weights_offsets [T], weights_tys [T], weights_placements
// [T], offsets [bags + 1], then the rows each table's storage holds [T].
template <typename index_t, typename output_t>
class LookupInt{{ bit_rate }}NobagKernel {
public:
    LookupInt{{ bit_rate }}NobagKernel(
        const uint8_t* weights,
        const int64_t* metadata,
        const index_t* indices,
        output_t* output,
        int64_t tables,
        int64_t bags_per_table,
        int64_t bags,
        int64_t positions,
        int64_t dimension,
        int64_t alignment,
        int32_t* error)
        : weights_(weights),
          starts_(metadata + tables + 1),
          types_(metadata + 2 * tables + 1),
          boundaries_(metadata + 4 * tables + 1),
          storage_rows_(metadata + 4 * tables + 1 + bags + 1),
          indices_(indices),
          output_(output),
          tables_(tables),
          bags_per_table_(bags_per_table),
          positions_(positions),
          dimension_(dimension),
          alignment_(alignment),
          error_(error) {}

    void operator()(const sycl::nd_item<2>& item) const {
        const int64_t lane = item.get_local_id(1);
        const int64_t lanes = item.get_local_range(1);
        const int64_t row_stride =
            int64_t(item.get_group_range(0)) * item.get_local_range(0);
        for (int64_t position = item.get_global_id(0); position < positions_;
             position += row_stride) {
            // The last table whose first position is at or before this one;
            // empty tables share their successor's first position.
            int64_t low = 0;
            int64_t high = tables_ - 1;
            while (low < high) {
                const int64_t middle = (low + high + 1) / 2;
                if (boundaries_[middle * bags_per_table_] <= position) {
                    low = middle;
                } else {
                    high = middle - 1;
                }
            }
            const int64_t table = low;
            if (types_[table] != {{ 3 if bit_rate == 4 else 2 }}) {
                continue;
            }
            const int64_t row_index = indices_[position];
            if (row_index < 0 || row_index >= storage_rows_[table]) {
                if (lane == 0) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>
                        error_ref(*error_);
                    error_ref.fetch_or(row_index < 0 ? 1 : 2);
                }
                continue;
            }
            const int64_t row_bytes = dimension_ / {{ 8 // bit_rate }} + 4;
            const int64_t row_stride_bytes =
                (row_bytes + alignment_ - 1) / alignment_ * alignment_;
            const uint8_t* row = weights_ + starts_[table] + row_index * row_stride_bytes;
            const uint16_t scale_bits = uint16_t(row[0]) | (uint16_t(row[1]) << 8);
            const uint16_t bias_bits = uint16_t(row[2]) | (uint16_t(row[3]) << 8);
            const float scale = static_cast<float>(sycl::bit_cast<sycl::half>(scale_bits));
            const float bias = static_cast<float>(sycl::bit_cast<sycl::half>(bias_bits));
            output_t* out = output_ + position * dimension_;
            for (int64_t group = lane; group < dimension_ / 4; group += lanes) {
                const uint8_t* packed = row + 4 + group * {{ 4 // (8 // bit_rate) }};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int quantized =
                        (packed[j / {{ 8 // bit_rate }}] >> ((j % {{ 8 // bit_rate }}) * {{ bit_rate }})) & {{ (2 ** bit_rate) - 1 }};
                    out[group * 4 + j] =
                        static_cast<output_t>(sycl::fma(static_cast<float>(quantized), scale, bias));
                }
            }
        }
    }

private:
    const uint8_t* weights_;
    const int64_t* starts_;
    const int64_t* types_;
    const int64_t* boundaries_;
    const int64_t* storage_rows_;
    const index_t* indices_;
    output_t* output_;
    int64_t tables_;
    int64_t bags_per_table_;
    int64_t positions_;
    int64_t dimension_;
    int64_t alignment_;
    int32_t* error_;
};

// One launch over every table's positions. `rows_per_group` rows share a
// work-group, `lanes` lanes per row.
template <typename index_t, typename output_t>
void lookup_int{{ bit_rate }}_nobag(
    sycl::queue& queue,
    const uint8_t* weights,
    const int64_t* metadata,
    const index_t* indices,
    output_t* output,
    int64_t tables,
    int64_t bags_per_table,
    int64_t positions,
    int64_t dimension,
    int64_t alignment,
    int32_t* error,
    int64_t rows_per_group,
    int64_t lanes) {
    if (positions == 0) {
        return;
    }
    const int64_t groups = std::min<int64_t>(
        (positions + rows_per_group - 1) / rows_per_group, 4096);
    queue.parallel_for<LookupInt{{ bit_rate }}NobagKernel<index_t, output_t>>(
        sycl::nd_range<2>(
            sycl::range<2>(groups * rows_per_group, lanes),
            sycl::range<2>(rows_per_group, lanes)),
        LookupInt{{ bit_rate }}NobagKernel<index_t, output_t>(
            weights, metadata, indices, output, tables, bags_per_table,
            tables * bags_per_table, positions, dimension, alignment, error));
}

}
