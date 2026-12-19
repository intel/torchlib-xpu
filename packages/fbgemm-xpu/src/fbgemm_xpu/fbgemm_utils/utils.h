/*
 * Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
 * Copyright (c) 2026 Intel Corporation. All Rights Reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <c10/xpu/XPUStream.h>

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/macros/Macros.h>
#include <sycl/sycl.hpp>

namespace fbgemm_xpu {

constexpr int kVecWidth = 4;
constexpr size_t kThreadGroupSize = 32;
constexpr int32_t kCacheLocationMissing = -1;
constexpr size_t kMaxThreads = 1024;
constexpr size_t kForwardMaxThreads = 512;
constexpr size_t kBackwardMaxThreads = 512;

using overflow_safe_int_t = int64_t;

// These values are adjusted in backward based on B and T
constexpr int kDefaultInfoNumBits = 32;
constexpr int kDefaultInfoBNumBits = 26;
constexpr uint32_t kDefaultInfoBMask = (1u << kDefaultInfoBNumBits) - 1;
constexpr uint32_t kMaxT =
    (1u << (kDefaultInfoNumBits - kDefaultInfoBNumBits)) - 1;
constexpr uint32_t kMaxB = (1u << kDefaultInfoBNumBits) - 1;

enum class SparseType : uint8_t {
  FP32 = 0,
  FP16 = 1,
  INT8 = 2,
  INT4 = 3,
  INT2 = 4,
  BF16 = 5,
  FP8 = 6,
  INVALID = 7,
  MX4 = 8,
  NFP8 = 9,
};

// SYCL atomic add (equivalent to CUDA atomicAdd)
template <typename T>
inline T xpuAtomicAdd(T* address, T val) {
  sycl::atomic_ref<
      T,
      sycl::memory_order::relaxed,
      sycl::memory_scope::device,
      sycl::access::address_space::global_space>
      atomic_val(*address);
  return atomic_val.fetch_add(val);
}

template <typename T>
inline T div_round_up(T numerator, T denominator) {
    return (numerator + denominator - 1) / denominator;
}

inline at::ScalarType getScalarType(SparseType dtype) {
  switch (dtype) {
    case SparseType::FP32:
      return at::kFloat;
    case SparseType::FP16:
      return at::kHalf;
    case SparseType::INT8:
      return at::kByte;
    case SparseType::BF16:
      return at::kBFloat16;
    case SparseType::INT4:
      return at::kQUInt4x2;
    case SparseType::INT2:
      return at::kQUInt2x4;
    case SparseType::NFP8:
      return at::kFloat8_e4m3fn;
    default:
      return at::ScalarType::Undefined;
  }
};

enum class PoolingMode : uint8_t { SUM = 0, MEAN = 1, NONE = 2 };

// Keep in sync with EmbeddingLocation in split_table_batched_embeddings_ops.py
enum class PlacementType : uint8_t {
  DEVICE = 0,
  MANAGED = 1,
  MANAGED_CACHING = 2,
  HOST = 3,
};

std::tuple<int32_t, uint32_t> adjust_info_B_num_bits(int32_t B, int32_t T);


// PhiloxXpuState is not available in PyTorch 2.8
// Use native PhiloxState in future implementations
struct PhiloxXpuState {
    uint64_t seed = 0;
    uint64_t offset = 0;
};

using fint32 = union fint32 {
  uint32_t I;
  float F;
};

// Not shipped in PyTorch's installed XPU headers; query it directly here.
static inline int64_t syclDeviceMaxWorkGroupSize(
    at::DeviceIndex dev_id = c10::xpu::current_device()) {
  auto* dev_prop = at::xpu::getDeviceProperties(dev_id);
  return dev_prop->max_work_group_size;
}

/**
 * @brief Default {segments, lanes} work-group shape of the permute data kernels
 *
 * A segment is copied by one group of lanes, so the lanes should match the
 * segment length: about half the mean length rounded down to a power of two,
 * from 16 (below that most lanes idle) to 256 (the work-group size, which also
 * gives few long segments one work-group each). The work-group holds 256 / lanes
 * segments. Chosen from a sweep of 12 shapes on an Arc Pro B60.
 */
inline std::array<int64_t, 2> permute_data_default_geometry(
    int64_t total_elements,
    int64_t num_segments) {
  const int64_t mean_length = total_elements / std::max<int64_t>(num_segments, 1);
  int64_t lanes = 16;
  while (lanes < 256 && lanes * 2 <= mean_length) {
    lanes *= 2;
  }
  return {256 / lanes, lanes};
}

/**
 * @brief Default {rows, lanes} work-group shape of reorder_batched_ad_lengths
 *
 * Each row copies `ads_per_batch` elements with one lane per element, so the
 * lanes follow that count and the 256 work-items are split into as many rows.
 * Up to 512 rows are too short to matter and keep the original 32x32. Chosen
 * from a sweep of 106 shapes on an Arc Pro B60.
 */
inline std::array<int64_t, 2> reorder_lengths_default_geometry(
    int64_t num_rows,
    int64_t ads_per_batch) {
  if (num_rows <= 512) {
    return {32, 32};
  }
  const int64_t lanes = ads_per_batch <= 1 ? 1 : ads_per_batch <= 4 ? 2 : ads_per_batch <= 16 ? 4 : 8;
  return {256 / lanes, lanes};
}

/**
 * @brief Default {rows, lanes} work-group shape of the kernels that copy one
 * segment per row (reorder_batched_ad_indices, expand_into_jagged_permute)
 *
 * Many short segments want many rows per work-group so that few lanes idle;
 * long segments want few rows with wide lanes, and a few long rows want the
 * widest work-group. Between about 512 and 4096 elements, wide lanes lose on
 * many rows, so a moderate 4x32 is used. Chosen from sweeps of 86 and 28 shapes on an
 * Arc Pro B60.
 */
inline std::array<int64_t, 2> segment_copy_default_geometry(
    int64_t num_rows,
    int64_t mean_length) {
  if (num_rows <= 512) {
    return mean_length < 1024 ? std::array<int64_t, 2>{8, 32}
                              : std::array<int64_t, 2>{1, 256};
  }
  if (mean_length <= 1) return {256, 1};
  if (mean_length <= 4) return {128, 2};
  if (mean_length <= 64) return {32, 8};
  if (mean_length <= 512) return {8, 32};
  if (mean_length <= 4096) return {4, 32};
  return {1, 128};
}

/**
 * @brief Work-group size of a launch site, overridable for size sweeps
 *
 * FBGEMM_XPU_WG_<site> replaces the site's work-group size without a rebuild:
 * "N" for a site with one overridable dimension, "N0xN1" for two, in
 * nd_range order. Unset or empty keeps `defaults`. The variable is parsed
 * once per site and process, and an invalid value raises an error rather
 * than falling back to the default. The package README lists the sites.
 *
 * @param site Site name, the suffix of the environment variable
 * @param defaults The site's work-group size when the variable is unset
 * @param fixed Product of the launch's other local dimensions, which the
 *     variable does not change; only used to check the total size against the
 *     device's maximum work-group size
 * @param multiple_of Required divisor of every overridden dimension, for
 *     kernels that build fixed-width lane groups from local ids
 * @return The work-group size to launch with
 */
template <size_t N>
inline std::array<int64_t, N> xpu_work_group_size(
    const char* site,
    const std::array<int64_t, N>& defaults,
    int64_t fixed = 1,
    int64_t multiple_of = 1) {
  static std::mutex mutex;
  static std::unordered_map<std::string, std::optional<std::array<int64_t, N>>>
      parsed;
  const std::string name = std::string("FBGEMM_XPU_WG_") + site;

  std::optional<std::array<int64_t, N>> value;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = parsed.find(name);
    if (it == parsed.end()) {
      const char* raw = std::getenv(name.c_str());
      if (raw != nullptr && raw[0] != '\0') {
        const std::string text(raw);
        std::array<int64_t, N> dims{};
        size_t start = 0;
        for (size_t d = 0; d < N; ++d) {
          const size_t end = d + 1 < N ? text.find('x', start) : text.size();
          const std::string part =
              end == std::string::npos ? "" : text.substr(start, end - start);
          TORCH_CHECK(
              !part.empty() &&
                  part.find_first_not_of("0123456789") == std::string::npos &&
                  part.size() <= 9,
              name, " must be ", N == 1 ? "N" : "N0xN1",
              " with positive integers, got '", text, "'");
          dims[d] = std::stoll(part);
          start = end + 1;
        }
        value = dims;
      }
      it = parsed.emplace(name, value).first;
    }
    value = it->second;
  }
  if (!value.has_value()) {
    return defaults;
  }

  int64_t total = fixed;
  for (const int64_t dim : *value) {
    TORCH_CHECK(dim > 0, name, " dimensions must be positive");
    TORCH_CHECK(
        dim % multiple_of == 0, name, " dimensions must be multiples of ",
        multiple_of, " for this launch site");
    total *= dim;
  }
  TORCH_CHECK(
      total <= syclDeviceMaxWorkGroupSize(), name, " gives a work-group of ",
      total, " work-items, above the device's maximum of ",
      syclDeviceMaxWorkGroupSize());
  return *value;
}

// ============================================================================
// Block Count Calculation Utilities (from fbgemm_utils.h/sycl)
// ============================================================================

/**
 * @brief Calculate the number of SYCL work-groups (blocks) needed
 *
 * Base function for calculating block count with overflow protection.
 *
 * @param num_items Total number of items to process
 * @param threads_per_block Number of work-items per work-group
 * @return Number of work-groups needed (capped at max_blocks)
 */
inline uint32_t xpu_calc_xblock_count_base(int64_t num_items, int64_t threads_per_block) {
  TORCH_CHECK(
      threads_per_block <= syclDeviceMaxWorkGroupSize(),
      "Number of threads must be <= ",
      syclDeviceMaxWorkGroupSize(),
      " (the device's maximum work-group size), got ",
      threads_per_block);
  constexpr uint64_t max_blocks = 2147483647;
  const auto u_num_items = static_cast<uint64_t>(num_items);
  const auto u_threads = static_cast<uint64_t>(threads_per_block);
  // Overflow safe variant of (a + b - 1) / b
  const uint64_t blocks =
      u_num_items / u_threads + (u_num_items % u_threads != 0);
  return static_cast<uint32_t>(std::min(blocks, max_blocks));
}

/**
 * @brief Calculate the number of SYCL work-groups (blocks) needed
 *
 * Validates input and calls xpu_calc_xblock_count_base.
 *
 * @param num_items Total number of items to process (must be >= 0)
 * @param threads_per_block Number of work-items per work-group
 * @return Number of work-groups needed
 */
inline uint32_t xpu_calc_xblock_count(int64_t num_items, int64_t threads_per_block) {
  TORCH_CHECK(
      num_items >= 0,
      "When calculating block counts, the number of items must be positive!");
  return xpu_calc_xblock_count_base(num_items, threads_per_block);
}

inline int64_t div_round_up(int64_t numerator, int64_t denominator) {
    return (numerator + denominator - 1) / denominator;
}

inline int64_t round_down(int64_t value, int64_t multiple) {
    return (value / multiple) * multiple;
}

/**
 * @brief Cap a work-group count so a launch's flattened work-item count fits
 * in an `int`.
 *
 * DPC++ assumes by default (`-fsycl-id-queries-fit-in-int`) that the total
 * number of work-items in a submission fits in a 32-bit `int`; `queue::submit`
 * throws once that product exceeds INT32_MAX. This mirrors upstream FBGEMM's
 * `utils::cuda::cap_grid_dim_x`, used there to stay under HIP's analogous
 * 2^32 launch-size limit.
 *
 * Callers MUST pair this with a grid-stride loop in the kernel so every
 * logical unit of work in [0, num_groups) is still covered by the
 * (possibly smaller) capped launch.
 *
 * @param num_groups Requested number of work-groups along one dimension
 * @param threads_per_group Total work-items per work-group across all
 *     dimensions of the launch (e.g. local_dim0 * local_dim1)
 * @return Number of work-groups to actually launch (<= num_groups)
 */
inline uint32_t xpu_cap_grid_dim_x(int64_t num_groups, int64_t threads_per_group) {
  TORCH_CHECK(num_groups >= 0, "num_groups must be non-negative");
  TORCH_CHECK(threads_per_group > 0, "threads_per_group must be positive");
  constexpr int64_t kIntMax = std::numeric_limits<int32_t>::max();
  const int64_t max_groups = std::max<int64_t>(1, kIntMax / threads_per_group);
  return static_cast<uint32_t>(std::min(num_groups, max_groups));
}

class FixedDivisor {
 public:
  explicit FixedDivisor(const int32_t d) : d_(d) {
    CalcSignedMagic();
  }

  /// Calculates `q = n / d`.
  int32_t Div(const int32_t n) const {
    // In lieu of a mulhi instruction being available, perform the
    // work in uint64
    return (int32_t)((magic_ * (uint64_t)n) >> shift_);
  }

  /// Calculates `r = n % d`.
  int32_t Mod(const int32_t n) const {
    return n - d_ * Div(n);
  }

  /// Calculates `q = n / d` and `r = n % d` together.
  void DivMod(const int32_t n, int32_t* q, int32_t* r) const {
    *q = Div(n);
    *r = n - d_ * *q;
  }
  int32_t D() const {
    return d_;
  }

 private:
  // Calculates magic multiplicative value and shift amount for calculating `q =
  // n / d` for signed 32-bit integers.
  // Implementation taken from Hacker's Delight section 10.
  void CalcSignedMagic() {
    if (d_ == 1) {
      magic_ = UINT64_C(0x1) << 32;
      shift_ = 32;
      return;
    }

    const uint32_t two31 = UINT32_C(0x80000000);
    const uint32_t ad = std::abs(d_);
    const uint32_t t = two31 + ((uint32_t)d_ >> 31);
    const uint32_t anc = t - 1 - t % ad; // Absolute value of nc.
    uint32_t p = 31; // Init. p.
    uint32_t q1 = two31 / anc; // Init. q1 = 2**p/|nc|.
    uint32_t r1 = two31 - q1 * anc; // Init. r1 = rem(2**p, |nc|).
    uint32_t q2 = two31 / ad; // Init. q2 = 2**p/|d|.
    uint32_t r2 = two31 - q2 * ad; // Init. r2 = rem(2**p, |d|).
    uint32_t delta = 0;
    do {
      ++p;
      q1 <<= 1; // Update q1 = 2**p/|nc|.
      r1 <<= 1; // Update r1 = rem(2**p, |nc|).
      if (r1 >= anc) { // (Must be an unsigned comparison here).
        ++q1;
        r1 -= anc;
      }
      q2 <<= 1; // Update q2 = 2**p/|d|.
      r2 <<= 1; // Update r2 = rem(2**p, |d|).
      if (r2 >= ad) { // (Must be an unsigned comparison here).
        ++q2;
        r2 -= ad;
      }
      delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0));
    int32_t magic = q2 + 1;
    if (d_ < 0) {
      magic = -magic;
    }
    shift_ = p;
    magic_ = (uint64_t)(uint32_t)magic;
  }
  int32_t d_ = 1;
  uint64_t magic_;
  int shift_;
};


// Based on the empirical study, max grid size that is 64x larger than the
// number of compute units gives good performance across the board
constexpr int32_t kMaxWorkGroupsFactor = 64;

inline int32_t get_max_work_groups_() {
  auto device = c10::xpu::getCurrentXPUStream().queue().get_device();
  return kMaxWorkGroupsFactor *
      device.get_info<sycl::info::device::max_compute_units>();
}

#define SYCL_DEVICE_GUARD(TENSOR)          \
  c10::OptionalDeviceGuard device_guard;  \
  device_guard.reset_device(TENSOR.device())

#ifdef FBGEMM_USE_SUBWARP_SHUFFLE
#define DISPATCH_OPTIMAL_KERNEL(MAX_D, ...)                                   \
  [&] {                                                                       \
    if (MAX_D <= 32) {                               \
             [[ maybe_unused ]] const int max_vecs_per_thread =               \
               1;                                      \
             constexpr int kFixedMaxVecsPerThread = 1; \
             [[ maybe_unused ]] constexpr int kThreadGroupSize =              \
               8;                                            \
             [[ maybe_unused ]] constexpr bool kUseVecBlocking =              \
               false;                                             \
             return __VA_ARGS__();                                            \
           }                                                                  \
        if (MAX_D <= 64) {                               \
             [[ maybe_unused ]] const int max_vecs_per_thread =               \
               1;                                      \
             constexpr int kFixedMaxVecsPerThread = 1; \
             [[ maybe_unused ]] constexpr int kThreadGroupSize =              \
               16;                                            \
             [[ maybe_unused ]] constexpr bool kUseVecBlocking =              \
               false;                                             \
             return __VA_ARGS__();                                            \
           }                                                                  \
        if (MAX_D <= 128) {                               \
             [[ maybe_unused ]] const int max_vecs_per_thread =               \
               1;                                      \
             constexpr int kFixedMaxVecsPerThread = 1; \
             [[ maybe_unused ]] constexpr int kThreadGroupSize =              \
               32;                                            \
             [[ maybe_unused ]] constexpr bool kUseVecBlocking =              \
               false;                                             \
             return __VA_ARGS__();                                            \
           }                                                                  \
        if (MAX_D <= 256) {                               \
             [[ maybe_unused ]] const int max_vecs_per_thread =               \
               2;                                      \
             constexpr int kFixedMaxVecsPerThread = 2; \
             [[ maybe_unused ]] constexpr int kThreadGroupSize =              \
               32;                                            \
             [[ maybe_unused ]] constexpr bool kUseVecBlocking =              \
               false;                                             \
             return __VA_ARGS__();                                            \
           }                                                                  \
        if (MAX_D > 256) {                                     \
         [[ maybe_unused ]] const int max_vecs_per_thread =                  \
           (MAX_D + 128 - 1) / 128;                \
         constexpr int kFixedMaxVecsPerThread = 2; \
         [[ maybe_unused ]] constexpr int kThreadGroupSize = fbgemm_xpu::kThreadGroupSize;      \
         [[ maybe_unused ]] constexpr bool kUseVecBlocking = true;           \
         return __VA_ARGS__();                                               \
       }                                                                     \
    }()

#else
#define DISPATCH_OPTIMAL_KERNEL(MAX_D, ...)                                   \
  [&] {                                                                       \
    if (MAX_D <= 128) {                               \
             [[ maybe_unused ]] const int max_vecs_per_thread =               \
               1;                                      \
             constexpr int kFixedMaxVecsPerThread = 1; \
             [[ maybe_unused ]] constexpr int kThreadGroupSize =              \
               32;                                            \
             [[ maybe_unused ]] constexpr bool kUseVecBlocking =              \
               false;                                             \
             return __VA_ARGS__();                                            \
           }                                                                  \
        if (MAX_D <= 256) {                               \
             [[ maybe_unused ]] const int max_vecs_per_thread =               \
               2;                                      \
             constexpr int kFixedMaxVecsPerThread = 2; \
             [[ maybe_unused ]] constexpr int kThreadGroupSize =              \
               32;                                            \
             [[ maybe_unused ]] constexpr bool kUseVecBlocking =              \
               false;                                             \
             return __VA_ARGS__();                                            \
           }                                                                  \
        if (MAX_D > 256) {                                     \
         [[ maybe_unused ]] const int max_vecs_per_thread =                  \
           (MAX_D + 128 - 1) / 128;                \
         constexpr int kFixedMaxVecsPerThread = 2; \
         [[ maybe_unused ]] constexpr int kThreadGroupSize = fbgemm_xpu::kThreadGroupSize;      \
         [[ maybe_unused ]] constexpr bool kUseVecBlocking = true;           \
         return __VA_ARGS__();                                               \
       }                                                                     \
    }()
#endif

inline void validate_local_mem_size(
    sycl::queue& q,
    const int32_t local_mem_bytes) {

  auto device = q.get_device();
  auto max_local_mem = device.get_info<sycl::info::device::local_mem_size>();
  TORCH_CHECK(
      local_mem_bytes <= max_local_mem,
      "Attempted to allocate ",
      local_mem_bytes / 1024,
      " KB of local memory but only ",
      max_local_mem / 1024,
      " KB is available");
}

template<typename func_t>
int32_t compute_num_groups_and_dynamic_smem_bytes(
    int32_t* num_groups,
    const func_t compute_smem_bytes_fn,
    const int32_t used_shared_bytes) {
  int32_t smem_bytes = 0;
  while (
      (smem_bytes = compute_smem_bytes_fn(*num_groups))
      >= used_shared_bytes
  ) {
    *num_groups /= 2;
  }
  TORCH_CHECK_GE(*num_groups, 1);

  return smem_bytes;
}

#define DISPATCH_OPTIMAL_NOBAG_FORWARD_KERNEL(DD_, ...)                     \
    [&] {                                                                       \
        if (DD_ <= 4) {                                                         \
            constexpr int kEmbeddingSize = 4;                                   \
            return __VA_ARGS__();                                               \
        }                                                                       \
        if (DD_ <= 8) {                                                         \
            constexpr int kEmbeddingSize = 8;                                   \
            return __VA_ARGS__();                                               \
        }                                                                       \
        if (DD_ <= 16) {                                                        \
            constexpr int kEmbeddingSize = 16;                                  \
            return __VA_ARGS__();                                               \
        }                                                                       \
        if (DD_ <= 32) {                                                        \
            constexpr int kEmbeddingSize = 32;                                  \
            return __VA_ARGS__();                                               \
        }                                                                       \
        return;                                                                 \
    }()

} // namespace fbgemm_xpu
