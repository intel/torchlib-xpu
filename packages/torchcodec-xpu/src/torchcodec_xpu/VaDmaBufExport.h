// Copyright (c) 2026 Intel Corporation. All Rights Reserved.

#pragma once

#include <cstdint>

#include <level_zero/ze_api.h>
#include <va/va.h>
#include <va/va_drmcommon.h>

namespace facebook::torchcodec::xpu {

// RAII wrapper around the DMA-BUF fds exported by vaExportSurfaceHandle().
//
// Every fd still held by the wrapper is closed on destruction, so the fds do
// not leak when an error is raised (e.g. by TORCH_CHECK) after the export.
//
// import_to_l0() imports an exported object into Level Zero as device USM
// memory. Starting with L0 1.15 the driver takes ownership of the fd on
// a successful import (see l0DriverOwnsImportedFd()); older drivers do not.
// The driver never takes ownership if the import fails. Hence:
//   * on success, the fd is either handed over to the driver or closed right
//     away, and in both cases is no longer held by the wrapper;
//   * on failure, the fd stays with the wrapper and is closed on destruction.
class VaDmaBufExport {
 public:
  VaDmaBufExport(VADisplay display, VASurfaceID surface, uint32_t flags);
  ~VaDmaBufExport();

  VaDmaBufExport(const VaDmaBufExport&) = delete;
  VaDmaBufExport& operator=(const VaDmaBufExport&) = delete;
  VaDmaBufExport(VaDmaBufExport&&) = delete;
  VaDmaBufExport& operator=(VaDmaBufExport&&) = delete;

  const VADRMPRIMESurfaceDescriptor& desc() const {
    return desc_;
  }

  // Imports the DMA-BUF object at `index` into Level Zero, makes it resident
  // on `ze_device` and returns the USM pointer. The caller owns the returned
  // memory and must release it with zeMemFree().
  void* import_to_l0(
      ze_context_handle_t ze_context,
      ze_device_handle_t ze_device,
      bool l0_owns_fd,
      uint32_t index = 0);

 private:
  uint32_t num_objects() const;

  VADRMPRIMESurfaceDescriptor desc_{};
};

} // namespace facebook::torchcodec::xpu
