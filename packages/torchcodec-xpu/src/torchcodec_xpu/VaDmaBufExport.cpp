// Copyright (c) 2026 Intel Corporation. All Rights Reserved.

#include "VaDmaBufExport.h"

#include <unistd.h>

#include <algorithm>

#include <c10/util/Exception.h>

namespace facebook::torchcodec::xpu {

VaDmaBufExport::VaDmaBufExport(
    VADisplay display,
    VASurfaceID surface,
    uint32_t flags) {
  VAStatus sts = vaExportSurfaceHandle(
      display, surface, VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2, flags, &desc_);
  TORCH_CHECK(
      sts == VA_STATUS_SUCCESS,
      "vaExportSurfaceHandle failed: ",
      vaErrorStr(sts));
}

VaDmaBufExport::~VaDmaBufExport() {
  for (uint32_t i = 0; i < num_objects(); ++i) {
    if (desc_.objects[i].fd >= 0) {
      close(desc_.objects[i].fd);
    }
  }
}

void* VaDmaBufExport::import_to_l0(
    ze_context_handle_t ze_context,
    ze_device_handle_t ze_device,
    bool l0_owns_fd,
    uint32_t index) {
  TORCH_CHECK(
      index < num_objects(),
      "DMA-BUF object index ", index, " is out of range [0, ",
      num_objects(), ")");
  const int fd = desc_.objects[index].fd;
  TORCH_CHECK(fd >= 0, "DMA-BUF fd for object ", index, " was already released");

  ze_external_memory_import_fd_t import_fd_desc{};
  import_fd_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
  import_fd_desc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
  import_fd_desc.fd = fd;

  ze_device_mem_alloc_desc_t alloc_desc{};
  alloc_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  alloc_desc.pNext = &import_fd_desc;

  void* usm_ptr = nullptr;
  ze_result_t res = zeMemAllocDevice(
      ze_context,
      &alloc_desc,
      desc_.objects[index].size,
      0,
      ze_device,
      &usm_ptr);
  // On failure the driver does not take ownership of the fd: leave it to
  // the destructor to close.
  TORCH_CHECK(
      res == ZE_RESULT_SUCCESS,
      "zeMemAllocDevice failed to import DMA-BUF fd=", fd,
      ", error=", static_cast<int>(res));

  if (!l0_owns_fd) {
    close(fd);
  }
  desc_.objects[index].fd = -1;

  // Work around a compute-runtime race: an import gets its allocation id
  // before the driver publishes it, so a residency scan for a kernel submitted
  // on another thread in between can skip the import for good. Making it
  // resident here binds it by pointer, independent of the scan. No
  // zeContextEvictMemory() is needed: the Level Zero spec says memory is
  // implicitly evicted when freed.
  res = zeContextMakeMemoryResident(
      ze_context, ze_device, usm_ptr, desc_.objects[index].size);
  if (res != ZE_RESULT_SUCCESS) {
    zeMemFree(ze_context, usm_ptr);
    TORCH_CHECK(
        false,
        "zeContextMakeMemoryResident failed for imported DMA-BUF object ",
        index, ", error=", static_cast<int>(res));
  }
  return usm_ptr;
}

uint32_t VaDmaBufExport::num_objects() const {
  constexpr uint32_t max_objects =
      sizeof(desc_.objects) / sizeof(desc_.objects[0]);
  return std::min(desc_.num_objects, max_objects);
}

} // namespace facebook::torchcodec::xpu
