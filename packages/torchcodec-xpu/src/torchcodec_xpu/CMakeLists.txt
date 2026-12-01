# Copyright (c) 2025 Dmitry Rogozhkin.
# Copyright (c) 2026 Intel Corporation. All Rights Reserved.

cmake_minimum_required(VERSION 3.18)
project(${SKBUILD_PROJECT_NAME})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 REQUIRED)
find_package(Torch REQUIRED)
find_package(TorchCodec REQUIRED)
find_package(Python3 COMPONENTS Development)

if(DEFINED TORCHCODEC_XPU_DISABLE_COMPILE_WARNING_AS_ERROR AND TORCHCODEC_XPU_DISABLE_COMPILE_WARNING_AS_ERROR)
    set(TORCHCODEC_XPU_WERROR_OPTION "")
else()
    if (WIN32)
        # TODO set warnings as errors on Windows as well.
        # set(TORCHCODEC_XPU_WERROR_OPTION "/WX")
    else()
        set(TORCHCODEC_XPU_WERROR_OPTION "-Werror")
    endif()
endif()

if (WIN32)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4 ${TORCHCODEC_XPU_WERROR_OPTION} ${TORCH_CXX_FLAGS}")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -pedantic ${TORCHCODEC_XPU_WERROR_OPTION} ${TORCH_CXX_FLAGS}")
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(L0 REQUIRED IMPORTED_TARGET level-zero)
pkg_check_modules(LIBVA REQUIRED IMPORTED_TARGET libva)

if (NOT "$ENV{TORCH_XPU_ARCH_LIST}" STREQUAL "")
    set(TORCH_XPU_ARCH_LIST "$ENV{TORCH_XPU_ARCH_LIST}")
else()
    execute_process(
        COMMAND python3 -c "import torch; print(','.join(torch.xpu.get_arch_list()))"
        OUTPUT_VARIABLE TORCH_XPU_ARCH_LIST
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE PYTHON_RESULT
    )

    if(NOT PYTHON_RESULT EQUAL 0)
        message(WARNING "Failed to retrieve torch.xpu.get_arch_list()")
    endif()
endif()

message(STATUS "Building for the following XPU architectures: ${TORCH_XPU_ARCH_LIST}")

if (TORCH_XPU_ARCH_LIST)
    # AOT (spir64_gen) + JIT (spir64)
    set(SYCL_TARGETS -fsycl-targets=spir64_gen,spir64)
    set(SYCL_DEVICE_LIST -Xs "-device ${TORCH_XPU_ARCH_LIST} -options -cl-poison-unsupported-fp64-kernels")
else()
    # JIT (spir64)
    set(SYCL_TARGETS -fsycl-targets=spir64)
    set(SYCL_DEVICE_LIST )
endif()

function(make_torchcodec_xpu_libraries torchcodec_variant)
    set(libname "xpu_ops${torchcodec_variant}")
    set(sources
        ColorConversionKernel.cpp
        VaDmaBufExport.cpp
        XpuDeviceInterface.cpp)

    if($ENV{CXX} MATCHES "icpx")
        set (WITH_SYCL_KERNELS ON)
        message(STATUS "Intel compiler in use, Sycl support enabled")
    else()
        set (WITH_SYCL_KERNELS OFF)
        message(STATUS "Non-Intel compiler in use, Sycl support disabled")
    endif()

    python_add_library(${libname} MODULE WITH_SOABI ${sources})
    # Avoid adding the "lib" prefix which we already add explicitly.
    set_target_properties(${libname} PROPERTIES PREFIX "")
    set_target_properties(${libname} PROPERTIES CXX_STANDARD 20)
    target_include_directories(${libname}
        PRIVATE
        "${Python3_INCLUDE_DIRS}"
    )
    target_link_libraries(${libname} PRIVATE
      ${TORCH_LIBRARIES}
      torchcodec::core${torchcodec_variant}
      torchcodec::ffmpeg${torchcodec_variant}
      PkgConfig::LIBVA
      PkgConfig::L0
    )

    if(WITH_SYCL_KERNELS)
        target_compile_definitions(${libname} PRIVATE WITH_SYCL_KERNELS=1)
        target_compile_options(${libname} PRIVATE -fsycl ${SYCL_TARGETS})
        target_link_options(${libname} PRIVATE -fsycl ${SYCL_TARGETS} ${SYCL_DEVICE_LIST} --offload-compress)
    endif()

    install(
        TARGETS ${libname}
	DESTINATION ${SKBUILD_PROJECT_NAME}
    )
endfunction()

foreach(variant IN LISTS TORCHCODEC_VARIANTS)
    make_torchcodec_xpu_libraries(${variant})
endforeach()
