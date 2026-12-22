/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// The CUDA and ROCm backends are built from the same sources (a build has one of them), and so
// are their tests (Cuda*Test.cpp) and benchmarks. This header gives them the device backend of
// the build:
// - BASPACHO_TESTING_DEVICE is defined if there is one (so `DevMirror` is available);
// - `deviceOps()`, `kDeviceBackend`, and its name in lower case (labels) and as it is written;
// - the names of the test suites, eg. DEVICE_SUITE(Factor) is CudaFactor or RocmFactor.

#include "baspacho/baspacho/Solver.h"

#if defined(BASPACHO_USE_ROCM)

#include "baspacho/baspacho/RocmDefs.h"
#define BASPACHO_TESTING_DEVICE
#define DEVICE_SUITE(name) Rocm##name
#define BATCHED_DEVICE_SUITE(name) BatchedRocm##name

namespace BaSpaCho::testing_utils {
static constexpr BackendType kDeviceBackend = BackendRocm;
static constexpr const char* kDeviceLabel = "rocm";
static constexpr const char* kDeviceName = "ROCm";
inline OpsPtr deviceOps() { return rocmOps(); }
inline bool deviceAvailable() { return rocmDeviceAvailable(); }
}  // namespace BaSpaCho::testing_utils

#elif defined(BASPACHO_USE_CUBLAS)

#include "baspacho/baspacho/CudaDefs.h"
#define BASPACHO_TESTING_DEVICE
#define DEVICE_SUITE(name) Cuda##name
#define BATCHED_DEVICE_SUITE(name) BatchedCuda##name

namespace BaSpaCho::testing_utils {
static constexpr BackendType kDeviceBackend = BackendCuda;
static constexpr const char* kDeviceLabel = "cuda";
static constexpr const char* kDeviceName = "CUDA";
inline OpsPtr deviceOps() { return cudaOps(); }
inline bool deviceAvailable() { return cudaDeviceAvailable(); }
}  // namespace BaSpaCho::testing_utils

#endif
