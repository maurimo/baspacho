/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// The tests of the CUDA backend (Cuda*Test.cpp) are also the ones of the ROCm backend, which is
// built from the same sources: this header gives them the backend of the build (`deviceOps()`)
// and the names of their test suites, eg. DEVICE_SUITE(Factor) is CudaFactor or RocmFactor.

#include "baspacho/baspacho/MatOps.h"

#if defined(BASPACHO_USE_ROCM)

#include "baspacho/baspacho/RocmDefs.h"
#define DEVICE_SUITE(name) Rocm##name
#define BATCHED_DEVICE_SUITE(name) BatchedRocm##name
inline BaSpaCho::OpsPtr deviceOps() { return BaSpaCho::rocmOps(); }

#elif defined(BASPACHO_USE_CUBLAS)

#include "baspacho/baspacho/CudaDefs.h"
#define DEVICE_SUITE(name) Cuda##name
#define BATCHED_DEVICE_SUITE(name) BatchedCuda##name
inline BaSpaCho::OpsPtr deviceOps() { return BaSpaCho::cudaOps(); }

#else
#error "tests of the device backends: neither CUDA nor ROCm support is enabled"
#endif
