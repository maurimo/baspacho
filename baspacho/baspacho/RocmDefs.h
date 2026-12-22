/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Device definitions of the ROCm backend (AMD GPUs, BackendRocm): `DevMirror<T>` mirrors an
// std::vector on the GPU (`DevPtrMirror<T>` a batch of them), as with the CUDA backend. The ROCm
// backend is built from the sources of the CUDA one compiled with HIP, and shares its definitions.

#ifndef BASPACHO_USE_ROCM
#error "RocmDefs.h needs a build with ROCm support (cmake -DBASPACHO_USE_ROCM=1)"
#endif

#include "baspacho/baspacho/CudaDefs.h"
