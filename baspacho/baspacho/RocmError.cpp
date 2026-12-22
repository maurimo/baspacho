/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// names of the hipBLAS and hipSOLVER errors: the ROCm counterpart of CublasError.cpp (in the ROCm
// build the types in the declarations of CudaDefs.h are the ones of hipBLAS and hipSOLVER)

#include "baspacho/baspacho/CudaDefs.h"

namespace BaSpaCho {

const char* cublasGetErrorEnum(hipblasStatus_t error) { return hipblasStatusToString(error); }

const char* cusolverGetErrorEnum(hipsolverStatus_t error) {
  switch (error) {
    case HIPSOLVER_STATUS_SUCCESS:
      return "HIPSOLVER_STATUS_SUCCESS";
    case HIPSOLVER_STATUS_NOT_INITIALIZED:
      return "HIPSOLVER_STATUS_NOT_INITIALIZED";
    case HIPSOLVER_STATUS_ALLOC_FAILED:
      return "HIPSOLVER_STATUS_ALLOC_FAILED";
    case HIPSOLVER_STATUS_INVALID_VALUE:
      return "HIPSOLVER_STATUS_INVALID_VALUE";
    case HIPSOLVER_STATUS_MAPPING_ERROR:
      return "HIPSOLVER_STATUS_MAPPING_ERROR";
    case HIPSOLVER_STATUS_EXECUTION_FAILED:
      return "HIPSOLVER_STATUS_EXECUTION_FAILED";
    case HIPSOLVER_STATUS_INTERNAL_ERROR:
      return "HIPSOLVER_STATUS_INTERNAL_ERROR";
    case HIPSOLVER_STATUS_NOT_SUPPORTED:
      return "HIPSOLVER_STATUS_NOT_SUPPORTED";
    case HIPSOLVER_STATUS_ARCH_MISMATCH:
      return "HIPSOLVER_STATUS_ARCH_MISMATCH";
    case HIPSOLVER_STATUS_HANDLE_IS_NULLPTR:
      return "HIPSOLVER_STATUS_HANDLE_IS_NULLPTR";
    case HIPSOLVER_STATUS_INVALID_ENUM:
      return "HIPSOLVER_STATUS_INVALID_ENUM";
    case HIPSOLVER_STATUS_ZERO_PIVOT:
      return "HIPSOLVER_STATUS_ZERO_PIVOT";
    case HIPSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED:
      return "HIPSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
    default:
      return "HIPSOLVER_STATUS_UNKNOWN";
  }
}

}  // end namespace BaSpaCho
