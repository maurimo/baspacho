/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

// Options of the ROCm backend (AMD GPUs, BackendRocm). No ROCm header is needed to include this.

namespace BaSpaCho {

// The sizes at which the dense operations of the ROCm backend change implementation, for one
// scalar type. A negative value stands for the default of the device (see RocmOptions), which is
// what `rocmDenseConfig` returns.
//
// The defaults were measured on one machine (see `defaultTuning` in RocmDense.cpp);
// `rocm_dense_bench -tune` measures the sizes of the host on another. They are not part of the
// computation model (ComputationModel.h), which is fitted with them set.
//
// "Work" is the product of the three sizes of an operation: n * n * k for the triangular solve of
// k columns with a block of size n, m * n * k for the product of a m x k and a k x n matrix.
struct RocmDenseTuning {
  // With device memory which the host reads and writes (RocmOptions::hostMemory): the operations
  // up to these sizes, of the factorization and of the solve, are computed by the host, in
  // place, with its BLAS/LAPACK (or with Eigen in a build without BLAS). A GPU operation has a
  // fixed cost of tens of microseconds, and this is the time of the whole operation on the host
  // for the small blocks which are most of a sparse factorization.
  int64_t hostPotrfMaxSize = -1;  // Cholesky of the blocks up to this size
  double hostTrsmMaxWork = -1;    // triangular solves up to this work
  // ... and, if they have fewer columns than an eighth of the size of the block (as the ones of
  // the solve, with the right-hand sides as columns), only with blocks up to this size: on few
  // columns the BLAS of the host is several times slower per operation
  int64_t hostNarrowTrsmMaxSize = -1;
  double hostGemmMaxWork = -1;  // products up to this work
  // the products of up to this many elements are subtracted from the factor ("assemble"), or
  // from the right-hand sides in the solve, by the host: the columns with small blocks are then
  // computed without launching GPU kernels
  int64_t hostAssembleMaxSize = -1;

  // Cholesky on the device: from this size it is a recursion on two parts of the block, where
  // almost all of the work is in matrix products (gemm); below, it is the one of hipSOLVER.
  int64_t recursivePotrfMinSize = -1;
  // The same for the triangular solve: recursive from this size, the one of hipBLAS below.
  int64_t recursiveTrsmMinSize = -1;
  // The blocks at which the recursions stop. The Cholesky of a leaf is computed by the host if
  // its size is within hostPotrfMaxSize, by hipSOLVER otherwise; the triangular solve with a
  // leaf by hipBLAS, the symmetric update of a leaf by one product (with hipBLASLt) or by
  // hipBLAS (syrk).
  int64_t potrfLeafSize = -1;
  int64_t trsmLeafSize = -1;
  int64_t syrkLeafSize = -1;

  // Products `A^T * B` from this work are computed by hipBLASLt (RocmOptions::hipblaslt)
  double hipblasltMinWork = -1;
};

// Process-wide options of the ROCm backend, read when a solver is created (`rocmOptions()`).
struct RocmOptions {
  enum : int { Auto = -1, Off = 0, On = 1 };

  // The host reads and writes device memory in place, as on the integrated GPUs, where it is the
  // memory of the system: the small dense operations are then computed by the host (see
  // RocmDenseTuning), without copies. Auto: on if the device is integrated and a test at startup
  // confirms it. Only set it to On if all the memory given to the solver is accessible by the
  // host: the solver will otherwise crash.
  // Environment: BASPACHO_ROCM_HOST_MEMORY=0/1
  int hostMemory = Auto;

  // The large products `A^T * B` of the factorization are computed by hipBLASLt instead of
  // hipBLAS (rocBLAS). Auto: on in single precision for the GPUs where it was measured to be faster
  // (gfx1151, Radeon 8060S: 3x), off elsewhere. Needs a build with hipBLASLt.
  // Environment: BASPACHO_ROCM_HIPBLASLT=0/1
  int hipblaslt = Auto;

  // Environment: BASPACHO_ROCM_TUNING, a list as "f.hostPotrfMaxSize=512,d.potrfLeafSize=256"
  // ("f." single precision, "d." double precision, no prefix for both)
  RocmDenseTuning tuningFloat;
  RocmDenseTuning tuningDouble;
};

// The options of the process, initialized from the environment variables above. Changes apply to
// the solvers created afterwards.
RocmOptions& rocmOptions();

// What the options resolve to on the current device, for a scalar type
struct RocmDenseConfig {
  bool hostMemory = false;
  bool hipblaslt = false;
  RocmDenseTuning tuning;
};

RocmDenseConfig rocmDenseConfig(bool doublePrecision);

}  // end namespace BaSpaCho
