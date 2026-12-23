/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Dense operations of the ROCm backend (AMD GPUs): the Cholesky of a block, the triangular solves
// with it and the products `A^T * B` and `A * B^T`, each with the implementation which is the
// fastest for its size on the device (see RocmOptions.h):
// * by the host, in place, for the small blocks of the devices whose memory the host can access
// * by hipSOLVER/hipBLAS (rocSOLVER/rocBLAS)
// * by recursion on two parts of the block, with almost all the work in products computed by
//   hipBLASLt where that is the faster library
// Internal to the backend (MatOpsCuda.cu) and its benchmarks.

#ifndef BASPACHO_USE_ROCM
#error "RocmDense.h needs a build with ROCm support (cmake -DBASPACHO_USE_ROCM=1)"
#endif

#include <memory>
#include <string>
#include "baspacho/baspacho/CudaDefs.h"
#include "baspacho/baspacho/RocmOptions.h"

namespace BaSpaCho {

// The current device, examined once
struct RocmDeviceTraits {
  std::string arch;         // eg. "gfx1151"
  bool integrated = false;  // shares the memory of the system
  // the host reads what the device writes to device memory and the reverse (tested)
  bool hostMemory = false;
};

const RocmDeviceTraits& rocmDeviceTraits();

// true if the library was built with BLAS/LAPACK: the operations of the host are theirs, and
// the ones of Eigen (slower on large blocks) otherwise
bool rocmHostBlasAvailable();

// true if the library was built with hipBLASLt
bool rocmHipblasltAvailable();

class RocmHipblasLt;  // the hipBLASLt handle and plans, created at the first use

// The matrices are column-major, the triangular ones upper (ie. lower in the row-major layout of
// the factor data). The operations are queued on the default stream, as the ones of hipBLAS;
// the ones computed by the host wait for the stream first.
class RocmDense {
 public:
  // the handles are not owned, and must outlive this
  RocmDense(hipblasHandle_t blasH, hipsolverDnHandle_t solverH);
  ~RocmDense();
  RocmDense(const RocmDense&) = delete;
  RocmDense& operator=(const RocmDense&) = delete;

  // Cholesky U^T U of the n x n block at `a` (upper triangle read and written). Where the
  // update of a leaf is a product, it also writes the other triangle of the block, which has no
  // defined content after this. A block which is not positive definite is filled with NaN.
  template <typename T>
  void potrf(int64_t n, T* a, int64_t lda);

  // B (n x k) <- U^-T B, U the upper triangle of the n x n block at `u`
  template <typename T>
  void trsm(int64_t n, int64_t k, const T* u, int64_t ldu, T* b, int64_t ldb);

  // C (m x n) <- beta C + alpha A^T B, A: k x m, B: k x n
  template <typename T>
  void gemm(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda, const T* b,
            int64_t ldb, T beta, T* c, int64_t ldc);

  // the two operations of the backward solve, with the same sizes for the host:
  // B (n x k) <- U^-1 B
  template <typename T>
  void trsmN(int64_t n, int64_t k, const T* u, int64_t ldu, T* b, int64_t ldb);

  // C (m x n) <- beta C + alpha A B^T, A: m x k, B: n x k
  template <typename T>
  void gemmNT(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda, const T* b,
              int64_t ldb, T beta, T* c, int64_t ldc);

  template <typename T>
  const RocmDenseConfig& config() const {
    return cfg[sizeof(T) == sizeof(double) ? 1 : 0];
  }

  // the three operations again, on the device (the host is at most given the leaves of the
  // Cholesky, see RocmDenseTuning): what the operations above use from the sizes of the tuning
  template <typename T>
  void devicePotrf(int64_t n, T* a, int64_t lda);
  template <typename T>
  void deviceTrsm(int64_t n, int64_t k, const T* u, int64_t ldu, T* b, int64_t ldb);
  template <typename T>
  void deviceGemm(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda, const T* b,
                  int64_t ldb, T beta, T* c, int64_t ldc);

 private:
  template <typename T>
  bool potrfRec(int64_t n, T* a, int64_t lda);
  template <typename T>
  void syrkRec(int64_t n, int64_t k, const T* a, int64_t lda, T* c, int64_t ldc);
  template <typename T>
  void solverPotrf(int64_t n, T* a, int64_t lda);  // info left in devInfo

  hipblasHandle_t blasH;
  hipsolverDnHandle_t solverH;
  RocmDenseConfig cfg[2];  // float, double
  std::unique_ptr<RocmHipblasLt> lt;
  DevMirror<char> devWork;
  DevMirror<int> devInfo;
};

}  // end namespace BaSpaCho
