/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Compiled with HIP (it has device kernels), in the ROCm build only.

#include "baspacho/baspacho/RocmDense.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <unordered_map>
#include "baspacho/baspacho/DebugMacros.h"

#ifdef BASPACHO_HAVE_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#endif

// the operations of the host: BLAS/LAPACK, or Eigen in a build without them
#ifdef BASPACHO_USE_BLAS
#ifdef BASPACHO_USE_MKL
#include "mkl.h"
#else
#include "baspacho/baspacho/BlasDefs.h"
#endif
#else
#include <Eigen/Dense>
#endif  // BASPACHO_USE_BLAS

#ifdef __linux__
#include <unistd.h>
#endif

namespace BaSpaCho {

using namespace std;

// ---------------------------------------------------------------------------------------------
// options

namespace {

struct TuningField {
  const char* name;
  int64_t RocmDenseTuning::* intField;
  double RocmDenseTuning::* realField;
};

const TuningField kTuningFields[] = {
    {"hostPotrfMaxSize", &RocmDenseTuning::hostPotrfMaxSize, nullptr},
    {"hostTrsmMaxWork", nullptr, &RocmDenseTuning::hostTrsmMaxWork},
    {"hostNarrowTrsmMaxSize", &RocmDenseTuning::hostNarrowTrsmMaxSize, nullptr},
    {"hostGemmMaxWork", nullptr, &RocmDenseTuning::hostGemmMaxWork},
    {"hostAssembleMaxSize", &RocmDenseTuning::hostAssembleMaxSize, nullptr},
    {"recursivePotrfMinSize", &RocmDenseTuning::recursivePotrfMinSize, nullptr},
    {"recursiveTrsmMinSize", &RocmDenseTuning::recursiveTrsmMinSize, nullptr},
    {"potrfLeafSize", &RocmDenseTuning::potrfLeafSize, nullptr},
    {"trsmLeafSize", &RocmDenseTuning::trsmLeafSize, nullptr},
    {"syrkLeafSize", &RocmDenseTuning::syrkLeafSize, nullptr},
    {"hipblasltMinWork", nullptr, &RocmDenseTuning::hipblasltMinWork},
};

int flagFromEnv(const char* name) {
  const char* value = getenv(name);
  if (!value || !*value) {
    return RocmOptions::Auto;
  }
  return atoi(value) != 0 ? RocmOptions::On : RocmOptions::Off;
}

// "f.hostPotrfMaxSize=512,d.potrfLeafSize=256,syrkLeafSize=512"
void tuningFromEnv(RocmOptions& opts) {
  const char* value = getenv("BASPACHO_ROCM_TUNING");
  if (!value) {
    return;
  }
  string all(value);
  size_t begin = 0;
  while (begin < all.size()) {
    size_t end = all.find(',', begin);
    if (end == string::npos) {
      end = all.size();
    }
    string item = all.substr(begin, end - begin);
    begin = end + 1;
    size_t eq = item.find('=');
    if (item.empty()) {
      continue;
    }
    bool toFloat = true, toDouble = true;
    string key = item.substr(0, eq == string::npos ? item.size() : eq);
    if (key.rfind("f.", 0) == 0) {
      toDouble = false;
      key = key.substr(2);
    } else if (key.rfind("d.", 0) == 0) {
      toFloat = false;
      key = key.substr(2);
    }
    const TuningField* field = nullptr;
    for (const TuningField& f : kTuningFields) {
      if (key == f.name) {
        field = &f;
      }
    }
    if (!field || eq == string::npos) {
      cerr << "BaSpaCho: ignored '" << item << "' in BASPACHO_ROCM_TUNING" << endl;
      continue;
    }
    double number = atof(item.c_str() + eq + 1);
    for (RocmDenseTuning* tuning : {toFloat ? &opts.tuningFloat : nullptr,  //
                                    toDouble ? &opts.tuningDouble : nullptr}) {
      if (!tuning) {
        continue;
      }
      if (field->intField) {
        tuning->*(field->intField) = (int64_t)number;
      } else {
        tuning->*(field->realField) = number;
      }
    }
  }
}

RocmOptions optionsFromEnv() {
  RocmOptions opts;
  opts.hostMemory = flagFromEnv("BASPACHO_ROCM_HOST_MEMORY");
  opts.hipblaslt = flagFromEnv("BASPACHO_ROCM_HIPBLASLT");
  tuningFromEnv(opts);
  return opts;
}

[[maybe_unused]] const int64_t kNever = numeric_limits<int64_t>::max();
[[maybe_unused]] const double kAlways = numeric_limits<double>::max();

// The defaults, from measurements on a Radeon 8060S (gfx1151, integrated, ROCm 10.2) and the 8
// cores of its CPU, with OpenBLAS and with Eigen: see doc/analysis.md. The sizes of the host are
// the ones giving the fastest factorizations of a set of sparse problems, which are at or above
// the sizes at which the device becomes the faster on one operation measured alone
// (`rocm_dense_bench -tune` measures those on another machine): within a factorization the GPU
// is idle between its operations, and slower to start each.
RocmDenseTuning defaultTuning([[maybe_unused]] bool doublePrecision, bool hostMemory) {
  RocmDenseTuning t;
  if (!hostMemory) {
    t.hostPotrfMaxSize = 0;
    t.hostTrsmMaxWork = 0;
    t.hostNarrowTrsmMaxSize = 0;
    t.hostGemmMaxWork = 0;
    t.hostAssembleMaxSize = 0;
    t.potrfLeafSize = 256;
  } else {
    t.hostAssembleMaxSize = 50000;
#ifdef BASPACHO_USE_BLAS
    if (doublePrecision) {
      // in double precision that GPU is slower than its CPU at all sizes (products: 0.4
      // against 0.7 TFlop/s), and only has the operations which are not of BLAS
      t.hostPotrfMaxSize = kNever;
      t.hostTrsmMaxWork = kAlways;
      t.hostGemmMaxWork = kAlways;
      t.hostAssembleMaxSize = 1000000;  // (of products computed by the host)
    } else {
      t.hostPotrfMaxSize = 1280;
      t.hostTrsmMaxWork = 2.5e8;
      t.hostGemmMaxWork = 2e7;
    }
    // (in both precisions: with one column the device is faster from blocks of 1024)
    t.hostNarrowTrsmMaxSize = 1024;
    t.potrfLeafSize = 512;
#else
    // Eigen (one thread) is only faster than the GPU on the small blocks (and the leaves of
    // the recursive Cholesky, larger, are left to hipSOLVER)
    t.hostPotrfMaxSize = 192;
    t.hostTrsmMaxWork = 3e5;
    t.hostNarrowTrsmMaxSize = 512;
    t.hostGemmMaxWork = 1.5e5;
    t.potrfLeafSize = 256;
#endif
  }
  t.recursivePotrfMinSize = 512;
  t.recursiveTrsmMinSize = 1024;
  t.trsmLeafSize = 512;
  t.syrkLeafSize = 512;
  t.hipblasltMinWork = double(1 << 23);
  return t;
}

}  // namespace

RocmOptions& rocmOptions() {
  static RocmOptions opts = optionsFromEnv();
  return opts;
}

bool rocmHostBlasAvailable() {
#ifdef BASPACHO_USE_BLAS
  return true;
#else
  return false;
#endif
}

bool rocmHipblasltAvailable() {
#ifdef BASPACHO_HAVE_HIPBLASLT
  return true;
#else
  return false;
#endif
}

RocmDenseConfig rocmDenseConfig(bool doublePrecision) {
  const RocmOptions& opts = rocmOptions();
  RocmDenseConfig config;
  if (opts.hostMemory != RocmOptions::Off) {
    config.hostMemory = opts.hostMemory == RocmOptions::On || rocmDeviceTraits().hostMemory;
  }
  if (rocmHipblasltAvailable() && opts.hipblaslt != RocmOptions::Off) {
    config.hipblaslt = opts.hipblaslt == RocmOptions::On ||
                       (!doublePrecision && rocmDeviceTraits().arch == "gfx1151");
  }
  config.tuning = defaultTuning(doublePrecision, config.hostMemory);
  const RocmDenseTuning& given = doublePrecision ? opts.tuningDouble : opts.tuningFloat;
  for (const TuningField& f : kTuningFields) {
    if (f.intField && given.*(f.intField) >= 0) {
      config.tuning.*(f.intField) = given.*(f.intField);
    }
    if (f.realField && given.*(f.realField) >= 0) {
      config.tuning.*(f.realField) = given.*(f.realField);
    }
  }
  return config;
}

// ---------------------------------------------------------------------------------------------
// device

__global__ static void rocmHostMemoryProbe_kernel(int* values, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    values[i] = 2 * values[i] + 1;
  }
}

namespace {

#ifdef __linux__
// true if the host can read and write the `size` bytes at `ptr`, found without faulting: the
// kernel reports the addresses it cannot access as an error of the pipe's read and write
bool hostMapped(void* ptr, size_t size) {
  int fd[2];
  if (pipe(fd) != 0) {
    return false;
  }
  bool ok = true;
  for (char* p : {(char*)ptr, (char*)ptr + size - 1}) {
    char byte = 0;
    ok = ok && write(fd[1], p, 1) == 1 && read(fd[0], &byte, 1) == 1;  // readable
    ok = ok && write(fd[1], &byte, 1) == 1 && read(fd[0], p, 1) == 1;  // writable (same value)
  }
  close(fd[0]);
  close(fd[1]);
  return ok;
}
#endif

// device memory is host memory if the host sees what a kernel wrote, and the reverse
bool probeHostMemory() {
#ifdef __linux__
  const int count = 1 << 16;
  int* values = nullptr;
  if (hipMalloc((void**)&values, count * sizeof(int)) != hipSuccess || !values) {
    (void)hipGetLastError();
    return false;
  }
  bool ok = hostMapped(values, count * sizeof(int));
  if (ok) {
    for (int i = 0; i < count; i++) {
      values[i] = i;
    }
    rocmHostMemoryProbe_kernel<<<count / 256, 256>>>(values, count);
    ok = hipStreamSynchronize(0) == hipSuccess;
    for (int i = 0; ok && i < count; i++) {
      ok = values[i] == 2 * i + 1;
    }
  }
  if (hipFree(values) != hipSuccess) {
    (void)hipGetLastError();
  }
  return ok;
#else
  return false;
#endif
}

RocmDeviceTraits probeDevice() {
  RocmDeviceTraits traits;
  int device = 0;
  hipDeviceProp_t props;
  if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&props, device) != hipSuccess) {
    (void)hipGetLastError();  // no device
    return traits;
  }
  traits.arch = props.gcnArchName;
  traits.arch = traits.arch.substr(0, traits.arch.find(':'));  // without the features
  traits.integrated = props.integrated != 0;
  traits.hostMemory = traits.integrated && probeHostMemory();
  return traits;
}

}  // namespace

const RocmDeviceTraits& rocmDeviceTraits() {
  static const RocmDeviceTraits traits = probeDevice();
  return traits;
}

// ---------------------------------------------------------------------------------------------
// hipBLASLt

#ifdef BASPACHO_HAVE_HIPBLASLT

// C (m x n) <- beta C + alpha A^T B with hipBLASLt. A "plan" is what the library needs for the
// sizes of a product (the layouts of the matrices and the kernel it selects for them): the plans
// are kept, as a factorization repeats the same sizes many times.
class RocmHipblasLt {
 public:
  RocmHipblasLt() {
    valid = hipblasLtCreate(&handle) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceCreate(&preference) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceSetAttribute(
                preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kMaxWorkspace,
                sizeof(kMaxWorkspace)) == HIPBLAS_STATUS_SUCCESS;
  }

  ~RocmHipblasLt() {
    clearPlans();
    if (preference) {
      hipblasLtMatmulPreferenceDestroy(preference);
    }
    if (handle) {
      hipblasLtDestroy(handle);
    }
  }

  RocmHipblasLt(const RocmHipblasLt&) = delete;
  RocmHipblasLt& operator=(const RocmHipblasLt&) = delete;

  // false if the library has no kernel for the product, which is then left to hipBLAS
  template <typename T>
  bool gemm(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda, const T* b,
            int64_t ldb, T beta, T* c, int64_t ldc) {
    if (!valid) {
      return false;
    }
    Key key{sizeof(T) == sizeof(double), m, n, k, lda, ldb, ldc};
    auto it = plans.find(key);
    if (it == plans.end()) {
      if (plans.size() >= kMaxPlans) {
        clearPlans();
      }
      it = plans.emplace(key, makePlan(key)).first;
    }
    Plan& plan = it->second;
    if (!plan.usable) {
      return false;
    }
    workspace.resizeToAtLeast(max(plan.workspaceSize, size_t(1)));
    hipblasStatus_t status = hipblasLtMatmul(
        handle, plan.desc, &alpha, a, plan.layoutA, b, plan.layoutB, &beta, c, plan.layoutC, c,
        plan.layoutC, &plan.algo, workspace.ptr, plan.workspaceSize, nullptr);
    if (status != HIPBLAS_STATUS_SUCCESS) {
      plan.usable = false;
      return false;
    }
    return true;
  }

 private:
  struct Key {
    bool doublePrecision;
    int64_t m, n, k, lda, ldb, ldc;
    bool operator==(const Key& o) const {
      return doublePrecision == o.doublePrecision && m == o.m && n == o.n && k == o.k &&
             lda == o.lda && ldb == o.ldb && ldc == o.ldc;
    }
  };

  struct KeyHash {
    size_t operator()(const Key& key) const {
      uint64_t h = key.doublePrecision ? 0x9e3779b97f4a7c15ull : 0;
      for (int64_t v : {key.m, key.n, key.k, key.lda, key.ldb, key.ldc}) {
        h = (h ^ (uint64_t)v) * 0x100000001b3ull;
        h ^= h >> 29;
      }
      return (size_t)h;
    }
  };

  struct Plan {
    hipblasLtMatrixLayout_t layoutA = nullptr, layoutB = nullptr, layoutC = nullptr;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatmulAlgo_t algo;
    size_t workspaceSize = 0;
    bool usable = false;
  };

  Plan makePlan(const Key& key) {
    Plan plan;
    hipDataType type = key.doublePrecision ? HIP_R_64F : HIP_R_32F;
    hipblasComputeType_t computeType =
        key.doublePrecision ? HIPBLAS_COMPUTE_64F : HIPBLAS_COMPUTE_32F;
    int32_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
    bool ok = hipblasLtMatrixLayoutCreate(&plan.layoutA, type, key.k, key.m, key.lda) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&plan.layoutB, type, key.k, key.n, key.ldb) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatrixLayoutCreate(&plan.layoutC, type, key.m, key.n, key.ldc) ==
                  HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescCreate(&plan.desc, computeType, type) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA,
                                              sizeof(opA)) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB,
                                              sizeof(opB)) == HIPBLAS_STATUS_SUCCESS;
    if (ok) {
      hipblasLtMatmulHeuristicResult_t result[1];
      int found = 0;
      ok = hipblasLtMatmulAlgoGetHeuristic(handle, plan.desc, plan.layoutA, plan.layoutB,
                                           plan.layoutC, plan.layoutC, preference, 1, result,
                                           &found) == HIPBLAS_STATUS_SUCCESS &&
           found > 0;
      if (ok) {
        plan.algo = result[0].algo;
        plan.workspaceSize = result[0].workspaceSize;
      }
    }
    plan.usable = ok;
    return plan;
  }

  void clearPlans() {
    for (auto& keyPlan : plans) {
      Plan& plan = keyPlan.second;
      if (plan.desc) {
        hipblasLtMatmulDescDestroy(plan.desc);
      }
      for (hipblasLtMatrixLayout_t layout : {plan.layoutA, plan.layoutB, plan.layoutC}) {
        if (layout) {
          hipblasLtMatrixLayoutDestroy(layout);
        }
      }
    }
    plans.clear();
  }

  static constexpr size_t kMaxPlans = 4096;
  const uint64_t kMaxWorkspace = 32 << 20;

  hipblasLtHandle_t handle = nullptr;
  hipblasLtMatmulPreference_t preference = nullptr;
  bool valid = false;
  DevMirror<char> workspace;
  unordered_map<Key, Plan, KeyHash> plans;
};

#else

class RocmHipblasLt {};

#endif  // BASPACHO_HAVE_HIPBLASLT

// ---------------------------------------------------------------------------------------------
// the libraries, for both scalar types

namespace {

// The first part of a block of size n > leaf, in the recursions: the largest `leaf * 2^j` which
// is smaller than n, so that the leaves have the full size but the last one (and the products
// have sizes which are multiples of it). Halving would give leaves of any size above leaf / 2.
inline int64_t firstPartSize(int64_t n, int64_t leaf) {
  int64_t n1 = max(leaf, int64_t(1));
  while (2 * n1 < n) {
    n1 *= 2;
  }
  return n1;
}

// with more rows than this in the result, the single precision products of hipBLASLt drop to a
// fraction of their speed (measured on gfx1151: 6 TFlop/s up to 6144 rows, 1 with 8192)
const int64_t kHipblasltMaxRows = 6144;

// hipBLASLt was only measured (and is only used) on products with no dimension below this: not
// the products with a few right-hand sides of the solve
const int64_t kHipblasltMinDim = 32;

inline hipblasStatus_t blasGemm(hipblasHandle_t h, int m, int n, int k, const float* alpha,
                                const float* a, int lda, const float* b, int ldb, const float* beta,
                                float* c, int ldc) {
  return hipblasSgemm(h, HIPBLAS_OP_C, HIPBLAS_OP_N, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

inline hipblasStatus_t blasGemm(hipblasHandle_t h, int m, int n, int k, const double* alpha,
                                const double* a, int lda, const double* b, int ldb,
                                const double* beta, double* c, int ldc) {
  return hipblasDgemm(h, HIPBLAS_OP_C, HIPBLAS_OP_N, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

inline hipblasStatus_t blasTrsm(hipblasHandle_t h, int n, int k, const float* alpha, const float* u,
                                int ldu, float* b, int ldb) {
  return hipblasStrsm(h, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_C,
                      HIPBLAS_DIAG_NON_UNIT, n, k, alpha, u, ldu, b, ldb);
}

inline hipblasStatus_t blasTrsm(hipblasHandle_t h, int n, int k, const double* alpha,
                                const double* u, int ldu, double* b, int ldb) {
  return hipblasDtrsm(h, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_C,
                      HIPBLAS_DIAG_NON_UNIT, n, k, alpha, u, ldu, b, ldb);
}

inline hipblasStatus_t blasGemmNT(hipblasHandle_t h, int m, int n, int k, const float* alpha,
                                  const float* a, int lda, const float* b, int ldb,
                                  const float* beta, float* c, int ldc) {
  return hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_C, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

inline hipblasStatus_t blasGemmNT(hipblasHandle_t h, int m, int n, int k, const double* alpha,
                                  const double* a, int lda, const double* b, int ldb,
                                  const double* beta, double* c, int ldc) {
  return hipblasDgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_C, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

inline hipblasStatus_t blasTrsmN(hipblasHandle_t h, int n, int k, const float* alpha,
                                 const float* u, int ldu, float* b, int ldb) {
  return hipblasStrsm(h, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N,
                      HIPBLAS_DIAG_NON_UNIT, n, k, alpha, u, ldu, b, ldb);
}

inline hipblasStatus_t blasTrsmN(hipblasHandle_t h, int n, int k, const double* alpha,
                                 const double* u, int ldu, double* b, int ldb) {
  return hipblasDtrsm(h, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N,
                      HIPBLAS_DIAG_NON_UNIT, n, k, alpha, u, ldu, b, ldb);
}

// C (upper triangle) <- beta C + alpha A^T A
inline hipblasStatus_t blasSyrk(hipblasHandle_t h, int n, int k, const float* alpha, const float* a,
                                int lda, const float* beta, float* c, int ldc) {
  return hipblasSsyrk(h, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_T, n, k, alpha, a, lda, beta, c, ldc);
}

inline hipblasStatus_t blasSyrk(hipblasHandle_t h, int n, int k, const double* alpha,
                                const double* a, int lda, const double* beta, double* c, int ldc) {
  return hipblasDsyrk(h, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_T, n, k, alpha, a, lda, beta, c, ldc);
}

inline hipsolverStatus_t solverPotrfBufferSize(hipsolverDnHandle_t h, int n, float* a, int lda,
                                               int* lwork) {
  return hipsolverDnSpotrf_bufferSize(h, HIPBLAS_FILL_MODE_UPPER, n, a, lda, lwork);
}

inline hipsolverStatus_t solverPotrfBufferSize(hipsolverDnHandle_t h, int n, double* a, int lda,
                                               int* lwork) {
  return hipsolverDnDpotrf_bufferSize(h, HIPBLAS_FILL_MODE_UPPER, n, a, lda, lwork);
}

inline hipsolverStatus_t solverPotrfRun(hipsolverDnHandle_t h, int n, float* a, int lda,
                                        float* work, int lwork, int* info) {
  return hipsolverDnSpotrf(h, HIPBLAS_FILL_MODE_UPPER, n, a, lda, work, lwork, info);
}

inline hipsolverStatus_t solverPotrfRun(hipsolverDnHandle_t h, int n, double* a, int lda,
                                        double* work, int lwork, int* info) {
  return hipsolverDnDpotrf(h, HIPBLAS_FILL_MODE_UPPER, n, a, lda, work, lwork, info);
}

#ifdef BASPACHO_USE_BLAS
inline int hostPotrf(int64_t n, float* a, int64_t lda) {
  return LAPACKE_spotrf(LAPACK_COL_MAJOR, 'U', n, a, lda);
}

inline int hostPotrf(int64_t n, double* a, int64_t lda) {
  return LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', n, a, lda);
}

inline void hostTrsm(int64_t n, int64_t k, const float* u, int64_t ldu, float* b, int64_t ldb) {
  cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, k, 1.0f, u,
              ldu, b, ldb);
}

inline void hostTrsm(int64_t n, int64_t k, const double* u, int64_t ldu, double* b, int64_t ldb) {
  cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, k, 1.0, u, ldu,
              b, ldb);
}

inline void hostGemm(int64_t m, int64_t n, int64_t k, float alpha, const float* a, int64_t lda,
                     const float* b, int64_t ldb, float beta, float* c, int64_t ldc) {
  cblas_sgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, m, n, k, alpha, a, lda, b, ldb, beta, c,
              ldc);
}

inline void hostGemm(int64_t m, int64_t n, int64_t k, double alpha, const double* a, int64_t lda,
                     const double* b, int64_t ldb, double beta, double* c, int64_t ldc) {
  cblas_dgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, m, n, k, alpha, a, lda, b, ldb, beta, c,
              ldc);
}

inline void hostTrsmN(int64_t n, int64_t k, const float* u, int64_t ldu, float* b, int64_t ldb) {
  cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, k, 1.0f, u, ldu,
              b, ldb);
}

inline void hostTrsmN(int64_t n, int64_t k, const double* u, int64_t ldu, double* b, int64_t ldb) {
  cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, k, 1.0, u, ldu,
              b, ldb);
}

inline void hostGemmNT(int64_t m, int64_t n, int64_t k, float alpha, const float* a, int64_t lda,
                       const float* b, int64_t ldb, float beta, float* c, int64_t ldc) {
  cblas_sgemm(CblasColMajor, CblasNoTrans, CblasConjTrans, m, n, k, alpha, a, lda, b, ldb, beta, c,
              ldc);
}

inline void hostGemmNT(int64_t m, int64_t n, int64_t k, double alpha, const double* a, int64_t lda,
                       const double* b, int64_t ldb, double beta, double* c, int64_t ldc) {
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasConjTrans, m, n, k, alpha, a, lda, b, ldb, beta, c,
              ldc);
}
#else   // Eigen
template <typename T>
using HostMatM =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>, 0, Eigen::OuterStride<>>;
template <typename T>
using HostMatK =
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>, 0, Eigen::OuterStride<>>;

template <typename T>
inline int hostPotrf(int64_t n, T* a, int64_t lda) {
  HostMatM<T> matA(a, n, n, Eigen::OuterStride<>(lda));
  Eigen::LLT<Eigen::Ref<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>, 0, Eigen::OuterStride<>>,
             Eigen::Upper>
      llt(matA);  // in place
  return llt.info() == Eigen::Success ? 0 : 1;
}

template <typename T>
inline void hostTrsm(int64_t n, int64_t k, const T* u, int64_t ldu, T* b, int64_t ldb) {
  HostMatK<T> matU(u, n, n, Eigen::OuterStride<>(ldu));
  HostMatM<T> matB(b, n, k, Eigen::OuterStride<>(ldb));
  matU.transpose().template triangularView<Eigen::Lower>().solveInPlace(matB);
}

template <typename T>
inline void hostGemm(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda, const T* b,
                     int64_t ldb, T beta, T* c, int64_t ldc) {
  HostMatK<T> matA(a, k, m, Eigen::OuterStride<>(lda));
  HostMatK<T> matB(b, k, n, Eigen::OuterStride<>(ldb));
  HostMatM<T> matC(c, m, n, Eigen::OuterStride<>(ldc));
  if (beta == T(0)) {
    matC.noalias() = alpha * (matA.transpose() * matB);
  } else {
    matC *= beta;
    matC.noalias() += alpha * (matA.transpose() * matB);
  }
}

template <typename T>
inline void hostTrsmN(int64_t n, int64_t k, const T* u, int64_t ldu, T* b, int64_t ldb) {
  HostMatK<T> matU(u, n, n, Eigen::OuterStride<>(ldu));
  HostMatM<T> matB(b, n, k, Eigen::OuterStride<>(ldb));
  matU.template triangularView<Eigen::Upper>().solveInPlace(matB);
}

template <typename T>
inline void hostGemmNT(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda,
                       const T* b, int64_t ldb, T beta, T* c, int64_t ldc) {
  HostMatK<T> matA(a, m, k, Eigen::OuterStride<>(lda));
  HostMatK<T> matB(b, n, k, Eigen::OuterStride<>(ldb));
  HostMatM<T> matC(c, m, n, Eigen::OuterStride<>(ldc));
  if (beta == T(0)) {
    matC.noalias() = alpha * (matA * matB.transpose());
  } else {
    matC *= beta;
    matC.noalias() += alpha * (matA * matB.transpose());
  }
}
#endif  // BASPACHO_USE_BLAS

// true if the triangular solve of k columns with a block of size n is for the host
inline bool hostSolves(const RocmDenseConfig& config, int64_t n, int64_t k) {
  return config.hostMemory && double(n) * double(n) * double(k) <= config.tuning.hostTrsmMaxWork &&
         (n <= config.tuning.hostNarrowTrsmMaxSize || 8 * k >= n);
}

}  // namespace

// The n x n block at `a` is filled with NaN if *info is not zero (or `info` is null): as LAPACK,
// rocSOLVER stops at the failed pivot of a block which is not positive definite and leaves
// finite values there, while a failed factor is NaN on all the backends (see markFailedFactor in
// MatOpsCpuBase.h). One thread per column.
template <typename T>
__global__ static void rocmMarkFailedPotrf_kernel(const int* info, T* a, int64_t n, int64_t lda) {
  int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n || (info && *info == 0)) {
    return;
  }
  T* col = a + j * lda;
  for (int64_t i = 0; i < n; i++) {
    col[i] = std::numeric_limits<T>::quiet_NaN();
  }
}

template <typename T>
static void markFailedPotrf(const int* devInfo, T* a, int64_t n, int64_t lda) {
  int wgs = 32;
  int numGroups = (n + wgs - 1) / wgs;
  rocmMarkFailedPotrf_kernel<T><<<numGroups, wgs>>>(devInfo, a, n, lda);
  cuCHECK(hipPeekAtLastError());
}

// ---------------------------------------------------------------------------------------------

RocmDense::RocmDense(hipblasHandle_t blasH, hipsolverDnHandle_t solverH)
    : blasH(blasH), solverH(solverH) {
  cfg[0] = rocmDenseConfig(false);
  cfg[1] = rocmDenseConfig(true);
}

RocmDense::~RocmDense() {}

template <typename T>
void RocmDense::deviceGemm(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda,
                           const T* b, int64_t ldb, T beta, T* c, int64_t ldc) {
#ifdef BASPACHO_HAVE_HIPBLASLT
  const RocmDenseConfig& config = this->config<T>();
  if (config.hipblaslt && min(m, min(n, k)) >= kHipblasltMinDim &&
      double(m) * double(n) * double(k) >= config.tuning.hipblasltMinWork) {
    if (m > kHipblasltMaxRows) {  // by halves of the rows of the result
      int64_t m1 = m / 2;
      deviceGemm(m1, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
      deviceGemm(m - m1, n, k, alpha, a + m1 * lda, lda, b, ldb, beta, c + m1, ldc);
      return;
    }
    if (!lt) {
      lt = make_unique<RocmHipblasLt>();
    }
    if (lt->gemm(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) {
      return;
    }
  }
#endif
  cublasCHECK(blasGemm(blasH, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc));
}

template <typename T>
void RocmDense::gemm(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda, const T* b,
                     int64_t ldb, T beta, T* c, int64_t ldc) {
  const RocmDenseConfig& config = this->config<T>();
  if (config.hostMemory && double(m) * double(n) * double(k) <= config.tuning.hostGemmMaxWork) {
    cuCHECK(hipStreamSynchronize(0));
    hostGemm(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  deviceGemm(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// The solve with U = [U11 U12; 0 U22] is the one with U11 on the first rows of B, the update of
// the other rows with it (B2 -= U12^T B1), and the solve with U22 on those
template <typename T>
void RocmDense::deviceTrsm(int64_t n, int64_t k, const T* u, int64_t ldu, T* b, int64_t ldb) {
  if (n <= 0 || k <= 0) {
    return;
  }
  const RocmDenseTuning& tuning = config<T>().tuning;
  if (n <= tuning.trsmLeafSize || n < tuning.recursiveTrsmMinSize) {
    T one(1);
    cublasCHECK(blasTrsm(blasH, n, k, &one, u, ldu, b, ldb));
    return;
  }
  int64_t n1 = firstPartSize(n, tuning.trsmLeafSize), n2 = n - n1;
  deviceTrsm(n1, k, u, ldu, b, ldb);
  deviceGemm(n2, k, n1, T(-1), u + n1 * ldu, ldu, b, ldb, T(1), b + n1, ldb);
  deviceTrsm(n2, k, u + n1 * ldu + n1, ldu, b + n1, ldb);
}

template <typename T>
void RocmDense::trsm(int64_t n, int64_t k, const T* u, int64_t ldu, T* b, int64_t ldb) {
  if (hostSolves(config<T>(), n, k)) {
    cuCHECK(hipStreamSynchronize(0));
    hostTrsm(n, k, u, ldu, b, ldb);
    return;
  }
  deviceTrsm(n, k, u, ldu, b, ldb);
}

template <typename T>
void RocmDense::trsmN(int64_t n, int64_t k, const T* u, int64_t ldu, T* b, int64_t ldb) {
  if (hostSolves(config<T>(), n, k)) {
    cuCHECK(hipStreamSynchronize(0));
    hostTrsmN(n, k, u, ldu, b, ldb);
    return;
  }
  T one(1);
  cublasCHECK(blasTrsmN(blasH, n, k, &one, u, ldu, b, ldb));
}

template <typename T>
void RocmDense::gemmNT(int64_t m, int64_t n, int64_t k, T alpha, const T* a, int64_t lda,
                       const T* b, int64_t ldb, T beta, T* c, int64_t ldc) {
  const RocmDenseConfig& config = this->config<T>();
  if (config.hostMemory && double(m) * double(n) * double(k) <= config.tuning.hostGemmMaxWork) {
    cuCHECK(hipStreamSynchronize(0));
    hostGemmNT(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  cublasCHECK(blasGemmNT(blasH, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc));
}

// C (upper triangle, n x n) -= A^T A, A: k x n. In two parts: the two diagonal blocks, and one
// product for the block above the diagonal. The diagonal blocks at which the recursion stops are
// computed whole (both triangles) where the products of hipBLASLt are faster than the syrk of
// hipBLAS computing half of it.
template <typename T>
void RocmDense::syrkRec(int64_t n, int64_t k, const T* a, int64_t lda, T* c, int64_t ldc) {
  const RocmDenseConfig& config = this->config<T>();
  if (n <= config.tuning.syrkLeafSize) {
    if (config.hipblaslt && double(n) * double(n) * double(k) >= config.tuning.hipblasltMinWork) {
      deviceGemm(n, n, k, T(-1), a, lda, a, lda, T(1), c, ldc);
    } else {
      T one(1), minusOne(-1);
      cublasCHECK(blasSyrk(blasH, n, k, &minusOne, a, lda, &one, c, ldc));
    }
    return;
  }
  int64_t n1 = firstPartSize(n, config.tuning.syrkLeafSize), n2 = n - n1;
  syrkRec(n1, k, a, lda, c, ldc);
  deviceGemm(n1, n2, k, T(-1), a, lda, a + n1 * lda, lda, T(1), c + n1 * ldc, ldc);
  syrkRec(n2, k, a + n1 * lda, lda, c + n1 * ldc + n1, ldc);
}

template <typename T>
void RocmDense::solverPotrf(int64_t n, T* a, int64_t lda) {
  int workSize = 0;
  cusolverCHECK(solverPotrfBufferSize(solverH, n, a, lda, &workSize));
  devWork.resizeToAtLeast(max(workSize, 1) * sizeof(T));
  devInfo.resizeToAtLeast(1);
  cusolverCHECK(solverPotrfRun(solverH, n, a, lda, (T*)devWork.ptr, workSize, devInfo.ptr));
}

// A = [A11 A12; . A22]: the factor U11 of A11, U12 = U11^-T A12, and the factor of
// A22 - U12^T U12. Returns false if the block is not positive definite.
template <typename T>
bool RocmDense::potrfRec(int64_t n, T* a, int64_t lda) {
  const RocmDenseConfig& config = this->config<T>();
  if (n <= config.tuning.potrfLeafSize) {
    if (config.hostMemory && n <= config.tuning.hostPotrfMaxSize) {
      cuCHECK(hipStreamSynchronize(0));
      return hostPotrf(n, a, lda) == 0;
    }
    solverPotrf(n, a, lda);
    int info = 0;  // (the copy waits for the factorization)
    cuCHECK(hipMemcpy(&info, devInfo.ptr, sizeof(int), hipMemcpyDeviceToHost));
    return info == 0;
  }
  int64_t n1 = firstPartSize(n, config.tuning.potrfLeafSize), n2 = n - n1;
  if (!potrfRec(n1, a, lda)) {
    return false;
  }
  T* a12 = a + n1 * lda;
  T* a22 = a12 + n1;
  deviceTrsm(n1, n2, a, lda, a12, lda);
  syrkRec(n2, n1, a12, lda, a22, lda);
  return potrfRec(n2, a22, lda);
}

template <typename T>
void RocmDense::devicePotrf(int64_t n, T* a, int64_t lda) {
  if (n <= 0) {
    return;
  }
  const RocmDenseConfig& config = this->config<T>();
  if (n >= config.tuning.recursivePotrfMinSize && n > config.tuning.potrfLeafSize) {
    if (!potrfRec(n, a, lda)) {
      markFailedPotrf<T>(nullptr, a, n, lda);
    }
  } else {
    solverPotrf(n, a, lda);
    markFailedPotrf(devInfo.ptr, a, n, lda);
  }
}

template <typename T>
void RocmDense::potrf(int64_t n, T* a, int64_t lda) {
  const RocmDenseConfig& config = this->config<T>();
  if (config.hostMemory && n <= config.tuning.hostPotrfMaxSize) {
    cuCHECK(hipStreamSynchronize(0));
    if (hostPotrf(n, a, lda) != 0) {
      for (int64_t j = 0; j < n; j++) {
        fill(a + j * lda, a + j * lda + n, numeric_limits<T>::quiet_NaN());
      }
    }
    return;
  }
  devicePotrf(n, a, lda);
}

#define BASPACHO_ROCM_DENSE_INSTANTIATE(T)                                                      \
  template void RocmDense::potrf<T>(int64_t, T*, int64_t);                                      \
  template void RocmDense::trsm<T>(int64_t, int64_t, const T*, int64_t, T*, int64_t);           \
  template void RocmDense::gemm<T>(int64_t, int64_t, int64_t, T, const T*, int64_t, const T*,   \
                                   int64_t, T, T*, int64_t);                                    \
  template void RocmDense::trsmN<T>(int64_t, int64_t, const T*, int64_t, T*, int64_t);          \
  template void RocmDense::gemmNT<T>(int64_t, int64_t, int64_t, T, const T*, int64_t, const T*, \
                                     int64_t, T, T*, int64_t);                                  \
  template void RocmDense::devicePotrf<T>(int64_t, T*, int64_t);                                \
  template void RocmDense::deviceTrsm<T>(int64_t, int64_t, const T*, int64_t, T*, int64_t);     \
  template void RocmDense::deviceGemm<T>(int64_t, int64_t, int64_t, T, const T*, int64_t,       \
                                         const T*, int64_t, T, T*, int64_t);

BASPACHO_ROCM_DENSE_INSTANTIATE(float)
BASPACHO_ROCM_DENSE_INSTANTIATE(double)

}  // end namespace BaSpaCho
