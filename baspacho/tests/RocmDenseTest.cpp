/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The dense operations of the ROCm backend (RocmDense.h) against Eigen, with each of their
// implementations: the options are set so that the small matrices of the tests go through the
// host, the libraries, hipBLASLt and the recursions, whatever the device selects by default.

#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <functional>
#include <limits>
#include <string>
#include <vector>
#include "baspacho/baspacho/RocmDense.h"
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

template <typename T>
using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

namespace {

const int64_t kNever = numeric_limits<int64_t>::max();
const double kAlways = numeric_limits<double>::max();

// the options of the process for the scope, changed by `set`
struct ScopedOptions {
  explicit ScopedOptions(const function<void(RocmOptions&)>& set) : saved(rocmOptions()) {
    set(rocmOptions());
  }
  ~ScopedOptions() { rocmOptions() = saved; }
  RocmOptions saved;
};

void forBoth(RocmOptions& opts, const function<void(RocmDenseTuning&)>& set) {
  set(opts.tuningFloat);
  set(opts.tuningDouble);
}

// recursions from the smallest sizes, hipBLASLt (where enabled) for all the products
void smallRecursions(RocmDenseTuning& t) {
  t.hostPotrfMaxSize = 0;
  t.hostTrsmMaxWork = t.hostGemmMaxWork = 0;
  t.hostAssembleMaxSize = 0;
  t.recursivePotrfMinSize = t.recursiveTrsmMinSize = 1;
  t.potrfLeafSize = 24;
  t.trsmLeafSize = 16;
  t.syrkLeafSize = 20;
  t.hipblasltMinWork = 0;
}

struct OptionSet {
  string name;
  function<void(RocmOptions&)> set;
};

vector<OptionSet> optionSets() {
  vector<OptionSet> sets;
  sets.push_back({"default", [](RocmOptions&) {}});
  sets.push_back({"libraries", [](RocmOptions& o) {
                    o.hostMemory = o.hipblaslt = RocmOptions::Off;
                    forBoth(o, [](RocmDenseTuning& t) {
                      t.recursivePotrfMinSize = t.recursiveTrsmMinSize = kNever;
                    });
                  }});
  sets.push_back({"recursive, device leaves", [](RocmOptions& o) {
                    o.hostMemory = o.hipblaslt = RocmOptions::Off;
                    forBoth(o, smallRecursions);
                  }});
  if (rocmHipblasltAvailable()) {
    sets.push_back({"recursive, device leaves, hipBLASLt", [](RocmOptions& o) {
                      o.hostMemory = RocmOptions::Off;
                      o.hipblaslt = RocmOptions::On;
                      forBoth(o, smallRecursions);
                    }});
  }
  if (rocmDeviceTraits().hostMemory) {
    sets.push_back({"host", [](RocmOptions& o) {
                      o.hostMemory = RocmOptions::On;
                      forBoth(o, [](RocmDenseTuning& t) {
                        t.hostPotrfMaxSize = kNever;
                        t.hostTrsmMaxWork = t.hostGemmMaxWork = kAlways;
                        t.hostNarrowTrsmMaxSize = kNever;
                        t.hostAssembleMaxSize = kNever;
                      });
                    }});
    sets.push_back({"recursive, host leaves", [](RocmOptions& o) {
                      o.hostMemory = RocmOptions::On;
                      o.hipblaslt = RocmOptions::On;
                      forBoth(o, [](RocmDenseTuning& t) {
                        smallRecursions(t);
                        t.hostPotrfMaxSize = t.potrfLeafSize;  // the leaves, by the host
                      });
                    }});
    sets.push_back({"device only", [](RocmOptions& o) { o.hostMemory = RocmOptions::Off; }});
  }
  return sets;
}

struct Handles {
  hipblasHandle_t blas = nullptr;
  hipsolverDnHandle_t solver = nullptr;
  Handles() {
    cublasCHECK(hipblasCreate(&blas));
    cusolverCHECK(hipsolverDnCreate(&solver));
  }
  ~Handles() {
    hipblasDestroy(blas);
    hipsolverDnDestroy(solver);
  }
};

// a rows x cols matrix in an array with leading dimension ld (and `sentinel` in the padding)
template <typename T>
vector<T> padded(const Matrix<T>& mat, int64_t ld, T sentinel) {
  vector<T> data(ld * mat.cols(), sentinel);
  for (int64_t j = 0; j < mat.cols(); j++) {
    for (int64_t i = 0; i < mat.rows(); i++) {
      data[j * ld + i] = mat(i, j);
    }
  }
  return data;
}

template <typename T>
Matrix<T> unpadded(const vector<T>& data, int64_t rows, int64_t cols, int64_t ld, T sentinel) {
  Matrix<T> mat(rows, cols);
  for (int64_t j = 0; j < cols; j++) {
    for (int64_t i = 0; i < ld; i++) {
      if (i < rows) {
        mat(i, j) = data[j * ld + i];
      } else {
        EXPECT_EQ(data[j * ld + i], sentinel) << "padding written at " << i << ", " << j;
      }
    }
  }
  return mat;
}

template <typename T>
Matrix<T> randomSpd(int64_t n, int seed) {
  Matrix<T> a = Eigen::Map<Matrix<T>>(randomData<T>(n * n, -1.0, 1.0, seed).data(), n, n);
  a = (a + a.transpose()).eval();
  a.diagonal().array() += T(2 * n + 1);
  return a;
}

template <typename T>
Matrix<T> randomMat(int64_t rows, int64_t cols, int seed) {
  return Eigen::Map<Matrix<T>>(randomData<T>(rows * cols, -1.0, 1.0, seed).data(), rows, cols);
}

template <typename T>
void testPotrf(T tolerance) {
  const T sentinel(-77);
  for (const OptionSet& set : optionSets()) {
    ScopedOptions scoped(set.set);
    Handles handles;
    RocmDense dense(handles.blas, handles.solver);
    for (int64_t n : {1, 5, 31, 64, 100, 257}) {
      for (int64_t ld : {n, n + 3}) {
        Matrix<T> a = randomSpd<T>(n, 11 + n);
        Matrix<T> expected = a.template selfadjointView<Eigen::Upper>().llt().matrixU();
        vector<T> data = padded(a, ld, sentinel);
        DevMirror<T> dev(data);
        dense.potrf(n, dev.ptr, ld);
        dev.get(data);
        Matrix<T> upper =
            unpadded(data, n, n, ld, sentinel).template triangularView<Eigen::Upper>();
        ASSERT_TRUE(upper.allFinite()) << set.name << ", n=" << n;
        EXPECT_LT((upper - expected).norm(), tolerance * expected.norm())
            << set.name << ", n=" << n << ", ld=" << ld;
      }
    }
  }
}

TEST(RocmDense, Potrf_double) { testPotrf<double>(1e-12); }
TEST(RocmDense, Potrf_float) { testPotrf<float>(2e-5f); }

// a block which is not positive definite is all NaN, whatever computes it (and only the block)
template <typename T>
void testPotrfNotPositiveDefinite() {
  const T sentinel(-77);
  for (const OptionSet& set : optionSets()) {
    ScopedOptions scoped(set.set);
    Handles handles;
    RocmDense dense(handles.blas, handles.solver);
    for (int64_t n : {4, 100, 257}) {
      for (int64_t badPivot : {int64_t(0), n / 2, n - 1}) {
        int64_t ld = n + 2;
        Matrix<T> a = randomSpd<T>(n, 23 + n);
        a(badPivot, badPivot) = T(-1);
        vector<T> data = padded(a, ld, sentinel);
        DevMirror<T> dev(data);
        dense.potrf(n, dev.ptr, ld);
        dev.get(data);
        Matrix<T> block = unpadded(data, n, n, ld, sentinel);
        EXPECT_TRUE(block.array().isNaN().all())
            << set.name << ", n=" << n << ", pivot " << badPivot;
      }
    }
  }
}

TEST(RocmDense, PotrfNotPositiveDefinite_double) { testPotrfNotPositiveDefinite<double>(); }
TEST(RocmDense, PotrfNotPositiveDefinite_float) { testPotrfNotPositiveDefinite<float>(); }

template <typename T>
void testTrsm(T tolerance) {
  const T sentinel(-77);
  // (the last: few columns with a large block, for the device also where the host has the rest)
  const int64_t sizes[][2] = {{1, 1}, {7, 3}, {40, 65}, {100, 30}, {130, 257}, {257, 9}, {1100, 2}};
  for (const OptionSet& set : optionSets()) {
    ScopedOptions scoped(set.set);
    Handles handles;
    RocmDense dense(handles.blas, handles.solver);
    for (auto& nk : sizes) {
      int64_t n = nk[0], k = nk[1], ldu = n + 1, ldb = n + 2;
      Matrix<T> u = randomSpd<T>(n, 31 + n);  // (the lower triangle must not be read)
      Matrix<T> b = randomMat<T>(n, k, 37 + k);
      Matrix<T> expected = u.template triangularView<Eigen::Upper>().transpose().solve(b);
      vector<T> dataU = padded(u, ldu, sentinel), dataB = padded(b, ldb, sentinel);
      DevMirror<T> devU(dataU), devB(dataB);
      dense.trsm(n, k, (const T*)devU.ptr, ldu, devB.ptr, ldb);
      devB.get(dataB);
      Matrix<T> solved = unpadded(dataB, n, k, ldb, sentinel);
      ASSERT_TRUE(solved.allFinite()) << set.name << ", n=" << n << ", k=" << k;
      EXPECT_LT((solved - expected).norm(), tolerance * expected.norm())
          << set.name << ", n=" << n << ", k=" << k;

      // the solve with U (of the backward solve)
      Matrix<T> expectedN = u.template triangularView<Eigen::Upper>().solve(b);
      dataB = padded(b, ldb, sentinel);
      devB.load(dataB);
      dense.trsmN(n, k, (const T*)devU.ptr, ldu, devB.ptr, ldb);
      devB.get(dataB);
      Matrix<T> solvedN = unpadded(dataB, n, k, ldb, sentinel);
      ASSERT_TRUE(solvedN.allFinite()) << set.name << ", n=" << n << ", k=" << k;
      EXPECT_LT((solvedN - expectedN).norm(), tolerance * expectedN.norm())
          << set.name << ", not transposed, n=" << n << ", k=" << k;
    }
  }
}

TEST(RocmDense, Trsm_double) { testTrsm<double>(1e-12); }
TEST(RocmDense, Trsm_float) { testTrsm<float>(2e-5f); }

template <typename T>
void testGemm(T tolerance) {
  const T sentinel(-77);
  // (with the shapes of the solve: one right-hand side)
  const int64_t sizes[][3] = {{1, 1, 1},     {5, 9, 3},    {64, 40, 33}, {130, 70, 200},
                              {33, 257, 65}, {1, 300, 40}, {300, 1, 40}};
  const T scalars[][2] = {{T(1), T(0)}, {T(-1), T(1)}, {T(0.5), T(2)}};
  for (const OptionSet& set : optionSets()) {
    ScopedOptions scoped(set.set);
    Handles handles;
    RocmDense dense(handles.blas, handles.solver);
    for (auto& mnk : sizes) {
      for (auto& alphaBeta : scalars) {
        int64_t m = mnk[0], n = mnk[1], k = mnk[2], lda = k + 1, ldb = k + 2, ldc = m + 3;
        T alpha = alphaBeta[0], beta = alphaBeta[1];
        Matrix<T> a = randomMat<T>(k, m, 41 + m), b = randomMat<T>(k, n, 43 + n);
        Matrix<T> c = randomMat<T>(m, n, 47 + k);
        Matrix<T> expected = beta * c + alpha * (a.transpose() * b);
        vector<T> dataA = padded(a, lda, sentinel), dataB = padded(b, ldb, sentinel);
        vector<T> dataC = padded(c, ldc, sentinel);
        DevMirror<T> devA(dataA), devB(dataB), devC(dataC);
        dense.gemm(m, n, k, alpha, (const T*)devA.ptr, lda, (const T*)devB.ptr, ldb, beta, devC.ptr,
                   ldc);
        devC.get(dataC);
        Matrix<T> product = unpadded(dataC, m, n, ldc, sentinel);
        ASSERT_TRUE(product.allFinite()) << set.name << ", " << m << "x" << n << "x" << k;
        EXPECT_LT((product - expected).norm(), tolerance * (expected.norm() + T(1)))
            << set.name << ", " << m << "x" << n << "x" << k << ", alpha=" << alpha;

        // A B^T (of the backward solve), with the transposed of the same matrices
        int64_t ldaN = m + 1, ldbN = n + 2;
        Matrix<T> aT = a.transpose(), bT = b.transpose();
        dataA = padded(aT, ldaN, sentinel);
        dataB = padded(bT, ldbN, sentinel);
        dataC = padded(c, ldc, sentinel);
        DevMirror<T> devAT(dataA), devBT(dataB);
        devC.load(dataC);
        dense.gemmNT(m, n, k, alpha, (const T*)devAT.ptr, ldaN, (const T*)devBT.ptr, ldbN, beta,
                     devC.ptr, ldc);
        devC.get(dataC);
        Matrix<T> productNT = unpadded(dataC, m, n, ldc, sentinel);
        ASSERT_TRUE(productNT.allFinite()) << set.name << ", " << m << "x" << n << "x" << k;
        EXPECT_LT((productNT - expected).norm(), tolerance * (expected.norm() + T(1)))
            << set.name << ", A B^T, " << m << "x" << n << "x" << k << ", alpha=" << alpha;
      }
    }
  }
}

TEST(RocmDense, Gemm_double) { testGemm<double>(1e-12); }
TEST(RocmDense, Gemm_float) { testGemm<float>(2e-5f); }

// the solver with each implementation of its dense operations: a grid with a sparse elimination
// set in front, factored and solved, against the dense solution
template <typename T>
void testFactorSolve(T tolerance) {
  for (const OptionSet& set : optionSets()) {
    ScopedOptions scoped(set.set);  // read by createSolver
    for (bool elimSet : {false, true}) {
      auto gen = SparseMatGenerator::genGrid(12, 12, 1.0, 2, 71);
      gen.addSchurSet(60, 0.05);
      SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
      vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 5, 73);
      Settings settings;
      settings.backend = BackendRocm;
      settings.findSparseEliminationRanges = elimSet;
      SolverPtr solver = createSolver(settings, paramSize, ss,
                                      elimSet ? vector<int64_t>{0, 60} : vector<int64_t>{});
      const int64_t order = solver->order(), nRHS = 3;

      vector<T> data = randomData<T>(solver->dataSize(), -1.0, 1.0, 75);
      solver->skel().damp(data, T(0), T(order * 1.5));
      Matrix<T> denseMat = solver->skel().densify(data);
      vector<T> rhs = randomData<T>(order * nRHS, -1.0, 1.0, 77);
      Matrix<T> expected = denseMat.template selfadjointView<Eigen::Lower>().llt().solve(
          Eigen::Map<Matrix<T>>(rhs.data(), order, nRHS));

      DevMirror<T> dataGpu(data), rhsGpu(rhs);
      solver->factor(dataGpu.ptr);
      solver->solve(dataGpu.ptr, rhsGpu.ptr, order, nRHS);
      rhsGpu.get(rhs);
      Eigen::Map<Matrix<T>> solved(rhs.data(), order, nRHS);
      ASSERT_TRUE(solved.allFinite()) << set.name;
      EXPECT_LT((solved - expected).norm(), tolerance * expected.norm()) << set.name;
    }
  }
}

TEST(RocmDense, FactorSolve_double) { testFactorSolve<double>(1e-10); }
TEST(RocmDense, FactorSolve_float) { testFactorSolve<float>(2e-4f); }

// what the options resolve to
TEST(RocmDense, Options) {
  RocmDenseConfig defaults = rocmDenseConfig(false);
  EXPECT_EQ(defaults.hostMemory, rocmDeviceTraits().hostMemory);
  EXPECT_GE(defaults.tuning.potrfLeafSize, 1);
  EXPECT_GE(defaults.tuning.hipblasltMinWork, 0);
  {
    ScopedOptions scoped([](RocmOptions& o) {
      o.hostMemory = o.hipblaslt = RocmOptions::Off;
      o.tuningFloat.potrfLeafSize = 123;
    });
    EXPECT_FALSE(rocmDenseConfig(false).hostMemory);
    EXPECT_FALSE(rocmDenseConfig(false).hipblaslt);
    EXPECT_EQ(rocmDenseConfig(false).tuning.potrfLeafSize, 123);
    EXPECT_EQ(rocmDenseConfig(false).tuning.hostPotrfMaxSize, 0);  // no host operations
    EXPECT_NE(rocmDenseConfig(true).tuning.potrfLeafSize, 123);    // (double: not set)
    EXPECT_EQ(rocmDenseConfig(false).tuning.trsmLeafSize, [] {
      ScopedOptions inner([](RocmOptions& o) { o.tuningFloat.potrfLeafSize = -1; });
      return rocmDenseConfig(false).tuning.trsmLeafSize;
    }());
  }
  {
    ScopedOptions scoped([](RocmOptions& o) { o.hipblaslt = RocmOptions::On; });
    EXPECT_EQ(rocmDenseConfig(true).hipblaslt, rocmHipblasltAvailable());
  }
  EXPECT_EQ(rocmDenseConfig(false).tuning.potrfLeafSize, defaults.tuning.potrfLeafSize);

  // the default computation model is the one of what computes the small operations
  {
    ScopedOptions scoped([](RocmOptions& o) { o.hostMemory = RocmOptions::Off; });
    EXPECT_EQ(&defaultComputationModel(BackendRocm, 16),
              &ComputationModel::model_Rocm102_Radeon8060S_device);
  }
  {
    ScopedOptions scoped([](RocmOptions& o) { o.hostMemory = RocmOptions::On; });
    EXPECT_EQ(&defaultComputationModel(BackendRocm, 16),
              &ComputationModel::model_Rocm102_Radeon8060S);
  }
}

}  // namespace
