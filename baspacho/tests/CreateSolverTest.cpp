/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include "baspacho/baspacho/CoalescedBlockMatrix.h"
#include "baspacho/baspacho/EliminationTree.h"
#include "baspacho/baspacho/Solver.h"
#include "baspacho/baspacho/SparseStructure.h"
#include "baspacho/baspacho/Utils.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;
using namespace ::testing;

template <typename T>
using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

template <typename T>
struct Epsilon;
template <>
struct Epsilon<double> {
  static constexpr double value = 1e-10;
  static constexpr double value2 = 1e-9;
};
template <>
struct Epsilon<float> {
  static constexpr float value = 1e-7;
  static constexpr float value2 = 1e-6;
};

template <typename T>
void check(Solver& solver, int seed, const std::unordered_set<int64_t>& elimLastIds) {
  vector<T> data = randomData<T>(solver.dataSize(), -1.0, 1.0, 9 + seed);
  solver.skel().damp(data, T(0.0), T(solver.order() * 2.0));
  Matrix<T> verifyMat = solver.skel().densify(data);
  Matrix<T> origMat = verifyMat;
  Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

  int factorUpTo = solver.canFactorUpToSpan();
  int barrierAt = solver.skel().spanStart[factorUpTo];
  int afterBar = solver.skel().order() - barrierAt;
  Matrix<T> decBl = verifyMat.bottomLeftCorner(afterBar, barrierAt);
  Matrix<T> origBr = origMat.bottomRightCorner(afterBar, afterBar);
  Matrix<T> marginalBr = origBr - decBl * decBl.transpose();
  verifyMat.bottomRightCorner(afterBar, afterBar) = marginalBr;

  solver.factorUpTo(data.data(), factorUpTo);
  Matrix<T> computedMat = solver.skel().densify(data);

  ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm() /
                  Matrix<T>(verifyMat.template triangularView<Eigen::Lower>()).norm(),
              0, Epsilon<T>::value2);

  if (!elimLastIds.empty()) {
    int64_t s = elimLastIds.size();
    ASSERT_EQ(solver.skel().spanOffsetInLump[solver.skel().numSpans() - s], 0);
    for (int64_t e : elimLastIds) {
      ASSERT_GE(solver.paramToSpan()[e], solver.skel().numSpans() - s);
    }
  }
}

template <typename T>
void testCreateSolver_Many(bool elimSet, bool lastIds) {
  for (int i = 0; i < 20; i++) {
    int numParams = 215;
    auto colBlocks = randomCols(numParams, 0.03, 57 + i);
    std::vector<int64_t> sparseElimRanges;
    if (elimSet) {
      colBlocks = makeIndependentElimSet(colBlocks, 0, 150);
      sparseElimRanges = {0, 90};
    } else {
      colBlocks = makeIndependentElimSet(colBlocks, 0, 60);
    }

    std::unordered_set<int64_t> elimLastIds;
    if (lastIds) {
      elimLastIds = {105, 123, 165, 194, 209, 214};
      if (!elimSet) {
        elimLastIds.insert(0);
        elimLastIds.insert(30);
        elimLastIds.insert(49);
        elimLastIds.insert(87);
      }
    }

    SparseStructure ss = columnsToCscStruct(colBlocks).transpose();

    vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 3, 47);

    {
      auto solver = createSolver({.backend = BackendRef, .addFillPolicy = AddFillComplete},
                                 paramSize, ss, sparseElimRanges, elimLastIds);
      ASSERT_EQ(solver->canFactorUpToSpan(), numParams);
      check<T>(*solver, 4 * i + 0, elimLastIds);
    }

    // the previous (exact) and the relaxed symbolic analysis
    for (AnalysisMode analysis : {AnalysisExact, AnalysisRelaxed}) {
      Settings settings;
      settings.backend = BackendRef;
      settings.analysis = analysis;
      auto solver = createSolver(settings, paramSize, ss, sparseElimRanges, elimLastIds);
      ASSERT_EQ(solver->canFactorUpToSpan(), numParams);
      check<T>(*solver, 4 * i + 0, elimLastIds);
    }

    if (!lastIds) {
      {
        auto solver = createSolver({.backend = BackendRef, .addFillPolicy = AddFillForAutoElims},
                                   paramSize, ss, sparseElimRanges);
        std::cout << "Selims: " << printVec(solver->sparseEliminationRanges()) << std::endl;
        if (elimSet) {  // test auto-discovering of elim sets
          ASSERT_GE(solver->canFactorUpToSpan(), 145);
        } else {
          ASSERT_GE(solver->canFactorUpToSpan(), 55);
        }
        check<T>(*solver, 4 * i + 1, {});
      }

      {
        auto solver = createSolver({.backend = BackendRef, .addFillPolicy = AddFillForGivenElims},
                                   paramSize, ss, sparseElimRanges);
        if (elimSet) {
          ASSERT_EQ(solver->canFactorUpToSpan(), 90);
        }
        check<T>(*solver, 4 * i + 2, {});
      }

      {
        auto solver = createSolver({.backend = BackendRef, .addFillPolicy = AddFillNone}, paramSize,
                                   ss, sparseElimRanges);
        ASSERT_EQ(solver->canFactorUpToSpan(), 0);
        check<T>(*solver, 4 * i + 3, {});
      }
    }
  }
}

TEST(CreateSolver, testCreateSolver_Plain_double) { testCreateSolver_Many<double>(false, false); }

TEST(CreateSolver, testCreateSolver_Plain_float) { testCreateSolver_Many<float>(false, false); }

TEST(CreateSolver, testCreateSolver_Elim_double) { testCreateSolver_Many<double>(true, false); }

TEST(CreateSolver, testCreateSolver_Elim_float) { testCreateSolver_Many<float>(true, false); }

TEST(CreateSolver, testCreateSolver_Last_double) { testCreateSolver_Many<double>(false, true); }

TEST(CreateSolver, testCreateSolver_Last_float) { testCreateSolver_Many<float>(false, true); }

TEST(CreateSolver, testCreateSolver_ElimLast_double) { testCreateSolver_Many<double>(true, true); }

TEST(CreateSolver, testCreateSolver_ElimLast_float) { testCreateSolver_Many<float>(true, true); }

// BackendAuto picks a backend which is compiled in and has a device available at runtime (eg.
// a CUDA or ROCm build on a machine without GPU falls back to the CPU)
TEST(CreateSolver, DetectBestBackend) {
  BackendType backend = detectBestBackend();
  EXPECT_NE(backend, BackendAuto);
  EXPECT_NE(backend, BackendRef);
#ifdef BASPACHO_USE_CUBLAS
  if (backend != BackendCuda) {
    EXPECT_FALSE(cudaDeviceAvailable());
  }
#endif
#ifdef BASPACHO_USE_ROCM
  if (backend != BackendRocm) {
    EXPECT_FALSE(rocmDeviceAvailable());
  }
#endif
  Settings settings;
  settings.backend = BackendAuto;
  SparseStructure ss;
  ss.ptrs = {0, 1, 3};
  ss.inds = {0, 0, 1};
  EXPECT_NO_THROW(createSolver(settings, {2, 3}, ss));
}

// Settings::bottomPermutation: a band (eg. a trajectory) with parameters [0, nElim) eliminated
// first (each connected to two band parameters), factored and solved in parameter space
static void testBottomPermutation(int orderKind, AnalysisMode analysis, int64_t nElim,
                                  const std::unordered_set<int64_t>& elimLastIds) {
  int64_t n = 150 + nElim;
  mt19937 gen(37 + orderKind + nElim);
  vector<set<int64_t>> rows(n);  // lower half: row i -> columns j <= i
  for (int64_t i = 0; i < n; i++) {
    rows[i].insert(i);
  }
  for (int64_t i = nElim; i < n; i++) {
    for (int64_t d : {1, 2}) {
      if (i + d < n) {
        rows[i + d].insert(i);
      }
    }
  }
  for (int64_t i = 0; i < nElim; i++) {
    for (int t = 0; t < 2; t++) {
      rows[nElim + gen() % (n - nElim)].insert(i);
    }
  }
  SparseStructure ss;
  ss.ptrs.push_back(0);
  for (int64_t i = 0; i < n; i++) {
    ss.inds.insert(ss.inds.end(), rows[i].begin(), rows[i].end());
    ss.ptrs.push_back(ss.inds.size());
  }
  vector<int64_t> paramSize = randomVec(n, 1, 3, 47 + nElim);
  vector<int64_t> start(n + 1, 0);
  for (int64_t i = 0; i < n; i++) {
    start[i + 1] = start[i] + paramSize[i];
  }
  int64_t order = start[n];

  // diagonally dominant matrix with that block structure, in parameter order
  uniform_real_distribution<double> unif(-1.0, 1.0);
  Matrix<double> A = Matrix<double>::Zero(order, order);
  for (int64_t i = 0; i < n; i++) {
    for (int64_t j : rows[i]) {
      for (int64_t a = start[i]; a < start[i + 1]; a++) {
        for (int64_t b = start[j]; b < start[j + 1]; b++) {
          A(a, b) = A(b, a) = unif(gen);
        }
      }
    }
  }
  for (int64_t k = 0; k < order; k++) {
    A(k, k) = A.row(k).cwiseAbs().sum() + 1.0;
  }

  vector<int64_t> perm(n - nElim);  // 0: natural, 1: reversed, 2: random
  iota(perm.begin(), perm.end(), 0);
  if (orderKind == 1) {
    reverse(perm.begin(), perm.end());
  } else if (orderKind == 2) {
    shuffle(perm.begin(), perm.end(), gen);
  }
  Settings settings;
  settings.backend = BackendRef;
  settings.findSparseEliminationRanges = false;
  settings.analysis = analysis;
  settings.bottomPermutation = perm;
  vector<int64_t> sparseElimRanges;
  if (nElim) {
    sparseElimRanges = {0, nElim};
  }
  auto solver = createSolver(settings, paramSize, ss, sparseElimRanges, elimLastIds);
  const auto& paramToSpan = solver->paramToSpan();

  // the band's order is followed (natural and reversed: a chain, the postorder keeps it)
  if (orderKind < 2) {
    int64_t numLast = elimLastIds.size();
    for (int64_t k = 0; k + 1 < n - nElim; k++) {
      int64_t p = nElim + perm[k], q = nElim + perm[k + 1];
      if (!elimLastIds.count(p) && !elimLastIds.count(q)) {
        ASSERT_LT(paramToSpan[p], paramToSpan[q]);
      }
    }
    for (int64_t e : elimLastIds) {
      ASSERT_GE(paramToSpan[e], n - numLast);
    }
  }

  vector<double> data(solver->dataSize(), 0.0);
  auto acc = solver->accessor();
  for (int64_t i = 0; i < n; i++) {
    for (int64_t j : rows[i]) {
      if (j == i) {
        acc.diagBlock(data.data(), i) = A.block(start[i], start[i], paramSize[i], paramSize[i]);
      } else {
        acc.block(data.data(), i, j) = A.block(start[i], start[j], paramSize[i], paramSize[j]);
      }
    }
  }
  solver->factor(data.data());
  Eigen::VectorXd b = Eigen::VectorXd::Random(order), x(order), xParam(order);
  const auto& spanStart = solver->skel().spanStart;
  for (int64_t i = 0; i < n; i++) {
    x.segment(spanStart[paramToSpan[i]], paramSize[i]) = b.segment(start[i], paramSize[i]);
  }
  solver->solve(data.data(), x.data(), order, 1);
  for (int64_t i = 0; i < n; i++) {
    xParam.segment(start[i], paramSize[i]) = x.segment(spanStart[paramToSpan[i]], paramSize[i]);
  }
  Eigen::VectorXd ref = A.llt().solve(b);
  ASSERT_LT((xParam - ref).norm() / ref.norm(), 1e-10);
}

TEST(CreateSolver, BottomPermutation) {
  for (AnalysisMode analysis : {AnalysisFast, AnalysisExact, AnalysisRelaxed}) {
    for (int orderKind : {0, 1, 2}) {
      testBottomPermutation(orderKind, analysis, 0, {});
      testBottomPermutation(orderKind, analysis, 30, {});
      testBottomPermutation(orderKind, analysis, 30, {60, 100, 179});
    }
  }

  // not a permutation, or with a policy which does not reorder
  SparseStructure ss;
  ss.ptrs = {0, 1, 3};
  ss.inds = {0, 0, 1};
  Settings settings;
  settings.backend = BackendRef;
  settings.bottomPermutation = {0, 0};
  EXPECT_THROW(createSolver(settings, {2, 3}, ss), std::exception);
  settings.bottomPermutation = {1, 0};
  EXPECT_NO_THROW(createSolver(settings, {2, 3}, ss));
  settings.addFillPolicy = AddFillNone;
  EXPECT_THROW(createSolver(settings, {2, 3}, ss), std::exception);
}
