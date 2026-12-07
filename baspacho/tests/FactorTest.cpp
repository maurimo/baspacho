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
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include "baspacho/baspacho/CoalescedBlockMatrix.h"
#include "baspacho/baspacho/EliminationTree.h"
#include "baspacho/baspacho/MatOpsCpuBase.h"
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
  static constexpr double value2 = 1e-8;
};
template <>
struct Epsilon<float> {
  static constexpr float value = 1e-5;
  static constexpr float value2 = 5e-5;
};

template <typename T>
void testCoalescedFactor(OpsPtr&& ops) {
  vector<set<int64_t>> colBlocks{{0, 3, 5}, {1}, {2, 4}, {3}, {4}, {5}};
  SparseStructure ss = columnsToCscStruct(colBlocks).transpose().addFullEliminationFill();
  vector<int64_t> spanStart{0, 2, 5, 7, 10, 12, 15};
  vector<int64_t> lumpToSpan{0, 2, 4, 6};
  SparseStructure groupedSs = columnsToCscStruct(joinColums(csrStructToColumns(ss), lumpToSpan));
  CoalescedBlockMatrixSkel factorSkel(spanStart, lumpToSpan, groupedSs.ptrs, groupedSs.inds);

  vector<T> data(factorSkel.dataSize());
  iota(data.begin(), data.end(), 13);
  factorSkel.damp(data, T(5), T(50));

  Matrix<T> verifyMat = factorSkel.densify(data);
  Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

  Solver solver(std::move(factorSkel), {}, {}, std::move(ops));
  solver.factor(data.data());
  Matrix<T> computedMat = solver.skel().densify(data);

  ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm(),
              0, Epsilon<T>::value);
}

TEST(Factor, CoalescedFactor_Blas_double) { testCoalescedFactor<double>(fastOps()); }

TEST(Factor, CoalescedFactor_Ref_double) { testCoalescedFactor<double>(simpleOps()); }

TEST(Factor, CoalescedFactor_Blas_float) { testCoalescedFactor<float>(fastOps()); }

TEST(Factor, CoalescedFactor_Ref_float) { testCoalescedFactor<float>(simpleOps()); }

template <typename T>
void testCoalescedFactor_Many(const std::function<OpsPtr()>& genOps) {
  for (int i = 0; i < 20; i++) {
    auto colBlocks = randomCols(115, 0.037, 57 + i);
    SparseStructure ss = columnsToCscStruct(colBlocks).transpose();

    vector<int64_t> permutation = ss.fillReducingPermutation();
    vector<int64_t> invPerm = inversePermutation(permutation);
    SparseStructure sortedSs = ss.symmetricPermutation(invPerm, false);

    vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, 2, 5, 47);
    EliminationTree et(paramSize, sortedSs);
    et.buildTree();
    et.processTree(/* compute sparse elim ranges = */ false);
    et.computeAggregateStruct();

    CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                        et.rowParam);

    vector<T> data = randomData<T>(factorSkel.dataSize(), -1.0, 1.0, 9 + i);
    factorSkel.damp(data, T(0.0), T(factorSkel.order() * 1.5));

    Matrix<T> verifyMat = factorSkel.densify(data);
    Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

    Solver solver(std::move(factorSkel), {}, {}, genOps());
    solver.factor(data.data());
    Matrix<T> computedMat = solver.skel().densify(data);

    ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm(),
                0, Epsilon<T>::value2);
  }
}

TEST(Factor, CoalescedFactor_Many_Blas_double) {
  testCoalescedFactor_Many<double>([] { return fastOps(); });
}

TEST(Factor, CoalescedFactor_Many_Ref_double) {
  testCoalescedFactor_Many<double>([] { return simpleOps(); });
}

TEST(Factor, CoalescedFactor_Many_Blas_float) {
  testCoalescedFactor_Many<float>([] { return fastOps(); });
}

TEST(Factor, CoalescedFactor_Many_Ref_float) {
  testCoalescedFactor_Many<float>([] { return simpleOps(); });
}

// this value must match the value in EliminationTree.cpp - so that the no-cross
// barriers are placed without preventing the sparse elimination from happening
static constexpr int64_t minNumSparseElimNodes = 50;

template <typename T>
void testSparseElim_Many(const std::function<OpsPtr()>& genOps) {
  for (int i = 0; i < 20; i++) {
    auto colBlocks = randomCols(115, 0.03, 57 + i);
    colBlocks = makeIndependentElimSet(colBlocks, 0, 60);
    SparseStructure sortedSs = columnsToCscStruct(colBlocks).transpose();

    // test no-cross barrier - make sure the elim set is still present
    int64_t nocross = (7 * i) % (110 - minNumSparseElimNodes) + minNumSparseElimNodes + 1;

    vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, 2, 5, 47);
    EliminationTree et(paramSize, sortedSs);
    et.buildTree();
    et.processTree(/* compute sparse elim ranges = */ true, {nocross});
    et.computeAggregateStruct();

    CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                        et.rowParam);
    ASSERT_EQ(factorSkel.spanOffsetInLump[nocross], 0);

    vector<T> data = randomData<T>(factorSkel.dataSize(), -1.0, 1.0, 9 + i);
    factorSkel.damp(data, T(0.0), T(factorSkel.order() * 1.5));

    Matrix<T> verifyMat = factorSkel.densify(data);
    Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

    ASSERT_GE(et.sparseElimRanges.size(), 2);
    int64_t largestIndep = et.sparseElimRanges[1];
    Solver solver(std::move(factorSkel), std::move(et.sparseElimRanges), {}, genOps());
    NumericCtxPtr<T> numCtx = solver.internalSymbolicContext().createNumericCtx<T>(0, nullptr);
    numCtx->doElimination(solver.internalGetElimCtx(0), data.data(), 0, largestIndep);
    Matrix<T> computedMat = solver.skel().densify(data);

    ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>())
                    .leftCols(largestIndep)
                    .norm(),
                0, Epsilon<T>::value);
  }
}

TEST(Factor, SparseElim_Many_Blas_double) {
  testSparseElim_Many<double>([] { return fastOps(); });
}

TEST(Factor, SparseElim_Many_Ref_double) {
  testSparseElim_Many<double>([] { return simpleOps(); });
}

TEST(Factor, SparseElim_Many_Blas_float) {
  testSparseElim_Many<float>([] { return fastOps(); });
}

TEST(Factor, SparseElim_Many_Ref_float) {
  testSparseElim_Many<float>([] { return simpleOps(); });
}

template <typename T>
void testSparseElimAndFactor_Many(const std::function<OpsPtr()>& genOps) {
  for (int i = 0; i < 20; i++) {
    auto colBlocks = randomCols(115, 0.03, 57 + i);
    colBlocks = makeIndependentElimSet(colBlocks, 0, 60);
    SparseStructure sortedSs = columnsToCscStruct(colBlocks).transpose();

    // test no-cross barrier - make sure the elim set is still present
    int64_t nocross = (7 * i) % (110 - minNumSparseElimNodes) + minNumSparseElimNodes + 1;

    vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, 2, 5, 47);
    EliminationTree et(paramSize, sortedSs);
    et.buildTree();
    et.processTree(/* compute sparse elim ranges = */ true, {nocross});
    et.computeAggregateStruct();

    CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                        et.rowParam);
    ASSERT_EQ(factorSkel.spanOffsetInLump[nocross], 0);

    vector<T> data = randomData<T>(factorSkel.dataSize(), -1.0, 1.0, 9 + i);
    factorSkel.damp(data, T(0.0), T(factorSkel.order() * 1.5));

    Matrix<T> verifyMat = factorSkel.densify(data);
    Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

    ASSERT_GE(et.sparseElimRanges.size(), 2);
    Solver solver(std::move(factorSkel), std::move(et.sparseElimRanges), {}, genOps());
    solver.factor(data.data());
    Matrix<T> computedMat = solver.skel().densify(data);

    ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm(),
                0, Epsilon<T>::value2);
  }
}

TEST(Factor, SparseElimAndFactor_Many_Blas_double) {
  testSparseElimAndFactor_Many<double>([] { return fastOps(); });
}

TEST(Factor, SparseElimAndFactor_Many_Ref_double) {
  testSparseElimAndFactor_Many<double>([] { return simpleOps(); });
}

TEST(Factor, SparseElimAndFactor_Many_Blas_float) {
  testSparseElimAndFactor_Many<float>([] { return fastOps(); });
}

TEST(Factor, SparseElimAndFactor_Many_Ref_float) {
  testSparseElimAndFactor_Many<float>([] { return simpleOps(); });
}

// Sparse elimination ranges with enough data to be processed by many threads by BackendFast
// (smaller ranges are run by one thread, see kMinParallelElimEntries), also preceded by a few small
// ranges, each touching few of the rows below. With `hub` the first parameter after the eliminated
// ones is connected to all the following ones and to one eliminated parameter: a row with one
// block and a long target column, which BackendFast eliminates by bisection (see
// rowUsesChainOffsets). The test checks that its ranges are of these kinds. Factor and solve are
// compared with a dense factorization.
template <typename T>
void testSparseElimLargeRanges(const std::function<OpsPtr()>& genOps, double fill, int64_t numTail,
                               int64_t minSize, int64_t maxSize, bool hub) {
  constexpr int64_t numElim = 200;
  int64_t numParams = numElim + numTail;
  auto colBlocks = randomCols(numParams, fill, 71);
  colBlocks = makeIndependentElimSet(colBlocks, 0, numElim);
  if (hub) {
    for (int64_t c = 0; c < numElim; c++) {
      colBlocks[c].erase(numElim);
    }
    colBlocks[0].insert(numElim);
    for (int64_t r = numElim; r < numParams; r++) {
      colBlocks[numElim].insert(r);
    }
  }
  SparseStructure sortedSs = columnsToCscStruct(colBlocks).transpose();
  vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, minSize, maxSize, 47);

  EliminationTree et(paramSize, sortedSs);
  et.buildTree();
  et.processTree(/* compute sparse elim ranges = */ true);
  et.computeAggregateStruct();
  ASSERT_GE(et.sparseElimRanges.size(), 2);
  ASSERT_EQ(et.sparseElimRanges[0], 0);
  ASSERT_GE(et.sparseElimRanges[1], numElim);

  CoalescedBlockMatrixSkel skel(et.computeSpanStart(), et.lumpToSpan, et.colStart, et.rowParam);
  vector<T> origData = randomData<T>(skel.dataSize(), -1.0, 1.0, 9);
  skel.damp(origData, T(0.0), T(skel.order() * 1.5));
  int64_t order = skel.order(), nRHS = 3;
  vector<T> rhsData = randomData<T>(order * nRHS, -1.0, 1.0, 37);

  Matrix<T> verifyMat = skel.densify(origData);
  Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);
  Matrix<T> verifySol = llt.solve(Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS));

  for (bool splitRanges : {false, true}) {
    vector<int64_t> ranges = et.sparseElimRanges;
    if (splitRanges) {
      // independent columns can be eliminated in any number of ranges
      ranges.insert(ranges.begin() + 1, {3, 10, 25});
    }

    Solver solver(CoalescedBlockMatrixSkel(skel), vector<int64_t>(ranges), {}, genOps());

    // kinds of ranges: with data for many threads or not, with its rows sorted or counted (see
    // prepareElimination), with rows eliminated by bisection
    int64_t numLarge = 0, numSmall = 0, numSorted = 0, numCounted = 0;
    int64_t numBisectRowsLarge = 0, numBisectRowsSmall = 0;
    for (size_t r = 0; r + 1 < ranges.size(); r++) {
      const CpuBaseSymElimCtx* elim =
          dynamic_cast<const CpuBaseSymElimCtx*>(&solver.internalGetElimCtx(r));
      ASSERT_NE(elim, nullptr);
      ASSERT_EQ(elim->rowPtr.size(), elim->rowSpan.size() + 1);
      bool large = skel.chainData[skel.chainColPtr[ranges[r + 1]]] -
                       skel.chainData[skel.chainColPtr[ranges[r]]] >=
                   kMinParallelElimEntries;
      int64_t numSpanRows = skel.numSpans() - skel.lumpToSpan[ranges[r + 1]];
      bool counted = (int64_t)elim->colLump.size() * 4 >= numSpanRows;
      int64_t numBisectRows = 0;
      for (size_t sRel = 0; sRel < elim->rowSpan.size(); sRel++) {
        numBisectRows += !CpuBaseNumericCtx<T>::rowUsesChainOffsets(*elim, skel, sRel);
      }
      (large ? numLarge : numSmall)++;
      (counted ? numCounted : numSorted)++;
      (large ? numBisectRowsLarge : numBisectRowsSmall) += numBisectRows;
    }
    ASSERT_GT(numLarge, 0);
    ASSERT_GT(numCounted, 0);
    if (splitRanges) {
      ASSERT_GT(numSmall, 0);
      ASSERT_GT(numSorted, 0);
    }
    if (hub) {
      ASSERT_GT(numBisectRowsLarge, 0);
      if (splitRanges) {
        ASSERT_GT(numBisectRowsSmall, 0);
      }
    }

    vector<T> data = origData;
    solver.factor(data.data());
    Matrix<T> computedMat = solver.skel().densify(data);
    ASSERT_NEAR(
        Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm() /
            Matrix<T>(verifyMat.template triangularView<Eigen::Lower>()).norm(),
        0, Epsilon<T>::value);

    Matrix<T> sol = Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS);
    solver.solve(data.data(), sol.data(), order, nRHS);
    ASSERT_NEAR((verifySol - sol).norm() / verifySol.norm(), 0, Epsilon<T>::value);
  }
}

template <typename T>
void testSparseElimLargeRanges(const std::function<OpsPtr()>& genOps) {
  testSparseElimLargeRanges<T>(genOps, 0.008, 100, 6, 10, false);
  testSparseElimLargeRanges<T>(genOps, 0.1, 100, 6, 10, false);
  testSparseElimLargeRanges<T>(genOps, 0.04, 280, 2, 4, true);
}

TEST(Factor, SparseElim_LargeRanges_Blas_double) {
  testSparseElimLargeRanges<double>([] { return fastOps(); });
}

TEST(Factor, SparseElim_LargeRanges_Ref_double) {
  testSparseElimLargeRanges<double>([] { return simpleOps(); });
}

TEST(Factor, SparseElim_LargeRanges_Blas_float) {
  testSparseElimLargeRanges<float>([] { return fastOps(); });
}

// The last eliminated lump is large, and its only block below the diagonal is in a row eliminated
// by bisection (one block, target column with many blocks): the products of that routine must
// not involve the rows of the column above the block. They did, reading as many entries past the
// column as the size of its diagonal block, here more than the data of the following lumps.
template <typename T>
void testSparseElimBisectionLastLump() {
  constexpr int64_t numElim = 60, numTail = 258, largeSize = 300;
  int64_t numParams = numElim + numTail;
  vector<set<int64_t>> colBlocks(numParams);
  vector<int64_t> paramSize(numParams, 1);
  for (int64_t c = 0; c < numElim; c++) {
    // the large parameter is connected to the first of the tail, the others to the following ones
    bool large = c == numElim - 1;
    paramSize[c] = large ? largeSize : 2;
    colBlocks[c] = {c, large ? numElim : numElim + 1 + c};
  }
  for (int64_t r = numElim; r < numParams; r++) {
    colBlocks[numElim].insert(r);  // the first of the tail is connected to all the tail
    colBlocks[r].insert(r);
  }
  SparseStructure sortedSs = columnsToCscStruct(colBlocks).transpose();

  EliminationTree et(paramSize, sortedSs);
  et.buildTree();
  et.processTree(/* compute sparse elim ranges = */ true);
  et.computeAggregateStruct();

  CoalescedBlockMatrixSkel skel(et.computeSpanStart(), et.lumpToSpan, et.colStart, et.rowParam);
  vector<T> data = randomData<T>(skel.dataSize(), -1.0, 1.0, 9);
  skel.damp(data, T(0.0), T(skel.order() * 1.5));
  Matrix<T> verifyMat = skel.densify(data);
  Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

  // the structure described above
  int64_t lastLump = numElim - 1;
  ASSERT_EQ(skel.lumpToSpan[numElim], numElim);
  int64_t colBegin = skel.chainColPtr[lastLump], colEnd = skel.chainColPtr[lastLump + 1];
  ASSERT_EQ(skel.lumpStart[lastLump + 1] - skel.lumpStart[lastLump], largeSize);
  ASSERT_EQ(colEnd - colBegin, 2);
  ASSERT_LT(skel.dataSize() - skel.chainData[colEnd], largeSize * largeSize);

  // (the eliminated parameters are independent: one range with all of them, whatever the ranges
  // found by the elimination tree)
  Solver solver(CoalescedBlockMatrixSkel(skel), vector<int64_t>{0, numElim}, {}, fastOps());
  const CpuBaseSymElimCtx* elim =
      dynamic_cast<const CpuBaseSymElimCtx*>(&solver.internalGetElimCtx(0));
  ASSERT_NE(elim, nullptr);
  int64_t numBisectRowsOfLastLump = 0;
  for (size_t sRel = 0; sRel < elim->rowSpan.size(); sRel++) {
    if (elim->rowSpan[sRel] == skel.chainRowSpan[colBegin + 1]) {
      numBisectRowsOfLastLump += !CpuBaseNumericCtx<T>::rowUsesChainOffsets(*elim, skel, sRel);
    }
  }
  ASSERT_EQ(numBisectRowsOfLastLump, 1);

  solver.factor(data.data());
  Matrix<T> computedMat = solver.skel().densify(data);
  ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm() /
                  Matrix<T>(verifyMat.template triangularView<Eigen::Lower>()).norm(),
              0, Epsilon<T>::value);
}

TEST(Factor, SparseElim_BisectionLastLump_Blas_double) {
  testSparseElimBisectionLastLump<double>();
}

// Problem with (sparseElim) or without sparse elimination, and positive definite data. In
// `npdLump` (in the sparse elimination range or among the dense lumps) the diagonal block is
// then made indefinite by a large negative diagonal entry
template <typename T>
static unique_ptr<Solver> makeNotPosDefProblem(OpsPtr&& ops, bool sparseElim, vector<T>& pdData,
                                               vector<T>& npdData) {
  auto colBlocks = randomCols(115, 0.03, 57);
  colBlocks = makeIndependentElimSet(colBlocks, 0, 60);
  SparseStructure ss = columnsToCscStruct(colBlocks).transpose();
  vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 5, 47);
  EliminationTree et(paramSize, ss);
  et.buildTree();
  et.processTree(/* compute sparse elim ranges = */ sparseElim);
  et.computeAggregateStruct();
  CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                      et.rowParam);
  vector<int64_t> elimRanges = et.sparseElimRanges;
  EXPECT_EQ(elimRanges.size() >= 2, sparseElim);
  auto solver =
      make_unique<Solver>(std::move(factorSkel), std::move(elimRanges), vector<int64_t>{},
                          std::move(ops));
  const auto& skel = solver->skel();
  pdData = randomData<T>(skel.dataSize(), -1.0, 1.0, 9);
  skel.damp(pdData, T(0), T(skel.order() * 1.3));
  int64_t denseStart = sparseElim ? solver->sparseEliminationRanges().back() : 0;
  int64_t npdLump = sparseElim ? 3 : (denseStart + skel.numLumps()) / 2;
  npdData = pdData;
  npdData[skel.chainData[skel.chainColPtr[npdLump]]] = -T(skel.order() * 1000);
  return solver;
}

static bool allFinite(const vector<double>& v) {
  return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}
static bool allFinite(const vector<float>& v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

// A matrix that isn't positive definite gives NaN in the factor (not finite garbage), so that
// the caller can detect it and retry with more damping
template <typename T>
void testNotPositiveDefinite(OpsPtr (*genOps)(), bool sparseElim) {
  vector<T> pdData, npdData;
  auto solver = makeNotPosDefProblem<T>(genOps(), sparseElim, pdData, npdData);
  solver->factor(pdData.data());
  EXPECT_TRUE(allFinite(pdData));
  solver->factor(npdData.data());
  EXPECT_FALSE(allFinite(npdData));
}

static OpsPtr fastOpsDefault() { return fastOps(); }

TEST(Factor, NotPositiveDefinite_Blas_double) {
  testNotPositiveDefinite<double>(fastOpsDefault, false);
  testNotPositiveDefinite<double>(fastOpsDefault, true);
}
TEST(Factor, NotPositiveDefinite_Blas_float) {
  testNotPositiveDefinite<float>(fastOpsDefault, false);
  testNotPositiveDefinite<float>(fastOpsDefault, true);
}
TEST(Factor, NotPositiveDefinite_Ref_double) {
  testNotPositiveDefinite<double>(simpleOps, false);
  testNotPositiveDefinite<double>(simpleOps, true);
}
TEST(Factor, NotPositiveDefinite_Ref_float) {
  testNotPositiveDefinite<float>(simpleOps, false);
  testNotPositiveDefinite<float>(simpleOps, true);
}
