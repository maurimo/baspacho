/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <numeric>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingDevice.h"
#include "baspacho/tests/FactorCheckedTestUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace factor_checked_test;
using namespace std;

static const std::function<OpsPtr()> kCudaOps = [] { return deviceOps(); };

// factors `origData` on the device with `factorChecked`, expecting the spans in `setAside` to be
// set aside, and checks the report, the queries on the factor and the solutions
template <typename T>
static void checkSetAsideCuda(const Solver& solver, const vector<T>& origData,
                              const vector<int64_t>& setAside, const string& what) {
  const CoalescedBlockMatrixSkel& skel = solver.skel();
  DevMirror<T> dataGpu(origData);
  FactorReport report = solver.factorChecked(dataGpu.ptr);
  vector<int64_t> expectedParams = paramsOfSpans(solver, setAside);
  EXPECT_TRUE(report.usable()) << what << ": " << report.toString();
  EXPECT_EQ(report.ok(), setAside.empty()) << what << ": " << report.toString();
  EXPECT_EQ(report.setAsideParams, expectedParams) << what << ": " << report.toString();
  EXPECT_EQ(report.failedLump, -1) << what;

  FactorReport later = solver.factorReport(dataGpu.ptr);
  EXPECT_EQ(later.setAsideParams, expectedParams) << what;
  EXPECT_EQ(later.failedLump, -1) << what;
  EXPECT_EQ(solver.sparseElimParams(dataGpu.ptr, SparseElimSetAside), expectedParams) << what;
  EXPECT_EQ(solver.sparseElimParams(dataGpu.ptr, SparseElimSucceeded).size(),
            solver.sparseElimParams().size() - setAside.size())
      << what;

  // the mark: the diagonal block of a span set aside is zero
  vector<T> data(origData.size());
  dataGpu.get(data);
  for (int64_t span : setAside) {
    EXPECT_TRUE((diagBlock(skel, data.data(), span).array() == T(0)).all()) << what;
  }

  T tol = sizeof(T) == 8 ? T(1e-9) : T(2e-3);
  for (int nRHS : {1, 3}) {
    int64_t order = skel.order();
    vector<T> rhsData = randomData<T>(order * nRHS, -1.0, 1.0, 37 + nRHS);
    Matrix<T> rhs = Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS);
    Matrix<T> expected = solveWithout(skel, origData, setAside, rhs);

    vector<T> sol = rhsData;
    DevMirror<T> solGpu(sol);
    solver.solve(dataGpu.ptr, solGpu.ptr, order, nRHS);
    solGpu.get(sol);
    Matrix<T> solved = Eigen::Map<Matrix<T>>(sol.data(), order, nRHS);
    ASSERT_TRUE(solved.allFinite()) << what << ", nRHS " << nRHS;
    EXPECT_LT((solved - expected).norm() / expected.norm(), tol) << what << ", nRHS " << nRHS;
    for (int64_t span : setAside) {
      EXPECT_TRUE(
          (solved.middleRows(skel.spanStart[span], skel.spanStart[span + 1] - skel.spanStart[span])
               .array() == T(0))
              .all())
          << what << ", nRHS " << nRHS;
    }
  }
}

// on a positive definite matrix the checked factor is the plain factor, and reports success
TEST(DEVICE_SUITE(FactorChecked), SameFactorAsPlainFactor) {
  SolverPtr solver = makeSolver(kCudaOps, 3);
  vector<double> data = randomSpdData<double>(solver->skel(), 5);
  DevMirror<double> plainGpu(data), checkedGpu(data);
  solver->factor(plainGpu.ptr);
  FactorReport report = solver->factorChecked(checkedGpu.ptr);
  EXPECT_TRUE(report.ok()) << report.toString();
  vector<double> plain(data.size()), checked(data.size());
  plainGpu.get(plain);
  checkedGpu.get(checked);
  // (the dense part is assembled with atomic subtractions, in any order)
  int64_t elimDataEnd = solver->skel().chainData[solver->skel().chainColPtr[60]];
  EXPECT_TRUE(equal(plain.begin(), plain.begin() + elimDataEnd, checked.begin()));
  EXPECT_TRUE(solver->factorReport(plainGpu.ptr).ok());
  EXPECT_EQ(solver->sparseElimParams(plainGpu.ptr, SparseElimSucceeded),
            solver->sparseElimParams());
}

template <typename T>
void testSetAsideSolvesReducedSystem() {
  SolverPtr solver = makeSolver(kCudaOps, 3);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  vector<T> origData = randomSpdData<T>(skel, 5);

  checkSetAsideCuda(*solver, origData, {}, "none");
  for (const auto& [kindName, kind] : kBadBlocks) {
    vector<T> data = origData;
    vector<int64_t> spans{0, 23, 24, 59};
    for (int64_t span : spans) {
      spoilDiagBlock(skel, data, span, kind);
    }
    checkSetAsideCuda(*solver, data, spans, kindName);
  }

  vector<T> data = origData;
  vector<int64_t> spans;
  for (size_t i = 0; i < kBadBlocks.size(); i++) {
    spans.push_back(3 + 11 * i);
    spoilDiagBlock(skel, data, spans.back(), kBadBlocks[i].second);
  }
  checkSetAsideCuda(*solver, data, spans, "mixed");
}

TEST(DEVICE_SUITE(FactorChecked), SetAsideSolvesReducedSystem_double) {
  testSetAsideSolvesReducedSystem<double>();
}

TEST(DEVICE_SUITE(FactorChecked), SetAsideSolvesReducedSystem_float) {
  testSetAsideSolvesReducedSystem<float>();
}

// a parameter of the second sparse elimination range, whose block fails after the first range was
// eliminated into it (see FactorChecked.SetAsideInSecondRange)
TEST(DEVICE_SUITE(FactorChecked), SetAsideInSecondRange) {
  SolverPtr solver = makeTwoLevelSolver(kCudaOps);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  vector<double> data = randomSpdData<double>(skel, 5);
  checkSetAsideCuda(*solver, data, {}, "none");
  for (int64_t span : {83, 100, 119}) {
    auto block = diagBlock(skel, data.data(), span);
    block.setIdentity();
    block *= 1e-7;
  }
  checkSetAsideCuda(*solver, data, {83, 100, 119}, "second range");
  spoilDiagBlock(skel, data, 7, ZeroBlock);
  spoilDiagBlock(skel, data, 20, NaNBlock);
  spoilDiagBlock(skel, data, 43, NegativeBlock);
  checkSetAsideCuda(*solver, data, {7, 20, 43, 83, 100, 119}, "both ranges");
}

// a failure after the sparse elimination ranges is reported with its lump, and spoils the factor
TEST(DEVICE_SUITE(FactorChecked), FailureInDensePartReported) {
  for (const auto& [kindName, kind] : kBadBlocks) {
    SolverPtr solver = makeSolver(kCudaOps, 3, {0, 60}, /* largeGrid = */ true);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    ASSERT_GT(skel.numLumps(), 65);
    vector<double> data = randomSpdData<double>(skel, 5);
    int64_t denseLump = 64;
    spoilDiagBlock(skel, data, skel.lumpToSpan[denseLump], kind);
    spoilDiagBlock(skel, data, 5, ZeroBlock);
    vector<int64_t> lumpSpans(skel.lumpToSpan[denseLump + 1] - skel.lumpToSpan[denseLump]);
    iota(lumpSpans.begin(), lumpSpans.end(), skel.lumpToSpan[denseLump]);

    DevMirror<double> dataGpu(data);
    FactorReport report = solver->factorChecked(dataGpu.ptr);
    EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {5})) << kindName;
    EXPECT_FALSE(report.usable()) << kindName;
    EXPECT_EQ(report.failedLump, denseLump) << kindName << ": " << report.toString();
    EXPECT_EQ(report.failedParams, paramsOfSpans(*solver, lumpSpans)) << kindName;
    FactorReport later = solver->factorReport(dataGpu.ptr);
    EXPECT_EQ(later.failedLump, denseLump) << kindName;
    EXPECT_EQ(later.setAsideParams, report.setAsideParams) << kindName;
  }
}

// `factor` is unchanged: a bad block in the sparse elimination range spoils the factor, and is
// never taken for a parameter set aside (a zero block gives a zero first pivot)
TEST(DEVICE_SUITE(FactorChecked), PlainFactorDoesNotSetAside) {
  for (const auto& [kindName, kind] : kBadBlocks) {
    SolverPtr solver = makeSolver(kCudaOps, 3);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    vector<double> data = randomSpdData<double>(skel, 5);
    spoilDiagBlock(skel, data, 17, kind);
    spoilDiagBlock(skel, data, 31, kind);
    DevMirror<double> dataGpu(data);
    solver->factor(dataGpu.ptr);
    FactorReport report = solver->factorReport(dataGpu.ptr);
    EXPECT_FALSE(report.usable()) << kindName;
    EXPECT_TRUE(report.setAsideParams.empty()) << kindName;
    EXPECT_EQ(report.failedLump, skel.spanToLump[17]) << kindName;
    EXPECT_TRUE(solver->sparseElimParams(dataGpu.ptr, SparseElimSetAside).empty()) << kindName;
    EXPECT_EQ(solver->sparseElimParams(dataGpu.ptr, SparseElimSucceeded).size(), 58) << kindName;
  }
}

// partial factorization: only what was factored is reported
TEST(DEVICE_SUITE(FactorChecked), PartialFactor) {
  SolverPtr solver = makeSolver(kCudaOps, 3, {0, 60}, /* largeGrid = */ true);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  ASSERT_GT(skel.numLumps(), 65);
  for (int64_t upTo : {sparseElimEndSpan(*solver), skel.lumpToSpan[65]}) {
    vector<double> data = randomSpdData<double>(skel, 5);
    spoilDiagBlock(skel, data, 9, ZeroBlock);
    spoilDiagBlock(skel, data, 40, NaNBlock);
    spoilDiagBlock(skel, data, skel.numSpans() - 1, NegativeBlock);  // not factored
    DevMirror<double> dataGpu(data), fullGpu(data);
    FactorReport report = solver->factorUpToChecked(dataGpu.ptr, upTo);
    EXPECT_TRUE(report.usable()) << report.toString();
    EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {9, 40}));
    EXPECT_EQ(solver->factorReport(dataGpu.ptr, upTo).setAsideParams, report.setAsideParams);

    report = solver->factorChecked(fullGpu.ptr);
    EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {9, 40}));
    EXPECT_EQ(report.failedLump, skel.numLumps() - 1);
  }
}

// batched: one report per matrix, each with its own parameters set aside
template <typename T>
void testBatched() {
  SolverPtr solver = makeSolver(kCudaOps, 3, {0, 60}, /* largeGrid = */ true);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  ASSERT_GT(skel.numLumps(), 65);
  int64_t order = skel.order(), nRHS = 2;
  vector<vector<int64_t>> setAside{{}, {5, 17, 44}, {40}, {0, 59}};
  int batchSize = setAside.size();
  int64_t failedItem = 2, denseLump = 66;

  vector<vector<T>> datas(batchSize), rhsDatas(batchSize);
  vector<DevMirror<T>> datasGpu(batchSize), rhsDatasGpu(batchSize);
  vector<T*> dataPtrs(batchSize), rhsPtrs(batchSize);
  for (int q = 0; q < batchSize; q++) {
    datas[q] = randomSpdData<T>(skel, 5 + q);
    for (size_t i = 0; i < setAside[q].size(); i++) {
      spoilDiagBlock(skel, datas[q], setAside[q][i],
                     kBadBlocks[(q + i) % kBadBlocks.size()].second);
    }
    if (q == failedItem) {
      spoilDiagBlock(skel, datas[q], skel.lumpToSpan[denseLump], NegativeBlock);
    }
    rhsDatas[q] = randomData<T>(order * nRHS, -1.0, 1.0, 37 + q);
    datasGpu[q].load(datas[q]);
    rhsDatasGpu[q].load(rhsDatas[q]);
    dataPtrs[q] = datasGpu[q].ptr;
    rhsPtrs[q] = rhsDatasGpu[q].ptr;
  }

  vector<FactorReport> reports = solver->factorChecked(&dataPtrs);
  ASSERT_EQ((int)reports.size(), batchSize);
  vector<FactorReport> later = solver->factorReport(&dataPtrs);
  ASSERT_EQ((int)later.size(), batchSize);
  solver->solve(&dataPtrs, &rhsPtrs, order, nRHS);

  T tol = sizeof(T) == 8 ? T(1e-9) : T(2e-3);
  for (int q = 0; q < batchSize; q++) {
    EXPECT_EQ(reports[q].setAsideParams, paramsOfSpans(*solver, setAside[q])) << q;
    EXPECT_EQ(later[q].setAsideParams, reports[q].setAsideParams) << q;
    EXPECT_EQ(later[q].failedLump, reports[q].failedLump) << q;
    if (q == failedItem) {
      EXPECT_EQ(reports[q].failedLump, denseLump) << reports[q].toString();
      continue;
    }
    EXPECT_TRUE(reports[q].usable()) << q << ": " << reports[q].toString();
    Matrix<T> rhs = Eigen::Map<Matrix<T>>(rhsDatas[q].data(), order, nRHS);
    Matrix<T> expected = solveWithout(skel, datas[q], setAside[q], rhs);
    vector<T> sol(order * nRHS);
    rhsDatasGpu[q].get(sol);
    Matrix<T> solved = Eigen::Map<Matrix<T>>(sol.data(), order, nRHS);
    ASSERT_TRUE(solved.allFinite()) << q;
    EXPECT_LT((solved - expected).norm() / expected.norm(), tol) << q;
    for (int64_t span : setAside[q]) {
      EXPECT_TRUE(
          (solved.middleRows(skel.spanStart[span], skel.spanStart[span + 1] - skel.spanStart[span])
               .array() == T(0))
              .all())
          << q;
    }
  }
}

TEST(DEVICE_SUITE(FactorChecked), Batched_double) { testBatched<double>(); }

TEST(DEVICE_SUITE(FactorChecked), Batched_float) { testBatched<float>(); }
