/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <numeric>
#include "baspacho/baspacho/MetalDefs.h"
#include "baspacho/baspacho/Solver.h"
#include "baspacho/tests/FactorCheckedTestUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace factor_checked_test;
using namespace std;

static const std::function<OpsPtr()> kMetalOps = [] { return metalOps(); };

// (Metal is float only)

// factors `origData` on the device with `factorChecked`, expecting the spans in `setAside` to be
// set aside, and checks the report, the queries on the factor and the solutions
template <typename T>
static void checkSetAsideMetal(const Solver& solver, const vector<T>& origData,
                               const vector<int64_t>& setAside, const string& what) {
  const CoalescedBlockMatrixSkel& skel = solver.skel();
  MetalMirror<T> dataGpu(origData);
  FactorReport report = solver.factorChecked(dataGpu.ptr());
  vector<int64_t> expectedParams = paramsOfSpans(solver, setAside);
  EXPECT_TRUE(report.usable()) << what << ": " << report.toString();
  EXPECT_EQ(report.ok(), setAside.empty()) << what << ": " << report.toString();
  EXPECT_EQ(report.setAsideParams, expectedParams) << what << ": " << report.toString();
  EXPECT_EQ(report.failedLump, -1) << what;

  FactorReport later = solver.factorReport(dataGpu.ptr());
  EXPECT_EQ(later.setAsideParams, expectedParams) << what;
  EXPECT_EQ(later.failedLump, -1) << what;
  EXPECT_EQ(solver.sparseElimParams(dataGpu.ptr(), SparseElimSetAside), expectedParams) << what;
  EXPECT_EQ(solver.sparseElimParams(dataGpu.ptr(), SparseElimSucceeded).size(),
            solver.sparseElimParams().size() - setAside.size())
      << what;

  // the mark: the diagonal block of a span set aside is zero
  vector<T> data(origData.size());
  dataGpu.get(data);
  for (int64_t span : setAside) {
    EXPECT_TRUE((diagBlock(skel, data.data(), span).array() == T(0)).all()) << what;
  }

  T tol = T(2e-3);
  for (int nRHS : {1, 3}) {
    int64_t order = skel.order();
    vector<T> rhsData = randomData<T>(order * nRHS, -1.0, 1.0, 37 + nRHS);
    Matrix<T> rhs = Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS);
    Matrix<T> expected = solveWithout(skel, origData, setAside, rhs);

    vector<T> sol = rhsData;
    MetalMirror<T> solGpu(sol);
    solver.solve(dataGpu.ptr(), solGpu.ptr(), order, nRHS);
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
TEST(MetalFactorChecked, SameFactorAsPlainFactor) {
  SolverPtr solver = makeSolver(kMetalOps, 3);
  vector<float> data = randomSpdData<float>(solver->skel(), 5);
  MetalMirror<float> plainGpu(data), checkedGpu(data);
  solver->factor(plainGpu.ptr());
  FactorReport report = solver->factorChecked(checkedGpu.ptr());
  EXPECT_TRUE(report.ok()) << report.toString();
  vector<float> plain(data.size()), checked(data.size());
  plainGpu.get(plain);
  checkedGpu.get(checked);
  // (the dense part is assembled with atomic subtractions, in any order)
  int64_t elimDataEnd = solver->skel().chainData[solver->skel().chainColPtr[60]];
  EXPECT_TRUE(equal(plain.begin(), plain.begin() + elimDataEnd, checked.begin()));
  EXPECT_TRUE(solver->factorReport(plainGpu.ptr()).ok());
  EXPECT_EQ(solver->sparseElimParams(plainGpu.ptr(), SparseElimSucceeded),
            solver->sparseElimParams());
}

template <typename T>
void testSetAsideSolvesReducedSystem() {
  SolverPtr solver = makeSolver(kMetalOps, 3);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  vector<T> origData = randomSpdData<T>(skel, 5);

  checkSetAsideMetal(*solver, origData, {}, "none");
  for (const auto& [kindName, kind] : kBadBlocks) {
    vector<T> data = origData;
    vector<int64_t> spans{0, 23, 24, 59};
    for (int64_t span : spans) {
      spoilDiagBlock(skel, data, span, kind);
    }
    checkSetAsideMetal(*solver, data, spans, kindName);
  }

  vector<T> data = origData;
  vector<int64_t> spans;
  for (size_t i = 0; i < kBadBlocks.size(); i++) {
    spans.push_back(3 + 11 * i);
    spoilDiagBlock(skel, data, spans.back(), kBadBlocks[i].second);
  }
  checkSetAsideMetal(*solver, data, spans, "mixed");
}

TEST(MetalFactorChecked, SetAsideSolvesReducedSystem_float) {
  testSetAsideSolvesReducedSystem<float>();
}

// a parameter of the second sparse elimination range, whose block fails after the first range was
// eliminated into it (see FactorChecked.SetAsideInSecondRange)
TEST(MetalFactorChecked, SetAsideInSecondRange) {
  SolverPtr solver = makeTwoLevelSolver(kMetalOps);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  vector<float> data = randomSpdData<float>(skel, 5);
  checkSetAsideMetal(*solver, data, {}, "none");
  for (int64_t span : {83, 100, 119}) {
    auto block = diagBlock(skel, data.data(), span);
    block.setIdentity();
    block *= 1e-7f;
  }
  checkSetAsideMetal(*solver, data, {83, 100, 119}, "second range");
  spoilDiagBlock(skel, data, 7, ZeroBlock);
  spoilDiagBlock(skel, data, 20, NaNBlock);
  spoilDiagBlock(skel, data, 43, NegativeBlock);
  checkSetAsideMetal(*solver, data, {7, 20, 43, 83, 100, 119}, "both ranges");
}

// a failure after the sparse elimination ranges is reported with its lump, and spoils the factor
TEST(MetalFactorChecked, FailureInDensePartReported) {
  for (const auto& [kindName, kind] : kBadBlocks) {
    SolverPtr solver = makeSolver(kMetalOps, 3, {0, 60}, /* largeGrid = */ true);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    ASSERT_GT(skel.numLumps(), 65);
    vector<float> data = randomSpdData<float>(skel, 5);
    int64_t denseLump = 64;
    spoilDiagBlock(skel, data, skel.lumpToSpan[denseLump], kind);
    spoilDiagBlock(skel, data, 5, ZeroBlock);
    vector<int64_t> lumpSpans(skel.lumpToSpan[denseLump + 1] - skel.lumpToSpan[denseLump]);
    iota(lumpSpans.begin(), lumpSpans.end(), skel.lumpToSpan[denseLump]);

    MetalMirror<float> dataGpu(data);
    FactorReport report = solver->factorChecked(dataGpu.ptr());
    EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {5})) << kindName;
    EXPECT_FALSE(report.usable()) << kindName;
    EXPECT_EQ(report.failedLump, denseLump) << kindName << ": " << report.toString();
    EXPECT_EQ(report.failedParams, paramsOfSpans(*solver, lumpSpans)) << kindName;
    FactorReport later = solver->factorReport(dataGpu.ptr());
    EXPECT_EQ(later.failedLump, denseLump) << kindName;
    EXPECT_EQ(later.setAsideParams, report.setAsideParams) << kindName;
  }
}

// `factor` is unchanged: a bad block in the sparse elimination range spoils the factor, and is
// never taken for a parameter set aside (a zero block gives a zero first pivot)
TEST(MetalFactorChecked, PlainFactorDoesNotSetAside) {
  for (const auto& [kindName, kind] : kBadBlocks) {
    SolverPtr solver = makeSolver(kMetalOps, 3);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    vector<float> data = randomSpdData<float>(skel, 5);
    spoilDiagBlock(skel, data, 17, kind);
    spoilDiagBlock(skel, data, 31, kind);
    MetalMirror<float> dataGpu(data);
    solver->factor(dataGpu.ptr());
    FactorReport report = solver->factorReport(dataGpu.ptr());
    EXPECT_FALSE(report.usable()) << kindName;
    EXPECT_TRUE(report.setAsideParams.empty()) << kindName;
    EXPECT_EQ(report.failedLump, skel.spanToLump[17]) << kindName;
    EXPECT_TRUE(solver->sparseElimParams(dataGpu.ptr(), SparseElimSetAside).empty()) << kindName;
    EXPECT_EQ(solver->sparseElimParams(dataGpu.ptr(), SparseElimSucceeded).size(), 58) << kindName;
  }
}

// partial factorization: only what was factored is reported
TEST(MetalFactorChecked, PartialFactor) {
  SolverPtr solver = makeSolver(kMetalOps, 3, {0, 60}, /* largeGrid = */ true);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  ASSERT_GT(skel.numLumps(), 65);
  for (int64_t upTo : {sparseElimEndSpan(*solver), skel.lumpToSpan[65]}) {
    vector<float> data = randomSpdData<float>(skel, 5);
    spoilDiagBlock(skel, data, 9, ZeroBlock);
    spoilDiagBlock(skel, data, 40, NaNBlock);
    spoilDiagBlock(skel, data, skel.numSpans() - 1, NegativeBlock);  // not factored
    MetalMirror<float> dataGpu(data), fullGpu(data);
    FactorReport report = solver->factorUpToChecked(dataGpu.ptr(), upTo);
    EXPECT_TRUE(report.usable()) << report.toString();
    EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {9, 40}));
    EXPECT_EQ(solver->factorReport(dataGpu.ptr(), upTo).setAsideParams, report.setAsideParams);

    report = solver->factorChecked(fullGpu.ptr());
    EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {9, 40}));
    EXPECT_EQ(report.failedLump, skel.numLumps() - 1);
  }
}
