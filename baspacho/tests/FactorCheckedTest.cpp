/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <set>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/tests/FactorCheckedTestUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace factor_checked_test;
using namespace std;

static const vector<pair<string, std::function<OpsPtr()>>> kBackends = {
    {"fast", [] { return fastOps(4); }},
    {"fast_1thread", [] { return fastOps(1); }},
    {"ref", [] { return simpleOps(); }},
};

// factors `data` with `factorChecked`, expecting the spans in `setAside` to be set aside, and
// checks the report, the queries on the factor and the solutions (with 1 and 3 right-hand sides)
template <typename T>
static void checkSetAside(const Solver& solver, const vector<T>& origData,
                          const vector<int64_t>& setAside, const string& what) {
  const CoalescedBlockMatrixSkel& skel = solver.skel();
  vector<T> data = origData;
  FactorReport report = solver.factorChecked(data.data());
  vector<int64_t> expectedParams = paramsOfSpans(solver, setAside);
  EXPECT_TRUE(report.usable()) << what << ": " << report.toString();
  EXPECT_EQ(report.ok(), setAside.empty()) << what << ": " << report.toString();
  EXPECT_EQ(report.setAsideParams, expectedParams) << what << ": " << report.toString();
  EXPECT_EQ(report.failedLump, -1) << what;
  EXPECT_TRUE(report.failedParams.empty()) << what;

  // the same record is read from the factor, and from a copy of it
  vector<T> copy = data;
  FactorReport later = solver.factorReport(copy.data());
  EXPECT_EQ(later.setAsideParams, expectedParams) << what;
  EXPECT_EQ(later.failedLump, -1) << what;
  EXPECT_EQ(solver.sparseElimParams(copy.data(), SparseElimSetAside), expectedParams) << what;
  vector<int64_t> all = solver.sparseElimParams();
  EXPECT_EQ(solver.sparseElimParams(copy.data(), SparseElimAll), all) << what;
  vector<int64_t> succeeded;
  set_difference(all.begin(), all.end(), expectedParams.begin(), expectedParams.end(),
                 back_inserter(succeeded));
  EXPECT_EQ(solver.sparseElimParams(copy.data(), SparseElimSucceeded), succeeded) << what;

  // the mark: the diagonal block of a span set aside is zero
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
    solver.solve(data.data(), sol.data(), order, nRHS);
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

    // the two half solves give the same
    vector<T> sol2 = rhsData;
    solver.solveL(data.data(), sol2.data(), order, nRHS);
    solver.solveLt(data.data(), sol2.data(), order, nRHS);
    EXPECT_EQ(sol, sol2) << what << ", nRHS " << nRHS;
  }
}

// on a positive definite matrix the checked factor is the plain factor, and reports success
template <typename T>
void testSameFactorAsPlainFactor() {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 3);
    vector<T> data = randomSpdData<T>(solver->skel(), 5);
    vector<T> plain = data;
    solver->factor(plain.data());
    FactorReport report = solver->factorChecked(data.data());
    EXPECT_TRUE(report.ok()) << name << ": " << report.toString();
    EXPECT_TRUE(report.usable()) << name;
    EXPECT_EQ(report.toString(), "factorization ok");
    EXPECT_EQ(data, plain) << name;
    EXPECT_TRUE(solver->factorReport(plain.data()).ok()) << name;
    EXPECT_EQ(solver->sparseElimParams().size(), 60) << name;
    EXPECT_EQ(solver->sparseElimParams(plain.data(), SparseElimSucceeded),
              solver->sparseElimParams())
        << name;
    EXPECT_TRUE(solver->sparseElimParams(plain.data(), SparseElimSetAside).empty()) << name;
  }
}

TEST(FactorChecked, SameFactorAsPlainFactor_double) { testSameFactorAsPlainFactor<double>(); }

TEST(FactorChecked, SameFactorAsPlainFactor_float) { testSameFactorAsPlainFactor<float>(); }

// parameters of the sparse elimination range with a bad diagonal block are set aside: the
// solution is the one of the system without them
template <typename T>
void testSetAsideSolvesReducedSystem() {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 3);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    int64_t elimEnd = sparseElimEndSpan(*solver);
    ASSERT_EQ(elimEnd, 60);
    vector<T> origData = randomSpdData<T>(skel, 5);

    checkSetAside(*solver, origData, {}, name + ", none");
    for (const auto& [kindName, kind] : kBadBlocks) {
      for (const vector<int64_t>& spans :
           {vector<int64_t>{17}, vector<int64_t>{0, 23, 24, elimEnd - 1}}) {
        vector<T> data = origData;
        for (int64_t span : spans) {
          spoilDiagBlock(skel, data, span, kind);
        }
        checkSetAside(*solver, data, spans,
                      name + ", " + kindName + ", " + to_string(spans.size()) + " spans");
      }
    }

    // all the kinds together
    vector<T> data = origData;
    vector<int64_t> spans;
    for (size_t i = 0; i < kBadBlocks.size(); i++) {
      spans.push_back(3 + 11 * i);
      spoilDiagBlock(skel, data, spans.back(), kBadBlocks[i].second);
    }
    checkSetAside(*solver, data, spans, name + ", mixed");
  }
}

TEST(FactorChecked, SetAsideSolvesReducedSystem_double) {
  testSetAsideSolvesReducedSystem<double>();
}

TEST(FactorChecked, SetAsideSolvesReducedSystem_float) { testSetAsideSolvesReducedSystem<float>(); }

// the same with the range split in several ones
TEST(FactorChecked, SetAsideWithSplitRanges) {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 3, {0, 7, 30, 60});
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    ASSERT_EQ(solver->sparseEliminationRanges().size(), 4);
    vector<double> data = randomSpdData<double>(skel, 5);
    vector<int64_t> spans{2, 6, 7, 29, 45, 59};
    for (size_t i = 0; i < spans.size(); i++) {
      spoilDiagBlock(skel, data, spans[i], kBadBlocks[i % kBadBlocks.size()].second);
    }
    checkSetAside(*solver, data, spans, name);
  }
}

// A parameter of the second sparse elimination range is set aside when its block fails after the
// first range was eliminated into it, also if its block in the matrix is positive definite. The
// blocks of its row (in the columns of the first range) stay in the factor.
TEST(FactorChecked, SetAsideInSecondRange) {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeTwoLevelSolver(genOps);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    ASSERT_EQ(solver->sparseEliminationRanges(), (vector<int64_t>{0, 80, 120}));
    vector<double> origData = randomSpdData<double>(skel, 5);
    checkSetAside(*solver, origData, {}, name + ", none");

    // positive definite blocks, too small for what the first range subtracts from them
    vector<double> data = origData;
    vector<int64_t> spans{83, 100, 119};
    for (int64_t span : spans) {
      auto block = diagBlock(skel, data.data(), span);
      block.setIdentity();
      block *= 1e-7;
    }
    checkSetAside(*solver, data, spans, name + ", second range");

    // together with parameters of the first range, connected to the same ones (20 to 100, 43 to
    // 83, which still get what the other parameter connected to each of them subtracts) or not
    vector<int64_t> more{7, 20, 43, 83, 100, 119};
    spoilDiagBlock(skel, data, 7, ZeroBlock);
    spoilDiagBlock(skel, data, 20, NaNBlock);
    spoilDiagBlock(skel, data, 43, NegativeBlock);
    checkSetAside(*solver, data, more, name + ", both ranges");

    // with all the parameters connected to it set aside, 83 is eliminated: its block is positive
    // definite. It is then too small for the parameters after the ranges, where the factor fails
    spoilDiagBlock(skel, data, 3, ZeroBlock);
    FactorReport report = solver->factorChecked(data.data());
    EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {3, 7, 20, 43, 100, 119})) << name;
    EXPECT_EQ(report.failedLump, 120) << name;
  }
}

// a failure after the sparse elimination ranges is reported with its lump, and spoils the factor
TEST(FactorChecked, FailureInDensePartReported) {
  for (const auto& [name, genOps] : kBackends) {
    for (const auto& [kindName, kind] : kBadBlocks) {
      SolverPtr solver = makeSolver(genOps, 3, {0, 60}, /* largeGrid = */ true);
      const CoalescedBlockMatrixSkel& skel = solver->skel();
      ASSERT_GT(skel.numLumps(), 65);
      vector<double> data = randomSpdData<double>(skel, 5);
      // (the first span of a lump, as a failed lump with a zero first pivot must not be taken
      // for one set aside)
      int64_t denseLump = 64;
      int64_t denseSpan = skel.lumpToSpan[denseLump];
      spoilDiagBlock(skel, data, denseSpan, kind);
      spoilDiagBlock(skel, data, 5, ZeroBlock);

      vector<int64_t> lumpSpans(skel.lumpToSpan[denseLump + 1] - skel.lumpToSpan[denseLump]);
      iota(lumpSpans.begin(), lumpSpans.end(), skel.lumpToSpan[denseLump]);
      for (int checked = 0; checked < 2; checked++) {
        vector<double> factored = data;
        FactorReport report;
        if (checked) {
          report = solver->factorChecked(factored.data());
          EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {5}));
        } else {  // (the plain factor fails at the zero block in the sparse elimination range)
          vector<double> noZeroBlock = randomSpdData<double>(skel, 5);
          spoilDiagBlock(skel, noZeroBlock, denseSpan, kind);
          factored = noZeroBlock;
          solver->factor(factored.data());
          report = solver->factorReport(factored.data());
          EXPECT_TRUE(report.setAsideParams.empty());
        }
        string what = name + ", " + kindName + (checked ? ", checked" : ", plain");
        EXPECT_FALSE(report.usable()) << what;
        EXPECT_FALSE(report.ok()) << what;
        EXPECT_EQ(report.failedLump, denseLump) << what << ": " << report.toString();
        EXPECT_EQ(report.failedParams, paramsOfSpans(*solver, lumpSpans)) << what;
        EXPECT_NE(report.toString().find("lump " + to_string(denseLump)), string::npos) << what;

        // as with `factor`, the failure shows in the solution (but for an infinite entry on the
        // diagonal, which gives an infinite pivot and zeros: only the report tells)
        vector<double> sol = randomData<double>(skel.order(), -1.0, 1.0, 37);
        solver->solve(factored.data(), sol.data(), skel.order(), 1);
        EXPECT_EQ(Eigen::Map<Matrix<double>>(sol.data(), skel.order(), 1).allFinite(),
                  kind == InfBlock)
            << what;
      }
    }
  }
}

// `factor` is unchanged: a bad block in the sparse elimination range spoils the factor, and the
// report read from it says where
TEST(FactorChecked, PlainFactorDoesNotSetAside) {
  for (const auto& [name, genOps] : kBackends) {
    for (const auto& [kindName, kind] : kBadBlocks) {
      SolverPtr solver = makeSolver(genOps, 3);
      const CoalescedBlockMatrixSkel& skel = solver->skel();
      vector<double> data = randomSpdData<double>(skel, 5);
      spoilDiagBlock(skel, data, 17, kind);
      spoilDiagBlock(skel, data, 31, kind);
      solver->factor(data.data());
      FactorReport report = solver->factorReport(data.data());
      string what = name + ", " + kindName;
      EXPECT_FALSE(report.usable()) << what;
      EXPECT_TRUE(report.setAsideParams.empty()) << what;
      EXPECT_EQ(report.failedLump, skel.spanToLump[17]) << what;
      EXPECT_EQ(report.failedParams, paramsOfSpans(*solver, {17})) << what;
      EXPECT_TRUE(solver->sparseElimParams(data.data(), SparseElimSetAside).empty()) << what;
      EXPECT_EQ(solver->sparseElimParams(data.data(), SparseElimSucceeded).size(), 58) << what;
    }
  }
}

// partial factorization: only what was factored is reported, and the partial solves write zero
// for the parameters set aside
TEST(FactorChecked, PartialFactor) {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 3, {0, 60}, /* largeGrid = */ true);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    int64_t elimEnd = sparseElimEndSpan(*solver);
    ASSERT_GT(skel.numLumps(), 65);
    for (int64_t upTo : {elimEnd, skel.lumpToSpan[65]}) {
      vector<double> data = randomSpdData<double>(skel, 5);
      spoilDiagBlock(skel, data, 9, ZeroBlock);
      spoilDiagBlock(skel, data, 40, NaNBlock);
      spoilDiagBlock(skel, data, skel.numSpans() - 1, NegativeBlock);  // not factored
      vector<double> full = data;

      FactorReport report = solver->factorUpToChecked(data.data(), upTo);
      EXPECT_TRUE(report.usable()) << name << ": " << report.toString();
      EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {9, 40})) << name;
      FactorReport later = solver->factorReport(data.data(), upTo);
      EXPECT_TRUE(later.usable()) << name;
      EXPECT_EQ(later.setAsideParams, report.setAsideParams) << name;

      int64_t order = skel.order(), nRHS = 2;
      vector<double> vec = randomData<double>(order * nRHS, -1.0, 1.0, 37);
      solver->solveLUpTo(data.data(), upTo, vec.data(), order, nRHS);
      Eigen::Map<Matrix<double>> solved(vec.data(), order, nRHS);
      EXPECT_TRUE(solved.allFinite()) << name;
      for (int64_t span : {9, 40}) {
        EXPECT_TRUE(
            (solved
                 .middleRows(skel.spanStart[span], skel.spanStart[span + 1] - skel.spanStart[span])
                 .array() == 0.0)
                .all())
            << name;
      }
      solver->solveLtUpTo(data.data(), upTo, vec.data(), order, nRHS);
      EXPECT_TRUE(solved.allFinite()) << name;

      // the whole factorization finds the bad block at the end
      report = solver->factorChecked(full.data());
      EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, {9, 40})) << name;
      EXPECT_EQ(report.failedLump, skel.numLumps() - 1) << name;
    }
  }
}

// the parameters are the spans when the solver has no permutation
TEST(FactorChecked, NoPermutation) {
  SolverPtr permuted = makeSolver([] { return fastOps(1); }, 3, {0, 60}, /* largeGrid = */ true);
  vector<int64_t> elimRanges = permuted->sparseEliminationRanges();
  Solver solver(CoalescedBlockMatrixSkel(permuted->skel()), std::move(elimRanges), {}, fastOps(1));
  const CoalescedBlockMatrixSkel& skel = solver.skel();
  vector<double> data = randomSpdData<double>(skel, 5);
  spoilDiagBlock(skel, data, 4, ZeroBlock);
  spoilDiagBlock(skel, data, 33, NegativeBlock);
  int64_t denseLump = skel.numLumps() - 2;
  spoilDiagBlock(skel, data, skel.lumpToSpan[denseLump], NegativeBlock);
  FactorReport report = solver.factorChecked(data.data());
  EXPECT_EQ(report.setAsideParams, (vector<int64_t>{4, 33}));
  EXPECT_EQ(report.failedLump, denseLump);
  ASSERT_FALSE(report.failedParams.empty());
  EXPECT_EQ(report.failedParams[0], skel.lumpToSpan[denseLump]);
  EXPECT_EQ(solver.sparseElimParams().size(), 60);
  EXPECT_EQ(solver.sparseElimParams()[59], 59);
}

// A problem large enough for the sparse elimination, its solves and the reading of the report to
// run on several threads:
// same factor, report and solution with any number of threads (the lumps of a range are
// independent), and as the reference backend up to rounding
TEST(FactorChecked, ManyThreads) {
  int64_t numPoints = 20000, numCams = 24, n = numPoints + numCams;
  vector<set<int64_t>> columns(n);
  for (int64_t i = 0; i < n; i++) {
    columns[i].insert(i);
  }
  for (int64_t p = 0; p < numPoints; p++) {
    for (int64_t k = 0; k < 3; k++) {
      columns[p].insert(numPoints + (p * (2 * k + 1) + k) % numCams);
    }
  }
  for (int64_t c = 0; c < numCams; c++) {
    for (int64_t d = c + 1; d < numCams; d++) {
      columns[numPoints + c].insert(numPoints + d);
    }
  }
  SparseStructure ss = columnsToCscStruct(columns).transpose();
  vector<int64_t> paramSize(n, 3);
  fill(paramSize.begin() + numPoints, paramSize.end(), 6);
  SolverPtr refSolver = createSolver({}, paramSize, ss, {0, numPoints});
  const CoalescedBlockMatrixSkel& skel = refSolver->skel();
  vector<double> origData = randomSpdData<double>(skel, 5);
  vector<int64_t> spans;
  for (int64_t span = 13; span < numPoints; span += 97) {
    spans.push_back(span);
    spoilDiagBlock(skel, origData, span, kBadBlocks[spans.size() % kBadBlocks.size()].second);
  }
  int64_t order = skel.order(), nRHS = 2;
  vector<double> rhs = randomData<double>(order * nRHS, -1.0, 1.0, 37);

  vector<vector<double>> factors, sols;
  for (const auto& genOps : vector<std::function<OpsPtr()>>{
           [] { return simpleOps(); }, [] { return fastOps(1); }, [] { return fastOps(8); }}) {
    SolverPtr solver = withOps(*refSolver, genOps);
    vector<double> data = origData;
    FactorReport report = solver->factorChecked(data.data());
    EXPECT_TRUE(report.usable());
    EXPECT_EQ(report.setAsideParams, paramsOfSpans(*solver, spans));
    vector<double> sol = rhs;
    solver->solve(data.data(), sol.data(), order, nRHS);
    ASSERT_TRUE(Eigen::Map<Matrix<double>>(sol.data(), order, nRHS).allFinite());
    for (int64_t span : spans) {
      for (int64_t i = skel.spanStart[span]; i < skel.spanStart[span + 1]; i++) {
        ASSERT_EQ(sol[i], 0.0);
        ASSERT_EQ(sol[i + order], 0.0);
      }
    }
    factors.push_back(std::move(data));
    sols.push_back(std::move(sol));
  }
  Eigen::Map<Matrix<double>> refSol(sols[0].data(), order, nRHS);
  for (size_t i = 1; i < sols.size(); i++) {
    Eigen::Map<Matrix<double>> sol(sols[i].data(), order, nRHS);
    EXPECT_LT((sol - refSol).norm() / refSol.norm(), 1e-10);
  }
  // the sparse elimination part of the factor does not depend on the number of threads
  int64_t elimDataEnd = skel.chainData[skel.chainColPtr[numPoints]];
  EXPECT_TRUE(equal(factors[1].begin(), factors[1].begin() + elimDataEnd, factors[2].begin()));
}
