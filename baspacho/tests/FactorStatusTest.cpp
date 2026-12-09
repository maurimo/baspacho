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
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

template <typename T>
using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
template <typename T>
using StridedBlock = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
                                0, Eigen::OuterStride<>>;

// a grid with a sparse elimination set in front (so that both the sparse elimination and the dense
// supernodal code paths are exercised)
static SolverPtr makeSolver(const std::function<OpsPtr()>& genOps, int64_t seed) {
  auto gen = SparseMatGenerator::genGrid(8, 8, 0.8, 2, seed);
  gen.addSchurSet(60, 0.05);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 5, seed);
  Settings settings;
  settings.findSparseEliminationRanges = true;
  SolverPtr solver = createSolver(settings, paramSize, ss, {0, 60});
  // createSolver picks the backend from settings, rebuild with the requested ops
  vector<int64_t> elimRanges = solver->sparseEliminationRanges();
  vector<int64_t> permutation = solver->paramToSpan();
  return SolverPtr(new Solver(CoalescedBlockMatrixSkel(solver->skel()), std::move(elimRanges),
                              std::move(permutation), genOps()));
}

template <typename T>
static vector<T> randomSpdData(const CoalescedBlockMatrixSkel& skel, int64_t seed) {
  vector<T> data = randomData<T>(skel.dataSize(), -1.0, 1.0, seed);
  skel.damp(data, T(0.0), T(skel.order() * 1.5));
  return data;
}

// calls f(rowSpan, colSpan, block) for every block of the lower half (rowSpan >= colSpan)
template <typename T, typename F>
static void forEachBlock(const CoalescedBlockMatrixSkel& skel, T* data, F&& f) {
  for (int64_t lump = 0; lump < skel.numLumps(); lump++) {
    int64_t lumpSize = skel.lumpStart[lump + 1] - skel.lumpStart[lump];
    for (int64_t c = skel.chainColPtr[lump]; c < skel.chainColPtr[lump + 1]; c++) {
      int64_t r = skel.chainRowSpan[c];
      for (int64_t col = skel.lumpToSpan[lump]; col < skel.lumpToSpan[lump + 1] && col <= r;
           col++) {
        StridedBlock<T> block(data + skel.chainData[c] + skel.spanOffsetInLump[col],
                              skel.spanStart[r + 1] - skel.spanStart[r],
                              skel.spanStart[col + 1] - skel.spanStart[col],
                              Eigen::OuterStride<>(lumpSize));
        f(r, col, block);
      }
    }
  }
}

template <typename T>
static void setDiagBlock(const CoalescedBlockMatrixSkel& skel, vector<T>& data, int64_t span,
                         T diagValue) {
  forEachBlock(skel, data.data(), [&](int64_t r, int64_t c, auto& block) {
    if (r == span && c == span) {
      block.setIdentity();
      block *= diagValue;
    }
  });
}

template <typename T>
static void zeroCouplings(const CoalescedBlockMatrixSkel& skel, vector<T>& data, int64_t span) {
  forEachBlock(skel, data.data(), [&](int64_t r, int64_t c, auto& block) {
    if (r != c && (r == span || c == span)) {
      block.setZero();
    }
  });
}

// span in the sparse elimination set, and span in the dense (supernodal) part
static int64_t sparseElimEndSpan(const Solver& solver) {
  BASPACHO_CHECK_GE(solver.sparseEliminationRanges().size(), 2);
  return solver.skel().lumpToSpan[solver.sparseEliminationRanges().back()];
}
static int64_t sparseElimSpan(const Solver& solver) { return sparseElimEndSpan(solver) / 2; }
static int64_t denseSpan(const Solver& solver) {
  return (sparseElimEndSpan(solver) + solver.skel().numSpans()) / 2;
}

// first span from `span` whose lump has blocks below its diagonal block
static int64_t spanWithBlocksBelowLump(const CoalescedBlockMatrixSkel& skel, int64_t span) {
  for (; span < skel.numSpans(); span++) {
    int64_t lump = skel.spanToLump[span];
    if (skel.chainRowSpan[skel.chainColPtr[lump + 1] - 1] >= skel.lumpToSpan[lump + 1]) {
      return span;
    }
  }
  return -1;
}

static int64_t paramOfSpan(const Solver& solver, int64_t span) {
  const vector<int64_t>& perm = solver.paramToSpan();
  return find(perm.begin(), perm.end(), span) - perm.begin();
}

template <typename T>
static void expectFailureAt(const Solver& solver, const FactorStatus& status, int64_t span) {
  EXPECT_FALSE(status.ok()) << status.toString();
  EXPECT_EQ(status.span, span) << status.toString();
  EXPECT_EQ(status.lump, solver.skel().spanToLump[span]) << status.toString();
  EXPECT_EQ(status.param, paramOfSpan(solver, span)) << status.toString();
}

static const vector<pair<string, std::function<OpsPtr()>>> kBackends = {
    {"fast", [] { return fastOps(4); }},
    {"fast_1thread", [] { return fastOps(1); }},
    {"ref", [] { return simpleOps(); }},
};

// on a positive definite matrix the checked factor is the plain factor, and reports success
TEST(FactorStatus, SameFactorAsPlainFactor) {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 3);
    vector<double> data = randomSpdData<double>(solver->skel(), 5);
    vector<double> plain = data;
    solver->factor(plain.data());
    FactorStatus status = solver->factorChecked(data.data());
    EXPECT_TRUE(status.ok()) << name << ": " << status.toString();
    EXPECT_EQ(status.numZeroBlocksSetToIdentity, 0);
    EXPECT_EQ(data, plain) << name;
  }
}

template <typename T>
void testZeroBlockReported() {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 7);
    for (int64_t span : {sparseElimSpan(*solver), denseSpan(*solver)}) {
      vector<T> data = randomSpdData<T>(solver->skel(), 9);
      setDiagBlock(solver->skel(), data, span, T(0));
      FactorStatus status = solver->factorChecked(data.data());
      EXPECT_EQ(status.failure, FactorStatus::NonPositivePivot) << name << ", span " << span;
      expectFailureAt<T>(*solver, status, span);
    }
  }
}

TEST(FactorStatus, ZeroBlockReported_double) { testZeroBlockReported<double>(); }

TEST(FactorStatus, ZeroBlockReported_float) { testZeroBlockReported<float>(); }

// a negative eigenvalue: finite but wrong factor without the check
TEST(FactorStatus, NegativeEigenvalueReported) {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 11);
    for (int64_t span : {sparseElimSpan(*solver), denseSpan(*solver)}) {
      vector<double> data = randomSpdData<double>(solver->skel(), 13);
      forEachBlock(solver->skel(), data.data(), [&](int64_t r, int64_t c, auto& block) {
        if (r == span && c == span) {
          block(block.rows() - 1, block.cols() - 1) = -1.0;
        }
      });
      FactorStatus status = solver->factorChecked(data.data());
      EXPECT_EQ(status.failure, FactorStatus::NonPositivePivot) << name << ", span " << span;
      expectFailureAt<double>(*solver, status, span);
      int64_t lastRow = solver->skel().spanStart[span + 1] - 1;
      EXPECT_EQ(status.rowInLump, lastRow - solver->skel().lumpStart[status.lump]) << name;
    }
  }
}

// NaN in the input, off the diagonal (no pivot sees it first) or on it
TEST(FactorStatus, NaNInputReported) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 17);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    int numCases = 0;
    for (int64_t firstSpan : {sparseElimSpan(*solver), sparseElimEndSpan(*solver)}) {
      // the symbolic analysis may merge the dense part into lumps with no block below them
      int64_t span = spanWithBlocksBelowLump(skel, firstSpan);
      if (span < 0) {
        continue;
      }
      numCases++;
      int64_t nextLumpSpan = skel.lumpToSpan[skel.spanToLump[span] + 1];
      for (bool onDiagonal : {false, true}) {
        vector<double> data = randomSpdData<double>(skel, 19);
        bool placed = false;
        forEachBlock(skel, data.data(), [&](int64_t r, int64_t c, auto& block) {
          if (!placed && c == span && (onDiagonal ? r == span : r >= nextLumpSpan)) {
            block(0, 0) = nan;
            placed = true;
          }
        });
        ASSERT_TRUE(placed);
        FactorStatus status = solver->factorChecked(data.data());
        EXPECT_NE(status.failure, FactorStatus::None) << name << ", span " << span;
        expectFailureAt<double>(*solver, status, span);

        FactorOptions noFiniteCheck;
        noFiniteCheck.checkFinite = false;
        vector<double> data2 = randomSpdData<double>(skel, 19);
        placed = false;
        forEachBlock(skel, data2.data(), [&](int64_t r, int64_t c, auto& block) {
          if (!placed && c == span && (onDiagonal ? r == span : r >= nextLumpSpan)) {
            block(0, 0) = nan;
            placed = true;
          }
        });
        // without the finite check, a NaN off the diagonal is only seen later, if at all
        FactorStatus unchecked = solver->factorChecked(data2.data(), noFiniteCheck);
        if (unchecked.lump >= 0) {
          EXPECT_GE(unchecked.lump, status.lump) << name;
        }
      }
    }
    EXPECT_GT(numCases, 0) << name;
  }
}

// a parameter without information (zero, uncoupled block): reported by default, set to identity
// on request, leaving the solution of the other parameters unchanged
TEST(FactorStatus, UncoupledZeroBlockToIdentity) {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 23);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    for (int64_t span : {sparseElimSpan(*solver), denseSpan(*solver)}) {
      vector<double> data = randomSpdData<double>(skel, 29);
      setDiagBlock(skel, data, span, 0.0);
      zeroCouplings(skel, data, span);
      vector<double> withIdentity = data;
      setDiagBlock(skel, withIdentity, span, 1.0);
      Matrix<double> expectedMat = skel.densify(withIdentity);

      vector<double> unchanged = data;
      FactorStatus failed = solver->factorChecked(unchanged.data());
      expectFailureAt<double>(*solver, failed, span);

      FactorOptions options;
      options.zeroBlocksToIdentity = true;
      FactorStatus status = solver->factorChecked(data.data(), options);
      EXPECT_TRUE(status.ok()) << name << ": " << status.toString();
      EXPECT_EQ(status.numZeroBlocksSetToIdentity, 1) << name;

      Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(skel.order(), -1.0, 2.0);
      Eigen::VectorXd sol = rhs;
      solver->solve(data.data(), sol.data(), skel.order(), 1);
      Eigen::VectorXd expected = expectedMat.selfadjointView<Eigen::Lower>().llt().solve(rhs);
      EXPECT_LT((sol - expected).norm(), 1e-10 * expected.norm()) << name;
      int64_t start = skel.spanStart[span], size = skel.spanStart[span + 1] - start;
      EXPECT_EQ(sol.segment(start, size), rhs.segment(start, size)) << name;
    }
  }
}

// a zero block with a nonzero coupling is indefinite information: left alone and reported
TEST(FactorStatus, CoupledZeroBlockNotReplaced) {
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solver = makeSolver(genOps, 31);
    const CoalescedBlockMatrixSkel& skel = solver->skel();
    for (int64_t span : {sparseElimSpan(*solver), denseSpan(*solver)}) {
      vector<double> data = randomSpdData<double>(skel, 37);
      setDiagBlock(skel, data, span, 0.0);
      FactorOptions options;
      options.zeroBlocksToIdentity = true;
      FactorStatus status = solver->factorChecked(data.data(), options);
      EXPECT_EQ(status.numZeroBlocksSetToIdentity, 0) << name;
      EXPECT_EQ(status.failure, FactorStatus::NonPositivePivot) << name;
      expectFailureAt<double>(*solver, status, span);
    }
  }
}

// partial factor: only spans before the limit are considered and checked
TEST(FactorStatus, PartialFactorChecksFactoredSpansOnly) {
  SolverPtr solver = makeSolver([] { return fastOps(4); }, 41);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  int64_t upTo = sparseElimEndSpan(*solver);
  int64_t after = skel.numSpans() - 1;
  vector<double> data = randomSpdData<double>(skel, 43);
  setDiagBlock(skel, data, after, 0.0);
  zeroCouplings(skel, data, after);
  vector<double> plain = data;
  solver->factorUpTo(plain.data(), upTo);

  FactorOptions options;
  options.zeroBlocksToIdentity = true;
  FactorStatus status = solver->factorUpToChecked(data.data(), upTo, options);
  EXPECT_TRUE(status.ok()) << status.toString();
  EXPECT_EQ(status.numZeroBlocksSetToIdentity, 0);
  EXPECT_EQ(data, plain);
}
