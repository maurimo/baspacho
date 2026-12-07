/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

using MatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
using MatLd = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;

// random SPD matrix on the pattern of the factor, rows/cols scaled by 10^U(-spread, spread)
template <typename T>
static vector<T> randomSpdData(const CoalescedBlockMatrixSkel& skel, int64_t seed, double spread) {
  vector<T> data = randomData<T>(skel.dataSize(), -1.0, 1.0, seed);
  skel.damp(data, T(0), T(skel.order() * 1.5));
  mt19937 gen(seed + 1);
  uniform_real_distribution<double> dis(-spread, spread);
  vector<double> scale(skel.order());
  for (double& s : scale) {
    s = pow(10.0, dis(gen));
  }
  for (int64_t lump = 0; lump < skel.numLumps(); lump++) {
    int64_t w = skel.lumpStart[lump + 1] - skel.lumpStart[lump];
    for (int64_t c = skel.chainColPtr[lump]; c < skel.chainColPtr[lump + 1]; c++) {
      int64_t span = skel.chainRowSpan[c];
      int64_t h = skel.spanStart[span + 1] - skel.spanStart[span];
      for (int64_t r = 0; r < h; r++) {
        for (int64_t q = 0; q < w; q++) {
          data[skel.chainData[c] + r * w + q] *=
              scale[skel.spanStart[span] + r] * scale[skel.lumpStart[lump] + q];
        }
      }
    }
  }
  return data;
}

static MatLd denseInverse(const MatrixXd& a) {
  MatLd aLd = a.cast<long double>();
  return aLd.selfadjointView<Eigen::Lower>().llt().solve(MatLd::Identity(a.rows(), a.cols()));
}

// max over entries of |sigma - ref| / sqrt(ref_ii * ref_jj) (scale-invariant)
template <typename Mat>
static double normalizedError(const Mat& sigma, const MatLd& ref, int64_t row0, int64_t col0) {
  double err = 0;
  for (int64_t i = 0; i < sigma.rows(); i++) {
    for (int64_t j = 0; j < sigma.cols(); j++) {
      long double scale = sqrt(ref(row0 + i, row0 + i) * ref(col0 + j, col0 + j));
      err = max(err, double(fabsl((long double)sigma(i, j) - ref(row0 + i, col0 + j)) / scale));
    }
  }
  return err;
}

// error of every block of the pattern of L (in factor order) against `ref`, for lumps >= firstLump
template <typename T>
static double patternError(const CoalescedBlockMatrixSkel& skel, const T* sigma, const MatLd& ref,
                           int64_t firstLump = 0) {
  double err = 0;
  for (int64_t lump = firstLump; lump < skel.numLumps(); lump++) {
    int64_t w = skel.lumpStart[lump + 1] - skel.lumpStart[lump];
    for (int64_t c = skel.chainColPtr[lump]; c < skel.chainColPtr[lump + 1]; c++) {
      int64_t r = skel.chainRowSpan[c];
      int64_t h = skel.spanStart[r + 1] - skel.spanStart[r];
      Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> block(
          sigma + skel.chainData[c], h, w);
      // the lower half of the diagonal block, and full blocks below
      for (int64_t i = 0; i < h; i++) {
        for (int64_t q = 0; q < w; q++) {
          int64_t row = skel.spanStart[r] + i, col = skel.lumpStart[lump] + q;
          if (row >= col) {
            long double diff = fabsl((long double)block(i, q) - ref(row, col));
            err = max(err, double(diff / sqrtl(ref(row, row) * ref(col, col))));
          }
        }
      }
    }
  }
  return err;
}

static SolverPtr makeSolver(const vector<set<int64_t>>& columns, int64_t seed,
                            const vector<int64_t>& elimRanges = {}, int64_t maxParamSize = 6) {
  SparseStructure ss = columnsToCscStruct(columns).transpose();
  vector<int64_t> paramSizes = randomVec(ss.ptrs.size() - 1, 1, maxParamSize, seed);
  Settings settings;
  settings.findSparseEliminationRanges = !elimRanges.empty();
  settings.numThreads = 1;
  return createSolver(settings, paramSizes, ss, elimRanges);
}

struct Factored {
  vector<double> data;
  MatLd inverse;  // in factor order
};

static Factored factorRandom(const Solver& solver, int64_t seed, double spread) {
  Factored f;
  f.data = randomSpdData<double>(solver.skel(), seed, spread);
  f.inverse = denseInverse(solver.skel().densify(f.data));
  solver.factor(f.data.data());
  return f;
}

static SelectedInverseOptions opts(
    int numThreads, bool compensated = false, vector<int64_t> targets = {},
    int64_t inPlaceMinWidth = SelectedInverseOptions{}.inPlaceMinWidth) {
  SelectedInverseOptions o;
  o.numThreads = numThreads;
  o.compensated = compensated;
  o.targetParams = std::move(targets);
  o.inPlaceMinWidth = inPlaceMinWidth;
  return o;
}

// inPlaceMinWidth forcing each kernel on every lump: w x w temporaries, and in place
static const int64_t kKernels[] = {std::numeric_limits<int64_t>::max(), 0};

// supernodal factors of several topologies (with and without sparse elimination sets), with rows
// and columns scaled over 6 orders of magnitude
TEST(SelectedInverse, RandomSupernodalMatchesDenseInverse) {
  for (int64_t seed = 0; seed < 4; seed++) {
    vector<pair<string, SolverPtr>> solvers;
    solvers.emplace_back("flat",
                         makeSolver(SparseMatGenerator::genFlat(120, 0.04, seed).columns, seed));
    solvers.emplace_back(
        "grid", makeSolver(SparseMatGenerator::genGrid(12, 10, 0.8, 2, seed).columns, seed));
    solvers.emplace_back(
        "meridians",
        makeSolver(SparseMatGenerator::genMeridians(4, 25, 0.5, 3, 4, 3, 3, seed).columns, seed));
    auto withSchur = SparseMatGenerator::genLine(60, 0.4, 6, seed);
    withSchur.addSchurSet(150, 0.03);
    solvers.emplace_back("line+schur", makeSolver(withSchur.columns, seed, {0, 150}));

    for (const auto& [name, solver] : solvers) {
      Factored f = factorRandom(*solver, seed, 3.0);
      for (bool compensated : {false, true}) {
        for (int64_t minWidth : kKernels) {
          vector<double> sigma(solver->dataSize());
          solver->selectedInverse(f.data.data(), sigma.data(), opts(1, compensated, {}, minWidth));
          EXPECT_LE(patternError(solver->skel(), sigma.data(), f.inverse), 1e-12)
              << name << ", seed " << seed << ", compensated " << compensated << ", minWidth "
              << minWidth;
        }
      }
    }
  }
}

// float data, in plain and compensated (float-float) accumulation
TEST(SelectedInverse, FloatMatchesDenseInverse) {
  SolverPtr solver = makeSolver(SparseMatGenerator::genGrid(12, 10, 0.8, 2, 3).columns, 3);
  vector<float> data = randomSpdData<float>(solver->skel(), 3, 1.0);
  MatrixXd dense = solver->skel().densify(data).cast<double>();
  MatLd inverse = denseInverse(dense);
  solver->factor(data.data());
  for (bool compensated : {false, true}) {
    for (int64_t minWidth : kKernels) {
      vector<float> sigma(solver->dataSize());
      solver->selectedInverse(data.data(), sigma.data(), opts(3, compensated, {}, minWidth));
      EXPECT_LE(patternError(solver->skel(), sigma.data(), inverse), 1e-5)
          << "compensated " << compensated << ", minWidth " << minWidth;
    }
  }
}

// a wide dense tail (a clique of global parameters) over a sparse problem: the largest lumps go
// through the threaded tile kernels
TEST(SelectedInverse, LargeLumpsMatchDenseInverse) {
  auto gen = SparseMatGenerator::genLine(120, 0.5, 4, 7);
  const int64_t numDense = 160;
  const int64_t n = gen.columns.size();
  for (int64_t i = 0; i < numDense; i++) {
    set<int64_t> col;
    for (int64_t k = i; k < numDense; k++) {
      col.insert(n + k);
    }
    gen.columns.push_back(col);
  }
  for (int64_t j = 0; j < n; j += 3) {
    gen.columns[j].insert(n + j % numDense);
  }
  SolverPtr solver = makeSolver(gen.columns, 7);
  Factored f = factorRandom(*solver, 7, 2.0);
  for (bool compensated : {false, true}) {
    for (int64_t minWidth : kKernels) {
      vector<double> sigma(solver->dataSize());
      SelectedInverseStats stats =
          solver->selectedInverse(f.data.data(), sigma.data(), opts(4, compensated, {}, minWidth));
      EXPECT_GT(stats.numLargeLumps, 0);
      EXPECT_LE(patternError(solver->skel(), sigma.data(), f.inverse), 1e-12)
          << "compensated " << compensated << ", minWidth " << minWidth;
    }
  }
}

// only the ancestor closure of the targets is computed, it is enough for the target blocks, the
// output buffer can start at the first target's lump, and the factor is left untouched
TEST(SelectedInverse, TargetsOnlyComputeTheirAncestorClosure) {
  auto gen = SparseMatGenerator::genGrid(10, 10, 0.8, 2, 5);
  gen.addSchurSet(80, 0.05);
  SolverPtr solver = makeSolver(gen.columns, 5, {0, 80});
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  Factored f = factorRandom(*solver, 5, 1.0);
  const vector<double> factor = f.data;
  const vector<int64_t>& paramToSpan = solver->paramToSpan();

  const vector<int64_t> targets = {(int64_t)paramToSpan.size() / 3, 90, 7};
  int64_t firstSpan = paramToSpan[targets[0]];
  for (int64_t t : targets) {
    firstSpan = min(firstSpan, paramToSpan[t]);
  }
  int64_t firstLump = skel.spanToLump[firstSpan];
  int64_t offset = solver->spanMatrixOffset(skel.lumpToSpan[firstLump]);
  vector<double> sigma(solver->dataSize() - offset);
  SelectedInverseStats stats =
      solver->selectedInverse(f.data.data(), sigma.data() - offset, opts(2, false, targets));
  EXPECT_LT(stats.numLumpsInverted, stats.numLumps);
  EXPECT_EQ(factor, f.data);

  PermutedCoalescedAccessor acc = solver->accessor();
  for (int64_t a : targets) {
    for (int64_t b : targets) {
      if (paramToSpan[a] >= paramToSpan[b] && solver->isInFactorPattern(a, b)) {
        auto block = acc.block(sigma.data() - offset, a, b);
        EXPECT_LE(normalizedError(block, f.inverse, skel.spanStart[paramToSpan[a]],
                                  skel.spanStart[paramToSpan[b]]),
                  1e-12)
            << a << ", " << b;
      }
    }
  }
}

// A checked factor may be used for blocks whose ancestor closure contains no lump set aside. A
// lump set aside inside the closure is rejected before the output (or an in-place factor) changes.
TEST(SelectedInverse, RejectsSetAsideLumpsInComputedClosure) {
  auto gen = SparseMatGenerator::genGrid(10, 10, 0.8, 2, 5);
  gen.addSchurSet(80, 0.05);
  SolverPtr solver = makeSolver(gen.columns, 5, {0, 80});
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  vector<double> data = randomSpdData<double>(skel, 5, 0.0);

  // the diagonal block of a sparse-elimination span, as factorChecked sees it
  const int64_t setAsideSpan = 17;
  ASSERT_LT(setAsideSpan, skel.lumpToSpan[solver->sparseEliminationRanges().back()]);
  const int64_t setAsideLump = skel.spanToLump[setAsideSpan];
  const int64_t lumpSize = skel.lumpStart[setAsideLump + 1] - skel.lumpStart[setAsideLump];
  const int64_t spanSize = skel.spanStart[setAsideSpan + 1] - skel.spanStart[setAsideSpan];
  const int64_t chain =
      skel.chainColPtr[setAsideLump] + setAsideSpan - skel.lumpToSpan[setAsideLump];
  double* diag = data.data() + skel.chainData[chain] + skel.spanOffsetInLump[setAsideSpan];
  for (int64_t r = 0; r < spanSize; r++) {
    for (int64_t q = 0; q < spanSize; q++) {
      diag[r * lumpSize + q] = 0;
    }
  }
  FactorReport report = solver->factorChecked(data.data());
  ASSERT_TRUE(report.usable()) << report.toString();
  ASSERT_EQ(report.setAsideParams.size(), 1) << report.toString();

  vector<double> sigma(solver->dataSize(), 123.0);
  const vector<double> untouched = sigma;
  EXPECT_THROW(solver->selectedInverse(data.data(), sigma.data(), opts(2)), std::runtime_error);
  EXPECT_EQ(sigma, untouched);
  EXPECT_THROW(
      solver->selectedInverse(data.data(), sigma.data(), opts(2, true, report.setAsideParams)),
      std::runtime_error);
  EXPECT_EQ(sigma, untouched);

  vector<double> inPlace = data;
  EXPECT_THROW(solver->selectedInverse(inPlace.data(), inPlace.data(), opts(2)),
               std::runtime_error);
  EXPECT_EQ(inPlace, data);

  // a dense target does not need the set-aside point: its block is the inverse block of the
  // system with that point held fixed, which checked-factor solves give directly
  const int64_t denseParam = 90;
  solver->selectedInverse(data.data(), sigma.data(), opts(2, false, {denseParam}));
  const int64_t denseSpan = solver->paramToSpan()[denseParam];
  const int64_t row0 = skel.spanStart[denseSpan];
  const int64_t h = skel.spanStart[denseSpan + 1] - row0;
  vector<double> rhs(skel.order() * h, 0);
  for (int64_t j = 0; j < h; j++) {
    rhs[j * skel.order() + row0 + j] = 1;
  }
  solver->solve(data.data(), rhs.data(), skel.order(), h);
  auto block = solver->accessor().block(sigma.data(), denseParam, denseParam);
  for (int64_t i = 0; i < h; i++) {
    for (int64_t j = 0; j < h; j++) {
      EXPECT_NEAR(block(i, j), rhs[j * skel.order() + row0 + i], 1e-11) << i << ", " << j;
    }
  }
}

// in place, the factor becomes the inverse, bit-identical to a separate output buffer
TEST(SelectedInverse, InPlaceMatchesSeparateBuffer) {
  auto gen = SparseMatGenerator::genGrid(10, 10, 0.8, 2, 9);
  gen.addSchurSet(80, 0.05);
  SolverPtr solver = makeSolver(gen.columns, 9, {0, 80});
  Factored f = factorRandom(*solver, 9, 1.0);
  for (bool compensated : {false, true}) {
    for (int64_t minWidth : kKernels) {
      vector<double> separate(solver->dataSize());
      solver->selectedInverse(f.data.data(), separate.data(), opts(3, compensated, {}, minWidth));
      vector<double> inPlace = f.data;
      solver->selectedInverse(inPlace.data(), inPlace.data(), opts(3, compensated, {}, minWidth));
      EXPECT_EQ(inPlace, separate) << "compensated " << compensated << ", minWidth " << minWidth;
    }
  }
}

// block-diagonal matrix: the elimination forest has several roots, cross blocks are off-pattern
TEST(SelectedInverse, DisconnectedComponents) {
  vector<set<int64_t>> columns;
  for (int64_t comp = 0; comp < 4; comp++) {
    auto part = SparseMatGenerator::genGrid(6, 5, 0.8, 2, 11 + comp).columns;
    int64_t offset = columns.size();
    for (const auto& col : part) {
      set<int64_t> shifted;
      for (int64_t r : col) {
        shifted.insert(r + offset);
      }
      columns.push_back(shifted);
    }
  }
  SolverPtr solver = makeSolver(columns, 11);
  Factored f = factorRandom(*solver, 11, 2.0);
  vector<double> sigma(solver->dataSize());
  solver->selectedInverse(f.data.data(), sigma.data(), opts(3));
  EXPECT_LE(patternError(solver->skel(), sigma.data(), f.inverse), 1e-12);
  EXPECT_FALSE(solver->isInFactorPattern(0, columns.size() - 1));
}

// a large problem with a dense tail, so that levels hold many lumps and the largest lumps have
// their tiles spread over the threads: bit-identical at 1/3/8 threads
TEST(SelectedInverse, BitIdenticalAcrossThreadCounts) {
  auto gen = SparseMatGenerator::genGrid(24, 24, 0.9, 2, 3);
  gen.addSchurSet(600, 0.004);
  const int64_t numGlobal = 200;
  const int64_t n = gen.columns.size();
  for (int64_t i = 0; i < numGlobal; i++) {
    set<int64_t> col;
    for (int64_t k = i; k < numGlobal; k++) {
      col.insert(n + k);
    }
    gen.columns.push_back(col);
  }
  for (int64_t j = 600; j < n; j += 7) {
    for (int64_t i = 0; i < numGlobal; i += 13) {
      gen.columns[j].insert(n + i);
    }
  }
  SolverPtr solver = makeSolver(gen.columns, 3, {0, 600});
  vector<double> factor = randomSpdData<double>(solver->skel(), 3, 1.0);
  solver->factor(factor.data());

  for (bool compensated : {false, true}) {
    for (int64_t minWidth : kKernels) {
      vector<vector<double>> results;
      for (int numThreads : {1, 3, 8}) {
        vector<double> sigma(solver->dataSize());
        SelectedInverseStats stats = solver->selectedInverse(
            factor.data(), sigma.data(), opts(numThreads, compensated, {}, minWidth));
        EXPECT_GT(stats.maxRowsBelowDiagonal, 512);
        EXPECT_GT(stats.numLargeLumps, 0);
        results.push_back(sigma);
      }
      for (size_t i = 1; i < results.size(); i++) {
        EXPECT_EQ(0,
                  memcmp(results[0].data(), results[i].data(), results[0].size() * sizeof(double)))
            << "compensated " << compensated << ", minWidth " << minWidth << ", run " << i;
      }
    }
  }
}

// Linear least squares problem J^T J, with the structure of a visual-inertial bundle adjustment:
// poses (6) in a chain of gauge-invariant relative factors, one auxiliary variable (3) per pose,
// points (3, in a sparse elimination set) each observed by 3 consecutive poses, a global
// calibration (4) in the relative factors, and one calibration (4) per window of 10 poses in the
// observations of the window, with a tight prior. A weak prior on the first pose is the only
// gauge fix, so the poses drift (loose, strongly correlated), with tight calibrations under them.
struct TightUnderLooseProblem {
  vector<int64_t> paramSizes;
  vector<set<int64_t>> columns;                  // lower block pattern, by param
  map<pair<int64_t, int64_t>, MatrixXd> blocks;  // lower blocks of J^T J (row >= col)
  int64_t numPoints = 0;
  vector<vector<int64_t>> requests;  // {pose, aux} per pose, and each calibration

  void addTerm(const vector<pair<int64_t, MatrixXd>>& jac) {
    for (const auto& [a, ja] : jac) {
      for (const auto& [b, jb] : jac) {
        if (a >= b) {
          auto [it, inserted] = blocks.try_emplace({a, b}, MatrixXd::Zero(ja.cols(), jb.cols()));
          it->second += ja.transpose() * jb;
          columns[b].insert(a);
        }
      }
    }
  }

  TightUnderLooseProblem(int numPoses, int numPts, double gaugeWeight, double calibWeight,
                         int64_t seed) {
    mt19937 gen(seed);
    normal_distribution<double> dis;
    auto random = [&](int r, int c) {
      MatrixXd m(r, c);
      for (int i = 0; i < r; i++) {
        for (int j = 0; j < c; j++) {
          m(i, j) = dis(gen);
        }
      }
      return m;
    };
    // params: points first (sparse elimination set), then poses, aux, global calib, window calibs
    numPoints = numPts;
    const int numWindows = (numPoses + 9) / 10;
    auto point = [&](int i) { return (int64_t)i; };
    auto pose = [&](int i) { return (int64_t)numPts + i; };
    auto aux = [&](int i) { return (int64_t)numPts + numPoses + i; };
    const int64_t calib = numPts + 2 * numPoses;
    auto windowCalib = [&](int w) { return calib + 1 + w; };
    paramSizes.assign(numPts, 3);
    paramSizes.insert(paramSizes.end(), numPoses, 6);
    paramSizes.insert(paramSizes.end(), numPoses, 3);
    paramSizes.insert(paramSizes.end(), 1 + numWindows, 4);
    columns.resize(paramSizes.size());
    for (int64_t i = 0; i < (int64_t)paramSizes.size(); i++) {
      columns[i].insert(i);
    }

    addTerm({{pose(0), gaugeWeight * MatrixXd::Identity(6, 6)}});
    for (int w = 0; w < numWindows; w++) {
      addTerm({{windowCalib(w), calibWeight * MatrixXd::Identity(4, 4)}});
    }
    for (int i = 0; i + 1 < numPoses; i++) {
      MatrixXd m = random(9, 6);
      addTerm({{pose(i), -m},
               {pose(i + 1), m},
               {aux(i), random(9, 3)},
               {aux(i + 1), random(9, 3)},
               {calib, 0.1 * random(9, 4)}});
    }
    uniform_int_distribution<int> poseDis(0, numPoses - 1);
    for (int j = 0; j < numPts; j++) {
      int firstPose = min(poseDis(gen), numPoses - 3);
      for (int obs = 0; obs < 3; obs++) {
        MatrixXd a = random(2, 3);
        MatrixXd dPose = MatrixXd::Zero(2, 6);
        dPose.leftCols(3) = a;
        addTerm({{pose(firstPose + obs), dPose},
                 {point(j), -a},
                 {windowCalib(firstPose / 10), random(2, 4)}});
      }
    }
    for (int i = 0; i < numPoses; i++) {
      requests.push_back({pose(i), aux(i)});
    }
    for (int w = -1; w < numWindows; w++) {
      requests.push_back({w < 0 ? calib : windowCalib(w)});
    }
  }
};

// Adversarial: tight calibrations correlated with drifting poses. Against the exact inverse of the
// computed factor, plain accumulation reads the rounded entries of the inverse and loses digits on
// the tight blocks; compensated accumulation is as accurate as partial solves (which read L).
TEST(SelectedInverse, TightBlocksUnderLooseCoupledVariables) {
  TightUnderLooseProblem prob(80, 320, 1e-5, 1e4, 53);
  SparseStructure ss = columnsToCscStruct(prob.columns).transpose();
  Settings settings;
  settings.numThreads = 1;
  SolverPtr solver = createSolver(settings, prob.paramSizes, ss, {0, prob.numPoints});
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  const vector<int64_t>& paramToSpan = solver->paramToSpan();
  PermutedCoalescedAccessor acc = solver->accessor();
  vector<double> data(skel.dataSize(), 0.0);
  for (const auto& [rc, block] : prob.blocks) {
    acc.block(data.data(), rc.first, rc.second) = block;
  }
  solver->factor(data.data());

  // exact inverse of the computed factor, in long double: ref = L^-T L^-1, on the requested blocks
  MatrixXd l = skel.densify(data);
  MatLd lInv = l.cast<long double>().triangularView<Eigen::Lower>().solve(
      MatLd::Identity(l.rows(), l.cols()));
  MatLd ref = MatLd::Zero(l.rows(), l.cols());
  for (const auto& request : prob.requests) {
    vector<int64_t> rows;
    for (int64_t a : request) {
      for (int64_t k = 0; k < prob.paramSizes[a]; k++) {
        rows.push_back(skel.spanStart[paramToSpan[a]] + k);
      }
    }
    MatLd cols(l.rows(), rows.size());
    for (size_t k = 0; k < rows.size(); k++) {
      cols.col(k) = lInv.col(rows[k]);
    }
    MatLd block = cols.transpose() * cols;
    for (size_t i = 0; i < rows.size(); i++) {
      for (size_t j = 0; j < rows.size(); j++) {
        ref(rows[i], rows[j]) = block(i, j);
      }
    }
  }

  auto requestError = [&](auto&& blockOf) {
    double err = 0;
    for (const auto& request : prob.requests) {
      for (int64_t a : request) {
        for (int64_t b : request) {
          if (paramToSpan[a] >= paramToSpan[b]) {
            err = max(err, normalizedError(blockOf(a, b), ref, skel.spanStart[paramToSpan[a]],
                                           skel.spanStart[paramToSpan[b]]));
          }
        }
      }
    }
    return err;
  };

  double errors[2][2];  // [kernel][compensated]
  for (int kernel = 0; kernel < 2; kernel++) {
    for (bool compensated : {false, true}) {
      vector<double> sigma(skel.dataSize());
      solver->selectedInverse(data.data(), sigma.data(),
                              opts(4, compensated, {}, kKernels[kernel]));
      errors[kernel][compensated] = requestError([&](int64_t a, int64_t b) -> MatrixXd {
        EXPECT_TRUE(solver->isInFactorPattern(a, b));
        return acc.block(sigma.data(), a, b);
      });
    }
  }

  // partial solves: identity columns of each request's parameters, solved from the request's lump
  vector<pair<int64_t, int64_t>> columnStartAndRow;  // (start span, identity row)
  map<int64_t, int64_t> columnOfRow;
  for (const auto& request : prob.requests) {
    int64_t minSpan = skel.numSpans();
    for (int64_t a : request) {
      minSpan = min(minSpan, paramToSpan[a]);
    }
    int64_t startSpan = skel.lumpToSpan[skel.spanToLump[minSpan]];
    for (int64_t a : request) {
      for (int64_t k = 0; k < prob.paramSizes[a]; k++) {
        columnStartAndRow.emplace_back(startSpan, skel.spanStart[paramToSpan[a]] + k);
      }
    }
  }
  sort(columnStartAndRow.begin(), columnStartAndRow.end());
  const int64_t order = skel.order();
  const int nRHS = columnStartAndRow.size();
  MatrixXd mat = MatrixXd::Zero(order, nRHS);
  vector<int64_t> startSpans;
  for (int j = 0; j < nRHS; j++) {
    startSpans.push_back(columnStartAndRow[j].first);
    mat(columnStartAndRow[j].second, j) = 1.0;
    columnOfRow[columnStartAndRow[j].second] = j;
  }
  SolveCtxPtr<double> ctx = solver->createSolveCtx<double>(nRHS, data.data());
  solver->solveLFromMany(*ctx, data.data(), startSpans.data(), mat.data(), order, nRHS);
  solver->solveLtFromMany(*ctx, data.data(), startSpans.data(), mat.data(), order, nRHS);
  double partialError = requestError([&](int64_t a, int64_t b) -> MatrixXd {
    int64_t rowA = skel.spanStart[paramToSpan[a]], rowB = skel.spanStart[paramToSpan[b]];
    MatrixXd block(prob.paramSizes[a], prob.paramSizes[b]);
    for (int64_t k = 0; k < prob.paramSizes[b]; k++) {
      block.col(k) = mat.col(columnOfRow.at(rowB + k)).segment(rowA, prob.paramSizes[a]);
    }
    return block;
  });

  // (measured: plain 3.5e-5, compensated 1.5e-10, partial solves 9.4e-11 on a similar problem)
  for (int kernel = 0; kernel < 2; kernel++) {
    EXPECT_GT(errors[kernel][false], 1e-6) << "the breaking case for plain accumulation";
    EXPECT_LE(errors[kernel][true], 1e-9);
    EXPECT_LE(errors[kernel][true], 4 * partialError + 1e-12)
        << "kernel " << kernel << ": plain " << errors[kernel][false] << ", compensated "
        << errors[kernel][true] << ", partial " << partialError;
  }
}
