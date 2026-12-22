/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The device backend of the build (CUDA or ROCm, see TestingDevice.h) through `createSolver`:
// selected by its BackendType and by BackendAuto, factor and solve against a dense reference.

#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <vector>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingDevice.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

template <typename T>
using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

// a grid with 60 parameters in front connected to it (a sparse elimination set, if `elimSet`),
// factored and solved on the device, checked with the dense solution
template <typename T>
static void testFactorSolve(BackendType backend, bool elimSet, int nRHS, T tolerance) {
  auto gen = SparseMatGenerator::genGrid(12, 12, 1.0, 2, 71);
  gen.addSchurSet(60, 0.05);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 5, 73);
  Settings settings;
  settings.backend = backend;
  settings.findSparseEliminationRanges = elimSet;
  SolverPtr solver =
      createSolver(settings, paramSize, ss, elimSet ? vector<int64_t>{0, 60} : vector<int64_t>{});
  ASSERT_EQ(solver->sparseEliminationRanges().empty(), !elimSet);
  const int64_t order = solver->order();

  vector<T> data = randomData<T>(solver->dataSize(), -1.0, 1.0, 75);
  solver->skel().damp(data, T(0), T(order * 1.5));
  Matrix<T> dense = solver->skel().densify(data);
  vector<T> rhs = randomData<T>(order * nRHS, -1.0, 1.0, 77);
  Matrix<T> expected = dense.template selfadjointView<Eigen::Lower>().llt().solve(
      Eigen::Map<Matrix<T>>(rhs.data(), order, nRHS));

  DevMirror<T> dataGpu(data), rhsGpu(rhs);
  solver->factor(dataGpu.ptr);
  solver->solve(dataGpu.ptr, rhsGpu.ptr, order, nRHS);
  rhsGpu.get(rhs);
  Eigen::Map<Matrix<T>> solved(rhs.data(), order, nRHS);
  ASSERT_TRUE(solved.allFinite());
  EXPECT_LT((solved - expected).norm(), tolerance * expected.norm());
}

TEST(DEVICE_SUITE(Solver), FactorSolve_double) {
  for (bool elimSet : {false, true}) {
    for (int nRHS : {1, 5}) {
      testFactorSolve<double>(kDeviceBackend, elimSet, nRHS, 1e-10);
    }
  }
}

TEST(DEVICE_SUITE(Solver), FactorSolve_float) {
  for (bool elimSet : {false, true}) {
    for (int nRHS : {1, 5}) {
      testFactorSolve<float>(kDeviceBackend, elimSet, nRHS, 2e-4f);
    }
  }
}

// with a device available, BackendAuto is the device backend of the build: its solver takes
// device memory
TEST(DEVICE_SUITE(Solver), BackendAuto) {
  ASSERT_TRUE(deviceAvailable()) << "no " << kDeviceName << " device: the tests of the device "
                                 << "backend need one";
  EXPECT_EQ(detectBestBackend(), kDeviceBackend);
  testFactorSolve<double>(BackendAuto, true, 3, 1e-10);
  testFactorSolve<float>(BackendAuto, true, 3, 2e-4f);
}

// the default computation model of the backend is usable by every analysis
TEST(DEVICE_SUITE(Solver), DefaultComputationModel) {
  EXPECT_TRUE(defaultComputationModel(kDeviceBackend, 16).isNonNegative());
  for (AnalysisMode analysis : {AnalysisAuto, AnalysisFast, AnalysisExact, AnalysisRelaxed}) {
    SparseStructure ss = columnsToCscStruct(randomCols(80, 0.05, 79)).transpose();
    Settings settings;
    settings.backend = kDeviceBackend;
    settings.analysis = analysis;
    SolverPtr solver = createSolver(settings, randomVec(80, 2, 4, 81), ss);
    vector<double> data = randomData<double>(solver->dataSize(), -1.0, 1.0, 83);
    solver->skel().damp(data, 0.0, solver->order() * 1.5);
    DevMirror<double> dataGpu(data);
    solver->factor(dataGpu.ptr);
    dataGpu.get(data);
    EXPECT_TRUE(Eigen::Map<Eigen::VectorXd>(data.data(), data.size()).allFinite());
  }
}
