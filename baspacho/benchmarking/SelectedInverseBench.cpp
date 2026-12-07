/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Diagonal blocks of the inverse (marginal covariances of every parameter): selected inverse
// (plain and compensated, 1 and N threads) against batched partial solves on a sample of the
// parameters, extrapolated to all of them.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

using MatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;

static double secondsSince(chrono::steady_clock::time_point t0) {
  return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
  int64_t gridSize = argc > 1 ? atoll(argv[1]) : 150;
  int numThreads = argc > 2 ? atoi(argv[2]) : 8;
  int64_t numSampled = argc > 3 ? atoll(argv[3]) : 256;
  const int64_t paramSize = 6;

  // poses (size 6) on a grid, each connected to its 8 neighbors
  auto gen = SparseMatGenerator::genGrid(gridSize, gridSize, 1.0, 1, 37);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  int64_t numParams = ss.ptrs.size() - 1;
  Settings settings;
  settings.numThreads = numThreads;
  SolverPtr solver = createSolver(settings, vector<int64_t>(numParams, paramSize), ss);
  vector<double> factor = randomData<double>(solver->skel().dataSize(), -1.0, 1.0, 39);
  solver->skel().damp(factor, 0.0, double(solver->order()) * 1.5);
  solver->factor(factor.data());
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  cout << "order " << solver->order() << ", factor " << skel.dataSize() * sizeof(double) / 1e6
       << " MB, " << skel.numLumps() << " lumps" << endl;

  vector<double> sigma(skel.dataSize()), sigmaComp(skel.dataSize());
  for (bool compensated : {false, true}) {
    vector<double> first;
    for (int threads : {1, numThreads}) {
      SelectedInverseOptions options;
      options.numThreads = threads;
      options.compensated = compensated;
      vector<double>& out = compensated ? sigmaComp : sigma;
      auto t0 = chrono::steady_clock::now();
      SelectedInverseStats stats = solver->selectedInverse(factor.data(), out.data(), options);
      double t = secondsSince(t0);
      bool same = first.empty() || memcmp(first.data(), out.data(), out.size() * 8) == 0;
      if (first.empty()) {
        first = out;
      }
      cout << "selected inverse (" << (compensated ? "compensated" : "plain") << ", " << threads
           << " threads): " << t << " s, " << stats.numLevels << " levels, " << stats.numLargeLumps
           << " large lumps" << (same ? "" : " (DIFFERS from 1 thread)") << endl;
    }
  }

  // batched partial solves for a sample of parameters (identity columns, from their lumps)
  vector<int64_t> params;
  for (int64_t i = 0; i < numSampled; i++) {
    params.push_back(i * numParams / numSampled);
  }
  const vector<int64_t>& paramToSpan = solver->paramToSpan();
  sort(params.begin(), params.end(),
       [&](int64_t a, int64_t b) { return paramToSpan[a] < paramToSpan[b]; });
  vector<int64_t> startSpans;
  for (int64_t p : params) {
    startSpans.insert(startSpans.end(), paramSize,
                      skel.lumpToSpan[skel.spanToLump[paramToSpan[p]]]);
  }
  const int64_t order = solver->order();
  const int nRHS = startSpans.size();
  MatrixXd mat = MatrixXd::Zero(order, nRHS);
  for (size_t i = 0; i < params.size(); i++) {
    mat.block(skel.spanStart[paramToSpan[params[i]]], i * paramSize, paramSize, paramSize)
        .setIdentity();
  }
  auto t0 = chrono::steady_clock::now();
  SolveCtxPtr<double> ctx = solver->createSolveCtx<double>(nRHS, factor.data());
  solver->solveLFromMany(*ctx, factor.data(), startSpans.data(), mat.data(), order, nRHS);
  solver->solveLtFromMany(*ctx, factor.data(), startSpans.data(), mat.data(), order, nRHS);
  double t = secondsSince(t0);
  double maxDiff = 0, maxDiffComp = 0;
  PermutedCoalescedAccessor acc = solver->accessor();
  for (size_t i = 0; i < params.size(); i++) {
    MatrixXd ref =
        mat.block(skel.spanStart[paramToSpan[params[i]]], i * paramSize, paramSize, paramSize);
    double scale = ref.diagonal().maxCoeff();
    maxDiff = max(
        maxDiff,
        (MatrixXd(acc.diagBlock(sigma.data(), params[i])) - ref).lpNorm<Eigen::Infinity>() / scale);
    maxDiffComp =
        max(maxDiffComp,
            (MatrixXd(acc.diagBlock(sigmaComp.data(), params[i])) - ref).lpNorm<Eigen::Infinity>() /
                scale);
  }
  cout << "batched partial solves, " << params.size() << " parameters: " << t << " s ("
       << t * numParams / params.size() << " s extrapolated to all " << numParams << ")" << endl;
  cout << "max relative difference of the diagonal blocks: plain " << maxDiff << ", compensated "
       << maxDiffComp << endl;
  return 0;
}
