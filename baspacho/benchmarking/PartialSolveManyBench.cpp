/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Many partial solves from different spans (as when extracting covariance blocks): one
// `solveLFrom` + `solveLtFrom` per request, against `solveLFromMany` + `solveLtFromMany` on chunks
// of requests (one pass over the factor per chunk).

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

using MatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;

int main(int argc, char** argv) {
  int64_t gridSize = argc > 1 ? atoll(argv[1]) : 150;
  int64_t numRequests = argc > 2 ? atoll(argv[2]) : 400;
  int64_t chunkColumns = argc > 3 ? atoll(argv[3]) : 256;
  const int nRHS = 6;

  // poses (size 6) on a grid, each connected to its 8 neighbors
  auto gen = SparseMatGenerator::genGrid(gridSize, gridSize, 1.0, 1, 37);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  vector<int64_t> paramSize(ss.ptrs.size() - 1, nRHS);
  Settings settings;
  settings.numThreads = 1;
  SolverPtr solver = createSolver(settings, paramSize, ss);
  vector<double> factor = randomData<double>(solver->skel().dataSize(), -1.0, 1.0, 39);
  solver->skel().damp(factor, 0.0, double(solver->order()) * 1.5);
  solver->factor(factor.data());
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  const int64_t order = solver->order();

  // requests spread over the lumps: the covariance column block of the lump's first span
  vector<int64_t> starts;
  int64_t num = std::min(numRequests, skel.numLumps());
  for (int64_t i = 0; i < num; i++) {
    starts.push_back(skel.lumpToSpan[i * skel.numLumps() / num]);
  }
  cout << "order " << order << ", factor " << skel.dataSize() * sizeof(double) / 1e6 << " MB, "
       << num << " requests of " << nRHS << " columns, chunks of " << chunkColumns << " columns"
       << endl;

  // one pass per request
  vector<MatrixXd> perRequest(num);
  auto t0 = chrono::steady_clock::now();
  {
    SolveCtxPtr<double> ctx = solver->createSolveCtx<double>(nRHS, factor.data());
    for (int64_t i = 0; i < num; i++) {
      int64_t offset = solver->spanVectorOffset(starts[i]);
      MatrixXd& mat = perRequest[i];
      mat = MatrixXd::Zero(order - offset, nRHS);
      mat.topRows(nRHS).setIdentity();
      solver->solveLFrom(*ctx, factor.data(), starts[i], mat.data() - offset, mat.rows(), nRHS);
      solver->solveLtFrom(*ctx, factor.data(), starts[i], mat.data() - offset, mat.rows(), nRHS);
    }
  }
  double perRequestTime = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

  // batched, by chunks of consecutive requests
  double maxDiff = 0;
  int64_t requestsPerChunk = std::max<int64_t>(1, chunkColumns / nRHS);
  t0 = chrono::steady_clock::now();
  double compareTime = 0;
  for (int64_t c = 0; c < num; c += requestsPerChunk) {
    int64_t cEnd = std::min(num, c + requestsPerChunk);
    int numCols = (cEnd - c) * nRHS;
    int64_t offset = solver->spanVectorOffset(starts[c]);
    MatrixXd mat = MatrixXd::Zero(order - offset, numCols);
    vector<int64_t> colStarts;
    for (int64_t i = c; i < cEnd; i++) {
      int64_t off = solver->spanVectorOffset(starts[i]) - offset;
      mat.block(off, (i - c) * nRHS, nRHS, nRHS).setIdentity();
      colStarts.insert(colStarts.end(), nRHS, starts[i]);
    }
    SolveCtxPtr<double> ctx = solver->createSolveCtx<double>(numCols, factor.data());
    solver->solveLFromMany(*ctx, factor.data(), colStarts.data(), mat.data() - offset, mat.rows(),
                           numCols);
    solver->solveLtFromMany(*ctx, factor.data(), colStarts.data(), mat.data() - offset, mat.rows(),
                            numCols);
    auto tc = chrono::steady_clock::now();
    for (int64_t i = c; i < cEnd; i++) {
      int64_t off = solver->spanVectorOffset(starts[i]) - offset;
      MatrixXd diff = mat.block(off, (i - c) * nRHS, order - offset - off, nRHS) - perRequest[i];
      maxDiff = std::max(maxDiff,
                         diff.lpNorm<Eigen::Infinity>() / perRequest[i].lpNorm<Eigen::Infinity>());
    }
    compareTime += chrono::duration<double>(chrono::steady_clock::now() - tc).count();
  }
  double batchedTime =
      chrono::duration<double>(chrono::steady_clock::now() - t0).count() - compareTime;

  cout << "one pass per request: " << perRequestTime << " s" << endl;
  cout << "batched:              " << batchedTime << " s (x" << perRequestTime / batchedTime
       << "), max relative difference " << maxDiff << endl;
  return 0;
}
