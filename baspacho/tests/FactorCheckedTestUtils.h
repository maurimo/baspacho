/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// problems and helpers shared by the tests of the checked factorization on the various backends

#pragma once

#include <algorithm>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <vector>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

namespace factor_checked_test {

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

template <typename T>
using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
template <typename T>
using StridedBlock = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
                                0, Eigen::OuterStride<>>;

// the solver of `createSolver`, with the given backend
inline SolverPtr withOps(const Solver& solver, const std::function<OpsPtr()>& genOps) {
  vector<int64_t> elimRanges = solver.sparseEliminationRanges();
  vector<int64_t> permutation = solver.paramToSpan();
  return SolverPtr(new Solver(CoalescedBlockMatrixSkel(solver.skel()), std::move(elimRanges),
                              std::move(permutation), genOps()));
}

// a grid with a sparse elimination set of 60 parameters in front (so that both the sparse
// elimination and the dense supernodal code paths are exercised). The small grid is merged in
// one lump, the large one makes 11 of them.
inline SolverPtr makeSolver(const std::function<OpsPtr()>& genOps, int64_t seed,
                            const vector<int64_t>& elimRanges = {0, 60}, bool largeGrid = false) {
  auto gen = largeGrid ? SparseMatGenerator::genGrid(30, 10, 1.0, 1, seed)
                       : SparseMatGenerator::genGrid(8, 8, 0.8, 2, seed);
  gen.addSchurSet(60, 0.05);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 5, seed);
  Settings settings;
  settings.findSparseEliminationRanges = true;
  return withOps(*createSolver(settings, paramSize, ss, elimRanges), genOps);
}

// Three levels: 80 "points" (parameters 0..79), 40 parameters each connected to points which are
// connected to no other of them (so that they are independent also after the points are
// eliminated), and 12 parameters connected to everything. Two sparse elimination ranges, the
// second one depending on the first.
inline SolverPtr makeTwoLevelSolver(const std::function<OpsPtr()>& genOps) {
  int64_t numPoints = 80, numMid = 40, numTop = 12, n = numPoints + numMid + numTop;
  vector<set<int64_t>> columns(n);
  for (int64_t i = 0; i < n; i++) {
    columns[i].insert(i);
  }
  for (int64_t p = 0; p < numPoints; p++) {
    columns[p].insert(numPoints + p % numMid);
    columns[p].insert(numPoints + numMid + p % numTop);
    columns[p].insert(numPoints + numMid + (p * 5 + 1) % numTop);
  }
  for (int64_t m = 0; m < numMid; m++) {
    columns[numPoints + m].insert(numPoints + numMid + m % numTop);
    columns[numPoints + m].insert(numPoints + numMid + (m * 7 + 3) % numTop);
  }
  for (int64_t t = 0; t < numTop; t++) {
    for (int64_t u = t + 1; u < numTop; u++) {
      columns[numPoints + numMid + t].insert(numPoints + numMid + u);
    }
  }
  SparseStructure ss = columnsToCscStruct(columns).transpose();
  vector<int64_t> paramSize = randomVec(n, 2, 4, 11);
  return withOps(*createSolver({}, paramSize, ss, {0, numPoints, numPoints + numMid}), genOps);
}

template <typename T>
inline vector<T> randomSpdData(const CoalescedBlockMatrixSkel& skel, int64_t seed) {
  vector<T> data = randomData<T>(skel.dataSize(), -1.0, 1.0, seed);
  skel.damp(data, T(0.0), T(skel.order() * 1.5));
  return data;
}

// the diagonal block of a span, as stored (only its lower half is read by the factorization)
template <typename T>
inline StridedBlock<T> diagBlock(const CoalescedBlockMatrixSkel& skel, T* data, int64_t span) {
  int64_t lump = skel.spanToLump[span];
  int64_t lumpSize = skel.lumpStart[lump + 1] - skel.lumpStart[lump];
  int64_t spanSize = skel.spanStart[span + 1] - skel.spanStart[span];
  int64_t chain = skel.chainColPtr[lump] + (span - skel.lumpToSpan[lump]);
  return StridedBlock<T>(data + skel.chainData[chain] + skel.spanOffsetInLump[span], spanSize,
                         spanSize, Eigen::OuterStride<>(lumpSize));
}

inline int64_t sparseElimEndSpan(const Solver& solver) {
  BASPACHO_CHECK_GE(solver.sparseEliminationRanges().size(), 2);
  return solver.skel().lumpToSpan[solver.sparseEliminationRanges().back()];
}

inline vector<int64_t> paramsOfSpans(const Solver& solver, const vector<int64_t>& spans) {
  const vector<int64_t>& perm = solver.paramToSpan();
  vector<int64_t> params;
  for (int64_t span : spans) {
    params.push_back(perm.empty() ? span : find(perm.begin(), perm.end(), span) - perm.begin());
  }
  sort(params.begin(), params.end());
  return params;
}

// ways to make a diagonal block which cannot be eliminated
enum BadBlock { ZeroBlock, NegativeBlock, IndefiniteBlock, NaNBlock, InfBlock };
static const vector<pair<string, BadBlock>> kBadBlocks = {{"zero", ZeroBlock},
                                                          {"negative", NegativeBlock},
                                                          {"indefinite", IndefiniteBlock},
                                                          {"nan", NaNBlock},
                                                          {"inf", InfBlock}};

template <typename T>
inline void spoilDiagBlock(const CoalescedBlockMatrixSkel& skel, vector<T>& data, int64_t span,
                           BadBlock kind) {
  auto block = diagBlock(skel, data.data(), span);
  int64_t last = block.rows() - 1;
  switch (kind) {
    case ZeroBlock:
      block.setZero();
      break;
    case NegativeBlock:
      block.setIdentity();
      block *= T(-3);
      break;
    case IndefiniteBlock:  // the last pivot is the one which fails
      block.setIdentity();
      block(last, last) = T(-1);
      break;
    case NaNBlock:  // in the lower half, off the diagonal if the block has more than one row
      block(last, 0) = numeric_limits<T>::quiet_NaN();
      break;
    case InfBlock:
      block(last, last) = numeric_limits<T>::infinity();
      break;
  }
}

// Solution of the system without the rows and columns of the spans in `removed`, with zero in
// their entries: what a factor with these spans set aside must give. `origData` is the matrix.
template <typename T>
inline Matrix<T> solveWithout(const CoalescedBlockMatrixSkel& skel, const vector<T>& origData,
                              const vector<int64_t>& removed, const Matrix<T>& rhs) {
  Matrix<T> mat = skel.densify(origData, /* fillUpperHalf = */ true);
  vector<char> isRemoved(skel.order(), 0);
  for (int64_t span : removed) {
    fill(isRemoved.begin() + skel.spanStart[span], isRemoved.begin() + skel.spanStart[span + 1], 1);
  }
  vector<int64_t> kept;
  for (int64_t i = 0; i < skel.order(); i++) {
    if (!isRemoved[i]) {
      kept.push_back(i);
    }
  }
  Matrix<T> keptMat(kept.size(), kept.size()), keptRhs(kept.size(), rhs.cols());
  for (size_t i = 0; i < kept.size(); i++) {
    for (size_t j = 0; j < kept.size(); j++) {
      keptMat(i, j) = mat(kept[i], kept[j]);
    }
    keptRhs.row(i) = rhs.row(kept[i]);
  }
  Matrix<T> keptSol = keptMat.llt().solve(keptRhs);
  Matrix<T> sol = Matrix<T>::Zero(skel.order(), rhs.cols());
  for (size_t i = 0; i < kept.size(); i++) {
    sol.row(kept[i]) = keptSol.row(i);
  }
  return sol;
}

}  // namespace factor_checked_test
