/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "baspacho/baspacho/AnalysisParallel.h"
#include "baspacho/baspacho/Solver.h"
#include <dispenso/parallel_for.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <sstream>
#include "baspacho/baspacho/ComputationModel.h"
#include "baspacho/baspacho/DebugMacros.h"
#include "baspacho/baspacho/EliminationTree.h"
#ifdef BASPACHO_USE_ROCM
#include "baspacho/baspacho/RocmOptions.h"
#endif
#include "baspacho/baspacho/Utils.h"

namespace BaSpaCho {

using namespace std;
using hrc = chrono::high_resolution_clock;
using tdelta = chrono::duration<double>;

namespace {
// Optional breakdown of symbolic-analysis timings, printed to stderr when the
// environment variable BASPACHO_ANALYSIS_TIMINGS is set.
struct AnalysisTimer {
  explicit AnalysisTimer(const char* label_)
      : label(label_), on(getenv("BASPACHO_ANALYSIS_TIMINGS") != nullptr), last(hrc::now()) {}
  void mark(const char* phase) {
    if (!on) {
      return;
    }
    auto now = hrc::now();
    phases.emplace_back(phase, tdelta(now - last).count());
    last = now;
  }
  ~AnalysisTimer() {
    if (!on) {
      return;
    }
    double tot = 0;
    fprintf(stderr, "[%s]", label);
    for (auto& [name, t] : phases) {
      fprintf(stderr, " %s=%.2fms", name, t * 1e3);
      tot += t;
    }
    fprintf(stderr, " total=%.2fms\n", tot * 1e3);
  }
  const char* label;
  bool on;
  hrc::time_point last;
  std::vector<std::pair<const char*, double>> phases;
};
}  // namespace

Solver::Solver(CoalescedBlockMatrixSkel&& factorSkel_, std::vector<int64_t>&& sparseElimRanges_,
               std::vector<int64_t>&& permutation_, OpsPtr&& ops_, int64_t canFactorUpTo_)
    : factorSkel(std::move(factorSkel_)),
      sparseElimRanges(std::move(sparseElimRanges_)),
      permutation(std::move(permutation_)),
      canFactorUpTo(canFactorUpTo_),
      ops(std::move(ops_)) {
  if (canFactorUpTo < 0) {
    canFactorUpTo = factorSkel.numSpans();
  }
  spanToParam.resize(permutation.size());
  for (size_t i = 0; i < permutation.size(); i++) {
    spanToParam[permutation[i]] = i;
  }
  AnalysisTimer timer("baspacho solver-init");
  symCtx = ops->createSymbolicCtx(factorSkel, permutation);
  timer.mark("symCtx");
  for (int64_t l = 0; l + 1 < (int64_t)sparseElimRanges.size(); l++) {
    elimCtxs.push_back(symCtx->prepareElimination(sparseElimRanges[l], sparseElimRanges[l + 1]));
  }
  timer.mark("prepElim");

  initElimination();
  timer.mark("initElim");

  int64_t numLumps = factorSkel.numLumps();
  rowsBelowDiag.resize(numLumps);
  maxRowsBelowDiagUpTo.assign(numLumps + 1, 0);
  maxRowsBelowDiagFrom.assign(numLumps + 1, 0);
  for (int64_t l = 0; l < numLumps; l++) {
    int64_t lumpSize = factorSkel.lumpStart[l + 1] - factorSkel.lumpStart[l];
    rowsBelowDiag[l] = factorSkel.chainRowsTillEnd[factorSkel.chainColPtr[l + 1] - 1] - lumpSize;
    maxRowsBelowDiagUpTo[l + 1] = max(maxRowsBelowDiagUpTo[l], rowsBelowDiag[l]);
  }
  for (int64_t l = numLumps - 1; l >= 0; l--) {
    maxRowsBelowDiagFrom[l] = max(maxRowsBelowDiagFrom[l + 1], rowsBelowDiag[l]);
  }
}

int64_t Solver::maxRowsBelowDiag(int64_t lumpBegin, int64_t lumpEnd) const {
  if (lumpBegin == 0) {
    return maxRowsBelowDiagUpTo[lumpEnd];
  } else if (lumpEnd == factorSkel.numLumps()) {
    return maxRowsBelowDiagFrom[lumpBegin];
  }
  int64_t retv = 0;
  for (int64_t l = lumpBegin; l < lumpEnd; l++) {
    retv = max(retv, rowsBelowDiag[l]);
  }
  return retv;
}

// a batched op (T = vector<S*>) with no matrix in the batch is a no-op: the GPU backends would
// launch kernels with empty grids
template <typename T>
static bool isEmptyBatch(const T* data) {
  return Batch<T>::getSize(data) == 0;
}

template <typename T>
void Solver::factorLump(NumericCtx<T>& numCtx, T* data, int64_t lump) const {
  int64_t lumpStart = factorSkel.lumpStart[lump];
  int64_t lumpSize = factorSkel.lumpStart[lump + 1] - lumpStart;
  int64_t chainColBegin = factorSkel.chainColPtr[lump];
  int64_t diagBlockOffset = factorSkel.chainData[chainColBegin];

  // compute lower diag cholesky dec on diagonal block
  numCtx.potrf(lumpSize, data, diagBlockOffset);

  int64_t boardColBegin = factorSkel.boardColPtr[lump];
  int64_t boardColEnd = factorSkel.boardColPtr[lump + 1];
  int64_t belowDiagChainColOrd = factorSkel.boardChainColOrd[boardColBegin + 1];
  int64_t numColChains = factorSkel.boardChainColOrd[boardColEnd - 1];
  int64_t belowDiagOffset = factorSkel.chainData[chainColBegin + belowDiagChainColOrd];
  int64_t numRowsBelowDiag = factorSkel.chainRowsTillEnd[chainColBegin + numColChains - 1] -
                             factorSkel.chainRowsTillEnd[chainColBegin + belowDiagChainColOrd - 1];
  if (numRowsBelowDiag == 0) {
    return;
  }

  numCtx.trsm(lumpSize, numRowsBelowDiag, data, diagBlockOffset, belowDiagOffset);
}

template <typename T>
void Solver::eliminateBoard(NumericCtx<T>& numCtx, T* data, int64_t ptr) const {
  int64_t origLump = factorSkel.boardColLump[ptr];
  int64_t boardIndexInCol = factorSkel.boardColOrd[ptr];

  int64_t origLumpSize = factorSkel.lumpStart[origLump + 1] - factorSkel.lumpStart[origLump];
  int64_t chainColBegin = factorSkel.chainColPtr[origLump];

  int64_t boardColBegin = factorSkel.boardColPtr[origLump];
  int64_t boardColEnd = factorSkel.boardColPtr[origLump + 1];

  int64_t belowDiagChainColOrd = factorSkel.boardChainColOrd[boardColBegin + boardIndexInCol];
  int64_t rowDataEnd0 = factorSkel.boardChainColOrd[boardColBegin + boardIndexInCol + 1];
  int64_t rowDataEnd1 = factorSkel.boardChainColOrd[boardColEnd - 1];

  int64_t belowDiagStart = factorSkel.chainData[chainColBegin + belowDiagChainColOrd];
  int64_t rectRowBegin = factorSkel.chainRowsTillEnd[chainColBegin + belowDiagChainColOrd - 1];
  int64_t numRowsSub = factorSkel.chainRowsTillEnd[chainColBegin + rowDataEnd0 - 1] - rectRowBegin;
  int64_t numRowsFull = factorSkel.chainRowsTillEnd[chainColBegin + rowDataEnd1 - 1] - rectRowBegin;

  numCtx.saveSyrkGemm(numRowsSub, numRowsFull, origLumpSize, data, belowDiagStart);

  int64_t targetLump = factorSkel.boardRowLump[boardColBegin + boardIndexInCol];
  int64_t targetLumpSize = factorSkel.lumpStart[targetLump + 1] - factorSkel.lumpStart[targetLump];
  int64_t srcColDataOffset = chainColBegin + belowDiagChainColOrd;
  int64_t numBlockRows = rowDataEnd1 - belowDiagChainColOrd;
  int64_t numBlockCols = rowDataEnd0 - belowDiagChainColOrd;

  numCtx.assemble(data, rectRowBegin,
                  targetLumpSize,    //
                  srcColDataOffset,  //
                  numRowsSub, numBlockRows, numBlockCols);
}

int64_t Solver::boardElimTempSize(int64_t lump, int64_t boardIndexInCol) const {
  int64_t chainColBegin = factorSkel.chainColPtr[lump];

  int64_t boardColBegin = factorSkel.boardColPtr[lump];
  int64_t boardColEnd = factorSkel.boardColPtr[lump + 1];

  int64_t belowDiagChainColOrd = factorSkel.boardChainColOrd[boardColBegin + boardIndexInCol];
  int64_t rowDataEnd0 = factorSkel.boardChainColOrd[boardColBegin + boardIndexInCol + 1];
  int64_t rowDataEnd1 = factorSkel.boardChainColOrd[boardColEnd - 1];

  int64_t rectRowBegin = factorSkel.chainRowsTillEnd[chainColBegin + belowDiagChainColOrd - 1];
  int64_t numRowsSub = factorSkel.chainRowsTillEnd[chainColBegin + rowDataEnd0 - 1] - rectRowBegin;
  int64_t numRowsFull = factorSkel.chainRowsTillEnd[chainColBegin + rowDataEnd1 - 1] - rectRowBegin;

  return numRowsSub * numRowsFull;
}

void Solver::initElimination() {
  int64_t denseOpsFromLump = sparseElimRanges.size() ? sparseElimRanges.back() : 0;

  startElimRowPtr.resize(factorSkel.chainColPtr.size() - 1 - denseOpsFromLump);
  maxElimTempSize = 0;
  for (int64_t l = denseOpsFromLump; l < (int64_t)factorSkel.chainColPtr.size() - 1; l++) {
    //  iterate over columns having a non-trivial a-block
    int64_t rPtr0 = factorSkel.boardRowPtr[l];
    int64_t rEnd0 = factorSkel.boardRowPtr[l + 1];
    BASPACHO_CHECK_EQ(factorSkel.boardColLump[rEnd0 - 1], l);
    while (factorSkel.boardColLump[rPtr0] < denseOpsFromLump) {
      rPtr0++;
    }
    BASPACHO_CHECK_LT(rPtr0,
                      rEnd0);  // will stop before end as l > denseOpsFromLump
    startElimRowPtr[l - denseOpsFromLump] = rPtr0;

    for (int64_t rPtr = startElimRowPtr[l - denseOpsFromLump],
                 rEnd = factorSkel.boardRowPtr[l + 1];      //
         rPtr < rEnd && factorSkel.boardColLump[rPtr] < l;  //
         rPtr++) {
      int64_t origLump = factorSkel.boardColLump[rPtr];
      int64_t boardIndexInCol = factorSkel.boardColOrd[rPtr];
      int64_t boardSNDataStart = factorSkel.boardColPtr[origLump];
      int64_t boardSNDataEnd = factorSkel.boardColPtr[origLump + 1];
      BASPACHO_CHECK_LT(boardIndexInCol, boardSNDataEnd - boardSNDataStart);
      BASPACHO_CHECK_EQ(l, factorSkel.boardRowLump[boardSNDataStart + boardIndexInCol]);
      maxElimTempSize = max(maxElimTempSize, boardElimTempSize(origLump, boardIndexInCol));
    }
  }
}

template <typename T>
void Solver::factor(T* data, bool verbose) const {
  factorUpTo(data, factorSkel.numSpans(), verbose);
}

template <typename T>
void Solver::factorUpTo(T* data, int64_t spanIndex, bool verbose) const {
  internalFactorRange(data, 0, spanIndex, verbose);
}

template <typename T>
void Solver::factorFrom(T* data, int64_t spanIndex, bool verbose) const {
  internalFactorRange(data, spanIndex, factorSkel.numSpans(), verbose);
}

template <typename T>
FactorReport Solver::factorChecked(T* data) const {
  return factorUpToChecked(data, factorSkel.numSpans());
}

template <typename T>
FactorReport Solver::factorUpToChecked(T* data, int64_t spanIndex) const {
  vector<FactorReport> reports;
  internalFactorRange(data, 0, spanIndex, false, &reports);
  return std::move(reports[0]);
}

template <typename T>
FactorReport Solver::factorReport(const T* data, int64_t spanIndex) const {
  return std::move(internalFactorReport(data, spanIndex)[0]);
}

template <typename T>
vector<FactorReport> Solver::factorChecked(vector<T*>* data) const {
  return factorUpToChecked(data, factorSkel.numSpans());
}

template <typename T>
vector<FactorReport> Solver::factorUpToChecked(vector<T*>* data, int64_t spanIndex) const {
  vector<FactorReport> reports;
  internalFactorRange(data, 0, spanIndex, false, &reports);
  return reports;
}

template <typename T>
vector<FactorReport> Solver::factorReport(const vector<T*>* data, int64_t spanIndex) const {
  return internalFactorReport(data, spanIndex);
}

template <typename T>
vector<FactorReport> Solver::internalFactorReport(const T* data, int64_t spanIndex) const {
  vector<FactorReport> reports;
  if (isEmptyBatch(data)) {
    return reports;  // batch of size 0, nothing to do
  }
  if (spanIndex < 0) {
    spanIndex = factorSkel.numSpans();
  }
  BASPACHO_CHECK_LT(spanIndex, (int64_t)factorSkel.spanOffsetInLump.size());
  BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[spanIndex], 0);
  NumericCtxPtr<T> numCtx = symCtx->createNumericCtx<T>(0, data);
  readFactorReports(*numCtx, data, factorSkel.spanToLump[spanIndex], reports);
  numCtx->finish();
  return reports;
}

vector<int64_t> Solver::paramsOfLump(int64_t lump) const {
  vector<int64_t> params;
  for (int64_t s = factorSkel.lumpToSpan[lump]; s < factorSkel.lumpToSpan[lump + 1]; s++) {
    params.push_back(spanToParam.empty() ? s : spanToParam[s]);
  }
  std::sort(params.begin(), params.end());
  return params;
}

template <typename T>
void Solver::readFactorReports(NumericCtx<T>& numCtx, const T* data, int64_t upToLump,
                               vector<FactorReport>& reports) const {
  int64_t batchSize = Batch<T>::getSize(data);
  int64_t sparseElimEnd = sparseElimRanges.empty() ? 0 : sparseElimRanges.back();
  vector<uint8_t> status(batchSize * upToLump);
  numCtx.lumpStatus(data, 0, upToLump, status.data());

  for (int64_t b = 0; b < batchSize; b++) {
    const uint8_t* lumpStatus = status.data() + b * upToLump;
    FactorReport report;
    for (int64_t l = 0; l < upToLump; l++) {
      if (lumpStatus[l] == LumpOk) {
        continue;
      }
      if (lumpStatus[l] == LumpSetAside && l < sparseElimEnd) {
        vector<int64_t> params = paramsOfLump(l);
        report.setAsideParams.insert(report.setAsideParams.end(), params.begin(), params.end());
      } else {  // (the lumps after the first failure are spoiled by it)
        report.failedLump = l;
        report.failedParams = paramsOfLump(l);
        break;
      }
    }
    std::sort(report.setAsideParams.begin(), report.setAsideParams.end());
    reports.push_back(std::move(report));
  }
}

vector<int64_t> Solver::sparseElimParams() const {
  vector<int64_t> params;
  int64_t sparseElimEnd = sparseElimRanges.empty() ? 0 : sparseElimRanges.back();
  for (int64_t s = 0; s < factorSkel.lumpToSpan[sparseElimEnd]; s++) {
    params.push_back(spanToParam.empty() ? s : spanToParam[s]);
  }
  std::sort(params.begin(), params.end());
  return params;
}

template <typename T>
vector<int64_t> Solver::sparseElimParams(const T* data, SparseElimSelect which) const {
  if (which == SparseElimAll) {
    return sparseElimParams();
  }
  int64_t sparseElimEnd = sparseElimRanges.empty() ? 0 : sparseElimRanges.back();
  vector<uint8_t> status(sparseElimEnd);
  NumericCtxPtr<T> numCtx = symCtx->createNumericCtx<T>(0, data);
  numCtx->lumpStatus(data, 0, sparseElimEnd, status.data());
  numCtx->finish();

  vector<int64_t> params;
  uint8_t selected = which == SparseElimSetAside ? LumpSetAside : LumpOk;
  for (int64_t l = 0; l < sparseElimEnd; l++) {
    if (status[l] == selected) {
      vector<int64_t> lumpParams = paramsOfLump(l);
      params.insert(params.end(), lumpParams.begin(), lumpParams.end());
    }
  }
  std::sort(params.begin(), params.end());
  return params;
}

std::string FactorReport::toString() const {
  std::stringstream ss;
  if (ok()) {
    ss << "factorization ok";
  }
  if (!setAsideParams.empty()) {
    ss << setAsideParams.size() << " parameters set aside (first: " << setAsideParams[0] << ")";
  }
  if (failedLump >= 0) {
    ss << (setAsideParams.empty() ? "" : "; ") << "lump " << failedLump
       << " not positive definite or not finite (parameters";
    for (int64_t p : failedParams) {
      ss << " " << p;
    }
    ss << ")";
  }
  return ss.str();
}

template <typename T>
void Solver::internalFactorRange(T* data, int64_t startSpanIndex, int64_t endSpanIndex,
                                 bool verbose, vector<FactorReport>* reports) const {
  if (isEmptyBatch(data)) {
    return;  // batch of size 0, nothing to do
  }
  BASPACHO_CHECK_GE(startSpanIndex, 0);
  BASPACHO_CHECK_LE(startSpanIndex, endSpanIndex);
  BASPACHO_CHECK_LT(endSpanIndex, (int64_t)factorSkel.spanOffsetInLump.size());
  BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[startSpanIndex], 0);
  BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[endSpanIndex], 0);
  BASPACHO_CHECK_LE(endSpanIndex, canFactorUpTo);
  int64_t startLump = factorSkel.spanToLump[startSpanIndex];
  int64_t upToLump = factorSkel.spanToLump[endSpanIndex];

  NumericCtxPtr<T> numCtx = symCtx->createNumericCtx<T>(maxElimTempSize, data);
  if (reports) {
    numCtx->setAsideFailedLumps();
  }

  for (int64_t l = 0; l + 1 < (int64_t)sparseElimRanges.size(); l++) {
    if (sparseElimRanges[l + 1] > upToLump) {
      BASPACHO_CHECK_EQ(sparseElimRanges[l], upToLump);
      if (reports) {
        readFactorReports(*numCtx, data, upToLump, *reports);
      }
      numCtx->finish();
      return;
    } else if (startLump > sparseElimRanges[l]) {
      BASPACHO_CHECK_GE(startLump, sparseElimRanges[l + 1]);
      continue;
    }
    if (verbose) {
      std::cout << "Elim set: " << l << " (" << sparseElimRanges[l] << ".."
                << sparseElimRanges[l + 1] << ")" << std::endl;
    }
    numCtx->doElimination(*elimCtxs[l], data, sparseElimRanges[l], sparseElimRanges[l + 1]);
  }

  int64_t denseOpsFromLump = sparseElimRanges.empty() ? 0 : sparseElimRanges.back();
  if (verbose) {
    std::cout << "Block-Fact from: " << denseOpsFromLump << std::endl;
  }

  for (int64_t l = std::max(startLump, denseOpsFromLump);
       l < (int64_t)factorSkel.chainColPtr.size() - 1; l++) {
    numCtx->prepareAssemble(l);

    //  iterate over columns having a non-trivial a-block
    for (int64_t rPtr = startElimRowPtr[l - denseOpsFromLump],
                 rEnd = factorSkel.boardRowPtr[l + 1] - 1;  // skip last (diag block)
         rPtr < rEnd; rPtr++) {
      int64_t origLump = factorSkel.boardColLump[rPtr];
      if (origLump >= upToLump) {
        break;
      } else if (origLump < startLump) {
        continue;
      }
      eliminateBoard(*numCtx, data, rPtr);
    }

    if (l < upToLump) {
      factorLump(*numCtx, data, l);
    }
  }

  if (reports) {
    readFactorReports(*numCtx, data, upToLump, *reports);
  }
  numCtx->finish();
}

template <typename T>
void Solver::solve(const T* matData, T* vecData, int64_t stride, int nRHS) const {
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  solve(*createSolveCtx<T>(nRHS, matData), matData, vecData, stride, nRHS);
}

template <typename T>
void Solver::solveL(const T* matData, T* vecData, int64_t stride, int nRHS) const {
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  solveLUpTo(matData, factorSkel.numSpans(), vecData, stride, nRHS);
}

template <typename T>
void Solver::solveLt(const T* matData, T* vecData, int64_t stride, int nRHS) const {
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  solveLtUpTo(matData, factorSkel.numSpans(), vecData, stride, nRHS);
}

template <typename T>
void Solver::solveLUpTo(const T* matData, int64_t spanIndex, T* vecData, int64_t stride,
                        int nRHS) const {
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  solveLUpTo(*createSolveCtx<T>(nRHS, matData), matData, spanIndex, vecData, stride, nRHS);
}

template <typename T>
void Solver::solveLtUpTo(const T* matData, int64_t spanIndex, T* vecData, int64_t stride,
                         int nRHS) const {
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  solveLtUpTo(*createSolveCtx<T>(nRHS, matData), matData, spanIndex, vecData, stride, nRHS);
}

template <typename T>
void Solver::solveLFrom(const T* matData, int64_t spanIndex, T* vecData, int64_t stride,
                        int nRHS) const {
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  solveLFrom(*createSolveCtx<T>(nRHS, matData), matData, spanIndex, vecData, stride, nRHS);
}

template <typename T>
void Solver::solveLtFrom(const T* matData, int64_t spanIndex, T* vecData, int64_t stride,
                         int nRHS) const {
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  solveLtFrom(*createSolveCtx<T>(nRHS, matData), matData, spanIndex, vecData, stride, nRHS);
}

template <typename T>
void Solver::addMvFrom(const T* matData, int64_t spanIndex, const T* inVecData, int64_t inStride,
                       T* outVecData, int64_t outStride, int nRHS, BaseType<T> alpha) const {
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  addMvFrom(*createSolveCtx<T>(nRHS, matData), matData, spanIndex, inVecData, inStride, outVecData,
            outStride, nRHS, alpha);
}

template <typename T>
void Solver::solve(SolveCtx<T>& slvCtx, const T* matData, T* vecData, int64_t stride,
                   int nRHS) const {
  BASPACHO_CHECK_EQ(slvCtx.numRHS, nRHS);
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  internalSolveLRange(slvCtx, matData, 0, factorSkel.numSpans(), vecData, stride, nRHS);
  internalSolveLtRange(slvCtx, matData, 0, factorSkel.numSpans(), vecData, stride, nRHS);
  slvCtx.finish();
}

template <typename T>
void Solver::solveL(SolveCtx<T>& slvCtx, const T* matData, T* vecData, int64_t stride,
                    int nRHS) const {
  solveLUpTo(slvCtx, matData, factorSkel.numSpans(), vecData, stride, nRHS);
}

template <typename T>
void Solver::solveLt(SolveCtx<T>& slvCtx, const T* matData, T* vecData, int64_t stride,
                     int nRHS) const {
  solveLtUpTo(slvCtx, matData, factorSkel.numSpans(), vecData, stride, nRHS);
}

template <typename T>
void Solver::solveLUpTo(SolveCtx<T>& slvCtx, const T* matData, int64_t spanIndex, T* vecData,
                        int64_t stride, int nRHS) const {
  BASPACHO_CHECK_EQ(slvCtx.numRHS, nRHS);
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  internalSolveLRange(slvCtx, matData, 0, spanIndex, vecData, stride, nRHS);
  slvCtx.finish();
}

template <typename T>
void Solver::solveLtUpTo(SolveCtx<T>& slvCtx, const T* matData, int64_t spanIndex, T* vecData,
                         int64_t stride, int nRHS) const {
  BASPACHO_CHECK_EQ(slvCtx.numRHS, nRHS);
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  internalSolveLtRange(slvCtx, matData, 0, spanIndex, vecData, stride, nRHS);
  slvCtx.finish();
}

template <typename T>
void Solver::solveLFrom(SolveCtx<T>& slvCtx, const T* matData, int64_t spanIndex, T* vecData,
                        int64_t stride, int nRHS) const {
  BASPACHO_CHECK_EQ(slvCtx.numRHS, nRHS);
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  internalSolveLRange(slvCtx, matData, spanIndex, factorSkel.numSpans(), vecData, stride, nRHS);
  slvCtx.finish();
}

template <typename T>
void Solver::solveLtFrom(SolveCtx<T>& slvCtx, const T* matData, int64_t spanIndex, T* vecData,
                         int64_t stride, int nRHS) const {
  BASPACHO_CHECK_EQ(slvCtx.numRHS, nRHS);
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  internalSolveLtRange(slvCtx, matData, spanIndex, factorSkel.numSpans(), vecData, stride, nRHS);
  slvCtx.finish();
}

static constexpr bool SparseElimSolve = true;

template <typename T>
void Solver::internalSolveLRange(SolveCtx<T>& slvCtx, const T* matData, int64_t startSpanIndex,
                                 int64_t endSpanIndex, T* vecData, int64_t stride, int nRHS) const {
  BASPACHO_CHECK_GE(startSpanIndex, 0);
  BASPACHO_CHECK_LE(startSpanIndex, endSpanIndex);
  BASPACHO_CHECK_LT(endSpanIndex, (int64_t)factorSkel.spanOffsetInLump.size());
  BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[startSpanIndex], 0);
  BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[endSpanIndex], 0);
  int64_t startLump = factorSkel.spanToLump[startSpanIndex];
  int64_t upToLump = factorSkel.spanToLump[endSpanIndex];

  int64_t denseOpsFromLump;
  if (SparseElimSolve) {
    for (int64_t l = 0; l + 1 < (int64_t)sparseElimRanges.size(); l++) {
      if (sparseElimRanges[l + 1] > upToLump) {
        BASPACHO_CHECK_EQ(sparseElimRanges[l], upToLump);
        return;
      } else if (startLump > sparseElimRanges[l]) {
        BASPACHO_CHECK_GE(startLump, sparseElimRanges[l + 1]);
        continue;
      }
      slvCtx.sparseElimSolveL(*elimCtxs[l], matData, sparseElimRanges[l], sparseElimRanges[l + 1],
                              vecData, stride);
    }

    denseOpsFromLump =
        std::max(startLump, (int64_t)(sparseElimRanges.empty() ? 0 : sparseElimRanges.back()));
  } else {
    denseOpsFromLump = startLump;
  }

  if (factorSkel.numSpans() == factorSkel.numLumps() && slvCtx.hasFragmentedOps() && nRHS == 1) {
    BASPACHO_CHECK_EQ(factorSkel.lumpToSpan[denseOpsFromLump], denseOpsFromLump);
    slvCtx.fragmentedSolveL(matData, denseOpsFromLump, upToLump, vecData);
  } else if (!slvCtx.solveLRange(matData, denseOpsFromLump, upToLump, vecData, stride)) {
    slvCtx.reserve(maxRowsBelowDiag(denseOpsFromLump, upToLump));
    for (int64_t l = denseOpsFromLump; l < upToLump; l++) {
      int64_t lumpStart = factorSkel.lumpStart[l];
      int64_t lumpSize = factorSkel.lumpStart[l + 1] - lumpStart;
      int64_t chainColBegin = factorSkel.chainColPtr[l];
      int64_t diagBlockOffset = factorSkel.chainData[chainColBegin];

      slvCtx.solveL(matData, diagBlockOffset, lumpSize, vecData, lumpStart, stride);

      int64_t boardColBegin = factorSkel.boardColPtr[l];
      int64_t boardColEnd = factorSkel.boardColPtr[l + 1];
      int64_t belowDiagChainColOrd = factorSkel.boardChainColOrd[boardColBegin + 1];
      int64_t numColChains = factorSkel.boardChainColOrd[boardColEnd - 1];
      int64_t belowDiagOffset = factorSkel.chainData[chainColBegin + belowDiagChainColOrd];
      int64_t numRowsBelowDiag =
          factorSkel.chainRowsTillEnd[chainColBegin + numColChains - 1] -
          factorSkel.chainRowsTillEnd[chainColBegin + belowDiagChainColOrd - 1];
      if (numRowsBelowDiag == 0) {
        continue;
      }

      slvCtx.gemv(matData, belowDiagOffset, numRowsBelowDiag, lumpSize, vecData, lumpStart, stride,
                  -1.0);

      int64_t chainColPtr = chainColBegin + belowDiagChainColOrd;
      slvCtx.assembleVec(chainColPtr, numColChains - belowDiagChainColOrd, vecData, stride);
    }
  }
}

template <typename T>
void Solver::internalSolveLtRange(SolveCtx<T>& slvCtx, const T* matData, int64_t startSpanIndex,
                                  int64_t endSpanIndex, T* vecData, int64_t stride,
                                  int nRHS) const {
  BASPACHO_CHECK_GE(startSpanIndex, 0);
  BASPACHO_CHECK_LE(startSpanIndex, endSpanIndex);
  BASPACHO_CHECK_LT(endSpanIndex, (int64_t)factorSkel.spanOffsetInLump.size());
  BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[startSpanIndex], 0);
  BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[endSpanIndex], 0);
  int64_t startLump = factorSkel.spanToLump[startSpanIndex];
  int64_t upToLump = factorSkel.spanToLump[endSpanIndex];

  int64_t denseOpsFromLump;
  if (SparseElimSolve) {
    denseOpsFromLump =
        std::max(startLump, (int64_t)(sparseElimRanges.empty() ? 0 : sparseElimRanges.back()));
  } else {
    denseOpsFromLump = 0;
  }

  // the fragmented ops index spans by lump: use them only if every lump up to `upToLump` holds
  // one span (lumps before `denseOpsFromLump` may hold several, eg. after merging)
  int64_t numSpans = factorSkel.lumpToSpan[upToLump] - factorSkel.lumpToSpan[denseOpsFromLump];
  if (factorSkel.lumpToSpan[denseOpsFromLump] == denseOpsFromLump &&
      numSpans == upToLump - denseOpsFromLump && slvCtx.hasFragmentedOps() && nRHS == 1) {
    slvCtx.fragmentedSolveLt(matData, denseOpsFromLump, upToLump, vecData);
  } else if (!slvCtx.solveLtRange(matData, denseOpsFromLump, upToLump, vecData, stride)) {
    slvCtx.reserve(maxRowsBelowDiag(denseOpsFromLump, upToLump));
    for (int64_t l = upToLump - 1; l >= denseOpsFromLump; l--) {
      int64_t lumpStart = factorSkel.lumpStart[l];
      int64_t lumpSize = factorSkel.lumpStart[l + 1] - lumpStart;
      int64_t chainColBegin = factorSkel.chainColPtr[l];

      int64_t boardColBegin = factorSkel.boardColPtr[l];
      int64_t boardColEnd = factorSkel.boardColPtr[l + 1];
      int64_t belowDiagChainColOrd = factorSkel.boardChainColOrd[boardColBegin + 1];
      int64_t numColChains = factorSkel.boardChainColOrd[boardColEnd - 1];
      int64_t belowDiagOffset = factorSkel.chainData[chainColBegin + belowDiagChainColOrd];
      int64_t numRowsBelowDiag =
          factorSkel.chainRowsTillEnd[chainColBegin + numColChains - 1] -
          factorSkel.chainRowsTillEnd[chainColBegin + belowDiagChainColOrd - 1];

      if (numRowsBelowDiag > 0) {
        int64_t chainColPtr = chainColBegin + belowDiagChainColOrd;
        slvCtx.assembleVecT(vecData, stride, chainColPtr, numColChains - belowDiagChainColOrd);

        slvCtx.gemvT(matData, belowDiagOffset, numRowsBelowDiag, lumpSize, vecData, lumpStart,
                     stride, -1.0);
      }

      int64_t diagBlockOffset = factorSkel.chainData[chainColBegin];
      slvCtx.solveLt(matData, diagBlockOffset, lumpSize, vecData, lumpStart, stride);
    }
  }

  if (SparseElimSolve) {
    for (int64_t l = (int64_t)sparseElimRanges.size() - 2; l >= 0; l--) {
      if (sparseElimRanges[l + 1] > upToLump) {
        BASPACHO_CHECK_LE(sparseElimRanges[l], upToLump);
        continue;
      } else if (sparseElimRanges[l] < startLump) {
        BASPACHO_CHECK_GE(startLump, sparseElimRanges[l + 1]);
        return;
      }
      slvCtx.sparseElimSolveLt(*elimCtxs[l], matData, sparseElimRanges[l], sparseElimRanges[l + 1],
                               vecData, stride);
    }
  }
}

vector<int64_t> Solver::startLumpsOfMany(const int64_t* startSpans, int nRHS) const {
  vector<int64_t> startLumps(nRHS);
  for (int j = 0; j < nRHS; j++) {
    BASPACHO_CHECK_GE(startSpans[j], 0);
    BASPACHO_CHECK_LT(startSpans[j], factorSkel.numSpans());
    BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[startSpans[j]], 0);
    BASPACHO_CHECK(j == 0 || startSpans[j - 1] <= startSpans[j]);
    startLumps[j] = factorSkel.spanToLump[startSpans[j]];
  }
  return startLumps;
}

// The columns active at lump `l` (those starting at or before it) are a prefix of the columns,
// so the per-lump kernels run on that prefix, restricting the context's right-hand sides.
// The lumps of the sparse elimination ranges go through the per-lump kernels too, so the ones
// set aside by `factorChecked` (zero diagonal block, zero blocks below it) are solved apart, by
// writing zero as `sparseElimSolveL`/`sparseElimSolveLt` do.
template <typename T>
void Solver::solveLFromMany(SolveCtx<T>& slvCtx, const T* matData, const int64_t* startSpans,
                            T* vecData, int64_t stride, int nRHS) const {
  BASPACHO_CHECK_EQ(slvCtx.numRHS, nRHS);
  if (nRHS == 0 || isEmptyBatch(matData)) {
    return;  // no columns, or batch of size 0: nothing to do
  }
  vector<int64_t> startLumps = startLumpsOfMany(startSpans, nRHS);
  int64_t numLumps = factorSkel.numLumps();
  int64_t sparseElimEnd = sparseElimRanges.empty() ? 0 : sparseElimRanges.back();
  slvCtx.reserve(maxRowsBelowDiag(startLumps[0], numLumps));
  if (!slvCtx.restrictRHS(nRHS)) {
    // backend without restriction: one pass per group of columns with the same start (each with
    // a context for the columns of the group)
    for (int j = 0; j < nRHS;) {
      int jEnd = j;
      while (jEnd < nRHS && startLumps[jEnd] == startLumps[j]) {
        jEnd++;
      }
      solveLFrom(matData, startSpans[j], vecData + j * stride, stride, jEnd - j);
      j = jEnd;
    }
    return;
  }

  int numActive = 0;
  for (int64_t l = startLumps[0]; l < numLumps; l++) {
    while (numActive < nRHS && startLumps[numActive] <= l) {
      numActive++;
    }
    slvCtx.restrictRHS(numActive);

    int64_t lumpStart = factorSkel.lumpStart[l];
    int64_t lumpSize = factorSkel.lumpStart[l + 1] - lumpStart;
    int64_t chainColBegin = factorSkel.chainColPtr[l];
    int64_t diagBlockOffset = factorSkel.chainData[chainColBegin];
    if (l < sparseElimEnd &&
        slvCtx.zeroIfSetAside(matData, diagBlockOffset, lumpSize, vecData, lumpStart, stride)) {
      continue;
    }
    slvCtx.solveL(matData, diagBlockOffset, lumpSize, vecData, lumpStart, stride);

    int64_t belowDiagChainColOrd = factorSkel.lumpToSpan[l + 1] - factorSkel.lumpToSpan[l];
    int64_t numColChains = factorSkel.chainColPtr[l + 1] - chainColBegin;
    if (rowsBelowDiag[l] == 0) {
      continue;
    }
    int64_t belowDiagOffset = factorSkel.chainData[chainColBegin + belowDiagChainColOrd];
    slvCtx.gemv(matData, belowDiagOffset, rowsBelowDiag[l], lumpSize, vecData, lumpStart, stride,
                -1.0);
    slvCtx.assembleVec(chainColBegin + belowDiagChainColOrd, numColChains - belowDiagChainColOrd,
                       vecData, stride);
  }
  slvCtx.restrictRHS(nRHS);
  slvCtx.finish();
}

template <typename T>
void Solver::solveLtFromMany(SolveCtx<T>& slvCtx, const T* matData, const int64_t* startSpans,
                             T* vecData, int64_t stride, int nRHS) const {
  BASPACHO_CHECK_EQ(slvCtx.numRHS, nRHS);
  if (nRHS == 0 || isEmptyBatch(matData)) {
    return;  // no columns, or batch of size 0: nothing to do
  }
  vector<int64_t> startLumps = startLumpsOfMany(startSpans, nRHS);
  int64_t numLumps = factorSkel.numLumps();
  int64_t sparseElimEnd = sparseElimRanges.empty() ? 0 : sparseElimRanges.back();
  slvCtx.reserve(maxRowsBelowDiag(startLumps[0], numLumps));
  if (!slvCtx.restrictRHS(nRHS)) {
    for (int j = 0; j < nRHS;) {
      int jEnd = j;
      while (jEnd < nRHS && startLumps[jEnd] == startLumps[j]) {
        jEnd++;
      }
      solveLtFrom(matData, startSpans[j], vecData + j * stride, stride, jEnd - j);
      j = jEnd;
    }
    return;
  }

  int numActive = nRHS;
  for (int64_t l = numLumps - 1; l >= startLumps[0]; l--) {
    while (startLumps[numActive - 1] > l) {
      numActive--;
    }
    slvCtx.restrictRHS(numActive);

    int64_t lumpStart = factorSkel.lumpStart[l];
    int64_t lumpSize = factorSkel.lumpStart[l + 1] - lumpStart;
    int64_t chainColBegin = factorSkel.chainColPtr[l];
    int64_t diagBlockOffset = factorSkel.chainData[chainColBegin];
    if (l < sparseElimEnd &&
        slvCtx.zeroIfSetAside(matData, diagBlockOffset, lumpSize, vecData, lumpStart, stride)) {
      continue;
    }
    int64_t belowDiagChainColOrd = factorSkel.lumpToSpan[l + 1] - factorSkel.lumpToSpan[l];
    int64_t numColChains = factorSkel.chainColPtr[l + 1] - chainColBegin;
    if (rowsBelowDiag[l] > 0) {
      int64_t belowDiagOffset = factorSkel.chainData[chainColBegin + belowDiagChainColOrd];
      slvCtx.assembleVecT(vecData, stride, chainColBegin + belowDiagChainColOrd,
                          numColChains - belowDiagChainColOrd);
      slvCtx.gemvT(matData, belowDiagOffset, rowsBelowDiag[l], lumpSize, vecData, lumpStart, stride,
                   -1.0);
    }
    slvCtx.solveLt(matData, diagBlockOffset, lumpSize, vecData, lumpStart, stride);
  }
  slvCtx.restrictRHS(nRHS);
  slvCtx.finish();
}

template <typename T>
void Solver::addMvFrom(SolveCtx<T>& slvCtx, const T* matData, int64_t spanIndex, const T* inVecData,
                       int64_t inStride, T* outVecData, int64_t outStride, int nRHS,
                       BaseType<T> alpha) const {
  BASPACHO_CHECK_EQ(slvCtx.numRHS, nRHS);
  if (isEmptyBatch(matData)) {
    return;  // batch of size 0, nothing to do
  }
  BASPACHO_CHECK_GE(spanIndex, 0);
  BASPACHO_CHECK_LT(spanIndex, (int64_t)factorSkel.spanOffsetInLump.size());
  BASPACHO_CHECK_EQ(factorSkel.spanOffsetInLump[spanIndex], 0);
  int64_t startFromLump = factorSkel.spanToLump[spanIndex];
  int64_t denseOpsFromLump = startFromLump;  // sparse ops not supported yet

  int64_t upToLump = factorSkel.lumpStart.size() - 1;

  // the fragmented ops index spans by lump: use them only if every lump up to `upToLump` holds
  // one span (lumps before `denseOpsFromLump` may hold several, eg. after merging)
  int64_t numSpans = factorSkel.lumpToSpan[upToLump] - factorSkel.lumpToSpan[denseOpsFromLump];
  if (factorSkel.lumpToSpan[denseOpsFromLump] == denseOpsFromLump &&
      numSpans == upToLump - denseOpsFromLump && slvCtx.hasFragmentedOps() && nRHS == 1) {
    slvCtx.fragmentedMV(matData, inVecData, denseOpsFromLump, upToLump, outVecData, alpha);
    slvCtx.finish();
    return;
  }

  slvCtx.reserve(maxRowsBelowDiag(denseOpsFromLump, upToLump));
  for (int64_t l = denseOpsFromLump; l < upToLump; l++) {
    int64_t lumpStart = factorSkel.lumpStart[l];
    int64_t lumpSize = factorSkel.lumpStart[l + 1] - lumpStart;
    int64_t chainColBegin = factorSkel.chainColPtr[l];

    int64_t diagBlockOffset = factorSkel.chainData[chainColBegin];
    slvCtx.symm(matData, diagBlockOffset, lumpSize, inVecData, lumpStart, inStride, outVecData,
                outStride, alpha);

    int64_t boardColBegin = factorSkel.boardColPtr[l];
    int64_t boardColEnd = factorSkel.boardColPtr[l + 1];
    int64_t belowDiagChainColOrd = factorSkel.boardChainColOrd[boardColBegin + 1];
    int64_t numColChains = factorSkel.boardChainColOrd[boardColEnd - 1];
    int64_t belowDiagOffset = factorSkel.chainData[chainColBegin + belowDiagChainColOrd];
    int64_t numRowsBelowDiag =
        factorSkel.chainRowsTillEnd[chainColBegin + numColChains - 1] -
        factorSkel.chainRowsTillEnd[chainColBegin + belowDiagChainColOrd - 1];
    if (numRowsBelowDiag == 0) {
      continue;
    }

    int64_t chainColPtr = chainColBegin + belowDiagChainColOrd;
    slvCtx.gemv(matData, belowDiagOffset, numRowsBelowDiag, lumpSize, inVecData, lumpStart,
                inStride, alpha);
    slvCtx.assembleVec(chainColPtr, numColChains - belowDiagChainColOrd, outVecData, outStride);

    slvCtx.assembleVecT(inVecData, inStride, chainColPtr, numColChains - belowDiagChainColOrd);
    slvCtx.gemvT(matData, belowDiagOffset, numRowsBelowDiag, lumpSize, outVecData, lumpStart,
                 outStride, alpha);
  }

  slvCtx.finish();
}

template <typename T>
void Solver::pseudoFactorFrom(T* data, int64_t spanIndex, bool /* verbose */) const {
  if (isEmptyBatch(data)) {
    return;  // batch of size 0, nothing to do
  }
  NumericCtxPtr<T> numCtx = symCtx->createNumericCtx<T>(maxElimTempSize, data);
  numCtx->pseudoFactorSpans(data, spanIndex, factorSkel.numSpans());
  numCtx->finish();
}

template void Solver::factor<double>(double* data, bool verbose) const;
template void Solver::factor<float>(float* data, bool verbose) const;
template void Solver::factor<vector<double*>>(vector<double*>* data, bool verbose) const;
template void Solver::factor<vector<float*>>(vector<float*>* data, bool verbose) const;
template void Solver::solve<double>(const double* matData, double* vecData, int64_t stride,
                                    int nRHS) const;
template void Solver::solve<float>(const float* matData, float* vecData, int64_t stride,
                                   int nRHS) const;
template void Solver::solve<vector<double*>>(const vector<double*>* matData,
                                             vector<double*>* vecData, int64_t stride,
                                             int nRHS) const;
template void Solver::solve<vector<float*>>(const vector<float*>* matData, vector<float*>* vecData,
                                            int64_t stride, int nRHS) const;
template void Solver::solveL<double>(const double* matData, double* vecData, int64_t stride,
                                     int nRHS) const;
template void Solver::solveL<float>(const float* matData, float* vecData, int64_t stride,
                                    int nRHS) const;
template void Solver::solveL<vector<double*>>(const vector<double*>* matData,
                                              vector<double*>* vecData, int64_t stride,
                                              int nRHS) const;
template void Solver::solveL<vector<float*>>(const vector<float*>* matData, vector<float*>* vecData,
                                             int64_t stride, int nRHS) const;
template void Solver::solveLt<double>(const double* matData, double* vecData, int64_t stride,
                                      int nRHS) const;
template void Solver::solveLt<float>(const float* matData, float* vecData, int64_t stride,
                                     int nRHS) const;
template void Solver::solveLt<vector<double*>>(const vector<double*>* matData,
                                               vector<double*>* vecData, int64_t stride,
                                               int nRHS) const;
template void Solver::solveLt<vector<float*>>(const vector<float*>* matData,
                                              vector<float*>* vecData, int64_t stride,
                                              int nRHS) const;
template FactorReport Solver::factorChecked<double>(double* data) const;
template FactorReport Solver::factorChecked<float>(float* data) const;
template vector<FactorReport> Solver::factorChecked<double>(vector<double*>* data) const;
template vector<FactorReport> Solver::factorChecked<float>(vector<float*>* data) const;
template FactorReport Solver::factorUpToChecked<double>(double* data, int64_t spanIndex) const;
template FactorReport Solver::factorUpToChecked<float>(float* data, int64_t spanIndex) const;
template vector<FactorReport> Solver::factorUpToChecked<double>(vector<double*>* data,
                                                                int64_t spanIndex) const;
template vector<FactorReport> Solver::factorUpToChecked<float>(vector<float*>* data,
                                                               int64_t spanIndex) const;
template FactorReport Solver::factorReport<double>(const double* data, int64_t spanIndex) const;
template FactorReport Solver::factorReport<float>(const float* data, int64_t spanIndex) const;
template vector<FactorReport> Solver::factorReport<double>(const vector<double*>* data,
                                                           int64_t spanIndex) const;
template vector<FactorReport> Solver::factorReport<float>(const vector<float*>* data,
                                                          int64_t spanIndex) const;
template vector<int64_t> Solver::sparseElimParams<double>(const double* data,
                                                          SparseElimSelect which) const;
template vector<int64_t> Solver::sparseElimParams<float>(const float* data,
                                                         SparseElimSelect which) const;
template void Solver::factorUpTo<double>(double* data, int64_t spanIndex, bool verbose) const;
template void Solver::factorUpTo<float>(float* data, int64_t spanIndex, bool verbose) const;
template void Solver::factorUpTo<vector<double*>>(vector<double*>* data, int64_t spanIndex,
                                                  bool verbose) const;
template void Solver::factorUpTo<vector<float*>>(vector<float*>* data, int64_t spanIndex,
                                                 bool verbose) const;
template void Solver::factorFrom<double>(double* data, int64_t spanIndex, bool verbose) const;
template void Solver::factorFrom<float>(float* data, int64_t spanIndex, bool verbose) const;
template void Solver::factorFrom<vector<double*>>(vector<double*>* data, int64_t spanIndex,
                                                  bool verbose) const;
template void Solver::factorFrom<vector<float*>>(vector<float*>* data, int64_t spanIndex,
                                                 bool verbose) const;
template void Solver::solveLUpTo<double>(const double* matData, int64_t spanIndex, double* vecData,
                                         int64_t stride, int nRHS) const;
template void Solver::solveLUpTo<float>(const float* matData, int64_t spanIndex, float* vecData,
                                        int64_t stride, int nRHS) const;
template void Solver::solveLUpTo<vector<double*>>(const vector<double*>* matData, int64_t spanIndex,
                                                  vector<double*>* vecData, int64_t stride,
                                                  int nRHS) const;
template void Solver::solveLUpTo<vector<float*>>(const vector<float*>* matData, int64_t spanIndex,
                                                 vector<float*>* vecData, int64_t stride,
                                                 int nRHS) const;
template void Solver::solveLtUpTo<double>(const double* matData, int64_t spanIndex, double* vecData,
                                          int64_t stride, int nRHS) const;
template void Solver::solveLtUpTo<float>(const float* matData, int64_t spanIndex, float* vecData,
                                         int64_t stride, int nRHS) const;
template void Solver::solveLtUpTo<vector<double*>>(const vector<double*>* matData,
                                                   int64_t spanIndex, vector<double*>* vecData,
                                                   int64_t stride, int nRHS) const;
template void Solver::solveLtUpTo<vector<float*>>(const vector<float*>* matData, int64_t spanIndex,
                                                  vector<float*>* vecData, int64_t stride,
                                                  int nRHS) const;
template void Solver::addMvFrom<double>(const double* matData, int64_t spanIndex,
                                        const double* inVecData, int64_t inStride,
                                        double* outVecData, int64_t outStride, int nRHS,
                                        double alpha) const;
template void Solver::addMvFrom<float>(const float* matData, int64_t spanIndex,
                                       const float* inVecData, int64_t inStride, float* outVecData,
                                       int64_t outStride, int nRHS, float alpha) const;
template void Solver::pseudoFactorFrom<double>(double* data, int64_t, bool verbose) const;
template void Solver::pseudoFactorFrom<float>(float* data, int64_t, bool verbose) const;
template void Solver::solveLFrom<double>(const double* matData, int64_t spanIndex, double* vecData,
                                         int64_t stride, int nRHS) const;
template void Solver::solveLFrom<float>(const float* matData, int64_t spanIndex, float* vecData,
                                        int64_t stride, int nRHS) const;
template void Solver::solveLtFrom<double>(const double* matData, int64_t spanIndex, double* vecData,
                                          int64_t stride, int nRHS) const;
template void Solver::solveLtFrom<float>(const float* matData, int64_t spanIndex, float* vecData,
                                         int64_t stride, int nRHS) const;

template void Solver::solve<double>(SolveCtx<double>& slvCtx, const double* matData,
                                    double* vecData, int64_t stride, int nRHS) const;
template void Solver::solve<float>(SolveCtx<float>& slvCtx, const float* matData, float* vecData,
                                   int64_t stride, int nRHS) const;
template void Solver::solve<vector<double*>>(SolveCtx<vector<double*>>& slvCtx,
                                             const vector<double*>* matData,
                                             vector<double*>* vecData, int64_t stride,
                                             int nRHS) const;
template void Solver::solve<vector<float*>>(SolveCtx<vector<float*>>& slvCtx,
                                            const vector<float*>* matData, vector<float*>* vecData,
                                            int64_t stride, int nRHS) const;
template void Solver::solveL<double>(SolveCtx<double>& slvCtx, const double* matData,
                                     double* vecData, int64_t stride, int nRHS) const;
template void Solver::solveL<float>(SolveCtx<float>& slvCtx, const float* matData, float* vecData,
                                    int64_t stride, int nRHS) const;
template void Solver::solveL<vector<double*>>(SolveCtx<vector<double*>>& slvCtx,
                                              const vector<double*>* matData,
                                              vector<double*>* vecData, int64_t stride,
                                              int nRHS) const;
template void Solver::solveL<vector<float*>>(SolveCtx<vector<float*>>& slvCtx,
                                             const vector<float*>* matData, vector<float*>* vecData,
                                             int64_t stride, int nRHS) const;
template void Solver::solveLt<double>(SolveCtx<double>& slvCtx, const double* matData,
                                      double* vecData, int64_t stride, int nRHS) const;
template void Solver::solveLt<float>(SolveCtx<float>& slvCtx, const float* matData, float* vecData,
                                     int64_t stride, int nRHS) const;
template void Solver::solveLt<vector<double*>>(SolveCtx<vector<double*>>& slvCtx,
                                               const vector<double*>* matData,
                                               vector<double*>* vecData, int64_t stride,
                                               int nRHS) const;
template void Solver::solveLt<vector<float*>>(SolveCtx<vector<float*>>& slvCtx,
                                              const vector<float*>* matData,
                                              vector<float*>* vecData, int64_t stride,
                                              int nRHS) const;
template void Solver::solveLUpTo<double>(SolveCtx<double>& slvCtx, const double* matData,
                                         int64_t spanIndex, double* vecData, int64_t stride,
                                         int nRHS) const;
template void Solver::solveLUpTo<float>(SolveCtx<float>& slvCtx, const float* matData,
                                        int64_t spanIndex, float* vecData, int64_t stride,
                                        int nRHS) const;
template void Solver::solveLUpTo<vector<double*>>(SolveCtx<vector<double*>>& slvCtx,
                                                  const vector<double*>* matData, int64_t spanIndex,
                                                  vector<double*>* vecData, int64_t stride,
                                                  int nRHS) const;
template void Solver::solveLUpTo<vector<float*>>(SolveCtx<vector<float*>>& slvCtx,
                                                 const vector<float*>* matData, int64_t spanIndex,
                                                 vector<float*>* vecData, int64_t stride,
                                                 int nRHS) const;
template void Solver::solveLtUpTo<double>(SolveCtx<double>& slvCtx, const double* matData,
                                          int64_t spanIndex, double* vecData, int64_t stride,
                                          int nRHS) const;
template void Solver::solveLtUpTo<float>(SolveCtx<float>& slvCtx, const float* matData,
                                         int64_t spanIndex, float* vecData, int64_t stride,
                                         int nRHS) const;
template void Solver::solveLtUpTo<vector<double*>>(SolveCtx<vector<double*>>& slvCtx,
                                                   const vector<double*>* matData,
                                                   int64_t spanIndex, vector<double*>* vecData,
                                                   int64_t stride, int nRHS) const;
template void Solver::solveLtUpTo<vector<float*>>(SolveCtx<vector<float*>>& slvCtx,
                                                  const vector<float*>* matData, int64_t spanIndex,
                                                  vector<float*>* vecData, int64_t stride,
                                                  int nRHS) const;
template void Solver::solveLFrom<double>(SolveCtx<double>& slvCtx, const double* matData,
                                         int64_t spanIndex, double* vecData, int64_t stride,
                                         int nRHS) const;
template void Solver::solveLFrom<float>(SolveCtx<float>& slvCtx, const float* matData,
                                        int64_t spanIndex, float* vecData, int64_t stride,
                                        int nRHS) const;
template void Solver::solveLtFrom<double>(SolveCtx<double>& slvCtx, const double* matData,
                                          int64_t spanIndex, double* vecData, int64_t stride,
                                          int nRHS) const;
template void Solver::solveLtFrom<float>(SolveCtx<float>& slvCtx, const float* matData,
                                         int64_t spanIndex, float* vecData, int64_t stride,
                                         int nRHS) const;
template void Solver::addMvFrom<double>(SolveCtx<double>& slvCtx, const double* matData,
                                        int64_t spanIndex, const double* inVecData,
                                        int64_t inStride, double* outVecData, int64_t outStride,
                                        int nRHS, double alpha) const;
template void Solver::addMvFrom<float>(SolveCtx<float>& slvCtx, const float* matData,
                                       int64_t spanIndex, const float* inVecData, int64_t inStride,
                                       float* outVecData, int64_t outStride, int nRHS,
                                       float alpha) const;

template void Solver::solveLFromMany<double>(SolveCtx<double>& slvCtx, const double* matData,
                                             const int64_t* startSpans, double* vecData,
                                             int64_t stride, int nRHS) const;
template void Solver::solveLFromMany<float>(SolveCtx<float>& slvCtx, const float* matData,
                                            const int64_t* startSpans, float* vecData,
                                            int64_t stride, int nRHS) const;
template void Solver::solveLtFromMany<double>(SolveCtx<double>& slvCtx, const double* matData,
                                              const int64_t* startSpans, double* vecData,
                                              int64_t stride, int nRHS) const;
template void Solver::solveLtFromMany<float>(SolveCtx<float>& slvCtx, const float* matData,
                                             const int64_t* startSpans, float* vecData,
                                             int64_t stride, int nRHS) const;

void Solver::printStats() const {
  cout << "Matrix stats:" << endl;
  cout << "  data size......: " << factorSkel.dataSize() << endl;
  cout << "  solve temp data: " << maxElimTempSize << endl;
  if (sparseElimRanges.size() >= 2) {
    cout << "Sparse elimination sets:" << endl;
  }
  for (int64_t l = 0; l < (int64_t)sparseElimRanges.size() - 1; l++) {
    cout << "  elim set [" << sparseElimRanges[l] << ".." << sparseElimRanges[l + 1]
         << "]: " << elimCtxs[l]->elimStat.toString() << endl;
  }
  cout << "Factor timings and call stats:"
       << "\n  largest node size: " << symCtx->potrfBiggestN
       << "\n  potrf: " << symCtx->potrfStat.toString()
       << "\n  trsm: " << symCtx->trsmStat.toString()  //
       << "\n  syrk/gemm(" << symCtx->syrkCalls << "+" << symCtx->gemmCalls
       << "): " << symCtx->sygeStat.toString() << "\n  asmbl: " << symCtx->asmblStat.toString()
       << endl;
  // skip if no solve operation took place:
  if (symCtx->solveSparseLStat.numRuns + symCtx->solveSparseLtStat.numRuns +
          symCtx->solveLStat.numRuns + symCtx->solveLtStat.numRuns >
      0) {
    cout << "Solve timings and call stats:"
         << "\n  solveSparseLStat: " << symCtx->solveSparseLStat.toString()
         << "\n  solveSparseLtStat: " << symCtx->solveSparseLtStat.toString()
         << "\n  solveLStat: " << symCtx->solveLStat.toString()
         << "\n  solveLtStat: " << symCtx->solveLtStat.toString()
         << "\n  solveGemvStat: " << symCtx->solveGemvStat.toString()
         << "\n  solveGemvTStat: " << symCtx->solveGemvTStat.toString()
         << "\n  solveAssVStat: " << symCtx->solveAssVStat.toString()
         << "\n  solveAssVTStat: " << symCtx->solveAssVTStat.toString() << endl;
  }
}

void Solver::enableStats(bool enable) {
  for (int64_t l = 0; l < (int64_t)sparseElimRanges.size() - 1; l++) {
    elimCtxs[l]->elimStat.enabled = enable;
  }
  symCtx->potrfStat.enabled = enable;
  symCtx->trsmStat.enabled = enable;
  symCtx->sygeStat.enabled = enable;
  symCtx->asmblStat.enabled = enable;
  symCtx->solveSparseLStat.enabled = enable;
  symCtx->solveSparseLtStat.enabled = enable;
  symCtx->pseudoFactorStat.enabled = enable;
  symCtx->symmStat.enabled = enable;
  symCtx->solveLStat.enabled = enable;
  symCtx->solveLtStat.enabled = enable;
  symCtx->solveGemvStat.enabled = enable;
  symCtx->solveGemvTStat.enabled = enable;
  symCtx->solveAssVStat.enabled = enable;
  symCtx->solveAssVTStat.enabled = enable;
}

void Solver::resetStats() {
  for (int64_t l = 0; l < (int64_t)sparseElimRanges.size() - 1; l++) {
    elimCtxs[l]->elimStat.reset();
  }
  symCtx->potrfBiggestN = 0;
  symCtx->potrfStat.reset();
  symCtx->trsmStat.reset();
  symCtx->syrkCalls = 0;
  symCtx->gemmCalls = 0;
  symCtx->sygeStat.reset();
  symCtx->asmblStat.reset();
  symCtx->solveSparseLStat.reset();
  symCtx->solveSparseLtStat.reset();
  symCtx->pseudoFactorStat.reset();
  symCtx->symmStat.reset();
  symCtx->solveLStat.reset();
  symCtx->solveLtStat.reset();
  symCtx->solveGemvStat.reset();
  symCtx->solveGemvTStat.reset();
  symCtx->solveAssVStat.reset();
  symCtx->solveAssVTStat.reset();
}

// Computes the first `numCols` columns (as csc, lower half, sorted) of the symmetric
// permutation of the lower-csr matrix `ss`, assuming that `invPerm` is the identity
// on [0, numCols). Equivalent to taking the first columns of
// `ss.symmetricPermutation(invPerm, false).transpose()`, but without processing
// the full matrix. Output: colPtr (numCols + 1 entries), rowInd.
static void leadingColumnsOfPermuted(const SparseStructure& ss, const vector<int64_t>& invPerm,
                                     int64_t numCols, vector<int64_t>& colPtr,
                                     vector<int64_t>& rowInd) {
  int64_t ord = ss.order();
  colPtr.assign(numCols + 1, 0);
  rowInd.clear();
  if (numCols == 0) {
    return;
  }
  for (int64_t i = 0; i < ord; i++) {
    for (int64_t q = ss.ptrs[i], qEnd = ss.ptrs[i + 1]; q < qEnd; q++) {
      int64_t j = ss.inds[q];
      if (j < numCols) {
        colPtr[j]++;
      }
    }
  }
  int64_t tot = cumSumVec(colPtr);
  rowInd.resize(tot);
  for (int64_t i = 0; i < ord; i++) {
    int64_t newI = invPerm[i];
    for (int64_t q = ss.ptrs[i], qEnd = ss.ptrs[i + 1]; q < qEnd; q++) {
      int64_t j = ss.inds[q];
      if (j < numCols) {
        BASPACHO_CHECK_LE(j, newI);
        rowInd[colPtr[j]++] = newI;
      }
    }
  }
  rewindVec(colPtr);
  analysisParallelFor(0L, numCols, 4096L,
                         [&](int64_t c0, int64_t c1) {
                           for (int64_t c = c0; c < c1; c++) {
                             std::sort(rowInd.begin() + colPtr[c], rowInd.begin() + colPtr[c + 1]);
                           }
                         });
}

BackendType detectBestBackend() {
  // Priority: CUDA > ROCm > Metal > Fast (CPU), among the backends compiled in and with a device
  // available at runtime
#ifdef BASPACHO_USE_CUBLAS
  if (cudaDeviceAvailable()) {
    return BackendCuda;
  }
#endif
#ifdef BASPACHO_USE_ROCM
  if (rocmDeviceAvailable()) {
    return BackendRocm;
  }
#endif
#ifdef BASPACHO_USE_METAL
  if (metalDeviceAvailable()) {
    return BackendMetal;
  }
#endif
  return BackendFast;
}

// true if the ROCm backend has its small dense operations computed by the host (GPUs sharing
// the memory of the system, see RocmOptions.h): they have no fixed cost of a GPU operation then
static bool rocmHostOperations() {
#ifdef BASPACHO_USE_ROCM
  return rocmDenseConfig(true).hostMemory;
#else
  return false;
#endif
}

const ComputationModel& defaultComputationModel(BackendType backend, int numThreads) {
  if (backend == BackendAuto) {
    backend = detectBestBackend();
  }
  if (backend == BackendMetal) {
    return ComputationModel::model_Metal_CI_paravirtual;
  }
  if (backend == BackendCuda) {
    return ComputationModel::model_Cuda135_2080Ti;
  }
  if (backend == BackendRocm) {
    return rocmHostOperations() ? ComputationModel::model_Rocm102_Radeon8060S
                                : ComputationModel::model_Rocm102_Radeon8060S_device;
  }
  // the threads change the costs of the BLAS operations (small ones pay for the threading, large
  // ones are cheaper per flop), and a model fitted with one thread does not fit many (and
  // conversely): on the machine of the fits the single-thread model gives the faster
  // factorizations up to 4 threads, the 16-thread one from 8 (see doc/analysis.md)
  return backend == BackendFast && numThreads > 4
             ? ComputationModel::model_OpenBlas_Ryzen7_3700X_16t
             : ComputationModel::model_OpenBlas_Ryzen7_3700X;
}

OpsPtr getBackend(const Settings& settings) {
  BackendType backend = settings.backend;

  // Handle auto-detection
  if (backend == BackendAuto) {
    backend = detectBestBackend();
  }

  if (backend == BackendFast) {
    return fastOps(settings.numThreads, settings.threadIndependentResults);
  } else if (backend == BackendCuda) {
#ifdef BASPACHO_USE_CUBLAS
    return cudaOps();
#else
    std::cerr << "Baspacho: CUDA not enabled at compile time" << std::endl;
    abort();
#endif
  } else if (backend == BackendRocm) {
#ifdef BASPACHO_USE_ROCM
    return rocmOps();
#else
    std::cerr << "Baspacho: ROCm not enabled at compile time" << std::endl;
    abort();
#endif
  } else if (backend == BackendMetal) {
#ifdef BASPACHO_USE_METAL
    return metalOps();
#else
    std::cerr << "Baspacho: Metal not enabled at compile time" << std::endl;
    abort();
#endif
  }
  BASPACHO_CHECK(backend == BackendRef);
  return simpleOps();
}

SolverPtr createSolver(const Settings& settings, const std::vector<int64_t>& paramSize,
                       const SparseStructure& ss_, const std::vector<int64_t>& sparseElimRanges,
                       const unordered_set<int64_t>& elimLastIds) {
  // the analysis uses at most settings.numThreads threads (serial, no thread pool, with 1)
  AnalysisThreadsScope analysisThreads(settings.numThreads);

  // no point in providing "elim last" ids if not allowing solve up to such set
  BASPACHO_CHECK(settings.addFillPolicy == AddFillComplete || elimLastIds.empty());
  AnalysisTimer timer("baspacho analysis");

  BASPACHO_CHECK((int64_t)sparseElimRanges.size() != 1);
  int64_t givenSparseElimEnd = sparseElimRanges.empty() ? 0 : sparseElimRanges.back();
  if (!sparseElimRanges.empty()) {
    // parameters before the first range would otherwise be silently skipped by factor
    BASPACHO_CHECK_EQ(sparseElimRanges[0], 0);
    BASPACHO_CHECK_LE(sparseElimRanges.back(), (int64_t)paramSize.size());
    BASPACHO_CHECK(isStrictlyIncreasing(sparseElimRanges, 0, sparseElimRanges.size()));
    for (int64_t id : elimLastIds) {
      BASPACHO_CHECK_GE(id, givenSparseElimEnd);
    }
  }

  // avoid copying the input structure when no fill has to be added
  SparseStructure filledSs;
  const SparseStructure* ssPtr = &ss_;
  if (settings.addFillPolicy != AddFillNone) {
    for (int64_t e = 0; e < (int64_t)sparseElimRanges.size() - 1; e++) {
      filledSs =
          ssPtr->addIndependentEliminationFill(sparseElimRanges[e], sparseElimRanges[e + 1]);
      ssPtr = &filledSs;
    }
  }
  const SparseStructure& ss = *ssPtr;

  timer.mark("elimFill");

  // create a factor where either no fill is added, either limited for given elims
  if (settings.addFillPolicy == AddFillNone || settings.addFillPolicy == AddFillForGivenElims) {
    BASPACHO_CHECK(settings.bottomPermutation.empty());  // (no reordering with these policies)
    vector<int64_t> spanStart;
    spanStart.reserve(paramSize.size() + 1);
    spanStart.insert(spanStart.end(), paramSize.begin(), paramSize.end());
    spanStart.push_back(0);
    cumSumVec(spanStart);

    std::vector<int64_t> lumpToSpan(paramSize.size() + 1);
    ::std::iota(lumpToSpan.begin(), lumpToSpan.end(), 0);

    std::vector<int64_t> permutation(paramSize.size());
    ::std::iota(permutation.begin(), permutation.end(), 0);

    SparseStructure ssT = ss.transpose();  // to csc
    CoalescedBlockMatrixSkel factorSkel(spanStart, lumpToSpan, ssT.ptrs, ssT.inds);

    std::vector<int64_t> sparseElimRangesCopy = sparseElimRanges;
    return SolverPtr(new Solver(std::move(factorSkel), std::move(sparseElimRangesCopy),
                                std::move(permutation), getBackend(settings),
                                settings.addFillPolicy == AddFillNone ? 0 : givenSparseElimEnd));
  }

  SparseStructure ssBottom = ss.extractRightBottom(givenSparseElimEnd);
  timer.mark("extractBR");

  // find best permutation for right-bottom corner that is left (or take the given one)
  vector<int64_t> permutation;
  if (settings.bottomPermutation.empty()) {
    permutation = ssBottom.fillReducingPermutation();
  } else {
    permutation = settings.bottomPermutation;
    BASPACHO_CHECK_EQ((int64_t)permutation.size(), ssBottom.order());
    vector<char> seen(permutation.size(), 0);
    for (int64_t p : permutation) {
      BASPACHO_CHECK_GE(p, 0);
      BASPACHO_CHECK_LT(p, (int64_t)permutation.size());
      BASPACHO_CHECK(!seen[p]);
      seen[p] = 1;
    }
  }
  timer.mark("amd");
  vector<int64_t> noCrossPoints;
  if (!elimLastIds.empty()) {  // force those params to go last
    vector<int64_t> parts[2];
    for (int64_t p : permutation) {
      parts[elimLastIds.count(p + givenSparseElimEnd)].push_back(p);
    }
    noCrossPoints.push_back(parts[0].size());
    permutation = parts[0];
    permutation.insert(permutation.end(), parts[1].begin(), parts[1].end());
  }
  vector<int64_t> invPerm = inversePermutation(permutation);
  SparseStructure sortedSsBottom = ssBottom.symmetricPermutation(invPerm, false);

  // apply permutation to param size of right-bottom corner
  std::vector<int64_t> sortedBottomParamSize(paramSize.size() - givenSparseElimEnd);
  for (size_t i = givenSparseElimEnd; i < paramSize.size(); i++) {
    sortedBottomParamSize[invPerm[i - givenSparseElimEnd]] = paramSize[i];
  }

  timer.mark("permuteBR");

  // the analysis: Auto is Fast on the CPU backends, Exact (the previous analysis) on the GPU
  // backends (where Fast gives the same factor time with a slower analysis on CUDA, and is not
  // validated on Metal hardware), and with a given model that Fast cannot use (negative
  // coefficients, as the defaults of the previous versions)
  BackendType backend = settings.backend == BackendAuto ? detectBestBackend() : settings.backend;
  bool gpu = backend == BackendCuda || backend == BackendRocm || backend == BackendMetal;
  AnalysisMode analysis = settings.analysis;
  if (analysis == AnalysisAuto) {
    bool modelOk = !settings.computationModel || settings.computationModel->isNonNegative();
    // (ROCm with the small operations on the host: as on the CPU, Fast gives the faster
    // factorizations, see doc/analysis.md)
    bool fast = !gpu || (backend == BackendRocm && rocmHostOperations());
    analysis = fast && modelOk ? AnalysisFast : AnalysisExact;
  }

  // computation model of the backend, if not provided
  const ComputationModel* compModel = settings.computationModel;
  if (!compModel) {
    // (the default model depends on the number of threads, and the lumps on the model)
    compModel = &defaultComputationModel(
        backend, settings.threadIndependentResults ? 1 : settings.numThreads);
  }

  // compute as ordinary elimination tree on br-corner
  EliminationTree et(sortedBottomParamSize, sortedSsBottom, compModel);
  timer.mark("etInit");
  if (analysis == AnalysisFast) {
    et.buildTreeFast();
    et.mergeMode = EliminationTree::MergeOptimized;
  } else if (analysis == AnalysisRelaxed) {
    et.buildTreeFast();
    et.mergeMode = EliminationTree::MergeRelaxed;
  } else {
    BASPACHO_CHECK_EQ(analysis, AnalysisExact);
    et.buildTree();  // (the structure of L, needed by the previous analysis)
    et.mergeMode = EliminationTree::MergeGreedy;
  }
  timer.mark("etBuild");
  et.processTree(settings.findSparseEliminationRanges, noCrossPoints,
                 settings.addFillPolicy == AddFillForAutoElims);
  timer.mark("etProcess");
  et.computeAggregateStruct(settings.addFillPolicy == AddFillForAutoElims);
  timer.mark("etAggregate");

  // ss last rows are to be permuted according to etTotalInvPerm
  vector<int64_t> etTotalInvPerm = composePermutations(et.permInverse, invPerm);
  vector<int64_t> fullInvPerm(givenSparseElimEnd + etTotalInvPerm.size());
  ::std::iota(fullInvPerm.begin(), fullInvPerm.begin() + givenSparseElimEnd, 0);
  for (size_t i = 0; i < etTotalInvPerm.size(); i++) {
    fullInvPerm[i + givenSparseElimEnd] = givenSparseElimEnd + etTotalInvPerm[i];
  }

  // compute span start as cumSum of sorted paramSize
  vector<int64_t> fullSpanStart(paramSize.size() + 1);
  leftPermute(fullSpanStart.begin(), fullInvPerm, paramSize);
  fullSpanStart[paramSize.size()] = 0;
  cumSumVec(fullSpanStart);

  // compute lump to span, knowing up to givenSparseElimEnd it's the identity
  vector<int64_t> fullLumpToSpan;
  fullLumpToSpan.reserve(givenSparseElimEnd + et.lumpToSpan.size());
  fullLumpToSpan.resize(givenSparseElimEnd);
  ::std::iota(fullLumpToSpan.begin(), fullLumpToSpan.begin() + givenSparseElimEnd, 0);
  shiftConcat(fullLumpToSpan, givenSparseElimEnd, et.lumpToSpan.begin(), et.lumpToSpan.end());
  BASPACHO_CHECK_EQ((int64_t)fullSpanStart.size() - 1, fullLumpToSpan.back());

  // the first `givenSparseElimEnd` columns (csc, lower half) of the permuted matrix,
  // the permutation is the identity on such columns, and they are not affected by
  // the elimination fill of the bottom-right corner.
  timer.mark("perms");
  vector<int64_t> fullColStart, fullRowParam;
  leadingColumnsOfPermuted(ss, fullInvPerm, givenSparseElimEnd, fullColStart, fullRowParam);
  timer.mark("permuteFull");

  // fullColStart joining leading columns + shifted elimEndDataPtr
  int64_t elimEndDataPtr = fullColStart.back();
  fullColStart.pop_back();
  fullColStart.reserve(givenSparseElimEnd + et.colStart.size());
  shiftConcat(fullColStart, elimEndDataPtr, et.colStart.begin(), et.colStart.end());
  BASPACHO_CHECK_EQ(fullColStart.size(), fullLumpToSpan.size());

  // fullRowParam joining leading columns' rows and et.rowParam
  fullRowParam.reserve(elimEndDataPtr + et.rowParam.size());
  shiftConcat(fullRowParam, givenSparseElimEnd, et.rowParam.begin(), et.rowParam.end());
  BASPACHO_CHECK_EQ((int64_t)fullRowParam.size(), fullColStart.back());

  timer.mark("concat");
  CoalescedBlockMatrixSkel factorSkel(fullSpanStart, fullLumpToSpan, fullColStart, fullRowParam);
  timer.mark("skel");

  // include (additional) progressive Schur elimination sets, shifted
  std::vector<int64_t> fullSparseElimRanges = sparseElimRanges;
  if (!et.sparseElimRanges.empty()) {
    shiftConcat(fullSparseElimRanges, givenSparseElimEnd,
                et.sparseElimRanges.begin() + (sparseElimRanges.empty() ? 0 : 1),
                et.sparseElimRanges.end());
  }
  if (fullSparseElimRanges.size() == 1) {
    fullSparseElimRanges.pop_back();
  }
  int64_t fullSparseElimEnd = fullSparseElimRanges.empty() ? 0 : fullSparseElimRanges.back();

  OpsPtr ops = getBackend(settings);
  timer.mark("backend");
  SolverPtr solver(new Solver(
      std::move(factorSkel), std::move(fullSparseElimRanges), std::move(fullInvPerm),
      std::move(ops),
      settings.addFillPolicy == AddFillForAutoElims ? fullSparseElimEnd : paramSize.size()));
  timer.mark("solverCtor");
  return solver;
}

}  // end namespace BaSpaCho
