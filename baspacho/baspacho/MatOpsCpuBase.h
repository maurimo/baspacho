/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <dispenso/parallel_for.h>
#include <algorithm>
#include <limits>
#include <vector>
#include "baspacho/baspacho/AnalysisParallel.h"
#include "baspacho/baspacho/MatOps.h"
#include "baspacho/baspacho/MathUtils.h"
#include "baspacho/baspacho/Utils.h"

#if defined(__GNUC__) || defined(__clang__)
#define BASPACHO_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define BASPACHO_NOINLINE __declspec(noinline)
#else
#define BASPACHO_NOINLINE
#endif

namespace BaSpaCho {

// Sparse elimination ranges with fewer matrix entries are processed by one thread (BackendFast): a
// problem can have hundreds of small ranges, and waking the threads costs more than the work
constexpr int64_t kMinParallelElimEntries = 16384;

// A row is eliminated by bisection instead of with the offsets of its target column, if the
// column has more than this number of blocks per block of the row (see rowUsesChainOffsets)
constexpr int64_t kMaxColChainsPerRowChain = 256;

using OuterStride = Eigen::OuterStride<>;
template <typename T>
using OuterStridedMatM =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>, 0, OuterStride>;
template <typename T>
using OuterStridedCMajMatM =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0, OuterStride>;
template <typename T>
using OuterStridedCMajMatK =
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0,
               OuterStride>;

struct CpuBaseSymElimCtx : SymElimCtx {
  CpuBaseSymElimCtx() {}
  virtual ~CpuBaseSymElimCtx() override {}

  // the chains in the rectangle of the span-rows from lumpToSpan[lumpsEnd], and the lump cols in
  // the interval lumpsBegin:lumpsEnd, grouped by row. Only the rows having chains are stored (in
  // increasing order): a problem can have hundreds of ranges, each touching few of the rows
  int64_t maxBufferSize;
  std::vector<int64_t> rowSpan;      // span of each row
  std::vector<int64_t> rowPtr;       // row data pointer (rowSpan.size() + 1 entries)
  std::vector<int64_t> colLump;      // col-lump
  std::vector<int64_t> chainColOrd;  // order in col chain elements
};

// common code for ref and blas implementations
struct CpuBaseSymbolicCtx : SymbolicCtx {
  explicit CpuBaseSymbolicCtx(const CoalescedBlockMatrixSkel& skel) : skel(skel) {}

  virtual PermutedCoalescedAccessor deviceAccessor() override {
    throw std::runtime_error("no device accessor can be create from cpu-only backed!");
  }

  virtual SymElimCtxPtr prepareElimination(int64_t lumpsBegin, int64_t lumpsEnd) override {
    CpuBaseSymElimCtx* elim = new CpuBaseSymElimCtx;

    int64_t spanRowBegin = skel.lumpToSpan[lumpsEnd];
    int64_t numSpanRows = skel.spanStart.size() - 1 - spanRowBegin;
    int64_t totNumChains = 0;
    for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
      for (int64_t i = skel.chainColPtr[l], iEnd = skel.chainColPtr[l + 1]; i < iEnd; i++) {
        totNumChains += skel.chainRowSpan[i] >= spanRowBegin;
      }
    }
    elim->colLump.resize(totNumChains);
    elim->chainColOrd.resize(totNumChains);

    if (totNumChains * 4 >= numSpanRows) {
      // many chains: counting sort on all the span rows, then the empty rows are dropped
      std::vector<int64_t> ptr(numSpanRows + 1, 0);
      for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
        for (int64_t i = skel.chainColPtr[l], iEnd = skel.chainColPtr[l + 1]; i < iEnd; i++) {
          int64_t s = skel.chainRowSpan[i];
          if (s >= spanRowBegin) {
            ptr[s - spanRowBegin]++;
          }
        }
      }
      cumSumVec(ptr);
      for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
        for (int64_t iBegin = skel.chainColPtr[l], iEnd = skel.chainColPtr[l + 1], i = iBegin;
             i < iEnd; i++) {
          int64_t s = skel.chainRowSpan[i];
          if (s < spanRowBegin) {
            continue;
          }
          int64_t sRel = s - spanRowBegin;
          elim->colLump[ptr[sRel]] = l;
          elim->chainColOrd[ptr[sRel]] = i - iBegin;
          ptr[sRel]++;
        }
      }
      rewindVec(ptr);
      for (int64_t sRel = 0; sRel < numSpanRows; sRel++) {
        if (ptr[sRel] < ptr[sRel + 1]) {
          elim->rowSpan.push_back(sRel + spanRowBegin);
          elim->rowPtr.push_back(ptr[sRel]);
        }
      }
      elim->rowPtr.push_back(totNumChains);
    } else {
      // few chains (a range out of many): sorted by row (and lump), without visiting all the rows
      struct Entry {
        int64_t span, lump, ord;
      };
      std::vector<Entry> entries;
      entries.reserve(totNumChains);
      for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
        for (int64_t iBegin = skel.chainColPtr[l], iEnd = skel.chainColPtr[l + 1], i = iBegin;
             i < iEnd; i++) {
          if (skel.chainRowSpan[i] >= spanRowBegin) {
            entries.push_back({skel.chainRowSpan[i], l, i - iBegin});
          }
        }
      }
      std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return a.span != b.span ? a.span < b.span : a.lump < b.lump;
      });
      for (int64_t q = 0; q < totNumChains; q++) {
        if (q == 0 || entries[q].span != entries[q - 1].span) {
          elim->rowSpan.push_back(entries[q].span);
          elim->rowPtr.push_back(q);
        }
        elim->colLump[q] = entries[q].lump;
        elim->chainColOrd[q] = entries[q].ord;
      }
      elim->rowPtr.push_back(totNumChains);
    }

    // max over the chains below the diagonal in the range of (rows of the column) * (rows of the
    // chain), ie computeMaxBufSize over all the rows, computed by columns (sequential access)
    constexpr int64_t kChunk = 1024;
    int64_t numLumpsElim = lumpsEnd - lumpsBegin;
    std::vector<int64_t> chunkMax((numLumpsElim + kChunk - 1) / kChunk, 0);
    analysisParallelFor(0L, (int64_t)chunkMax.size(), 1L, [&](int64_t c0, int64_t c1) {
      for (int64_t c = c0; c < c1; c++) {
        int64_t m = 0;
        for (int64_t l = lumpsBegin + c * kChunk, lEnd = std::min(lumpsEnd, l + kChunk); l < lEnd;
             l++) {
          int64_t colStart = skel.chainColPtr[l], colEnd = skel.chainColPtr[l + 1];
          int64_t nRowsOnward = skel.chainRowsTillEnd[colEnd - 1];
          for (int64_t i = colStart + 1; i < colEnd; i++) {
            if (skel.chainRowSpan[i] < spanRowBegin) {
              continue;
            }
            int64_t nRowsChain = skel.chainRowsTillEnd[i] - skel.chainRowsTillEnd[i - 1];
            m = std::max(m, nRowsOnward * nRowsChain);
          }
        }
        chunkMax[c] = m;
      }
    });
    elim->maxBufferSize = 0;
    for (int64_t m : chunkMax) {
      elim->maxBufferSize = std::max(elim->maxBufferSize, m);
    }
    return SymElimCtxPtr(elim);
  }

  const CoalescedBlockMatrixSkel& skel;
};

// A failed Cholesky of a diagonal block (not positive definite) leaves the block filled with NaN,
// so that the failure propagates to the factor and to the solutions, where it can be detected
// (eg. with std::isfinite, to retry with more damping). LAPACK and Eigen stop at the failed pivot
// and leave finite values, the GPU backends get NaN from the square root of a negative pivot.
template <typename T>
inline void markFailedFactor(T* block, int64_t size) {
  std::fill(block, block + size, std::numeric_limits<T>::quiet_NaN());
}

template <typename T>
struct CpuBaseNumericCtx : NumericCtx<T> {
  CpuBaseNumericCtx(const CpuBaseSymbolicCtx& sym, int64_t bufSize, int64_t numSpans)
      : sym(sym), tempBuffer(bufSize), spanToChainOffset(numSpans) {}

  virtual void potrf(int64_t n, T* data, int64_t offA) override {
    auto timer = sym.potrfStat.instance(sizeof(T), n);
    if (sym.potrfStat.enabled) {  // stats are opt-in
      sym.potrfBiggestN = std::max(sym.potrfBiggestN, n);
    }

    Eigen::Map<MatRMaj<T>> matA(data + offA, n, n);
    Eigen::LLT<Eigen::Ref<MatRMaj<T>>> llt(matA);
    if (llt.info() != Eigen::Success) {
      markFailedFactor(data + offA, n * n);
    }
  }

  virtual void setAsideFailedLumps() override { setAside = true; }

  virtual void lumpStatus(const T* data, int64_t lumpsBegin, int64_t lumpsEnd,
                          uint8_t* status) override {
    // (the lumps this context eliminated without setting any aside need not be read again)
    int64_t readBegin = lumpsBegin;
    if (data == eliminatedData) {
      readBegin = std::min(std::max(lumpsBegin, eliminatedLumpsEnd), lumpsEnd);
    }
    std::fill(status, status + (readBegin - lumpsBegin), uint8_t(LumpOk));
    readLumpStatus(data, readBegin, lumpsEnd, status + (readBegin - lumpsBegin));
  }

  // status[l - lumpsBegin] = state of the lump l, for the lumps in [lumpsBegin, lumpsEnd)
  virtual void readLumpStatus(const T* data, int64_t lumpsBegin, int64_t lumpsEnd,
                              uint8_t* status) {
    for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
      status[l - lumpsBegin] = lumpStatusOf(sym.skel, data, l);
    }
  }

  static inline uint8_t lumpStatusOf(const CoalescedBlockMatrixSkel& skel, const T* data,
                                     int64_t lump) {
    int64_t lumpSize = skel.lumpStart[lump + 1] - skel.lumpStart[lump];
    return factoredDiagStatus(data + skel.chainData[skel.chainColPtr[lump]], lumpSize, lumpSize);
  }

  // To be called by `doElimination` after the lumps [lumpsBegin, lumpsEnd) of `data` were factored
  // with `setAside`, telling if any was set aside: the leading lumps known to be eliminated are
  // not read by `lumpStatus` (the report of a factorization where nothing fails costs nothing)
  void eliminatedLumps(const T* data, int64_t lumpsBegin, int64_t lumpsEnd, bool anySetAside) {
    if (!setAside) {
      return;
    }
    if (lumpsBegin == 0) {
      eliminatedData = data;
      eliminatedLumpsEnd = 0;
    }
    if (data == eliminatedData && lumpsBegin == eliminatedLumpsEnd && !anySetAside) {
      eliminatedLumpsEnd = lumpsEnd;
    } else if (lumpsBegin < eliminatedLumpsEnd) {
      eliminatedLumpsEnd = lumpsBegin;
    }
  }

  virtual void trsm(int64_t n, int64_t k, T* data, int64_t offA, int64_t offB) override {
    auto timer = sym.trsmStat.instance(sizeof(T), n, k);

    using MatCMajD = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

    // col-major's upper = (row-major's lower).transpose()
    Eigen::Map<const MatCMajD> matA(data + offA, n, n);
    Eigen::Map<MatRMaj<T>> matB(data + offB, k, n);
    matA.template triangularView<Eigen::Upper>().template solveInPlace<Eigen::OnTheRight>(matB);
  }

  virtual void saveSyrkGemm(int64_t m, int64_t n, int64_t k, const T* data,
                            int64_t offset) override {
    auto timer = sym.sygeStat.instance(sizeof(T), m, n, k);
    BASPACHO_CHECK_LE(m * n, (int64_t)tempBuffer.size());

    const T* AB = data + offset;
    T* C = tempBuffer.data();
    Eigen::Map<const MatRMaj<T>> matA(AB, m, k);
    Eigen::Map<const MatRMaj<T>> matB(AB, n, k);
    Eigen::Map<MatRMaj<T>> matC(C, n, m);
    matC.noalias() = matB * matA.transpose();

    if (sym.sygeStat.enabled) {  // stats are opt-in
      sym.gemmCalls++;
    }
  }

  // helper for elimination, does
  // 1. potrf on diagonal block corresponding to a supernode (lump), and
  // 2. trsm on all rows below
  // With `setAside`, a lump whose diagonal block is not positive definite or not finite is set
  // aside (see NumericCtxBase::setAsideFailedLumps): its column becomes zero, and true is returned.
  static inline bool factorLump(const CoalescedBlockMatrixSkel& skel, T* data, int64_t lump,
                                bool setAside = false) {
    int64_t lumpStart = skel.lumpStart[lump];
    int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
    int64_t colStart = skel.chainColPtr[lump];
    int64_t dataPtr = skel.chainData[colStart];

    int64_t gatheredStart = skel.boardColPtr[lump];
    int64_t gatheredEnd = skel.boardColPtr[lump + 1];
    int64_t rowDataStart = skel.boardChainColOrd[gatheredStart + 1];
    int64_t rowDataEnd = skel.boardChainColOrd[gatheredEnd - 1];
    int64_t belowDiagStart = skel.chainData[colStart + rowDataStart];
    int64_t numRows = skel.chainRowsTillEnd[colStart + rowDataEnd - 1] -
                      skel.chainRowsTillEnd[colStart + rowDataStart - 1];
    Eigen::Map<MatRMaj<T>> belowDiagBlock(data + belowDiagStart, numRows, lumpSize);

    // in-place lower diag cholesky dec on diagonal block
    Eigen::Map<MatRMaj<T>> diagBlock(data + dataPtr, lumpSize, lumpSize);
    {
      Eigen::LLT<Eigen::Ref<MatRMaj<T>>> llt(diagBlock);
      if (setAside) {
        // (Eigen's test of the pivots lets NaN through: the diagonal of the factor tells)
        if (llt.info() != Eigen::Success ||
            factoredDiagStatus(data + dataPtr, lumpSize, lumpSize) != 0) {
          diagBlock.setZero();
          belowDiagBlock.setZero();
          return true;
        }
      } else if (llt.info() != Eigen::Success) {
        diagBlock.setConstant(std::numeric_limits<T>::quiet_NaN());  // see markFailedFactor
      }
    }

    diagBlock.template triangularView<Eigen::Lower>()
        .transpose()
        .template solveInPlace<Eigen::OnTheRight>(belowDiagBlock);
    return false;
  }

  static inline void factorSpan(const CoalescedBlockMatrixSkel& skel, T* data, int64_t span) {
    int64_t lump = skel.spanToLump[span];
    int64_t spanOffsetInLump = skel.spanOffsetInLump[span];
    int64_t spanIndexInLump = span - skel.lumpToSpan[lump];
    int64_t spanSize = skel.spanStart[span + 1] - skel.spanStart[span];
    int64_t lumpStart = skel.lumpStart[lump];
    int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
    int64_t colStart = skel.chainColPtr[lump];
    int64_t diagBlockPtr = skel.chainData[colStart + spanIndexInLump] + spanOffsetInLump;

    // in-place lower diag cholesky dec on diagonal block
    OuterStridedMatM<T> diagBlock(data + diagBlockPtr, spanSize, spanSize, OuterStride(lumpSize));
    {
      Eigen::LLT<Eigen::Ref<MatRMaj<T>>> llt(diagBlock);
      if (llt.info() != Eigen::Success) {
        diagBlock.setConstant(std::numeric_limits<T>::quiet_NaN());  // see markFailedFactor
      }
    }

    int64_t gatheredEnd = skel.boardColPtr[lump + 1];
    int64_t rowDataEnd = skel.boardChainColOrd[gatheredEnd - 1];
    int64_t belowDiagPtr = skel.chainData[colStart + spanIndexInLump + 1] + spanOffsetInLump;
    int64_t numRows = skel.chainRowsTillEnd[colStart + rowDataEnd - 1] -
                      skel.chainRowsTillEnd[colStart + spanIndexInLump];

    OuterStridedMatM<T> belowDiagBlock(data + belowDiagPtr, numRows, spanSize,
                                       OuterStride(lumpSize));
    diagBlock.template triangularView<Eigen::Lower>()
        .transpose()
        .template solveInPlace<Eigen::OnTheRight>(belowDiagBlock);
  }

  static inline void stridedMatSub(T* dst, int64_t dstStride, const T* src, int64_t srcStride,
                                   int64_t rSize, int64_t cSize) {
    for (uint j = 0; j < rSize; j++) {
      for (uint i = 0; i < cSize; i++) {
        dst[i] -= src[i];
      }
      dst += dstStride;
      src += srcStride;
    }
  }

  static void prepareContextForTargetLump(const CoalescedBlockMatrixSkel& skel, int64_t targetLump,
                                          std::vector<int64_t>& spanToChainOffset) {
    for (int64_t i = skel.chainColPtr[targetLump], iEnd = skel.chainColPtr[targetLump + 1];
         i < iEnd; i++) {
      spanToChainOffset[skel.chainRowSpan[i]] = skel.chainData[i];
    }
  }

  static inline T* elimDiagBlock(int m, int k, T* A, int lda, T* B) {
    T* A_row = A;
    T* B_row = B;
    for (int i = 0; i < m; i++) {
      T* C_row = B;
      for (int j = 0; j <= i; j++) {
        T& v = A_row[j];
        for (int q = 0; q < k; q++) {
          v -= B_row[q] * C_row[q];
        }
        C_row += k;
      }
      A_row += lda;
      B_row += k;
    }
    return B_row;
  }

  static inline T* elimBlock(int m, int n, int k, T* A, int lda, T* B, T* C) {
    T* A_row = A;
    T* B_row = B;
    for (int i = 0; i < m; i++) {
      T* C_row = C;
      for (int j = 0; j < n; j++) {
        T& v = A_row[j];
        for (int q = 0; q < k; q++) {
          v -= B_row[q] * C_row[q];
        }
        C_row += k;
      }
      A_row += lda;
      B_row += k;
    }
    return B_row;
  }

  // Which routine eliminates a row: eliminateRowChain sets the offsets of all the blocks of the
  // target column once per row, eliminateVerySparseRowChain finds every updated block by bisection
  // (and its updates are slower). The former, unless the target column has many more blocks than
  // the row has chains
  static bool rowUsesChainOffsets(const CpuBaseSymElimCtx& elim,
                                  const CoalescedBlockMatrixSkel& skel, int64_t sRel) {
    int64_t targetLump = skel.spanToLump[elim.rowSpan[sRel]];
    int64_t colChains = skel.chainColPtr[targetLump + 1] - skel.chainColPtr[targetLump];
    return colChains <= kMaxColChainsPerRowChain * (elim.rowPtr[sRel + 1] - elim.rowPtr[sRel]);
  }

  // (kept out of line: when inlined into the loops over the rows it was 5% slower on bundle
  // adjustment problems, with gcc 15)
  BASPACHO_NOINLINE static void eliminateRowChain(const CpuBaseSymElimCtx& elim,
                                                  const CoalescedBlockMatrixSkel& skel, T* data,
                                                  int64_t sRel,
                                                  std::vector<int64_t>& spanToChainOffset) {
    int64_t s = elim.rowSpan[sRel];
    int64_t targetLump = skel.spanToLump[s];
    int64_t targetLumpSize = skel.lumpStart[targetLump + 1] - skel.lumpStart[targetLump];
    int64_t spanOffsetInLump = skel.spanStart[s] - skel.lumpStart[targetLump];
    prepareContextForTargetLump(skel, targetLump, spanToChainOffset);

    const int64_t* pChainRowsTillEnd = skel.chainRowsTillEnd.data();
    const int64_t* pChainRowSpan = skel.chainRowSpan.data();
    const int64_t* pSpanToChainOffset = spanToChainOffset.data();

    // iterate over chains present in this row
    for (int64_t i = elim.rowPtr[sRel], iEnd = elim.rowPtr[sRel + 1]; i < iEnd; i++) {
      int64_t lump = elim.colLump[i];
      int64_t chainColOrd = elim.chainColOrd[i];
      BASPACHO_CHECK_GE(chainColOrd,
                        1);  // there must be a diagonal block

      int64_t ptrStart = skel.chainColPtr[lump] + chainColOrd;
      int64_t ptrEnd = skel.chainColPtr[lump + 1];
      BASPACHO_CHECK_EQ(pChainRowSpan[ptrStart], s);

      int64_t nRowsAbove = pChainRowsTillEnd[ptrStart - 1];
      int64_t nRowsChain = pChainRowsTillEnd[ptrStart] - nRowsAbove;
      T* origDataStart = data + skel.chainData[ptrStart];
      BASPACHO_CHECK_EQ(nRowsChain, skel.spanStart[s + 1] - skel.spanStart[s]);
      int64_t lumpSize = skel.lumpStart[lump + 1] - skel.lumpStart[lump];

      T* headTargetData = data + spanOffsetInLump + pSpanToChainOffset[pChainRowSpan[ptrStart]];
      T* nextDataStart =
          elimDiagBlock(nRowsChain, lumpSize, headTargetData, targetLumpSize, origDataStart);

      // assemble blocks, iterating on chain and below chains
      int64_t nextRelRow = pChainRowsTillEnd[ptrStart] - nRowsAbove;
      for (int64_t ptr = ptrStart + 1; ptr < ptrEnd; ptr++) {
        int64_t s2 = pChainRowSpan[ptr];
        int64_t relRow = nextRelRow;
        nextRelRow = pChainRowsTillEnd[ptr] - nRowsAbove;
        int64_t s2_size = nextRelRow - relRow;

        // incomment below if check is needed
        // BASPACHO_CHECK(spanToChainOffset[s2] != kInvalid);
        T* targetData = data + spanOffsetInLump + pSpanToChainOffset[s2];

        nextDataStart = elimBlock(s2_size, nRowsChain, lumpSize, targetData, targetLumpSize,
                                  nextDataStart, origDataStart);
      }
    }
  }

  static void eliminateVerySparseRowChain(const CpuBaseSymElimCtx& elim,
                                          const CoalescedBlockMatrixSkel& skel, T* data,
                                          int64_t sRel, std::vector<T>& reusableTmpBuf) {
    int64_t s = elim.rowSpan[sRel];
    int64_t targetLump = skel.spanToLump[s];
    int64_t targetLumpSize = skel.lumpStart[targetLump + 1] - skel.lumpStart[targetLump];
    int64_t spanOffsetInLump = skel.spanStart[s] - skel.lumpStart[targetLump];
    int64_t bisectStart = skel.chainColPtr[targetLump];
    int64_t bisectEnd = skel.chainColPtr[targetLump + 1];

    // iterate over chains present in this row
    for (int64_t i = elim.rowPtr[sRel], iEnd = elim.rowPtr[sRel + 1]; i < iEnd; i++) {
      int64_t lump = elim.colLump[i];
      int64_t chainColOrd = elim.chainColOrd[i];
      BASPACHO_CHECK_GE(chainColOrd,
                        1);  // there must be a diagonal block

      int64_t ptrStart = skel.chainColPtr[lump] + chainColOrd;
      int64_t ptrEnd = skel.chainColPtr[lump + 1];
      BASPACHO_CHECK_EQ(skel.chainRowSpan[ptrStart], s);

      int64_t nRowsAbove = skel.chainRowsTillEnd[ptrStart - 1];
      int64_t nRowsChain = skel.chainRowsTillEnd[ptrStart] - nRowsAbove;
      // (rows from this chain to the end of the column: with the rows above too, the product
      // below would read past the column, into data being written by other threads)
      int64_t nRowsOnward = skel.chainRowsTillEnd[ptrEnd - 1] - nRowsAbove;
      int64_t dataOffset = skel.chainData[ptrStart];
      BASPACHO_CHECK_EQ(nRowsChain, skel.spanStart[s + 1] - skel.spanStart[s]);
      int64_t lumpSize = skel.lumpStart[lump + 1] - skel.lumpStart[lump];

      Eigen::Map<MatRMaj<T>> chainSubMat(data + dataOffset, nRowsChain, lumpSize);
      Eigen::Map<MatRMaj<T>> chainOnwardSubMat(data + dataOffset, nRowsOnward, lumpSize);

      reusableTmpBuf.resize(nRowsOnward * nRowsChain);
      Eigen::Map<MatRMaj<T>> prod(reusableTmpBuf.data(), nRowsOnward, nRowsChain);
      prod.noalias() = chainOnwardSubMat * chainSubMat.transpose();

      // assemble blocks, iterating on chain and below chains
      for (int64_t ptr = ptrStart; ptr < ptrEnd; ptr++) {
        int64_t s2 = skel.chainRowSpan[ptr];
        int64_t relRow = skel.chainRowsTillEnd[ptr - 1] - nRowsAbove;
        int64_t s2_size = skel.chainRowsTillEnd[ptr] - nRowsAbove - relRow;

        int64_t pos = bisect(skel.chainRowSpan.data() + bisectStart, bisectEnd - bisectStart, s2);
        int64_t chainOffset = skel.chainData[bisectStart + pos];
        T* targetData = data + spanOffsetInLump + chainOffset;

        stridedMatSub(targetData, targetLumpSize, prod.data() + nRowsChain * relRow, nRowsChain,
                      s2_size, nRowsChain);
      }
    }
  }

  // temporary data
  const CpuBaseSymbolicCtx& sym;
  std::vector<T> tempBuffer;
  std::vector<int64_t> spanToChainOffset;
  bool setAside = false;  // see setAsideFailedLumps
  // see eliminatedLumps: the lumps before `eliminatedLumpsEnd` of `eliminatedData` are factored
  const T* eliminatedData = nullptr;
  int64_t eliminatedLumpsEnd = 0;
};

// true for the diagonal block of a lump set aside by a checked factorization, which is solved by
// writing zero (see NumericCtxBase::setAsideFailedLumps)
template <typename T>
inline bool isSetAside(const T* diagBlock) {
  return diagBlock[0] == T(0);
}

template <typename T>
struct CpuBaseSolveCtx : SolveCtx<T> {
  CpuBaseSolveCtx(const CpuBaseSymbolicCtx& sym, int nRHS) : sym(sym), nRHS(nRHS) {}
  virtual ~CpuBaseSolveCtx() override {}

  // the temporary buffer holds a block of rows below a diagonal block, for all right-hand sides.
  // It grows on demand and is kept for later calls with the same context.
  virtual void reserve(int64_t numRows) override { tmpBufForRows(numRows); }

  virtual bool restrictRHS(int numActive) override {
    BASPACHO_CHECK_LE(numActive, this->numRHS);
    nRHS = numActive;
    return true;
  }

  T* tmpBufForRows(int64_t numRows) {
    if ((int64_t)tmpBuf.size() < numRows * nRHS) {
      tmpBuf.clear();
      tmpBuf.resize(numRows * nRHS);
    }
    return tmpBuf.data();
  }

  // number of rows of the chains [chainColPtr, chainColPtr + numColItems)
  int64_t chainRows(int64_t chainColPtr, int64_t numColItems) const {
    return sym.skel.chainRowsTillEnd[chainColPtr + numColItems - 1] -
           sym.skel.chainRowsTillEnd[chainColPtr - 1];
  }

  virtual void symm(const T* data, int64_t offM, int64_t n, const T* C, int64_t offC, int64_t ldc,
                    T* D, int64_t ldd, T alpha) override {
    auto timer = sym.symmStat.instance();
    Eigen::Map<const MatRMaj<T>> matA(data + offM, n, n);
    OuterStridedCMajMatK<T> matC(C + offC, n, nRHS, OuterStride(ldc));
    OuterStridedCMajMatM<T> matD(D + offC, n, nRHS, OuterStride(ldd));

    matD.noalias() += alpha * (MatRMaj<T>(matA.template selfadjointView<Eigen::Lower>()) * matC);
  }

  virtual void solveL(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                      int64_t ldc) override {
    auto timer = sym.solveLStat.instance();
    Eigen::Map<const MatRMaj<T>> matA(data + offM, n, n);
    OuterStridedCMajMatM<T> matC(C + offC, n, nRHS, OuterStride(ldc));
    matA.template triangularView<Eigen::Lower>().solveInPlace(matC);
  }

  virtual void gemv(const T* data, int64_t offM, int64_t nRows, int64_t nCols, const T* A,
                    int64_t offA, int64_t lda, T alpha) override {
    auto timer = sym.solveGemvStat.instance();
    Eigen::Map<const MatRMaj<T>> matM(data + offM, nRows, nCols);
    OuterStridedCMajMatK<T> matA(A + offA, nCols, nRHS, OuterStride(lda));
    Eigen::Map<MatRMaj<T>> matC(tmpBufForRows(nRows), nRows, nRHS);
    matC.noalias() = alpha * (matM * matA);
  }

  virtual void solveLt(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                       int64_t ldc) override {
    auto timer = sym.solveLtStat.instance();
    Eigen::Map<const MatRMaj<T>> matA(data + offM, n, n);
    OuterStridedCMajMatM<T> matC(C + offC, n, nRHS, OuterStride(ldc));
    matA.template triangularView<Eigen::Lower>().adjoint().solveInPlace(matC);
  }

  virtual void gemvT(const T* data, int64_t offM, int64_t nRows, int64_t nCols, T* A, int64_t offA,
                     int64_t lda, T alpha) override {
    auto timer = sym.solveGemvTStat.instance();
    Eigen::Map<const MatRMaj<T>> matM(data + offM, nRows, nCols);
    OuterStridedCMajMatM<T> matA(A + offA, nCols, nRHS, OuterStride(lda));
    Eigen::Map<const MatRMaj<T>> matC(tmpBuf.data(), nRows, nRHS);
    matA.noalias() += alpha * (matM.transpose() * matC);
  }

  const CpuBaseSymbolicCtx& sym;
  int64_t nRHS;
  std::vector<T> tmpBuf;
};

}  // end namespace BaSpaCho
