/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <alloca.h>
#include <dispenso/parallel_for.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include "baspacho/baspacho/DebugMacros.h"
#include "baspacho/baspacho/MatOpsCpuBase.h"
#include "baspacho/baspacho/Utils.h"

#ifdef BASPACHO_USE_BLAS
#ifdef BASPACHO_USE_MKL
#include "mkl.h"
#define BLAS_INT MKL_INT
#define BASPACHO_USE_TRSM_WORAROUND 0
#else
#include "baspacho/baspacho/BlasDefs.h"
#define BASPACHO_USE_TRSM_WORAROUND 1
#endif
#endif  // BASPACHO_USE_BLAS

namespace BaSpaCho {

using namespace std;
using hrc = chrono::high_resolution_clock;
using tdelta = chrono::duration<double>;

// the states of fewer lumps than this are read by one thread (see lumpStatus)
static constexpr int64_t kMinParallelStatusLumps = 16384;

static bool elimRangeUsesThreads(const CoalescedBlockMatrixSkel& skel, int64_t lumpsBegin,
                                 int64_t lumpsEnd) {
  return skel.chainData[skel.chainColPtr[lumpsEnd]] -
             skel.chainData[skel.chainColPtr[lumpsBegin]] >=
         kMinParallelElimEntries;
}

struct BlasSymbolicCtx : CpuBaseSymbolicCtx {
  BlasSymbolicCtx(const CoalescedBlockMatrixSkel& skel, int numThreads,
                  bool threadIndependentResults)
      : CpuBaseSymbolicCtx(skel),
        useThreads(numThreads > 1),
        threadIndependentResults(threadIndependentResults),
        threadPool(useThreads ? numThreads : 0) {}

  virtual NumericCtxBase* createNumericCtxForType(std::type_index tIdx, int64_t tempBufSize,
                                                  int batchSize) override;

  virtual SolveCtxBase* createSolveCtxForType(std::type_index tIdx, int nRHS,
                                              int batchSize) override;

  bool useThreads;
  // without threads, the fragmented ops run the code used with threads (see fastOps)
  bool threadIndependentResults;
  mutable dispenso::ThreadPool threadPool;
};

// Blas ops aiming at high performance using BLAS/LAPACK
struct BlasOps : Ops {
  BlasOps(int numThreads, bool threadIndependentResults)
      : numThreads(numThreads), threadIndependentResults(threadIndependentResults) {}
  virtual SymbolicCtxPtr createSymbolicCtx(const CoalescedBlockMatrixSkel& skel,
                                           const std::vector<int64_t>& /* permutation */) override {
    return SymbolicCtxPtr(new BlasSymbolicCtx(skel, numThreads, threadIndependentResults));
  }
  int numThreads;
  bool threadIndependentResults;
};

template <typename T>
struct BlasNumericCtx : CpuBaseNumericCtx<T> {
  BlasNumericCtx(const BlasSymbolicCtx& sym, int64_t bufSize, int64_t numSpans)
      : CpuBaseNumericCtx<T>(sym, bufSize, numSpans), sym(sym) {}

  virtual void pseudoFactorSpans(T* data, int64_t spanBegin, int64_t spanEnd) override {
    auto timer = sym.pseudoFactorStat.instance();
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    if (!sym.useThreads) {
      for (int64_t s = spanBegin; s < spanEnd; s++) {
        factorSpan(skel, data, s);
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(spanBegin, spanEnd, 1L),
                             [&](int64_t sBegin, int64_t sEnd) {
                               for (int64_t s = sBegin; s < sEnd; s++) {
                                 factorSpan(skel, data, s);
                               }
                             });
    }
  }

  virtual void doElimination(const SymElimCtx& elimData, T* data, int64_t lumpsBegin,
                             int64_t lumpsEnd) override {
    const CpuBaseSymElimCtx* pElim = dynamic_cast<const CpuBaseSymElimCtx*>(&elimData);
    BASPACHO_CHECK_NOTNULL(pElim);
    const CpuBaseSymElimCtx& elim = *pElim;
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    auto timer = elim.elimStat.instance();

    int64_t numElimRows = elim.rowSpan.size();
    bool lumpThreads = sym.useThreads && elimRangeUsesThreads(skel, lumpsBegin, lumpsEnd);
    bool rowThreads = lumpThreads;

    if (!lumpThreads) {
      bool anySetAside = false;
      for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
        anySetAside |= factorLump(skel, data, l, setAside);
      }
      this->eliminatedLumps(data, lumpsBegin, lumpsEnd, anySetAside);
    } else {
      std::atomic<bool> anySetAside(false);
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(lumpsBegin, lumpsEnd, 5L),
                             [&](int64_t lBegin, int64_t lEnd) {
                               bool chunkSetAside = false;
                               for (int64_t l = lBegin; l < lEnd; l++) {
                                 chunkSetAside |= factorLump(skel, data, l, setAside);
                               }
                               if (chunkSetAside) {
                                 anySetAside.store(true, std::memory_order_relaxed);
                               }
                             });
      this->eliminatedLumps(data, lumpsBegin, lumpsEnd, anySetAside.load());
    }

    if (!rowThreads) {
      // (the offsets are set again by prepareAssemble before they are used by assemble)
      // (the rows are independent: one loop per routine)
      int64_t numSparseRows = 0;
      for (int64_t sRel = 0L; sRel < numElimRows; sRel++) {
        if (rowUsesChainOffsets(elim, skel, sRel)) {
          eliminateRowChain(elim, skel, data, sRel, spanToChainOffset);
        } else {
          numSparseRows++;
        }
      }
      if (numSparseRows > 0) {
        vector<T> reusableTmpBuf;
        for (int64_t sRel = 0L; sRel < numElimRows; sRel++) {
          if (!rowUsesChainOffsets(elim, skel, sRel)) {
            eliminateVerySparseRowChain(elim, skel, data, sRel, reusableTmpBuf);
          }
        }
      }
    } else {
      // each thread needs offsets for all the spans: the arrays are kept for the next ranges of
      // this factorization (the numeric context lives for one call to factor)
      struct ElimContext {
        BlasNumericCtx* owner;
        std::vector<int64_t> spanToChainOffset;
        std::vector<T> reusableTmpBuf;
        explicit ElimContext(BlasNumericCtx* owner) : owner(owner) {
          {
            std::lock_guard<std::mutex> lock(owner->elimScratchMutex);
            if (!owner->elimScratch.empty()) {
              spanToChainOffset = std::move(owner->elimScratch.back());
              owner->elimScratch.pop_back();
            }
          }
          spanToChainOffset.resize(owner->spanToChainOffset.size());
        }
        ElimContext(ElimContext&& other) = default;
        ~ElimContext() {
          if (!spanToChainOffset.empty()) {
            std::lock_guard<std::mutex> lock(owner->elimScratchMutex);
            owner->elimScratch.push_back(std::move(spanToChainOffset));
          }
        }
      };
      vector<ElimContext> contexts;
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(
          taskSet, contexts, [this]() -> ElimContext { return ElimContext(this); },
          dispenso::makeChunkedRange(0L, numElimRows, 5L),
          [&](ElimContext& ctx, int64_t sBegin, int64_t sEnd) {
            int64_t numSparseRows = 0;
            for (int64_t sRel = sBegin; sRel < sEnd; sRel++) {
              if (rowUsesChainOffsets(elim, skel, sRel)) {
                eliminateRowChain(elim, skel, data, sRel, ctx.spanToChainOffset);
              } else {
                numSparseRows++;
              }
            }
            if (numSparseRows > 0) {
              for (int64_t sRel = sBegin; sRel < sEnd; sRel++) {
                if (!rowUsesChainOffsets(elim, skel, sRel)) {
                  eliminateVerySparseRowChain(elim, skel, data, sRel, ctx.reusableTmpBuf);
                }
              }
            }
          });
    }
  }

#ifdef BASPACHO_USE_BLAS
  virtual void potrf(int64_t n, T* data, int64_t offA) override;

  virtual void trsm(int64_t n, int64_t k, T* data, int64_t offA, int64_t offB) override;

  virtual void saveSyrkGemm(int64_t m, int64_t n, int64_t k, const T* data,
                            int64_t offset) override;
#endif  // BASPACHO_USE_BLAS

  virtual void prepareAssemble(int64_t targetLump) override {
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    for (int64_t i = skel.chainColPtr[targetLump], iEnd = skel.chainColPtr[targetLump + 1];
         i < iEnd; i++) {
      spanToChainOffset[skel.chainRowSpan[i]] = skel.chainData[i];
    }
  }

  virtual void assemble(T* data, int64_t rectRowBegin,
                        int64_t dstStride,  //
                        int64_t srcColDataOffset, int64_t srcRectWidth, int64_t numBlockRows,
                        int64_t numBlockCols) override {
    auto timer = sym.asmblStat.instance(sizeof(T), numBlockRows, numBlockCols);
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + srcColDataOffset;
    const int64_t* pToSpan = skel.chainRowSpan.data() + srcColDataOffset;
    const int64_t* pSpanToChainOffset = spanToChainOffset.data();
    const int64_t* pSpanOffsetInLump = skel.spanOffsetInLump.data();
    const T* matRectPtr = tempBuffer.data();

    if (!sym.useThreads) {
      // non-threaded reference implementation:
      assembleBlockRows(0, numBlockRows, numBlockCols, rectRowBegin, srcRectWidth, dstStride,
                        chainRowsTillEnd, pToSpan, pSpanToChainOffset, pSpanOffsetInLump,
                        matRectPtr, data);
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(0L, numBlockRows, 3L),
                             [&](int64_t rFrom, int64_t rTo) {
                               for (int64_t r = rFrom; r < rTo; r++) {
                                 int64_t rBegin = chainRowsTillEnd[r - 1] - rectRowBegin;
                                 int64_t rSize = chainRowsTillEnd[r] - rBegin - rectRowBegin;
                                 int64_t rParam = pToSpan[r];
                                 int64_t rOffset = pSpanToChainOffset[rParam];
                                 const T* matRowPtr = matRectPtr + rBegin * srcRectWidth;

                                 int64_t cEnd = std::min(numBlockCols, r + 1);
                                 int64_t nextCStart = chainRowsTillEnd[-1] - rectRowBegin;
                                 for (int64_t c = 0; c < cEnd; c++) {
                                   int64_t cStart = nextCStart;
                                   nextCStart = chainRowsTillEnd[c] - rectRowBegin;
                                   int64_t cSize = nextCStart - cStart;
                                   int64_t offset = rOffset + pSpanOffsetInLump[pToSpan[c]];

                                   T* dst = data + offset;
                                   const T* src = matRowPtr + cStart;
                                   stridedMatSub(dst, dstStride, src, srcRectWidth, rSize, cSize);
                                 }
                               }
                             });
    }
  }

  // (a factor with parameters set aside, or one read back later, is read with many threads)
  virtual void readLumpStatus(const T* data, int64_t lumpsBegin, int64_t lumpsEnd,
                              uint8_t* status) override {
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    if (!sym.useThreads || lumpsEnd - lumpsBegin < kMinParallelStatusLumps) {
      CpuBaseNumericCtx<T>::readLumpStatus(data, lumpsBegin, lumpsEnd, status);
      return;
    }
    dispenso::TaskSet taskSet(sym.threadPool);
    dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(lumpsBegin, lumpsEnd, 1024L),
                           [&](int64_t lBegin, int64_t lEnd) {
                             for (int64_t l = lBegin; l < lEnd; l++) {
                               status[l - lumpsBegin] = lumpStatusOf(skel, data, l);
                             }
                           });
  }

  using CpuBaseNumericCtx<T>::factorLump;
  using CpuBaseNumericCtx<T>::lumpStatusOf;
  using CpuBaseNumericCtx<T>::factorSpan;
  using CpuBaseNumericCtx<T>::eliminateRowChain;
  using CpuBaseNumericCtx<T>::eliminateVerySparseRowChain;
  using CpuBaseNumericCtx<T>::rowUsesChainOffsets;
  using CpuBaseNumericCtx<T>::stridedMatSub;

  using CpuBaseNumericCtx<T>::tempBuffer;
  using CpuBaseNumericCtx<T>::spanToChainOffset;
  using CpuBaseNumericCtx<T>::setAside;

  // per-thread span-to-chain offsets of doElimination, reused by the ranges of a factorization
  std::mutex elimScratchMutex;
  std::vector<std::vector<int64_t>> elimScratch;

  const BlasSymbolicCtx& sym;
};

#ifdef BASPACHO_USE_BLAS
template <>
void BlasNumericCtx<double>::potrf(int64_t n, double* data, int64_t offA) {
  auto timer = sym.potrfStat.instance(sizeof(double), n);
  if (sym.potrfStat.enabled) {  // stats are opt-in
    sym.potrfBiggestN = std::max(sym.potrfBiggestN, n);
  }

  if (LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', n, data + offA, n) != 0) {
    markFailedFactor(data + offA, n * n);
  }
}

template <>
void BlasNumericCtx<float>::potrf(int64_t n, float* data, int64_t offA) {
  auto timer = sym.potrfStat.instance(sizeof(float), n);
  if (sym.potrfStat.enabled) {  // stats are opt-in
    sym.potrfBiggestN = std::max(sym.potrfBiggestN, n);
  }

  if (LAPACKE_spotrf(LAPACK_COL_MAJOR, 'U', n, data + offA, n) != 0) {
    markFailedFactor(data + offA, n * n);
  }
}

template <>
void BlasNumericCtx<double>::trsm(int64_t n, int64_t k, double* data, int64_t offA, int64_t offB) {
  auto timer = sym.trsmStat.instance(sizeof(double), n, k);

  // TSRM should be fast but appears very slow in OpenBLAS
  static constexpr bool slowTrsmWorkaround = BASPACHO_USE_TRSM_WORAROUND;
  if (slowTrsmWorkaround) {
    using MatCMajD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

    // col-major's upper = (row-major's lower).transpose()
    Eigen::Map<const MatCMajD> matA(data + offA, n, n);
    dispenso::TaskSet taskSet(sym.threadPool);
    dispenso::parallel_for(
        taskSet, dispenso::makeChunkedRange(0L, k, 16L), [&](int64_t k1, int64_t k2) {
          Eigen::Map<MatRMaj<double>> matB(data + offB + n * k1, k2 - k1, n);
          matA.template triangularView<Eigen::Upper>().template solveInPlace<Eigen::OnTheRight>(
              matB);
        });
    return;
  }

  cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, k, 1.0,
              data + offA, n, data + offB, n);
}

template <>
void BlasNumericCtx<float>::trsm(int64_t n, int64_t k, float* data, int64_t offA, int64_t offB) {
  auto timer = sym.trsmStat.instance(sizeof(float), n, k);

  // TSRM should be fast but appears very slow in OpenBLAS
  static constexpr bool slowTrsmWorkaround = BASPACHO_USE_TRSM_WORAROUND;
  if (slowTrsmWorkaround) {
    using MatCMajD = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

    // col-major's upper = (row-major's lower).transpose()
    Eigen::Map<const MatCMajD> matA(data + offA, n, n);
    dispenso::TaskSet taskSet(sym.threadPool);
    dispenso::parallel_for(
        taskSet, dispenso::makeChunkedRange(0L, k, 16L), [&](int64_t k1, int64_t k2) {
          Eigen::Map<MatRMaj<float>> matB(data + offB + n * k1, k2 - k1, n);
          matA.template triangularView<Eigen::Upper>().template solveInPlace<Eigen::OnTheRight>(
              matB);
        });
    return;
  }

  cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, k, 1.0,
              data + offA, n, data + offB, n);
}

template <>
void BlasNumericCtx<double>::saveSyrkGemm(int64_t m, int64_t n, int64_t k, const double* data,
                                          int64_t offset) {
  auto timer = sym.sygeStat.instance(sizeof(double), m, n, k);
  BASPACHO_CHECK_LE(m * n, (int64_t)tempBuffer.size());

  // in some cases it could be faster with syrk+gemm
  // as it saves some computation, not the case in practice
  bool doSyrk = (m == n) || (m + n + k > 150);
  bool doGemm = !(doSyrk && m == n);

  if (doSyrk) {
    cblas_dsyrk(CblasColMajor, CblasUpper, CblasConjTrans, m, k, 1.0, data + offset, k, 0.0,
                tempBuffer.data(), m);
    if (sym.sygeStat.enabled) {  // stats are opt-in
      sym.syrkCalls++;
    }
  }

  if (doGemm) {
    int64_t gemmStart = doSyrk ? m : 0;
    int64_t gemmInOffset = doSyrk ? m * k : 0;
    int64_t gemmOutOffset = doSyrk ? m * m : 0;
    cblas_dgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, m, n - gemmStart, k, 1.0,
                data + offset, k, data + offset + gemmInOffset, k, 0.0,
                tempBuffer.data() + gemmOutOffset, m);
    if (sym.sygeStat.enabled) {  // stats are opt-in
      sym.gemmCalls++;
    }
  }
}

template <>
void BlasNumericCtx<float>::saveSyrkGemm(int64_t m, int64_t n, int64_t k, const float* data,
                                         int64_t offset) {
  auto timer = sym.sygeStat.instance(sizeof(float), m, n, k);
  BASPACHO_CHECK_LE(m * n, (int64_t)tempBuffer.size());

  // in some cases it could be faster with syrk+gemm
  // as it saves some computation, not the case in practice
  bool doSyrk = (m == n) || (m + n + k > 150);
  bool doGemm = !(doSyrk && m == n);

  if (doSyrk) {
    cblas_ssyrk(CblasColMajor, CblasUpper, CblasConjTrans, m, k, 1.0, data + offset, k, 0.0,
                tempBuffer.data(), m);
    if (sym.sygeStat.enabled) {  // stats are opt-in
      sym.syrkCalls++;
    }
  }

  if (doGemm) {
    int64_t gemmStart = doSyrk ? m : 0;
    int64_t gemmInOffset = doSyrk ? m * k : 0;
    int64_t gemmOutOffset = doSyrk ? m * m : 0;
    cblas_sgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, m, n - gemmStart, k, 1.0,
                data + offset, k, data + offset + gemmInOffset, k, 0.0,
                tempBuffer.data() + gemmOutOffset, m);
    if (sym.sygeStat.enabled) {  // stats are opt-in
      sym.gemmCalls++;
    }
  }
}
#endif  // BASPACHO_USE_BLAS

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

template <typename T>
struct BlasSolveCtx : CpuBaseSolveCtx<T> {
  BlasSolveCtx(const BlasSymbolicCtx& sym, int nRHS) : CpuBaseSolveCtx<T>(sym, nRHS), sym(sym) {}
  virtual ~BlasSolveCtx() override {}

  // calls f(chunkBegin, chunkEnd) for chunks of `chunkSize` items of [begin, end), in parallel
  // if threads are used. The results of the fragmented ops built on it do not depend on the
  // number of threads; without threads they run it only if `sym.threadIndependentResults`,
  // otherwise their serial versions, which are faster but sum in another order.
  template <typename F>
  void forEachChunk(int64_t begin, int64_t end, int64_t chunkSize, F&& f) const {
    if (!sym.useThreads) {
      for (int64_t chunkBegin = begin; chunkBegin < end; chunkBegin += chunkSize) {
        f(chunkBegin, std::min(chunkBegin + chunkSize, end));
      }
      return;
    }
    dispenso::TaskSet taskSet(sym.threadPool);
    dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(begin, end, chunkSize), f);
  }

  virtual void sparseElimSolveL(const SymElimCtx& elimData, const T* data, int64_t lumpsBegin,
                                int64_t lumpsEnd, T* C, int64_t ldc) override {
    auto timer = sym.solveSparseLStat.instance();
    const CpuBaseSymElimCtx* pElim = dynamic_cast<const CpuBaseSymElimCtx*>(&elimData);
    BASPACHO_CHECK_NOTNULL(pElim);
    const CpuBaseSymElimCtx& elim = *pElim;
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    int64_t numElimRows = elim.rowSpan.size();
    bool lumpThreads = sym.useThreads && elimRangeUsesThreads(skel, lumpsBegin, lumpsEnd);
    bool rowThreads = lumpThreads;

    if (!lumpThreads) {
      for (int64_t lump = lumpsBegin; lump < lumpsEnd; lump++) {
        int64_t lumpStart = skel.lumpStart[lump];
        int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
        int64_t colStart = skel.chainColPtr[lump];
        int64_t diagDataPtr = skel.chainData[colStart];

        // in-place lower diag cholesky dec on diagonal block
        Eigen::Map<const MatRMaj<T>> diagBlock(data + diagDataPtr, lumpSize, lumpSize);
        OuterStridedCMajMatM<T> matC(C + lumpStart, lumpSize, nRHS, OuterStride(ldc));
        if (isSetAside(data + diagDataPtr)) {
          matC.setZero();
          continue;
        }
        diagBlock.template triangularView<Eigen::Lower>().solveInPlace(matC);
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(
          taskSet, dispenso::makeChunkedRange(lumpsBegin, lumpsEnd, 5L),
          [&](int64_t lBegin, int64_t lEnd) {
            for (int64_t lump = lBegin; lump < lEnd; lump++) {
              int64_t lumpStart = skel.lumpStart[lump];
              int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
              int64_t colStart = skel.chainColPtr[lump];
              int64_t diagDataPtr = skel.chainData[colStart];

              // in-place lower diag cholesky dec on diagonal block
              Eigen::Map<const MatRMaj<T>> diagBlock(data + diagDataPtr, lumpSize, lumpSize);
              OuterStridedCMajMatM<T> matC(C + lumpStart, lumpSize, nRHS, OuterStride(ldc));
              if (isSetAside(data + diagDataPtr)) {
                matC.setZero();
                continue;
              }
              diagBlock.template triangularView<Eigen::Lower>().solveInPlace(matC);
            }
          });
    }

    if (!rowThreads) {
      for (int64_t sRel = 0L; sRel < numElimRows; sRel++) {
        int64_t rowSpan = elim.rowSpan[sRel];
        int64_t rowSpanStart = skel.spanStart[rowSpan];
        int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;
        OuterStridedCMajMatM<T> matQ(C + rowSpanStart, rowSpanSize, nRHS, OuterStride(ldc));

        for (int64_t i = elim.rowPtr[sRel], iEnd = elim.rowPtr[sRel + 1]; i < iEnd; i++) {
          int64_t lump = elim.colLump[i];
          int64_t lumpStart = skel.lumpStart[lump];
          int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
          int64_t chainColOrd = elim.chainColOrd[i];
          BASPACHO_CHECK_GE(chainColOrd,
                            1);  // there must be a diagonal block

          int64_t ptr = skel.chainColPtr[lump] + chainColOrd;
          BASPACHO_CHECK_EQ(skel.chainRowSpan[ptr], rowSpan);
          int64_t blockPtr = skel.chainData[ptr];

          Eigen::Map<const MatRMaj<T>> block(data + blockPtr, rowSpanSize, lumpSize);
          OuterStridedCMajMatM<T> matC(C + lumpStart, lumpSize, nRHS, OuterStride(ldc));
          matQ -= block * matC;
        }
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(
          taskSet, dispenso::makeChunkedRange(0L, numElimRows, 5L),
          [&, this](int64_t sBegin, int64_t sEnd) {
            for (int64_t sRel = sBegin; sRel < sEnd; sRel++) {
              int64_t rowSpan = elim.rowSpan[sRel];
              int64_t rowSpanStart = skel.spanStart[rowSpan];
              int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;
              OuterStridedCMajMatM<T> matQ(C + rowSpanStart, rowSpanSize, nRHS, OuterStride(ldc));

              for (int64_t i = elim.rowPtr[sRel], iEnd = elim.rowPtr[sRel + 1]; i < iEnd; i++) {
                int64_t lump = elim.colLump[i];
                int64_t lumpStart = skel.lumpStart[lump];
                int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
                int64_t chainColOrd = elim.chainColOrd[i];
                BASPACHO_CHECK_GE(chainColOrd,
                                  1);  // there must be a diagonal block

                int64_t ptr = skel.chainColPtr[lump] + chainColOrd;
                BASPACHO_CHECK_EQ(skel.chainRowSpan[ptr], rowSpan);
                int64_t blockPtr = skel.chainData[ptr];

                Eigen::Map<const MatRMaj<T>> block(data + blockPtr, rowSpanSize, lumpSize);
                OuterStridedCMajMatM<T> matC(C + lumpStart, lumpSize, nRHS, OuterStride(ldc));
                matQ -= block * matC;
              }
            }
          });
    }
  }

  virtual void sparseElimSolveLt(const SymElimCtx& /* elimData */, const T* data,
                                 int64_t lumpsBegin, int64_t lumpsEnd, T* C, int64_t ldc) override {
    auto timer = sym.solveSparseLtStat.instance();
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    bool lumpThreads = sym.useThreads && elimRangeUsesThreads(skel, lumpsBegin, lumpsEnd);

    if (!lumpThreads) {
      for (int64_t lump = lumpsBegin; lump < lumpsEnd; lump++) {
        int64_t lumpStart = skel.lumpStart[lump];
        int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
        int64_t colStart = skel.chainColPtr[lump];
        int64_t colEnd = skel.chainColPtr[lump + 1];
        OuterStridedCMajMatM<T> matC(C + lumpStart, lumpSize, nRHS, OuterStride(ldc));
        int64_t diagDataPtr = skel.chainData[colStart];
        if (isSetAside(data + diagDataPtr)) {
          matC.setZero();
          continue;
        }

        for (int64_t colPtr = colStart + 1; colPtr < colEnd; colPtr++) {
          int64_t rowSpan = skel.chainRowSpan[colPtr];
          int64_t rowSpanStart = skel.spanStart[rowSpan];
          int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;
          int64_t blockPtr = skel.chainData[colPtr];
          Eigen::Map<const MatRMaj<T>> block(data + blockPtr, rowSpanSize, lumpSize);
          OuterStridedCMajMatM<T> matQ(C + rowSpanStart, rowSpanSize, nRHS, OuterStride(ldc));
          matC -= block.transpose() * matQ;
        }

        Eigen::Map<const MatRMaj<T>> diagBlock(data + diagDataPtr, lumpSize, lumpSize);
        diagBlock.template triangularView<Eigen::Lower>().adjoint().solveInPlace(matC);
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(
          taskSet, dispenso::makeChunkedRange(lumpsBegin, lumpsEnd, 5L),
          [&](int64_t lBegin, int64_t lEnd) {
            for (int64_t lump = lBegin; lump < lEnd; lump++) {
              int64_t lumpStart = skel.lumpStart[lump];
              int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
              int64_t colStart = skel.chainColPtr[lump];
              int64_t colEnd = skel.chainColPtr[lump + 1];
              OuterStridedCMajMatM<T> matC(C + lumpStart, lumpSize, nRHS, OuterStride(ldc));
              int64_t diagDataPtr = skel.chainData[colStart];
              if (isSetAside(data + diagDataPtr)) {
                matC.setZero();
                continue;
              }

              for (int64_t colPtr = colStart + 1; colPtr < colEnd; colPtr++) {
                int64_t rowSpan = skel.chainRowSpan[colPtr];
                int64_t rowSpanStart = skel.spanStart[rowSpan];
                int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;
                int64_t blockPtr = skel.chainData[colPtr];
                Eigen::Map<const MatRMaj<T>> block(data + blockPtr, rowSpanSize, lumpSize);
                OuterStridedCMajMatM<T> matQ(C + rowSpanStart, rowSpanSize, nRHS, OuterStride(ldc));
                matC -= block.transpose() * matQ;
              }

              Eigen::Map<const MatRMaj<T>> diagBlock(data + diagDataPtr, lumpSize, lumpSize);
              diagBlock.template triangularView<Eigen::Lower>().adjoint().solveInPlace(matC);
            }
          });
    }
  }

#ifdef BASPACHO_USE_BLAS
  virtual void symm(const T* data, int64_t offset, int64_t n, const T* C, int64_t offC, int64_t ldc,
                    T* D, int64_t ldd, T alpha) override;

  virtual void solveL(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                      int64_t ldc) override;

  virtual void gemv(const T* data, int64_t offM, int64_t nRows, int64_t nCols, const T* A,
                    int64_t offA, int64_t lda, T alpha) override;
#endif  // BASPACHO_USE_BLAS

  static inline void stridedTransAdd(T* dst, int64_t dstStride, const T* src, int64_t srcStride,
                                     int64_t rSize, int64_t cSize) {
    for (uint j = 0; j < rSize; j++) {
      T* pDst = dst + j;
      for (uint i = 0; i < cSize; i++) {
        *pDst += src[i];
        pDst += dstStride;
      }
      src += srcStride;
    }
  }

  virtual void assembleVec(int64_t chainColPtr, int64_t numColItems, T* C, int64_t ldc) override {
    auto timer = sym.solveAssVStat.instance();
    const T* A = tmpBuf.data();
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + chainColPtr;
    const int64_t* toSpan = skel.chainRowSpan.data() + chainColPtr;
    int64_t startRow = chainRowsTillEnd[-1];
    for (int64_t i = 0; i < numColItems; i++) {
      int64_t rowOffset = chainRowsTillEnd[i - 1] - startRow;
      int64_t span = toSpan[i];
      int64_t spanStart = skel.spanStart[span];
      int64_t spanSize = skel.spanStart[span + 1] - spanStart;

      stridedTransAdd(C + spanStart, ldc, A + rowOffset * nRHS, nRHS, spanSize, nRHS);
    }
  }

#ifdef BASPACHO_USE_BLAS
  virtual void solveLt(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                       int64_t ldc) override;

  virtual void gemvT(const T* data, int64_t offM, int64_t nRows, int64_t nCols, T* A, int64_t offA,
                     int64_t lda, T alpha) override;
#endif

  static inline void stridedTransSet(T* dst, int64_t dstStride, const T* src, int64_t srcStride,
                                     int64_t rSize, int64_t cSize) {
    for (uint j = 0; j < rSize; j++) {
      T* pDst = dst + j;
      for (uint i = 0; i < cSize; i++) {
        *pDst = src[i];
        pDst += dstStride;
      }
      src += srcStride;
    }
  }

  virtual void assembleVecT(const T* C, int64_t ldc, /* int64_t nRHS, T* A, */
                            int64_t chainColPtr, int64_t numColItems) override {
    auto timer = sym.solveAssVTStat.instance();
    T* A = this->tmpBufForRows(this->chainRows(chainColPtr, numColItems));
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + chainColPtr;
    const int64_t* toSpan = skel.chainRowSpan.data() + chainColPtr;
    int64_t startRow = chainRowsTillEnd[-1];
    for (int64_t i = 0; i < numColItems; i++) {
      int64_t rowOffset = chainRowsTillEnd[i - 1] - startRow;
      int64_t span = toSpan[i];
      int64_t spanStart = skel.spanStart[span];
      int64_t spanSize = skel.spanStart[span + 1] - spanStart;

      stridedTransSet(A + rowOffset * nRHS, nRHS, C + spanStart, ldc, nRHS, spanSize);
    }
  }

  virtual bool hasFragmentedOps() override { return true; }

  // serial version of `fragmentedMV`: faster than the threaded one run on one thread, but it sums
  // in another order. Kept in its own function, so that the code generated for it does not depend
  // on the threaded version.
  BASPACHO_NOINLINE void fragmentedMVSerial(const T* data, const T* x, int64_t spanBegin,
                                            int64_t spanEnd, T* y, T alpha) {
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    for (int64_t s = spanBegin; s < spanEnd; s++) {
      int64_t sBegin = skel.spanStart[s];
      int64_t sSize = skel.spanStart[s + 1] - sBegin;
      Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVecS(y + sBegin, sSize);
      Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVecS(x + sBegin, sSize);

      // diagonal
      int64_t cPtr = skel.chainColPtr[s];
      Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> dBlock(
          data + skel.chainData[cPtr], sSize, sSize);
      outVecS.noalias() += dBlock.template triangularView<Eigen::Lower>() * inVecS * alpha;
      outVecS.noalias() +=
          dBlock.template triangularView<Eigen::StrictlyLower>().adjoint() * inVecS * alpha;

      // blocks below diag
      for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
        int64_t r = skel.chainRowSpan[p];
        int64_t rBegin = skel.spanStart[r];
        int64_t rSize = skel.spanStart[r + 1] - rBegin;
        int64_t offset = skel.chainData[p];
        Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVecR(x + rBegin, rSize);
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> block(
            data + offset, sSize, rSize);  // swapped
        outVecS.noalias() += block * inVecR * alpha;

        Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVecR(y + rBegin, rSize);
        outVecR.noalias() += block.transpose() * inVecS * alpha;
      }
    }
  }

  virtual void fragmentedMV(const T* data, const T* x, int64_t spanBegin, int64_t spanEnd, T* y,
                            T alpha) override {
    if (!sym.useThreads && !sym.threadIndependentResults) {
      fragmentedMVSerial(data, x, spanBegin, spanEnd, y, alpha);
      return;
    }

    const CoalescedBlockMatrixSkel& skel = sym.skel;

    forEachChunk(
        spanBegin, spanEnd, 8L, [&](int64_t rangeBegin, int64_t rangeEnd) {
          BASPACHO_CHECK_LE(rangeEnd, rangeBegin + 8);
          int64_t dataStart = skel.spanStart[rangeBegin];
          int64_t dataSize = skel.spanStart[rangeEnd] - dataStart;
          T* outData = (T*)alloca(sizeof(T) * dataSize);
          Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(outData, dataSize).setZero();

#if 1
          int64_t rangeSize = rangeEnd - rangeBegin;
          int64_t* boardRowPtr = (int64_t*)alloca(sizeof(int64_t) * rangeSize);
          int64_t* boardRowPtrEnd = (int64_t*)alloca(sizeof(int64_t) * rangeSize);
          std::pair<int64_t, int64_t>* colIndex = (std::pair<int64_t, int64_t>*)alloca(
              sizeof(std::pair<int64_t, int64_t>) * (rangeSize + 1));
          int64_t added = 0;
          for (int64_t i = 0; i < rangeSize; i++) {
            int64_t s = i + rangeBegin;
            int64_t b = boardRowPtr[i] = skel.boardRowPtr[s];
            int64_t bEnd = boardRowPtrEnd[i] = skel.boardRowPtr[s + 1] - 1;
            if (b < bEnd) {
              colIndex[added++] = {skel.boardColLump[b], i};
            }
          }
          rangeSize = added;
          std::sort(colIndex, colIndex + rangeSize);
          colIndex[rangeSize] = {std::numeric_limits<int64_t>::max(), 0};

          while (rangeSize) {
            auto [c, i] = colIndex[0];
            int64_t s = i + rangeBegin;
            int64_t b = boardRowPtr[i];

            if (c >= spanBegin) {
              int64_t sBegin = skel.spanStart[s];
              int64_t sSize = skel.spanStart[s + 1] - sBegin;
              Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(outData + (sBegin - dataStart),
                                                                  sSize);

              int64_t cBegin = skel.spanStart[c];
              int64_t cSize = skel.spanStart[c + 1] - cBegin;
              int64_t offset = skel.chainData[skel.chainColPtr[c] + skel.boardColOrd[b]];

              Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(x + cBegin, cSize);
              Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                  block(data + offset, sSize, cSize);
              outVec.noalias() += block * inVec;
            }

            b++;
            bool beforeEnd = b < boardRowPtrEnd[i];
            boardRowPtr[i] = b;
            std::pair<int64_t, int64_t> newColIndex(
                beforeEnd ? skel.boardColLump[b] : (std::numeric_limits<int64_t>::max() - 1), i);

            // re-sort column indices
            int64_t j = 1;
            while (colIndex[j] < newColIndex) {
              colIndex[j - 1] = colIndex[j];
              j++;
            }
            colIndex[j - 1] = newColIndex;

            if (!beforeEnd) {
              rangeSize--;
            }
          }
#endif
          for (int64_t s = rangeBegin; s < rangeEnd; s++) {
            int64_t sBegin = skel.spanStart[s];
            int64_t sSize = skel.spanStart[s + 1] - sBegin;
            Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(outData + (sBegin - dataStart),
                                                                sSize);

#if 0
            for (int64_t b = skel.boardRowPtr[s + 1] - 2, bEnd = skel.boardRowPtr[s]; b >= bEnd; b--) {
              int64_t c = skel.boardColLump[b];
              if (c < spanBegin) {
                break;
              }

              int64_t cBegin = skel.spanStart[c];
              int64_t cSize = skel.spanStart[c + 1] - cBegin;
              int64_t offset = skel.chainData[skel.chainColPtr[c] + skel.boardColOrd[b]];

              Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(x + cBegin, cSize);
              Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> block(
                  data + offset, sSize, cSize);
              outVec.noalias() += block * inVec;
            }
#endif

            // diagonal
            int64_t cPtr = skel.chainColPtr[s];
            Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec0(x + sBegin, sSize);
            Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                dBlock(data + skel.chainData[cPtr], sSize, sSize);
            outVec.noalias() += dBlock.template triangularView<Eigen::Lower>() * inVec0;
            outVec.noalias() +=
                dBlock.template triangularView<Eigen::StrictlyLower>().adjoint() * inVec0;

            // blocks below diag
            for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
              int64_t r = skel.chainRowSpan[p];
              int64_t rBegin = skel.spanStart[r];
              int64_t rSize = skel.spanStart[r + 1] - rBegin;
              int64_t offset = skel.chainData[p];
              Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(x + rBegin, rSize);
              Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>
                  block(data + offset, sSize, rSize);  // swapped
              outVec.noalias() += block * inVec;
            }
          }

          Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(y + dataStart, dataSize) +=
              Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(outData, dataSize) * alpha;
        });
  }

  // serial version of `fragmentedSolveL` (see `fragmentedMVSerial`)
  BASPACHO_NOINLINE void fragmentedSolveLSerial(const T* data, int64_t spanBegin, int64_t spanEnd,
                                                T* y) {
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    for (int64_t s = spanBegin; s < spanEnd; s++) {
      int64_t sBegin = skel.spanStart[s];
      int64_t sSize = skel.spanStart[s + 1] - sBegin;
      int64_t cPtr = skel.chainColPtr[s];
      Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(y + sBegin, sSize);

      // diagonal
      Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> dBlock(
          data + skel.chainData[cPtr], sSize, sSize);
      dBlock.template triangularView<Eigen::Lower>().solveInPlace(dVec);

      // blocks below diag
      for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
        int64_t r = skel.chainRowSpan[p];
        int64_t rBegin = skel.spanStart[r];
        int64_t rSize = skel.spanStart[r + 1] - rBegin;
        int64_t offset = skel.chainData[p];
        Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(y + rBegin, rSize);
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> block(
            data + offset, rSize, sSize);  // swapped
        outVec.noalias() -= block * dVec;
      }
    }
  }

  virtual void fragmentedSolveL(const T* data, int64_t spanBegin, int64_t spanEnd, T* y) override {
    if (!sym.useThreads && !sym.threadIndependentResults) {
      fragmentedSolveLSerial(data, spanBegin, spanEnd, y);
      return;
    }

    const CoalescedBlockMatrixSkel& skel = sym.skel;

    // iterate [i, i+k] up to spanEnd, then [spanEnd, numSpans]
    static constexpr int kSpan = 128;
    for (int64_t i = spanBegin; i < spanEnd + kSpan; i += kSpan) {
      int64_t subBegin, subEnd;
      if (i < spanEnd) {
        subBegin = i;
        subEnd = std::min(subBegin + kSpan, spanEnd);
      } else {
        subBegin = spanEnd;
        subEnd = skel.numSpans();
      }

      if (subBegin > spanBegin && subBegin < subEnd) {
        forEachChunk(
            subBegin, subEnd, 4L, [&](int64_t rangeBegin, int64_t rangeEnd) {
              BASPACHO_CHECK_LE(rangeEnd, rangeBegin + 4);
              int64_t dataStart = skel.spanStart[rangeBegin];
              int64_t dataSize = skel.spanStart[rangeEnd] - dataStart;
              T* outData = (T*)alloca(sizeof(T) * dataSize);
              Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(outData, dataSize).setZero();

              int64_t rangeSize = rangeEnd - rangeBegin;
              int64_t* boardRowPtr = (int64_t*)alloca(sizeof(int64_t) * rangeSize);
              int64_t* boardRowPtrEnd = (int64_t*)alloca(sizeof(int64_t) * rangeSize);
              std::pair<int64_t, int64_t>* colIndex = (std::pair<int64_t, int64_t>*)alloca(
                  sizeof(std::pair<int64_t, int64_t>) * (rangeSize + 1));
              int64_t added = 0;
              for (int64_t r = 0; r < rangeSize; r++) {
                int64_t s = r + rangeBegin;
                int64_t b = boardRowPtr[r] = skel.boardRowPtr[s];
                int64_t bEnd = boardRowPtrEnd[r] = skel.boardRowPtr[s + 1] - 1;
                if (b < bEnd && skel.boardColLump[b] < subBegin) {
                  colIndex[added++] = {skel.boardColLump[b], r};
                }
              }
              rangeSize = added;
              std::sort(colIndex, colIndex + rangeSize);
              colIndex[rangeSize] = {std::numeric_limits<int64_t>::max(), 0};

              while (rangeSize) {
                auto [c, k] = colIndex[0];
                int64_t s = k + rangeBegin;
                int64_t b = boardRowPtr[k];

                if (c >= spanBegin) {
                  int64_t sBegin = skel.spanStart[s];
                  int64_t sSize = skel.spanStart[s + 1] - sBegin;
                  Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(
                      outData + (sBegin - dataStart), sSize);

                  int64_t cBegin = skel.spanStart[c];
                  int64_t cSize = skel.spanStart[c + 1] - cBegin;
                  int64_t offset = skel.chainData[skel.chainColPtr[c] + skel.boardColOrd[b]];

                  Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(y + cBegin, cSize);
                  Eigen::Map<
                      const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                      block(data + offset, sSize, cSize);
                  outVec.noalias() -= block * inVec;
                }

                b++;
                bool beforeEnd = (b < boardRowPtrEnd[k]) && (skel.boardColLump[b] < subBegin);
                boardRowPtr[k] = b;
                std::pair<int64_t, int64_t> newColIndex(
                    beforeEnd ? skel.boardColLump[b] : std::numeric_limits<int64_t>::max() - 1, k);

                // re-sort column indices
                int64_t j = 1;
                while (colIndex[j] < newColIndex) {
                  colIndex[j - 1] = colIndex[j];
                  j++;
                }
                colIndex[j - 1] = newColIndex;

                if (!beforeEnd) {
                  rangeSize--;
                }
              }

              Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(y + dataStart, dataSize) +=
                  Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(outData, dataSize);
            });
      }  // if

      if (i >= spanEnd) {
        break;
      }

      for (int64_t s = subBegin; s < subEnd; s++) {
        int64_t sBegin = skel.spanStart[s];
        int64_t sSize = skel.spanStart[s + 1] - sBegin;
        int64_t cPtr = skel.chainColPtr[s];
        Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(y + sBegin, sSize);

        // diagonal
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> dBlock(
            data + skel.chainData[cPtr], sSize, sSize);
        dBlock.template triangularView<Eigen::Lower>().solveInPlace(dVec);

        // blocks below diag
        for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
          int64_t r = skel.chainRowSpan[p];
          if (r >= subEnd) {
            break;
          }
          int64_t rBegin = skel.spanStart[r];
          int64_t rSize = skel.spanStart[r + 1] - rBegin;
          int64_t offset = skel.chainData[p];
          Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(y + rBegin, rSize);
          Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> block(
              data + offset, rSize, sSize);  // swapped
          outVec.noalias() -= block * dVec;
        }
      }
    }
  }

  // serial version of `fragmentedSolveLt` (see `fragmentedMVSerial`)
  BASPACHO_NOINLINE void fragmentedSolveLtSerial(const T* data, int64_t spanBegin, int64_t spanEnd,
                                                 T* y) {
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    for (int64_t s = spanEnd - 1; s >= spanBegin; s--) {
      int64_t sBegin = skel.spanStart[s];
      int64_t sSize = skel.spanStart[s + 1] - sBegin;
      int64_t cPtr = skel.chainColPtr[s];
      Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(y + sBegin, sSize);

      // blocks below diag
      for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
        int64_t r = skel.chainRowSpan[p];
        int64_t rBegin = skel.spanStart[r];
        int64_t rSize = skel.spanStart[r + 1] - rBegin;
        int64_t offset = skel.chainData[p];
        Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(y + rBegin, rSize);
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> block(
            data + offset, sSize, rSize);  // swapped
        dVec.noalias() -= block * inVec;
      }

      // diagonal
      Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> dBlock(
          data + skel.chainData[cPtr], sSize, sSize);
      dBlock.template triangularView<Eigen::Upper>().solveInPlace(dVec);
    }
  }

  virtual void fragmentedSolveLt(const T* data, int64_t spanBegin, int64_t spanEnd, T* y) override {
    if (!sym.useThreads && !sym.threadIndependentResults) {
      fragmentedSolveLtSerial(data, spanBegin, spanEnd, y);
      return;
    }

    const CoalescedBlockMatrixSkel& skel = sym.skel;

    for (int64_t subEnd = spanEnd; subEnd > spanBegin; subEnd -= 64) {
      int64_t subBegin = std::max(subEnd - 64, spanBegin);

      if (subEnd < skel.numSpans()) {
        forEachChunk(
            subBegin, subEnd, 2L, [&](int64_t thBegin, int64_t thEnd) {
              BASPACHO_CHECK_LE(thEnd, thBegin + 2);

              for (int64_t s = thEnd - 1; s >= thBegin; s--) {
                int64_t sBegin = skel.spanStart[s];
                int64_t sSize = skel.spanStart[s + 1] - sBegin;
                T* dVecData = (T*)alloca(sizeof(T) * sSize);
                Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(dVecData, sSize);
                dVec.setZero();

                // blocks below diag
                for (int64_t p = skel.chainColPtr[s + 1] - 1; /* */; p--) {
                  int64_t r = skel.chainRowSpan[p];
                  if (r < subEnd) {
                    break;
                  }
                  int64_t rBegin = skel.spanStart[r];
                  int64_t rSize = skel.spanStart[r + 1] - rBegin;
                  int64_t offset = skel.chainData[p];
                  Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(y + rBegin, rSize);
                  Eigen::Map<
                      const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>
                      block(data + offset, sSize, rSize);  // swapped
                  dVec.noalias() -= block * inVec;
                }

                Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(y + sBegin, sSize) += dVec;
              }
            });
      }

      for (int64_t s = subEnd - 1; s >= subBegin; s--) {
        int64_t sBegin = skel.spanStart[s];
        int64_t sSize = skel.spanStart[s + 1] - sBegin;
        int64_t cPtr = skel.chainColPtr[s];
        Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(y + sBegin, sSize);

        // blocks below diag
        for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
          int64_t r = skel.chainRowSpan[p];
          if (r >= subEnd) {
            break;
          }
          int64_t rBegin = skel.spanStart[r];
          int64_t rSize = skel.spanStart[r + 1] - rBegin;
          int64_t offset = skel.chainData[p];
          Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(y + rBegin, rSize);
          Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> block(
              data + offset, sSize, rSize);  // swapped
          dVec.noalias() -= block * inVec;
        }

        // diagonal
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> dBlock(
            data + skel.chainData[cPtr], sSize, sSize);
        dBlock.template triangularView<Eigen::Upper>().solveInPlace(dVec);
      }
    }
  }

  using CpuBaseSolveCtx<T>::nRHS;
  using CpuBaseSolveCtx<T>::tmpBuf;
  using CpuBaseSolveCtx<T>::tmpBufForRows;

  const BlasSymbolicCtx& sym;
};

#ifdef BASPACHO_USE_BLAS
template <>
void BlasSolveCtx<double>::symm(const double* data, int64_t offM, int64_t n, const double* C,
                                int64_t offC, int64_t ldc, double* D, int64_t ldd, double alpha) {
  auto timer = sym.symmStat.instance();
  cblas_dsymm(CblasColMajor, CblasLeft, CblasUpper, n, nRHS, alpha, data + offM, n, C + offC, ldc,
              1.0, D + offC, ldd);
}

template <>
void BlasSolveCtx<float>::symm(const float* data, int64_t offM, int64_t n, const float* C,
                               int64_t offC, int64_t ldc, float* D, int64_t ldd, float alpha) {
  auto timer = sym.symmStat.instance();
  cblas_ssymm(CblasColMajor, CblasLeft, CblasUpper, n, nRHS, alpha, data + offM, n, C + offC, ldc,
              1.0, D + offC, ldd);
}

template <>
void BlasSolveCtx<double>::solveL(const double* data, int64_t offM, int64_t n, double* C,
                                  int64_t offC, int64_t ldc) {
  auto timer = sym.solveLStat.instance();
  cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, nRHS, 1.0,
              data + offM, n, C + offC, ldc);
}

template <>
void BlasSolveCtx<float>::solveL(const float* data, int64_t offM, int64_t n, float* C, int64_t offC,
                                 int64_t ldc) {
  auto timer = sym.solveLStat.instance();
  cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, nRHS, 1.0,
              data + offM, n, C + offC, ldc);
}

template <>
void BlasSolveCtx<double>::gemv(const double* data, int64_t offM, int64_t nRows, int64_t nCols,
                                const double* A, int64_t offA, int64_t lda, double alpha) {
  auto timer = sym.solveGemvStat.instance();
  cblas_dgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nRHS, nRows, nCols, alpha, A + offA, lda,
              data + offM, nCols, 0.0, tmpBufForRows(nRows), nRHS);
}

template <>
void BlasSolveCtx<float>::gemv(const float* data, int64_t offM, int64_t nRows, int64_t nCols,
                               const float* A, int64_t offA, int64_t lda, float alpha) {
  auto timer = sym.solveGemvStat.instance();
  cblas_sgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nRHS, nRows, nCols, alpha, A + offA, lda,
              data + offM, nCols, 0.0, tmpBufForRows(nRows), nRHS);
}

template <>
void BlasSolveCtx<double>::solveLt(const double* data, int64_t offM, int64_t n, double* C,
                                   int64_t offC, int64_t ldc) {
  auto timer = sym.solveLtStat.instance();
  cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, nRHS, 1.0,
              data + offM, n, C + offC, ldc);
}

template <>
void BlasSolveCtx<float>::solveLt(const float* data, int64_t offM, int64_t n, float* C,
                                  int64_t offC, int64_t ldc) {
  auto timer = sym.solveLtStat.instance();
  cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, nRHS, 1.0,
              data + offM, n, C + offC, ldc);
}

template <>
void BlasSolveCtx<double>::gemvT(const double* data, int64_t offM, int64_t nRows, int64_t nCols,
                                 double* A, int64_t offA, int64_t lda, double alpha) {
  auto timer = sym.solveGemvTStat.instance();
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasConjTrans, nCols, nRHS, nRows, alpha, data + offM,
              nCols, tmpBuf.data(), nRHS, 1.0, A + offA, lda);
}

template <>
void BlasSolveCtx<float>::gemvT(const float* data, int64_t offM, int64_t nRows, int64_t nCols,
                                float* A, int64_t offA, int64_t lda, float alpha) {
  auto timer = sym.solveGemvTStat.instance();
  cblas_sgemm(CblasColMajor, CblasNoTrans, CblasConjTrans, nCols, nRHS, nRows, alpha, data + offM,
              nCols, tmpBuf.data(), nRHS, 1.0, A + offA, lda);
}
#endif  // BASPACHO_USE_BLAS

NumericCtxBase* BlasSymbolicCtx::createNumericCtxForType(std::type_index tIdx, int64_t tempBufSize,
                                                         int batchSize) {
  BASPACHO_CHECK_EQ(batchSize, 1);
  if (tIdx == std::type_index(typeid(double))) {
    return new BlasNumericCtx<double>(*this, tempBufSize, skel.spanStart.size() - 1);
  } else if (tIdx == std::type_index(typeid(float))) {
    return new BlasNumericCtx<float>(*this, tempBufSize, skel.spanStart.size() - 1);
  } else {
    return nullptr;
  }
}

SolveCtxBase* BlasSymbolicCtx::createSolveCtxForType(std::type_index tIdx, int nRHS,
                                                     int batchSize) {
  BASPACHO_CHECK_EQ(batchSize, 1);
  if (tIdx == std::type_index(typeid(double))) {
    return new BlasSolveCtx<double>(*this, nRHS);
  } else if (tIdx == std::type_index(typeid(float))) {
    return new BlasSolveCtx<float>(*this, nRHS);
  } else {
    return nullptr;
  }
}

OpsPtr fastOps(int numThreads, bool threadIndependentResults) {
  return OpsPtr(new BlasOps(numThreads, threadIndependentResults));
}

}  // end namespace BaSpaCho
