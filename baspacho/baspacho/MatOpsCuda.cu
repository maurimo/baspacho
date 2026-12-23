/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// This file is also the source of the ROCm backend (AMD GPUs), compiled with HIP when
// BASPACHO_USE_ROCM is defined (see CudaDefs.h, CudaToHip.h)
#ifndef BASPACHO_USE_ROCM
#pragma nv_diag_suppress 20236
#pragma nv_diag_suppress 20012
#endif

#include <chrono>
#include <iostream>
#include <memory>
#include "baspacho/baspacho/CudaAtomic.cuh"
#include "baspacho/baspacho/CudaDefs.h"
#include "baspacho/baspacho/DebugMacros.h"
#include "baspacho/baspacho/MatOps.h"
#include "baspacho/baspacho/MathUtils.h"
#include "baspacho/baspacho/Utils.h"
#ifdef BASPACHO_USE_ROCM
#include "baspacho/baspacho/RocmDense.h"
#endif

namespace BaSpaCho {

using namespace std;
using hrc = chrono::high_resolution_clock;
using tdelta = chrono::duration<double>;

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

// synchronization ops, Cuda version
struct CudaSyncOps {
  static void sync() {
    // can call 'cudaDeviceSynchronize()', but not needed.
    // Called from (stat timer) destructors, therefore it must not throw
    cuWARN(cudaStreamSynchronize(0));
  }
};

struct CudaSymElimCtx : SymElimCtx {
  CudaSymElimCtx() {}
  virtual ~CudaSymElimCtx() override {}

  int64_t numColumns;
  int64_t numBlockPairs;
  DevMirror<int64_t> makeBlockPairEnumStraight;
};

// Owners of the cuBLAS/cuSOLVER handles: as members of CudaSymbolicCtx they are destroyed also
// if its constructor throws after creating them (eg. a failed upload)
struct CublasHandleOwner {
  cublasHandle_t h = nullptr;
  CublasHandleOwner() { cublasCHECK(cublasCreate(&h)); }
  ~CublasHandleOwner() {
    if (h) {
      cublasWARN(cublasDestroy(h));
    }
  }
  CublasHandleOwner(const CublasHandleOwner&) = delete;
  CublasHandleOwner& operator=(const CublasHandleOwner&) = delete;
  operator cublasHandle_t() const { return h; }
};

struct CusolverDnHandleOwner {
  cusolverDnHandle_t h = nullptr;
  CusolverDnHandleOwner() { cusolverCHECK(cusolverDnCreate(&h)); }
  ~CusolverDnHandleOwner() {
    if (h) {
      cusolverWARN(cusolverDnDestroy(h));
    }
  }
  CusolverDnHandleOwner(const CusolverDnHandleOwner&) = delete;
  CusolverDnHandleOwner& operator=(const CusolverDnHandleOwner&) = delete;
  operator cusolverDnHandle_t() const { return h; }
};

struct CudaSymbolicCtx : SymbolicCtx {
  CudaSymbolicCtx(const CoalescedBlockMatrixSkel& skel, const std::vector<int64_t>& permutation)
      : skel(skel) {
    // TODO: support custom stream in the future (cublasSetStream, cusolverDnSetStream)

    devLumpToSpan.load(skel.lumpToSpan);
    devChainRowsTillEnd.load(skel.chainRowsTillEnd);
    devChainRowSpan.load(skel.chainRowSpan);
    devSpanOffsetInLump.load(skel.spanOffsetInLump);
    devLumpStart.load(skel.lumpStart);
    devChainColPtr.load(skel.chainColPtr);
    devChainData.load(skel.chainData);
    devBoardColPtr.load(skel.boardColPtr);
    devBoardChainColOrd.load(skel.boardChainColOrd);
    devSpanStart.load(skel.spanStart);
    devSpanToLump.load(skel.spanToLump);
    devPermutation.load(permutation);
  }

  virtual ~CudaSymbolicCtx() override {}

  virtual PermutedCoalescedAccessor deviceAccessor() override {
    PermutedCoalescedAccessor retv;
    retv.init(devSpanStart.ptr, devSpanToLump.ptr, devLumpStart.ptr, devSpanOffsetInLump.ptr,
              devChainColPtr.ptr, devChainRowSpan.ptr, devChainData.ptr, devPermutation.ptr);
    return retv;
  }

  virtual SymElimCtxPtr prepareElimination(int64_t lumpsBegin, int64_t lumpsEnd) override {
    auto elim = std::make_unique<CudaSymElimCtx>();  // owned also if an upload throws

    vector<int64_t> makeStraight(lumpsEnd - lumpsBegin + 1);

    // for each lump, compute number of pairs contributing to elim
    for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
      int64_t startPtr = skel.chainColPtr[l] + 1;  // skip diag block
      int64_t endPtr = skel.chainColPtr[l + 1];
      int64_t n = endPtr - startPtr;
      makeStraight[l - lumpsBegin] = n * (n + 1) / 2;
    }
    cumSumVec(makeStraight);

    elim->numColumns = lumpsEnd - lumpsBegin;
    elim->numBlockPairs = makeStraight[makeStraight.size() - 1];
    elim->makeBlockPairEnumStraight.load(makeStraight);

    return SymElimCtxPtr(elim.release());
  }

  virtual NumericCtxBase* createNumericCtxForType(type_index tIdx, int64_t tempBufSize,
                                                  int batchSize) override;

  virtual SolveCtxBase* createSolveCtxForType(type_index tIdx, int nRHS, int batchSize) override;

  const CoalescedBlockMatrixSkel& skel;

  CublasHandleOwner cublasH;
  CusolverDnHandleOwner cusolverDnH;
#ifdef BASPACHO_USE_ROCM
  // the dense operations of the factorization, by size (see RocmDense.h)
  mutable RocmDense rocmDense{cublasH, cusolverDnH};
#endif

  DevMirror<int64_t> devLumpToSpan;
  DevMirror<int64_t> devChainRowsTillEnd;
  DevMirror<int64_t> devChainRowSpan;
  DevMirror<int64_t> devSpanOffsetInLump;
  DevMirror<int64_t> devLumpStart;
  DevMirror<int64_t> devChainColPtr;
  DevMirror<int64_t> devChainData;
  DevMirror<int64_t> devBoardColPtr;
  DevMirror<int64_t> devBoardChainColOrd;
  DevMirror<int64_t> devSpanStart;
  DevMirror<int64_t> devSpanToLump;
  DevMirror<int64_t> devPermutation;
};

// cuda ops implemented using CUBLAS and custom kernels
struct CudaOps : Ops {
  virtual SymbolicCtxPtr createSymbolicCtx(const CoalescedBlockMatrixSkel& skel,
                                           const std::vector<int64_t>& permutation) override {
    // cout << "create sym..." << endl;
    return SymbolicCtxPtr(new CudaSymbolicCtx(skel, permutation));
  }
};

template <typename TT, typename B>
__global__ static void factor_lumps_kernel(const int64_t* lumpStart, const int64_t* chainColPtr,
                                           const int64_t* chainData, const int64_t* boardColPtr,
                                           const int64_t* boardChainColOrd,
                                           const int64_t* chainRowsTillEnd, TT* dataB,
                                           int64_t lumpIndexStart, int64_t lumpIndexEnd,
                                           bool setAside, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  T* data = batch.get(dataB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t lump = lumpIndexStart + i;
  if (lump >= lumpIndexEnd) {
    return;
  }
  int64_t lumpSize = lumpStart[lump + 1] - lumpStart[lump];
  int64_t colStart = chainColPtr[lump];
  int64_t dataPtr = chainData[colStart];

  // in-place lower diag cholesky dec on diagonal block
  T* diagBlockPtr = data + dataPtr;
  cholesky(diagBlockPtr, lumpSize, lumpSize);

  int64_t gatheredStart = boardColPtr[lump];
  int64_t gatheredEnd = boardColPtr[lump + 1];
  int64_t rowDataStart = boardChainColOrd[gatheredStart + 1];
  int64_t rowDataEnd = boardChainColOrd[gatheredEnd - 1];
  int64_t belowDiagStart = chainData[colStart + rowDataStart];
  int64_t numRows =
      chainRowsTillEnd[colStart + rowDataEnd - 1] - chainRowsTillEnd[colStart + rowDataStart - 1];

  T* belowDiagBlockPtr = data + belowDiagStart;

  // a failed pivot (not positive, NaN) leaves its mark on the diagonal of the factored block:
  // the lump is set aside, its column becomes zero (see NumericCtxBase::setAsideFailedLumps)
  if (setAside && factoredDiagStatus(diagBlockPtr, lumpSize, lumpSize) != 0) {
    for (int64_t k = 0; k < lumpSize * lumpSize; k++) {
      diagBlockPtr[k] = T(0);
    }
    for (int64_t k = 0; k < numRows * lumpSize; k++) {
      belowDiagBlockPtr[k] = T(0);
    }
    return;
  }
  // (otherwise a zero first pivot must not be taken for that mark: it is a failure, as the
  // negative pivots, which leave NaN)
  if (diagBlockPtr[0] == T(0)) {
    diagBlockPtr[0] = std::numeric_limits<T>::quiet_NaN();
  }

  for (int i = 0; i < numRows; i++) {
    solveUpperT(diagBlockPtr, lumpSize, lumpSize, belowDiagBlockPtr);
    belowDiagBlockPtr += lumpSize;
  }
}

template <typename TT, typename B>
__global__ static void factor_spans_kernel(const int64_t* spanToLump,
                                           const int64_t* spanOffsetInLumpV,
                                           const int64_t* lumpToSpan, const int64_t* spanStart,

                                           const int64_t* lumpStartV, const int64_t* chainColPtr,
                                           const int64_t* chainData, const int64_t* boardColPtr,
                                           const int64_t* boardChainColOrd,
                                           const int64_t* chainRowsTillEnd, TT* dataB,
                                           int64_t spanIndexStart, int64_t spanIndexEnd, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  T* data = batch.get(dataB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t span = spanIndexStart + i;
  if (span >= spanIndexEnd) {
    return;
  }
  int64_t lump = spanToLump[span];
  int64_t spanOffsetInLump = spanOffsetInLumpV[span];
  int64_t spanIndexInLump = span - lumpToSpan[lump];
  int64_t spanSize = spanStart[span + 1] - spanStart[span];
  int64_t lumpStart = lumpStartV[lump];
  int64_t lumpSize = lumpStartV[lump + 1] - lumpStart;
  int64_t colStart = chainColPtr[lump];
  int64_t dataPtr = chainData[colStart + spanIndexInLump] + spanOffsetInLump;

  // in-place lower diag cholesky dec on diagonal block
  T* diagBlockPtr = data + dataPtr;
  cholesky(diagBlockPtr, lumpSize, spanSize);

  int64_t gatheredEnd = boardColPtr[lump + 1];
  int64_t rowDataEnd = boardChainColOrd[gatheredEnd - 1];
  int64_t belowDiagPtr = chainData[colStart + spanIndexInLump + 1] + spanOffsetInLump;
  int64_t numRows =
      chainRowsTillEnd[colStart + rowDataEnd - 1] - chainRowsTillEnd[colStart + spanIndexInLump];

  T* belowDiagBlockPtr = data + belowDiagPtr;
  for (int i = 0; i < numRows; i++) {
    solveUpperT(diagBlockPtr, lumpSize, spanSize, belowDiagBlockPtr);
    belowDiagBlockPtr += lumpSize;
  }
}

template <typename T>
__device__ static inline void do_sparse_elim(const int64_t* chainColPtr, const int64_t* lumpStart,
                                             const int64_t* chainRowSpan, const int64_t* spanStart,
                                             const int64_t* chainData, const int64_t* spanToLump,
                                             const int64_t* spanOffsetInLump, T* data, int64_t l,
                                             int64_t di, int64_t dj) {
  int64_t startPtr = chainColPtr[l] + 1;  // skip diag block
  int64_t lColSize = lumpStart[l + 1] - lumpStart[l];

  int64_t i = startPtr + di;
  int64_t si = chainRowSpan[i];
  int64_t siSize = spanStart[si + 1] - spanStart[si];
  int64_t siDataPtr = chainData[i];
  Eigen::Map<MatRMaj<T>> ilBlock(data + siDataPtr, siSize, lColSize);

  int64_t targetLump = spanToLump[si];
  int64_t targetSpanOffsetInLump = spanOffsetInLump[si];
  int64_t targetStartPtr = chainColPtr[targetLump];  // skip diag block
  int64_t targetEndPtr = chainColPtr[targetLump + 1];
  int64_t targetLumpSize = lumpStart[targetLump + 1] - lumpStart[targetLump];

  int64_t j = startPtr + dj;
  int64_t sj = chainRowSpan[j];
  int64_t sjSize = spanStart[sj + 1] - spanStart[sj];
  int64_t sjDataPtr = chainData[j];

  Eigen::Map<MatRMaj<T>> jlBlock(data + sjDataPtr, sjSize, lColSize);

  uint64_t pos = bisect(chainRowSpan + targetStartPtr, targetEndPtr - targetStartPtr, sj);
  int64_t jiDataPtr = chainData[targetStartPtr + pos];
  OuterStridedMatM<T> jiBlock(data + jiDataPtr + targetSpanOffsetInLump, sjSize, siSize,
                              OuterStride(targetLumpSize));
  // jiBlock -= jlBlock * ilBlock.transpose();
  locked_sub_product(jiBlock, jlBlock, ilBlock);
}

// "naive" elimination kernel, in the sense there is one kernel instance
// per column, and will internally iterate over pairs of blocks (two
// nested loops). Not meant for performance, but as a simpler testing
// version of the below "straigthened" kernel.
template <typename TT, typename B>
__global__ static void sparse_elim_2loops_kernel(
    const int64_t* chainColPtr, const int64_t* lumpStart, const int64_t* chainRowSpan,
    const int64_t* spanStart, const int64_t* chainData, const int64_t* spanToLump,
    const int64_t* spanOffsetInLump, TT* dataB, int64_t lumpIndexStart, int64_t lumpIndexEnd,
    B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  T* data = batch.get(dataB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t l = lumpIndexStart + i;
  if (l >= lumpIndexEnd) {
    return;
  }
  int64_t startPtr = chainColPtr[l] + 1;  // skip diag block
  int64_t endPtr = chainColPtr[l + 1];
  for (int64_t i = startPtr; i < endPtr; i++) {
    for (int64_t j = i; j < endPtr; j++) {
      do_sparse_elim(chainColPtr, lumpStart, chainRowSpan, spanStart, chainData, spanToLump,
                     spanOffsetInLump, data, l, i - startPtr, j - startPtr);
    }
  }
}

// makeBlockPairEnumStraight contains the cumulated sum of nb*(nb+1)/2
// over all columns, nb being the number of blocks in the columns.
// `i` is the index in the index in the list of all pairs of block in
// the same column. We bisect and get as position the column (relative to
// lumpIndexStart), and as offset to the found value the index in range
// 0..nb*(nb+1)/2-1 in the list of *pairs* of blocks in the column. Such
// index if converted to the ordered pair di/dj
template <typename TT, typename B>
__global__ static void sparse_elim_straight_kernel(
    const int64_t* chainColPtr, const int64_t* lumpStart, const int64_t* chainRowSpan,
    const int64_t* spanStart, const int64_t* chainData, const int64_t* spanToLump,
    const int64_t* spanOffsetInLump, TT* dataB, int64_t lumpIndexStart, int64_t lumpIndexEnd,
    const int64_t* makeBlockPairEnumStraight, int64_t numBlockPairs, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  T* data = batch.get(dataB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numBlockPairs) {
    return;
  }
  int64_t pos = bisect(makeBlockPairEnumStraight, lumpIndexEnd - lumpIndexStart, i);
  int64_t l = lumpIndexStart + pos;
  int64_t n = chainColPtr[l + 1] - (chainColPtr[l] + 1);
  auto di_dj = toOrderedPair(n, i - makeBlockPairEnumStraight[pos]);
  do_sparse_elim(chainColPtr, lumpStart, chainRowSpan, spanStart, chainData, spanToLump,
                 spanOffsetInLump, data, l, std::get<0>(di_dj), std::get<1>(di_dj));
}

template <typename T>
__device__ static inline void stridedMatSubDev(T* dst, int64_t dstStride, const T* src,
                                               int64_t srcStride, int64_t rSize, int64_t cSize) {
  for (uint j = 0; j < rSize; j++) {
    for (uint i = 0; i < cSize; i++) {
      dst[i] -= src[i];
    }
    dst += dstStride;
    src += srcStride;
  }
}

struct Plain {
  __device__ bool verify() { return true; }
  __device__ int index() { return 0; }
  template <typename T>
  __device__ T* get(T* ptr) {
    return ptr;
  }
};

struct Batched {
  int batchSize;
  int batchIndex;
  __device__ bool verify() {
    batchIndex = blockIdx.y * blockDim.y + threadIdx.y;
    return batchIndex < batchSize;
  }
  __device__ int index() { return batchIndex; }
  template <typename T>
  __device__ T* get(T* const* ptr) {
    return ptr[batchIndex];
  }
  template <typename T>
  const __device__ T* get(const T* const* ptr) {
    return ptr[batchIndex];
  }
};

#ifdef BASPACHO_USE_ROCM
// rocSOLVER, as LAPACK, stops at the failed pivot of a block which is not positive definite, and
// leaves finite values there (while cuSOLVER leaves NaN): the block is filled with NaN, as on
// the other backends (see markFailedFactor in MatOpsCpuBase.h), so that the failure shows in the
// factor. One thread per column of the block (of each matrix of the batch).
template <typename TT, typename B>
__global__ static void markFailedPotrf_kernel(const int* info, TT* dataB, int64_t n, B batch) {
  if (!batch.verify()) {
    return;
  }
  int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n || info[batch.index()] == 0) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  T* col = batch.get(dataB) + j * n;
  for (int64_t i = 0; i < n; i++) {
    col[i] = std::numeric_limits<T>::quiet_NaN();
  }
}
#endif  // BASPACHO_USE_ROCM

// spanToChainOffset[span] = offset of the chain of row `span` in the target lump's column, for the
// chains [chainBegin, chainEnd) of the column (entries of other spans are left as they are)
__global__ static void spanToChainOffset_kernel(const int64_t* chainRowSpan,
                                                const int64_t* chainData,
                                                int64_t* spanToChainOffset, int64_t chainBegin,
                                                int64_t chainEnd) {
  int64_t i = chainBegin + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < chainEnd) {
    spanToChainOffset[chainRowSpan[i]] = chainData[i];
  }
}

// status[batch index * (lumpIndexEnd - lumpIndexStart) + lump - lumpIndexStart] = state of the
// factored lump, from the diagonal of its diagonal block (see NumericCtx::lumpStatus)
template <typename TT, typename B>
__global__ static void lump_status_kernel(const int64_t* lumpStart, const int64_t* chainColPtr,
                                          const int64_t* chainData, const TT* dataB,
                                          uint8_t* status, int64_t lumpIndexStart,
                                          int64_t lumpIndexEnd, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  const T* data = batch.get(dataB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t lump = lumpIndexStart + i;
  if (lump >= lumpIndexEnd) {
    return;
  }
  int64_t lumpSize = lumpStart[lump + 1] - lumpStart[lump];
  const T* diagBlockPtr = data + chainData[chainColPtr[lump]];
  status[batch.index() * (lumpIndexEnd - lumpIndexStart) + i] =
      factoredDiagStatus(diagBlockPtr, lumpSize, lumpSize);
}

template <typename TT, typename B>
__global__ void assemble_kernel(int64_t numBlockRows, int64_t numBlockCols, int64_t rectRowBegin,
                                int64_t srcRectWidth, int64_t dstStride,
                                const int64_t* pChainRowsTillEnd, const int64_t* pToSpan,
                                const int64_t* pSpanToChainOffset, const int64_t* pSpanOffsetInLump,
                                const TT* matRectPtrB, TT* dataB, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  const T* matRectPtr = batch.get(matRectPtrB);
  T* data = batch.get(dataB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numBlockRows * numBlockCols) {
    return;
  }
  int64_t r = i % numBlockRows;
  int64_t c = i / numBlockRows;
  if (c > r) {
    return;
  }

  int64_t rBegin = pChainRowsTillEnd[r - 1] - rectRowBegin;
  int64_t rSize = pChainRowsTillEnd[r] - rBegin - rectRowBegin;
  int64_t rParam = pToSpan[r];
  int64_t rOffset = pSpanToChainOffset[rParam];
  const T* matRowPtr = matRectPtr + rBegin * srcRectWidth;

  int64_t cStart = pChainRowsTillEnd[c - 1] - rectRowBegin;
  int64_t cSize = pChainRowsTillEnd[c] - cStart - rectRowBegin;
  int64_t offset = rOffset + pSpanOffsetInLump[pToSpan[c]];

  T* dst = data + offset;
  const T* src = matRowPtr + cStart;
  stridedMatSubDev(dst, dstStride, src, srcRectWidth, rSize, cSize);
}

template <typename T>
struct CudaNumericCtx : NumericCtx<T> {
  CudaNumericCtx(const CudaSymbolicCtx& sym, int64_t bufSize, int64_t numSpans) : sym(sym) {
    devTempBuffer.resizeToAtLeast(bufSize);
    devSpanToChainOffset.resizeToAtLeast(numSpans);
#ifdef BASPACHO_USE_ROCM
    const RocmDenseConfig& config = sym.rocmDense.config<T>();
    if (config.hostMemory && config.tuning.hostAssembleMaxSize > 0) {
      hostAssembleMaxSize = config.tuning.hostAssembleMaxSize;
      hostSpanToChainOffset.resize(numSpans);
    }
#endif
  }

  virtual ~CudaNumericCtx() override {}

  virtual void pseudoFactorSpans(T* data, int64_t spanBegin, int64_t spanEnd) override {
    auto timer = sym.pseudoFactorStat.instance<CudaSyncOps>();

    int wgs = 32;
    int numGroups = (spanEnd - spanBegin + wgs - 1) / wgs;
    factor_spans_kernel<T>
        <<<numGroups, wgs>>>(sym.devSpanToLump.ptr, sym.devSpanOffsetInLump.ptr,
                             sym.devLumpToSpan.ptr, sym.devSpanStart.ptr,

                             sym.devLumpStart.ptr, sym.devChainColPtr.ptr, sym.devChainData.ptr,
                             sym.devBoardColPtr.ptr, sym.devBoardChainColOrd.ptr,
                             sym.devChainRowsTillEnd.ptr, data, spanBegin, spanEnd, Plain{});
  }

  virtual void doElimination(const SymElimCtx& elimData, T* data, int64_t lumpsBegin,
                             int64_t lumpsEnd) override {
    const CudaSymElimCtx* pElim = dynamic_cast<const CudaSymElimCtx*>(&elimData);
    BASPACHO_CHECK_NOTNULL(pElim);
    const CudaSymElimCtx& elim = *pElim;

    auto timer = elim.elimStat.instance<CudaSyncOps>();

    int wgs = 32;
    int numGroups = (lumpsEnd - lumpsBegin + wgs - 1) / wgs;
    factor_lumps_kernel<T><<<numGroups, wgs>>>(
        sym.devLumpStart.ptr, sym.devChainColPtr.ptr, sym.devChainData.ptr, sym.devBoardColPtr.ptr,
        sym.devBoardChainColOrd.ptr, sym.devChainRowsTillEnd.ptr, data, lumpsBegin, lumpsEnd,
        setAside, Plain{});

#if 0
    // double inner loop
    sparse_elim_2loops_kernel<T><<<numGroups, wgs>>>(
        sym.devChainColPtr.ptr, sym.devLumpStart.ptr,
        sym.devChainRowSpan.ptr, sym.devSpanStart.ptr, sym.devChainData.ptr,
        sym.devSpanToLump.ptr, sym.devSpanOffsetInLump.ptr, data,
        lumpsBegin, lumpsEnd, Plain{});
#else
    int wgs2 = 32;
    int numGroups2 = (elim.numBlockPairs + wgs2 - 1) / wgs2;
    if (numGroups2 > 0) {  // a launch with empty grid leaves a (sticky) CUDA error
      sparse_elim_straight_kernel<T><<<numGroups2, wgs2>>>(
          sym.devChainColPtr.ptr, sym.devLumpStart.ptr, sym.devChainRowSpan.ptr,
          sym.devSpanStart.ptr, sym.devChainData.ptr, sym.devSpanToLump.ptr,
          sym.devSpanOffsetInLump.ptr, data, lumpsBegin, lumpsEnd,
          elim.makeBlockPairEnumStraight.ptr, elim.numBlockPairs, Plain{});
      cuCHECK(cudaPeekAtLastError());
    }
#endif
  }

  virtual void setAsideFailedLumps() override { setAside = true; }

  virtual void lumpStatus(const T* data, int64_t lumpsBegin, int64_t lumpsEnd,
                          uint8_t* status) override {
    int64_t numLumps = lumpsEnd - lumpsBegin;
    if (numLumps <= 0) {
      return;
    }
    devLumpStatus.resizeToAtLeast(numLumps);
    int wgs = 32;
    int numGroups = (numLumps + wgs - 1) / wgs;
    lump_status_kernel<T><<<numGroups, wgs>>>(sym.devLumpStart.ptr, sym.devChainColPtr.ptr,
                                              sym.devChainData.ptr, data, devLumpStatus.ptr,
                                              lumpsBegin, lumpsEnd, Plain{});
    cuCHECK(cudaPeekAtLastError());
    // (the copy waits for the kernels issued so far)
    cuCHECK(cudaMemcpy(status, devLumpStatus.ptr, numLumps, cudaMemcpyDeviceToHost));
  }

  virtual void potrf(int64_t n, T* data, int64_t offA) override;

  virtual void trsm(int64_t n, int64_t k, T* data, int64_t offA, int64_t offB) override;

  virtual void saveSyrkGemm(int64_t m, int64_t n, int64_t k, const T* data,
                            int64_t offset) override;

  virtual void prepareAssemble(int64_t targetLump) override {
    // the offsets are set on the device, by the first `assemble` into this lump (if any): copying
    // the array of all the spans from the host for every lump is quadratic in the problem size
    pendingTargetLump = targetLump;
#ifdef BASPACHO_USE_ROCM
    if (hostAssembleMaxSize > 0) {  // the same offsets for the assembles of the host
      const CoalescedBlockMatrixSkel& skel = sym.skel;
      for (int64_t i = skel.chainColPtr[targetLump], iEnd = skel.chainColPtr[targetLump + 1];
           i < iEnd; i++) {
        hostSpanToChainOffset[skel.chainRowSpan[i]] = skel.chainData[i];
      }
    }
#endif
  }

  void setSpanToChainOffset() {
    if (pendingTargetLump < 0) {
      return;
    }
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    int64_t chainBegin = skel.chainColPtr[pendingTargetLump];
    int64_t chainEnd = skel.chainColPtr[pendingTargetLump + 1];
    pendingTargetLump = -1;
    int wgs = 32;
    int numGroups = (chainEnd - chainBegin + wgs - 1) / wgs;
    if (numGroups > 0) {
      spanToChainOffset_kernel<<<numGroups, wgs>>>(sym.devChainRowSpan.ptr, sym.devChainData.ptr,
                                                   devSpanToChainOffset.ptr, chainBegin, chainEnd);
    }
  }

  virtual void assemble(T* data, int64_t rectRowBegin,
                        int64_t dstStride,  //
                        int64_t srcColDataOffset, int64_t srcRectWidth, int64_t numBlockRows,
                        int64_t numBlockCols) override {
    auto timer = sym.asmblStat.instance<CudaSyncOps>(sizeof(T), numBlockRows, numBlockCols);
#ifdef BASPACHO_USE_ROCM
    if (hostAssembleMaxSize > 0) {
      // a small product is subtracted by the host, in place (device memory of the host)
      const CoalescedBlockMatrixSkel& skel = sym.skel;
      const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + srcColDataOffset;
      int64_t numRows = chainRowsTillEnd[numBlockRows - 1] - rectRowBegin;
      if (numRows * srcRectWidth <= hostAssembleMaxSize) {
        cuCHECK(cudaStreamSynchronize(0));
        assembleBlockRows(0, numBlockRows, numBlockCols, rectRowBegin, srcRectWidth, dstStride,
                          chainRowsTillEnd, skel.chainRowSpan.data() + srcColDataOffset,
                          hostSpanToChainOffset.data(), skel.spanOffsetInLump.data(),
                          (const T*)devTempBuffer.ptr, data);
        return;
      }
    }
#endif
    setSpanToChainOffset();
    const int64_t* pChainRowsTillEnd = sym.devChainRowsTillEnd.ptr + srcColDataOffset;
    const int64_t* pToSpan = sym.devChainRowSpan.ptr + srcColDataOffset;
    const int64_t* pSpanToChainOffset = devSpanToChainOffset.ptr;
    const int64_t* pSpanOffsetInLump = sym.devSpanOffsetInLump.ptr;

    int wgs = 32;
    int numGroups = (numBlockRows * numBlockCols + wgs - 1) / wgs;
    assemble_kernel<T><<<numGroups, wgs>>>(
        numBlockRows, numBlockCols, rectRowBegin, srcRectWidth, dstStride, pChainRowsTillEnd,
        pToSpan, pSpanToChainOffset, pSpanOffsetInLump, devTempBuffer.ptr, data, Plain{});
  }

  DevMirror<T> devTempBuffer;
  DevMirror<int> devPotrfSingIndex;
  DevMirror<int64_t> devSpanToChainOffset;
  DevMirror<uint8_t> devLumpStatus;
  int64_t pendingTargetLump = -1;  // set by prepareAssemble
  bool setAside = false;           // see setAsideFailedLumps
#ifdef BASPACHO_USE_ROCM
  // with device memory which the host accesses: the products up to this size are assembled by
  // the host, with these offsets (see RocmDenseTuning::hostAssembleMaxSize)
  int64_t hostAssembleMaxSize = 0;
  std::vector<int64_t> hostSpanToChainOffset;
#endif

  const CudaSymbolicCtx& sym;
};

template <>
void CudaNumericCtx<double>::potrf(int64_t n, double* data, int64_t offA) {
  auto timer = sym.potrfStat.instance<CudaSyncOps>(sizeof(double), n);
  if (sym.potrfStat.enabled) {  // stats are opt-in
    sym.potrfBiggestN = max(sym.potrfBiggestN, n);
  }

#ifdef BASPACHO_USE_ROCM
  // (a block which is not positive definite is filled with NaN there)
  sym.rocmDense.potrf(n, data + offA, n);
#else
  int workspaceSize;
  cusolverCHECK(cusolverDnDpotrf_bufferSize(sym.cusolverDnH, CUBLAS_FILL_MODE_UPPER, n, data + offA,
                                            n, &workspaceSize));

  devTempBuffer.resizeToAtLeast(workspaceSize);
  devPotrfSingIndex.resizeToAtLeast(1);

  // not positive definite: cuSOLVER leaves NaN in the block (CudaFactor.NotPositiveDefinite)
  cusolverCHECK(cusolverDnDpotrf(sym.cusolverDnH, CUBLAS_FILL_MODE_UPPER, n, data + offA, n,
                                 devTempBuffer.ptr, workspaceSize, devPotrfSingIndex.ptr));
#endif
}

template <>
void CudaNumericCtx<float>::potrf(int64_t n, float* data, int64_t offA) {
  auto timer = sym.potrfStat.instance<CudaSyncOps>(sizeof(float), n);
  if (sym.potrfStat.enabled) {  // stats are opt-in
    sym.potrfBiggestN = max(sym.potrfBiggestN, n);
  }

#ifdef BASPACHO_USE_ROCM
  // (a block which is not positive definite is filled with NaN there)
  sym.rocmDense.potrf(n, data + offA, n);
#else
  int workspaceSize;
  cusolverCHECK(cusolverDnSpotrf_bufferSize(sym.cusolverDnH, CUBLAS_FILL_MODE_UPPER, n, data + offA,
                                            n, &workspaceSize));

  devTempBuffer.resizeToAtLeast(workspaceSize);
  devPotrfSingIndex.resizeToAtLeast(1);

  // not positive definite: cuSOLVER leaves NaN in the block (CudaFactor.NotPositiveDefinite)
  cusolverCHECK(cusolverDnSpotrf(sym.cusolverDnH, CUBLAS_FILL_MODE_UPPER, n, data + offA, n,
                                 devTempBuffer.ptr, workspaceSize, devPotrfSingIndex.ptr));
#endif
}

template <>
void CudaNumericCtx<double>::trsm(int64_t n, int64_t k, double* data, int64_t offA, int64_t offB) {
  auto timer = sym.trsmStat.instance<CudaSyncOps>(sizeof(double), n, k);

#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.trsm(n, k, data + offA, n, data + offB, n);
#else
  double alpha(1.0);
  cublasCHECK(cublasDtrsm(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_C,
                          CUBLAS_DIAG_NON_UNIT, n, k, &alpha, data + offA, n, data + offB, n));
#endif
}

template <>
void CudaNumericCtx<float>::trsm(int64_t n, int64_t k, float* data, int64_t offA, int64_t offB) {
  auto timer = sym.trsmStat.instance<CudaSyncOps>(sizeof(float), n, k);

#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.trsm(n, k, data + offA, n, data + offB, n);
#else
  float alpha(1.0);
  cublasCHECK(cublasStrsm(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_C,
                          CUBLAS_DIAG_NON_UNIT, n, k, &alpha, data + offA, n, data + offB, n));
#endif
}

template <>
void CudaNumericCtx<double>::saveSyrkGemm(int64_t m, int64_t n, int64_t k, const double* data,
                                          int64_t offset) {
  auto timer = sym.sygeStat.instance<CudaSyncOps>(sizeof(double), m, n, k);

  double alpha(1.0), beta(0.0);
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.gemm(m, n, k, alpha, data + offset, k, data + offset, k, beta, devTempBuffer.ptr,
                     m);
#else
  cublasCHECK(cublasDgemm(sym.cublasH, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha, data + offset, k,
                          data + offset, k, &beta, devTempBuffer.ptr, m));
#endif

  if (sym.sygeStat.enabled) {  // stats are opt-in
    sym.gemmCalls++;
  }
}

template <>
void CudaNumericCtx<float>::saveSyrkGemm(int64_t m, int64_t n, int64_t k, const float* data,
                                         int64_t offset) {
  auto timer = sym.sygeStat.instance<CudaSyncOps>(sizeof(float), m, n, k);

  float alpha(1.0), beta(0.0);
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.gemm(m, n, k, alpha, data + offset, k, data + offset, k, beta, devTempBuffer.ptr,
                     m);
#else
  cublasCHECK(cublasSgemm(sym.cublasH, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha, data + offset, k,
                          data + offset, k, &beta, devTempBuffer.ptr, m));
#endif

  if (sym.sygeStat.enabled) {  // stats are opt-in
    sym.gemmCalls++;
  }
}

template <typename T>
string printVec(const vector<T>& ints) {
  stringstream ss;
  ss << "[";
  bool first = true;
  for (auto c : ints) {
    ss << (first ? "" : ", ") << c;
    first = false;
  }
  ss << "]";
  return ss.str();
}

template <typename T>
struct CudaNumericCtx<vector<T*>> : NumericCtx<vector<T*>> {
  CudaNumericCtx(const CudaSymbolicCtx& sym, int64_t bufSize, int64_t numSpans, int batchSize)
      : devTempBufs(batchSize, nullptr), sym(sym) {
    devAllJoinedTempBufs.resizeToAtLeast(bufSize * batchSize);
    for (int i = 0; i < batchSize; i++) {
      devTempBufs[i] = devAllJoinedTempBufs.ptr + bufSize * i;
    }
    devTempBufsDev.load(devTempBufs);
    devSpanToChainOffset.resizeToAtLeast(numSpans);
  }

  virtual ~CudaNumericCtx() override {}

  virtual void pseudoFactorSpans(vector<T*>* data, int64_t spanBegin, int64_t spanEnd) override {
    BASPACHO_UNUSED(data, spanBegin, spanEnd);
    throw std::runtime_error("pseudo factor not implemented for batched ops");
  }

  virtual void doElimination(const SymElimCtx& elimData, vector<T*>* data, int64_t lumpsBegin,
                             int64_t lumpsEnd) override {
    const CudaSymElimCtx* pElim = dynamic_cast<const CudaSymElimCtx*>(&elimData);
    BASPACHO_CHECK_NOTNULL(pElim);
    const CudaSymElimCtx& elim = *pElim;

    auto timer = elim.elimStat.instance<CudaSyncOps>();
    devPtrsA.load(*data, 0);

    int batchWgs = 32;
    while (batchWgs > 1 && batchWgs / 2 >= (int)data->size()) {
      batchWgs /= 2;
    }
    int batchGroups = (data->size() + batchWgs - 1) / batchWgs;
    int wgs = 32 / batchWgs;
    int numGroups = (lumpsEnd - lumpsBegin + wgs - 1) / wgs;
    dim3 gridDim(numGroups, batchGroups);
    dim3 blockDim(wgs, batchWgs);

    factor_lumps_kernel<T*><<<gridDim, blockDim>>>(
        sym.devLumpStart.ptr, sym.devChainColPtr.ptr, sym.devChainData.ptr, sym.devBoardColPtr.ptr,
        sym.devBoardChainColOrd.ptr, sym.devChainRowsTillEnd.ptr, devPtrsA.ptr, lumpsBegin,
        lumpsEnd, setAside, Batched{.batchSize = (int)data->size(), .batchIndex = 0});

#if 0
    // double inner loop
    sparse_elim_2loops_kernel<T*><<<numGroups, wgs>>>(
        sym.devChainColPtr.ptr, sym.devLumpStart.ptr,
        sym.devChainRowSpan.ptr, sym.devSpanStart.ptr, sym.devChainData.ptr,
        sym.devSpanToLump.ptr, sym.devSpanOffsetInLump.ptr, devPtrsA.ptr,
        lumpsBegin, lumpsEnd,
        Batched{.batchSize = (int)data->size(), .batchIndex = 0});
#else
    int wgs2 = 32 / batchWgs;
    int numGroups2 = (elim.numBlockPairs + wgs2 - 1) / wgs2;
    dim3 gridDim2(numGroups2, batchGroups);
    dim3 blockDim2(wgs2, batchWgs);
    if (numGroups2 > 0) {  // a launch with empty grid leaves a (sticky) CUDA error
      sparse_elim_straight_kernel<T*><<<gridDim2, blockDim2>>>(
          sym.devChainColPtr.ptr, sym.devLumpStart.ptr, sym.devChainRowSpan.ptr,
          sym.devSpanStart.ptr, sym.devChainData.ptr, sym.devSpanToLump.ptr,
          sym.devSpanOffsetInLump.ptr, devPtrsA.ptr, lumpsBegin, lumpsEnd,
          elim.makeBlockPairEnumStraight.ptr, elim.numBlockPairs,
          Batched{.batchSize = (int)data->size(), .batchIndex = 0});
      cuCHECK(cudaPeekAtLastError());
    }
#endif
  }

  virtual void setAsideFailedLumps() override { setAside = true; }

  virtual void lumpStatus(const vector<T*>* data, int64_t lumpsBegin, int64_t lumpsEnd,
                          uint8_t* status) override {
    int64_t numLumps = lumpsEnd - lumpsBegin;
    if (numLumps <= 0) {
      return;
    }
    devPtrsA.load(*data, 0);
    devLumpStatus.resizeToAtLeast(numLumps * data->size());

    int batchWgs = 32;
    while (batchWgs > 1 && batchWgs / 2 >= (int)data->size()) {
      batchWgs /= 2;
    }
    int batchGroups = (data->size() + batchWgs - 1) / batchWgs;
    int wgs = 32 / batchWgs;
    int numGroups = (numLumps + wgs - 1) / wgs;
    dim3 gridDim(numGroups, batchGroups);
    dim3 blockDim(wgs, batchWgs);
    lump_status_kernel<T*>
        <<<gridDim, blockDim>>>(sym.devLumpStart.ptr, sym.devChainColPtr.ptr, sym.devChainData.ptr,
                                devPtrsA.ptr, devLumpStatus.ptr, lumpsBegin, lumpsEnd,
                                Batched{.batchSize = (int)data->size(), .batchIndex = 0});
    cuCHECK(cudaPeekAtLastError());
    // (the copy waits for the kernels issued so far)
    cuCHECK(cudaMemcpy(status, devLumpStatus.ptr, numLumps * data->size(), cudaMemcpyDeviceToHost));
  }

  virtual void potrf(int64_t n, vector<T*>* data, int64_t offA) override;

  virtual void trsm(int64_t n, int64_t k, vector<T*>* data, int64_t offA, int64_t offB) override;

  virtual void saveSyrkGemm(int64_t m, int64_t n, int64_t k, const vector<T*>* data,
                            int64_t offset) override;

  virtual void prepareAssemble(int64_t targetLump) override {
    // the offsets are set on the device, by the first `assemble` into this lump (if any): copying
    // the array of all the spans from the host for every lump is quadratic in the problem size
    pendingTargetLump = targetLump;
  }

  void setSpanToChainOffset() {
    if (pendingTargetLump < 0) {
      return;
    }
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    int64_t chainBegin = skel.chainColPtr[pendingTargetLump];
    int64_t chainEnd = skel.chainColPtr[pendingTargetLump + 1];
    pendingTargetLump = -1;
    int wgs = 32;
    int numGroups = (chainEnd - chainBegin + wgs - 1) / wgs;
    if (numGroups > 0) {
      spanToChainOffset_kernel<<<numGroups, wgs>>>(sym.devChainRowSpan.ptr, sym.devChainData.ptr,
                                                   devSpanToChainOffset.ptr, chainBegin, chainEnd);
    }
  }

  virtual void assemble(vector<T*>* data, int64_t rectRowBegin,
                        int64_t dstStride,  //
                        int64_t srcColDataOffset, int64_t srcRectWidth, int64_t numBlockRows,
                        int64_t numBlockCols) override {
    BASPACHO_CHECK_LE(data->size(), devTempBufs.size());
    auto timer = sym.asmblStat.instance<CudaSyncOps>(sizeof(T) + data->size() * 100, numBlockRows,
                                                     numBlockCols);
    devPtrsA.load(*data, 0);
    setSpanToChainOffset();
    const int64_t* pChainRowsTillEnd = sym.devChainRowsTillEnd.ptr + srcColDataOffset;
    const int64_t* pToSpan = sym.devChainRowSpan.ptr + srcColDataOffset;
    const int64_t* pSpanToChainOffset = devSpanToChainOffset.ptr;
    const int64_t* pSpanOffsetInLump = sym.devSpanOffsetInLump.ptr;

    int batchWgs = 32;
    while (batchWgs > 1 && batchWgs / 2 >= (int)data->size()) {
      batchWgs /= 2;
    }
    int batchGroups = (data->size() + batchWgs - 1) / batchWgs;
    int wgs = 32 / batchWgs;
    int numGroups = (numBlockRows * numBlockCols + wgs - 1) / wgs;
    dim3 gridDim(numGroups, batchGroups);
    dim3 blockDim(wgs, batchWgs);
    assemble_kernel<T*><<<gridDim, blockDim>>>(
        numBlockRows, numBlockCols, rectRowBegin, srcRectWidth, dstStride, pChainRowsTillEnd,
        pToSpan, pSpanToChainOffset, pSpanOffsetInLump, devTempBufsDev.ptr, devPtrsA.ptr,
        Batched{.batchSize = (int)data->size(), .batchIndex = 0});
  }

  DevMirror<T> devAllJoinedTempBufs;
  vector<T*> devTempBufs;
  DevPtrMirror<T> devTempBufsDev;
  DevMirror<int> devPotrfSingIndex;
  DevPtrMirror<T> devPtrsA, devPtrsB;
  DevMirror<int64_t> devSpanToChainOffset;
  DevMirror<uint8_t> devLumpStatus;
  int64_t pendingTargetLump = -1;  // set by prepareAssemble
  bool setAside = false;           // see setAsideFailedLumps

  const CudaSymbolicCtx& sym;
};

template <>
void CudaNumericCtx<vector<double*>>::potrf(int64_t n, vector<double*>* data, int64_t offA) {
  auto timer = sym.potrfStat.instance<CudaSyncOps>(sizeof(double) + data->size() * 100, n);
  devPtrsA.load(*data, offA);
  devPotrfSingIndex.resizeToAtLeast(data->size());

  cusolverCHECK(cusolverDnDpotrfBatched(sym.cusolverDnH, CUBLAS_FILL_MODE_UPPER, n, devPtrsA.ptr, n,
                                        devPotrfSingIndex.ptr, data->size()));
#ifdef BASPACHO_USE_ROCM
  int wgs = 32;
  int numGroups = (n + wgs - 1) / wgs;
  dim3 gridDim(numGroups, data->size());
  dim3 blockDim(wgs, 1);
  markFailedPotrf_kernel<double*>
      <<<gridDim, blockDim>>>(devPotrfSingIndex.ptr, devPtrsA.ptr, n,
                              Batched{.batchSize = (int)data->size(), .batchIndex = 0});
#endif
}

template <>
void CudaNumericCtx<vector<float*>>::potrf(int64_t n, vector<float*>* data, int64_t offA) {
  auto timer = sym.potrfStat.instance<CudaSyncOps>(sizeof(float) + data->size() * 100, n);
  devPtrsA.load(*data, offA);
  devPotrfSingIndex.resizeToAtLeast(data->size());

  cusolverCHECK(cusolverDnSpotrfBatched(sym.cusolverDnH, CUBLAS_FILL_MODE_UPPER, n, devPtrsA.ptr, n,
                                        devPotrfSingIndex.ptr, data->size()));
#ifdef BASPACHO_USE_ROCM
  int wgs = 32;
  int numGroups = (n + wgs - 1) / wgs;
  dim3 gridDim(numGroups, data->size());
  dim3 blockDim(wgs, 1);
  markFailedPotrf_kernel<float*>
      <<<gridDim, blockDim>>>(devPotrfSingIndex.ptr, devPtrsA.ptr, n,
                              Batched{.batchSize = (int)data->size(), .batchIndex = 0});
#endif
}

template <>
void CudaNumericCtx<vector<double*>>::trsm(int64_t n, int64_t k, vector<double*>* data,
                                           int64_t offA, int64_t offB) {
  auto timer = sym.trsmStat.instance<CudaSyncOps>(sizeof(double) + data->size() * 100, n, k);
  devPtrsA.load(*data, offA);
  devPtrsB.load(*data, offB);

  double alpha(1.0);
  cublasCHECK(cublasDtrsmBatched(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_C,
                                 CUBLAS_DIAG_NON_UNIT, n, k, &alpha, devPtrsA.ptr, n, devPtrsB.ptr,
                                 n, data->size()));
}

template <>
void CudaNumericCtx<vector<float*>>::trsm(int64_t n, int64_t k, vector<float*>* data, int64_t offA,
                                          int64_t offB) {
  auto timer = sym.trsmStat.instance<CudaSyncOps>(sizeof(float) + data->size() * 100, n, k);
  devPtrsA.load(*data, offA);
  devPtrsB.load(*data, offB);

  float alpha(1.0);
  cublasCHECK(cublasStrsmBatched(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_C,
                                 CUBLAS_DIAG_NON_UNIT, n, k, &alpha, devPtrsA.ptr, n, devPtrsB.ptr,
                                 n, data->size()));
}

template <>
void CudaNumericCtx<vector<double*>>::saveSyrkGemm(int64_t m, int64_t n, int64_t k,
                                                   const vector<double*>* data, int64_t offset) {
  BASPACHO_CHECK_LE(data->size(), devTempBufs.size());
  auto timer = sym.sygeStat.instance<CudaSyncOps>(sizeof(double) + data->size() * 100, m, n, k);
  devPtrsA.load(*data, offset);
  double alpha(1.0), beta(0.0);
  cublasCHECK(cublasDgemmBatched(sym.cublasH, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha,
                                 devPtrsA.ptr, k, devPtrsA.ptr, k, &beta, devTempBufsDev.ptr, m,
                                 data->size()));
  if (sym.sygeStat.enabled) {  // stats are opt-in
    sym.gemmCalls++;
  }
}

template <>
void CudaNumericCtx<vector<float*>>::saveSyrkGemm(int64_t m, int64_t n, int64_t k,
                                                  const vector<float*>* data, int64_t offset) {
  BASPACHO_CHECK_LE(data->size(), devTempBufs.size());
  auto timer = sym.sygeStat.instance<CudaSyncOps>(sizeof(float) + data->size() * 100, m, n, k);
  devPtrsA.load(*data, offset);
  float alpha(1.0), beta(0.0);
  cublasCHECK(cublasSgemmBatched(sym.cublasH, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha,
                                 devPtrsA.ptr, k, devPtrsA.ptr, k, &beta, devTempBufsDev.ptr, m,
                                 data->size()));
  if (sym.sygeStat.enabled) {  // stats are opt-in
    sym.gemmCalls++;
  }
}

// SolveCtx helpers
template <typename T>
__host__ __device__ static inline void stridedTransAdd(T* dst, int64_t dstStride, const T* src,
                                                       int64_t srcStride, int64_t rSize,
                                                       int64_t cSize) {
  for (uint j = 0; j < rSize; j++) {
    T* pDst = dst + j;
    for (uint i = 0; i < cSize; i++) {
      *pDst += src[i];
      pDst += dstStride;
    }
    src += srcStride;
  }
}

template <typename T>
__host__ __device__ static inline void stridedTransSet(T* dst, int64_t dstStride, const T* src,
                                                       int64_t srcStride, int64_t rSize,
                                                       int64_t cSize) {
  for (uint j = 0; j < rSize; j++) {
    T* pDst = dst + j;
    for (uint i = 0; i < cSize; i++) {
      *pDst = src[i];
      pDst += dstStride;
    }
    src += srcStride;
  }
}

template <typename TT, typename B>
__global__ void assembleVec_kernel(const int64_t* chainRowsTillEnd, const int64_t* toSpan,
                                   const int64_t* spanStarts, const TT* AB, int64_t numColItems,
                                   TT* CB, int64_t ldc, int64_t nRHS, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(CB)[0])>>;
  T* C = batch.get(CB);
  const T* A = batch.get(AB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numColItems) {
    return;
  }
  int64_t rowOffset = chainRowsTillEnd[i - 1] - chainRowsTillEnd[-1];
  int64_t span = toSpan[i];
  int64_t spanStart = spanStarts[span];
  int64_t spanSize = spanStarts[span + 1] - spanStart;

  stridedTransAdd(C + spanStart, ldc, A + rowOffset * nRHS, nRHS, spanSize, nRHS);
}

template <typename TT, typename B>
__global__ void assembleVecT_kernel(const int64_t* chainRowsTillEnd, const int64_t* toSpan,
                                    const int64_t* spanStarts, const TT* CB, int64_t ldc,
                                    int64_t nRHS, TT* AB, int64_t numColItems, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(AB)[0])>>;
  const T* C = batch.get(CB);
  T* A = batch.get(AB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numColItems) {
    return;
  }
  int64_t rowOffset = chainRowsTillEnd[i - 1] - chainRowsTillEnd[-1];
  int64_t span = toSpan[i];
  int64_t spanStart = spanStarts[span];
  int64_t spanSize = spanStarts[span + 1] - spanStart;

  stridedTransSet(A + rowOffset * nRHS, nRHS, C + spanStart, ldc, nRHS, spanSize);
}

// kernels for sparse-elim solve
template <typename TT, typename B>
__global__ void sparseElim_diagSolveL(const int64_t* lumpStarts, const int64_t* chainColPtr,
                                      const int64_t* chainData, const TT* dataB, TT* vB,
                                      int64_t ldc, int64_t nRHS, int64_t lumpIndexStart,
                                      int64_t lumpIndexEnd, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  const T* data = batch.get(dataB);
  T* v = batch.get(vB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t lump = lumpIndexStart + i;
  if (lump >= lumpIndexEnd) {
    return;
  }

  int64_t lumpStart = lumpStarts[lump];
  int64_t lumpSize = lumpStarts[lump + 1] - lumpStart;
  int64_t colStart = chainColPtr[lump];
  int64_t diagDataPtr = chainData[colStart];

  if (data[diagDataPtr] == T(0)) {  // lump set aside, see NumericCtxBase::setAsideFailedLumps
    for (int i = 0; i < nRHS; i++) {
      for (int64_t k = 0; k < lumpSize; k++) {
        v[lumpStart + ldc * i + k] = T(0);
      }
    }
    return;
  }

  for (int i = 0; i < nRHS; i++) {
    solveUpperT(data + diagDataPtr, lumpSize, lumpSize, v + lumpStart + ldc * i);
  }
}

template <typename TT, typename B>
__global__ void sparseElim_subDiagMult(const int64_t* lumpStarts, const int64_t* spanStarts,
                                       const int64_t* chainColPtr, const int64_t* chainRowSpan,
                                       const int64_t* chainData, const TT* dataB, TT* vB,
                                       int64_t ldc, int64_t nRHS, int64_t lumpIndexStart,
                                       int64_t lumpIndexEnd, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  const T* data = batch.get(dataB);
  T* v = batch.get(vB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t lump = lumpIndexStart + i;
  if (lump >= lumpIndexEnd) {
    return;
  }

  int64_t lumpStart = lumpStarts[lump];
  int64_t lumpSize = lumpStarts[lump + 1] - lumpStart;
  int64_t colStart = chainColPtr[lump];
  int64_t colEnd = chainColPtr[lump + 1];
  OuterStridedCMajMatM<T> matC(v + lumpStart, lumpSize, nRHS, OuterStride(ldc));

  for (int64_t colPtr = colStart + 1; colPtr < colEnd; colPtr++) {
    int64_t rowSpan = chainRowSpan[colPtr];
    int64_t rowSpanStart = spanStarts[rowSpan];
    int64_t rowSpanSize = spanStarts[rowSpan + 1] - rowSpanStart;
    int64_t blockPtr = chainData[colPtr];
    Eigen::Map<const MatRMaj<T>> block(data + blockPtr, rowSpanSize, lumpSize);
    OuterStridedCMajMatM<T> matQ(v + rowSpanStart, rowSpanSize, nRHS, OuterStride(ldc));
    // matQ -= block * matC;
    locked_sub_AxB(matQ, block, matC);
  }
}

// kernels for sparse-elim solve
template <typename TT, typename B>
__global__ void sparseElim_diagSolveLt(const int64_t* lumpStarts, const int64_t* chainColPtr,
                                       const int64_t* chainData, const TT* dataB, TT* vB,
                                       int64_t ldc, int64_t nRHS, int64_t lumpIndexStart,
                                       int64_t lumpIndexEnd, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  const T* data = batch.get(dataB);
  T* v = batch.get(vB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t lump = lumpIndexStart + i;
  if (lump >= lumpIndexEnd) {
    return;
  }

  int64_t lumpStart = lumpStarts[lump];
  int64_t lumpSize = lumpStarts[lump + 1] - lumpStart;
  int64_t colStart = chainColPtr[lump];
  int64_t diagDataPtr = chainData[colStart];

  if (data[diagDataPtr] == T(0)) {  // lump set aside, see NumericCtxBase::setAsideFailedLumps
    for (int i = 0; i < nRHS; i++) {
      for (int64_t k = 0; k < lumpSize; k++) {
        v[lumpStart + ldc * i + k] = T(0);
      }
    }
    return;
  }

  for (int i = 0; i < nRHS; i++) {
    solveUpper(data + diagDataPtr, lumpSize, lumpSize, v + lumpStart + ldc * i);
  }
}

template <typename TT, typename B>
__global__ void sparseElim_subDiagMultT(const int64_t* lumpStarts, const int64_t* spanStarts,
                                        const int64_t* chainColPtr, const int64_t* chainRowSpan,
                                        const int64_t* chainData, const TT* dataB, TT* vB,
                                        int64_t ldc, int64_t nRHS, int64_t lumpIndexStart,
                                        int64_t lumpIndexEnd, B batch) {
  if (!batch.verify()) {
    return;
  }
  using T = remove_cv_t<remove_reference_t<decltype(batch.get(dataB)[0])>>;
  const T* data = batch.get(dataB);
  T* v = batch.get(vB);

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t lump = lumpIndexStart + i;
  if (lump >= lumpIndexEnd) {
    return;
  }

  int64_t lumpStart = lumpStarts[lump];
  int64_t lumpSize = lumpStarts[lump + 1] - lumpStart;
  int64_t colStart = chainColPtr[lump];
  int64_t colEnd = chainColPtr[lump + 1];
  OuterStridedCMajMatM<T> matC(v + lumpStart, lumpSize, nRHS, OuterStride(ldc));

  for (int64_t colPtr = colStart + 1; colPtr < colEnd; colPtr++) {
    int64_t rowSpan = chainRowSpan[colPtr];
    int64_t rowSpanStart = spanStarts[rowSpan];
    int64_t rowSpanSize = spanStarts[rowSpan + 1] - rowSpanStart;
    int64_t blockPtr = chainData[colPtr];
    Eigen::Map<const MatRMaj<T>> block(data + blockPtr, rowSpanSize, lumpSize);
    OuterStridedCMajMatM<T> matQ(v + rowSpanStart, rowSpanSize, nRHS, OuterStride(ldc));
    // matC -= block * matQ;
    locked_sub_ATxB(matC, block, matQ);
  }
}

template <typename T>
struct CudaSolveCtx : SolveCtx<T> {
  CudaSolveCtx(const CudaSymbolicCtx& sym, int64_t nRHS) : sym(sym), nRHS(nRHS) {
    devSolveBuf.resizeToAtLeast(sym.skel.order() * nRHS);
#ifdef BASPACHO_USE_ROCM
    const RocmDenseConfig& config = sym.rocmDense.config<T>();
    if (config.hostMemory) {
      hostAssembleMaxSize = config.tuning.hostAssembleMaxSize;
    }
#endif
  }
  virtual ~CudaSolveCtx() override {}

  virtual void sparseElimSolveL(const SymElimCtx& /*elimData*/, const T* data, int64_t lumpsBegin,
                                int64_t lumpsEnd, T* C, int64_t ldc) override {
    auto timer = sym.solveSparseLStat.instance<CudaSyncOps>();

    int wgs = 32;
    int numGroups = (lumpsEnd - lumpsBegin + wgs - 1) / wgs;
    sparseElim_diagSolveL<T><<<numGroups, wgs>>>(sym.devLumpStart.ptr, sym.devChainColPtr.ptr,
                                                 sym.devChainData.ptr, data, C, ldc, nRHS,
                                                 lumpsBegin, lumpsEnd, Plain{});

    // TODO: consider "straightening" inner loop
    sparseElim_subDiagMult<T><<<numGroups, wgs>>>(
        sym.devLumpStart.ptr, sym.devSpanStart.ptr, sym.devChainColPtr.ptr, sym.devChainRowSpan.ptr,
        sym.devChainData.ptr, data, C, ldc, nRHS, lumpsBegin, lumpsEnd, Plain{});
  }

  virtual void sparseElimSolveLt(const SymElimCtx& /*elimData*/, const T* data, int64_t lumpsBegin,
                                 int64_t lumpsEnd, T* C, int64_t ldc) override {
    auto timer = sym.solveSparseLtStat.instance<CudaSyncOps>();

    int wgs = 32;
    int numGroups = (lumpsEnd - lumpsBegin + wgs - 1) / wgs;

    // TODO: consider "straightening" inner loop
    sparseElim_subDiagMultT<T><<<numGroups, wgs>>>(
        sym.devLumpStart.ptr, sym.devSpanStart.ptr, sym.devChainColPtr.ptr, sym.devChainRowSpan.ptr,
        sym.devChainData.ptr, data, C, ldc, nRHS, lumpsBegin, lumpsEnd, Plain{});

    sparseElim_diagSolveLt<T><<<numGroups, wgs>>>(sym.devLumpStart.ptr, sym.devChainColPtr.ptr,
                                                  sym.devChainData.ptr, data, C, ldc, nRHS,
                                                  lumpsBegin, lumpsEnd, Plain{});
  }

  virtual void symm(const T* data, int64_t offset, int64_t n, const T* C, int64_t offC, int64_t ldc,
                    T* D, int64_t ldd, T alpha) override;

  virtual void solveL(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                      int64_t ldc) override;

  virtual void gemv(const T* data, int64_t offM, int64_t nRows, int64_t nCols, const T* A,
                    int64_t offA, int64_t lda, T alpha) override;

  virtual void assembleVec(int64_t chainColPtr, int64_t numColItems, T* C, int64_t ldc) override {
    auto timer = sym.solveAssVStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
    if (hostAssembles(chainColPtr, numColItems)) {  // by the host, in place
      const CoalescedBlockMatrixSkel& skel = sym.skel;
      const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + chainColPtr;
      const int64_t* toSpan = skel.chainRowSpan.data() + chainColPtr;
      const T* A = devSolveBuf.ptr;
      cuCHECK(cudaStreamSynchronize(0));
      for (int64_t i = 0; i < numColItems; i++) {
        int64_t rowOffset = chainRowsTillEnd[i - 1] - chainRowsTillEnd[-1];
        int64_t spanStart = skel.spanStart[toSpan[i]];
        int64_t spanSize = skel.spanStart[toSpan[i] + 1] - spanStart;
        stridedTransAdd(C + spanStart, ldc, A + rowOffset * nRHS, nRHS, spanSize, nRHS);
      }
      return;
    }
#endif
    int wgs = 32;
    int numGroups = (numColItems + wgs - 1) / wgs;
    assembleVec_kernel<T><<<numGroups, wgs>>>(
        sym.devChainRowsTillEnd.ptr + chainColPtr, sym.devChainRowSpan.ptr + chainColPtr,
        sym.devSpanStart.ptr, devSolveBuf.ptr, numColItems, C, ldc, nRHS, Plain{});
  }

  virtual void solveLt(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                       int64_t ldc) override;

  virtual void gemvT(const T* data, int64_t offM, int64_t nRows, int64_t nCols, T* A, int64_t offA,
                     int64_t lda, T alpha) override;

  virtual void assembleVecT(const T* C, int64_t ldc, int64_t chainColPtr,
                            int64_t numColItems) override {
    auto timer = sym.solveAssVTStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
    if (hostAssembles(chainColPtr, numColItems)) {  // by the host, in place
      const CoalescedBlockMatrixSkel& skel = sym.skel;
      const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + chainColPtr;
      const int64_t* toSpan = skel.chainRowSpan.data() + chainColPtr;
      T* A = devSolveBuf.ptr;
      cuCHECK(cudaStreamSynchronize(0));
      for (int64_t i = 0; i < numColItems; i++) {
        int64_t rowOffset = chainRowsTillEnd[i - 1] - chainRowsTillEnd[-1];
        int64_t spanStart = skel.spanStart[toSpan[i]];
        int64_t spanSize = skel.spanStart[toSpan[i] + 1] - spanStart;
        stridedTransSet(A + rowOffset * nRHS, nRHS, C + spanStart, ldc, nRHS, spanSize);
      }
      return;
    }
#endif
    int wgs = 32;
    int numGroups = (numColItems + wgs - 1) / wgs;
    assembleVecT_kernel<T><<<numGroups, wgs>>>(
        sym.devChainRowsTillEnd.ptr + chainColPtr, sym.devChainRowSpan.ptr + chainColPtr,
        sym.devSpanStart.ptr, C, ldc, nRHS, devSolveBuf.ptr, numColItems, Plain{});
  }

#ifdef BASPACHO_USE_ROCM
  // with device memory which the host accesses: true if the rows of these chains (times the
  // right-hand sides) are few enough to be copied by the host
  bool hostAssembles(int64_t chainColPtr, int64_t numColItems) const {
    if (hostAssembleMaxSize <= 0 || numColItems <= 0) {
      return false;
    }
    const int64_t* chainRowsTillEnd = sym.skel.chainRowsTillEnd.data() + chainColPtr;
    return (chainRowsTillEnd[numColItems - 1] - chainRowsTillEnd[-1]) * nRHS <= hostAssembleMaxSize;
  }

  int64_t hostAssembleMaxSize = 0;
#endif

  const CudaSymbolicCtx& sym;
  int64_t nRHS;
  DevMirror<T> devSolveBuf;
};

template <>
void CudaSolveCtx<double>::symm(const double* data, int64_t offM, int64_t n, const double* C,
                                int64_t offC, int64_t ldc, double* D, int64_t ldd, double alpha) {
  auto timer = sym.symmStat.instance<CudaSyncOps>();
  double beta(1.0);
  cublasCHECK(cublasDsymm(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, n, nRHS, &alpha,
                          data + offM, n, C + offC, ldc, &beta, D + offC, ldd));
}

template <>
void CudaSolveCtx<float>::symm(const float* data, int64_t offM, int64_t n, const float* C,
                               int64_t offC, int64_t ldc, float* D, int64_t ldd, float alpha) {
  auto timer = sym.symmStat.instance<CudaSyncOps>();
  float beta(1.0);
  cublasCHECK(cublasSsymm(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, n, nRHS, &alpha,
                          data + offM, n, C + offC, ldc, &beta, D + offC, ldd));
}

template <>
void CudaSolveCtx<double>::solveL(const double* data, int64_t offM, int64_t n, double* C,
                                  int64_t offC, int64_t ldc) {
  auto timer = sym.solveLStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.trsm(n, nRHS, data + offM, n, C + offC, ldc);
#else
  double alpha(1.0);
  cublasCHECK(cublasDtrsm(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_C,
                          CUBLAS_DIAG_NON_UNIT, n, nRHS, &alpha, data + offM, n, C + offC, ldc));
#endif
}

template <>
void CudaSolveCtx<float>::solveL(const float* data, int64_t offM, int64_t n, float* C, int64_t offC,
                                 int64_t ldc) {
  auto timer = sym.solveLStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.trsm(n, nRHS, data + offM, n, C + offC, ldc);
#else
  float alpha(1.0);
  cublasCHECK(cublasStrsm(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_C,
                          CUBLAS_DIAG_NON_UNIT, n, nRHS, &alpha, data + offM, n, C + offC, ldc));
#endif
}

template <>
void CudaSolveCtx<double>::gemv(const double* data, int64_t offM, int64_t nRows, int64_t nCols,
                                const double* A, int64_t offA, int64_t lda, double alpha) {
  auto timer = sym.solveGemvStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.gemm(nRHS, nRows, nCols, alpha, A + offA, lda, data + offM, nCols, double(0.0),
                     devSolveBuf.ptr, nRHS);
#else
  double beta(0.0);
  cublasCHECK(cublasDgemm(sym.cublasH, CUBLAS_OP_C, CUBLAS_OP_N, nRHS, nRows, nCols, &alpha,
                          A + offA, lda, data + offM, nCols, &beta, devSolveBuf.ptr, nRHS));
#endif
}

template <>
void CudaSolveCtx<float>::gemv(const float* data, int64_t offM, int64_t nRows, int64_t nCols,
                               const float* A, int64_t offA, int64_t lda, float alpha) {
  auto timer = sym.solveGemvStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.gemm(nRHS, nRows, nCols, alpha, A + offA, lda, data + offM, nCols, float(0.0),
                     devSolveBuf.ptr, nRHS);
#else
  float beta(0.0);
  cublasCHECK(cublasSgemm(sym.cublasH, CUBLAS_OP_C, CUBLAS_OP_N, nRHS, nRows, nCols, &alpha,
                          A + offA, lda, data + offM, nCols, &beta, devSolveBuf.ptr, nRHS));
#endif
}

template <>
void CudaSolveCtx<double>::solveLt(const double* data, int64_t offM, int64_t n, double* C,
                                   int64_t offC, int64_t ldc) {
  auto timer = sym.solveLtStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.trsmN(n, nRHS, data + offM, n, C + offC, ldc);
#else
  double alpha(1.0);
  cublasCHECK(cublasDtrsm(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                          CUBLAS_DIAG_NON_UNIT, n, nRHS, &alpha, data + offM, n, C + offC, ldc));
#endif
}

template <>
void CudaSolveCtx<float>::solveLt(const float* data, int64_t offM, int64_t n, float* C,
                                  int64_t offC, int64_t ldc) {
  auto timer = sym.solveLtStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.trsmN(n, nRHS, data + offM, n, C + offC, ldc);
#else
  float alpha(1.0);
  cublasCHECK(cublasStrsm(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                          CUBLAS_DIAG_NON_UNIT, n, nRHS, &alpha, data + offM, n, C + offC, ldc));
#endif
}

template <>
void CudaSolveCtx<double>::gemvT(const double* data, int64_t offM, int64_t nRows, int64_t nCols,
                                 double* A, int64_t offA, int64_t lda, double alpha) {
  auto timer = sym.solveGemvTStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.gemmNT(nCols, nRHS, nRows, alpha, data + offM, nCols,
                       (const double*)devSolveBuf.ptr, nRHS, double(1.0), A + offA, lda);
#else
  double beta(1.0);
  cublasCHECK(cublasDgemm(sym.cublasH, CUBLAS_OP_N, CUBLAS_OP_C, nCols, nRHS, nRows, &alpha,
                          data + offM, nCols, devSolveBuf.ptr, nRHS, &beta, A + offA, lda));
#endif
}

template <>
void CudaSolveCtx<float>::gemvT(const float* data, int64_t offM, int64_t nRows, int64_t nCols,
                                float* A, int64_t offA, int64_t lda, float alpha) {
  auto timer = sym.solveGemvTStat.instance<CudaSyncOps>();
#ifdef BASPACHO_USE_ROCM
  sym.rocmDense.gemmNT(nCols, nRHS, nRows, alpha, data + offM, nCols, (const float*)devSolveBuf.ptr,
                       nRHS, float(1.0), A + offA, lda);
#else
  float beta(1.0);
  cublasCHECK(cublasSgemm(sym.cublasH, CUBLAS_OP_N, CUBLAS_OP_C, nCols, nRHS, nRows, &alpha,
                          data + offM, nCols, devSolveBuf.ptr, nRHS, &beta, A + offA, lda));
#endif
}

// solve context, batched version
template <typename T>
struct CudaSolveCtx<vector<T*>> : SolveCtx<vector<T*>> {
  CudaSolveCtx(const CudaSymbolicCtx& sym, int64_t nRHS, int batchSize)
      : sym(sym), nRHS(nRHS), devSolveBufs(batchSize, nullptr) {
    int64_t solveBufSize = sym.skel.order() * nRHS;
    devAllJoinedSolveBufs.resizeToAtLeast(batchSize * solveBufSize);
    for (int i = 0; i < batchSize; i++) {
      devSolveBufs[i] = devAllJoinedSolveBufs.ptr + i * solveBufSize;
    }
    devSolveBufsDev.load(devSolveBufs);
  }
  virtual ~CudaSolveCtx() override {}

  virtual void sparseElimSolveL(const SymElimCtx& /*elimData*/, const vector<T*>* data,
                                int64_t lumpsBegin, int64_t lumpsEnd, vector<T*>* C,
                                int64_t ldc) override {
    auto timer = sym.solveSparseLStat.instance<CudaSyncOps>();

    devPtrsX.load(*data, 0);
    devPtrsY.load(*C, 0);

    int batchWgs = 32;
    while (batchWgs > 1 && batchWgs / 2 >= (int)C->size()) {
      batchWgs /= 2;
    }
    int batchGroups = (C->size() + batchWgs - 1) / batchWgs;
    int wgs = 32 / batchWgs;
    int numGroups = (lumpsEnd - lumpsBegin + wgs - 1) / wgs;
    dim3 gridDim(numGroups, batchGroups);
    dim3 blockDim(wgs, batchWgs);

    sparseElim_diagSolveL<T*>
        <<<gridDim, blockDim>>>(sym.devLumpStart.ptr, sym.devChainColPtr.ptr, sym.devChainData.ptr,
                                devPtrsX.ptr, devPtrsY.ptr, ldc, nRHS, lumpsBegin, lumpsEnd,
                                Batched{.batchSize = (int)C->size(), .batchIndex = 0});

    // TODO: consider "straightening" inner loop
    sparseElim_subDiagMult<T*><<<gridDim, blockDim>>>(
        sym.devLumpStart.ptr, sym.devSpanStart.ptr, sym.devChainColPtr.ptr, sym.devChainRowSpan.ptr,
        sym.devChainData.ptr, devPtrsX.ptr, devPtrsY.ptr, ldc, nRHS, lumpsBegin, lumpsEnd,
        Batched{.batchSize = (int)C->size(), .batchIndex = 0});
  }

  virtual void sparseElimSolveLt(const SymElimCtx& /*elimData*/, const vector<T*>* data,
                                 int64_t lumpsBegin, int64_t lumpsEnd, vector<T*>* C,
                                 int64_t ldc) override {
    auto timer = sym.solveSparseLtStat.instance<CudaSyncOps>();

    devPtrsX.load(*data, 0);
    devPtrsY.load(*C, 0);

    int batchWgs = 32;
    while (batchWgs > 1 && batchWgs / 2 >= (int)C->size()) {
      batchWgs /= 2;
    }
    int batchGroups = (C->size() + batchWgs - 1) / batchWgs;
    int wgs = 32 / batchWgs;
    int numGroups = (lumpsEnd - lumpsBegin + wgs - 1) / wgs;
    dim3 gridDim(numGroups, batchGroups);
    dim3 blockDim(wgs, batchWgs);

    // TODO: consider "straightening" inner loop
    sparseElim_subDiagMultT<T*><<<gridDim, blockDim>>>(
        sym.devLumpStart.ptr, sym.devSpanStart.ptr, sym.devChainColPtr.ptr, sym.devChainRowSpan.ptr,
        sym.devChainData.ptr, devPtrsX.ptr, devPtrsY.ptr, ldc, nRHS, lumpsBegin, lumpsEnd,
        Batched{.batchSize = (int)C->size(), .batchIndex = 0});

    sparseElim_diagSolveLt<T*>
        <<<gridDim, blockDim>>>(sym.devLumpStart.ptr, sym.devChainColPtr.ptr, sym.devChainData.ptr,
                                devPtrsX.ptr, devPtrsY.ptr, ldc, nRHS, lumpsBegin, lumpsEnd,
                                Batched{.batchSize = (int)C->size(), .batchIndex = 0});
  }

  virtual void symm(const vector<T*>* data, int64_t offset, int64_t n, const vector<T*>* C,
                    int64_t offC, int64_t ldc, vector<T*>* D, int64_t ldd, T alpha) override;

  virtual void solveL(const vector<T*>* data, int64_t offM, int64_t n, vector<T*>* C, int64_t offC,
                      int64_t ldc) override;

  virtual void gemv(const vector<T*>* data, int64_t offM, int64_t nRows, int64_t nCols,
                    const vector<T*>* A, int64_t offA, int64_t lda, T alpha) override;

  virtual void assembleVec(int64_t chainColPtr, int64_t numColItems, vector<T*>* C,
                           int64_t ldc) override {
    auto timer = sym.solveAssVStat.instance<CudaSyncOps>();
    devPtrsX.load(*C, 0);
    int batchWgs = 32;
    while (batchWgs > 1 && batchWgs / 2 >= (int)C->size()) {
      batchWgs /= 2;
    }
    int batchGroups = (C->size() + batchWgs - 1) / batchWgs;
    int wgs = 32 / batchWgs;
    int numGroups = (numColItems + wgs - 1) / wgs;
    dim3 gridDim(numGroups, batchGroups);
    dim3 blockDim(wgs, batchWgs);
    assembleVec_kernel<T*><<<gridDim, blockDim>>>(
        sym.devChainRowsTillEnd.ptr + chainColPtr, sym.devChainRowSpan.ptr + chainColPtr,
        sym.devSpanStart.ptr, devSolveBufsDev.ptr, numColItems, devPtrsX.ptr, ldc, nRHS,
        Batched{.batchSize = (int)C->size(), .batchIndex = 0});
  }

  virtual void solveLt(const vector<T*>* data, int64_t offM, int64_t n, vector<T*>* C, int64_t offC,
                       int64_t ldc) override;

  virtual void gemvT(const vector<T*>* data, int64_t offM, int64_t nRows, int64_t nCols,
                     vector<T*>* A, int64_t offA, int64_t lda, T alpha) override;

  virtual void assembleVecT(const vector<T*>* C, int64_t ldc, int64_t chainColPtr,
                            int64_t numColItems) override {
    auto timer = sym.solveAssVTStat.instance<CudaSyncOps>();
    devPtrsX.load(*C, 0);
    int batchWgs = 32;
    while (batchWgs > 1 && batchWgs / 2 >= (int)C->size()) {
      batchWgs /= 2;
    }
    int batchGroups = (C->size() + batchWgs - 1) / batchWgs;
    int wgs = 32 / batchWgs;
    int numGroups = (numColItems + wgs - 1) / wgs;
    dim3 gridDim(numGroups, batchGroups);
    dim3 blockDim(wgs, batchWgs);
    assembleVecT_kernel<T*><<<gridDim, blockDim>>>(
        sym.devChainRowsTillEnd.ptr + chainColPtr, sym.devChainRowSpan.ptr + chainColPtr,
        sym.devSpanStart.ptr, devPtrsX.ptr, ldc, nRHS, devSolveBufsDev.ptr, numColItems,
        Batched{.batchSize = (int)C->size(), .batchIndex = 0});
  }

  const CudaSymbolicCtx& sym;
  int64_t nRHS;
  DevMirror<T> devAllJoinedSolveBufs;
  vector<T*> devSolveBufs;
  DevPtrMirror<T> devSolveBufsDev;
  DevPtrMirror<T> devPtrsX, devPtrsY;
};

template <>
void CudaSolveCtx<vector<double*>>::symm(const vector<double*>* data, int64_t offset, int64_t n,
                                         const vector<double*>* C, int64_t offC, int64_t ldc,
                                         vector<double*>* D, int64_t ldd, double alpha) {
  auto timer = sym.symmStat.instance<CudaSyncOps>();
  BASPACHO_UNUSED(data, offset, n, C, offC, ldc, D, ldd, alpha);
  throw std::runtime_error("symm not implemented for batched ops");
}

template <>
void CudaSolveCtx<vector<float*>>::symm(const vector<float*>* data, int64_t offset, int64_t n,
                                        const vector<float*>* C, int64_t offC, int64_t ldc,
                                        vector<float*>* D, int64_t ldd, float alpha) {
  auto timer = sym.symmStat.instance<CudaSyncOps>();
  BASPACHO_UNUSED(data, offset, n, C, offC, ldc, D, ldd, alpha);
  throw std::runtime_error("symm not implemented for batched ops");
}

template <>
void CudaSolveCtx<vector<double*>>::solveL(const vector<double*>* data, int64_t offM, int64_t n,
                                           vector<double*>* C, int64_t offC, int64_t ldc) {
  auto timer = sym.solveLStat.instance<CudaSyncOps>();
  devPtrsX.load(*data, offM);
  devPtrsY.load(*C, offC);
  double alpha(1.0);
  cublasCHECK(cublasDtrsmBatched(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_C,
                                 CUBLAS_DIAG_NON_UNIT, n, nRHS, &alpha, devPtrsX.ptr, n,
                                 devPtrsY.ptr, ldc, data->size()));
}

template <>
void CudaSolveCtx<vector<float*>>::solveL(const vector<float*>* data, int64_t offM, int64_t n,
                                          vector<float*>* C, int64_t offC, int64_t ldc) {
  auto timer = sym.solveLStat.instance<CudaSyncOps>();
  devPtrsX.load(*data, offM);
  devPtrsY.load(*C, offC);
  float alpha(1.0);
  cublasCHECK(cublasStrsmBatched(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_C,
                                 CUBLAS_DIAG_NON_UNIT, n, nRHS, &alpha, devPtrsX.ptr, n,
                                 devPtrsY.ptr, ldc, data->size()));
}

template <>
void CudaSolveCtx<vector<double*>>::gemv(const vector<double*>* data, int64_t offM, int64_t nRows,
                                         int64_t nCols, const vector<double*>* A, int64_t offA,
                                         int64_t lda, double alpha) {
  auto timer = sym.solveGemvStat.instance<CudaSyncOps>();
  devPtrsX.load(*data, offM);
  devPtrsY.load(*A, offA);
  double beta(0.0);
  cublasCHECK(cublasDgemmBatched(sym.cublasH, CUBLAS_OP_C, CUBLAS_OP_N, nRHS, nRows, nCols, &alpha,
                                 devPtrsY.ptr, lda, devPtrsX.ptr, nCols, &beta, devSolveBufsDev.ptr,
                                 nRHS, data->size()));
}

template <>
void CudaSolveCtx<vector<float*>>::gemv(const vector<float*>* data, int64_t offM, int64_t nRows,
                                        int64_t nCols, const vector<float*>* A, int64_t offA,
                                        int64_t lda, float alpha) {
  auto timer = sym.solveGemvStat.instance<CudaSyncOps>();
  devPtrsX.load(*data, offM);
  devPtrsY.load(*A, offA);
  float beta(0.0);
  cublasCHECK(cublasSgemmBatched(sym.cublasH, CUBLAS_OP_C, CUBLAS_OP_N, nRHS, nRows, nCols, &alpha,
                                 devPtrsY.ptr, lda, devPtrsX.ptr, nCols, &beta, devSolveBufsDev.ptr,
                                 nRHS, data->size()));
}

template <>
void CudaSolveCtx<vector<double*>>::solveLt(const vector<double*>* data, int64_t offM, int64_t n,
                                            vector<double*>* C, int64_t offC, int64_t ldc) {
  auto timer = sym.solveLtStat.instance<CudaSyncOps>();
  devPtrsX.load(*data, offM);
  devPtrsY.load(*C, offC);
  double alpha(1.0);
  cublasCHECK(cublasDtrsmBatched(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, n, nRHS, &alpha, devPtrsX.ptr, n,
                                 devPtrsY.ptr, ldc, data->size()));
}

template <>
void CudaSolveCtx<vector<float*>>::solveLt(const vector<float*>* data, int64_t offM, int64_t n,
                                           vector<float*>* C, int64_t offC, int64_t ldc) {
  auto timer = sym.solveLtStat.instance<CudaSyncOps>();
  devPtrsX.load(*data, offM);
  devPtrsY.load(*C, offC);
  float alpha(1.0);
  cublasCHECK(cublasStrsmBatched(sym.cublasH, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, n, nRHS, &alpha, devPtrsX.ptr, n,
                                 devPtrsY.ptr, ldc, data->size()));
}

template <>
void CudaSolveCtx<vector<double*>>::gemvT(const vector<double*>* data, int64_t offM, int64_t nRows,
                                          int64_t nCols, vector<double*>* A, int64_t offA,
                                          int64_t lda, double alpha) {
  auto timer = sym.solveGemvTStat.instance<CudaSyncOps>();
  devPtrsX.load(*data, offM);
  devPtrsY.load(*A, offA);
  double beta(1.0);
  cublasCHECK(cublasDgemmBatched(sym.cublasH, CUBLAS_OP_N, CUBLAS_OP_C, nCols, nRHS, nRows, &alpha,
                                 devPtrsX.ptr, nCols, devSolveBufsDev.ptr, nRHS, &beta,
                                 devPtrsY.ptr, lda, data->size()));
}

template <>
void CudaSolveCtx<vector<float*>>::gemvT(const vector<float*>* data, int64_t offM, int64_t nRows,
                                         int64_t nCols, vector<float*>* A, int64_t offA,
                                         int64_t lda, float alpha) {
  auto timer = sym.solveGemvTStat.instance<CudaSyncOps>();
  devPtrsX.load(*data, offM);
  devPtrsY.load(*A, offA);
  float beta(1.0);
  cublasCHECK(cublasSgemmBatched(sym.cublasH, CUBLAS_OP_N, CUBLAS_OP_C, nCols, nRHS, nRows, &alpha,
                                 devPtrsX.ptr, nCols, devSolveBufsDev.ptr, nRHS, &beta,
                                 devPtrsY.ptr, lda, data->size()));
}

NumericCtxBase* CudaSymbolicCtx::createNumericCtxForType(type_index tIdx, int64_t tempBufSize,
                                                         int batchSize) {
  if (tIdx == type_index(typeid(double))) {
    BASPACHO_CHECK_EQ(batchSize, 1);
    return new CudaNumericCtx<double>(*this, tempBufSize, skel.spanStart.size() - 1);
  } else if (tIdx == type_index(typeid(float))) {
    BASPACHO_CHECK_EQ(batchSize, 1);
    return new CudaNumericCtx<float>(*this, tempBufSize, skel.spanStart.size() - 1);
  } else if (tIdx == type_index(typeid(vector<double*>))) {
    return new CudaNumericCtx<vector<double*>>(*this, tempBufSize, skel.spanStart.size() - 1,
                                               batchSize);
  } else if (tIdx == type_index(typeid(vector<float*>))) {
    return new CudaNumericCtx<vector<float*>>(*this, tempBufSize, skel.spanStart.size() - 1,
                                              batchSize);
  } else {
    return nullptr;
  }
}

SolveCtxBase* CudaSymbolicCtx::createSolveCtxForType(type_index tIdx, int nRHS, int batchSize) {
  if (tIdx == type_index(typeid(double))) {
    BASPACHO_CHECK_EQ(batchSize, 1);
    return new CudaSolveCtx<double>(*this, nRHS);
  } else if (tIdx == type_index(typeid(float))) {
    BASPACHO_CHECK_EQ(batchSize, 1);
    return new CudaSolveCtx<float>(*this, nRHS);
  } else if (tIdx == type_index(typeid(vector<double*>))) {
    return new CudaSolveCtx<vector<double*>>(*this, nRHS, batchSize);
  } else if (tIdx == type_index(typeid(vector<float*>))) {
    return new CudaSolveCtx<vector<float*>>(*this, nRHS, batchSize);
  } else {
    return nullptr;
  }
}

static bool deviceAvailable() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)cudaGetLastError();  // clear the error (eg. no driver)
    return false;
  }
  return count > 0;
}

#ifdef BASPACHO_USE_ROCM
OpsPtr rocmOps() { return OpsPtr(new CudaOps); }

bool rocmDeviceAvailable() { return deviceAvailable(); }
#else
OpsPtr cudaOps() { return OpsPtr(new CudaOps); }

bool cudaDeviceAvailable() { return deviceAvailable(); }
#endif

}  // end namespace BaSpaCho
