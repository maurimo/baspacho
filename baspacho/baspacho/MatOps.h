/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cxxabi.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <typeindex>
#include "baspacho/baspacho/CoalescedBlockMatrix.h"

namespace BaSpaCho {

struct Ops;
struct SymbolicCtx;
struct SymElimCtx;
template <typename T>
struct NumericCtx;
template <typename T>
struct SolveCtx;
using OpsPtr = std::unique_ptr<Ops>;
using SymbolicCtxPtr = std::unique_ptr<SymbolicCtx>;
using SymElimCtxPtr = std::unique_ptr<SymElimCtx>;
template <typename T>
using NumericCtxPtr = std::unique_ptr<NumericCtx<T>>;
template <typename T>
using SolveCtxPtr = std::unique_ptr<SolveCtx<T>>;

template <typename T>
struct Batch {
  using BaseType = T;
  static int getSize(const T*) { return 1; }
};

template <typename T>
struct Batch<std::vector<T*>> {
  using BaseType = T;
  static int getSize(const std::vector<T*>* data) { return data->size(); }
};

template <typename T>
using BaseType = typename Batch<T>::BaseType;

// generator class for operation contexts
struct Ops {
  virtual ~Ops() {}

  // creates a symbolic context from a matrix structure
  virtual SymbolicCtxPtr createSymbolicCtx(const CoalescedBlockMatrixSkel& skel,
                                           const std::vector<int64_t>& permutation) = 0;
};

struct NumericCtxBase {
  virtual ~NumericCtxBase() {}

  // Called by the Solver at the end of each operation: completes the work issued by the context
  // (eg. waits for the GPU) and reports its errors by throwing. The destructor must not throw,
  // so errors detected there could only be logged
  virtual void finish() {}

  // Makes `doElimination` set aside the lumps whose diagonal block is not positive definite (or
  // not finite), instead of leaving NaN there: the diagonal block of such a lump and the blocks
  // below it are set to zero, so that the lump contributes nothing to the lumps eliminated after
  // it. A zero in the first entry of the diagonal block is the mark of a lump set aside, which
  // `sparseElimSolveL`/`sparseElimSolveLt` solve by writing zero (see Solver::factorChecked).
  virtual void setAsideFailedLumps() {
    throw std::runtime_error("checked factorization: not supported by this backend");
  }
};

// state of a factored lump, as told by the diagonal of its diagonal block (NumericCtx::lumpStatus)
enum LumpStatus : uint8_t {
  LumpOk = 0,        // all entries positive and finite
  LumpSetAside = 1,  // the first entry is zero (the mark of a lump set aside)
  LumpFailed = 2,    // an entry is not positive or not finite
};

struct SolveCtxBase {
  virtual ~SolveCtxBase() {}

  // as NumericCtxBase::finish
  virtual void finish() {}

  // number of right-hand sides the context was created for
  int numRHS = 0;
};

// (symbolic) context for factorization, constant indices (and GPU copies)
struct SymbolicCtx {
  virtual ~SymbolicCtx() {}

  // prepares data for a parallel elimination op
  virtual SymElimCtxPtr prepareElimination(int64_t lumpsBegin, int64_t lumpsEnd) = 0;

  virtual NumericCtxBase* createNumericCtxForType(std::type_index tIdx, int64_t tempBufSize,
                                                  int batchSize) = 0;

  virtual SolveCtxBase* createSolveCtxForType(std::type_index tIdx, int nRHS, int batchSize) = 0;

  virtual PermutedCoalescedAccessor deviceAccessor() = 0;

  template <typename T>
  NumericCtxPtr<T> createNumericCtx(int64_t tempBufSize, const T* data);

  template <typename T>
  SolveCtxPtr<T> createSolveCtx(int nRHS, const T* data);

  mutable OpStat<int, int> potrfStat;
  mutable int64_t potrfBiggestN = 0;
  mutable OpStat<int, int, int> trsmStat;
  mutable OpStat<int, int, int, int> sygeStat;
  mutable int64_t gemmCalls = 0;
  mutable int64_t syrkCalls = 0;
  mutable OpStat<int, int, int> asmblStat;

  mutable OpStat<> solveSparseLStat;
  mutable OpStat<> solveSparseLtStat;
  mutable OpStat<> pseudoFactorStat;
  mutable OpStat<> symmStat;
  mutable OpStat<> solveLStat;
  mutable OpStat<> solveLtStat;
  mutable OpStat<> solveGemvStat;
  mutable OpStat<> solveGemvTStat;
  mutable OpStat<> solveAssVStat;
  mutable OpStat<> solveAssVTStat;
};

// (symbolic) context for sparse elimination of a range of parameters
struct SymElimCtx {
  virtual ~SymElimCtx() {}

  mutable OpStat<> elimStat;
};

// ops and contexts depending on the float/double type
template <typename T>
struct NumericCtx : NumericCtxBase {
  virtual ~NumericCtx() {}

  // does 1. diag factor 2. solve on colunm
  virtual void pseudoFactorSpans(T* data, int64_t spanBegin, int64_t spanEnd) = 0;

  // does (possibly parallel) elimination on a lump of aggregs
  virtual void doElimination(const SymElimCtx& elimData, T* data, int64_t lumpsBegin,
                             int64_t lumpsEnd) = 0;

  // dense Cholesky on dense row-major matrix A (in place)
  virtual void potrf(int64_t n, T* data, int64_t offA) = 0;

  // solve: X * A.lowerHalf().transpose() = B (in place, B becomes X)
  virtual void trsm(int64_t n, int64_t k, T* data, int64_t offA, int64_t offB) = 0;

  // computes (A|B) * A', upper diag part of A*A' doesn't matter
  virtual void saveSyrkGemm(int64_t m, int64_t n, int64_t k, const T* data, int64_t offset) = 0;

  virtual void prepareAssemble(int64_t targetLump) = 0;

  virtual void assemble(T* data, int64_t rectRowBegin, int64_t dstStride, int64_t srcColDataOffset,
                        int64_t srcRectWidth, int64_t numBlockRows, int64_t numBlockCols) = 0;

  // Reads the state of the factored lumps in [lumpsBegin, lumpsEnd) from the diagonals of their
  // diagonal blocks: writes one `LumpStatus` per lump, for one matrix of a batch after the other
  virtual void lumpStatus(const T* /*data*/, int64_t /*lumpsBegin*/, int64_t /*lumpsEnd*/,
                          uint8_t* /*status*/) {
    throw std::runtime_error("factor report: not supported by this backend");
  }
};

// methods (and possibly context) for solve operations
template <typename T>
struct SolveCtx : SolveCtxBase {
  virtual ~SolveCtx() {}

  virtual void sparseElimSolveL(const SymElimCtx& elimData, const T* data, int64_t lumpsBegin,
                                int64_t lumpsEnd, T* C, int64_t ldc) = 0;

  virtual void sparseElimSolveLt(const SymElimCtx& elimData, const T* data, int64_t lumpsBegin,
                                 int64_t lumpsEnd, T* C, int64_t ldc) = 0;

  virtual void symm(const T* data, int64_t offset, int64_t n, const T* C, int64_t offC, int64_t ldc,
                    T* D, int64_t ldd, BaseType<T> alpha) = 0;

  virtual void solveL(const T* data, int64_t offset, int64_t n, T* C, int64_t offC,
                      int64_t ldc) = 0;

  virtual void gemv(const T* data, int64_t offset, int64_t nRows, int64_t nCols, const T* A,
                    int64_t offA, int64_t lda, BaseType<T> alpha) = 0;

  virtual void assembleVec(int64_t chainColPtr, int64_t numColItems, T* C, int64_t ldc) = 0;

  virtual void solveLt(const T* data, int64_t offset, int64_t n, T* C, int64_t offC,
                       int64_t ldc) = 0;

  virtual void gemvT(const T* data, int64_t offset, int64_t nRows, int64_t nCols, T* A,
                     int64_t offA, int64_t lda, BaseType<T> alpha) = 0;

  virtual void assembleVecT(const T* C, int64_t ldc, int64_t chainColPtr, int64_t numColItems) = 0;

  // Optional: solves with L the dense lumps in [lumpsBegin, lumpsEnd) and updates the rows below
  // them, ie the same as the loop of solveL/gemv/assembleVec on each lump in Solver, in a way
  // chosen by the backend (eg. processing independent lumps together). Returns false if not
  // implemented (the default), in which case the Solver runs the per-lump ops.
  virtual bool solveLRange(const T* /*data*/, int64_t /*lumpsBegin*/, int64_t /*lumpsEnd*/,
                           T* /*C*/, int64_t /*ldc*/) {
    return false;
  }

  // Optional: as solveLRange, for the solve with L^T of the dense lumps in [lumpsBegin, lumpsEnd)
  // (the loop of assembleVecT/gemvT/solveLt on each lump, from the last one, in Solver)
  virtual bool solveLtRange(const T* /*data*/, int64_t /*lumpsBegin*/, int64_t /*lumpsEnd*/,
                            T* /*C*/, int64_t /*ldc*/) {
    return false;
  }

  // prepares temporary storage for blocks of up to `numRows` rows below a diagonal block (backends
  // may also allocate it on demand, or up-front)
  virtual void reserve(int64_t /* numRows */) {}

  // restricts the following operations to the first `numActive` right-hand sides (at most
  // `numRHS`, which restores all of them); returns false if the backend does not support it
  virtual bool restrictRHS(int /* numActive */) { return false; }

  // For the backends with `restrictRHS`: if the diagonal block at `offset` is the one of a lump set
  // aside by a checked factorization (see NumericCtxBase::setAsideFailedLumps), writes zero to its
  // `n` rows of C, as `sparseElimSolveL`/`sparseElimSolveLt` do, and returns true. The Solver calls
  // it before the per-lump ops, on the lumps of the sparse elimination ranges.
  virtual bool zeroIfSetAside(const T* /*data*/, int64_t /*offset*/, int64_t /*n*/, T* /*C*/,
                              int64_t /*offC*/, int64_t /*ldc*/) {
    return false;
  }

  virtual bool hasFragmentedOps() { return false; }

  virtual void fragmentedMV(const T* /*data*/, const T* /*x*/, int64_t /*spanBegin*/,
                            int64_t /*spanEnd*/, T* /*y*/, BaseType<T> /*alpha*/) {
    throw std::runtime_error("fragmentedMV: not supported");
  }

  virtual void fragmentedSolveL(const T* /*data*/, int64_t /*spanBegin*/, int64_t /*spanEnd*/,
                                T* /*y*/) {
    throw std::runtime_error("fragmentedSolveL: not supported");
  }

  virtual void fragmentedSolveLt(const T* /*data*/, int64_t /*spanBegin*/, int64_t /*spanEnd*/,
                                 T* /*y*/) {
    throw std::runtime_error("fragmentedSolveLt: not supported");
  }
};

// introspection shortcuts
template <typename T>
std::string prettyTypeName(const T& t) {
  char* c_str = abi::__cxa_demangle(typeid(t).name(), nullptr, nullptr, nullptr);
  std::string retv(c_str);
  free(c_str);
  return retv;
}

template <typename T>
NumericCtxPtr<T> SymbolicCtx::createNumericCtx(int64_t tempBufSize, const T* data) {
  static const std::type_index T_tIdx(typeid(T));
  int batchSize = Batch<T>::getSize(data);
  NumericCtxBase* ctx = createNumericCtxForType(T_tIdx, tempBufSize, batchSize);
  NumericCtx<T>* typedCtx = dynamic_cast<NumericCtx<T>*>(ctx);
  BASPACHO_CHECK_NOTNULL(typedCtx);
  return NumericCtxPtr<T>(typedCtx);
}

template <typename T>
SolveCtxPtr<T> SymbolicCtx::createSolveCtx(int nRHS, const T* data) {
  static const std::type_index T_tIdx(typeid(T));
  int batchSize = Batch<T>::getSize(data);
  SolveCtxBase* ctx = createSolveCtxForType(T_tIdx, nRHS, batchSize);
  SolveCtx<T>* typedCtx = dynamic_cast<SolveCtx<T>*>(ctx);
  BASPACHO_CHECK_NOTNULL(typedCtx);
  typedCtx->numRHS = nRHS;
  return SolveCtxPtr<T>(typedCtx);
}

OpsPtr simpleOps();

// `threadIndependentResults`: without threads (numThreads <= 1), the fragmented ops (one
// right-hand side, one span per lump) run the code used with threads, so that their results do
// not depend on the number of threads, instead of their faster serial versions. See
// Settings::threadIndependentResults in Solver.h
OpsPtr fastOps(int numThreads = 16, bool threadIndependentResults = false);

#ifdef BASPACHO_USE_CUBLAS
OpsPtr cudaOps();

// true if a CUDA device is available at runtime
bool cudaDeviceAvailable();
#endif

#ifdef BASPACHO_USE_ROCM
OpsPtr rocmOps();

// true if a ROCm (AMD GPU) device is available at runtime
bool rocmDeviceAvailable();
#endif

#ifdef BASPACHO_USE_METAL
OpsPtr metalOps();

// true if a Metal device is available at runtime
bool metalDeviceAvailable();
#endif

}  // end namespace BaSpaCho
