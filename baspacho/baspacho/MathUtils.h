/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cmath>
#include <limits>
#include "baspacho/baspacho/Utils.h"

namespace BaSpaCho {

// returns all pairs (x, y) with 0 <= x <= y < n, while p varies in 0 <= p <
// n*(n+1)/2
__BASPACHO_HOST_DEVICE__ inline std::pair<int64_t, int64_t> toOrderedPair(int64_t n, int64_t p) {
  // the trick below converts p that varies in the range 0,1,...,n*(n+1)/2
  // to a pair x<=y, where y varies in the range 0,1,...,(n-1) and,
  // for each y, x varies in the range 0,1,...,y
  // furthermore, x increases sequentially in all pairs that are generated,
  // and this will optimize the memory accesses
  int64_t odd = n & 1;
  int64_t m = n + 1 - odd;
  int64_t x = p % m;            // here: x = 0,1,...,n-1
  int64_t y = n - 1 - (p / m);  // here: y = n-1,n-2,...,floor(n/2)
  if (x > y) {                  // flip the triangle formed by points with x>y, and move it
                                // close to the origin
    x = x - y - 1;
    y = n - 1 - odd - y;
  }
  return std::make_pair(x, y);
}

// in-place cholesky
template <typename T>
__BASPACHO_HOST_DEVICE__ inline static void cholesky(T* A, int lda, int n) {
  T* b_ii = A;

  for (int i = 0; i < n; i++) {
    T d = sqrt(*b_ii);
    *b_ii = d;

    // block(j, i)
    T* b_ji = b_ii + lda;
    for (int j = i + 1; j < n; j++) {
      T c = *b_ji / d;
      *b_ji = c;

      T* b_ki = b_ii + lda;
      T* b_jk = b_ji + 1;
      for (int k = i + 1; k <= j; k++) {
        *b_jk -= c * (*b_ki);
        b_ki += lda;
        b_jk += 1;
      }

      b_ji += lda;
    }

    b_ii += lda + 1;
  }
}

// State of a factored diagonal block (n x n, rows `lda` apart), read from its diagonal: 0 if all
// entries are positive and finite, 1 if the first one is zero (the mark of a lump set aside by a
// checked factorization), 2 otherwise. The values are those of `LumpStatus`.
template <typename T>
__BASPACHO_HOST_DEVICE__ inline static int factoredDiagStatus(const T* A, int64_t lda, int64_t n) {
  if (A[0] == T(0)) {
    return 1;
  }
  for (int64_t i = 0; i < n; i++) {
    T d = A[i * (lda + 1)];
    if (!(d > T(0) && d <= std::numeric_limits<T>::max())) {  // false for NaN too
      return 2;
    }
  }
  return 0;
}

// The `assemble` of the factorization, on the host: subtracts from the factor the blocks of the
// product left by `saveSyrkGemm` at `matRectPtr` (row-major, of width srcRectWidth), for the
// block rows [rBegin, rEnd) and the first numBlockCols block columns, lower triangle of blocks.
// See NumericCtx::assemble for the other arguments.
template <typename T>
inline void assembleBlockRows(int64_t rBegin, int64_t rEnd, int64_t numBlockCols,
                              int64_t rectRowBegin, int64_t srcRectWidth, int64_t dstStride,
                              const int64_t* chainRowsTillEnd, const int64_t* pToSpan,
                              const int64_t* pSpanToChainOffset, const int64_t* pSpanOffsetInLump,
                              const T* matRectPtr, T* data) {
  for (int64_t r = rBegin; r < rEnd; r++) {
    int64_t rowBegin = chainRowsTillEnd[r - 1] - rectRowBegin;
    int64_t rSize = chainRowsTillEnd[r] - rowBegin - rectRowBegin;
    int64_t rOffset = pSpanToChainOffset[pToSpan[r]];
    const T* matRowPtr = matRectPtr + rowBegin * srcRectWidth;

    int64_t cEnd = numBlockCols < r + 1 ? numBlockCols : r + 1;
    for (int64_t c = 0; c < cEnd; c++) {
      int64_t cStart = chainRowsTillEnd[c - 1] - rectRowBegin;
      int64_t cSize = chainRowsTillEnd[c] - cStart - rectRowBegin;
      T* dst = data + rOffset + pSpanOffsetInLump[pToSpan[c]];
      const T* src = matRowPtr + cStart;
      for (int64_t j = 0; j < rSize; j++) {
        for (int64_t i = 0; i < cSize; i++) {
          dst[i] -= src[i];
        }
        dst += dstStride;
        src += srcRectWidth;
      }
    }
  }
}

// in-place solver for A.T (A build upper-diagonal col-major)
template <typename T>
__BASPACHO_HOST_DEVICE__ inline static void solveUpperT(const T* A, int lda, int n, T* v) {
  const T* b_ii = A;
  for (int i = 0; i < n; i++) {
    T x = v[i];

    for (int j = 0; j < i; j++) {
      x -= b_ii[j] * v[j];
    }

    v[i] = x / b_ii[i];
    b_ii += lda;
  }
}

// in-place solver for A (A build upper-diagonal col-major)
template <typename T>
__BASPACHO_HOST_DEVICE__ inline static void solveUpper(const T* A, int lda, int n, T* v) {
  const T* b_ii = A + (lda + 1) * (n - 1);
  for (int i = n - 1; i >= 0; i--) {
    T x = v[i];

    const T* b_ij = b_ii;
    for (int j = i + 1; j < n; j++) {
      b_ij += lda;
      x -= (*b_ij) * v[j];
    }

    v[i] = x / (*b_ii);
    b_ii -= lda + 1;
  }
}

}  // end namespace BaSpaCho
