/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/parallel_for.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include "baspacho/baspacho/DebugMacros.h"
#include "baspacho/baspacho/MatOpsCpuBase.h"
#include "baspacho/baspacho/Solver.h"

namespace BaSpaCho {

using namespace std;

namespace {

template <typename T>
using ConstStridedMap = Eigen::Map<const MatRMaj<T>, 0, Eigen::OuterStride<>>;

// Tile sizes of the dense kernels, one task per tile. They are fixed so that the partition (and
// therefore every entry's summation order) does not depend on the number of threads.
constexpr int64_t kRowTile = 256;   // rows below the diagonal
constexpr int64_t kDiagTile = 128;  // rows/cols of the diagonal block (and cols below it)

// below this many row bands, a lump's S_RJ tasks are (band, column tile) pairs instead of bands
constexpr int64_t kMinBandTasks = 256;

// multiply-adds above which a lump's tiles are spread over the threads
constexpr double kLargeLumpWork = 5e7;

int64_t numTiles(int64_t n, int64_t tile) { return (n + tile - 1) / tile; }

// lower tile (ti >= tj) of index t in row-major order of the lower triangle of tiles
pair<int64_t, int64_t> lowerTile(int64_t t) {
  int64_t ti = 0;
  while ((ti + 1) * (ti + 2) / 2 <= t) {
    ti++;
  }
  return {ti, t - ti * (ti + 1) / 2};
}

template <typename Fn>
void forEach(dispenso::ThreadPool* pool, int64_t begin, int64_t end, Fn&& fn) {
  if (pool != nullptr && end - begin > 1) {
    dispenso::TaskSet taskSet(*pool);
    // one task per item: item costs are very uneven (triangular tiles, lumps of a level)
    dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(begin, end, int64_t(1)),
                           [&](int64_t b, int64_t e) {
                             for (int64_t i = b; i < e; i++) {
                               fn(i);
                             }
                           });
  } else {
    for (int64_t i = begin; i < end; i++) {
      fn(i);
    }
  }
}

// s + e == a + b exactly, requires |a| >= |b| (or a == 0)
template <typename T>
inline void quickTwoSum(T a, T b, T& s, T& e) {
  s = a + b;
  e = b - (s - a);
}

// (sHi + sLo) == (aHi + aLo) + (bHi + bLo), to double-word precision
template <typename T>
inline void twoWordAdd(T aHi, T aLo, T bHi, T bLo, T& sHi, T& sLo) {
  T s = aHi + bHi;
  T bb = s - aHi;
  T e = (aHi - (s - bb)) + (bHi - bb);
  T t = aLo + bLo;
  T tb = t - aLo;
  T f = (aLo - (t - tb)) + (bLo - tb);
  e += t;
  quickTwoSum(s, e, s, e);
  e += f;
  quickTwoSum(s, e, sHi, sLo);
}

// The products of the compensated kernels: p = fl(a * b) and its error e, p + e == a * b exactly,
// for one `a` and many `b`. With a fused multiply-add of the hardware compiled in (FP_FAST_FMA:
// arm64, x86-64 built with FMA) the error is one more instruction. Without it std::fma is a call
// to the math library per product, several times slower than the splitting of Veltkamp and Dekker
// used here, which is also exact (but for factors above 2^996 in double precision, 2^115 in
// single, where the splitting overflows) and is vectorized by the compiler.
#if defined(FP_FAST_FMA) && defined(FP_FAST_FMAF)
template <typename T>
struct ExactProduct {
  explicit ExactProduct(T a) : a(a) {}
  inline T error(T b, T p) const { return std::fma(a, b, -p); }
  T a;
};
#else
template <typename T>
inline void splitHalves(T x, T& hi, T& lo) {
  // 2^s + 1, s half of the bits of the mantissa (rounded up): the two parts have s - 1 and
  // s bits, and their products are exact
  constexpr T kSplitter = sizeof(T) == sizeof(double) ? T(134217729) : T(4097);
  const T c = kSplitter * x;
  hi = c - (c - x);
  lo = x - hi;
}

template <typename T>
struct ExactProduct {
  explicit ExactProduct(T a) { splitHalves(a, aHi, aLo); }
  inline T error(T b, T p) const {
    T bHi, bLo;
    splitHalves(b, bHi, bLo);
    return ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
  }
  T aHi, aLo;
};
#endif

// data of a lump's column: rows below its diagonal block, and their offsets in it
struct LumpColumn {
  int64_t w;       // lump size
  int64_t m;       // rows below the diagonal block
  int64_t cBegin;  // first chain (diagonal block)
  int64_t c0;      // first chain below the diagonal block
  int64_t cEnd;
};

LumpColumn lumpColumn(const CoalescedBlockMatrixSkel& skel, int64_t lump) {
  LumpColumn col;
  col.w = skel.lumpStart[lump + 1] - skel.lumpStart[lump];
  col.cBegin = skel.chainColPtr[lump];
  col.cEnd = skel.chainColPtr[lump + 1];
  col.c0 = col.cBegin + skel.lumpToSpan[lump + 1] - skel.lumpToSpan[lump];
  col.m = skel.chainRowsTillEnd[col.cEnd - 1] - col.w;
  return col;
}

// gathers S_RR (full m x m) from the computed columns of the lumps of the rows R below `col`'s
// diagonal block, for each storage in `sigmas` (hi, and lo parts), which holds the factor data
// from the offset in `dataBegins`
template <typename T, int N>
void gatherRowRow(const CoalescedBlockMatrixSkel& skel, const LumpColumn& col,
                  const T* const (&sigmas)[N], const int64_t (&dataBegins)[N],
                  MatRMaj<T>* (&out)[N], dispenso::ThreadPool* pool) {
  vector<int64_t> rowOffset(col.cEnd - col.c0);
  for (int64_t a = col.c0; a < col.cEnd; a++) {
    rowOffset[a - col.c0] = skel.chainRowsTillEnd[a - 1] - col.w;
  }
  forEach(pool, col.c0, col.cEnd, [&](int64_t bChain) {
    int64_t sb = skel.chainRowSpan[bChain];
    int64_t hb = skel.spanStart[sb + 1] - skel.spanStart[sb];
    int64_t ob = rowOffset[bChain - col.c0];
    int64_t k = skel.spanToLump[sb];
    int64_t wK = skel.lumpStart[k + 1] - skel.lumpStart[k];
    int64_t colOffset = skel.spanOffsetInLump[sb];
    int64_t pEnd = skel.chainColPtr[k + 1];
    int64_t p = skel.chainColPtr[k] + (sb - skel.lumpToSpan[k]);
    for (int64_t aChain = bChain; aChain < col.cEnd; aChain++) {
      int64_t sa = skel.chainRowSpan[aChain];
      while (p < pEnd && skel.chainRowSpan[p] < sa) {
        p++;
      }
      // the pattern of a complete factor is closed: the rows below a lump form a clique
      BASPACHO_CHECK(p < pEnd && skel.chainRowSpan[p] == sa);
      int64_t ha = skel.spanStart[sa + 1] - skel.spanStart[sa];
      int64_t oa = rowOffset[aChain - col.c0];
      for (int i = 0; i < N; i++) {
        ConstStridedMap<T> blk(sigmas[i] + (skel.chainData[p] + colOffset - dataBegins[i]), ha, hb,
                               Eigen::OuterStride<>(wK));
        out[i]->block(oa, ob, ha, hb) = blk;
        if (aChain != bChain) {
          out[i]->block(ob, oa, hb, ha) = blk.transpose();
        }
      }
    }
  });
}

// a band of whole row spans below a lump's diagonal block: chains [aBegin, aEnd), rows [r0, r0 +
// nr)
struct RowBand {
  int64_t aBegin;
  int64_t aEnd;
  int64_t r0;
  int64_t nr;
};

// offsets of the rows of each chain below `col`'s diagonal block
vector<int64_t> rowOffsets(const CoalescedBlockMatrixSkel& skel, const LumpColumn& col) {
  vector<int64_t> rowOffset(col.cEnd - col.c0);
  for (int64_t a = col.c0; a < col.cEnd; a++) {
    rowOffset[a - col.c0] = skel.chainRowsTillEnd[a - 1] - col.w;
  }
  return rowOffset;
}

// bands of at least kRowTile rows (or what is left), cut at span boundaries
vector<RowBand> rowBands(const LumpColumn& col, const vector<int64_t>& rowOffset) {
  vector<RowBand> bands;
  int64_t a = col.c0;
  while (a < col.cEnd) {
    const int64_t aBegin = a;
    const int64_t r0 = rowOffset[a - col.c0];
    do {
      a++;
    } while (a < col.cEnd && rowOffset[a - col.c0] - r0 < kRowTile);
    const int64_t r1 = a < col.cEnd ? rowOffset[a - col.c0] : col.m;
    bands.push_back({aBegin, a, r0, r1 - r0});
  }
  return bands;
}

// gathers the rows `band` of S_RR (band.nr x m) from the computed columns of the lumps of the rows
// R below `col`'s diagonal block: block (a, b) is in the column of b's lump if b <= a, else it is
// the transpose of block (b, a) in the column of a's lump
template <typename T>
void gatherRowBand(const CoalescedBlockMatrixSkel& skel, const LumpColumn& col,
                   const vector<int64_t>& rowOffset, const T* sigma, const RowBand& band,
                   MatRMaj<T>& out) {
  for (int64_t aChain = band.aBegin; aChain < band.aEnd; aChain++) {
    const int64_t sa = skel.chainRowSpan[aChain];
    const int64_t ha = skel.spanStart[sa + 1] - skel.spanStart[sa];
    const int64_t oa = rowOffset[aChain - col.c0] - band.r0;
    const int64_t ka = skel.spanToLump[sa];
    const int64_t wKa = skel.lumpStart[ka + 1] - skel.lumpStart[ka];
    for (int64_t bChain = col.c0; bChain <= aChain; bChain++) {
      const int64_t sb = skel.chainRowSpan[bChain];
      const int64_t hb = skel.spanStart[sb + 1] - skel.spanStart[sb];
      const int64_t kb = skel.spanToLump[sb];
      const int64_t wKb = skel.lumpStart[kb + 1] - skel.lumpStart[kb];
      const auto first = skel.chainRowSpan.begin() + skel.chainColPtr[kb];
      const auto last = skel.chainRowSpan.begin() + skel.chainColPtr[kb + 1];
      const auto it = lower_bound(first, last, sa);
      // the pattern of a complete factor is closed: the rows below a lump form a clique
      BASPACHO_CHECK(it != last && *it == sa);
      const int64_t p = it - skel.chainRowSpan.begin();
      out.block(oa, rowOffset[bChain - col.c0], ha, hb) = ConstStridedMap<T>(
          sigma + skel.chainData[p] + skel.spanOffsetInLump[sb], ha, hb, Eigen::OuterStride<>(wKb));
    }
    int64_t p = skel.chainColPtr[ka] + (sa - skel.lumpToSpan[ka]);
    const int64_t pEnd = skel.chainColPtr[ka + 1];
    for (int64_t bChain = aChain + 1; bChain < col.cEnd; bChain++) {
      const int64_t sb = skel.chainRowSpan[bChain];
      const int64_t hb = skel.spanStart[sb + 1] - skel.spanStart[sb];
      while (p < pEnd && skel.chainRowSpan[p] < sb) {
        p++;
      }
      BASPACHO_CHECK(p < pEnd && skel.chainRowSpan[p] == sb);
      out.block(oa, rowOffset[bChain - col.c0], ha, hb) =
          ConstStridedMap<T>(sigma + skel.chainData[p] + skel.spanOffsetInLump[sa], hb, ha,
                             Eigen::OuterStride<>(wKa))
              .transpose();
    }
  }
}

// L_JJ^-1 by column tiles (rows of a tile above its first column are zero), and B = L_RJ * L_JJ^-1
// by (row tile, column tile)
template <typename T>
void inverseAndB(const LumpColumn& col, const T* diagData, const T* belowDiagData, MatRMaj<T>& lInv,
                 MatRMaj<T>& b, dispenso::ThreadPool* pool) {
  const int64_t w = col.w, m = col.m;
  Eigen::Map<const MatRMaj<T>> diag(diagData, w, w);
  Eigen::Map<const MatRMaj<T>> belowDiag(belowDiagData, m, w);
  lInv = MatRMaj<T>::Zero(w, w);
  const int64_t numDiagTiles = numTiles(w, kDiagTile);
  forEach(pool, 0, numDiagTiles, [&](int64_t t) {
    int64_t j0 = t * kDiagTile;
    int64_t n = min(kDiagTile, w - j0);
    auto tile = lInv.block(j0, j0, w - j0, n);
    tile.topRows(n).setIdentity();
    diag.bottomRightCorner(w - j0, w - j0)
        .template triangularView<Eigen::Lower>()
        .solveInPlace(tile);
  });
  b.resize(m, w);
  forEach(pool, 0, numTiles(m, kRowTile) * numDiagTiles, [&](int64_t t) {
    int64_t r0 = (t / numDiagTiles) * kRowTile;
    int64_t j0 = (t % numDiagTiles) * kDiagTile;
    int64_t nr = min(kRowTile, m - r0);
    int64_t nj = min(kDiagTile, w - j0);
    b.block(r0, j0, nr, nj).noalias() =
        belowDiag.block(r0, j0, nr, w - j0) * lInv.block(j0, j0, w - j0, nj);
  });
}

// Takahashi step for one lump J (lumps narrower than SelectedInverseOptions::inPlaceMinWidth, with
// L_JJ^-1 in a w x w temporary and every tile of S_JJ in parallel), with rows R below its diagonal
// block:
//   B = L_RJ * L_JJ^-1,   S_RJ = -S_RR * B,   S_JJ = L_JJ^-T * L_JJ^-1 - B^T * S_RJ,
// where S_RR is read from the (already computed) columns of the lumps of R.
template <typename T>
void invertLumpWithTemporaries(const CoalescedBlockMatrixSkel& skel, const T* factor, T* sigma,
                               int64_t lump, dispenso::ThreadPool* pool) {
  const LumpColumn col = lumpColumn(skel, lump);
  const int64_t w = col.w, m = col.m;
  MatRMaj<T> lInv, b;
  inverseAndB(col, factor + skel.chainData[col.cBegin], factor + skel.chainData[col.c0], lInv, b,
              pool);
  const int64_t numDiagTiles = numTiles(w, kDiagTile);

  // S_RJ = -S_RR * B by bands of rows of S_RR, gathered one band per task: the workspace is a band
  // per thread, not S_RR (m x m, tens of GB for the root separators of a city-scale map). S_RJ and
  // S_JJ are written straight into J's column of `sigma`: once L_JJ^-1 and B are computed, nothing
  // reads J's column of the factor any more (in place, it is the same storage), and the other lumps
  // of this level read only the columns of their ancestors
  Eigen::Map<MatRMaj<T>> x(sigma + skel.chainData[col.c0], m, w);
  if (m > 0) {
    const vector<int64_t> rowOffset = rowOffsets(skel, col);
    const vector<RowBand> bands = rowBands(col, rowOffset);
    // with few bands, one task per (band, column tile) re-gathers the band per tile; the products
    // are the same tiles either way, so the result does not depend on this choice
    const int64_t tilesPerTask = (int64_t)bands.size() >= kMinBandTasks ? numDiagTiles : 1;
    const int64_t tasksPerBand = numTiles(numDiagTiles, tilesPerTask);
    forEach(pool, 0, bands.size() * tasksPerBand, [&](int64_t t) {
      const RowBand& band = bands[t / tasksPerBand];
      const int64_t tile0 = (t % tasksPerBand) * tilesPerTask;
      const int64_t tile1 = min(numDiagTiles, tile0 + tilesPerTask);
      MatRMaj<T> s(band.nr, m);
      gatherRowBand(skel, col, rowOffset, sigma, band, s);
      for (int64_t tile = tile0; tile < tile1; tile++) {
        int64_t j0 = tile * kDiagTile;
        int64_t nj = min(kDiagTile, w - j0);
        x.block(band.r0, j0, band.nr, nj).noalias() = -s * b.middleCols(j0, nj);
      }
    });
  }

  // lower tiles (I >= J) of S_JJ; rows of L_JJ^-1 above I's first column are zero
  Eigen::Map<MatRMaj<T>> sigmaJJ(sigma + skel.chainData[col.cBegin], w, w);
  forEach(pool, 0, numDiagTiles * (numDiagTiles + 1) / 2, [&](int64_t t) {
    auto [ti, tj] = lowerTile(t);
    int64_t i0 = ti * kDiagTile, j0 = tj * kDiagTile;
    int64_t ni = min(kDiagTile, w - i0), nj = min(kDiagTile, w - j0);
    auto tile = sigmaJJ.block(i0, j0, ni, nj);
    tile.noalias() = lInv.block(i0, i0, w - i0, ni).transpose() * lInv.block(i0, j0, w - i0, nj);
    if (m > 0) {
      tile.noalias() -= b.middleCols(i0, ni).transpose() * x.middleCols(j0, nj);
    }
  });
  sigmaJJ.template triangularView<Eigen::StrictlyUpper>() = sigmaJJ.transpose();
}

// Copies L_JJ (lower triangle) from the factor into J's diagonal block of `sigma`, unless they are
// the same storage, and inverts it there in place. Blocked by kDiagTile column panels from the last
// one: with the trailing inverse L22^-1 already in place, L^-1_21 = -L22^-1 * L21 * L11^-1, one
// task per row tile reading a copy of the panel L21 (so the rows can be written in place); then L11
// is inverted in its tile. Every entry has a fixed summation order, whatever the number of threads.
// The strict upper triangle of the block is neither read nor written. Workspace: one panel.
template <typename T>
void invertDiagInPlace(const T* factorDiag, T* sigmaDiag, int64_t w, dispenso::ThreadPool* pool) {
  Eigen::Map<MatRMaj<T>> a(sigmaDiag, w, w);
  if (factorDiag != sigmaDiag) {
    a.template triangularView<Eigen::Lower>() =
        Eigen::Map<const MatRMaj<T>>(factorDiag, w, w).template triangularView<Eigen::Lower>();
  }
  const int64_t numDiagTiles = numTiles(w, kDiagTile);
  for (int64_t tj = numDiagTiles - 1; tj >= 0; tj--) {
    const int64_t j0 = tj * kDiagTile, nj = min(kDiagTile, w - j0);
    const int64_t r0 = j0 + nj;
    auto l11 = a.block(j0, j0, nj, nj);
    if (r0 < w) {
      const MatRMaj<T> panel = a.block(r0, j0, w - r0, nj);
      forEach(pool, 0, numTiles(w - r0, kDiagTile), [&](int64_t t) {
        const int64_t i0 = r0 + t * kDiagTile, ni = min(kDiagTile, w - i0);
        // row tile of L22^-1: full in columns r0..i0, lower triangular in its diagonal tile
        MatRMaj<T> y = a.block(i0, i0, ni, ni).template triangularView<Eigen::Lower>() *
                       panel.middleRows(i0 - r0, ni);
        if (i0 > r0) {
          y.noalias() += a.block(i0, r0, ni, i0 - r0) * panel.topRows(i0 - r0);
        }
        l11.template triangularView<Eigen::Lower>().template solveInPlace<Eigen::OnTheRight>(y);
        a.block(i0, j0, ni, nj) = -y;
      });
    }
    MatRMaj<T> inv = MatRMaj<T>::Identity(nj, nj);
    l11.template triangularView<Eigen::Lower>().solveInPlace(inv);
    l11.template triangularView<Eigen::Lower>() = inv;
  }
}

// B = L_RJ * L_JJ^-1 by (row tile, column tile), with L_JJ^-1 in the lower triangle of `lInvDiag`
template <typename T>
void computeB(const LumpColumn& col, const T* lInvDiag, const T* belowDiagData, MatRMaj<T>& b,
              dispenso::ThreadPool* pool) {
  const int64_t w = col.w, m = col.m;
  Eigen::Map<const MatRMaj<T>> lInv(lInvDiag, w, w);
  Eigen::Map<const MatRMaj<T>> belowDiag(belowDiagData, m, w);
  const int64_t numDiagTiles = numTiles(w, kDiagTile);
  b.resize(m, w);
  forEach(pool, 0, numTiles(m, kRowTile) * numDiagTiles, [&](int64_t t) {
    int64_t r0 = (t / numDiagTiles) * kRowTile;
    int64_t j0 = (t % numDiagTiles) * kDiagTile;
    int64_t nr = min(kRowTile, m - r0);
    int64_t nj = min(kDiagTile, w - j0);
    auto out = b.block(r0, j0, nr, nj);
    out.noalias() = belowDiag.block(r0, j0, nr, nj) *
                    lInv.block(j0, j0, nj, nj).template triangularView<Eigen::Lower>();
    if (j0 + nj < w) {
      out.noalias() +=
          belowDiag.block(r0, j0 + nj, nr, w - j0 - nj) * lInv.block(j0 + nj, j0, w - j0 - nj, nj);
    }
  });
}

// Column panel I of L_JJ^-1 (rows i0.., columns i0..i0+ni) with the garbage above its diagonal
// zeroed: S_JJ's block row I reads it while the block row is overwritten
template <typename T>
MatRMaj<T> lInvPanel(const Eigen::Map<MatRMaj<T>>& a, int64_t i0, int64_t ni) {
  const int64_t w = a.rows();
  MatRMaj<T> p = a.block(i0, i0, w - i0, ni);
  p.topRows(ni).template triangularView<Eigen::StrictlyUpper>().setZero();
  return p;
}

// tasks wanted per block row of S_JJ: the first block rows have the fewest tiles but the longest
// sums, so their sums are split into chunks
constexpr int64_t kMinRowTasks = 64;

// Chunks of the sum over rows i0.. of L_JJ^-1 (whole kDiagTile tiles) for each tile of block row
// `ti`, as [begin, end) row offsets from i0. A function of (ti, w) only, never of the number of
// threads, so every entry's summation order is fixed.
vector<pair<int64_t, int64_t>> sumChunks(int64_t ti, int64_t w) {
  const int64_t i0 = ti * kDiagTile;
  const int64_t len = w - i0;
  const int64_t kTiles = numTiles(len, kDiagTile);
  const int64_t n = min(kTiles, max<int64_t>(1, numTiles(kMinRowTasks, ti + 1)));
  vector<pair<int64_t, int64_t>> chunks(n);
  for (int64_t c = 0; c < n; c++) {
    chunks[c] = {min(len, c * kTiles / n * kDiagTile), min(len, (c + 1) * kTiles / n * kDiagTile)};
  }
  return chunks;
}

// Takahashi step for a wide lump J (at least SelectedInverseOptions::inPlaceMinWidth), with no
// w x w temporary: L_JJ^-1 and then S_JJ are formed in J's diagonal block of `sigma`, one block
// row at a time (see invertLumpWithTemporaries for the step itself).
template <typename T>
void invertLumpInPlace(const CoalescedBlockMatrixSkel& skel, const T* factor, T* sigma,
                       int64_t lump, dispenso::ThreadPool* pool) {
  const LumpColumn col = lumpColumn(skel, lump);
  const int64_t w = col.w, m = col.m;
  const int64_t numDiagTiles = numTiles(w, kDiagTile);
  // L_JJ^-1 is formed in J's diagonal block of `sigma` (the output storage of S_JJ), not in a
  // w x w temporary: the root lump of a city-scale map is tens of thousands wide
  T* const diag = sigma + skel.chainData[col.cBegin];
  invertDiagInPlace(factor + skel.chainData[col.cBegin], diag, w, pool);
  MatRMaj<T> b;
  if (m > 0) {
    computeB(col, diag, factor + skel.chainData[col.c0], b, pool);
  }

  // S_RJ = -S_RR * B by bands of rows of S_RR, gathered one band per task: the workspace is a band
  // per thread, not S_RR (m x m, tens of GB for the root separators of a city-scale map). S_RJ is
  // written straight into J's column of `sigma`: once B is computed, nothing reads L_RJ any more
  // (in place, it is the same storage), and the other lumps of this level read only the columns of
  // their ancestors
  Eigen::Map<MatRMaj<T>> x(sigma + skel.chainData[col.c0], m, w);
  if (m > 0) {
    const vector<int64_t> rowOffset = rowOffsets(skel, col);
    const vector<RowBand> bands = rowBands(col, rowOffset);
    // with few bands, one task per (band, column tile) re-gathers the band per tile; the products
    // are the same tiles either way, so the result does not depend on this choice
    const int64_t tilesPerTask = (int64_t)bands.size() >= kMinBandTasks ? numDiagTiles : 1;
    const int64_t tasksPerBand = numTiles(numDiagTiles, tilesPerTask);
    forEach(pool, 0, bands.size() * tasksPerBand, [&](int64_t t) {
      const RowBand& band = bands[t / tasksPerBand];
      const int64_t tile0 = (t % tasksPerBand) * tilesPerTask;
      const int64_t tile1 = min(numDiagTiles, tile0 + tilesPerTask);
      MatRMaj<T> s(band.nr, m);
      gatherRowBand(skel, col, rowOffset, sigma, band, s);
      for (int64_t tile = tile0; tile < tile1; tile++) {
        int64_t j0 = tile * kDiagTile;
        int64_t nj = min(kDiagTile, w - j0);
        x.block(band.r0, j0, band.nr, nj).noalias() = -s * b.middleCols(j0, nj);
      }
    });
  }

  // S_JJ over L_JJ^-1, one block row I at a time from the top: tile (I, J <= I) reads rows >= I of
  // columns I and J of L_JJ^-1, which later block rows do not overwrite; column I is read from a
  // copy of its panel, since tile (I, I) overwrites part of it. The tiles' sums (chunks of rows,
  // and -B^T S_RJ) are formed in parallel, then added in a fixed order and written
  Eigen::Map<MatRMaj<T>> sigmaJJ(diag, w, w);
  for (int64_t ti = 0; ti < numDiagTiles; ti++) {
    const int64_t i0 = ti * kDiagTile, ni = min(kDiagTile, w - i0);
    const MatRMaj<T> panel = lInvPanel(sigmaJJ, i0, ni);
    const vector<pair<int64_t, int64_t>> chunks = sumChunks(ti, w);
    const int64_t terms = chunks.size() + (m > 0 ? 1 : 0);
    vector<MatRMaj<T>> partial((ti + 1) * terms);
    forEach(pool, 0, partial.size(), [&](int64_t t) {
      const int64_t tj = t / terms, c = t % terms;
      const int64_t j0 = tj * kDiagTile, nj = min(kDiagTile, w - j0);
      MatRMaj<T>& out = partial[t];
      if (c == (int64_t)chunks.size()) {
        out.noalias() = -b.middleCols(i0, ni).transpose() * x.middleCols(j0, nj);
        return;
      }
      const auto [k0, k1] = chunks[c];
      if (tj == ti) {
        out.noalias() = panel.middleRows(k0, k1 - k0).transpose() * panel.middleRows(k0, k1 - k0);
      } else {
        out.noalias() =
            panel.middleRows(k0, k1 - k0).transpose() * sigmaJJ.block(i0 + k0, j0, k1 - k0, nj);
      }
    });
    forEach(pool, 0, ti + 1, [&](int64_t tj) {
      const int64_t j0 = tj * kDiagTile, nj = min(kDiagTile, w - j0);
      MatRMaj<T> tile = partial[tj * terms];
      for (int64_t c = 1; c < terms; c++) {
        tile += partial[tj * terms + c];
      }
      sigmaJJ.block(i0, j0, ni, nj) = tile;
    });
  }
  sigmaJJ.template triangularView<Eigen::StrictlyUpper>() = sigmaJJ.transpose();
}

// C (nr x nc) = sign * (A_hi + A_lo) * (B_hi + B_lo), with A (nr x k) and B (k x nc) row-major and
// C stored as hi/lo parts (leading dimension ldc). The products A_hi * B_hi are summed error-free
// (Ogita-Rump-Oishi Dot2: two-product and two-sum, errors carried in a second accumulator), as if
// in double-word arithmetic; the lo parts add their first-order terms. Null lo parts are zero.
template <typename T>
void dot2Gemm(int64_t nr, int64_t nc, int64_t k, T sign, const T* aHi, const T* aLo, int64_t lda,
              const T* bHi, const T* bLo, int64_t ldb, T* cHi, T* cLo, int64_t ldc) {
  // rows of A sharing each streamed row of B
  constexpr int64_t kRows = 4;
  vector<T> acc(2 * kRows * nc);
  for (int64_t r0 = 0; r0 < nr; r0 += kRows) {
    const int64_t rows = min(kRows, nr - r0);
    fill(acc.begin(), acc.end(), T(0));
    for (int64_t q = 0; q < k; q++) {
      const T* const bh = bHi + q * ldb;
      const T* const bl = bLo != nullptr ? bLo + q * ldb : nullptr;
      for (int64_t i = 0; i < rows; i++) {
        const T a = sign * aHi[(r0 + i) * lda + q];
        const T al = aLo != nullptr ? sign * aLo[(r0 + i) * lda + q] : T(0);
        T* const h = acc.data() + i * nc;
        T* const l = acc.data() + (kRows + i) * nc;
        const ExactProduct<T> exact(a);
        if (bl == nullptr) {
          for (int64_t j = 0; j < nc; j++) {
            const T p = a * bh[j];
            const T e = exact.error(bh[j], p);
            const T s = h[j] + p;
            const T bb = s - h[j];
            l[j] += ((h[j] - (s - bb)) + (p - bb)) + e + al * bh[j];
            h[j] = s;
          }
        } else {
          for (int64_t j = 0; j < nc; j++) {
            const T p = a * bh[j];
            const T e = exact.error(bh[j], p);
            const T s = h[j] + p;
            const T bb = s - h[j];
            l[j] += ((h[j] - (s - bb)) + (p - bb)) + e + al * bh[j] + a * bl[j];
            h[j] = s;
          }
        }
      }
    }
    for (int64_t i = 0; i < rows; i++) {
      for (int64_t j = 0; j < nc; j++) {
        quickTwoSum(acc[i * nc + j], acc[(kRows + i) * nc + j], cHi[(r0 + i) * ldc + j],
                    cLo[(r0 + i) * ldc + j]);
      }
    }
  }
}

// invertLumpWithTemporaries with S stored as hi + lo. L_JJ^-1 and B are computed in working
// precision: their rounding acts like a small relative perturbation of L, which the result is
// insensitive to. The products with S (X = -S_RR * B) and the sums forming S_JJ are accumulated in
// double-word. `sigmaLo` holds the lo parts of the factor data from the offset `loBegin`.
template <typename T>
void invertLumpCompensatedWithTemporaries(const CoalescedBlockMatrixSkel& skel, const T* factor,
                                          T* sigmaHi, T* sigmaLo, int64_t loBegin, int64_t lump,
                                          dispenso::ThreadPool* pool) {
  const LumpColumn col = lumpColumn(skel, lump);
  const int64_t w = col.w, m = col.m;
  MatRMaj<T> lInv, b;
  inverseAndB(col, factor + skel.chainData[col.cBegin], factor + skel.chainData[col.c0], lInv, b,
              pool);
  const MatRMaj<T> lInvT = lInv.transpose();
  const int64_t numDiagTiles = numTiles(w, kDiagTile);

  MatRMaj<T> xHi(m, w), xLo(m, w), bT;
  if (m > 0) {
    bT = b.transpose();
    MatRMaj<T> sHi(m, m), sLo(m, m);
    const T* const sigmas[2] = {sigmaHi, sigmaLo};
    const int64_t dataBegins[2] = {0, loBegin};
    MatRMaj<T>* outs[2] = {&sHi, &sLo};
    gatherRowRow<T, 2>(skel, col, sigmas, dataBegins, outs, pool);
    forEach(pool, 0, numTiles(m, kRowTile) * numDiagTiles, [&](int64_t t) {
      int64_t r0 = (t / numDiagTiles) * kRowTile;
      int64_t j0 = (t % numDiagTiles) * kDiagTile;
      dot2Gemm<T>(min(kRowTile, m - r0), min(kDiagTile, w - j0), m, T(-1), sHi.data() + r0 * m,
                  sLo.data() + r0 * m, m, b.data() + j0, nullptr, w, xHi.data() + r0 * w + j0,
                  xLo.data() + r0 * w + j0, w);
    });
  }

  // lower tiles (I >= J) of S_JJ = L_JJ^-T L_JJ^-1 - B^T X; rows of L_JJ^-1 above I's first
  // column are zero
  MatRMaj<T> jjHi(w, w), jjLo(w, w);
  forEach(pool, 0, numDiagTiles * (numDiagTiles + 1) / 2, [&](int64_t t) {
    auto [ti, tj] = lowerTile(t);
    int64_t i0 = ti * kDiagTile, j0 = tj * kDiagTile;
    int64_t ni = min(kDiagTile, w - i0), nj = min(kDiagTile, w - j0);
    MatRMaj<T> inv0(ni, nj), inv1(ni, nj);
    dot2Gemm<T>(ni, nj, w - i0, T(1), lInvT.data() + i0 * w + i0, nullptr, w,
                lInv.data() + i0 * w + j0, nullptr, w, inv0.data(), inv1.data(), nj);
    MatRMaj<T> bx0 = MatRMaj<T>::Zero(ni, nj), bx1 = MatRMaj<T>::Zero(ni, nj);
    if (m > 0) {
      dot2Gemm<T>(ni, nj, m, T(-1), bT.data() + i0 * m, nullptr, m, xHi.data() + j0,
                  xLo.data() + j0, w, bx0.data(), bx1.data(), nj);
    }
    for (int64_t i = 0; i < ni; i++) {
      for (int64_t j = 0; j < nj; j++) {
        twoWordAdd(inv0(i, j), inv1(i, j), bx0(i, j), bx1(i, j), jjHi(i0 + i, j0 + j),
                   jjLo(i0 + i, j0 + j));
      }
    }
  });
  jjHi.template triangularView<Eigen::StrictlyUpper>() = jjHi.transpose();
  jjLo.template triangularView<Eigen::StrictlyUpper>() = jjLo.transpose();

  Eigen::Map<MatRMaj<T>>(sigmaHi + skel.chainData[col.cBegin], w, w) = jjHi;
  Eigen::Map<MatRMaj<T>>(sigmaLo + (skel.chainData[col.cBegin] - loBegin), w, w) = jjLo;
  if (m > 0) {
    Eigen::Map<MatRMaj<T>>(sigmaHi + skel.chainData[col.c0], m, w) = xHi;
    Eigen::Map<MatRMaj<T>>(sigmaLo + (skel.chainData[col.c0] - loBegin), m, w) = xLo;
  }
}

// invertLumpInPlace with S stored as hi + lo (see invertLumpCompensatedWithTemporaries): L_JJ^-1
// is formed in J's diagonal block of `sigmaHi`, and S_RJ and S_JJ are written straight into J's
// column of `sigmaHi` / `sigmaLo`.
template <typename T>
void invertLumpCompensatedInPlace(const CoalescedBlockMatrixSkel& skel, const T* factor, T* sigmaHi,
                                  T* sigmaLo, int64_t loBegin, int64_t lump,
                                  dispenso::ThreadPool* pool) {
  const LumpColumn col = lumpColumn(skel, lump);
  const int64_t w = col.w, m = col.m;
  const int64_t numDiagTiles = numTiles(w, kDiagTile);
  T* const diagHi = sigmaHi + skel.chainData[col.cBegin];
  T* const diagLo = sigmaLo + (skel.chainData[col.cBegin] - loBegin);
  invertDiagInPlace(factor + skel.chainData[col.cBegin], diagHi, w, pool);
  MatRMaj<T> b, bT;
  T* const xHi = sigmaHi + skel.chainData[col.c0];
  T* const xLo = sigmaLo + (skel.chainData[col.c0] - loBegin);
  if (m > 0) {
    computeB(col, diagHi, factor + skel.chainData[col.c0], b, pool);
    bT = b.transpose();
    MatRMaj<T> sHi(m, m), sLo(m, m);
    const T* const sigmas[2] = {sigmaHi, sigmaLo};
    const int64_t dataBegins[2] = {0, loBegin};
    MatRMaj<T>* outs[2] = {&sHi, &sLo};
    gatherRowRow<T, 2>(skel, col, sigmas, dataBegins, outs, pool);
    forEach(pool, 0, numTiles(m, kRowTile) * numDiagTiles, [&](int64_t t) {
      int64_t r0 = (t / numDiagTiles) * kRowTile;
      int64_t j0 = (t % numDiagTiles) * kDiagTile;
      dot2Gemm<T>(min(kRowTile, m - r0), min(kDiagTile, w - j0), m, T(-1), sHi.data() + r0 * m,
                  sLo.data() + r0 * m, m, b.data() + j0, nullptr, w, xHi + r0 * w + j0,
                  xLo + r0 * w + j0, w);
    });
  }

  // S_JJ = L_JJ^-T L_JJ^-1 - B^T X over L_JJ^-1, one block row at a time (see invertLumpInPlace)
  Eigen::Map<MatRMaj<T>> jjHi(diagHi, w, w);
  Eigen::Map<MatRMaj<T>> jjLo(diagLo, w, w);
  for (int64_t ti = 0; ti < numDiagTiles; ti++) {
    const int64_t i0 = ti * kDiagTile, ni = min(kDiagTile, w - i0);
    const MatRMaj<T> panel = lInvPanel(jjHi, i0, ni);
    const MatRMaj<T> panelT = panel.transpose();
    const vector<pair<int64_t, int64_t>> chunks = sumChunks(ti, w);
    const int64_t terms = chunks.size() + (m > 0 ? 1 : 0);
    vector<MatRMaj<T>> partHi((ti + 1) * terms), partLo((ti + 1) * terms);
    forEach(pool, 0, partHi.size(), [&](int64_t t) {
      const int64_t tj = t / terms, c = t % terms;
      const int64_t j0 = tj * kDiagTile, nj = min(kDiagTile, w - j0);
      partHi[t].resize(ni, nj);
      partLo[t].resize(ni, nj);
      if (c == (int64_t)chunks.size()) {
        dot2Gemm<T>(ni, nj, m, T(-1), bT.data() + i0 * m, nullptr, m, xHi + j0, xLo + j0, w,
                    partHi[t].data(), partLo[t].data(), nj);
        return;
      }
      const auto [k0, k1] = chunks[c];
      const T* const colJ = tj == ti ? panel.data() + k0 * ni : diagHi + (i0 + k0) * w + j0;
      dot2Gemm<T>(ni, nj, k1 - k0, T(1), panelT.data() + k0, nullptr, w - i0, colJ, nullptr,
                  tj == ti ? ni : w, partHi[t].data(), partLo[t].data(), nj);
    });
    forEach(pool, 0, ti + 1, [&](int64_t tj) {
      const int64_t j0 = tj * kDiagTile, nj = min(kDiagTile, w - j0);
      MatRMaj<T> hi = partHi[tj * terms], lo = partLo[tj * terms];
      for (int64_t c = 1; c < terms; c++) {
        const MatRMaj<T>& h = partHi[tj * terms + c];
        const MatRMaj<T>& l = partLo[tj * terms + c];
        for (int64_t i = 0; i < ni; i++) {
          for (int64_t j = 0; j < nj; j++) {
            twoWordAdd(hi(i, j), lo(i, j), h(i, j), l(i, j), hi(i, j), lo(i, j));
          }
        }
      }
      jjHi.block(i0, j0, ni, nj) = hi;
      jjLo.block(i0, j0, ni, nj) = lo;
    });
  }
  jjHi.template triangularView<Eigen::StrictlyUpper>() = jjHi.transpose();
  jjLo.template triangularView<Eigen::StrictlyUpper>() = jjLo.transpose();
}

}  // namespace

bool Solver::isInFactorPattern(int64_t paramA, int64_t paramB) const {
  BASPACHO_CHECK_GE(min(paramA, paramB), 0);
  BASPACHO_CHECK_LT(max(paramA, paramB), (int64_t)permutation.size());
  int64_t lo = min(permutation[paramA], permutation[paramB]);
  int64_t hi = max(permutation[paramA], permutation[paramB]);
  int64_t lump = factorSkel.spanToLump[lo];
  auto begin = factorSkel.chainRowSpan.begin() + factorSkel.chainColPtr[lump];
  auto end = factorSkel.chainRowSpan.begin() + factorSkel.chainColPtr[lump + 1];
  return binary_search(begin, end, hi);
}

template <typename T>
SelectedInverseStats Solver::selectedInverse(const T* factorData, T* sigmaData,
                                             const SelectedInverseOptions& options) const {
  BASPACHO_CHECK(dynamic_cast<const CpuBaseSymbolicCtx*>(symCtx.get()) != nullptr);
  BASPACHO_CHECK_EQ(canFactorUpTo, factorSkel.numSpans());
  const CoalescedBlockMatrixSkel& skel = factorSkel;
  const int64_t numLumps = skel.numLumps();
  SelectedInverseStats stats;
  stats.numLumps = numLumps;

  // ancestor closure of the targets: a lump needs every lump of its rows below the diagonal
  vector<char> needed(numLumps, options.targetParams.empty() ? 1 : 0);
  for (int64_t param : options.targetParams) {
    BASPACHO_CHECK_GE(param, 0);
    BASPACHO_CHECK_LT(param, (int64_t)permutation.size());
    needed[skel.spanToLump[permutation[param]]] = 1;
  }
  for (int64_t l = 0; l < numLumps; l++) {
    if (needed[l]) {
      for (int64_t c = lumpColumn(skel, l).c0; c < skel.chainColPtr[l + 1]; c++) {
        needed[skel.spanToLump[skel.chainRowSpan[c]]] = 1;
      }
    }
  }

  // A lump set aside by a checked factorization has no inverse block to compute: its diagonal
  // block is zero, and inverting it would only produce garbage. Reject it before writing any of
  // the output (which may be the factor itself). Lumps outside the computed closure do not
  // matter: the factor of the other lumps is already the one of the system with the set-aside
  // parameters held fixed, so their blocks are the inverse blocks of that system.
  for (int64_t l = 0; l < numLumps; l++) {
    if (needed[l] && isSetAside(factorData + skel.chainData[skel.chainColPtr[l]])) {
      throw std::runtime_error("selectedInverse: lump " + to_string(l) +
                               " was set aside by a checked factorization (see factorReport)");
    }
  }

  // level = 1 + max level of the lumps it reads (roots are level 0)
  vector<int64_t> level(numLumps, -1);
  int64_t maxLevel = -1;
  int64_t firstLump = numLumps;
  for (int64_t l = numLumps - 1; l >= 0; l--) {
    if (!needed[l]) {
      continue;
    }
    const LumpColumn col = lumpColumn(skel, l);
    int64_t lev = 0;
    for (int64_t c = col.c0; c < col.cEnd; c++) {
      lev = max(lev, level[skel.spanToLump[skel.chainRowSpan[c]]] + 1);
    }
    level[l] = lev;
    maxLevel = max(maxLevel, lev);
    firstLump = l;
    stats.numLumpsInverted++;
    stats.maxRowsBelowDiagonal = max(stats.maxRowsBelowDiagonal, col.m);
  }
  stats.numLevels = maxLevel + 1;
  if (stats.numLumpsInverted == 0) {
    return stats;
  }

  // lo parts, for the data range of the computed lumps: the factor data from `dataBegin`
  const int64_t dataBegin = skel.chainData[skel.chainColPtr[firstLump]];
  vector<T> loStorage;
  T* sigmaLo = nullptr;
  if (options.compensated) {
    loStorage.resize(skel.dataSize() - dataBegin);
    sigmaLo = loStorage.data();
  }

  vector<int64_t> levelPtr(maxLevel + 2, 0);
  for (int64_t l = 0; l < numLumps; l++) {
    if (level[l] >= 0) {
      levelPtr[level[l] + 1]++;
    }
  }
  for (int64_t i = 0; i <= maxLevel; i++) {
    levelPtr[i + 1] += levelPtr[i];
  }
  vector<int64_t> lumpsByLevel(levelPtr.back());
  {
    vector<int64_t> pos(levelPtr.begin(), levelPtr.end() - 1);
    for (int64_t l = 0; l < numLumps; l++) {
      if (level[l] >= 0) {
        lumpsByLevel[pos[level[l]]++] = l;
      }
    }
  }

  auto invert = [&](int64_t l, dispenso::ThreadPool* pool) {
    const bool inPlace = lumpColumn(skel, l).w >= options.inPlaceMinWidth;
    if (sigmaLo != nullptr) {
      (inPlace ? invertLumpCompensatedInPlace<T>
               : invertLumpCompensatedWithTemporaries<T>)(skel, factorData, sigmaData, sigmaLo,
                                                          dataBegin, l, pool);
    } else {
      (inPlace ? invertLumpInPlace<T> : invertLumpWithTemporaries<T>)(skel, factorData, sigmaData,
                                                                      l, pool);
    }
  };

  unique_ptr<dispenso::ThreadPool> pool;
  if (options.numThreads > 1) {
    pool = make_unique<dispenso::ThreadPool>(options.numThreads);
  }
  // Lumps of a level are independent. Small ones run one per task; large ones run one after the
  // other with their tiles spread over the pool (a parallel loop nested in a pool task would run
  // almost serially).
  vector<int64_t> smallLumps, largeLumps;
  for (int64_t lev = 0; lev <= maxLevel; lev++) {
    smallLumps.clear();
    largeLumps.clear();
    for (int64_t i = levelPtr[lev]; i < levelPtr[lev + 1]; i++) {
      int64_t l = lumpsByLevel[i];
      const LumpColumn col = lumpColumn(skel, l);
      double w = col.w, m = col.m;
      double work = w * w * w / 3 + m * w * w + m * m * w;
      (work > kLargeLumpWork ? largeLumps : smallLumps).push_back(l);
    }
    forEach(pool.get(), 0, smallLumps.size(), [&](int64_t i) { invert(smallLumps[i], nullptr); });
    stats.numLargeLumps += largeLumps.size();
    for (int64_t l : largeLumps) {
      invert(l, pool.get());
    }
  }
  return stats;
}

template SelectedInverseStats Solver::selectedInverse<double>(
    const double* factorData, double* sigmaData, const SelectedInverseOptions& options) const;
template SelectedInverseStats Solver::selectedInverse<float>(
    const float* factorData, float* sigmaData, const SelectedInverseOptions& options) const;

}  // end namespace BaSpaCho
