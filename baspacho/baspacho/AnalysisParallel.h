/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <dispenso/parallel_for.h>
#include <algorithm>
#include <cstdint>
#include <exception>

namespace BaSpaCho {

// Parallelism of the symbolic analysis (createSolver and the structure computations it runs):
// at most `analysisThreads()` threads. createSolver sets it to Settings::numThreads for its
// duration (AnalysisThreadsScope), outside of it the analysis is serial. With 1 thread the
// analysis never touches dispenso's global thread pool, which would start one thread per core.
inline thread_local int64_t analysisThreadsValue = 1;

inline int64_t analysisThreads() { return analysisThreadsValue; }

struct AnalysisThreadsScope {
  explicit AnalysisThreadsScope(int64_t numThreads) : prev(analysisThreadsValue) {
    analysisThreadsValue = std::max<int64_t>(numThreads, 1);
  }
  ~AnalysisThreadsScope() { analysisThreadsValue = prev; }
  AnalysisThreadsScope(const AnalysisThreadsScope&) = delete;
  AnalysisThreadsScope& operator=(const AnalysisThreadsScope&) = delete;
  int64_t prev;
};

// Calls f(chunkBegin, chunkEnd) on chunks of [begin, end) of up to `chunk` items, in parallel if
// allowed by analysisThreads() and if there are at least 2 chunks, else serially in order
template <typename F>
void analysisParallelFor(int64_t begin, int64_t end, int64_t chunk, F&& f) {
  int64_t numChunks = (end - begin + chunk - 1) / chunk;
  int64_t numThreads = analysisThreads();
  if (numThreads <= 1 || numChunks <= 1) {
    for (int64_t b = begin; b < end; b += chunk) {
      f(b, std::min(end, b + chunk));
    }
    return;
  }
  dispenso::ParForOptions options;
  options.maxThreads = (uint32_t)std::min<int64_t>(numThreads, 1 << 30);
  dispenso::parallel_for(dispenso::makeChunkedRange(begin, end, chunk), std::forward<F>(f),
                         options);
}

// Calls f(0), ..., f(n - 1), each in its own task if allowed by analysisThreads(), else serially
// in order. For few long tasks: parallel_for with as many chunks as items runs two items serially
// (and n items on n - 1 threads)
template <typename F>
void analysisParallelTasks(int64_t n, F&& f) {
  if (analysisThreads() <= 1 || n <= 1) {
    for (int64_t i = 0; i < n; i++) {
      f(i);
    }
    return;
  }
  dispenso::TaskSet taskSet(dispenso::globalThreadPool());
  for (int64_t i = 1; i < n; i++) {
    taskSet.schedule([&f, i]() { f(i); });
  }
  // the first exception is rethrown once all the tasks are over (the tasks use f, and a second
  // exception thrown by the destructor of the task set while unwinding would terminate)
  std::exception_ptr error;
  try {
    f(0);
  } catch (...) {
    error = std::current_exception();
  }
  try {
    taskSet.wait();
  } catch (...) {
    if (!error) {
      error = std::current_exception();
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

}  // end namespace BaSpaCho
