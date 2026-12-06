Unreleased (maurimo/baspacho, November 2026)

### Metal backend (Apple Silicon GPUs, float)
- New `BackendMetal`, based on facebookresearch/baspacho#6 by Rob Taylor: sparse elimination, assembly,
  dense Cholesky, triangular solves and products (Metal Performance Shaders for large ones) on the GPU,
  data in `MetalMirror` buffers; the shader library is embedded in the library
- Solves by levels of the elimination tree (3d grid solve ~1.7x faster than lump by lump on the CI runners)
- Thread-safe across independent solvers; GPU errors thrown from the `Solver` calls
- `BackendAuto`/`detectBestBackend()` check at runtime that a CUDA/Metal device is available
- The analysis uses the computation model of the backend `BackendAuto` resolves to (it used the CPU one)

### Performance
- `createSolver` (symbolic analysis) 1.5-3x faster with an identical factor structure; `InitBench` tool
- Elimination fill of the sparse elimination ranges computed per point (bitmap of row pairs when there are few
  rows, eg. BA cameras)

### Symbolic analysis and computation models
- `Settings::analysis`: how the parameters are merged into supernodes (see [doc/analysis.md](doc/analysis.md)).
  Measured on a CPU (single thread, 37-39 problems, geometric means relative to the previous analysis):
  - `AnalysisFast`, the default on the CPU backends: elimination tree and column counts in O(nnz(A)) without the
    structure of the factor, merges by steepest descent on the factorization time estimated by the computation
    model, with the exact cost of the operations `factor` issues. With the default models, analysis 0.80x the
    time (range 0.08-2.2x) and factorization 0.96x (range 0.50-1.30)
  - `AnalysisRelaxed`: relaxed amalgamation, no model. Analysis 0.45x the time, factorization 0.95x on average
    but up to 1.78x slower on large BA problems
  - `AnalysisExact`: the previous analysis, still the default on the GPU backends and with a model having
    negative coefficients
- `Settings::bottomPermutation`: a given elimination order instead of AMD (eg. a band ordered in time)
- `Solver::estimatedFactorTime`/`estimateFactorTime`: factorization time estimated by a computation model,
  without allocating the factor
- Model fitting in the library (`ComputationModelSamples`, `fitComputationModel`: non-negative least squares),
  `FitModel` tool, `InitBench -collect`; models get a per-element assembly term (`asmblElemParam`)
- New models: `model_Metal_CI_paravirtual` for `BackendMetal` (fitted by `MetalComputationModelTest` in CI),
  `model_OpenBlas_i7_1185g7_nonneg` and `model_Cuda117_2080Ti_bounded` (non-negative coefficients, for Fast)
- `InitBench`: synthetic problems (`-gen`), analyses compared by modelled factorization time (`-model`)

### Fixes and behavior changes
- The CPU backends use `AnalysisFast` by default, so the supernodes differ from previous versions;
  `AnalysisExact` restores the previous analysis
- `bench -Z` writes the operation timings to `stats_<config>.txt` (read by `FitModel`) instead of one csv file
  per operation; the `opt_comp_model` example is removed (replaced by `FitModel`)
- A block that is not positive definite gives NaN in the factor on every backend (CPU backends left
  finite values)
- `Settings::numThreads` is honored by the analysis (no thread pool with 1 thread)
- Statistics are fully opt-in (`enableStats`), `resetStats` clears all of them
- CUDA: errors are thrown instead of `abort()`; empty batches are no-ops; no leaks on failed initialization
- Sparse elimination ranges are validated; `extractRightBottom` fixed on non lower-triangular input
- CMake: bundling works with GNU ar, versioned llvm-ar and Apple libtool and tracks its inputs; re-configuring
  an existing build keeps the gtest targets

### CI
- GitHub Actions: CPU tests on Linux and macOS, CUDA compile checks, Metal tests on the macOS runners

1.0 (August 07, 2022)

### BaSpaCho initial release
