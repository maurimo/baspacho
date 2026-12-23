Unreleased (maurimo/baspacho, November 2026)

### ROCm backend (AMD GPUs, float and double)
- New `BackendRocm` (`-DBASPACHO_USE_ROCM=1`, instead of CUDA): the sources of the CUDA backend compiled as
  HIP with the ROCm compiler, on hipBLAS and hipSOLVER (`CudaToHip.h`, based on the HIP port by Jeff Daily,
  AMD), with all the operations of the CUDA backend: sparse elimination, batching, partial factorization
  and solves, checked factorization. Data in device memory (`RocmDefs.h`, `DevMirror`)
- `BackendAuto`/`detectBestBackend()` pick it when an AMD GPU is available (CUDA > ROCm > Metal > CPU)
- Blocks which are not positive definite are filled with NaN as on CUDA (rocSOLVER leaves finite values)
- The tests and benchmarks of the CUDA backend run on the device backend of the build (suites `Cuda*` or
  `Rocm*`, `bench` solvers `3_BaSpaCho_ROCm`..., `InitBench -rocm`); new `CudaSolver`/`RocmSolver` tests of
  the backend through `createSolver`
- Default computation models fitted on a Radeon 8060S (Strix Halo): `model_Rocm102_Radeon8060S` where the
  host computes the small operations (see below; `AnalysisAuto` is Fast there), and
  `model_Rocm102_Radeon8060S_device` for the device alone. Measurements in
  [doc/analysis.md](doc/analysis.md): over a suite of 39 problems the factorization takes 0.79x the time of
  the CPU backend with 16 threads in double precision and 0.68x in single (3.4x and 1.8x with the device
  alone on rocSOLVER/rocBLAS)
- CI workflow `rocm.yml`: builds with ROCm 6.4, 7.2 and 10.2 for several GPU architectures
- Dense operations of the factorization selected by size (`RocmDense.h`, sizes in `RocmOptions.h`):
  - on GPUs which share the memory of the system (integrated, detected at startup:
    `RocmOptions::hostMemory`) the small Cholesky, triangular solves, products and assembles, of the
    factorization and of the solve, are computed by the host in place, with its BLAS/LAPACK (Eigen in a
    build without BLAS), instead of GPU operations with a fixed cost of tens of microseconds each
  - recursive Cholesky and triangular solve on the GPU for the large blocks, with almost all the work in
    matrix products (2.5x faster than rocSOLVER's `potrf` at n = 8192 on the Radeon 8060S, where
    rocSOLVER is no faster than the CPU at any size)
  - products by hipBLASLt (optional dependency, `-DBASPACHO_USE_HIPBLASLT`) where it is faster than
    hipBLAS/rocBLAS: in single precision on gfx1151, 6-7 TFlop/s against 2-2.5
  - `rocmOptions()` and the environment variables `BASPACHO_ROCM_HOST_MEMORY`, `BASPACHO_ROCM_HIPBLASLT`,
    `BASPACHO_ROCM_TUNING` change the selection; new benchmark `rocm_dense_bench` (each implementation by
    size; `-tune` finds the host/device crossovers of a machine) and tests `RocmDense.*` (all of them
    against Eigen)
- `InitBench -float`: factorization and solve in single precision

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
- CPU sparse elimination with work proportional to the blocks of each range: its setup, `factor` and `solve`
  visited all the remaining rows of the matrix for every range. On a trajectory with 137k poses and 863 ranges
  `createSolver` 0.39s -> 0.14s, `factor` 0.30s -> 0.03s, `solve` 0.17s -> 0.025s. Ranges with little data are
  processed by one thread, and the routine eliminating a row is chosen per row instead of per range: pose graphs
  factor up to 1.6x faster with one thread (g2o city10000 24ms -> 15ms). On 72 problems (geometric means):
  `factor` 0.94x the time with one thread, with no problem more than 5% slower
- Fixed: the CPU sparse elimination of rows with few blocks read past the end of the eliminated column (results
  unaffected, but a data race with other threads, and possibly past the end of the matrix data)
- `AnalysisFast`: the two descents of the merge search run concurrently (`createSolver` 0.91x the time with 16
  threads, 0.98x with one), with the same supernodes

### Symbolic analysis and computation models
- `Settings::analysis`: how the parameters are merged into supernodes (see [doc/analysis.md](doc/analysis.md)).
  Measured on a Ryzen 7 3700X and an RTX 2080 Ti (72 problems, geometric means relative to the previous
  version):
  - `AnalysisFast`, the default on the CPU backends: elimination tree and column counts in O(nnz(A)) without the
    structure of the factor, merges by steepest descent on the factorization time estimated by the computation
    model, with the exact cost of the operations `factor` issues. Factorization 0.90x the time with one thread
    (range 0.28-1.03) and 0.83x with 16 threads (range 0.46-1.20), analysis 0.98x and 1.11x
  - `AnalysisRelaxed`: relaxed amalgamation, no model. Analysis 0.55x the time; factorization 0.92x with one
    thread, but 1.00x with 16 threads (up to 1.9x) and 1.06x on CUDA
  - `AnalysisExact`: the previous analysis, still the default on the GPU backends and with a model having
    negative coefficients. With the new models its factorization takes 0.93x the time (CPU and CUDA)
- New default computation models, fitted with non-negative coefficients on a Ryzen 7 3700X with one thread
  (`model_OpenBlas_Ryzen7_3700X`) and with 16 threads (`model_OpenBlas_Ryzen7_3700X_16t`), and on an RTX 2080 Ti
  (`model_Cuda135_2080Ti`); `defaultComputationModel(backend, numThreads)` selects the one used when
  `Settings::computationModel` is not set. The previous defaults (`model_OpenBlas_i7_1185g7`,
  `model_Cuda117_2080Ti`) predict negative times for large operations and are kept only to reproduce the
  previous analysis. `model_Metal_CI_paravirtual` for `BackendMetal` (fitted by `MetalComputationModelTest` in CI)
- `Settings::bottomPermutation`: a given elimination order instead of AMD (eg. a band ordered in time)
- `Solver::estimatedFactorTime`/`estimateFactorTime`: factorization time estimated by a computation model,
  without allocating the factor
- Model fitting in the library (`ComputationModelSamples`, `fitComputationModel`: iteratively reweighted
  non-negative least squares, reproducing the total time of each operation), `FitModel` tool,
  `InitBench -collect`; models get a per-element assembly term (`asmblElemParam`)
- `GenProblem`: synthetic block problems resembling real ones (grids, tori, rings, disks, kNN meshes, bundle
  adjustment, pose graphs, power-law, banded) with variable block sizes, random near/far connections and hubs,
  and random suites of them; `InitBench` reads them (`-gen`, `-blk`) and compares analyses by modelled
  factorization time (`-model`)

### Fixes and behavior changes
- The CPU backends use `AnalysisFast` by default, and all the backends new computation models, so the
  supernodes differ from previous versions; `AnalysisExact` with `model_OpenBlas_i7_1185g7` (or
  `model_Cuda117_2080Ti`) as `Settings::computationModel` restores the previous analysis
- CUDA: the factorization no longer copies an array with one entry per parameter from the host for every
  supernode (quadratic in the problem size): 1.1-1.8x faster on a 2080 Ti, the more the larger the problem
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
