<p align="center">
    <a href="https://github.com/maurimo/baspacho/actions/workflows/ci.yml">
        <img src="https://github.com/maurimo/baspacho/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI" height="20">
    </a>
    <a href="https://github.com/maurimo/baspacho/actions/workflows/metal.yml">
        <img src="https://github.com/maurimo/baspacho/actions/workflows/metal.yml/badge.svg?branch=main" alt="Metal" height="20">
    </a>
    <a href="https://github.com/maurimo/baspacho/actions/workflows/rocm.yml">
        <img src="https://github.com/maurimo/baspacho/actions/workflows/rocm.yml/badge.svg?branch=main" alt="ROCm" height="20">
    </a>
    <a href="https://github.com/facebookresearch/baspacho/blob/main/LICENSE">
        <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License" height="20">
    </a>
    <a href="https://isocpp.org/">
        <img src="https://img.shields.io/badge/C++-17-blue.svg" alt="C++" height="20">
    </a>
    <a href="https://github.com/pre-commit/pre-commit">
        <img src="https://img.shields.io/badge/pre--commit-enabled-green?logo=pre-commit&logoColor=white" alt="pre-commit" height="20">
    </a>
    <a href="https://github.com/facebookresearch/baspacho/blob/main/CONTRIBUTING.md">
        <img src="https://img.shields.io/badge/PRs-welcome-green.svg" alt="PRs" height="20">
    </a>
</p>

# BaSpaCho

BaSpaCho (**Ba**tched **Spa**rse **Cho**lesky) is a state of the art direct solver for symmetric
positive-definite sparse matrices.
It uses supernodal Cholesky decomposition to achieve state of the art performance, turning
portions of the sparse matrix into dense blocks and invoking high-performance BLAS/lapack
libraries. It is designed with optimization libraries for Levenberg-Marquardt in mind, and aims
at reducing part of the complexity offering the best tool for the job.
Compared to the library currently considered state of the art (CHOLMOD from SuiteSparse) it
supports:
* **GPU acceleration with CUDA, ROCm and Metal,** supporting NVIDIA GPUs (CUDA), AMD GPUs (ROCm)
and Apple Silicon (Metal). CUDA and ROCm support batching for differentiable optimization in
Theseus library.
* **parallel elimination of independent sparse small elimination nodes,** essentially
the operation done via "Schur-elimination trick" in mathematical optimization libraries such as Ceres.
This is a workaround to the supernodal algorithm being a bad fit for the problem structure, so the
solver is fed a partially computed decomposition. The Schur-elimination trick and Cholesky decomposition
are essentially the same thing, and it makes sense to have a solver library detect (or being hinted)
the cases where the supernodal algorithm would not perform well, so that a different strategy can be used.
* **Block-structured matrix data types,** and facilities for working with them, such as matrix-vector
multiplication for the benefit of iterative methods such as preconditioned conjugate gradient.
* **Partial factor/solve,** allowing to easily compute marginal probability distributions, and allowing
mixed solvers to use an iterative method on the result of a partial Cholesky factorization.
* **Checked factorization,** which sets aside the parameters of a sparse elimination set that can't be
eliminated (eg. degenerate points in bundle adjustment) instead of failing, and reports them.

## Requirements:

* BLAS (ATLAS/OpenBLAS/MKL, see below)

Libraries fetched automatical by build:
* gtest
* Eigen
* dispenso, for multithreading
* Sophus (only used in BA demo)

Optional libraries:
* CUDA toolkit (tested with CUDA 10.2/11.7), for NVIDIA GPU support. Disable with `-DBASPACHO_USE_CUBLAS=0`.
* ROCm (HIP, hipBLAS, hipSOLVER, optionally hipBLASLt; tested with ROCm 10.2), for AMD GPU
support. Enable with `-DBASPACHO_USE_ROCM=1` (and `-DBASPACHO_USE_CUBLAS=0`).
* Metal (macOS only), for Apple Silicon GPU support. Enable with `-DBASPACHO_USE_METAL=1`.
* AMD, from SuiteSparse, can be used instead of Eigen for block reordering algorithm.
* CHOLMOD, from SuiteSparse, used in benchmark as a reference for performance of sparse solvers.

## Configure and Install

Configuring with system blas (eg OpenBLAS):
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```
Configuring with MKL:
```
. /opt/intel/oneapi/setvars.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=Intel10_64lp
```
Compiling and testing:
```
cmake --build build -- -j16 && ctest --test-dir build
```
Benchmarking all configurations (using CHOLMOD as baseline):
```
build/baspacho/benchmarking/bench -B 1_CHOLMOD
```
Benchmarking on a problem from [Bundle Adjustment in the Large](https://grail.cs.washington.edu/projects/bal/)
```
build/baspacho/benchmarking/BAL_bench -i ~/BAL/problem-871-527480-pre.txt
```
Show tests:
```
ctest --test-dir build --show-only
```

### CUDA
CUDA is enabled by default with BASPACHO_USE_CUBLAS option (on by default), add
`-DBASPACHO_USE_CUBLAS=0` to disable in build.
May have to add `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` to allow build
to find the cuda compiler.
The CUDA architectures can be specified with e.g. `-DBASPACHO_CUDA_ARCHS="60;70;75"`,
which also supports the options 'detect' (default) which detects the installed GPU arch,
and 'torch' which fills in the architectures supported by PyTorch and >=60 (see below).

### ROCm (AMD GPUs)
The ROCm backend (`BackendRocm`) runs on AMD GPUs, in single and double precision, with the same
operations as the CUDA backend (batching included). It is built from the sources of the CUDA
backend, compiled as HIP by the ROCm compiler and calling hipBLAS and hipSOLVER: a build has
either CUDA or ROCm, not both.
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASPACHO_USE_CUBLAS=0 -DBASPACHO_USE_ROCM=1
```
ROCm is looked for in `ROCM_PATH` (CMake or environment variable, `/opt/rocm` if not set), and
its clang is used as HIP compiler unless `CMAKE_HIP_COMPILER` is set.
The GPU architectures can be specified with e.g. `-DBASPACHO_ROCM_ARCHS="gfx1100;gfx1151"`; the
default 'detect' builds for the GPUs installed in the machine.

Data is passed in device memory, as with CUDA, eg. with `DevMirror`:
```cpp
#include "baspacho/baspacho/RocmDefs.h"
...
Settings settings;
settings.backend = BackendRocm;
SolverPtr solver = createSolver(settings, paramSize, structure);

DevMirror<double> dataGpu(data);  // copies the host vector to the GPU
solver->factor(dataGpu.ptr);

DevMirror<double> rhsGpu(rhs);
solver->solve(dataGpu.ptr, rhsGpu.ptr, solver->order(), /* nRHS = */ 1);
rhsGpu.get(rhs);  // copies the solution back
```
The tests and benchmarks of the CUDA backend run on the ROCm backend in a ROCm build (test
suites `Rocm*`, `ctest --test-dir build -R Rocm`; `bench` solvers `3_BaSpaCho_ROCm`...).

**Dense operations by size, and integrated GPUs.** The Cholesky of a block, the triangular solves
and the products, of the factorization and of the solve, each use the implementation which is
the fastest for their size (`RocmDense.h`):
* on the GPUs which share the memory of the system (eg. the Radeon 8060S of the Ryzen AI Max
  "Strix Halo"), the host reads and writes device memory: the small operations are computed by the
  BLAS/LAPACK of the host (by Eigen in a build without BLAS), in place and without copies. A GPU
  operation has a fixed cost of tens of microseconds, the time of the whole operation on the CPU
  for the small blocks which are most of a sparse factorization. This is detected when the first
  solver is created (`RocmOptions::hostMemory`);
* large blocks are factored on the GPU by a recursive Cholesky, where almost all the work is in
  matrix products;
* the products are computed by hipBLASLt (if ROCm has it) where it is faster than hipBLAS: 3x in
  single precision on the Radeon 8060S, 6-7 TFlop/s.

On that chip (measured over 39 problems) the factorization takes 0.68x the time of the CPU
backend with 16 threads in single precision and 0.79x in double, where it took 1.8x and 3.4x
with all the operations on the GPU.

The sizes at which the implementation changes are in `RocmOptions`
(`baspacho/baspacho/RocmOptions.h`, set with `rocmOptions()` before creating a solver, or with
the environment variables `BASPACHO_ROCM_HOST_MEMORY`, `BASPACHO_ROCM_HIPBLASLT` and
`BASPACHO_ROCM_TUNING`). The defaults were measured on a Radeon 8060S: on another machine,
`build/baspacho/benchmarking/rocm_dense_bench` measures each implementation by size, and
`rocm_dense_bench -tune` finds the sizes up to which the host is the faster and prints them as a
value of `BASPACHO_ROCM_TUNING`. These sizes are not part of the computation model (which
estimates the times of the operations, for the symbolic analysis, whatever computes them): a
model is fitted after them, with them set. Measurements and the comparison with the CPU are in
[doc/analysis.md](doc/analysis.md).

### Metal (Apple Silicon)
Metal support is available for macOS with Apple Silicon (M1/M2/M3/M4). To enable:
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASPACHO_USE_CUBLAS=0 -DBASPACHO_USE_METAL=1 -DBLA_VENDOR=Apple
```

**Important: The Metal backend only supports single-precision (float) operations.**
Apple Silicon GPUs lack native double-precision FP64 support. Attempting to use
double precision with the Metal backend will result in a runtime error. For double
precision, use the CPU backend (`BackendFast`) or CUDA (`BackendCuda`).

All the numeric work runs on the GPU: custom Metal compute kernels (sparse elimination,
assembly, dense Cholesky, triangular solves) and Metal Performance Shaders for the large dense
products. The shader library is embedded in the BaSpaCho library. Data is passed in Metal
buffers, eg. with `MetalMirror`:
```cpp
#include "baspacho/baspacho/MetalDefs.h"
#include "baspacho/baspacho/Solver.h"

Settings settings;
settings.backend = BackendMetal;
SolverPtr solver = createSolver(settings, paramSize, structure);

std::vector<float> data(solver->dataSize());  // fill with the matrix (see solver->accessor())
MetalMirror<float> dataGpu(data);
solver->factor(dataGpu.ptr());
std::vector<float> rhs(solver->order());  // fill with the right hand side
MetalMirror<float> rhsGpu(rhs);
solver->solve(dataGpu.ptr(), rhsGpu.ptr(), solver->order(), /* nRHS = */ 1);
rhsGpu.get(rhs);  // waits for the GPU and copies the solution back
```
GPU errors are reported by throwing `std::runtime_error` from the solver call.

The triangular solves process the lumps (supernodes) level by level of the elimination tree, with
one threadgroup per lump of a level and a few dispatches per level (large lumps use multi-threadgroup
tiled kernels), instead of a few dependent dispatches per lump.

### Backend Selection
The backend is chosen explicitly with `Settings::backend` (recommended): it determines the
scalar types that can be used (Metal: float only) and where the data must live (host memory for
`BackendFast`/`BackendRef`, device memory for `BackendCuda` and `BackendRocm`, Metal buffers for
`BackendMetal`).

`BackendAuto` picks the first backend, in the order CUDA > ROCm > Metal > CPU (BLAS), that is compiled
in and has a device available at runtime. Since the data must be allocated accordingly, query
it first with `detectBestBackend()`:
```cpp
BackendType backend = detectBestBackend();  // BackendCuda, BackendRocm, BackendMetal or BackendFast
Settings settings;
settings.backend = backend;
SolverPtr solver = createSolver(settings, paramSize, structure);
// allocate the data for `backend` (eg. MetalMirror<float> for BackendMetal)
```

### BLAS
The library used is specified in the CMake variable BLA_VENDOR,
a few possibilities are:
* ATLAS
* OpenBLAS
* Intel10_64{i}lp{_seq}
(if 'i' indices are 64bits, if '_seq' sequential ie single thread)
Blas is enabled by default with BASPACHO_USE_BLAS option (on by default), add
`-DBASPACHO_USE_BLAS=0` to disable in build.
Use BLA_STATIC to link statically to BLAS.

For the full list check CMake docs at:
https://cmake.org/cmake/help/latest/module/FindBLAS.html#blas-lapack-vendors

### Reordering algorithm Approximate Minimum Degree (AMD)
BaSpaCho can use either the implementation in Eigen of AMD (by default), or the version in library
AMD as part of SuiteSparse. Add `-DBASPACHO_USE_SUITESPARSE_AMD=1` to the build step to use the
implementation in SuiteSparse instead of Eigen.

## Symbolic analysis and computation models
The symbolic analysis (`createSolver`) groups the parameters into supernodes choosing the merges
that minimize the factorization time estimated by a computation model of the dense operations.
The default models were fitted on a desktop CPU (with one and with 16 threads), on a CUDA GPU and
on an integrated AMD GPU (ROCm).
The trade-offs change with the architecture, the BLAS library and the number of threads, so
for the best results a model should be fitted on the target machine. How the analyses work, how
the model is used, and how to fit one (`InitBench -collect`, `FitModel`) is explained in
[doc/analysis.md](doc/analysis.md).

## Benchmarking
Here is a description of the benchmarking tools provided.

### `bench`
The tool `build/baspacho/benchmarking/bench` can be used to compare the speed of different configurations
on a varied set of synthetic problems. For instance if CHOLMOD is installed you can use it a reference
sparse solver to compare to, and the following compares the most time-consuming operation `factor` using
CHOLMOD as baseline:
```
build/baspacho/benchmarking/bench -B 1_CHOLMOD
```
(other operations are `analysis` and `solve-X` where X can be any number of right-hand sides).
Running  with `-h` gives a view of all operations, solvers and problems available
(and arguments accepting regular expressions in order to test a subselection of solvers/problems).
With `-Z` the timings of the factor operations are saved to files `stats_<config>.txt` (eg.
`stats_cpu_f64.txt`), which `FitModel` can fit a computation model to (see
[doc/analysis.md](doc/analysis.md)).

### `InitBench`
Times the symbolic analysis (`createSolver`, with a breakdown of its phases with
`BASPACHO_ANALYSIS_TIMINGS=1`) and checks factor and solve on BAL (`-bal`), g2o (`-g2o`), Matrix
Market (`-mtx`) or synthetic (`-gen`, eg. `-gen grid3d:30:3`, see `-h`) problems, eg.
```
build/baspacho/benchmarking/InitBench -bal ~/BAL/problem-871-527480-pre.txt -reps 3 -t 16
```
It exits with an error if a solution is inaccurate (relative error above 1e-6) or not finite, so it
can also be used as a numerical check. It also compares analyses by the factorization time
estimated by computation models without factoring (`-model cpu,file:model.txt -modes
exact,fast,relaxed`), and collects the timings for fitting a model (`-collect`, see
[doc/analysis.md](doc/analysis.md)).

### `GenProblem`
Generates synthetic block-sparse problems resembling real ones: 2D/3D grids, tori, rings (closed
trajectories), disks, kNN meshes, bundle adjustment with locality, pose graphs with loop closures,
power-law and banded graphs, with a variable block size per vertex (`bs=1-12`), random extra
connections to nearby (`near=`) or arbitrary (`far=`) vertices, removed connections (`drop=`) and
vertices connected to a fraction of all the others (`hubs=`, eg. calibration parameters):
```
build/baspacho/benchmarking/GenProblem -gen ring:20000:2:near=0.1:far=0.001:bs=1-12 -out ring.blk
build/baspacho/benchmarking/GenProblem -suite 40 -seed 7 -outdir problems/
```
`-suite` prints the specs of random problems of all the families (and writes their files).
`InitBench` reads the files (`-blk ring.blk`) or generates the problem itself (`-gen spec`); see
`GenProblem -h` for the generators and their options.

### `BAL_bench`
It's possible to benchmark on a bundle-adjustment problem from
[Bundle Adjustment in the Large](https://grail.cs.washington.edu/projects/bal/) as
```
build/baspacho/benchmarking/BAL_bench -i ~/BAL/problem-871-527480-pre.txt
```
ie. the solver is tested on a linear problem which is identical to the 
Again, if installed, CHOLMOD is tested as a baseline, but only on the 'reduced'
camera-camera problem. BaSpaCho is tested on both the point elimination and the
reduced problem.


## Examples
A few examples are provided to illustrate what the library is capable of.

* `Optimizer.h` provides a fully featured Levenberg-Marquardt optimizer, with support for direct solver
and flavors of mixed direct/iterative solvers. The class is used in:
  - `OptimizeSimple.cpp`, solving a simple problem of points connected with springs
  - `OptimizeBaAtLarge.cpp`, solving a bundle adjustment problem from [Bundle Adjustment in the Large](https://grail.cs.washington.edu/projects/bal/)
* `PCG_Sample.cpp` contains a demonstration of how it's possible to perform a partial elimination
and complete the solution of a linear system iteratively using PCG.


## Testing
`ctest --test-dir build` runs the unit tests of the backends enabled in the build. GitHub Actions
(`.github/workflows`) run them on every push: `ci.yml` builds and tests the CPU backends on Linux
and macOS and checks that the CUDA backend compiles with several toolkits, `rocm.yml` does the same
for the ROCm backend (the runners have no NVIDIA or AMD GPU: the `Cuda*` and `Rocm*` tests need a
machine with one), `metal.yml` runs the Metal tests on the macOS runners (which expose a
paravirtualized Apple GPU) and reports the measured accuracy and GPU timings.

## Possible future improvements:
- [ ] handle singularity reporting size of non-SPD minor, possibly discard non-definite sparse-elim
      diagonal blocks as "bad" blocks (eg unconstrained points in BA)
- [ ] optimize analyse and solve steps, and mat-x-vec multiplication
- [ ] investigate possible support of update/downdate ops, supernodal structure make it hard when the
      sparse structure changes but it should be possible in case of no sparse structure change.


## Caveats
* Only supernodal Cholesky is implemented. We focused on problems having at least a certain degree of
interconnectedness, which will benefit of Blas libraries and parallelism. If working with a problem where
simplicial would have better performance (eg banded matrix) just use Cholmod or Eigen. Also, there is no
support for update/downdate operations of factors. Notice that given the strongly sequential nature of
simplicial decomposition the GPU will not be a good fit either.
* Only reordering method currently supported is Approximate Minimum Degree (AMD), this will probably be
expanded and made more customizable in the future but this is the current status of things.
* The block-structured type of matrices is builtin in the library, and while this presents advantages in
common circumstances the library may prove slighly slower if the matrix lacks completely a block structure,
as the entries will be represented as 1x1 blocks. This is hardly a problem in most practical problems
because matrices naturally have a block-structure depending on parameters of dimensions >1. Also, thread and
cuda-kernel operations are designed around blocks so it's not ideal if you have some huge parameter blocks,
the library will work best when the parameter blocks have sizes 1 to 12 (in a factor graph, generally you
have many parameter blocks of the same type).
* **Matrices that are not positive definite**: the factorization doesn't throw, the failed diagonal
block (and what depends on it) is NaN in the factor on all the backends, so it can be detected (eg. with
`std::isfinite` on the factor) to retry with more damping. `Solver::factorReport` tells which supernode
failed, with its parameters.
* **Checked factorization**: `Solver::factorChecked` is the alternative for optimization problems, where
a few degenerate parameters should not spoil a step. A parameter of a "sparse elimination" set (a point,
in bundle adjustment) whose block is not positive definite (or not finite) is set aside: the factor is the
one of the problem where that parameter is held fixed, the solves write zero for it, and the returned
`FactorReport` lists the parameters set aside (and the supernode that failed after the sparse elimination
sets, if any, in which case the factor can't be used). The record is kept in the factor, where the block
of a parameter set aside is zero, so it can be read back at any time with `Solver::factorReport` and
`Solver::sparseElimParams` (parameters eliminated or set aside). Nothing changes in `factor`, and when no
parameter fails the checked factorization takes the same time.
* **Many partial solves** (eg. blocks of the covariance of many parameters): `Solver::solveLFromMany` and
`Solver::solveLtFromMany` solve each right-hand side from its own start parameter (as `solveLFrom` and
`solveLtFrom` do for one start) in a single pass over the factor, in place of one pass per start. On the CPU
backends the starts may also be parameters of the "sparse elimination" sets; the GPU backends run one pass
per group of right-hand sides with the same start.
* **Threads**: `Settings::numThreads` limits the threads used by the symbolic analysis in `createSolver`
and by the CPU factorization (`BackendFast`); with 1 no thread pool is started.
* **Same results for any number of threads**: on the CPU the results are reproducible from run to run, but
they depend on `numThreads` in two ways: the default computation model, and so the supernodes, change above 4
threads, and with one thread the partial operations with one right-hand side on a factor with one parameter
per lump (`addMvFrom`, `solveLFrom`, `solveLtFrom`..., as in an iterative solver preconditioned by a partial
factorization) run faster serial versions which sum in another order. `Settings::threadIndependentResults`
(off by default) removes both, giving the same bits for any number of threads, at the cost of those
single-thread operations (up to 2-3x slower in the triangular solves) and of a model not fitted to many
threads (set `Settings::computationModel` to choose it).
* **GPU determinism**: assuming BLAS is deterministic, BaSpaCho will be 100% deterministic on the CPU, but
not on CUDA, ROCm or Metal if there is any "sparse elimination" set of parameters, because both factor and solve
operations use atomic addition for parallelism on the GPU. Also, a CUDA architecture >=6 is needed for atomicAdd
on double numbers (this is the compute hardware architecture and not the version of CUDA, arch >=6 means
you need Tesla P100 or GTX 1080-family, or newer. See
[CUDA Architectures](https://en.wikipedia.org/wiki/CUDA#GPUs_supported)).
Otherwise you will have to add define `CUDA_DOUBLE_ATOMIC_ADD_WORKAROUND` in order to enable the workaround
in `CudaAtomic.cuh`.
* **Metal precision**: The Metal backend only supports single-precision (float) due to Apple Silicon's
limited FP64 support. Use `BackendFast` (CPU), `BackendCuda` or `BackendRocm` for double precision
requirements.
