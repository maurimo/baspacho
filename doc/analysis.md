# Symbolic analysis and computation models

`createSolver` runs the symbolic analysis of a sparse block matrix: it orders the parameters
(spans), finds the ranges that can be eliminated with sparse operations, and groups the spans into
supernodes (lumps). The way spans are merged into lumps decides which dense operations the
factorization runs. BaSpaCho chooses the merges using a **computation model**, an estimate of the
time of each operation on the target machine. This document describes:

* the cost of a factorization;
* the model and how to fit it to a machine;
* the analyses (`Settings::analysis`) and how they use the model.

## 1. What the factorization costs

`Solver::factor` first runs the sparse elimination ranges, then processes the remaining lumps in
order. For each lump `L` with `n` columns, it eliminates each *board* of `L` into its target lump:

* `potrf(n)`, the Cholesky factorization of the diagonal block;
* `trsm(n, R)`, where `R` is the number of scalar rows below the diagonal (skipped when `R = 0`);
* for each *board*, one `syge(m_T, M_T, n)` (syrk/gemm into a temporary buffer) followed by one
  `asmbl(br_T, bc_T)` (adding the buffer into the factor). A board is the group of rows of `L`
  that belong to one target lump `T` below the diagonal. In these arguments:
  * `m_T` is the number of rows of `L` in `T`, and `M_T` the number of rows from `T` to the end
    of the column;
  * `bc_T` is the number of blocks (chains, one per span) in `T`, and `br_T` the number of blocks
    from `T` to the end.

So merging two nodes changes more than the two columns involved. It also changes every column
that has rows in both, because their two boards become one: one `syge` and one `asmbl` fewer,
each slightly larger. When the fixed cost per operation is high, this is where most of the time
goes.

`estimateFactorTime(skel, sparseElimRanges, model)` and `Solver::estimatedFactorTime(model)` run
that same loop on the skeleton with a backend that only adds up `model`'s estimates, without
allocating the factor. They return the supernodal total, a per-operation breakdown, and a rough
estimate of the sparse elimination part, which the model does not describe.

## 2. The computation model

`ComputationModel` estimates each operation with a polynomial that is linear in its parameters:

| operation | estimate |
|---|---|
| `potrf(n)` | `a + b n + c n² + d n³` |
| `trsm(n, k)` | `a + b n + c n² + k (d + e n + f n²)` |
| `syge(m, n, k)` | `a + b (m+n) + c mn + k (d + e (m+n) + f mn)` (symmetric in m, n) |
| `asmbl(br, bc)` | `a + b br + c bc + d br bc`, plus `asmblElemParam · m · M` |

The per-element term counts the scalars that the assembly moves: the `m × M` rectangle of the
board. Without it, large boards with few blocks look free.

**The coefficients must be non-negative.** The analysis does not just evaluate the model on
typical operations, it *optimizes* against it. Any region where the model predicts negative
times, times that decrease with a size, or impossible flop rates gets exploited. For example, the
original `model_Cuda117_2080Ti` makes a 512³ gemm run at 31 TFlop/s, and the analysis
consequently builds huge supernodes. Polynomials fitted with unconstrained least squares on a
limited range of sizes have such regions.

`ComputationModel::isNonNegative()` checks this. Fast refuses a model with negative
coefficients, and Auto falls back to Exact with it.

Pre-built models (`ComputationModel.cpp`), all with non-negative coefficients and fitted as in
section 3:

* `model_OpenBlas_Ryzen7_3700X`, fitted on a Ryzen 7 3700X (8 cores) with OpenBLAS and one
  thread;
* `model_OpenBlas_Ryzen7_3700X_16t`, the same machine with 16 threads. With threads, the small
  operations pay for the threading of the BLAS library and the large ones are much cheaper per
  flop, so the two models lead to different supernodes, and each is a bad choice in the regime
  of the other (section 5);
* `model_Cuda135_2080Ti`, fitted on an RTX 2080 Ti in double precision;
* `model_Rocm102_Radeon8060S`, fitted on the integrated GPU of a Ryzen AI Max+ ("Strix Halo")
  with ROCm 10.2, in double precision (section 5);
* `model_Metal_CI_paravirtual`, fitted by `MetalComputationModelTest` on the paravirtualized GPU
  of the GitHub macOS runners.

The model is selected with `Settings::computationModel`. When it is unset,
`defaultComputationModel(backend, numThreads)` is used: the model of the backend, and on the CPU the 16-thread model when `Settings::numThreads`
is above 4, the single-thread one otherwise (the measured crossover is between 4 and 8 threads,
section 5).

`model_OpenBlas_i7_1185g7` and `model_Cuda117_2080Ti` are the defaults of the previous versions,
unconstrained fits with negative coefficients. They are kept to reproduce the previous analysis
(with `AnalysisExact`).

## 3. Fitting a model to a machine

Timings vary a lot between machines (cache sizes, memory bandwidth, BLAS library, threads), so a
model is only valid on the machine it was fitted on.

1. **Collect** the timings of the operations of real factorizations, with the threads you will
   run with (`-t` sets `Settings::numThreads`; the BLAS library has its own setting):
   ```
   OPENBLAS_NUM_THREADS=1 build/baspacho/benchmarking/InitBench -mtx problem.mtx -t 1 -reps 2 \
       -collect samples.txt
   ```
   Repeat on problems representative of your workload, and with each analysis (`-analysis
   fast|exact`), so that the samples cover the operation shapes the analysis will produce.
   `bench -Z` also writes samples (`stats_<config>.txt`). Each line of the file is one operation:
   `potrf n t`, `trsm n k t`, `syge m n k t` or `asmbl br bc m M t`. The `m` and `M` of an
   `asmbl` line come from the `syge` of the same board. On Metal, the operations are timed by
   their GPU execution time.
2. **Fit**:
   ```
   build/baspacho/benchmarking/FitModel samples.txt [more.txt ...] -out model.txt
   ```
   This calls `fitComputationModel`:
   * non-negative least squares (Lawson–Hanson) on `Σ (est − t)² / est`, the relative errors
     weighted by the time, since the factorization time is a sum (`-relative` fits the plain
     relative errors, `Σ ((est − t) / est)²`);
   * the weights use the estimate of the previous round instead of the measured time
     (iteratively reweighted). Weights that depend only on the shape of the operation make the
     fit converge to the mean time of each shape, so the estimated total of each operation
     matches the measured one. Weighting by the measured time instead gives a harmonic-like
     mean, which underestimates the totals when the timings are spread;
   * the columns are scaled for conditioning;
   * samples off by more than a factor 4 from the fit, for instance because the process was
     descheduled, are rejected at each round.

   It prints, for each operation:
   * the median relative error;
   * the ratio of estimated to measured total time;
   * the model as a C++ initializer.

   The `-out` file can be loaded by `parseComputationModelParams` and InitBench (`-cm file:model.txt`).
3. **Validate**. `InitBench -cm file:model.txt` prints the model's estimate of the factorization
   next to the measured time:
   ```
   InitBench -mtx problem.mtx -t 1 -analysis fast -cm file:model.txt
   ```
   It is worth iterating: refit with samples collected from the partitions the analysis produced
   with the new model, then check that the estimate/measured ratio is similar across analyses.

`MetalComputationModelTest`, which runs in the Metal CI, does this on the CI runners' GPU. It
subtracts the fixed cost of a command buffer, measured on trivial operations, because in a normal
factorization the operations share command buffers. It prints the fitted parameters as CI
annotations.

## 4. The analyses

All the analyses start from the same elimination tree of the (AMD-ordered) parameters. Its
column counts give the number of rows, in blocks and in scalars, of each column of the factor.
They are computed in `O(nnz(A) α)` (Gilbert–Ng–Peyton), without building the factor's structure.

`Settings::analysis` selects one of the analyses below. The default, `AnalysisAuto`, is Fast on
the CPU backends, and Exact on the GPU backends or when the given model has negative
coefficients. On CUDA, Fast gives the same factorization times as Exact with a slower analysis
(section 5); on Metal it has not been validated on hardware.

### Relaxed (`AnalysisRelaxed`)
Relaxed amalgamation in the style of CHOLMOD, with larger sizes. A child is merged into its parent
if:
* no explicit zeros are added;
* or the merged node has at most 8 columns;
* or it has at most 32 columns and fewer than 80% zeros;
* or at most 96 columns and fewer than 10% zeros;
* or fewer than 5% zeros.

It does not use the model, and it is the fastest analysis.

### Fast (`AnalysisFast`, `AnalysisAuto` on CPU)
The merges minimize the factorization time estimated by the model, using the exact cost of
section 1 (`MergeOptimizer`):

* **Nodes.** The optimization works on small supernodes: the intersection of the fundamental
  supernodes (fill-free merges), capped at 32 columns, and the relaxed supernodes. The cap
  matters: in a large dense supernode, `potrf` is less efficient than the `trsm`/`syge` of a
  split one, so supernodes must remain splittable.
* **Structure.** The structure of each node is computed from the entries of A and the structures
  of its children. Its rows are grouped into boards by target node, along the path to the root.
* **Cost.** The cost of a partition is the sum, over the lumps, of the estimates of their
  operations. Merging node `k` into its parent's lump `p` changes only:
  * the column costs of `k` and `p`: `k`'s column disappears, and `p`'s grows to `n_k + n_p`
    columns;
  * the boards, in every column with rows in both `k` and `p`, which become one board.

  So the change in cost of each candidate merge is computed exactly and cheaply, from the per-row
  lists of boards.
* **Search.** Steepest descent always applies the merge with the largest decrease. Candidates are
  re-evaluated lazily, and all of them are refreshed before stopping. The descent starts twice,
  from the fundamental and from the relaxed supernodes, and the better result is kept.

The descent only merges, and merges show synergy: a chain of merges can pay off when no single
step of it does. That is why the starting points matter.

### Exact (`AnalysisExact`, `AnalysisAuto` on GPU)
The previous analysis. It computes the structure of the factor and merges greedily, in the order
of increasing fill, when the merge decreases its own estimate. That estimate is not the cost of
section 1:
* it charges each lump a fake diagonal board;
* it uses the column's size where the assembly cost needs the target's blocks;
* the merge decision ignores the boards merged in the other columns.

Its estimate of the factorization time is 1.1–1.7x the actual cost of its own partitions
(geometric mean over 38 problems, depending on the model). Using the correct cost in its greedy
procedure is no better: it then refuses the steps of the merge chains and under-merges.

## 5. How well this works

Measured on a Ryzen 7 3700X (8 cores, OpenBLAS 0.3.32) and an RTX 2080 Ti (CUDA 13.5, double
precision), on 72 problems: 18 BAL bundle adjustment problems, 8 pose graphs, 7 FEM matrices
(bcsstk) and 39 synthetic problems of `GenProblem -suite` (grids, tori, rings, disks, kNN meshes,
bundle adjustment, pose graphs, power-law and banded graphs, with random connections and block
sizes). The figures are geometric means of the time relative to the defaults of the previous
version (Exact with `model_OpenBlas_i7_1185g7` or `model_Cuda117_2080Ti`), with the range over
the problems, restricted to the 64-65 problems that factor in at least 20 ms. All the analyses
use the default model of the configuration.

| | | Relaxed | Exact | Fast |
|---|---|---|---|---|
| CPU, 1 thread | analysis | 0.55 | 0.99 | 0.98 [0.33, 2.61] |
| | factorization | 0.92 [0.32, 1.03] | 0.93 [0.57, 1.05] | **0.90** [0.28, 1.03] |
| CPU, 16 threads | analysis | 0.58 | 1.02 | 1.11 [0.36, 2.87] |
| | factorization | 1.00 [0.51, 1.91] | 0.92 [0.49, 2.01] | **0.83** [0.46, 1.20] |
| CUDA | analysis | 0.54 | 1.03 | 1.33 [0.39, 7.98] |
| | factorization | 1.06 [0.68, 1.68] | **0.93** [0.76, 1.21] | 0.91 [0.75, 1.21] |

* **Fast** gives the fastest factorizations on the CPU, and the most reliable: with one thread
  no problem is more than 3% slower than before, with 16 threads 4 problems of 65 are more than
  5% slower (and 53 more than 5% faster). Its analysis takes about as long as Exact's on
  average: much less on 3D problems, up to 2.9x more on trajectory-like problems (rings, bands),
  where the optimization of the merges dominates.
* **Exact** gains from the new models too, since most of the difference with the previous
  version comes from the model: the previous CPU model made bad choices on some problems (large
  bundle adjustment, rings). With 16 threads it is less reliable than Fast (14 problems of 65
  more than 5% slower than before).
* **Relaxed** has the fastest analysis, about half the time, and with one thread its
  factorizations are nearly as fast as Fast's. It does not adapt to the machine: with 16
  threads and on CUDA it is no better than the previous version on average, and up to 1.9x
  slower.
* On **CUDA**, Fast and Exact produce equivalent factorizations with the fitted model, and
  Fast's analysis is slower (the fixed costs of the GPU operations make many more merges
  worth evaluating), which is why Auto keeps Exact there. Both are slower than before on
  trajectory-like problems (up to 1.21x), where Relaxed is faster (down to 0.68x): the
  model underestimates what merging saves in that regime.

**ROCm, on an integrated GPU.** `model_Rocm102_Radeon8060S` was fitted on a Radeon 8060S (the
GPU of a Ryzen AI Max+ "Strix Halo", ROCm 10.2, double precision) on the 39 synthetic problems of
`GenProblem -suite 39`, in two rounds (13 million operations). Its estimate is 0.97x the measured
factorization time (geometric mean), within [0.8, 1.25] of it on 36 problems of 39. With Exact
(what Auto selects) it gives the same factorization times as the CUDA model, which was the
default before it was fitted (1.005x, range [0.94, 1.04]); with Fast 0.97x (no problem slower),
with an analysis 1.37x slower.

On that machine the GPU does not beat the CPU in double precision: over the suite, the
factorization takes 2.8x the time of `BackendFast` with 16 threads (geometric mean, range
[0.93, 11]; the high end are trajectory-like problems, with many small operations), the solve
2.1x [0.26, 4.8]. The times of the dense operations, in ms (CPU: OpenBLAS with 16 threads, GPU:
rocSOLVER/rocBLAS, synchronized; trsm with n right-hand sides, gemm n x n x n):

| n | potrf CPU | potrf GPU | trsm CPU | trsm GPU | gemm CPU | gemm GPU |
|---|---|---|---|---|---|---|
| 64 | 0.024 | 0.122 | 0.009 | 0.208 | 0.016 | 0.025 |
| 128 | 0.085 | 0.264 | 0.032 | 0.200 | 0.029 | 0.047 |
| 256 | 0.225 | 0.771 | 0.156 | 0.179 | 0.109 | 0.118 |
| 512 | 0.416 | 2.889 | 0.501 | 0.640 | 0.448 | 0.823 |
| 1024 | 1.94 | 8.13 | 2.58 | 3.22 | 3.02 | 5.86 |
| 2048 | 8.55 | 29.3 | 16.2 | 26.9 | 26.3 | 44.4 |
| 4096 | 47.8 | 119 | 117 | 193 | 204 | 351 |

* every GPU operation has a fixed cost of 14-35 us (the constant terms of the model), where the
  CPU takes microseconds for a small block;
* large products run at 350-390 GFlop/s on the GPU against 600-710 on the CPU (8 cores, 16
  threads): the limit is the double precision rate of the GPU, and it holds at any size. In
  single precision the GPU gemm reaches 2300 GFlop/s, and is 1.3-2.7x faster than the CPU from
  n = 256 to 4096;
* `potrf` (rocSOLVER) is 2.5-7x slower than the CPU from n = 128 to 4096, and far from the rate of
  gemm on the same GPU (7 GFlop/s at n = 256, 193 at n = 4096). It takes 56% of the factorization
  time of the suite, 88% of which on blocks of 128 to 511.

**The model must match the threads.** Factorization time of Fast relative to the previous
default, with the two CPU models (72 problems):

| threads (`Settings::numThreads` and OpenBLAS) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `model_OpenBlas_Ryzen7_3700X` (1 thread) | **0.90** | **0.92** | **0.95** | 1.00 | 1.05 |
| `model_OpenBlas_Ryzen7_3700X_16t` | 1.14 | 1.10 | 1.03 | **0.92** | **0.84** |

This is the largest effect measured here, larger than the differences between the analyses. The
default follows `Settings::numThreads` (which is 16 by default, whatever the machine), but the
setting of the BLAS library (eg.
`OPENBLAS_NUM_THREADS`) matters as much, and so do the number of cores and the library: for the
best results fit a model on the target configuration (section 3).

**Model accuracy.** The models were fitted on 5 to 8 million operations each. They reproduce
the total time of each operation type exactly (by construction of the fit), with median relative
errors on single operations of 9-35% (the largest for the assembly). On whole factorizations with
one thread, the estimate is 0.95-0.98x the measured time (geometric mean) and within [0.8, 1.25]
of it on 51-54 of 64 problems, with range [0.32, 1.37]. The low end was a problem with 863 sparse
elimination ranges, each paying an overhead proportional to the size of the matrix; that overhead
has since been removed, and its factorization now takes a third of the estimate (0.03s against
0.10s): the estimate of the sparse elimination part is a crude one. With threads the operations of
different lumps overlap, and the sum of their times no longer estimates the wall time.

On a different machine (a 4-core VPS, single thread) with the models fitted there, the three
analyses gave the same factorization times within noise (Relaxed 0.95x, Fast 1.00x of Exact): the
model's error on a whole partition (10-25%) was larger than the gains. Model-driven merges pay off
as far as the model is accurate on the machine.

A more thorough optimization of the merges (on single parameters, from more starting points,
with iterated local search) was tried and found partitions within 0.6% of Fast's according to
the model, at 4x the analysis time of Exact: the search is not the limiting factor.
