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

Pre-built models (`ComputationModel.cpp`):

* `model_OpenBlas_i7_1185g7` and `model_Cuda117_2080Ti`, the original fits (with negative
  coefficients). Exact uses them by default on the CPU and CUDA backends, as before Fast was
  introduced;
* `model_OpenBlas_i7_1185g7_nonneg`, used by Fast on the CPU backends: the original i7 model
  refitted with non-negative coefficients;
* `model_Cuda117_2080Ti_bounded`, used by Fast on CUDA (only when requested, see below): the
  original CUDA model with its negative coefficients zeroed and the flop terms set to assumed FP64
  rates. This is an assumption, not a fit, so refit it on real hardware;
* `model_Metal_CI_paravirtual`, the Metal default: fitted by `MetalComputationModelTest` on the
  paravirtualized GPU of the GitHub macOS runners.

The model is selected with `Settings::computationModel`; when unset, the default of the backend
and analysis is used.

## 3. Fitting a model to a machine

Timings vary a lot between machines (cache sizes, memory bandwidth, BLAS library, threads), so a
model is only valid on the machine it was fitted on.

1. **Collect** the timings of the operations of real factorizations, using single-threaded BLAS
   if that is how you will run:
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
   * non-negative least squares (Lawson–Hanson) on the relative errors
     `Σ ((est − t) / t)²`, or with `-time` on `Σ (est − t)² / t`, which weights each sample by
     its time, since the factorization time is a sum;
   * the columns are scaled for conditioning;
   * samples off by more than a factor 4 from the fit, for instance because the process was
     descheduled, are rejected, and the fit is repeated.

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
the CPU backends, and Exact on the GPU backends (Fast has not been validated on GPU hardware) or
when the given model has negative coefficients.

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

The figures below are for a suite of BAL bundle adjustment, SE-Sync pose graph, SuiteSparse FEM
problems, and synthetic 2D/3D grids, kNN meshes, SLAM, power-law, banded and random graphs.

**Measured on a CPU** (a 4-core VPS, single thread), geometric means relative to Exact, with the
range over the problems.

With the default models (`AnalysisAuto`, ie. Fast with `model_OpenBlas_i7_1185g7_nonneg`, against
Exact with `model_OpenBlas_i7_1185g7`), 39 problems:

| | Exact | Fast |
|---|---|---|
| analysis time | 1 | 0.80 [0.08, 2.19] |
| factorization time | 1 | 0.96 [0.50, 1.30] |

Fast's analysis is much faster on 3D problems (0.08x on a 40³ grid), and slower on some 2D and
sequential ones, all under a second. Its factorizations are within ±15% of Exact's on 25 of the 39 problems, with
the largest gain on large bundle adjustment problems (0.50x on BAL with 961 cameras).

With a model fitted on that machine driving all the analyses, 37 problems:

| | Relaxed | Exact | Fast |
|---|---|---|---|
| analysis time | 0.45 | 1 | 0.85 |
| factorization time | 0.95 [0.67, 1.78] | 1 | 1.00 [0.69, 1.22] |
| factorization time estimated by the model | 1.12 | 1 | 0.96 |

Relaxed is the fastest analysis and its factorizations are as fast on average, but it has bad
cases on large bundle adjustment problems (1.78x on a BAL problem with 961 cameras), and it
needs more memory on some.

**According to the models**, Fast's factorization takes 0.87x Exact's time with the default CPU
model, 0.96x with the model fitted on the test machine, 0.97x with the CUDA bounded model and
0.88x with the Metal CI model (geometric means over 38 problems). But on the CPU the real times
are the same within noise:

* The model's error on a whole partition is ±10–25%, and it depends on the shapes of the
  operations the partition uses. For example, thin syrk/gemm and large assemblies are
  underestimated in some regimes.
* That error is larger than the gains, and the optimizer selects exactly the shapes where the
  model is optimistic.

Model-driven merges therefore pay off only as far as the model is accurate on the machine.
Collect samples from the partitions the analysis produces, refit, and check the
estimate/measured ratio as in section 3. On the GPU backends, where the operations have a larger
fixed cost, the potential gain is larger, but nothing has been measured on GPU hardware yet:
that is why Auto keeps Exact there.

A more thorough optimization of the merges (on single parameters, from more starting points,
with iterated local search) was tried and found partitions within 0.6% of Fast's according to
the model, at 4x the analysis time of Exact: the search is not the limiting factor.
