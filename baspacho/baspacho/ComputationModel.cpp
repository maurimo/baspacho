/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "baspacho/baspacho/ComputationModel.h"

namespace BaSpaCho {

const ComputationModel ComputationModel::model_OpenBlas_i7_1185g7{
    {3.527141723946874224e-07, -5.382557351808083451e-08, 4.677984682984275924e-09,
     7.384424667338682676e-12},
    {1.101115592925888909e-06, 6.936563076265144074e-07, -1.827661167503034051e-09,
     1.959826916788009885e-09, 1.079857543323972179e-09, 2.963338652996178598e-11},
    {6.14190596709488416e-07, -4.489948374364910256e-09, 5.943145978912038475e-10,
     -1.201283634136652872e-08, 1.266858215451465993e-09, 2.624001993284897048e-11},
    {3.069607518266660019e-07, 3.763778311956422235e-08, 1.991443920635728855e-07,
     3.788938150548870089e-09}};

const ComputationModel ComputationModel::model_Cuda117_2080Ti{
    {1.826148710881364949e-05, 4.44453427795126131e-06, 4.824038596816424795e-09,
     2.616891884279722513e-13},
    {2.252999933361577123e-06, -3.090170544094683306e-08, 5.719994050518756252e-10,
     -1.007960791939421421e-09, 1.167012989682758675e-10, -4.025574444690399163e-13},
    {4.55174422740625352e-06, 8.155647192215145375e-11, -1.76305533240800307e-14,
     1.054095249414374123e-08, -2.491863357081539836e-12, -1.095648600879501635e-16},
    {1.975089750288875748e-06, -1.339369810950508464e-10, -3.758728373628488434e-10,
     1.745285595679570848e-13}};

// The models above were fitted on measured operations of limited size, and with unconstrained
// least squares: outside of that range they can predict negative times, or times decreasing with
// a size (model_OpenBlas_i7_1185g7 for thin syrk/gemm, eg. m = n = 3), or impossible flop rates
// (model_Cuda117_2080Ti: 31 TFlop/s for a 512^3 gemm, ie. large operations almost free). They are
// kept to reproduce the analysis of previous versions (AnalysisExact only: the optimization of
// the merges of AnalysisFast needs non-negative coefficients). The defaults are the models below,
// fitted with FitModel (non-negative least squares, see doc/analysis.md) on the operations of
// the factorization of 72 problems (bundle adjustment, pose graphs, FEM, synthetic), with the
// partitions of the Exact, Fast and Relaxed analyses.

// Ryzen 7 3700X (8 cores), OpenBLAS 0.3.32, 1 thread
const ComputationModel ComputationModel::model_OpenBlas_Ryzen7_3700X{
    {0, 3.4744717043810381e-08, 2.6295682386287906e-09, 6.5183691102394492e-12},
    {0, 3.7638985015636396e-08, 3.8877671093905881e-10, 9.2789349560602178e-09,
     1.6200968851231907e-09, 8.6940230727850661e-11},
    {2.7397713708585072e-07, 0, 2.8904008966380278e-10, 0, 1.2706713168162757e-09,
     3.1284950103463165e-11},
    {2.1008416970996541e-07, 3.1531701409496022e-08, 0, 2.0689300195007033e-09},
    7.8529992517145101e-10};

// same machine, 16 threads (Settings::numThreads and OpenBLAS): small operations pay the
// threading of OpenBLAS, large ones are up to ~10x cheaper per flop
const ComputationModel ComputationModel::model_OpenBlas_Ryzen7_3700X_16t{
    {0, 7.9107052192269172e-08, 2.8960741070827058e-09, 7.5581295514929885e-13},
    {1.6625880785209847e-05, 0, 1.0332764334691351e-09, 0, 4.5776101568034351e-09,
     1.8097599125860753e-11},
    {0, 4.6469442274108477e-08, 6.321299929484817e-10, 0, 1.0191310974418159e-09,
     2.6982628849994842e-12},
    {0, 7.9967044131707437e-07, 0, 0},
    6.8025745631584244e-10};

// RTX 2080 Ti, CUDA 13.5 (cuSOLVER/cuBLAS, double precision), times with the stream
// synchronized after each operation
const ComputationModel ComputationModel::model_Cuda135_2080Ti{
    {0, 1.9322631686412335e-06, 2.6773350602560803e-09, 4.9732399799803372e-13},
    {0, 1.8531159335541778e-06, 2.5739164212566874e-09, 0, 3.6642648837045205e-10,
     1.8503351131023296e-12},
    {3.2770172910996563e-05, 2.530356550386225e-08, 0, 5.3568489147863942e-07, 0,
     3.7780184170089074e-12},
    {2.1976113267303551e-05, 0, 1.4158201243639544e-08, 0},
    1.7431282974279957e-10};

// The two ROCm models were fitted on a Radeon 8060S (the integrated GPU of a Ryzen AI Max+
// "Strix Halo", gfx1151) with ROCm 10.2 and hipBLASLt, on the 39 synthetic problems of
// `GenProblem -suite 39` with the partitions of the Exact, Fast and Relaxed analyses, times with
// the stream synchronized after each operation.
//
// On that device the host computes the small operations in place, with OpenBLAS on the 8 cores
// of the CPU and the default sizes of RocmDenseTuning (RocmOptions.h), and this model is of the
// host and the GPU together (2.8 to 7.5 million operations per type, two rounds), in double
// precision, where the host has all the operations of BLAS (the GPU is slower). In single
// precision the large operations are of the GPU and 4 to 5 times faster, but a model fitted in
// single precision gave no faster factorizations than this one (0.98x with this one).
const ComputationModel ComputationModel::model_Rocm102_Radeon8060S{
    {0, 7.305848527243673e-08, 2.1038042431255863e-09, 2.9934827892977297e-13},
    {1.3983668661792105e-06, 1.4576640135313093e-08, 4.1283681351429824e-10, 0,
     6.0667134480594056e-10, 1.289158896763373e-12},
    {8.9797086625985539e-08, 1.9004490507162489e-08, 1.7448460459361337e-10, 1.0431652426805246e-08,
     3.1341407217736115e-10, 1.9586663368306797e-12},
    {2.1544942221512867e-07, 2.5659425427715651e-07, 0, 2.7130596084169635e-09},
    6.4179586021516101e-10};

// The device alone (BASPACHO_ROCM_HOST_MEMORY=0), as a GPU with its own memory, in double
// precision (1.4 to 4 million operations per type): every operation has a fixed cost of
// 11-34us
const ComputationModel ComputationModel::model_Rocm102_Radeon8060S_device{
    {1.1308300538296883e-05, 2.3914289835577795e-06, 5.0092775532763941e-09,
     3.9446601337942007e-13},
    {3.4361650780149128e-05, 7.6700153075731412e-07, 0, 7.8217496722728974e-08, 0,
     2.4315944108203127e-12},
    {2.3308886868251398e-05, 0, 9.024291870912529e-12, 9.682876597634839e-08, 0,
     4.714229129770719e-12},
    {3.3971428825766316e-05, 2.2472626467703367e-07, 5.0065346577963717e-08, 0},
    3.3437112022298161e-10};

// fitted by MetalComputationModelTest (non-negative least squares) on a GitHub macos-15 runner
// (paravirtualized Apple GPU), without the fixed cost of a command buffer (~0.5ms there, shared by
// all the ops normally). Median relative errors 0.11-0.38, operations sampled up to syrk/gemm
// n = 1773, k = 618
const ComputationModel ComputationModel::model_Metal_CI_paravirtual{
    {1.868697958226902002e-05, 0, 3.989509855614285503e-09, 6.369721816492629040e-12},
    {1.653728738907606942e-05, 0, 1.168337037601280787e-08, 0, 1.399730557338805025e-10,
     5.920569735506544175e-11},
    {1.869411855161148446e-05, 0, 0, 1.795640974254546192e-09, 0, 3.885100081301434965e-13},
    {1.973003199212342371e-05, 0, 0, 2.847089426771100564e-10}};

}  // namespace BaSpaCho
