/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <Eigen/Geometry>

namespace BaSpaCho {

/**
 * @brief A class modelling the timings of fundamental kernel operations used in factor
 *
 * The class stores parameters of polynomial models
 *
 */
struct ComputationModel {
  ComputationModel() {}

  // constructor
  ComputationModel(const Eigen::Vector<double, 4>& potrfParams_,
                   const Eigen::Vector<double, 6>& trsmParams_,
                   const Eigen::Vector<double, 6>& sygeParams_,
                   const Eigen::Vector<double, 4>& asmblParams_, double asmblElemParam_ = 0)
      : potrfParams(potrfParams_),
        trsmParams(trsmParams_),
        sygeParams(sygeParams_),
        asmblParams(asmblParams_),
        asmblElemParam(asmblElemParam_) {}

  // estimate timings of a `potrf` operation
  double potrfEst(double n) const { return potrfModel(potrfParams, n); }

  // estimate timings of a `trsm` operation
  double trsmEst(double n, double k) const { return trsmModel(trsmParams, n, k); }

  // estimate timings of a `syrk/gemm` operation
  double sygeEst(double m, double n, double k) const { return sygeModel(sygeParams, m, n, k); }

  // estimate timings of a `asmbl` operations
  double asmblEst(double br, double bc) const { return asmblModel(asmblParams, br, bc); }

  // per-element part of an `asmbl`, adding the m x mFull rectangle of the syrk/gemm result (rows
  // of the target lump, by rows from it to the end of the column) to the factor: the `asmbl`
  // model only depends on the numbers of blocks, which lets large boards look free (0 in the
  // models fitted before it was introduced)
  double asmblElemEst(double m, double mFull) const { return asmblElemParam * m * mFull; }

  // linear mode of `syrk/gemm` operation timing (depending on node size)
  Eigen::Vector2d sygeLinEst(double m, double n) const { return sygeLinModel(sygeParams, m, n); }

  // linear mode of `asmbl` operation timing (depending on node block size)
  Eigen::Vector2d asmblLinEst(double bc) const { return asmblLinModel(asmblParams, bc); }

  Eigen::Vector<double, 4> potrfParams;
  Eigen::Vector<double, 6> trsmParams;
  Eigen::Vector<double, 6> sygeParams;
  Eigen::Vector<double, 4> asmblParams;
  double asmblElemParam = 0;

  // `potrf` model: t ~= a + b*n + c*n^2 + d*n^3
  static double potrfModel(const Eigen::Vector<double, 4>& p, double n) {
    return p[0] + n * (p[1] + n * (p[2] + n * p[3]));
  }

  // potrf model: derivative
  static Eigen::Matrix<double, 1, 4> dPotrfModel(double n) {
    return {1.0, n, n * n, n * n * n};  //
  }

  // `trsm` model: t ~= a + b*n + c*n^2 + (d + e*n + f*n^2)*k
  static double trsmModel(const Eigen::Vector<double, 6>& p, double n, double k) {
    return p[0] + n * (p[1] + n * p[2]) + k * (p[3] + n * (p[4] + n * p[5]));
  }

  // `trsm` model: derivative
  static Eigen::Matrix<double, 1, 6> dTrsmModel(double n, double k) {
    return {1.0, n, n * n, k, k * n, k * n * n};
  }

  // `syrk/gemm` model, plain model would be:
  //   t ~= a + b*m + c*n + d*k + e*m*n + f*m*k + g*n*k + h*n*m*k
  // symmetrized in m,n it becomes (putting u=m+n, v=mn the basis of sym functions):
  //   t ~= a + b*u + c*v + d*k + e*u*k + f*v*k
  static double sygeModel(const Eigen::Vector<double, 6>& p, double m, double n, double k) {
    return p[0] + (m + n) * p[1] + (m * n) * p[2] +  //
           k * (p[3] + (m + n) * p[4] + (m * n) * p[5]);
  }

  // `syrk/gemm` model, derivative
  static Eigen::Matrix<double, 1, 6> dSygeModel(double m, double n, double k) {
    return {1.0, (m + n), (m * n), k, k * (m + n), k * (m * n)};
  }

  // `syrk/gemm` model, as linear function of k
  static Eigen::Vector2d sygeLinModel(const Eigen::Vector<double, 6>& p, double m, double n) {
    return {p[0] + (m + n) * p[1] + (m * n) * p[2],  //
            p[3] + (m + n) * p[4] + (m * n) * p[5]};
  }

  // `asmbl` model: t ~= a + b*br + c*bc + d*br*bc
  static double asmblModel(const Eigen::Vector<double, 4>& p, double br, double bc) {
    return p[0] + br * p[1] + bc * p[2] + br * bc * p[3];
  }

  // `asmbl` model: derivative
  static Eigen::Matrix<double, 1, 4> dAsmblModel(double br, double bc) {
    return {1.0, br, bc, br * bc};
  }

  // `asmbl` model, as linear function of bc
  static Eigen::Vector2d asmblLinModel(const Eigen::Vector<double, 4>& p, double br) {
    return {p[0] + br * p[1], p[2] + br * p[3]};
  }

  // all the coefficients are >= 0: every estimate is positive and increasing in each size, as
  // the optimization of the merges (AnalysisFast) requires (see doc/analysis.md)
  bool isNonNegative() const {
    return (potrfParams.array() >= 0).all() && (trsmParams.array() >= 0).all() &&
           (sygeParams.array() >= 0).all() && (asmblParams.array() >= 0).all() &&
           asmblElemParam >= 0;
  }

  // pre-built model collection (see ComputationModel.cpp). The defaults, with non-negative
  // coefficients: OpenBLAS with 1 thread and with 16 threads, CUDA, Metal
  static const ComputationModel model_OpenBlas_Ryzen7_3700X;
  static const ComputationModel model_OpenBlas_Ryzen7_3700X_16t;
  static const ComputationModel model_Cuda135_2080Ti;
  // ROCm, fitted on an integrated GPU: with the small operations computed by the host, and the
  // device alone (as a GPU with its own memory)
  static const ComputationModel model_Rocm102_Radeon8060S;
  static const ComputationModel model_Rocm102_Radeon8060S_device;
  static const ComputationModel model_Metal_CI_paravirtual;
  // the defaults of the previous versions (unconstrained fits, with negative coefficients: not
  // usable by AnalysisFast), to reproduce their analysis with AnalysisExact
  static const ComputationModel model_OpenBlas_i7_1185g7;
  static const ComputationModel model_Cuda117_2080Ti;
};

}  // namespace BaSpaCho
