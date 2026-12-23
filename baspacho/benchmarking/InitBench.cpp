/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Benchmark of solver creation (symbolic analysis) vs numeric factor/solve on
// block-sparse problems loaded from files:
//  * BAL bundle adjustment problems (-bal file.txt), only the block structure is used
//  * g2o pose graphs (-g2o file.g2o), SE2/SE3 vertices/edges
//  * Matrix Market symmetric matrices (-mtx file.mtx), block structure detected
//    by grouping consecutive rows with identical sparsity pattern (supervariables)
// Numeric values are random (diagonally dominant), and a solve with residual
// check is run to verify correctness.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <typeindex>
#include <unordered_map>
#include "baspacho/baspacho/ComputationModel.h"
#include "baspacho/baspacho/ComputationModelFit.h"
#include "baspacho/baspacho/FactorTimeEstimate.h"
#include "baspacho/baspacho/MatOps.h"
#include "baspacho/baspacho/Solver.h"
#include "baspacho/baspacho/SparseStructure.h"
#include "baspacho/baspacho/Utils.h"
#include "baspacho/benchmarking/ProblemGen.h"
#include "baspacho/testing/TestingDevice.h"
#ifdef BASPACHO_HAVE_CHOLMOD
#include "BenchCholmod.h"
#endif

using namespace BaSpaCho;
using namespace std;
using hrc = chrono::high_resolution_clock;
using tdelta = chrono::duration<double>;

using Problem = BlockProblem;

static Problem loadBal(const string& path, int camSize, int ptSize) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) throw runtime_error("cannot open " + path);
  long nCams, nPts, nObs;
  if (fscanf(f, "%ld %ld %ld", &nCams, &nPts, &nObs) != 3 || nCams < 0 || nPts < 0 || nObs < 0) {
    throw runtime_error("bad bal header");
  }
  vector<pair<int64_t, int64_t>> pairs;
  pairs.reserve(nObs);
  for (long i = 0; i < nObs; i++) {
    long c, p;
    double x, y;
    if (fscanf(f, "%ld %ld %lf %lf", &c, &p, &x, &y) != 4) throw runtime_error("bad bal obs");
    if (c < 0 || c >= nCams || p < 0 || p >= nPts) {
      throw runtime_error("bal observation " + to_string(i) + " out of range");
    }
    pairs.emplace_back(nPts + c, p);  // points first, then cameras
  }
  fclose(f);
  Problem prob;
  prob.paramSize.assign(nPts, ptSize);
  prob.paramSize.resize(nPts + nCams, camSize);
  prob.ss = lowerCsrFromPairs(nPts + nCams, pairs);
  prob.numElim = nPts;
  return prob;
}

static Problem loadG2o(const string& path) {
  ifstream in(path);
  if (!in) throw runtime_error("cannot open " + path);
  unordered_map<int64_t, int64_t> idToIdx;
  vector<int64_t> sizes;
  vector<pair<int64_t, int64_t>> edges;
  string line, tag;
  while (getline(in, line)) {
    istringstream ls(line);
    if (!(ls >> tag)) continue;  // blank line
    if (tag.rfind("VERTEX", 0) == 0) {
      int64_t id;
      if (!(ls >> id)) throw runtime_error("bad g2o vertex: " + line);
      int sz = tag.find("SE2") != string::npos || tag.find("XY") != string::npos ? 3 : 6;
      if (tag == "VERTEX_XY") sz = 2;
      if (tag == "VERTEX_TRACKXYZ" || tag == "VERTEX_POINT_XYZ") sz = 3;
      if (idToIdx.emplace(id, sizes.size()).second) sizes.push_back(sz);
    } else if (tag.rfind("EDGE", 0) == 0) {
      int64_t a, b;
      if (!(ls >> a >> b)) throw runtime_error("bad g2o edge: " + line);
      edges.emplace_back(a, b);
      // some datasets have no VERTEX lines: infer vertices from edges
      int sz = tag.find("SE2") != string::npos ? 3 : 6;
      for (int64_t id : {a, b}) {
        if (idToIdx.emplace(id, sizes.size()).second) sizes.push_back(sz);
      }
    }
  }
  Problem prob;
  prob.paramSize = sizes;
  vector<pair<int64_t, int64_t>> pairs;
  for (auto [a, b] : edges) {
    auto ia = idToIdx.find(a), ib = idToIdx.find(b);
    if (ia != idToIdx.end() && ib != idToIdx.end()) pairs.emplace_back(ia->second, ib->second);
  }
  prob.ss = lowerCsrFromPairs(sizes.size(), pairs);
  return prob;
}

// Matrix Market, symmetric (or general, symmetrized) pattern; detects blocks
static Problem loadMtx(const string& path, int maxBlock) {
  ifstream in(path);
  if (!in) throw runtime_error("cannot open " + path);
  string line;
  getline(in, line);
  while (in.peek() == '%') getline(in, line);
  int64_t nr, nc, nnz;
  in >> nr >> nc >> nnz;
  if (!in || nr != nc || nr <= 0 || nnz < 0) throw runtime_error("bad mtx header");
  getline(in, line);
  vector<vector<int32_t>> adj(nr);  // full symmetric adjacency incl. diagonal
  for (int64_t k = 0; k < nnz; k++) {
    if (!getline(in, line)) break;
    const char* s = line.c_str();
    char* e;
    int64_t i = strtoll(s, &e, 10) - 1;
    int64_t j = strtoll(e, &e, 10) - 1;
    if (i < 0 || i >= nr || j < 0 || j >= nr) {
      throw runtime_error("mtx entry " + to_string(k) + " out of range: " + line);
    }
    adj[i].push_back(j);
    if (i != j) adj[j].push_back(i);
  }
  for (int64_t i = 0; i < nr; i++) {
    adj[i].push_back(i);
    sort(adj[i].begin(), adj[i].end());
    adj[i].erase(unique(adj[i].begin(), adj[i].end()), adj[i].end());
  }
  // group consecutive rows with identical pattern (supervariables)
  vector<int64_t> blockOf(nr), sizes;
  for (int64_t i = 0; i < nr;) {
    int64_t j = i + 1;
    while (j < nr && j - i < maxBlock && adj[j] == adj[i]) j++;
    for (int64_t k = i; k < j; k++) blockOf[k] = sizes.size();
    sizes.push_back(j - i);
    i = j;
  }
  vector<pair<int64_t, int64_t>> pairs;
  for (int64_t i = 0; i < nr; i++) {
    if (i > 0 && blockOf[i] == blockOf[i - 1]) continue;  // same pattern as previous row
    for (int32_t j : adj[i]) {
      if (blockOf[j] < blockOf[i]) pairs.emplace_back(blockOf[i], blockOf[j]);
    }
  }
  adj.clear();
  Problem prob;
  prob.paramSize = sizes;
  prob.ss = lowerCsrFromPairs(sizes.size(), pairs);
  return prob;
}

// fill input blocks of A with random values making it diagonally dominant
template <typename Acc>
static void fillRandom(const Problem& p, const Acc& acc, vector<double>& data) {
  mt19937 gen(37);
  uniform_real_distribution<double> dist(-1.0, 1.0);
  int64_t n = p.paramSize.size();
  vector<double> rowAbsSum(n, 0.0);
  for (int64_t i = 0; i < n; i++) {
    for (int64_t k = p.ss.ptrs[i]; k < p.ss.ptrs[i + 1]; k++) {
      int64_t j = p.ss.inds[k];
      if (j == i) continue;
      auto b = acc.block(data.data(), i, j);
      for (int r = 0; r < b.rows(); r++)
        for (int c = 0; c < b.cols(); c++) b(r, c) = dist(gen);
      double s = b.cwiseAbs().sum();
      rowAbsSum[i] += s;
      rowAbsSum[j] += s;
    }
  }
  for (int64_t i = 0; i < n; i++) {
    auto d = acc.diagBlock(data.data(), i);
    for (int r = 0; r < d.rows(); r++) {
      for (int c = 0; c < r; c++) d(r, c) = d(c, r) = 0.1 * dist(gen);
      d(r, r) = rowAbsSum[i] + d.rows() + 1.0;
    }
  }
}

// y = A x, A given by its input blocks in factor data (before factorization)
template <typename Acc>
static void spmv(const Problem& p, const Acc& acc, const vector<double>& data,
                 const vector<double>& x, vector<double>& y) {
  using namespace Eigen;
  int64_t n = p.paramSize.size();
  y.assign(x.size(), 0.0);
  auto seg = [&](vector<double>& v, int64_t i) {
    return Map<VectorXd>(v.data() + acc.paramStart(i), acc.paramSize(i));
  };
  auto cseg = [&](const vector<double>& v, int64_t i) {
    return Map<const VectorXd>(v.data() + acc.paramStart(i), acc.paramSize(i));
  };
  for (int64_t i = 0; i < n; i++) {
    for (int64_t k = p.ss.ptrs[i]; k < p.ss.ptrs[i + 1]; k++) {
      int64_t j = p.ss.inds[k];
      if (j == i) {
        MatrixXd d = acc.diagBlock((double*)data.data(), i);
        d.triangularView<StrictlyUpper>() = d.triangularView<StrictlyLower>().transpose();
        seg(y, i) += d * cseg(x, i);
      } else {
        auto b = acc.block((double*)data.data(), i, j);
        seg(y, i) += b * cseg(x, j);
        seg(y, j) += b.transpose() * cseg(x, i);
      }
    }
  }
}

struct Opts {
  int reps = 3;
  int numThreads = 16;
  bool fast = true, cuda = false, rocm = false, cholmod = false, givenElim = true;
  bool autoElim = true;
  bool verbose = false;
  bool createOnly = false;
  bool useFloat = false;  // -float: factor and solve in single precision
  vector<string> models;  // -model: estimate the factor time with computation models
  vector<string> modes = {"exact", "fast"};  // -modes: analyses compared by -model
  string cm;        // -cm: computation model of the analysis in factor runs
  string analysis;  // -analysis exact|fast|relaxed (default: auto)
  string collect;   // -collect file: append the timings of the factor operations
};

static uint64_t hashVec(uint64_t h, const vector<int64_t>& v) {
  for (int64_t x : v) {
    h ^= (uint64_t)x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  }
  return h ^ v.size();
}

// fingerprint of the factor structure, to verify that analysis changes are neutral
static uint64_t skelHash(const Solver& solver) {
  const auto& sk = solver.skel();
  uint64_t h = 1469598103934665603ULL;
  for (auto* v : {&sk.spanStart, &sk.lumpToSpan, &sk.chainColPtr, &sk.chainRowSpan, &sk.chainData,
                  &sk.chainRowsTillEnd, &sk.boardColPtr, &sk.boardRowLump, &sk.boardChainColOrd,
                  &sk.boardRowPtr, &sk.boardColLump, &sk.boardColOrd}) {
    h = hashVec(h, *v);
  }
  h = hashVec(h, solver.paramToSpan());
  h = hashVec(h, solver.sparseEliminationRanges());
  return h;
}

// time of the factorization of `solver`'s factor estimated by `model` (no data allocated):
// supernodal part, and estimate of the sparse elimination part
static pair<double, double> modelledFactorTime(const Solver& solver,
                                               const ComputationModel& model) {
  FactorTimeEstimate e = solver.estimatedFactorTime(model);
  return {e.supernodal, e.sparse};
}

// a model by name, or "file:path" with its parameters (as written by FitModel -out)
static const ComputationModel* namedModel(const string& name) {
  static map<string, unique_ptr<ComputationModel>> fromFiles;
  if (name.rfind("file:", 0) == 0) {
    auto& m = fromFiles[name];
    if (!m) {
      ifstream in(name.substr(5));
      if (!in) throw runtime_error("cannot read model file " + name.substr(5));
      stringstream ss;
      ss << in.rdbuf();
      m.reset(new ComputationModel(parseComputationModelParams(ss.str())));
    }
    return m.get();
  }
  if (name == "cpu") return &ComputationModel::model_OpenBlas_Ryzen7_3700X;
  if (name == "cpu-mt") return &ComputationModel::model_OpenBlas_Ryzen7_3700X_16t;
  if (name == "cuda") return &ComputationModel::model_Cuda135_2080Ti;
  if (name == "rocm") return &ComputationModel::model_Rocm102_Radeon8060S;
  if (name == "rocm-device") return &ComputationModel::model_Rocm102_Radeon8060S_device;
  if (name == "metal") return &ComputationModel::model_Metal_CI_paravirtual;
  if (name == "cpu-legacy") return &ComputationModel::model_OpenBlas_i7_1185g7;
  if (name == "cuda-legacy") return &ComputationModel::model_Cuda117_2080Ti;
  throw runtime_error("unknown model " + name +
                      " (cpu, cpu-mt, cuda, rocm, rocm-device, metal, cpu-legacy, "
                      "cuda-legacy, file:path)");
}

// for each model: analysis (exact with that model, and fast) and estimated factor time
static AnalysisMode analysisMode(const string& a) {
  if (a == "exact") return AnalysisExact;
  if (a == "fast") return AnalysisFast;
  if (a == "relaxed") return AnalysisRelaxed;
  if (a == "auto" || a.empty()) return AnalysisAuto;
  throw runtime_error("unknown analysis " + a + " (auto, fast, exact, relaxed)");
}

static void runModels(const Problem& p, const Opts& o) {
  for (const string& m : o.models) {
    const ComputationModel* model = namedModel(m);
    printf("%-28s model=%-5s", p.name.c_str(), m.c_str());
    for (const string& mode : o.modes) {
      Settings settings;
      settings.backend = BackendRef;  // not used: the analysis only depends on the model
      settings.numThreads = o.numThreads;
      settings.findSparseEliminationRanges = o.autoElim;
      settings.computationModel = model;
      settings.analysis = analysisMode(mode);
      if (settings.analysis == AnalysisFast && !model->isNonNegative()) {
        printf(" %s: n/a (model with negative coefficients) |", mode.c_str());
        continue;
      }
      vector<int64_t> elimRanges;
      if (o.givenElim && p.numElim > 0) elimRanges = {0, p.numElim};
      double tCreate = 1e30;
      SolverPtr solver;
      for (int r = 0; r < o.reps; r++) {
        solver.reset();
        auto t0 = hrc::now();
        solver = createSolver(settings, p.paramSize, p.ss, elimRanges);
        tCreate = min(tCreate, tdelta(hrc::now() - t0).count());
      }
      auto [tFactor, tSparse] = modelledFactorTime(*solver, *model);
      printf(
          " %s: analysis=%9.4fs factor(model)=%9.4fs sparse(model)=%9.4fs nnzL=%lld "
          "lumps=%lld |",
          mode.c_str(), tCreate, tFactor, tSparse, (long long)solver->dataSize(),
          (long long)solver->skel().numLumps());
    }
    printf("\n");
    fflush(stdout);
  }
}

// flops of the supernodal factorization (potrf, trsm, syrk/gemm of each lump, at the scalar level
// including the explicit zeros): deterministic proxy of the factor cost, to compare analyses
static double factorFlops(const CoalescedBlockMatrixSkel& skel) {
  double flops = 0;
  for (int64_t l = 0; l < skel.numLumps(); l++) {
    double n = skel.lumpStart[l + 1] - skel.lumpStart[l];
    double colData = skel.chainData[skel.chainColPtr[l + 1]] - skel.chainData[skel.chainColPtr[l]];
    double r = colData / n - n;  // rows below the diagonal block
    flops += n * n * n / 3 + n * n * r + n * r * r;
  }
  return flops;
}

static double minOf(const vector<double>& v) { return *min_element(v.begin(), v.end()); }

// factor and solve with scalar type T, o.reps times after a warm-up: the times of each, and the
// solution of the last in `x`
template <typename T>
static void factorSolveReps(Solver& solver, BackendType backend, const Opts& o,
                            const vector<double>& data, const vector<double>& b, vector<double>& x,
                            vector<double>& tFactor, vector<double>& tSolve) {
  bool collect = !o.collect.empty();
  int64_t order = solver.order();
  vector<T> xT;
  for (int r = 0; r < o.reps + 1; r++) {
    solver.enableStats(collect && r > 0);
    vector<T> work(data.begin(), data.end());
    xT.assign(b.begin(), b.end());
    double tf, ts;
    if (backend == BackendCuda || backend == BackendRocm) {
#ifdef BASPACHO_TESTING_DEVICE
      DevMirror<T> dWork(work), dX(xT);
      cuCHECK(cudaDeviceSynchronize());
      auto t0 = hrc::now();
      solver.factor(dWork.ptr);
      cuCHECK(cudaDeviceSynchronize());
      tf = tdelta(hrc::now() - t0).count();
      t0 = hrc::now();
      solver.solve(dWork.ptr, dX.ptr, order, 1);
      cuCHECK(cudaDeviceSynchronize());
      ts = tdelta(hrc::now() - t0).count();
      dX.get(xT);
#endif
    } else {
      auto t0 = hrc::now();
      solver.factor(work.data());
      tf = tdelta(hrc::now() - t0).count();
      t0 = hrc::now();
      solver.solve(work.data(), xT.data(), order, 1);
      ts = tdelta(hrc::now() - t0).count();
    }
    if (r > 0) {  // first is warm-up
      tFactor.push_back(tf);
      tSolve.push_back(ts);
    }
  }
  x.assign(xT.begin(), xT.end());
}

// returns false if the solution is inaccurate (or not finite)
static bool runBackend(const Problem& p, const Opts& o, BackendType backend, const string& label) {
  Settings settings;
  settings.backend = backend;
  settings.numThreads = o.numThreads;
  settings.findSparseEliminationRanges = o.autoElim;
  if (!o.cm.empty()) settings.computationModel = namedModel(o.cm);
  settings.analysis = analysisMode(o.analysis);
  vector<int64_t> elimRanges;
  if (o.givenElim && p.numElim > 0) elimRanges = {0, p.numElim};

  vector<double> tCreate;
  SolverPtr solver;
  for (int r = 0; r < o.reps + 1; r++) {  // first run is "cold"
    solver.reset();
    auto t0 = hrc::now();
    solver = createSolver(settings, p.paramSize, p.ss, elimRanges);
    tCreate.push_back(tdelta(hrc::now() - t0).count());
  }
  solver->enableStats(false);
  if (o.createOnly) {
    printf(
        "%-28s %-8s create(cold)=%9.4fs create=%9.4fs nnzL=%lld lumps=%lld skelHash=%016llx "
        "flops=%.4g\n",
        p.name.c_str(), label.c_str(), tCreate[0],
        minOf(vector<double>(tCreate.begin() + 1, tCreate.end())), (long long)solver->dataSize(),
        (long long)solver->skel().numLumps(), (unsigned long long)skelHash(*solver),
        factorFlops(solver->skel()));
    return true;
  }

  auto acc = solver->accessor();
  vector<double> data(solver->dataSize(), 0.0);
  fillRandom(p, acc, data);
  int64_t order = solver->order();
  vector<double> xTrue(order), b, x;
  mt19937 gen(11);
  uniform_real_distribution<double> dist(-1.0, 1.0);
  for (auto& v : xTrue) v = dist(gen);
  spmv(p, acc, data, xTrue, b);

  vector<double> tFactor, tSolve;
  bool collect = !o.collect.empty();
  ComputationModelSamples samples;
  if (collect) {
    samples.collectFrom(*solver);
  }
  if (o.useFloat) {
    factorSolveReps<float>(*solver, backend, o, data, b, x, tFactor, tSolve);
  } else {
    factorSolveReps<double>(*solver, backend, o, data, b, x, tFactor, tSolve);
  }
  double err = 0, nrm = 0;
  for (int64_t i = 0; i < order; i++) {
    err += (x[i] - xTrue[i]) * (x[i] - xTrue[i]);
    nrm += xTrue[i] * xTrue[i];
  }
  double relErr = sqrt(err / nrm);
  if (collect) {
    solver->enableStats(false);
    samples.save(o.collect);
  }
  double createWarm = minOf(vector<double>(tCreate.begin() + 1, tCreate.end()));
  if (!o.cm.empty()) {
    auto [tm, ts] = modelledFactorTime(*solver, *namedModel(o.cm));
    printf("%-28s %-8s model(%s): factor=%9.4fs sparse=%9.4fs\n", p.name.c_str(), label.c_str(),
           o.cm.c_str(), tm, ts);
  }
  printf(
      "%-28s %-8s create(cold)=%9.4fs create=%9.4fs factor=%9.4fs solve=%9.4fs "
      "create/factor=%6.2f nnzL=%lld lumps=%lld elimRanges=%zu relErr=%.1e skelHash=%016llx "
      "flops=%.4g\n",
      p.name.c_str(), label.c_str(), tCreate[0], createWarm, minOf(tFactor), minOf(tSolve),
      createWarm / minOf(tFactor), (long long)solver->dataSize(),
      (long long)solver->skel().numLumps(), solver->sparseEliminationRanges().size(), relErr,
      (unsigned long long)skelHash(*solver), factorFlops(solver->skel()));
  fflush(stdout);
  if (!(relErr <= (o.useFloat ? 1e-2 : 1e-6))) {  // also NaN
    fprintf(stderr, "ERROR: large relative error %g on %s/%s\n", relErr, p.name.c_str(),
            label.c_str());
    return false;
  }
  return true;
}

static void help() {
  cout << "InitBench (-bal f.txt | -g2o f.g2o | -mtx f.mtx | -blk f.blk | -gen spec) [options]\n"
       << "  -name s       name to print\n"
       << "  -reps n       repetitions (default 3)\n"
       << "  -t n          num threads for BackendFast (default 16)\n"
       << "  -cuda         also run BackendCuda\n"
       << "  -rocm         also run BackendRocm\n"
       << "  -createOnly   only benchmark solver creation\n"
       << "  -nofast       skip BackendFast\n"
       << "  -float        factor and solve in single precision (default double)\n"
       << "  -cholmod      also run CHOLMOD (analysis+factor)\n"
       << "  -noGivenElim  for BAL, don't pass the points as a given elimination range\n"
       << "  -noAutoElim   disable automatic detection of sparse elimination ranges\n"
       << "  -grid3d n bs  synthetic n^3 grid, block size bs, 27-point stencil\n"
       << "  -gen spec     synthetic problem (eg. knn3d:20000:8:3, see GenProblem -h)\n"
       << "  -blk f        problem written by GenProblem\n"
       << "  -model list   only analysis, factor time estimated by the computation models in the\n"
       << "                comma separated list (cpu, cpu-mt, cuda, rocm, rocm-device, metal, "
          "cpu-legacy,\n"
       << "                cuda-legacy, file:path), exact and fast\n"
       << "  -cm name      computation model of the analysis in factor runs (and its estimate)\n"
       << "  -analysis a   fast, exact or relaxed (default auto)\n"
       << "  -modes list   analyses compared by -model (default exact,fast)\n"
       << "  -collect f    append the timings of the factor operations to f (input of FitModel)\n"
       << "  -maxbs n      max detected block size for -mtx (default 16)\n";
}

static int run(int argc, char* argv[]) {
  Opts o;
  string bal, g2o, mtx, blk, name;
  int64_t gridN = 0, gridBs = 3;
  string genSpec;
  int maxbs = 16;
  for (int i = 1; i < argc; i++) {
    string a = argv[i];
    auto next = [&]() -> string {
      if (i + 1 >= argc) throw runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "-bal") bal = next();
    else if (a == "-g2o") g2o = next();
    else if (a == "-mtx") mtx = next();
    else if (a == "-blk")
      blk = next();
    else if (a == "-grid3d") gridN = stoi(next()), gridBs = stoi(next());
    else if (a == "-gen")
      genSpec = next();
    else if (a == "-modes") {
      stringstream ms(next());
      string m;
      o.modes.clear();
      while (getline(ms, m, ',')) o.modes.push_back(m);
    } else if (a == "-cm")
      o.cm = next();
    else if (a == "-analysis")
      o.analysis = next();
    else if (a == "-collect")
      o.collect = next();
    else if (a == "-model") {
      stringstream ms(next());
      string m;
      while (getline(ms, m, ',')) o.models.push_back(m);
    } else if (a == "-name")
      name = next();
    else if (a == "-reps") o.reps = stoi(next());
    else if (a == "-t") o.numThreads = stoi(next());
    else if (a == "-cuda") o.cuda = true;
    else if (a == "-rocm")
      o.rocm = true;
    else if (a == "-createOnly") o.createOnly = true;
    else if (a == "-nofast") o.fast = false;
    else if (a == "-float")
      o.useFloat = true;
    else if (a == "-cholmod") o.cholmod = true;
    else if (a == "-noGivenElim") o.givenElim = false;
    else if (a == "-noAutoElim") o.autoElim = false;
    else if (a == "-maxbs") maxbs = stoi(next());
    else {
      help();
      return a == "-h" ? 0 : 1;
    }
  }
  if (o.reps < 1 || o.numThreads < 1 || maxbs < 1 || gridN < 0 || gridBs < 1) {
    fprintf(stderr, "invalid option: -reps, -t, -maxbs and the -grid3d sizes must be positive\n");
    return 1;
  }
  Problem p;
  auto t0 = hrc::now();
  if (!bal.empty()) p = loadBal(bal, 9, 3), p.name = bal;
  else if (!g2o.empty()) p = loadG2o(g2o), p.name = g2o;
  else if (!mtx.empty()) p = loadMtx(mtx, maxbs), p.name = mtx;
  else if (!blk.empty())
    p = loadProblem(blk);
  else if (gridN > 0) {
    p = generateProblem("grid3d:" + to_string(gridN) + ":" + to_string(gridBs));
    p.name = "grid3d_" + to_string(gridN) + "_bs" + to_string(gridBs);
  } else if (!genSpec.empty())
    p = generateProblem(genSpec);
  else {
    help();
    return 1;
  }
  if (!name.empty()) p.name = name;
  else if (p.name.find('/') != string::npos) p.name = p.name.substr(p.name.find_last_of('/') + 1);
  int64_t totSize = 0;
  for (auto s : p.paramSize) totSize += s;
  fprintf(stderr, "# %s: %zu blocks, order %lld, %zu block-nnz (lower), loaded in %.2fs\n",
          p.name.c_str(), p.paramSize.size(), (long long)totSize, p.ss.inds.size(),
          tdelta(hrc::now() - t0).count());

  bool ok = true;
  if (!o.models.empty()) {
    runModels(p, o);
    return 0;
  }
  if (o.fast) ok &= runBackend(p, o, BackendFast, "fast" + to_string(o.numThreads));
#ifdef BASPACHO_TESTING_DEVICE
  // the device backend of the build (CUDA or ROCm), if asked for
  if (testing_utils::kDeviceBackend == BackendCuda ? o.cuda : o.rocm) {
    {  // init the device context outside of timings
      Settings s;
      s.backend = testing_utils::kDeviceBackend;
      auto warm = createSolver(s, {1}, SparseStructure({0, 1}, {0}));
    }
    ok &= runBackend(p, o, testing_utils::kDeviceBackend, testing_utils::kDeviceLabel);
  }
#endif
#ifdef BASPACHO_HAVE_CHOLMOD
  if (o.cholmod) {
    auto res = benchmarkCholmodSolve(p.paramSize, p.ss, {}, 0);
    printf("%-28s %-8s analysis=%9.4fs factor=%9.4fs analysis/factor=%6.2f\n", p.name.c_str(),
           "cholmod", res.analysisTime, res.factorTime, res.analysisTime / res.factorTime);
  }
#endif
  return ok ? 0 : 1;  // inaccurate solutions fail (eg. in CI)
}

int main(int argc, char* argv[]) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
