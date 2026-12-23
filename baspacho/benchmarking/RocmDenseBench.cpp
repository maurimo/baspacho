/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The dense operations of the ROCm backend (Cholesky of a block, triangular solve, product), for
// a range of sizes, with each of their implementations: the BLAS of the host (or Eigen, in a build
// without BLAS) in place, where the host accesses device memory, hipSOLVER/hipBLAS, the recursive
// ones of the backend, and what the backend selects with its current options. It is what the
// default sizes in RocmDense.cpp were chosen with: run it to tune `RocmOptions` for another GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "baspacho/baspacho/RocmDense.h"

using namespace BaSpaCho;
using namespace std;
using hrc = chrono::high_resolution_clock;

static double secondsSince(hrc::time_point start) {
  return chrono::duration<double>(hrc::now() - start).count();
}

struct Handles {
  hipblasHandle_t blas = nullptr;
  hipsolverDnHandle_t solver = nullptr;
  Handles() {
    cublasCHECK(hipblasCreate(&blas));
    cusolverCHECK(hipsolverDnCreate(&solver));
  }
  ~Handles() {
    hipblasDestroy(blas);
    hipsolverDnDestroy(solver);
  }
};

// One implementation of the operations: a RocmDense created with the options modified by `set`
struct Variant {
  string name;
  bool available = true;
  unique_ptr<RocmDense> dense;

  Variant(const string& name, const Handles& handles, bool available,
          const function<void(RocmOptions&)>& set)
      : name(name), available(available) {
    RocmOptions saved = rocmOptions();
    set(rocmOptions());
    dense = make_unique<RocmDense>(handles.blas, handles.solver);
    rocmOptions() = saved;
  }
};

static void forBoth(RocmOptions& opts, const function<void(RocmDenseTuning&)>& set) {
  set(opts.tuningFloat);
  set(opts.tuningDouble);
}

static const int64_t kNever = numeric_limits<int64_t>::max();
static const double kAlways = numeric_limits<double>::max();

template <typename T>
struct Bench {
  Handles handles;
  vector<Variant> variants;
  vector<bool> skipped;  // variants which are not measured (all are if empty)
  int minReps, maxReps;
  double repSeconds;

  enum { HostVariant = 0, DeviceVariant = 2, NoHostVariant = 3 };  // indices in `variants`

  bool measured(size_t i) const {
    return variants[i].available && (skipped.empty() || !skipped[i]);
  }

  Bench(int minReps, int maxReps, double repSeconds)
      : minReps(minReps), maxReps(maxReps), repSeconds(repSeconds) {
    bool host = rocmDenseConfig(false).hostMemory;
    // everything by the BLAS of the host
    variants.emplace_back("host", handles, host, [](RocmOptions& o) {
      forBoth(o, [](RocmDenseTuning& t) {
        t.hostPotrfMaxSize = t.hostNarrowTrsmMaxSize = kNever;
        t.hostTrsmMaxWork = t.hostGemmMaxWork = kAlways;
      });
    });
    // hipSOLVER and hipBLAS, as they are
    variants.emplace_back("library", handles, true, [](RocmOptions& o) {
      o.hostMemory = o.hipblaslt = RocmOptions::Off;
      forBoth(
          o, [](RocmDenseTuning& t) { t.recursivePotrfMinSize = t.recursiveTrsmMinSize = kNever; });
    });
    // the device implementations of the backend, with the current options: the host has at
    // most the leaves of the Cholesky (if it has them with these options)
    variants.emplace_back("device", handles, true, [](RocmOptions& o) {
      for (bool dbl : {false, true}) {
        RocmDenseTuning current = rocmDenseConfig(dbl).tuning;
        RocmDenseTuning& t = dbl ? o.tuningDouble : o.tuningFloat;
        t.hostPotrfMaxSize =
            current.hostPotrfMaxSize >= current.potrfLeafSize ? current.potrfLeafSize : 0;
        t.hostTrsmMaxWork = t.hostGemmMaxWork = 0;
      }
    });
    // the same without the host (as with a discrete GPU)
    variants.emplace_back("device, no host", handles, host,
                          [](RocmOptions& o) { o.hostMemory = RocmOptions::Off; });
    // what the backend does
    variants.emplace_back("backend", handles, true, [](RocmOptions&) {});
  }

  // best time of `run`, each preceded by `prepare` (not timed)
  double time(const function<void()>& prepare, const function<void()>& run) {
    double best = numeric_limits<double>::max(), total = 0;
    for (int rep = 0; rep < maxReps && (rep < minReps || total < repSeconds); rep++) {
      prepare();
      cuCHECK(hipDeviceSynchronize());
      auto start = hrc::now();
      run();
      cuCHECK(hipDeviceSynchronize());
      double t = secondsSince(start);
      best = min(best, t);
      total += t;
    }
    return best;
  }

  void header(const char* title, const char* sizes) {
    printf("\n%s, %s precision: GFlop/s (ms)\n%-18s", title,
           sizeof(T) == sizeof(double) ? "double" : "single", sizes);
    for (const Variant& v : variants) {
      printf(" %19s", v.name.c_str());
    }
    printf("\n");
  }

  void row(const string& sizes, double flops, const vector<double>& times) {
    printf("%-18s", sizes.c_str());
    size_t best = 0;
    for (size_t i = 0; i + 1 < times.size(); i++) {  // (not the last: it repeats one of them)
      if (times[i] < times[best]) {
        best = i;
      }
    }
    for (size_t i = 0; i < times.size(); i++) {
      if (times[i] == numeric_limits<double>::max()) {
        printf(" %19s", "-");
      } else {
        printf(" %7.0f (%8.3f)%c", flops / times[i] * 1e-9, times[i] * 1e3, i == best ? '*' : ' ');
      }
    }
    printf("\n");
    fflush(stdout);
  }

  // symmetric positive definite, column-major
  vector<T> randomSpd(int64_t n) {
    mt19937 gen(n);
    uniform_real_distribution<double> dis(-1.0, 1.0);
    vector<T> a(n * n);
    for (int64_t j = 0; j < n; j++) {
      for (int64_t i = 0; i <= j; i++) {
        a[j * n + i] = a[i * n + j] = dis(gen);
      }
      a[j * n + j] += 2.0 * n;
    }
    return a;
  }

  vector<double> potrfTimes(int64_t n) {
    DevMirror<T> pristine(randomSpd(n)), a;
    a.resizeToAtLeast(n * n);
    vector<double> times;
    for (size_t i = 0; i < variants.size(); i++) {
      times.push_back(!measured(i) ? numeric_limits<double>::max()
                                   : time(
                                         [&] {
                                           cuCHECK(hipMemcpy(a.ptr, pristine.ptr, n * n * sizeof(T),
                                                             hipMemcpyDeviceToDevice));
                                         },
                                         [&] { variants[i].dense->potrf(n, a.ptr, n); }));
    }
    return times;
  }

  vector<double> trsmTimes(int64_t n, int64_t k) {
    vector<T> hostU = randomSpd(n), hostB(n * k);
    for (int64_t i = 0; i < n * k; i++) {
      hostB[i] = T((i * 2654435761u % 2001) / 1000.0 - 1.0);
    }
    DevMirror<T> u(hostU), pristine(hostB), b;
    b.resizeToAtLeast(n * k);
    vector<double> times;
    for (size_t i = 0; i < variants.size(); i++) {
      times.push_back(!measured(i)
                          ? numeric_limits<double>::max()
                          : time(
                                [&] {
                                  cuCHECK(hipMemcpy(b.ptr, pristine.ptr, n * k * sizeof(T),
                                                    hipMemcpyDeviceToDevice));
                                },
                                [&] { variants[i].dense->trsm(n, k, u.ptr, n, b.ptr, n); }));
    }
    return times;
  }

  vector<double> gemmTimes(int64_t m, int64_t n, int64_t k) {
    vector<T> hostB(k * n);
    for (int64_t i = 0; i < k * n; i++) {
      hostB[i] = T((i * 2654435761u % 2001) / 1000.0 - 1.0);
    }
    DevMirror<T> b(hostB), c;
    c.resizeToAtLeast(m * n);
    vector<double> times;
    for (size_t i = 0; i < variants.size(); i++) {
      times.push_back(!measured(i) ? numeric_limits<double>::max()
                                   : time([] {},
                                          [&] {
                                            variants[i].dense->gemm(m, n, k, T(1), b.ptr, k, b.ptr,
                                                                    k, T(0), c.ptr, m);
                                          }));
    }
    return times;
  }

  void potrf(const vector<int64_t>& sizes) {
    header("Cholesky of a n x n block", "n");
    for (int64_t n : sizes) {
      row(to_string(n), double(n) * n * n / 3, potrfTimes(n));
    }
  }

  // k = n * kNum / kDen columns
  void trsm(const vector<int64_t>& sizes, int64_t kNum, int64_t kDen) {
    stringstream title;
    if (kNum == 0) {
      title << "triangular solve of k = 1 column (as in the solve) with a n x n block";
    } else {
      title << "triangular solve of k = n" << (kNum > 1 ? " * " + to_string(kNum) : "")
            << (kDen > 1 ? " / " + to_string(kDen) : "") << " columns with a n x n block";
    }
    header(title.str().c_str(), "n, k");
    for (int64_t n : sizes) {
      int64_t k = max(n * kNum / kDen, int64_t(1));
      row(to_string(n) + ", " + to_string(k), double(n) * n * k, trsmTimes(n, k));
    }
  }

  // C (m x n) = A^T B with k rows, m = n * mNum / mDen, k = n * kNum / kDen
  void gemm(const vector<int64_t>& sizes, int64_t mNum, int64_t mDen, int64_t kNum, int64_t kDen) {
    header("product C (m x n) = A^T B (A, B with k rows)", "m, n, k");
    for (int64_t n : sizes) {
      int64_t m = max(n * mNum / mDen, int64_t(1)), k = max(n * kNum / kDen, int64_t(1));
      row(to_string(m) + ", " + to_string(n) + ", " + to_string(k), 2.0 * m * n * k,
          gemmTimes(m, n, k));
    }
  }

  // The size up to which the host is the faster: `work(n)` of the last of `sizes` (increasing)
  // before the device wins at two sizes in a row. 0 if the host never wins, `always` if the
  // device never does. `times(n)`: the times of the variants at size n.
  double crossover(const char* what, const vector<int64_t>& sizes,
                   const function<vector<double>(int64_t)>& times,
                   const function<double(int64_t)>& work, double always) {
    double last = 0;
    int deviceWins = 0;
    printf("  %-28s", what);
    for (int64_t n : sizes) {
      vector<double> t = times(n);
      bool hostWins = t[HostVariant] <= 1.02 * t[DeviceVariant];  // (ties to the host)
      printf(" %ld:%s", (long)n, hostWins ? "host" : "device");
      fflush(stdout);
      if (hostWins) {
        deviceWins = 0;
        last = work(n);
      } else if (++deviceWins == 2) {
        printf("\n");
        return last;
      }
    }
    printf("\n");
    return deviceWins == 0 ? always : last;
  }

  // The sizes of the tuning at which the operations pass from the host to the device, measured
  // (as items of BASPACHO_ROCM_TUNING). The work of the triangular solves and of the products is
  // the geometric mean of the ones found with two shapes. (The operations are measured one at a
  // time: within a factorization, where the GPU is idle between its operations, the host stays
  // the faster up to 2-3 times these works on the machine of the defaults.)
  string tune(const vector<int64_t>& sizes) {
    skipped.assign(variants.size(), true);
    skipped[HostVariant] = skipped[DeviceVariant] = skipped[NoHostVariant] = false;
    // the Cholesky of the device has its leaves computed by the host with some options: up to
    // their size, the alternative to the host is the device without the host
    int64_t hostLeafSize =
        variants[DeviceVariant].dense->template config<T>().tuning.hostPotrfMaxSize;
    const double always = 1e18;
    auto mean = [&](double x, double y) {
      return x >= always && y >= always ? always : sqrt(min(x, always) * min(y, always));
    };
    printf("%s precision\n", sizeof(T) == sizeof(double) ? "double" : "single");
    double potrfSize = crossover(
        "Cholesky, n:", sizes,
        [&](int64_t n) {
          vector<double> t = potrfTimes(n);
          if (n <= hostLeafSize) {
            t[DeviceVariant] = t[NoHostVariant];
          }
          return t;
        },
        [](int64_t n) { return double(n); }, always);
    skipped[NoHostVariant] = true;
    double trsmWork =
        mean(crossover(
                 "triangular solve, k = n:", sizes, [&](int64_t n) { return trsmTimes(n, n); },
                 [](int64_t n) { return double(n) * n * n; }, always),
             crossover(
                 "triangular solve, k = n / 8:", sizes,
                 [&](int64_t n) { return trsmTimes(n, max(n / 8, int64_t(1))); },
                 [](int64_t n) { return double(n) * n * max(n / 8, int64_t(1)); }, always));
    double narrowSize = crossover(
        "triangular solve, k = 1:", sizes, [&](int64_t n) { return trsmTimes(n, 1); },
        [](int64_t n) { return double(n); }, always);
    double gemmWork =
        mean(crossover(
                 "product, m = k = n:", sizes, [&](int64_t n) { return gemmTimes(n, n, n); },
                 [](int64_t n) { return double(n) * n * n; }, always),
             crossover(
                 "product, m = n, k = n / 8:", sizes,
                 [&](int64_t n) { return gemmTimes(n, n, max(n / 8, int64_t(1))); },
                 [](int64_t n) { return double(n) * n * max(n / 8, int64_t(1)); }, always));
    skipped.clear();
    char items[256];
    const char* prefix = sizeof(T) == sizeof(double) ? "d." : "f.";
    snprintf(items, sizeof(items),
             "%shostPotrfMaxSize=%.4g,%shostTrsmMaxWork=%.3g,%shostNarrowTrsmMaxSize=%.4g,"
             "%shostGemmMaxWork=%.3g",
             prefix, potrfSize, prefix, trsmWork, prefix, narrowSize, prefix, gemmWork);
    return items;
  }
};

static vector<int64_t> parseSizes(const string& arg) {
  vector<int64_t> sizes;
  stringstream ss(arg);
  string item;
  while (getline(ss, item, ',')) {
    sizes.push_back(stoll(item));
  }
  return sizes;
}

static void help() {
  cout << "rocm_dense_bench [-tune] [-t s|d|sd] [-o potrf,trsm,gemm] [-n sizes] [-r minReps]\n"
       << "  -t  scalar types: s (single), d (double); default sd\n"
       << "  -o  operations, default all\n"
       << "  -n  sizes, as 64,128,256; default 32 ... 8192 (4096 in double)\n"
       << "  -r  minimum repetitions of each measure (default 3), the best is reported\n"
       << "  -tune  with a GPU whose memory the host accesses: instead of the tables, finds\n"
       << "      the sizes up to which the host is faster than the device for each operation,\n"
       << "      and prints them as a value of BASPACHO_ROCM_TUNING\n"
       << "The options of the backend are the ones of the environment (BASPACHO_ROCM_*)." << endl;
}

template <typename T>
static string tune(vector<int64_t> sizes, int minReps) {
  if (sizes.empty()) {
    sizes = {32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096};
  }
  Bench<T> bench(minReps, 200, 0.05);
  return bench.tune(sizes);
}

template <typename T>
static void run(const string& ops, vector<int64_t> sizes, int minReps) {
  if (sizes.empty()) {
    int64_t maxSize = sizeof(T) == sizeof(double) ? 4096 : 8192;
    for (int64_t n = 32; n <= maxSize; n *= 2) {
      sizes.push_back(n);
      if (n >= 256 && n * 3 / 2 <= maxSize) {
        sizes.push_back(n * 3 / 2);
      }
    }
  }
  Bench<T> bench(minReps, 200, 0.05);
  if (ops.find("potrf") != string::npos) {
    bench.potrf(sizes);
  }
  if (ops.find("trsm") != string::npos) {
    bench.trsm(sizes, 1, 1);
    bench.trsm(sizes, 1, 8);
    bench.trsm(sizes, 0, 1);  // one column
  }
  if (ops.find("gemm") != string::npos) {
    bench.gemm(sizes, 1, 1, 1, 1);
    bench.gemm(sizes, 1, 1, 1, 8);
    bench.gemm(sizes, 1, 8, 1, 8);
    bench.gemm(sizes, 0, 1, 1, 1);  // one row of the result, as in the solve
  }
}

int main(int argc, char* argv[]) {
  string types = "sd", ops = "potrf,trsm,gemm";
  vector<int64_t> sizes;
  int minReps = 3;
  bool tuning = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-tune")) {
      tuning = true;
    } else if (!strcmp(argv[i], "-t") && i + 1 < argc) {
      types = argv[++i];
    } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
      ops = argv[++i];
    } else if (!strcmp(argv[i], "-n") && i + 1 < argc) {
      sizes = parseSizes(argv[++i]);
    } else if (!strcmp(argv[i], "-r") && i + 1 < argc) {
      minReps = stoi(argv[++i]);
    } else {
      help();
      return strcmp(argv[i], "-h") ? 1 : 0;
    }
  }

  const RocmDeviceTraits& traits = rocmDeviceTraits();
  cout << "device: " << traits.arch << (traits.integrated ? ", integrated" : "")
       << ", host access to device memory: " << (traits.hostMemory ? "yes" : "no")
       << "\nbuilt with host BLAS: " << (rocmHostBlasAvailable() ? "yes" : "no")
       << ", with hipBLASLt: " << (rocmHipblasltAvailable() ? "yes" : "no") << endl;
  for (bool dbl : {false, true}) {
    RocmDenseConfig c = rocmDenseConfig(dbl);
    cout << (dbl ? "double" : "single") << " precision: hostMemory=" << c.hostMemory
         << " hipblaslt=" << c.hipblaslt << " hostPotrfMaxSize=" << c.tuning.hostPotrfMaxSize
         << " hostTrsmMaxWork=" << c.tuning.hostTrsmMaxWork
         << " hostNarrowTrsmMaxSize=" << c.tuning.hostNarrowTrsmMaxSize
         << " hostGemmMaxWork=" << c.tuning.hostGemmMaxWork
         << " hostAssembleMaxSize=" << c.tuning.hostAssembleMaxSize
         << " recursivePotrfMinSize=" << c.tuning.recursivePotrfMinSize
         << " recursiveTrsmMinSize=" << c.tuning.recursiveTrsmMinSize
         << " potrfLeafSize=" << c.tuning.potrfLeafSize << " trsmLeafSize=" << c.tuning.trsmLeafSize
         << " syrkLeafSize=" << c.tuning.syrkLeafSize
         << " hipblasltMinWork=" << c.tuning.hipblasltMinWork << endl;
  }
  if (tuning) {
    if (!rocmDenseConfig(false).hostMemory) {
      cout << "the host does not access device memory: all the operations are of the device"
           << endl;
      return 0;
    }
    cout << "the faster of the host and the device by size (until the device wins twice):" << endl;
    string items;
    if (types.find('s') != string::npos) {
      items = tune<float>(sizes, minReps);
    }
    if (types.find('d') != string::npos) {
      items += (items.empty() ? "" : ",") + tune<double>(sizes, minReps);
    }
    cout << "\nThe sizes up to which the operations are computed by the host on this machine:\n"
         << "BASPACHO_ROCM_TUNING=\"" << items << "\"\n"
         << "(in the environment, or the same values in rocmOptions(); a computation model is to "
            "be fitted with them set)"
         << endl;
    return 0;
  }

  cout << "columns: host = BLAS/LAPACK (or Eigen) of the host in place; library = "
          "hipSOLVER/hipBLAS; "
          "device = the device implementation of the backend; backend = what the backend "
          "selects. * = the fastest"
       << endl;

  if (types.find('s') != string::npos) {
    run<float>(ops, sizes, minReps);
  }
  if (types.find('d') != string::npos) {
    run<double>(ops, sizes, minReps);
  }
  return 0;
}
