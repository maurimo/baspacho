
add_library(BAL_utils BaAtLarge.cpp)

set(BAL_bench_sources BaAtLargeBench.cpp)
set(BAL_opt_sources BaAtLargeOptimizer.cpp)
set(bench_sources Bench.cpp)

if(HAVE_CHOLMOD)
    list(APPEND BAL_bench_sources
         BenchCholmod.cpp)
    list(APPEND bench_sources
         BenchCholmod.cpp)
endif()

add_executable(BAL_bench ${BAL_bench_sources})
target_link_libraries (BAL_bench ${BASPACHO_LIBRARY} testing BAL_utils)

add_executable(BAL_opt ${BAL_opt_sources})
target_link_libraries (BAL_opt ${BASPACHO_LIBRARY} testing BAL_utils)

add_executable(bench ${bench_sources})
target_link_libraries (bench ${BASPACHO_LIBRARY} testing)

add_executable(solve_context_bench SolveContextBench.cpp)
target_link_libraries (solve_context_bench ${BASPACHO_LIBRARY} testing)

add_executable(partial_solve_many_bench PartialSolveManyBench.cpp)
target_link_libraries (partial_solve_many_bench ${BASPACHO_LIBRARY} testing)

add_executable(selected_inverse_bench SelectedInverseBench.cpp)
target_link_libraries (selected_inverse_bench ${BASPACHO_LIBRARY} testing)

if(HAVE_CHOLMOD)
  target_link_libraries (BAL_bench ${CHOLMOD_LIBRARIES})
  target_link_libraries (bench ${CHOLMOD_LIBRARIES})
endif()
set(init_bench_sources InitBench.cpp ProblemGen.cpp)
if(HAVE_CHOLMOD)
  list(APPEND init_bench_sources BenchCholmod.cpp)
endif()
add_executable(InitBench ${init_bench_sources})
target_link_libraries(InitBench ${BASPACHO_LIBRARY} testing)

add_executable(GenProblem GenProblem.cpp ProblemGen.cpp)
target_link_libraries(GenProblem ${BASPACHO_LIBRARY})

add_executable(FitModel FitModel.cpp)
target_link_libraries(FitModel ${BASPACHO_LIBRARY})
if(HAVE_CHOLMOD)
  target_link_libraries(InitBench ${CHOLMOD_LIBRARIES})
endif()

if(BASPACHO_USE_ROCM)
  # the dense operations of the ROCm backend by size and implementation (see RocmOptions.h)
  add_executable(rocm_dense_bench RocmDenseBench.cpp)
  target_link_libraries(rocm_dense_bench ${BASPACHO_LIBRARY})
endif()
