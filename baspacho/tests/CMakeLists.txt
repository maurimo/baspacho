
add_baspacho_test(AccessorTest AccessorTest.cpp)
add_baspacho_test(CoalescedBlockMatrixTest CoalescedBlockMatrixTest.cpp)
add_baspacho_test(CreateSolverTest CreateSolverTest.cpp)
add_baspacho_test(SparseStructureTest SparseStructureTest.cpp)
add_baspacho_test(EliminationTreeTest EliminationTreeTest.cpp)
add_baspacho_test(MergeOptimizerTest MergeOptimizerTest.cpp)
add_baspacho_test(ComputationModelFitTest ComputationModelFitTest.cpp)
add_baspacho_test(FactorTest FactorTest.cpp)
add_baspacho_test(SolveTest SolveTest.cpp)
add_baspacho_test(MathUtilsTest MathUtilsTest.cpp)
add_baspacho_test(StatsTest StatsTest.cpp)
add_baspacho_test(AnalysisThreadsTest AnalysisThreadsTest.cpp)
add_baspacho_test(PartialFactorSolveTest PartialFactorSolveTest.cpp)
# level scheduling of the Metal solves (plain C++, tested everywhere; the name must not match
# "Metal", the Metal CI job selects the device tests with -R Metal)
add_baspacho_test(SolveLevelsTest SolveLevelsTest.cpp)
add_baspacho_test(SolveContextTest SolveContextTest.cpp)
add_baspacho_test(FactorCheckedTest FactorCheckedTest.cpp)
add_baspacho_test(ThreadIndependenceTest ThreadIndependenceTest.cpp)
add_baspacho_test(PartialSolveManyTest PartialSolveManyTest.cpp)
add_baspacho_test(SelectedInverseTest SelectedInverseTest.cpp)

# The tests of the CUDA backend, and of the ROCm backend (built from the same sources): the test
# suites are named after the backend of the build (CudaFactor.* or RocmFactor.*, ...), see
# testing/TestingDevice.h
if(BASPACHO_USE_CUBLAS OR BASPACHO_USE_ROCM)
add_baspacho_test(CudaFactorTest CudaFactorTest.cpp)
add_baspacho_test(CudaSolveTest CudaSolveTest.cpp)
add_baspacho_test(BatchedCudaFactorTest BatchedCudaFactorTest.cpp)
add_baspacho_test(BatchedCudaSolveTest BatchedCudaSolveTest.cpp)
add_baspacho_test(CudaPartialTest CudaPartialTest.cpp)
add_baspacho_test(CudaFactorCheckedTest CudaFactorCheckedTest.cpp)
add_baspacho_test(CudaSolverTest CudaSolverTest.cpp)
endif()

if(BASPACHO_USE_ROCM)
# the dense operations of the ROCm backend, with each of their implementations
add_baspacho_test(RocmDenseTest RocmDenseTest.cpp)
endif()

if(BASPACHO_USE_METAL)
# Metal tests - float only (Metal lacks double precision support)
add_baspacho_test(MetalFactorTest MetalFactorTest.cpp)
add_baspacho_test(MetalSolveTest MetalSolveTest.cpp)
add_baspacho_test(MetalPartialTest MetalPartialTest.cpp)
add_baspacho_test(MetalSolverTest MetalSolverTest.cpp)
add_baspacho_test(MetalDenseTest MetalDenseTest.cpp)
add_baspacho_test(MetalRobustnessTest MetalRobustnessTest.cpp)
add_baspacho_test(MetalComputationModelTest MetalComputationModelTest.cpp)
add_baspacho_test(MetalFactorCheckedTest MetalFactorCheckedTest.cpp)
# batched (std::vector<float*>) Metal operations are not implemented yet
endif()