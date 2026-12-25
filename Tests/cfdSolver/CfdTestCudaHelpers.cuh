/**
 * @file CfdTestCudaHelpers.cuh
 * @brief Shared CUDA-device helpers for the kernel-launch GoogleTest files
 * (physics/DiagnosticsNusseltKernelTest.cu, physics/ElectromagneticForceKernelLaunchTest.cu,
 * physics/RightHandSidesKernelLaunchTest.cu) and for the tests that ask which GPU holds memory,
 * how much of it is free, and that leave the thread on the GPU it was using
 * (fields/RemoteCopiesTest.cu, physics/ResultBatchTest.cu, resources/ResourceEstimateRunsTest.cu,
 * resources/SpeedMeasurementTest.cu, setup/DeviceMeshTest.cu).
 *
 * Kept separate from CfdTestHelpers.h, which every host-only .cpp test also
 * includes and which deliberately never pulls in <cuda_runtime.h> or needs
 * nvcc to parse -- folding these CUDA-only helpers in there would force a
 * CUDA toolchain onto every host-only test file for no reason.
 */
#ifndef CFDSOLVER_TESTS_CFDTESTCUDAHELPERS_CUH
#define CFDSOLVER_TESTS_CFDTESTCUDAHELPERS_CUH

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "deviceArrays/headers/Support/GpuIndex.cuh"

namespace cfdtest {

/**
 * @brief Makes `device` the GPU that the calling thread uses, the one way that the tests move a thread.
 *
 * GpuIndex remembers which GPU each thread is on, and does not ask CUDA again. A thread moved with cudaSetDevice() behind its back is on another GPU than GpuIndex
 * believes, and the next GpuIndex::switchDevice() to the GPU it believes in does nothing: the work is launched with the other GPU current.
 * @param device The GPU to use.
 */
inline void moveThreadTo(int device) { GpuIndex(static_cast<size_t>(device)).switchDevice(); }

/**
 * @return The GPU that CUDA itself says the calling thread is using; nothing if CUDA cannot say, as on a computer without a GPU.
 *
 * The tests ask CUDA and not GpuIndex, because they check what GpuIndex, and the code that moves threads through it, believe against what is so.
 */
inline std::optional<int> gpuOfTheThread() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return std::nullopt;
    return device;
}

/// @return The bytes of free memory on GPU `device`, asked on that GPU; the thread stays on the GPU it was using.
inline uint64_t freeBytesOf(int device) {
    return GpuIndex::switchDevice(GpuIndex(static_cast<size_t>(device)), [] {
        size_t free = 0, total = 0;
        EXPECT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
        return static_cast<uint64_t>(free);
    });
}

/// @return The GPU whose memory holds `devicePointer`.
inline int gpuHolding(const void* devicePointer) {
    cudaPointerAttributes attributes;
    EXPECT_EQ(cudaSuccess, cudaPointerGetAttributes(&attributes, devicePointer));
    return attributes.device;
}

/**
 * @brief The fixture of every test that asks about GPUs or runs on them: each test finds the thread using the GPU it was using, and leaves it using that GPU.
 *
 * Moving the thread with moveThreadTo(), or running a simulation on several GPUs, leaves the thread on another GPU. The tests that run after these expect the thread where it
 * was, as they would find it if these had not run.
 */
class RestoresTheCurrentGpu : public testing::Test {
protected:
    /// @brief Remembers the GPU that is current when the test starts, if CUDA says which it is.
    void SetUp() override { current_ = gpuOfTheThread(); }
    /// @brief Makes the remembered GPU current again.
    void TearDown() override {
        if (current_) moveThreadTo(*current_);
    }

private:
    std::optional<int> current_;
};

/// @brief Allocates device memory and copies `hostData` into it, or returns
/// nullptr on failure.
inline double* ToDevice(const std::vector<double>& hostData) {
    double* devicePtr = nullptr;
    if (cudaMalloc(&devicePtr, hostData.size() * sizeof(double)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(devicePtr, hostData.data(), hostData.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return devicePtr;
}

/// @brief Downloads `count` elements from a device buffer into a new host vector.
inline std::vector<double> FromDevice(double* devicePtr, size_t count) {
    std::vector<double> hostData(count);
    EXPECT_EQ(cudaSuccess, cudaMemcpy(hostData.data(), devicePtr, count * sizeof(double), cudaMemcpyDeviceToHost))
        << "CUDA call failed: cudaMemcpy(download)";
    return hostData;
}

/// @brief threadPerCell's real geometry for a non-reduction, full-volume
/// kernel: 8 threads per block on every axis, block count ceil-divided by
/// 8. No shared memory -- for a kernel with a shared-memory reduction
/// buffer to size (e.g. nusseltKernel), see DiagnosticsNusseltKernelTest.cu's
/// own KernelLaunchGeometry instead.
struct LaunchGeometry {
    dim3 blocks, threads;
    /// @return The blocks that cover nx by ny by nz cells with 8 by 8 by 8 threads each.
    static LaunchGeometry For(int nx, int ny, int nz) {
        dim3 threads(8, 8, 8);
        dim3 blocks((nx + 7) / 8, (ny + 7) / 8, (nz + 7) / 8);
        return LaunchGeometry{blocks, threads};
    }
};

} // namespace cfdtest

#endif //CFDSOLVER_TESTS_CFDTESTCUDAHELPERS_CUH
