/**
 * @file test_device_meshes.cu
 * @brief GoogleTest verification that DeviceMeshes puts an exact copy of the mesh in the memory of every GPU that
 * holds a field, and on no other GPU, so each kernel reads its spacing from its own GPU.
 *
 * Needs a real CUDA device. The tests that need two GPUs skip themselves on a machine with one.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

#include "setup/DeviceMesh.h"
#include "setup/Mesh.h"

namespace {

/// @return The number of CUDA devices; 0 if the query fails.
int deviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

/// @return A small configuration, distinct on every axis, with every field on `device`.
SimulationConfig smallConfigWithAllFieldsOn(int device) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(5, 7, 4);
    config.aspectRatio = 2.5;
    config.widthRatio = 0.4;
    for (FieldGpuConfig* field : {&config.gpuTemperature, &config.gpuVelocity.x, &config.gpuVelocity.y, &config.gpuVelocity.z,
                                  &config.gpuPressure, &config.gpuPotential})
        field->device = device;
    return config;
}

/// @return The GPU whose memory holds `devicePointer`.
int gpuHolding(const void* devicePointer) {
    cudaPointerAttributes attributes;
    EXPECT_EQ(cudaSuccess, cudaPointerGetAttributes(&attributes, devicePointer));
    return attributes.device;
}

/// @return `count` values read back from device memory, on the GPU that holds them.
template<typename Real>
std::vector<Real> download(const Real* devicePointer, size_t count) {
    std::vector<Real> host(count);
    EXPECT_EQ(cudaSuccess, cudaSetDevice(gpuHolding(devicePointer)));
    EXPECT_EQ(cudaSuccess, cudaMemcpy(host.data(), devicePointer, count * sizeof(Real), cudaMemcpyDeviceToHost));
    return host;
}

/// @brief Expects `copy` to hold the same values as `mesh`.
template<typename Real>
void expectSameValues(const DeviceMesh<Real>& copy, const Mesh<Real>& mesh) {
    const Spacing<Real> spacing = copy.spacing();
    for (size_t axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(download(spacing.cellWidth[axis], mesh.cellWidths()[axis].size()), mesh.cellWidths()[axis])
            << "cell widths along axis " << axis;
        EXPECT_EQ(download(spacing.centreGap[axis], mesh.centreGaps()[axis].size()), mesh.centreGaps()[axis])
            << "centre gaps along axis " << axis;
    }
    EXPECT_EQ(download(copy.conductionProfile(), mesh.conductionProfile().size()), mesh.conductionProfile());
}

/// @brief Expects every array of `copy` to be in the memory of `device`.
template<typename Real>
void expectHeldBy(const DeviceMesh<Real>& copy, int device) {
    const Spacing<Real> spacing = copy.spacing();
    for (size_t axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(gpuHolding(spacing.cellWidth[axis]), device) << "cell widths along axis " << axis;
        EXPECT_EQ(gpuHolding(spacing.centreGap[axis]), device) << "centre gaps along axis " << axis;
    }
    EXPECT_EQ(gpuHolding(copy.conductionProfile()), device);
}

/// @brief Expects a run entirely on GPU 0 to have exactly one copy, exact and in GPU 0's memory.
template<typename Real>
void expectOneExactCopyOnTheOnlyGpu() {
    const SimulationConfig config = smallConfigWithAllFieldsOn(0);
    const Mesh<Real> mesh = Mesh<Real>::generate(config);
    const DeviceMeshes<Real> meshes(mesh, config);
    Handle first{GpuIndex(0)};
    Handle second{GpuIndex(0)};
    const DeviceMesh<Real>& copy = meshes.on(first);
    expectSameValues(copy, mesh);
    expectHeldBy(copy, 0);
    EXPECT_EQ(&meshes.on(second), &copy) << "two handles on one GPU must find the same copy";
}

} // namespace

TEST(DeviceMeshesTest, OneGpuHoldsOneExactCopyInDouble) { expectOneExactCopyOnTheOnlyGpu<double>(); }

TEST(DeviceMeshesTest, OneGpuHoldsOneExactCopyInFloat) { expectOneExactCopyOnTheOnlyGpu<float>(); }

TEST(DeviceMeshesTest, EachOfTwoGpusHoldsItsOwnExactCopy) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    SimulationConfig config = smallConfigWithAllFieldsOn(0);
    config.gpuVelocity.y.device = 1;
    config.gpuVelocity.z.device = 1;
    config.gpuPotential.device = 1;
    const Mesh<double> mesh = Mesh<double>::generate(config);
    const DeviceMeshes<double> meshes(mesh, config);
    Handle onFirstGpu{GpuIndex(0)};
    Handle onSecondGpu{GpuIndex(1)};
    const DeviceMesh<double>& firstCopy = meshes.on(onFirstGpu);
    const DeviceMesh<double>& secondCopy = meshes.on(onSecondGpu);
    EXPECT_NE(&firstCopy, &secondCopy);
    expectSameValues(firstCopy, mesh);
    expectSameValues(secondCopy, mesh);
    expectHeldBy(firstCopy, 0);
    expectHeldBy(secondCopy, 1);
}

TEST(DeviceMeshesTest, AGpuWithoutAFieldHoldsNoCopy) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    const SimulationConfig config = smallConfigWithAllFieldsOn(1);
    const Mesh<double> mesh = Mesh<double>::generate(config);
    const DeviceMeshes<double> meshes(mesh, config);
    Handle onFieldGpu{GpuIndex(1)};
    Handle onIdleGpu{GpuIndex(0)};
    expectHeldBy(meshes.on(onFieldGpu), 1);
    EXPECT_THROW(meshes.on(onIdleGpu), std::out_of_range);
}
