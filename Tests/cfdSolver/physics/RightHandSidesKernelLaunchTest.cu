/**
 * @file RightHandSidesKernelLaunchTest.cu
 * @brief Launch test of correctVelocityKernel against the host pressureGradient it composes.
 *
 * The grid is deliberately not a multiple of the 8x8x8 thread block, so threads past
 * the extent on every axis must be ignored. Needs a CUDA device.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include "physics/RightHandSides.cuh"
#include "CfdTestHelpers.h"
#include "CfdTestCudaHelpers.cuh"
#include <random>
#include <vector>

namespace {

/// @brief Uniform random values in [-1, 1] from a fixed seed.
std::vector<double> randomValues(size_t count, unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    std::vector<double> values(count);
    for (double& value : values) value = distribution(generator);
    return values;
}

/// @brief Positive spacing arrays of the given length, one per Spacing member.
std::vector<double> spacingValues(size_t count, double phase) {
    std::vector<double> values(count);
    for (size_t index = 0; index < count; ++index) values[index] = 0.5 + 0.3 * std::sin(0.37 * double(index) + phase);
    return values;
}

} // namespace

/// correctVelocityKernel subtracts the scaled pressure gradient on every axis.
TEST(RightHandSidesKernelLaunch, CorrectVelocityMatchesHostGradient) {
    const int extent = 11;
    const size_t cells = size_t(extent + 1) * (extent + 1) * (extent + 1);
    const std::vector<double> velocityHost = randomValues(cells, 1), correctionHost = randomValues(cells, 2);
    const std::vector<double> hx = spacingValues(extent + 2, 1.0), hy = spacingValues(extent + 2, 2.0), hz = spacingValues(extent + 2, 3.0);
    const std::vector<double> hpx = spacingValues(extent + 2, 4.0), hpy = spacingValues(extent + 2, 5.0), hpz = spacingValues(extent + 2, 6.0);
    const double coefficient = 0.37;

    double *velocityDevice = cfdtest::ToDevice(velocityHost), *correctionDevice = cfdtest::ToDevice(correctionHost);
    double *hxD = cfdtest::ToDevice(hx), *hyD = cfdtest::ToDevice(hy), *hzD = cfdtest::ToDevice(hz);
    double *hpxD = cfdtest::ToDevice(hpx), *hpyD = cfdtest::ToDevice(hpy), *hpzD = cfdtest::ToDevice(hpz);
    ASSERT_NE(velocityDevice, nullptr);
    ASSERT_NE(correctionDevice, nullptr);

    const Spacing<double> hostSpacing{{hx.data(), hy.data(), hz.data()}, {hpx.data(), hpy.data(), hpz.data()}};
    const Spacing<double> deviceSpacing{{hxD, hyD, hzD}, {hpxD, hpyD, hpzD}};
    const cfdtest::LaunchGeometry geometry = cfdtest::LaunchGeometry::For(extent, extent, extent);

    for (size_t axis = 0; axis < 3; ++axis) {
        std::vector<double> reference = velocityHost;
        FieldView<double> referenceView(reference.data(), XYZ<int>(extent, extent, extent));
        FieldView<double> correctionView(const_cast<double*>(correctionHost.data()), XYZ<int>(extent + 1, extent + 1, extent + 1));
        for (int i = 1; i <= extent; ++i) for (int j = 1; j <= extent; ++j) for (int k = 1; k <= extent; ++k)
            referenceView.at(XYZ<int>(i, j, k)) -= FiniteDifferenceOperators::pressureGradient(axis, XYZ<int>(i, j, k), correctionView, hostSpacing) * coefficient;

        ASSERT_EQ(cudaSuccess, cudaMemcpy(velocityDevice, velocityHost.data(), cells * sizeof(double), cudaMemcpyHostToDevice));
        correctVelocityKernel<double><<<geometry.blocks, geometry.threads>>>(
            FieldView<double>(velocityDevice, XYZ<int>(extent, extent, extent)),
            FieldView<double>(correctionDevice, XYZ<int>(extent + 1, extent + 1, extent + 1)), deviceSpacing, axis, coefficient);
        ASSERT_EQ(cudaSuccess, cudaGetLastError());
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

        const std::vector<double> kernelResult = cfdtest::FromDevice(velocityDevice, cells);
        cfdtest::MismatchCollector mismatches("correctVelocityKernel");
        for (size_t index = 0; index < cells; ++index) mismatches.Check(reference[index], kernelResult[index]);
        mismatches.Finish();
    }
    for (double* pointer : {velocityDevice, correctionDevice, hxD, hyD, hzD, hpxD, hpyD, hpzD}) ASSERT_EQ(cudaSuccess, cudaFree(pointer));
}
