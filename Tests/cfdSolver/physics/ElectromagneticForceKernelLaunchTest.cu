/**
 * @file ElectromagneticForceKernelLaunchTest.cu
 * @brief GoogleTest verification of the actual CUDA kernel launches in
 * ElectromagneticForce.cuh (potentialRightHandSideKernel), reproducing threadPerCell's real fixed
 * 8x8x8 thread-block geometry,
 * against the same trusted per-cell static methods
 * ElectromagneticForceTest.cpp already proves correct on the host.
 *
 * Like the other right-hand-side kernels, this one does one bounds-
 * guarded per-cell write, with no shared-memory block-sum reduction -- not
 * the nusseltKernel/nusseltMiddleKernel bug class. This file still
 * exercises their real launch geometry, including a deliberately non-
 * multiple-of-8 extent, rather than only their host-callable static methods: a
 * host-only call can never prove the kernel wrapper's own thread-guard and
 * threadGridIndex() usage are correct.
 *
 * Compiled as .cu, like DiagnosticsNusseltKernelTest.cu, because these
 * kernels are defined inside ElectromagneticForce.cuh's `#ifdef __CUDACC__`
 * block. Running this test needs a real CUDA device.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include "physics/ElectromagneticForce.cuh"
#include "CfdTestHelpers.h"
#include "CfdTestPhysicsHelpers.h"
#include "CfdTestCudaHelpers.cuh"
#include "common/RandomNumbers.h"
#include <random>
#include <vector>

#define CFDTEST_CUDA_CHECK(expr) ASSERT_EQ(cudaSuccess, (expr)) << "CUDA call failed: " #expr

namespace {

test_random::UnitRange R(20261108);

/// @brief The mesh spacing of cfdtest::Sp, host arrays and their device upload.
struct Spacings : cfdtest::Sp {
    double *hx12D = nullptr, *hy12D = nullptr, *hz12D = nullptr, *hpxD = nullptr, *hpyD = nullptr, *hpzD = nullptr;

    /// @brief Makes the host spacings of n + 2 cells along each axis; the device arrays stay empty until they are uploaded.
    explicit Spacings(int n) : cfdtest::Sp(n) {}

    /// @return The spacing as the device arrays hold it, once they have been uploaded.
    Spacing<double> device() const { return Spacing<double>{{hx12D, hy12D, hz12D}, {hpxD, hpyD, hpzD}}; }
};

/**
 * @brief Shared fixture: a small, deliberately non-multiple-of-8 grid, so
 * threadPerCell's fixed 8-thread blocks include threads past the real
 * extent on every axis. Upload() tracks every device buffer it hands out
 * so TearDown() frees them all, even if a test fails partway through.
 */
class ElectromagneticForceKernelLaunchTest : public ::testing::Test {
protected:
    int nx = 5, ny1 = 6, nz = 7; /* Nx, Ny1, Nz: this project's own grid-size convention. */
    std::vector<double*> devicePointers_;

    /// @return `count` random values.
    std::vector<double> RandomField(size_t count) {
        std::vector<double> v(count);
        for (auto& x : v) x = R();
        return v;
    }

    /// @return A device copy of `hostData`, which TearDown frees.
    double* Upload(const std::vector<double>& hostData) {
        double* devicePtr = cfdtest::ToDevice(hostData);
        if (devicePtr) devicePointers_.push_back(devicePtr);
        return devicePtr;
    }

    /// @brief Frees every device array that Upload made.
    void TearDown() override {
        for (double* ptr : devicePointers_) CFDTEST_CUDA_CHECK(cudaFree(ptr));
    }
};

} // namespace

/// potentialRightHandSideKernel writes into a field shaped like Potential
/// (Nx,Ny1,Nz), reading VMx (Nx,Ny1,Nz1) and VMz (Nx1,Ny1,Nz).
TEST_F(ElectromagneticForceKernelLaunchTest, PotentialRightHandSide) {
    const int nz1 = nz + 1, nx1 = nx + 1;
    Spacings sp(std::max({nx, ny1, nz}) + 2);
    sp.hx12D = Upload(sp.hx12); sp.hy12D = Upload(sp.hy12); sp.hz12D = Upload(sp.hz12);
    sp.hpxD = Upload(sp.hpx); sp.hpyD = Upload(sp.hpy); sp.hpzD = Upload(sp.hpz);

    const auto vxHost = RandomField((size_t)nx * ny1 * nz1);
    const auto vzHost = RandomField((size_t)nx1 * ny1 * nz);
    std::vector<double> rhsRef((size_t)nx * ny1 * nz);

    FieldView<double> vxRefView(const_cast<double*>(vxHost.data()), XYZ<int>(nx, ny1, nz1));
    FieldView<double> vzRefView(const_cast<double*>(vzHost.data()), XYZ<int>(nx1, ny1, nz));
    FieldView<double> rhsRefView(rhsRef.data(), XYZ<int>(nx, ny1, nz));
    for (int i = 1; i <= nx; ++i) for (int j = 1; j <= ny1; ++j) for (int k = 1; k <= nz; ++k)
        rhsRefView.at(XYZ<int>(i, j, k)) = ElectromagneticForce::potentialRightHandSide(XYZ<int>(i, j, k), vxRefView, vzRefView, sp.view());

    double* vxDevice = Upload(vxHost);
    double* vzDevice = Upload(vzHost);
    double* rhsDevice = Upload(std::vector<double>((size_t)nx * ny1 * nz, 0.0));
    ASSERT_NE(vxDevice, nullptr);
    ASSERT_NE(vzDevice, nullptr);
    ASSERT_NE(rhsDevice, nullptr);

    FieldView<double> vxDeviceView(vxDevice, XYZ<int>(nx, ny1, nz1)), vzDeviceView(vzDevice, XYZ<int>(nx1, ny1, nz)), rhsDeviceView(rhsDevice, XYZ<int>(nx, ny1, nz));
    const cfdtest::LaunchGeometry g = cfdtest::LaunchGeometry::For(nx, ny1, nz);
    potentialRightHandSideKernel<double><<<g.blocks, g.threads>>>(rhsDeviceView, vxDeviceView, vzDeviceView, sp.device());
    CFDTEST_CUDA_CHECK(cudaGetLastError());
    CFDTEST_CUDA_CHECK(cudaDeviceSynchronize());

    const auto rhsKernel = cfdtest::FromDevice(rhsDevice, rhsRef.size());
    cfdtest::MismatchCollector mismatches("potentialRightHandSideKernel");
    for (size_t idx = 0; idx < rhsRef.size(); ++idx) mismatches.Check(rhsRef[idx], rhsKernel[idx]);
    mismatches.Finish();
}
