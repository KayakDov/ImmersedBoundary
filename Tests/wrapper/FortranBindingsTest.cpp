/**
 * @file FortranBindingsTest.cpp
 * @brief Tests for the functions Fortran calls to build and run the eigendecomposition solvers
 * (src/wrapper/FortranBindings.hpp, src/wrapper/EigenDecompForFortran.cpp). Suite: FortranWrapper.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "solvers/EigenDecomp/EigenDecomp2d.h"
#include "wrapper/FortranBindings.hpp"

TEST(FortranWrapper, MultipleEigenSolversSideBySide){
    using Real = double;
    constexpr size_t N = 64;

    // Setup arrays for grid spacing
    XYZ<std::vector<Real>> d(std::vector<Real>(N + 1), std::vector<Real>(N + 1), std::vector<Real>(N + 1));
    const Real h = 1.0 / static_cast<Real>(N);

    d.x.front() = h * 0.5; d.y.front() = h * 0.5; d.z.front() = h * 0.5;
    for(size_t i=1; i<N; i++) {
        d.x[i] = h; d.y[i] = h; d.z[i] = h;
    }
    d.x.back() = h * 0.5; d.y.back() = h * 0.5; d.z.back() = h * 0.5;

    const size_t size = N * N * N;
    std::vector<Real> rhs(size, 1.0);

    // Result buffers
    std::vector<Real> resStandard(size, -9999.0);
    std::vector<Real> resThomas(size, -9999.0);

    // 1. Initialize three independent solvers side-by-side
    // NOTE: the three ints after the delta pointers are the per-axis
    // eigen::LaplOperatorT segment kinds; passing `false` here would silently
    // become UniformDeltaNodeCenteredLapl (0) and the N+1 delta arrays would
    // be ignored past d[0].
    size_t h1 = eigen::initEigenDecomp_d(
            N, N, N,
            d.x.data(), d.y.data(), d.z.data(),
            eigen::VariableDeltaLapl, eigen::VariableDeltaLapl, eigen::VariableDeltaLapl,
            false, false, false, false, false, false,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, false, 0, 0); // Standard

    size_t h2 = eigen::initEigenDecomp_d(
            N, N, N, d.x.data(), d.y.data(), d.z.data(),
            eigen::VariableDeltaLapl, eigen::VariableDeltaLapl, eigen::VariableDeltaLapl,
            false, false, false, false, false, false,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true, 0, 0);  // Thomas (was passing thomas=false)

        // 2. Verify the wrapper assigned unique handles to the vector
    ASSERT_NE(h1, h2);

    // 3. Solve them sequentially. solve_eigen_decomp_d/synch no longer take
    // a data argument -- write the RHS directly into each solver's own
    // pinned buffer first (h1 and h2 each have their own, from their own
    // separate init call, so no aliasing between them), then launch/wait,
    // then read the solution back out of that same buffer.
    Real* pinned1 = eigen::pinnedPtr<Real>(h1);
    Real* pinned2 = eigen::pinnedPtr<Real>(h2);
    std::copy(rhs.begin(), rhs.end(), pinned1);
    std::copy(rhs.begin(), rhs.end(), pinned2);

    eigen::solveEigenDecomp_d(h1);
    eigen::solveEigenDecomp_d(h2);

    eigen::synch_d(h1);
    eigen::synch_d(h2);

    std::copy(pinned1, pinned1 + size, resStandard.begin());
    std::copy(pinned2, pinned2 + size, resThomas.begin());

    // 4. Diagnostics: If memory bled across solvers, the results would diverge
    for(size_t i=0; i<size; i++)
        ASSERT_NEAR(resStandard[i], resThomas[i], 1e-7)
            << " Standard/Thomas disagreement at i = " << i;

    eigen::finalizeEigenDecomp();
}

TEST(FortranWrapper, SmokeTestAlex)
{
    using Real = double;

    constexpr size_t N = 257;

    //------------------------------------------------------------------
    // Alex's HP arrays
    //------------------------------------------------------------------

    XYZ<std::vector<Real>> d(std::vector<Real>(N + 1), std::vector<Real>(N + 1), std::vector<Real>(N + 1));
    const Real h = 1.0 / static_cast<Real>(N);

    d.x.front() = h * 0.5;
    d.y.front() = h * 0.5;
    d.z.front() = h * 0.5;

    for(size_t i=1;i<N;i++)
    {
        d.x[i]=h;
        d.y[i]=h;
        d.z[i]=h;
    }

    d.x.back() = h * 0.5;
    d.y.back() = h * 0.5;
    d.z.back() = h * 0.5;

    //------------------------------------------------------------------
    // RHS
    //------------------------------------------------------------------

    const size_t size = N * N * N;

    std::vector<Real> rhs(size,1.0);
    std::vector<Real> xStandard(size,-9999.0);
    std::vector<Real> xThomas(size,-9999.0);

    //------------------------------------------------------------------
    // Exactly the same API Alex calls
    //------------------------------------------------------------------

    // The h/2, h, ..., h, h/2 arrays above are exactly Alex's HP spacing:
    // cell centres of N uniform cells tiling [0,1] wall-to-wall.  That is the
    // FluxLapl geometry, so this smoke test now exercises the flux operator
    // through both solve paths.
    size_t handleStandard = eigen::initEigenDecomp_d(
            N, N, N,
            d.x.data(), d.y.data(), d.z.data(),
            eigen::FluxLapl, eigen::FluxLapl, eigen::FluxLapl,
            false, false, false,
            false, false, false,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            false, 0, 0
        );

    size_t handleThomas = eigen::initEigenDecomp_d(
            N, N, N,
            d.x.data(), d.y.data(), d.z.data(),
            eigen::FluxLapl, eigen::FluxLapl, eigen::FluxLapl,
            false, false, false,
            false, false, false,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            true, 0, 0
        );

    // solve_eigen_decomp_d/synch no longer take a data argument -- same
    // pinned-buffer pattern as MultipleEigenSolversSideBySide above.
    Real* pinnedStandard = eigen::pinnedPtr<Real>(handleStandard);
    Real* pinnedThomas   = eigen::pinnedPtr<Real>(handleThomas);
    std::copy(rhs.begin(), rhs.end(), pinnedStandard);
    std::copy(rhs.begin(), rhs.end(), pinnedThomas);

    eigen::solveEigenDecomp_d(handleStandard);
    eigen::solveEigenDecomp_d(handleThomas);

    eigen::synch_d(handleStandard);
    eigen::synch_d(handleThomas);

    std::copy(pinnedStandard, pinnedStandard + size, xStandard.begin());
    std::copy(pinnedThomas, pinnedThomas + size, xThomas.begin());


    //------------------------------------------------------------------
    // Diagnostics
    //------------------------------------------------------------------

    for(size_t i=0;i<size;i++) ASSERT_NEAR(xThomas[i], xStandard[i], 1e-7) <<  " i = " << i;

    eigen::finalizeEigenDecomp();
}
