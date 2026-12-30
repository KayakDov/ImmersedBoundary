/**
 * @file EigenDecompThomasTest.cpp
 * @brief Tests for EigenDecompThomas (src/solvers/EigenDecomp/EigenDecompThomas.cu), which solves the tridiagonal systems along Z after
 * transforming X and Y into eigenspace.
 *
 * Suites:
 *  - ShiftedEigen: the shifted identity (L - sigma I) x = b on a small grid.
 *  - ThomasAxisAssignment: regression tests that no two axes are mixed up, built from the mesh of the real Vx, Vy and potential solvers.
 *    The Fortran-permutation and role-swap tests that name the potential run EigenDecomp3d, because they check that EigenDecomp3d, which
 *    the Thomas solver extends, does not care which physical axis sits in which role.
 *
 * The checks shared with the Laplacian battery are in common/EigenSolverChecks.h and common/AxisDeltas.h.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "common/AxisDeltas.h"
#include "common/EigenSolverChecks.h"
#include "poisson/Laplacian1d.cuh"
#include "poisson/Poisson.cuh"
#include "solvers/EigenDecomp/EigenDecomp2d.h"
#include "solvers/EigenDecomp/EigenDecomp3d.cuh"
#include "solvers/EigenDecomp/EigenDecompThomas.cuh"
#include "wrapper/FortranBindings.hpp"

template<typename Real, typename segX, typename segY, typename segZ>
void verifyShiftedEigenSolverIdentity(
    const BoundaryConfigHost<Real, segX, segY, segZ>& boundary,
    Handles& hands,
    Real shift,
    Real tolerance,
    const std::string& msg
) {
    auto laplacian = poisson::laplacian<Real>(boundary.forDevice(), hands[0]);
    auto dim = boundary.forDevice().dim();
    std::vector<Real> x0Host(dim.size());
    for (size_t i = 0; i < dim.size(); ++i) x0Host[i] = static_cast<Real>(i + 1);

    auto x = SimpleArray<Real>::create(x0Host, hands[0]);

    auto b = SimpleArray<Real>::create(dim.size(), hands[0]);
    laplacian.bandedMult(x, b, &hands[0], GPUScalar<Real>::get(1, hands[0]), GPUScalar<Real>::get(0, hands[0]), false);
    auto shiftGpu = Singleton<Real>::create(-shift, hands[0]);
    b.add(x, &shiftGpu, &hands[0]);   // y0 += (-shift) * x0

    x.fill(0, hands[0]);

    EigenDecomp3d<Real> ed(boundary.forDevice(), hands, shift);
    ed.solve(x, b, hands[0]);
    std::vector<Real> x1Host = x.toHost(hands[0]);

    for (size_t i = 0; i < dim.size(); ++i) ASSERT_NEAR(x0Host[i], x1Host[i], tolerance);

    EigenDecompThomas<Real, segZ> edThomas(boundary, hands, shift);
    edThomas.solve(x, b, hands[0]);
    x1Host = x.toHost(hands[0]);

    for (size_t i = 0; i < dim.size(); ++i) ASSERT_NEAR(x0Host[i], x1Host[i], tolerance);
}

// Small size: fast, first line of defense.
//
// NOTE: this test cannot catch an EigenDecompThomas bug that swaps which
// axis gets eigen-transformed and which is left in real space for the
// Thomas sweep.  X, Y and Z here all have the same length (dimLength) AND
// uniformCellDeltas(dimLength) is called three times with the same n, so X,
// Y and Z carry numerically identical data -- applying "the X transform"
// instead of "the Y transform" (or vice versa) produces the same numbers
// either way. See ThomasAxisAssignment.VxShapedAsymmetricGrid /
// VyShapedAsymmetricGrid below, which deliberately break that symmetry.
TEST(ShiftedEigen, FluxLaplacian_SmallScale) {
    Handles hands(3);
    size_t dimLength = 11;
    GridDim dim(dimLength, dimLength, dimLength);
    XYZ<eigen::LaplOperatorT> kind(eigen::FluxLapl, eigen::FluxLapl, eigen::FluxLapl);
    XYZ<bool> allNeumann(true, true, true);
    XYZ<double> zeroR3(0.0, 0.0, 0.0);

    auto uniformCellDeltas = [](size_t n) {
        std::vector<double> d(n + 1, 1.0);
        d.front() = 0.5; d.back() = 0.5;
        return d;
    };
    XYZ<std::vector<double>> deltas(uniformCellDeltas(dim.cols), uniformCellDeltas(dim.rows), uniformCellDeltas(dim.layers));

    buildBoundaryConfigAndLaunch<double>(dim, deltas, allNeumann, allNeumann, zeroR3, zeroR3, kind, hands[0],
        [&](const auto& boundaryHost) {
            std::string msg = "FluxLaplacian shifted identity, N=11";
            verifyShiftedEigenSolverIdentity<double>(boundaryHost, hands, /*shift=*/3.48568e6, /*tol=*/1e-6, msg);
        });
}

// ============================================================================
// Thomas axis-assignment regression tests.
//
// EigenDecompThomas::solve() is supposed to pre-transform the two
// "eigenvalue" axes (Y and Z -- multLEigenValInverse reads
// lapEigen.vals.y[row] and lapEigen.vals.z[layer] directly as eigenvalues)
// into eigenspace, and leave the Thomas axis (X / dim.cols, solved via the
// real boundaryX tridiagonal stencil) in real space. If it instead
// transforms X and Z and leaves Y untouched -- i.e. if multCols/multRows
// are swapped -- every field using EigenDecompThomas should fail an
// L*x_solved ~= rhs round trip, UNLESS X, Y and Z happen to carry
// numerically identical data (see the note on FluxLaplacian_SmallScale
// above for why that test can't see this).
//
// These two tests give X, Y and Z different sizes AND build the per-axis
// deltas with a kind that can vary per axis, so no two axes can accidentally
// share data. They reuse verifyEigenSolverIdentity (already defined above),
// which checks EigenDecomp3d -- the all-axes-symmetric method, not under
// suspicion -- against the same ground truth (L * x_orig) as
// EigenDecompThomas. If EigenDecomp3d passes and EigenDecompThomas fails on
// the identical boundary config, the fault is isolated to
// EigenDecompThomas itself: nothing about the Laplacian, the boundary
// conditions, or Eigen<T>::make() is in question.
// ============================================================================

// Like generateDeltas, but each axis gets its own LaplOperatorT kind instead
// of sharing one kind across all three -- needed to put VariableDeltaLapl on
// just one axis the way GpuSolverSetup.cu does for Vx/Vy/Vz.
template <typename Real>
XYZ<std::vector<Real>> generateMixedKindDeltas(const GridDim& dim, eigen::LaplOperatorT kindX, eigen::LaplOperatorT kindY, eigen::LaplOperatorT kindZ, size_t seedBase) {
    std::mt19937 rng(seedBase); // Deterministic seed, advanced sequentially across axes
    return XYZ<std::vector<Real>>(
        generateAxisDeltas<Real>(dim.cols, kindX, rng),
        generateAxisDeltas<Real>(dim.rows, kindY, rng),
        dim.layers > 1 ? generateAxisDeltas<Real>(dim.layers, kindZ, rng) : std::vector<Real>{1.0}
    );
}

// Mirrors Vx's real construction in GpuSolverSetup.cu: the non-uniform axis
// (VariableDeltaLapl) is in slot 1 / "x" / dim.cols, with FluxLapl in Y and
// Z, all-Dirichlet boundaries (matching BoundaryConditions::readVelocity).
// dim.cols/rows/layers are deliberately all different (5, 7, 9) so no two
// axes can share data.
TEST(ThomasAxisAssignment, VxShapedAsymmetricGrid) {
    Handles hands(3);
    using Real = double;

    GridDim dim(/*rows=*/7, /*cols=*/5, /*layers=*/9);
    XYZ<eigen::LaplOperatorT> kind(eigen::VariableDeltaLapl, eigen::FluxLapl, eigen::FluxLapl);
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    XYZ<std::vector<Real>> deltas = generateMixedKindDeltas<Real>(dim, kind.x, kind.y, kind.z, /*seedBase=*/12345);

    buildBoundaryConfigAndLaunch<Real>(dim, deltas, allDirichlet, allDirichlet, zeroR3, zeroR3, kind, hands[0],
        [&](const auto& boundaryHost) {
            std::string msg = "Vx-shaped asymmetric grid (dim.cols=5 Variable, dim.rows=7 Flux, dim.layers=9 Flux)";
            verifyEigenSolverIdentity<Real>(dim, boundaryHost, hands, /*tolerance=*/1e-9, msg);
        });
}

// Mirrors Vy's real construction: the non-uniform axis is in slot 2 / "y" /
// dim.rows instead of slot 1, with FluxLapl in X and Z. The bug this is
// checking for is in EigenDecompThomas::solve() itself and doesn't depend on
// which slot carries VariableDeltaLapl, so this should fail the same way as
// VxShapedAsymmetricGrid above if solve()'s axis assignment is wrong.
TEST(ThomasAxisAssignment, VyShapedAsymmetricGrid) {
    Handles hands(3);
    using Real = double;

    GridDim dim(/*rows=*/6, /*cols=*/8, /*layers=*/5);
    XYZ<eigen::LaplOperatorT> kind(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    XYZ<std::vector<Real>> deltas = generateMixedKindDeltas<Real>(dim, kind.x, kind.y, kind.z, /*seedBase=*/67890);

    buildBoundaryConfigAndLaunch<Real>(dim, deltas, allDirichlet, allDirichlet, zeroR3, zeroR3, kind, hands[0],
        [&](const auto& boundaryHost) {
            std::string msg = "Vy-shaped asymmetric grid (dim.cols=8 Flux, dim.rows=6 Variable, dim.layers=5 Flux)";
            verifyEigenSolverIdentity<Real>(dim, boundaryHost, hands, /*tolerance=*/1e-9, msg);
        });
}

// ============================================================================
// Hartmann=1000 investigation: Vy's own diagnostic log (CfdSimulation.cu,
// buildAndLaunchVy) shows RHSy/DGr going into vy_.solved().solve() is
// perfectly uniform -- bit-identical at (x=10,y=50,z=50), (90,50,50),
// (50,50,10) and (50,50,90) -- while Vy coming OUT of that same solve call
// breaks the x<->z exchange symmetry the square duct requires, by a factor
// of 4-7x at those same four points. That localizes the bug to inside
// vy_.solved().solve() itself: not any RHS-build kernel upstream of it (all
// exonerated by the uniform RHS), and -- per
// ThomasAxisAssignment.VyShapedAsymmetricGrid above, which already passes
// with synthetic per-axis deltas of mismatched sizes -- not the generic
// EigenDecompThomas engine in the abstract either.
//
// The one thing neither of those checks covers: Vy's REAL mesh-derived
// delta arrays, from this exact config (Nx=Ny=Nz=100, aspect_ratio=
// width_ratio=1.0, stretching_factor=10.0 -- example_config.json), as
// opposed to VyShapedAsymmetricGrid's synthetic random deltas. If this test
// fails, the bug is in the real delta data (Mesh::generate /
// computeAxisSpacing) interacting with the Thomas solve. If it passes, the
// bug only shows up when all 6 fields' solvers are co-resident and
// concurrent on the same device in the full simulation -- i.e. a
// stream/handle or buffer-aliasing issue -- since this test runs Vy's
// solver in total isolation.
//
// computeAxisSpacing is copied verbatim from Mesh.cu (CfdSolver project);
// it's self-contained (just <cmath>/<vector>), so it can live here as-is.
// ============================================================================

template<typename Real>
struct AxisSpacingForTest {
    std::vector<Real> hFull;
    std::vector<Real> hHalf;
};

template<typename Real>
AxisSpacingForTest<Real> computeAxisSpacingForTest(int n, Real scale, Real stretchFactor) {
    int n1 = n + 1;
    int n2 = n1 + 1;
    std::vector<Real> node(n1 + 1);
    std::vector<Real> nodeHalf(n2 + 1);

    Real h = Real(1) / Real(n1);
    node[0] = Real(0);
    for (int i = 1; i <= n1; ++i) node[i] = node[i - 1] + h;
    Real tanhHalfStretch = std::tanh(Real(0.5) * stretchFactor);
    for (int i = 0; i <= n1; ++i)
        node[i] = scale * (Real(0.5) + Real(0.5) * std::tanh(stretchFactor * (node[i] - Real(0.5))) / tanhHalfStretch);

    nodeHalf[0] = Real(0);
    nodeHalf[n2] = scale;
    for (int i = 1; i <= n1; ++i) nodeHalf[i] = Real(0.5) * (node[i] + node[i - 1]);

    AxisSpacingForTest<Real> result;
    result.hFull.resize(n + 1);
    for (int i = 0; i <= n; ++i) result.hFull[i] = node[i + 1] - node[i];

    result.hHalf.resize(n1 + 1);
    for (int i = 0; i <= n1; ++i) result.hHalf[i] = nodeHalf[i + 1] - nodeHalf[i];

    return result;
}

TEST(ThomasAxisAssignment, VyRealMeshUniformRhsStaysSymmetric) {
    Handles hands(3);
    using Real = double;

    // example_config.json's exact values for the Hartmann=1000 case.
    const int Nx = 100, Ny = 100, Nz = 100;
    const Real aspectRatio = 1.0, widthRatio = 1.0, stretchFactor = 10.0;

    AxisSpacingForTest<Real> xAxis = computeAxisSpacingForTest<Real>(Nx, aspectRatio, stretchFactor);
    AxisSpacingForTest<Real> yAxis = computeAxisSpacingForTest<Real>(Ny, widthRatio, stretchFactor);
    AxisSpacingForTest<Real> zAxis = computeAxisSpacingForTest<Real>(Nz, Real(1), stretchFactor);

    // Vy's real construction (GpuSolverSetup.cu::GpuSolverBuilder::build()):
    //   GridDim(ny, nx1, nz1), deltaForVy = XYZ(hostHpx(), hostHy12(), hostHpz())
    //                        = XYZ(x.hHalf, y.hFull, z.hHalf),
    //   segType = XYZ(FluxLapl, VariableDeltaLapl, FluxLapl),
    //   all-Dirichlet (no-slip velocity) on every boundary.
    GridDim dim(/*rows=*/Ny, /*cols=*/Nx + 1, /*layers=*/Nz + 1);
    XYZ<std::vector<Real>> deltas(xAxis.hHalf, yAxis.hFull, zAxis.hHalf);
    XYZ<eigen::LaplOperatorT> kind(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    // Vy's REAL construction passes shift.velocity, not 0 -- confirmed by
    // grepping GpuSolverSetup.cu's actual buildFieldSolver<Real> call site
    // for vy, which passes shift.velocity (not Real(0) the way pressure and
    // potential do). shift.velocity = correctionCoefficient /
    // (timeStep * gravitationalScale), per computeShiftCoefficients(), and
    // for this Hartmann=1000 config (grashof=1.85185185e7, timeStep=1e-4)
    // that's a large number (~6.5e7) -- this is a Helmholtz solve, not a
    // pure Poisson one. An earlier version of this test used the default
    // (shift=0) constructor and failed with a pattern that didn't match the
    // real diagnostic at all (it broke even plain reflection symmetry
    // within a single axis, x=10 vs x=90 alone) -- a strong sign that
    // version was testing the wrong equation, not exercising the real bug.
    // This version uses the exact real shift so there's no such ambiguity.
    const Real grashof = Real(1.85185185e7), timeStep = Real(1e-4);
    const Real correctionCoefficient = Real(1.5);
    const Real gravitationalScale = Real(1) / std::sqrt(grashof);
    const Real shiftVelocity = correctionCoefficient / (timeStep * gravitationalScale);

    buildBoundaryConfigAndLaunch<Real>(dim, deltas, allDirichlet, allDirichlet, zeroR3, zeroR3, kind, hands[0],
        [&](const auto& boundaryHost) {
            EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

            auto rhs = SimpleArray<Real>::createFilled(dim.size(), 1.0, hands[0]);  // uniform -- the value itself doesn't matter, only its uniformity

            auto x = SimpleArray<Real>::createFilled(dim.size(), 0, hands[0]);
            ed.solve(x, rhs, hands[0]);

            std::vector<Real> xHost = x.toHost(hands[0]);

            // Residual check: does solve() actually satisfy (L - shift*I)*x_solved
            // ~= rhs for THIS config -- the documented contract (EigenDecomp3d.cuh:
            // "helmholtzShift set to a non zero value to solve (L - sigma I)x = b"),
            // NOT plain L*x=rhs. An earlier version of this check omitted the
            // -shift*x term entirely and reported a large "residual" that was
            // really just shift*||x|| leaking through a check of the wrong
            // equation -- caught by cross-referencing AlexCudaCompatibility.f90,
            // which uses this exact thomas=true/shift=shiftVelocity/FluxLapl-
            // VariableDeltaLapl-FluxLapl combination and gets a stable result, so
            // the shared solver code can't be at fault. This version checks the
            // equation solve() actually promises. X and Z carry bit-identical
            // delta data here (aspect_ratio=width_ratio=1.0) and identical
            // FluxLapl kind and BCs -- the only difference is which GridDim slot
            // they're in (X=dim.cols is always Thomas-solved directly; Z=dim.layers
            // is eigen-transformed with Y). If this residual is small, solve()
            // correctly inverted (L-shift*I), so any x<->z asymmetry found below
            // means L itself -- as built for this exact FluxLapl/VariableDeltaLapl/
            // FluxLapl + large-shift combination -- is not actually x<->z symmetric.
            // If the residual is large even with the shift term included, solve()
            // itself is failing to invert (L-shift*I) for this data/shift regime.
            {
                auto laplacian = poisson::laplacian<Real>(boundaryHost.forDevice(), hands[0]);
                auto residual = SimpleArray<Real>::createFilled(dim.size(), Real(1.0), hands[0]);  // same uniform rhs value used above
                laplacian.bandedMult(x, residual, &hands[0], GPUScalar<Real>::get(1, hands[0]), GPUScalar<Real>::get(-1, hands[0]), false);
                // residual now holds L*x - rhs; subtract shift*x to get
                // (L - shift*I)*x - rhs, matching what solve() actually promises.
                auto negShift = Singleton<Real>::create(-shiftVelocity, hands[0]);
                residual.add(x, &negShift, &hands[0]);

                auto normDevice = x.get(0);
                Real normHost[1];
                residual.norm(normDevice, hands[0]);
                normDevice.get(normHost, hands[0]);
                CHECK_CUDA_ERROR(cudaDeviceSynchronize());

                Real rhsNorm = std::sqrt(Real(dim.size()));  // exact norm of a uniform-1.0 vector
                Real relResidual = normHost[0] / rhsNorm;
                EXPECT_LT(relResidual, 1e-6)
                    << "||(L-shift*I)*x_solved - rhs|| / ||rhs|| = " << relResidual << " (||residual||=" << normHost[0] << ")"
                    << " -- if this is small despite the symmetry failures below, L itself is not x<->z"
                    << " symmetric as built for this config; if this is large, solve() itself is failing here.";
            }

            // GridDim's ACTUAL flat layout -- confirmed against GridDim's own
            // operator() (GridDim.hpp) and KroneckerTriplet.h's own doc
            // comment ("flat index = y + rows*(z + layers*x)"): y (dim.rows)
            // fastest, then z (dim.layers), then x (dim.cols) slowest. The
            // FieldView comment this used to cite is a DIFFERENT class in a
            // DIFFERENT part of the codebase (cfdSolver), with its own,
            // unrelated convention -- it never applied here. This was the
            // actual bug behind every "x<->z symmetry" failure below: at()
            // was reading mismatched points (confirmed by decoding the
            // worst-reported violation, (37,64,101) vs (101,64,37), which
            // under the correct layout turned out to be a Dirichlet-wall
            // corner point compared against an unrelated interior point).
            auto at = [&](int xi, int yi, int zi) -> Real {
                size_t idx = (size_t)(yi - 1)
                    + (size_t)dim.rows * ((size_t)(zi - 1) + (size_t)dim.layers * (size_t)(xi - 1));
                return xHost[idx];
            };

            // (10, mirrorOfTen) is this axis's actual reflection pair about
            // the stretched mesh's center -- NOT (10, 90). The mesh mapping
            // is symmetric under p <-> 1-p (tanh is odd about its own
            // center), so index i's true mirror on a 1-based axis of
            // dim.cols points is (dim.cols + 1 - i), not a hand-picked
            // nearby number. Confirmed the hard way: with the hardcoded 90,
            // this failed at relDiff~0.093 while the exhaustive x<->z scan
            // two blocks below passed at relDiff~1e-14 on the SAME data --
            // the exchange symmetry was never broken, 10 and 90 just aren't
            // mirror images of each other.
            const int mirrorOfTen = (int)dim.cols + 1 - 10;
            Real xVarying0 = at(10, 50, 50), xVarying1 = at(mirrorOfTen, 50, 50);
            Real zVarying0 = at(50, 50, 10), zVarying1 = at(50, 50, mirrorOfTen);

            auto relDiff = [](Real a, Real b) {
                Real absA = std::abs(a), absB = std::abs(b);
                Real scale = absA > absB ? absA : absB;
                if (scale < Real(1e-300)) scale = Real(1e-300);
                return std::abs(a - b) / scale;
            };

            EXPECT_LT(relDiff(xVarying0, xVarying1), 1e-6)
                << "x<->z symmetry broken on the x-varying pair: at(10,50,50)=" << xVarying0
                << " vs at(" << mirrorOfTen << ",50,50)=" << xVarying1;
            EXPECT_LT(relDiff(zVarying0, zVarying1), 1e-6)
                << "x<->z symmetry broken on the z-varying pair: at(50,50,10)=" << zVarying0
                << " vs at(50,50," << mirrorOfTen << ")=" << zVarying1;
            EXPECT_LT(relDiff(xVarying0, zVarying0), 1e-6)
                << "x<->z exchange symmetry broken: at(10,50,50)=" << xVarying0
                << " vs at(50,50,10)=" << zVarying0;

            // Exhaustive x<->z scan, replacing the 4-point spot check as the
            // decisive evidence: dim.cols == dim.layers == 101 here, so every
            // (x,y,z) has a well-defined (z,y,x) partner, not just the four
            // hand-picked points above. This is cheap (runs on the already-
            // downloaded xHost, no GPU calls) and rules out the 4-point check
            // itself being an indexing artifact -- a real indexing bug would
            // scatter inconsistently across the grid; a real construction bug
            // should show a smooth, grid-wide pattern.
            Real maxRelDiff = 0;
            int worstX = -1, worstY = -1, worstZ = -1;
            size_t violations = 0, totalChecked = 0;
            for (int yi = 1; yi <= (int)dim.rows; ++yi) {
                for (int xi = 1; xi <= (int)dim.cols; ++xi) {
                    for (int zi = xi + 1; zi <= (int)dim.layers; ++zi) {
                        Real a = at(xi, yi, zi), b = at(zi, yi, xi);
                        Real d = relDiff(a, b);
                        ++totalChecked;
                        if (d >= 1e-6) ++violations;
                        if (d > maxRelDiff) { maxRelDiff = d; worstX = xi; worstY = yi; worstZ = zi; }
                    }
                }
            }
            std::cout << "[VyRealMeshUniformRhsStaysSymmetric] exhaustive x<->z scan: "
                      << violations << "/" << totalChecked << " pairs violate 1e-6 relative tolerance; worst at ("
                      << worstX << "," << worstY << "," << worstZ << ")=" << at(worstX, worstY, worstZ)
                      << " vs (" << worstZ << "," << worstY << "," << worstX << ")=" << at(worstZ, worstY, worstX)
                      << " relDiff=" << maxRelDiff << "\n";
            EXPECT_LT(maxRelDiff, 1e-6)
                << violations << "/" << totalChecked << " (x,y,z)<->(z,y,x) pairs violate symmetry; worst at ("
                << worstX << "," << worstY << "," << worstZ << ") vs (" << worstZ << "," << worstY << "," << worstX << ")";

            // ----------------------------------------------------------------
            // Decisive A/B isolation. EigenDecompThomas treats X via a
            // real-space Thomas sweep and Y/Z via eigen-transform
            // (multCols/multDepths); EigenDecomp3d treats X, Y AND Z
            // uniformly via eigen-transform, with no Thomas sweep for any
            // axis (see the file comment above
            // TEST(ThomasAxisAssignment, VxShapedAsymmetricGrid) for the
            // standing hypothesis this directly tests, and
            // verifyShiftedEigenSolverIdentity's existing
            // `EigenDecomp3d<Real> ed(boundary.forDevice(), hands, shift);`
            // for the confirmed constructor shape). Solving the identical
            // boundaryHost / shiftVelocity / uniform-rhs problem through
            // EigenDecomp3d instead gives a controlled comparison: same
            // physical problem, only the X-axis treatment changes (eigen
            // instead of Thomas).
            //   - If EigenDecomp3d's result IS x<->z symmetric while
            //     EigenDecompThomas's is not (confirmed broken above), the
            //     fault is isolated to the real-space Thomas-sweep-for-X
            //     machinery itself -- not Laplacian1d, not Eigen<T>::make(),
            //     not the mesh/boundary construction, since all of those are
            //     shared by both solver classes.
            //   - If EigenDecomp3d is ALSO asymmetric, the fault is upstream
            //     and shared by both solvers, and EigenDecompThomas-specific
            //     code (the Thomas sweep itself) is cleared.
            {
                EigenDecomp3d<Real> ed3d(boundaryHost.forDevice(), hands, shiftVelocity);

                auto x3d = SimpleArray<Real>::createFilled(dim.size(), 0, hands[0]);
                auto rhs3d = SimpleArray<Real>::createFilled(dim.size(), 1.0, hands[0]);
                ed3d.solve(x3d, rhs3d, hands[0]);

                std::vector<Real> x3dHost = x3d.toHost(hands[0]);

                auto at3d = [&](int xi, int yi, int zi) -> Real {
                    size_t idx = (size_t)(yi - 1)
                        + (size_t)dim.rows * ((size_t)(zi - 1) + (size_t)dim.layers * (size_t)(xi - 1));
                    return x3dHost[idx];
                };

                Real maxRelDiff3d = 0;
                int worstX3d = -1, worstY3d = -1, worstZ3d = -1;
                size_t violations3d = 0, totalChecked3d = 0;
                for (int yi = 1; yi <= (int)dim.rows; ++yi) {
                    for (int xi = 1; xi <= (int)dim.cols; ++xi) {
                        for (int zi = xi + 1; zi <= (int)dim.layers; ++zi) {
                            Real a = at3d(xi, yi, zi), b = at3d(zi, yi, xi);
                            Real d = relDiff(a, b);
                            ++totalChecked3d;
                            if (d >= 1e-6) ++violations3d;
                            if (d > maxRelDiff3d) { maxRelDiff3d = d; worstX3d = xi; worstY3d = yi; worstZ3d = zi; }
                        }
                    }
                }
                std::cout << "[VyRealMeshUniformRhsStaysSymmetric] EigenDecomp3d A/B comparison -- "
                          << "same boundaryHost/shift/rhs, X treated via eigen-transform instead of "
                          << "Thomas sweep: " << violations3d << "/" << totalChecked3d
                          << " pairs violate 1e-6 relative tolerance; worst at ("
                          << worstX3d << "," << worstY3d << "," << worstZ3d << ")=" << at3d(worstX3d, worstY3d, worstZ3d)
                          << " vs (" << worstZ3d << "," << worstY3d << "," << worstX3d << ")=" << at3d(worstZ3d, worstY3d, worstX3d)
                          << " relDiff=" << maxRelDiff3d << "\n";
                EXPECT_LT(maxRelDiff3d, 1e-6)
                    << violations3d << "/" << totalChecked3d << " (x,y,z)<->(z,y,x) pairs violate symmetry under "
                    << "EigenDecomp3d (eigen-transform for all 3 axes, no Thomas sweep); worst at ("
                    << worstX3d << "," << worstY3d << "," << worstZ3d << ") vs (" << worstZ3d << "," << worstY3d << "," << worstX3d << ")";
            }

            // ----------------------------------------------------------------
            // Direct eigenvalue-spectrum comparison. lapEigen is computed
            // once, by Eigen<T>::make(), in the EigenDecompSolver base
            // constructor, and shared by every solver subclass built on top
            // of it -- including both ed (EigenDecompThomas) and ed3d
            // (EigenDecomp3d) above, even though EigenDecompThomas's own
            // solve() never reads vals.x/vecs.x (X stays in real space via
            // the Thomas sweep there; see multLEigenValInverse in
            // EigenDecompThomas.cu, which reads only eValsY[row]/eValsZ[layer]).
            // X and Z carry bit-identical FluxLapl delta data in this config
            // (aspect_ratio=width_ratio=1.0), so their 1D operators are the
            // same matrix and their eigenvalue SETS (sorted) must be
            // identical, regardless of which "slot" each occupies. This
            // checks Eigen<T>::make() itself, directly, isolating whether the
            // asymmetry confirmed above (bit-identical in both
            // EigenDecompThomas and EigenDecomp3d, so not specific to either
            // solver's own dispatch/combination logic) already exists at the
            // eigendecomposition step, or only appears later when the
            // eigenvalues/eigenvectors get combined/applied.
            //
            // Pulled out via SquareMat::diag(0).set(...)+get(), mirroring
            // checkEigens' own Lambda construction above (SquareMat<T>
            // Lambda = create(...); Lambda.fill(0,hand);
            // Lambda.diag(0).set(lambda,hand);) rather than assuming Vec<T>
            // has its own direct host-download method.
            {
                size_t xCount = dim.cols, zCount = dim.layers;
                ASSERT_EQ(xCount, zCount) << "test assumes dim.cols == dim.layers for this config";

                auto LambdaX = SquareMat<Real>::create(xCount, hands[0]);
                LambdaX.fill(0, hands[0]);
                LambdaX.diag(0).set(ed.lapEigen.vals.x, hands[0]);
                std::vector<Real> LambdaXHost = LambdaX.toHost(hands[0]);

                auto LambdaZ = SquareMat<Real>::create(zCount, hands[0]);
                LambdaZ.fill(0, hands[0]);
                LambdaZ.diag(0).set(ed.lapEigen.vals.z, hands[0]);
                std::vector<Real> LambdaZHost = LambdaZ.toHost(hands[0]);

                std::vector<Real> sortedX(xCount), sortedZ(zCount);
                for (size_t i = 0; i < xCount; ++i) sortedX[i] = LambdaXHost[i * xCount + i];
                for (size_t i = 0; i < zCount; ++i) sortedZ[i] = LambdaZHost[i * zCount + i];

                // UNSORTED comparison first, in raw mode-index order, before
                // sortedX/sortedZ get mutated below -- a sorted-set match
                // (checked next) doesn't rule out the values being the same
                // SET in a different per-mode order, which matters if the
                // paired eigenvectors didn't get reordered the same way.
                Real maxUnsortedValDiff = 0;
                size_t worstUnsortedIdx = 0;
                for (size_t i = 0; i < xCount; ++i) {
                    Real d = relDiff(sortedX[i], sortedZ[i]);
                    if (d > maxUnsortedValDiff) { maxUnsortedValDiff = d; worstUnsortedIdx = i; }
                }
                std::cout << "[VyRealMeshUniformRhsStaysSymmetric] UNSORTED (raw mode-index order) eigenvalue "
                          << "comparison (lapEigen.vals.x[k] vs lapEigen.vals.z[k]): max relative diff = "
                          << maxUnsortedValDiff << " at index " << worstUnsortedIdx << "\n";

                // Manual insertion sort (avoids relying on <algorithm> being
                // transitively included); N=101 here, so O(N^2) is negligible.
                auto simpleSort = [](std::vector<Real>& v) {
                    for (size_t i = 1; i < v.size(); ++i) {
                        Real key = v[i];
                        size_t j = i;
                        while (j > 0 && v[j - 1] > key) { v[j] = v[j - 1]; --j; }
                        v[j] = key;
                    }
                };
                simpleSort(sortedX);
                simpleSort(sortedZ);

                Real maxEigRelDiff = 0;
                size_t worstEigIdx = 0;
                for (size_t i = 0; i < xCount; ++i) {
                    Real d = relDiff(sortedX[i], sortedZ[i]);
                    if (d > maxEigRelDiff) { maxEigRelDiff = d; worstEigIdx = i; }
                }
                std::cout << "[VyRealMeshUniformRhsStaysSymmetric] sorted eigenvalue-spectrum comparison "
                          << "(lapEigen.vals.x vs lapEigen.vals.z, " << xCount << " values each): "
                          << "max relative diff = " << maxEigRelDiff << " at sorted index " << worstEigIdx
                          << " (sortedX=" << sortedX[worstEigIdx] << ", sortedZ=" << sortedZ[worstEigIdx] << ")\n";
                EXPECT_LT(maxEigRelDiff, 1e-6)
                    << "X and Z axes get identical input deltas/kind/BCs but Eigen<T>::make() produces "
                    << "different eigenvalue spectra (sorted) -- max relative diff " << maxEigRelDiff
                    << " at sorted index " << worstEigIdx << " (sortedX=" << sortedX[worstEigIdx]
                    << ", sortedZ=" << sortedZ[worstEigIdx] << ")";
            }

            // ----------------------------------------------------------------
            // Direct eigenVECTOR comparison. L_x == L_z exactly (just proven
            // above) and vals.x/vals.z match both as a sorted set AND
            // (checked just above) in raw mode-index order -- so if
            // Eigen<T>::make() is a deterministic function of its input,
            // vecs.x and vecs.z should be bit-identical too. vecs.x/vecs.z
            // are SquareMat<Real>, which (unlike Vec<T> above) is already
            // confirmed to support .get(hostPtr,hand) directly (used
            // throughout checkEigens), so no SquareMat::diag() workaround is
            // needed here -- call .get() straight on the member expression,
            // with no intermediate copy of the member itself.
            {
                size_t n = ed.lapEigen.vecs.x._rows;
                ASSERT_EQ(n, ed.lapEigen.vecs.z._rows) << "test assumes vecs.x and vecs.z are the same size";
                ASSERT_EQ(ed.lapEigen.vecs.x._cols, ed.lapEigen.vecs.z._cols) << "test assumes vecs.x and vecs.z are the same size";

                std::vector<Real> VxHost = ed.lapEigen.vecs.x.toHost(hands[0]), VzHost = ed.lapEigen.vecs.z.toHost(hands[0]);

                Real maxVecDiff = 0;
                size_t worstVecI = 0, worstVecJ = 0;
                for (size_t i = 0; i < n; ++i) {
                    for (size_t j = 0; j < n; ++j) {
                        Real d = relDiff(VxHost[i * n + j], VzHost[i * n + j]);
                        if (d > maxVecDiff) { maxVecDiff = d; worstVecI = i; worstVecJ = j; }
                    }
                }
                std::cout << "[VyRealMeshUniformRhsStaysSymmetric] eigenvector comparison "
                          << "(lapEigen.vecs.x vs lapEigen.vecs.z, " << n << "x" << n << "): "
                          << "max relative diff = " << maxVecDiff << " at (" << worstVecI << "," << worstVecJ << ")\n";
                EXPECT_LT(maxVecDiff, 1e-6)
                    << "L_x == L_z exactly and their eigenvalues match, but Eigen<T>::make() produces "
                    << "different eigenvectors for X and Z -- max relative diff " << maxVecDiff << " at ("
                    << worstVecI << "," << worstVecJ << ")";
            }

            // ----------------------------------------------------------------
            // Dense per-axis operator comparison, direct AND transposed.
            // vals.x/vals.z matching exactly (relDiff=0, just shown above)
            // does NOT prove L_x == L_z as matrices: a matrix and its
            // TRANSPOSE always share the same eigenvalues (same
            // characteristic polynomial) while generally having different
            // eigenvectors and producing different solutions to Lv=b. So an
            // exact eigenvalue match combined with the massively broken
            // exchange-symmetric solve confirmed above is exactly the
            // signature a transpose-type discrepancy between L_x and L_z
            // would produce -- e.g. the FluxLapl stencil's off-diagonal
            // "left"/"right" coupling built in opposite traversal order for
            // one axis vs the other. Laplacian1d::dense(axisIdx,...) is
            // already used, unmodified, by the existing
            // boundaryBattery/checkEigens tests above (axis 0=X, 1=Y, 2=Z),
            // so this reuses a proven call shape rather than introducing a
            // new one.
            {
                Laplacian1d<Real> laplacian1dXZ(boundaryHost.forDevice(), hands[0]);
                auto Lx = laplacian1dXZ.dense(0, hands[0]);
                auto Lz = laplacian1dXZ.dense(2, hands[0]);
                ASSERT_EQ(Lx._rows, Lz._rows) << "test assumes X and Z dense operators are the same size";
                ASSERT_EQ(Lx._cols, Lz._cols) << "test assumes X and Z dense operators are the same size";

                size_t n = Lx._rows;
                std::vector<Real> LxHost = Lx.toHost(hands[0]), LzHost = Lz.toHost(hands[0]);

                // Check both a direct elementwise match and a transposed
                // match; report both, so the message itself tells us which
                // hypothesis fits regardless of which one trips the assert.
                Real maxDirectDiff = 0, maxTransposeDiff = 0;
                size_t worstDirectI = 0, worstDirectJ = 0, worstTransI = 0, worstTransJ = 0;
                for (size_t i = 0; i < n; ++i) {
                    for (size_t j = 0; j < n; ++j) {
                        Real lxij = LxHost[i * n + j];
                        Real lzij = LzHost[i * n + j];
                        Real lzji = LzHost[j * n + i];

                        Real dDirect = relDiff(lxij, lzij);
                        if (dDirect > maxDirectDiff) { maxDirectDiff = dDirect; worstDirectI = i; worstDirectJ = j; }

                        Real dTrans = relDiff(lxij, lzji);
                        if (dTrans > maxTransposeDiff) { maxTransposeDiff = dTrans; worstTransI = i; worstTransJ = j; }
                    }
                }
                std::cout << "[VyRealMeshUniformRhsStaysSymmetric] dense 1D operator comparison (X=dense(0) vs "
                          << "Z=dense(2), " << n << "x" << n << "): direct elementwise max relative diff = "
                          << maxDirectDiff << " at (" << worstDirectI << "," << worstDirectJ << "); "
                          << "transposed (Lx[i][j] vs Lz[j][i]) max relative diff = " << maxTransposeDiff
                          << " at (" << worstTransI << "," << worstTransJ << ")\n";
                EXPECT_LT(maxDirectDiff, 1e-6)
                    << "Laplacian1d builds different dense 1D operators for X and Z despite identical input "
                    << "data -- direct elementwise max relative diff " << maxDirectDiff << " at ("
                    << worstDirectI << "," << worstDirectJ << "); transposed max relative diff was "
                    << maxTransposeDiff << " (a small transposed diff would mean L_x is Z's operator, transposed)";
            }

            // ----------------------------------------------------------------
            // Universal eigenpair check (does L*V == V*Lambda?), run directly
            // on THIS real, asymmetric config via checkEigens itself (defined
            // above, already proven correct elsewhere in this file via
            // boundaryBattery) instead of a hand-rolled host-side matmul.
            //
            // Two prior attempts at this check reinvented the matmul on the
            // host, reading SquareMat::get()'s flat buffer first as row-major
            // then as column-major. BOTH produced widespread, mutually
            // inconsistent violations (8760/10201 and 1592/10201 entries
            // respectively) with neither reading clean -- two different
            // guessed layouts both failing is itself a strong sign the bug
            // was in that hand-rolled matmul, not in the solver. checkEigens
            // sidesteps the question entirely: it multiplies via
            // SquareMat::mult() internally, so whatever SquareMat's actual
            // layout is, it's handled correctly by the library's own code --
            // the same code already proven correct for boundaryBattery's
            // passing tests. The one real defect in calling it directly is
            // its default tolerance (1e-8, absolute) being meaningless at the
            // ~1e10 eigenvalue scale seen here (sortedX=-3.31078e+10, logged
            // above); passing an explicit, scale-appropriate tolerance fixes
            // that without touching checkEigens itself. Its ASSERT_NEAR loop
            // stops at the first failing entry rather than reporting the
            // worst one -- acceptable here since the question is binary
            // (does the real eigendecomposition satisfy this identity at
            // all?), not which entry is worst.
            {
                Laplacian1d<Real> laplacian1dCheck(boundaryHost.forDevice(), hands[0]);
                auto LxCheck = laplacian1dCheck.dense(0, hands[0]);
                auto LzCheck = laplacian1dCheck.dense(2, hands[0]);

                // Eigenvalues here run ~1e10 in magnitude (sortedX above), so
                // L*V and V*Lambda entries are plausibly ~1e9-1e10; 1e4 is
                // roughly 1e-6 relative at that scale -- far tighter than the
                // ~1e9-1e10-scale error the observed bug would produce if it
                // were present here too, while not spuriously tripping on
                // ordinary double-precision rounding at this magnitude.
                Real eigenpairTol = Real(1e4);
                checkEigens(LxCheck, ed.lapEigen.vecs.x, ed.lapEigen.vals.x, hands[0],
                            "Vy real X-axis universal eigenpair check (L*V=V*Lambda)", false, eigenpairTol);
                checkEigens(LzCheck, ed.lapEigen.vecs.z, ed.lapEigen.vals.z, hands[0],
                            "Vy real Z-axis universal eigenpair check (L*V=V*Lambda)", false, eigenpairTol);
                std::cout << "[VyRealMeshUniformRhsStaysSymmetric] universal eigenpair check via checkEigens "
                          << "(trusted SquareMat::mult(), not a hand-rolled host matmul) completed for both "
                          << "X and Z at absolute tolerance " << eigenpairTol << " -- any ASSERT_NEAR failure "
                          << "this triggered appears above with its own flat index, row and column.\n";
            }
        });
}

// ============================================================================
// Size x shift bisection. The N=100, shift=6.45e7 (Vy's real config) case
// above originally reported a large residual via a check that omitted the
// shift term (fixed now -- see the comment on that test). At shift=0 that
// omission is a no-op (the missing term is -0*x), so the shift=0 numbers
// below are unaffected either way; only the shift!=0 corners needed the fix.
// Cross-referenced against AlexCudaCompatibility.f90, which uses this exact
// thomas=true/shift=shiftVelocity/FluxLapl-VariableDeltaLapl-FluxLapl
// combination for Vy and is stable, so the shared solver code is not what
// we're hunting for -- this scan is about whether grid size N changes
// anything, not about re-litigating solve() itself. The synthetic
// VxShapedAsymmetricGrid/VyShapedAsymmetricGrid tests pass at small size
// (5-11 per axis) with shift=0; FluxLaplacian_SmallScale passes at small
// size (11) WITH a large shift (3.48568e6, uniform deltas on all three
// axes). This test computes the relative residual of (L-shift*I)*x_solved
// vs rhs at all four corners of N=10/100 x shift=0/real, in one run.
// ============================================================================

template<typename Real>
Real vyShapedRelativeResidual(int N, Real shiftVelocity, Handles& hands) {
    const Real stretchFactor = Real(10.0);
    AxisSpacingForTest<Real> xAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    AxisSpacingForTest<Real> yAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    AxisSpacingForTest<Real> zAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);

    GridDim dim(/*rows=*/N, /*cols=*/N + 1, /*layers=*/N + 1);
    XYZ<std::vector<Real>> deltas(xAxis.hHalf, yAxis.hFull, zAxis.hHalf);
    XYZ<eigen::LaplOperatorT> kind(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    Real relResidual = -1;
    buildBoundaryConfigAndLaunch<Real>(dim, deltas, allDirichlet, allDirichlet, zeroR3, zeroR3, kind, hands[0],
        [&](const auto& boundaryHost) {
            EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

            auto rhs = SimpleArray<Real>::createFilled(dim.size(), Real(1.0), hands[0]);

            auto x = SimpleArray<Real>::createFilled(dim.size(), 0, hands[0]);
            ed.solve(x, rhs, hands[0]);

            auto laplacian = poisson::laplacian<Real>(boundaryHost.forDevice(), hands[0]);
            auto residual = SimpleArray<Real>::createFilled(dim.size(), Real(1.0), hands[0]);
            laplacian.bandedMult(x, residual, &hands[0], GPUScalar<Real>::get(1, hands[0]), GPUScalar<Real>::get(-1, hands[0]), false);
            // residual now holds L*x - rhs; subtract shift*x to check what
            // solve() actually promises: (L - shift*I)*x - rhs.
            auto negShift = Singleton<Real>::create(-shiftVelocity, hands[0]);
            residual.add(x, &negShift, &hands[0]);

            auto normDevice = x.get(0);
            Real normHost[1];
            residual.norm(normDevice, hands[0]);
            normDevice.get(normHost, hands[0]);
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());

            Real rhsNorm = std::sqrt(Real(dim.size()));
            relResidual = normHost[0] / rhsNorm;
        });
    return relResidual;
}

TEST(ThomasAxisAssignment, VyShapedSizeShiftBisection) {
    Handles hands(3);
    using Real = double;

    const Real shiftVelocity = Real(1.5) / (Real(1e-4) * (Real(1) / std::sqrt(Real(1.85185185e7))));

    Real residSmallNoShift = vyShapedRelativeResidual<Real>(10, Real(0), hands);
    Real residSmallShift   = vyShapedRelativeResidual<Real>(10, shiftVelocity, hands);
    Real residLargeNoShift = vyShapedRelativeResidual<Real>(100, Real(0), hands);
    Real residLargeShift   = vyShapedRelativeResidual<Real>(100, shiftVelocity, hands);

    std::cout << "[VyShapedSizeShiftBisection] relative residuals:\n"
              << "  N=10,  shift=0              : " << residSmallNoShift << "\n"
              << "  N=10,  shift=" << shiftVelocity << " : " << residSmallShift << "\n"
              << "  N=100, shift=0              : " << residLargeNoShift << "\n"
              << "  N=100, shift=" << shiftVelocity << " : " << residLargeShift << "\n";

    EXPECT_LT(residSmallNoShift, 1e-6) << "N=10, shift=0 residual";
    EXPECT_LT(residSmallShift, 1e-6) << "N=10, shift=" << shiftVelocity << " residual";
    EXPECT_LT(residLargeNoShift, 1e-6) << "N=100, shift=0 residual";
    EXPECT_LT(residLargeShift, 1e-6) << "N=100, shift=" << shiftVelocity << " residual";
}

// ============================================================================
// Y/Z-role interchangeability check.
//
// Reading FortranBindings.hpp's initEigenDecomp_d (the entry point Fortran's
// AlexCudaCompatibility.f90 calls for Vy) line by line shows it does NOT
// forward dim1/dim2/dim3 straight through to initEigenDecompSolver's
// rows/cols/layers (and x/y/z delta) slots -- it reorders them:
//
//   initEigenDecompSolver<double>(
//       dim1Length, dim3Length, dim2Length,       // -> rows, cols, layers
//       dim3Delta,  dim1Delta,  dim2Delta,        // -> xDelta, yDelta, zDelta
//       dim3SegType, dim1SegType, dim2SegType,    // -> xSeg, ySeg, zSeg
//       ... dim3*Neumann/Val, dim1*Neumann/Val, dim2*Neumann/Val ...)
//
// i.e. GPU-role-X <- Fortran's dim3, GPU-role-Y <- dim1, GPU-role-Z <- dim2:
// a 3-cycle, not an identity map. AlexCudaCompatibility.f90's real Vy call
// (lines 130-149) passes dim1=HPx/FluxLapl (physical X), dim2=Hy12/
// VariableDeltaLapl (physical Y), dim3=HPz/FluxLapl (physical Z) -- its own
// natural dim1/dim2/dim3 = X/Y/Z storage order. Pushed through the 3-cycle,
// Fortran's Vy solver actually receives: GPU-X-role (Thomas-swept) <- HPz
// (physical Z), GPU-Y-role (eigen-transformed) <- HPx (physical X),
// GPU-Z-role (eigen-transformed) <- Hy12 (physical Y, the VariableDeltaLapl
// axis).
//
// GpuSolverSetup.cu's buildFieldSolver, by contrast, calls EigenDecompThomas
// directly -- no FortranBindings.hpp, no permutation -- with
// GridDim(ny, nx1, nz1) and deltaForVy(hostHpx(), hostHy12(), hostHpz()):
// GPU-X-role (Thomas) <- HPx (physical X), GPU-Y-role (eigen) <- Hy12
// (physical Y, VariableDeltaLapl), GPU-Z-role (eigen) <- HPz (physical Z).
//
// For a square duct, physical X and physical Z meshes are identical, so
// which of the two FluxLapl arrays lands on the Thomas axis is numerically
// inert either way. What's NOT obviously inert, if the solver treats its
// Y-role and Z-role asymmetrically in any way, is that Fortran's effective
// construction puts the VariableDeltaLapl axis on Z-role while C++'s puts it
// on Y-role -- the two paths would then be solving genuinely different
// linear systems, not relabelled copies of the same one. This test checks
// exactly that, standalone (synthetic hand-written delta arrays, no
// dependency on the real mesh): build one solver with (X=FluxLapl A,
// Y=VariableDeltaLapl B, Z=FluxLapl C) -- GpuSolverSetup.cu's own pattern --
// and a second with B and C swapped onto the other role, X/A untouched --
// Fortran's effective pattern -- then check whether the second solver's
// solution, read back with its Y and Z arguments swapped, reproduces the
// first solver's solution exactly at every corresponding physical point. If
// EigenDecompThomas's Y-role and Z-role are truly interchangeable, it must.
// ----------------------------------------------------------------------
TEST(ThomasAxisAssignment, VyRealMeshYZRoleSwapMatchesTranspose) {
    Handles hands(3);
    using Real = double;

    // Deliberately distinct axis lengths so a role mixup can't hide behind
    // coincidentally equal sizes. Synthetic data -- this test only checks
    // whether EigenDecompThomas's Y-role and Z-role are interchangeable, so
    // it doesn't need the real mesh.
    const int nx1 = 12, nyLen = 9, nzLen = 15;

    // generateAxisDeltas (already defined above, used by the passing
    // VxShapedAsymmetricGrid/VyShapedAsymmetricGrid tests) -- not hand-rolled
    // values -- because FluxLapl deltas aren't free: they must be the
    // wall/centre distances of n cells tiling the segment wall-to-wall
    // (d_0=W_0/2, d_i=(W_{i-1}+W_i)/2, d_n=W_{n-1}/2), which the library
    // validates and a hand-rolled smooth sequence does not generally satisfy
    // (confirmed the hard way: an earlier version of this test fabricated
    // A/B/C directly and the library rightly threw
    // "FluxLapl deltas are inconsistent" at construction). One shared rng,
    // advanced across all three calls exactly like generateMixedKindDeltas
    // does, so A/B/C are deterministic and reproducible.
    std::mt19937 rng(24601);
    std::vector<Real> A = generateAxisDeltas<Real>(nx1, eigen::FluxLapl, rng);
    std::vector<Real> B = generateAxisDeltas<Real>(nyLen, eigen::VariableDeltaLapl, rng);
    std::vector<Real> C = generateAxisDeltas<Real>(nzLen, eigen::FluxLapl, rng);

    // DIAGNOSTIC (temporary): check A and C individually against the exact
    // same wall-reconstruction rule buildBoundaryConfigAndLaunch applies,
    // with no GridDim/role involved at all. By hand, generateAxisDeltas's
    // FluxLapl branch should reconstruct exactly (w'[0]=2d[0]=W0, and each
    // w'[i]=2d[i]-w'[i-1] telescopes back to W_i), so this should print OK
    // for both -- if either one THREW here, the bug is in generation, not
    // in which axis role A/C get assigned to afterward.
    try {
        auto wA = makeFvmWidths<Real>(A);
        std::cout << "[YZRoleSwap diag] makeFvmWidths(A) OK, reconstructed " << wA.size() << " widths\n";
    } catch (const std::exception& e) {
        std::cout << "[YZRoleSwap diag] makeFvmWidths(A) THREW: " << e.what() << "\n";
    }
    try {
        auto wC = makeFvmWidths<Real>(C);
        std::cout << "[YZRoleSwap diag] makeFvmWidths(C) OK, reconstructed " << wC.size() << " widths\n";
    } catch (const std::exception& e) {
        std::cout << "[YZRoleSwap diag] makeFvmWidths(C) THREW: " << e.what() << "\n";
    }

    // Vy's real Hartmann=1000 shift magnitude; only roughly matters here.
    const Real shiftVelocity = Real(1.5) / (Real(1e-4) * (Real(1) / std::sqrt(Real(1.85185185e7))));
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    GridDim dimOriginal(/*rows=*/nyLen, /*cols=*/nx1, /*layers=*/nzLen);
    GridDim dimSwapped(/*rows=*/nzLen, /*cols=*/nx1, /*layers=*/nyLen);

    std::vector<Real> xOriginalHost(dimOriginal.size()), xSwappedHost(dimSwapped.size());

    // DIAGNOSTIC (temporary): try/catch each construction separately so we
    // learn exactly which one throws (and why), instead of gtest just
    // reporting "exception thrown in test body" with no indication of
    // which of the two buildBoundaryConfigAndLaunch calls is responsible.
    bool originalOk = false, swappedOk = false;
    std::string originalErr, swappedErr;

    XYZ<std::vector<Real>> deltasOriginal(A, B, C);
    XYZ<eigen::LaplOperatorT> kindOriginal(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    try {
        buildBoundaryConfigAndLaunch<Real>(dimOriginal, deltasOriginal, allDirichlet, allDirichlet, zeroR3, zeroR3, kindOriginal, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

                auto rhs = SimpleArray<Real>::createFilled(dimOriginal.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimOriginal.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);

                xOriginalHost = x.toHost(hands[0]);
            });
        originalOk = true;
    } catch (const std::exception& e) {
        originalErr = e.what();
    }

    XYZ<std::vector<Real>> deltasSwapped(A, C, B);
    XYZ<eigen::LaplOperatorT> kindSwapped(eigen::FluxLapl, eigen::FluxLapl, eigen::VariableDeltaLapl);
    try {
        buildBoundaryConfigAndLaunch<Real>(dimSwapped, deltasSwapped, allDirichlet, allDirichlet, zeroR3, zeroR3, kindSwapped, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

                auto rhs = SimpleArray<Real>::createFilled(dimSwapped.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimSwapped.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);

                xSwappedHost = x.toHost(hands[0]);
            });
        swappedOk = true;
    } catch (const std::exception& e) {
        swappedErr = e.what();
    }

    std::cout << "[YZRoleSwap diag] ORIGINAL (X=A/Y=B/Z=C, kind=Flux/Var/Flux) construction: "
              << (originalOk ? "OK" : ("THREW: " + originalErr)) << "\n";
    std::cout << "[YZRoleSwap diag] SWAPPED  (X=A/Y=C/Z=B, kind=Flux/Flux/Var) construction: "
              << (swappedOk ? "OK" : ("THREW: " + swappedErr)) << "\n";

    ASSERT_TRUE(originalOk && swappedOk)
        << "At least one construction threw before any numeric comparison could run -- see the "
        << "[YZRoleSwap diag] lines above for exactly which one and why. "
        << "original: " << (originalOk ? "ok" : originalErr) << " | "
        << "swapped: " << (swappedOk ? "ok" : swappedErr);

    for (Real v : xOriginalHost) ASSERT_TRUE(std::isfinite(v)) << "original construction produced a non-finite value -- not a valid baseline.";
    for (Real v : xSwappedHost)  ASSERT_TRUE(std::isfinite(v)) << "swapped construction produced a non-finite value -- not a valid baseline.";

    auto atOriginal = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(yi - 1) + (size_t)dimOriginal.rows * ((size_t)(zi - 1) + (size_t)dimOriginal.layers * (size_t)(xi - 1));
        return xOriginalHost[idx];
    };
    // Swapped's 2nd argument is its Y-role index (native C/Z-index in
    // "original" terms), 3rd argument is its Z-role index (native B/Y-index).
    auto atSwapped = [&](int xi, int yRoleIdx, int zRoleIdx) -> Real {
        size_t idx = (size_t)(yRoleIdx - 1) + (size_t)dimSwapped.rows * ((size_t)(zRoleIdx - 1) + (size_t)dimSwapped.layers * (size_t)(xi - 1));
        return xSwappedHost[idx];
    };

    auto relDiff = [](Real a, Real b) {
        Real absA = std::abs(a), absB = std::abs(b);
        Real scale = absA > absB ? absA : absB;
        if (scale < Real(1e-300)) scale = Real(1e-300);
        return std::abs(a - b) / scale;
    };

    Real maxRelDiff = 0;
    int worstXi = 0, worstYi = 0, worstZi = 0;
    size_t violations = 0, total = 0;
    for (int zi = 1; zi <= nzLen; ++zi) {
        for (int yi = 1; yi <= nyLen; ++yi) {
            for (int xi = 1; xi <= nx1; ++xi) {
                ++total;
                Real original = atOriginal(xi, yi, zi);
                Real swapped = atSwapped(xi, /*Y-role=C/Z-native-index=*/ zi, /*Z-role=B/Y-native-index=*/ yi);
                Real d = relDiff(original, swapped);
                if (d >= 1e-6) ++violations;
                if (d > maxRelDiff) { maxRelDiff = d; worstXi = xi; worstYi = yi; worstZi = zi; }
            }
        }
    }
    std::cout << "[VyRealMeshYZRoleSwapMatchesTranspose] " << violations << "/" << total
              << " points violate 1e-6 after swapping which array (VariableDeltaLapl B vs FluxLapl C) "
              << "occupies the Y-role vs the Z-role; worst relative diff = " << maxRelDiff
              << " at physical point (xi=" << worstXi << ",yi=" << worstYi << ",zi=" << worstZi << ")\n";
    EXPECT_LT(maxRelDiff, 1e-6)
        << violations << "/" << total << " points differ by more than 1e-6 between the Y=B/Z=C "
        << "construction and the Y=C/Z=B construction, read back at the corresponding physical point. "
        << "EigenDecompThomas's Y-role and Z-role are NOT interchangeable -- which would mean Fortran's "
        << "init_eigen_decomp_d permutation (which swaps exactly this pair for Vy, see comment above) is "
        << "not a harmless relabeling: Fortran and C++ end up solving genuinely different linear systems "
        << "for what's meant to be the same physical Vy field.";
}

// Direct analog of VyRealMeshYZRoleSwapMatchesTranspose above, but for the
// OTHER pair. That test proved Y-role/Z-role are interchangeable (passed
// cleanly), which rules out Fortran's Y<->Z relabeling as the explanation
// for the x<->z asymmetry bug. But Fortran's init_eigen_decomp_d permutation
// for Vy does something else too: it puts physical Z into the X-role (the
// one EigenDecompThomas Thomas-sweeps), while GpuSolverSetup.cu's direct
// C++ construction puts physical X there instead. This test checks THAT
// swap specifically: does it matter which physical axis occupies the
// Thomas-swept X-role vs the eigen-transformed Z-role, holding the
// VariableDeltaLapl axis fixed on Y throughout?
TEST(ThomasAxisAssignment, VyRealMeshXZRoleSwapMatchesTranspose) {
    Handles hands(3);
    using Real = double;

    const int nx1 = 12, nyLen = 9, nzLen = 15;

    std::mt19937 rng(24601);
    std::vector<Real> A = generateAxisDeltas<Real>(nx1, eigen::FluxLapl, rng);
    std::vector<Real> B = generateAxisDeltas<Real>(nyLen, eigen::VariableDeltaLapl, rng);
    std::vector<Real> C = generateAxisDeltas<Real>(nzLen, eigen::FluxLapl, rng);

    const Real shiftVelocity = Real(1.5) / (Real(1e-4) * (Real(1) / std::sqrt(Real(1.85185185e7))));
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    // original: X-role=A(len nx1), Y-role=B(len nyLen, VariableDeltaLapl), Z-role=C(len nzLen)
    GridDim dimOriginal(/*rows=*/nyLen, /*cols=*/nx1, /*layers=*/nzLen);
    // swapped: X-role=C(len nzLen), Y-role=B unchanged, Z-role=A(len nx1)
    GridDim dimSwapped(/*rows=*/nyLen, /*cols=*/nzLen, /*layers=*/nx1);

    std::vector<Real> xOriginalHost(dimOriginal.size()), xSwappedHost(dimSwapped.size());

    bool originalOk = false, swappedOk = false;
    std::string originalErr, swappedErr;

    XYZ<std::vector<Real>> deltasOriginal(A, B, C);
    XYZ<eigen::LaplOperatorT> kindOriginal(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    try {
        buildBoundaryConfigAndLaunch<Real>(dimOriginal, deltasOriginal, allDirichlet, allDirichlet, zeroR3, zeroR3, kindOriginal, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

                auto rhs = SimpleArray<Real>::createFilled(dimOriginal.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimOriginal.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);

                xOriginalHost = x.toHost(hands[0]);
            });
        originalOk = true;
    } catch (const std::exception& e) {
        originalErr = e.what();
    }

    XYZ<std::vector<Real>> deltasSwapped(C, B, A);
    XYZ<eigen::LaplOperatorT> kindSwapped(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    try {
        buildBoundaryConfigAndLaunch<Real>(dimSwapped, deltasSwapped, allDirichlet, allDirichlet, zeroR3, zeroR3, kindSwapped, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

                auto rhs = SimpleArray<Real>::createFilled(dimSwapped.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimSwapped.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);

                xSwappedHost = x.toHost(hands[0]);
            });
        swappedOk = true;
    } catch (const std::exception& e) {
        swappedErr = e.what();
    }

    std::cout << "[XZRoleSwap diag] ORIGINAL (X-role=A/Z-role=C) construction: "
              << (originalOk ? "OK" : ("THREW: " + originalErr)) << "\n";
    std::cout << "[XZRoleSwap diag] SWAPPED  (X-role=C/Z-role=A) construction: "
              << (swappedOk ? "OK" : ("THREW: " + swappedErr)) << "\n";

    ASSERT_TRUE(originalOk && swappedOk)
        << "At least one construction threw before any numeric comparison could run -- see the "
        << "[XZRoleSwap diag] lines above for exactly which one and why. "
        << "original: " << (originalOk ? "ok" : originalErr) << " | "
        << "swapped: " << (swappedOk ? "ok" : swappedErr);

    for (Real v : xOriginalHost) ASSERT_TRUE(std::isfinite(v)) << "original construction produced a non-finite value -- not a valid baseline.";
    for (Real v : xSwappedHost)  ASSERT_TRUE(std::isfinite(v)) << "swapped construction produced a non-finite value -- not a valid baseline.";

    auto atOriginal = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(yi - 1) + (size_t)dimOriginal.rows * ((size_t)(zi - 1) + (size_t)dimOriginal.layers * (size_t)(xi - 1));
        return xOriginalHost[idx];
    };
    // Swapped's 1st argument is its X-role index (native C/Z-index in
    // "original" terms), 3rd argument is its Z-role index (native A/X-index).
    auto atSwapped = [&](int xRoleIdx, int yi, int zRoleIdx) -> Real {
        size_t idx = (size_t)(yi - 1) + (size_t)dimSwapped.rows * ((size_t)(zRoleIdx - 1) + (size_t)dimSwapped.layers * (size_t)(xRoleIdx - 1));
        return xSwappedHost[idx];
    };

    auto relDiff = [](Real a, Real b) {
        Real absA = std::abs(a), absB = std::abs(b);
        Real scale = absA > absB ? absA : absB;
        if (scale < Real(1e-300)) scale = Real(1e-300);
        return std::abs(a - b) / scale;
    };

    Real maxRelDiff = 0;
    int worstXi = 0, worstYi = 0, worstZi = 0;
    size_t violations = 0, total = 0;
    for (int zi = 1; zi <= nzLen; ++zi) {
        for (int yi = 1; yi <= nyLen; ++yi) {
            for (int xi = 1; xi <= nx1; ++xi) {
                ++total;
                Real original = atOriginal(xi, yi, zi);
                // original's (xi,zi) [native A-index, native C-index] maps to
                // swapped's (xRole=zi [native C-index], zRole=xi [native A-index]).
                Real swapped = atSwapped(/*xRole=*/ zi, yi, /*zRole=*/ xi);
                Real d = relDiff(original, swapped);
                if (d >= 1e-6) ++violations;
                if (d > maxRelDiff) { maxRelDiff = d; worstXi = xi; worstYi = yi; worstZi = zi; }
            }
        }
    }
    std::cout << "[VyRealMeshXZRoleSwapMatchesTranspose] " << violations << "/" << total
              << " points violate 1e-6 after swapping which array (Thomas-swept X-role vs "
              << "eigen-transformed Z-role) occupies physical-X-shaped data (A) vs physical-Z-shaped "
              << "data (C); worst relative diff = " << maxRelDiff
              << " at physical point (xi=" << worstXi << ",yi=" << worstYi << ",zi=" << worstZi << ")\n";
    EXPECT_LT(maxRelDiff, 1e-6)
        << violations << "/" << total << " points differ by more than 1e-6 between the X=A/Z=C "
        << "construction and the X=C/Z=A construction, read back at the corresponding physical point. "
        << "EigenDecompThomas's X-role (Thomas-swept) and Z-role (eigen-transformed) are NOT "
        << "interchangeable -- which would mean Fortran's init_eigen_decomp_d permutation (which puts "
        << "physical Z into the X-role for Vy, where C++'s GpuSolverSetup.cu puts physical X instead) "
        << "is not a harmless relabeling: Fortran and C++ end up solving genuinely different linear "
        << "systems for what's meant to be the same physical Vy field.";
}

// Isolates WHY VyRealMeshUniformRhsStaysSymmetric fails. That test uses
// aspectRatio=widthRatio=1.0, which means X (Thomas-role) and Z (eigen-role)
// get BIT-IDENTICAL FluxLapl delta content -- a true square duct. Every
// role-swap test above used deliberately DIFFERENT content/sizes for X vs Z
// and passed cleanly, so none of them actually exercised this degenerate
// X===Z case. Separately, VyShapedSizeShiftBisection already proves solve()
// itself inverts (L-shift*I) correctly at N=100 with this exact real shift
// value (6.45497e7) and X=Y=Z spacing -- so if VyRealMeshUniformRhsStaysSymmetric
// is failing, it's the assembled operator's x<->z symmetry, not solve
// correctness. This test runs the IDENTICAL square-duct construction (same
// aspectRatio/widthRatio/stretchFactor, same real shiftVelocity formula,
// same FluxLapl/VariableDeltaLapl/FluxLapl kind, same all-Dirichlet BCs) at
// a SMALL N instead of 100, to split two explanations: if this ALSO shows
// the asymmetry, the bug is inherent to X-role/Z-role sharing identical
// content, independent of grid size. If this PASSES, the bug needs scale
// (N~100) to appear, pointing at something size-dependent instead.
TEST(ThomasAxisAssignment, VySquareDuctSmallNStaysSymmetric) {
    Handles hands(3);
    using Real = double;

    const int N = 15;
    const Real aspectRatio = 1.0, widthRatio = 1.0, stretchFactor = 10.0;

    AxisSpacingForTest<Real> xAxis = computeAxisSpacingForTest<Real>(N, aspectRatio, stretchFactor);
    AxisSpacingForTest<Real> yAxis = computeAxisSpacingForTest<Real>(N, widthRatio, stretchFactor);
    AxisSpacingForTest<Real> zAxis = computeAxisSpacingForTest<Real>(N, Real(1), stretchFactor);

    GridDim dim(/*rows=*/N, /*cols=*/N + 1, /*layers=*/N + 1);
    XYZ<std::vector<Real>> deltas(xAxis.hHalf, yAxis.hFull, zAxis.hHalf);
    XYZ<eigen::LaplOperatorT> kind(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    const Real grashof = Real(1.85185185e7), timeStep = Real(1e-4);
    const Real correctionCoefficient = Real(1.5);
    const Real gravitationalScale = Real(1) / std::sqrt(grashof);
    const Real shiftVelocity = correctionCoefficient / (timeStep * gravitationalScale);

    buildBoundaryConfigAndLaunch<Real>(dim, deltas, allDirichlet, allDirichlet, zeroR3, zeroR3, kind, hands[0],
        [&](const auto& boundaryHost) {
            EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

            auto rhs = SimpleArray<Real>::createFilled(dim.size(), 1.0, hands[0]);

            auto x = SimpleArray<Real>::createFilled(dim.size(), 0, hands[0]);
            ed.solve(x, rhs, hands[0]);

            std::vector<Real> xHost = x.toHost(hands[0]);

            // Same residual check as VyRealMeshUniformRhsStaysSymmetric: confirms
            // solve() actually inverted (L-shift*I) for whatever L got built here.
            {
                auto laplacian = poisson::laplacian<Real>(boundaryHost.forDevice(), hands[0]);
                auto residual = SimpleArray<Real>::createFilled(dim.size(), Real(1.0), hands[0]);
                laplacian.bandedMult(x, residual, &hands[0], GPUScalar<Real>::get(1, hands[0]), GPUScalar<Real>::get(-1, hands[0]), false);
                auto negShift = Singleton<Real>::create(-shiftVelocity, hands[0]);
                residual.add(x, &negShift, &hands[0]);

                auto normDevice = x.get(0);
                Real normHost[1];
                residual.norm(normDevice, hands[0]);
                normDevice.get(normHost, hands[0]);
                CHECK_CUDA_ERROR(cudaDeviceSynchronize());

                Real rhsNorm = std::sqrt(Real(dim.size()));
                Real relResidual = normHost[0] / rhsNorm;
                EXPECT_LT(relResidual, 1e-6)
                    << "||(L-shift*I)*x_solved - rhs|| / ||rhs|| = " << relResidual
                    << " (||residual||=" << normHost[0] << ") at small N=" << N;
            }

            // Same GridDim-layout fix as VyRealMeshUniformRhsStaysSymmetric's
            // at() above: y (dim.rows) fastest, z (dim.layers) middle, x
            // (dim.cols) slowest -- not x-fastest as this used to assume.
            auto at = [&](int xi, int yi, int zi) -> Real {
                size_t idx = (size_t)(yi - 1)
                    + (size_t)dim.rows * ((size_t)(zi - 1) + (size_t)dim.layers * (size_t)(xi - 1));
                return xHost[idx];
            };

            auto relDiff = [](Real a, Real b) {
                Real absA = std::abs(a), absB = std::abs(b);
                Real scale = absA > absB ? absA : absB;
                if (scale < Real(1e-300)) scale = Real(1e-300);
                return std::abs(a - b) / scale;
            };

            Real maxRelDiff = 0;
            int worstXi = 0, worstYi = 0, worstZi = 0;
            size_t violations = 0, total = 0;
            for (int zi = 1; zi <= N + 1; ++zi) {
                for (int yi = 1; yi <= N; ++yi) {
                    for (int xi = 1; xi <= N + 1; ++xi) {
                        ++total;
                        Real a = at(xi, yi, zi), b = at(zi, yi, xi);
                        Real d = relDiff(a, b);
                        if (d >= 1e-6) ++violations;
                        if (d > maxRelDiff) { maxRelDiff = d; worstXi = xi; worstYi = yi; worstZi = zi; }
                    }
                }
            }
            std::cout << "[VySquareDuctSmallNStaysSymmetric] N=" << N << ": " << violations << "/" << total
                      << " (x,y,z)<->(z,y,x) pairs violate 1e-6; worst relative diff = " << maxRelDiff
                      << " at (xi=" << worstXi << ",yi=" << worstYi << ",zi=" << worstZi << ")"
                      << ", i.e. at(" << worstXi << "," << worstYi << "," << worstZi << ")=" << at(worstXi, worstYi, worstZi)
                      << " vs at(" << worstZi << "," << worstYi << "," << worstXi << ")=" << at(worstZi, worstYi, worstXi) << "\n";
            EXPECT_LT(maxRelDiff, 1e-6)
                << violations << "/" << total << " points violate x<->z symmetry at small N=" << N
                << " in the exact same square-duct (aspectRatio=widthRatio=1) construction as "
                << "VyRealMeshUniformRhsStaysSymmetric -- if this fails too, the bug is NOT about grid "
                << "size/scale, it's inherent to X-role and Z-role carrying bit-identical FluxLapl "
                << "content at ANY size. If this PASSES while the N=100 version fails, the bug IS "
                << "size-dependent.";
        });
}

// THE decisive test. Every role-swap test above only checked whether a SINGLE
// construction is internally self-consistent under relabeling -- none of them
// built BOTH of the real constructions side by side and compared outputs for
// the IDENTICAL physical problem. This does exactly that.
//
// Fortran's permutation, reverified directly from FortranBindings.hpp this
// round (initEigenDecomp_d -> initEigenDecompSolver(dim1Length, dim3Length,
// dim2Length, dim3Delta, dim1Delta, dim2Delta, dim3SegType, dim1SegType,
// dim2SegType, ...), with initEigenDecompSolver's OWN body confirming
// xDelta/xSegSpacing pair with cols, yDelta/ySegSpacing with rows,
// zDelta/zSegSpacing with layers via "hasVariableDelta(xSegSpacing) ? cols+1
// : 1" etc): cols(X-role, Thomas-swept) <- dim3; rows(Y-role, eigen) <-
// dim1; layers(Z-role, eigen) <- dim2. AlexCudaCompatibility.f90's Vy call
// passes dim1=physical X (FLUX_LAPL), dim2=physical Y (VARIABLE_DELTA_LAPL),
// dim3=physical Z (FLUX_LAPL). So Fortran's actual roles are: cols(X-role)
// <- physical Z; rows(Y-role) <- physical X; layers(Z-role) <- physical Y.
// C++'s GpuSolverSetup.cu instead builds GridDim(rows=physical Y,
// cols=physical X, layers=physical Z) directly, with no such permutation.
TEST(ThomasAxisAssignment, VyFortranPermutationMatchesCppForSamePhysicalProblem) {
    Handles hands(3);
    using Real = double;

    const int N = 15;
    const Real stretchFactor = 10.0;

    AxisSpacingForTest<Real> xAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    AxisSpacingForTest<Real> yAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    AxisSpacingForTest<Real> zAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);

    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    const Real grashof = Real(1.85185185e7), timeStep = Real(1e-4);
    const Real correctionCoefficient = Real(1.5);
    const Real gravitationalScale = Real(1) / std::sqrt(grashof);
    const Real shiftVelocity = correctionCoefficient / (timeStep * gravitationalScale);

    // --- C++ construction: GpuSolverSetup.cu's actual GridDim/delta/kind order ---
    GridDim dimCpp(/*rows=*/N, /*cols=*/N + 1, /*layers=*/N + 1);
    XYZ<std::vector<Real>> deltasCpp(xAxis.hHalf, yAxis.hFull, zAxis.hHalf);
    XYZ<eigen::LaplOperatorT> kindCpp(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);

    std::vector<Real> xCppHost(dimCpp.size());
    buildBoundaryConfigAndLaunch<Real>(dimCpp, deltasCpp, allDirichlet, allDirichlet, zeroR3, zeroR3, kindCpp, hands[0],
        [&](const auto& boundaryHost) {
            EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);
            auto rhs = SimpleArray<Real>::createFilled(dimCpp.size(), 1.0, hands[0]);
            auto x = SimpleArray<Real>::createFilled(dimCpp.size(), 0, hands[0]);
            ed.solve(x, rhs, hands[0]);
            xCppHost = x.toHost(hands[0]);
        });

    // --- Fortran construction: cols(X-role)<-physical Z, rows(Y-role)<-physical
    // X, layers(Z-role)<-physical Y, exactly as derived above. ---
    GridDim dimFortran(/*rows=*/N + 1, /*cols=*/N + 1, /*layers=*/N);
    XYZ<std::vector<Real>> deltasFortran(/*X-role=*/zAxis.hHalf, /*Y-role=*/xAxis.hHalf, /*Z-role=*/yAxis.hFull);
    XYZ<eigen::LaplOperatorT> kindFortran(eigen::FluxLapl, eigen::FluxLapl, eigen::VariableDeltaLapl);

    std::vector<Real> xFortranHost(dimFortran.size());
    bool fortranOk = false;
    std::string fortranErr;
    try {
        buildBoundaryConfigAndLaunch<Real>(dimFortran, deltasFortran, allDirichlet, allDirichlet, zeroR3, zeroR3, kindFortran, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);
                auto rhs = SimpleArray<Real>::createFilled(dimFortran.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimFortran.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);
                xFortranHost = x.toHost(hands[0]);
            });
        fortranOk = true;
    } catch (const std::exception& e) {
        fortranErr = e.what();
    }
    ASSERT_TRUE(fortranOk) << "Fortran-permutation construction threw: " << fortranErr;

    for (Real v : xCppHost) ASSERT_TRUE(std::isfinite(v)) << "C++ construction produced a non-finite value.";
    for (Real v : xFortranHost) ASSERT_TRUE(std::isfinite(v)) << "Fortran-permutation construction produced a non-finite value.";

    auto atCpp = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(yi - 1) + (size_t)dimCpp.rows * ((size_t)(zi - 1) + (size_t)dimCpp.layers * (size_t)(xi - 1));
        return xCppHost[idx];
    };
    // Fortran's cols(X-role) holds physical Z -> index zi; Fortran's
    // rows(Y-role) holds physical X -> index xi; Fortran's layers(Z-role)
    // holds physical Y -> index yi.
    auto atFortran = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(xi - 1) + (size_t)dimFortran.rows * ((size_t)(yi - 1) + (size_t)dimFortran.layers * (size_t)(zi - 1));
        return xFortranHost[idx];
    };

    auto relDiff = [](Real a, Real b) {
        Real absA = std::abs(a), absB = std::abs(b);
        Real scale = absA > absB ? absA : absB;
        if (scale < Real(1e-300)) scale = Real(1e-300);
        return std::abs(a - b) / scale;
    };

    Real maxRelDiff = 0;
    int worstXi = 0, worstYi = 0, worstZi = 0;
    size_t violations = 0, total = 0;
    for (int zi = 1; zi <= N + 1; ++zi) {
        for (int yi = 1; yi <= N; ++yi) {
            for (int xi = 1; xi <= N + 1; ++xi) {
                ++total;
                Real a = atCpp(xi, yi, zi), b = atFortran(xi, yi, zi);
                Real d = relDiff(a, b);
                if (d >= 1e-6) ++violations;
                if (d > maxRelDiff) { maxRelDiff = d; worstXi = xi; worstYi = yi; worstZi = zi; }
            }
        }
    }
    std::cout << "[VyFortranPermutationMatchesCpp] " << violations << "/" << total
              << " physical points differ between C++'s direct construction and Fortran's "
              << "permuted construction by more than 1e-6; worst relative diff = " << maxRelDiff
              << " at physical point (xi=" << worstXi << ",yi=" << worstYi << ",zi=" << worstZi << ")"
              << ", C++=" << atCpp(worstXi, worstYi, worstZi) << " vs Fortran=" << atFortran(worstXi, worstYi, worstZi) << "\n";
    EXPECT_LT(maxRelDiff, 1e-6)
        << violations << "/" << total << " physical points differ by more than 1e-6 between C++'s "
        << "direct GpuSolverSetup.cu-style construction and Fortran's actual init_eigen_decomp_d "
        << "permuted construction, for the IDENTICAL physical Vy problem (same meshes/RHS/shift/BCs). "
        << "If this fails, Fortran and C++ are provably solving different linear systems for what's "
        << "meant to be the same physical field -- which would finally explain why C++ blows up at "
        << "Hartmann=1000 while Fortran stays stable.";
}


TEST(ThomasAxisAssignment, PotentialFortranPermutationMatchesCppForSamePhysicalProblem) {
    // Potential is the one field flagged (in CfdSimulation.cu's own earlier
    // diagnostic comments) as diverging from Fortran at iteration 2 of the
    // real Hartmann=1000 run: -6118.11 (C++) vs 692.10 (Fortran) -- wrong
    // sign, ~9x magnitude. Unlike Vy (EigenDecompThomas, where X-role is a
    // real-space Thomas sweep and structurally different from the two
    // eigen-transformed roles), Potential uses EigenDecomp3d: thomas=false
    // in BOTH Fortran (AlexCudaCompatibility.f90, hardcoded) and C++
    // (example_config.json's potential.use_thomas_algorithm=false matches),
    // so all three roles -- X, Y, Z -- go through the identical
    // eigen-transform treatment with no special role.
    //
    // GpuSolverSetup.cu's direct (unpermuted) construction for potential --
    // XYZ<LaplOperatorT>(VariableDeltaLapl, FluxLapl, VariableDeltaLapl) --
    // puts the two VariableDeltaLapl axes on X-role and Z-role. Fortran's
    // actual init_eigen_decomp_d call for Potential (dim1=physical X
    // VARIABLE_DELTA_LAPL, dim2=physical Y FLUX_LAPL, dim3=physical Z
    // VARIABLE_DELTA_LAPL), forwarded through initEigenDecompSolver's
    // dim1->Y-role/dim2->Z-role/dim3->X-role mapping (the same forwarding
    // already verified for Vy), instead puts the two VariableDeltaLapl axes
    // on X-role and Y-role -- a DIFFERENT pair of roles than C++ uses.
    //
    // This test builds both constructions for the identical physical
    // problem (same meshes, RHS, shift, BCs -- Dirichlet/nonzero-shift here
    // instead of Potential's real all-Neumann/zero-shift singular setup, to
    // isolate the one question this test is actually about: under
    // EigenDecomp3d, does it matter WHICH pair of the three mutually
    // eigen-transformed roles carries the "matching" axis type? Singularity
    // handling is a separate concern already exercised correctly elsewhere
    // (pressure) and not what's being tested here) and compares them in
    // physical space, exactly as VyFortranPermutationMatchesCppForSamePhysicalProblem
    // did for Vy.
    Handles hands(3);
    using Real = double;
    const int N = 15;
    const Real stretchFactor = 10.0;
    AxisSpacingForTest<Real> xAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    AxisSpacingForTest<Real> yAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    AxisSpacingForTest<Real> zAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);
    const Real helmholtzShift = Real(1000.0);

    // C++ construction: mirrors GpuSolverSetup.cu's actual, direct potential
    // call. VariableDeltaLapl axes (size N, .hFull) go on X-role and
    // Z-role; FluxLapl (size N+1, .hHalf) goes on Y-role.
    GridDim dimCpp(/*rows=*/N + 1, /*cols=*/N, /*layers=*/N);
    XYZ<std::vector<Real>> deltasCpp(/*X-role*/xAxis.hFull, /*Y-role*/yAxis.hHalf, /*Z-role*/zAxis.hFull);
    XYZ<eigen::LaplOperatorT> kindCpp(eigen::VariableDeltaLapl, eigen::FluxLapl, eigen::VariableDeltaLapl);
    std::vector<Real> xCppHost(dimCpp.size());
    buildBoundaryConfigAndLaunch<Real>(dimCpp, deltasCpp, allDirichlet, allDirichlet, zeroR3, zeroR3, kindCpp, hands[0],
        [&](const auto& boundaryHost) {
            EigenDecomp3d<Real> ed(boundaryHost.forDevice(), hands, helmholtzShift);
            auto rhs = SimpleArray<Real>::createFilled(dimCpp.size(), 1.0, hands[0]);
            auto x = SimpleArray<Real>::createFilled(dimCpp.size(), 0, hands[0]);
            ed.solve(x, rhs, hands[0]);
            xCppHost = x.toHost(hands[0]);
        });

    // Fortran construction: X-role(cols)<-physical Z (VariableDeltaLapl),
    // Y-role(rows)<-physical X (VariableDeltaLapl), Z-role(layers)<-physical
    // Y (FluxLapl) -- the two VariableDeltaLapl axes land on X-role and
    // Y-role instead.
    GridDim dimFortran(/*rows=*/N, /*cols=*/N, /*layers=*/N + 1);
    XYZ<std::vector<Real>> deltasFortran(/*X-role*/zAxis.hFull, /*Y-role*/xAxis.hFull, /*Z-role*/yAxis.hHalf);
    XYZ<eigen::LaplOperatorT> kindFortran(eigen::VariableDeltaLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    std::vector<Real> xFortranHost(dimFortran.size());
    bool fortranOk = false; std::string fortranErr;
    try {
        buildBoundaryConfigAndLaunch<Real>(dimFortran, deltasFortran, allDirichlet, allDirichlet, zeroR3, zeroR3, kindFortran, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecomp3d<Real> ed(boundaryHost.forDevice(), hands, helmholtzShift);
                auto rhs = SimpleArray<Real>::createFilled(dimFortran.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimFortran.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);
                xFortranHost = x.toHost(hands[0]);
            });
        fortranOk = true;
    } catch (const std::exception& e) { fortranErr = e.what(); }
    ASSERT_TRUE(fortranOk) << "Fortran-permutation construction threw: " << fortranErr;

    for (Real v : xCppHost) ASSERT_TRUE(std::isfinite(v)) << "C++ construction produced a non-finite value.";
    for (Real v : xFortranHost) ASSERT_TRUE(std::isfinite(v)) << "Fortran-permutation construction produced a non-finite value.";

    auto atCpp = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(yi - 1) + (size_t)dimCpp.rows * ((size_t)(zi - 1) + (size_t)dimCpp.layers * (size_t)(xi - 1));
        return xCppHost[idx];
    };
    auto atFortran = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(xi - 1) + (size_t)dimFortran.rows * ((size_t)(yi - 1) + (size_t)dimFortran.layers * (size_t)(zi - 1));
        return xFortranHost[idx];
    };
    auto relDiff = [](Real a, Real b) {
        Real diff = std::abs(a - b);
        Real scale = std::max(Real(1e-300), std::max(std::abs(a), std::abs(b)));
        return diff / scale;
    };

    Real maxRelDiff = 0; int worstXi = 0, worstYi = 0, worstZi = 0; size_t violations = 0, total = 0;
    for (int zi = 1; zi <= N; ++zi)
        for (int yi = 1; yi <= N + 1; ++yi)
            for (int xi = 1; xi <= N; ++xi) {
                ++total;
                Real a = atCpp(xi, yi, zi), b = atFortran(xi, yi, zi);
                Real d = relDiff(a, b);
                if (d >= 1e-6) ++violations;
                if (d > maxRelDiff) { maxRelDiff = d; worstXi = xi; worstYi = yi; worstZi = zi; }
            }
    std::cout << "[PotentialFortranPermutationMatchesCpp] " << violations << "/" << total
              << " physical points differ between C++'s direct construction and Fortran's "
              << "permuted construction by more than 1e-6; worst relative diff = " << maxRelDiff
              << " at physical point (xi=" << worstXi << ",yi=" << worstYi << ",zi=" << worstZi << ")"
              << ", C++=" << atCpp(worstXi, worstYi, worstZi) << " vs Fortran=" << atFortran(worstXi, worstYi, worstZi) << "\n";
    EXPECT_LT(maxRelDiff, 1e-6)
        << violations << "/" << total << " physical points differ by more than 1e-6 between C++'s "
        << "direct GpuSolverSetup.cu-style construction and Fortran's actual init_eigen_decomp_d "
        << "permuted construction, for the IDENTICAL physical Potential problem (same meshes/RHS/"
        << "shift/BCs), under EigenDecomp3d. If this fails, GpuSolverSetup.cu's direct (unpermuted) "
        << "axis-to-role mapping for potential produces a genuinely different linear system than "
        << "Fortran's own permuted mapping -- a real C++-only bug, consistent with the already-observed "
        << "Potential(-6118.11) vs Fortran(692.10) mismatch at iteration 2 of the real Hartmann=1000 run.";
}

TEST(ThomasAxisAssignment, PotentialFortranPermutationMatchesCppWithAsymmetricBoundaryValues) {
    // Follow-up to PotentialFortranPermutationMatchesCppForSamePhysicalProblem
    // (passed: 0/3600 points differ, worst relative diff 1.08e-15). That test
    // used rhs.fill(1.0,...) with ZERO boundary values on both constructions --
    // a fully symmetric setup that is invariant under an axis-role permutation
    // by construction. Passing it cannot actually rule out a permutation-
    // sensitivity bug: every role saw the identical trivial input either way,
    // so even a real bug that depends on *which* physical axis occupies which
    // role would have been invisible.
    //
    // This breaks that symmetry the cheap way: identical per-ROLE Dirichlet
    // boundary values (same XYZ<Real> tuple, unchanged, in both constructions
    // below -- exactly how kindCpp/kindFortran are already both expressed in
    // role terms) instead of all-zero. RHS stays a uniform fill; the asymmetry
    // only needs to enter once for the test to become discriminating, and
    // boundary values are the simplest way to inject it without a custom
    // upload kernel.
    //
    // If the two constructions still agree at every physical point under this
    // genuinely asymmetric setup, the operator-equivalence conclusion is now
    // solid, not just true-for-trivial-input, and the real bug must be
    // upstream of GpuSolverSetup.cu's role assignment (i.e. in the actual
    // Vx/Vz data feeding the real curl RHS, not in how Potential's solver is
    // built). If it fails here where the symmetric version passed, that
    // pins the bug precisely: EigenDecomp3d's numerics are sensitive to which
    // physical axis occupies which role, and GpuSolverSetup.cu's direct
    // (unpermuted) role assignment for potential is a real, fixable bug.
    Handles hands(3);
    using Real = double;
    const int N = 15;
    const Real stretchFactor = 10.0;
    AxisSpacingForTest<Real> xAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    AxisSpacingForTest<Real> yAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    AxisSpacingForTest<Real> zAxis = computeAxisSpacingForTest<Real>(N, Real(1.0), stretchFactor);
    XYZ<bool> allDirichlet(false, false, false);
    // Per-ROLE boundary values (X-role, Y-role, Z-role) -- deliberately all
    // distinct and nonzero, so a role swap changes the answer. Same tuple,
    // unchanged, for both constructions below.
    XYZ<Real> boundaryStart(1.0, 2.0, 3.0);
    XYZ<Real> boundaryEnd(4.0, 5.0, 6.0);
    const Real helmholtzShift = Real(1000.0);

    // C++ construction: identical to PotentialFortranPermutationMatchesCppForSamePhysicalProblem,
    // only the boundary values changed.
    GridDim dimCpp(/*rows=*/N + 1, /*cols=*/N, /*layers=*/N);
    XYZ<std::vector<Real>> deltasCpp(xAxis.hFull, yAxis.hHalf, zAxis.hFull);
    XYZ<eigen::LaplOperatorT> kindCpp(eigen::VariableDeltaLapl, eigen::FluxLapl, eigen::VariableDeltaLapl);
    std::vector<Real> xCppHost(dimCpp.size());
    buildBoundaryConfigAndLaunch<Real>(dimCpp, deltasCpp, allDirichlet, allDirichlet, boundaryStart, boundaryEnd, kindCpp, hands[0],
        [&](const auto& boundaryHost) {
            EigenDecomp3d<Real> ed(boundaryHost.forDevice(), hands, helmholtzShift);
            auto rhs = SimpleArray<Real>::createFilled(dimCpp.size(), 1.0, hands[0]);
            auto x = SimpleArray<Real>::createFilled(dimCpp.size(), 0, hands[0]);
            ed.solve(x, rhs, hands[0]);
            xCppHost = x.toHost(hands[0]);
        });

    // Fortran construction: identical to PotentialFortranPermutationMatchesCppForSamePhysicalProblem,
    // only the boundary values changed.
    GridDim dimFortran(/*rows=*/N, /*cols=*/N, /*layers=*/N + 1);
    XYZ<std::vector<Real>> deltasFortran(zAxis.hFull, xAxis.hFull, yAxis.hHalf);
    XYZ<eigen::LaplOperatorT> kindFortran(eigen::VariableDeltaLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    std::vector<Real> xFortranHost(dimFortran.size());
    bool fortranOk = false; std::string fortranErr;
    try {
        buildBoundaryConfigAndLaunch<Real>(dimFortran, deltasFortran, allDirichlet, allDirichlet, boundaryStart, boundaryEnd, kindFortran, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecomp3d<Real> ed(boundaryHost.forDevice(), hands, helmholtzShift);
                auto rhs = SimpleArray<Real>::createFilled(dimFortran.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimFortran.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);
                xFortranHost = x.toHost(hands[0]);
            });
        fortranOk = true;
    } catch (const std::exception& e) { fortranErr = e.what(); }
    ASSERT_TRUE(fortranOk) << "Fortran-permutation construction threw: " << fortranErr;

    for (Real v : xCppHost) ASSERT_TRUE(std::isfinite(v)) << "C++ construction produced a non-finite value.";
    for (Real v : xFortranHost) ASSERT_TRUE(std::isfinite(v)) << "Fortran-permutation construction produced a non-finite value.";

    auto atCpp = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(yi - 1) + (size_t)dimCpp.rows * ((size_t)(zi - 1) + (size_t)dimCpp.layers * (size_t)(xi - 1));
        return xCppHost[idx];
    };
    auto atFortran = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(xi - 1) + (size_t)dimFortran.rows * ((size_t)(yi - 1) + (size_t)dimFortran.layers * (size_t)(zi - 1));
        return xFortranHost[idx];
    };
    auto relDiff = [](Real a, Real b) {
        Real diff = std::abs(a - b);
        Real scale = std::max(Real(1e-300), std::max(std::abs(a), std::abs(b)));
        return diff / scale;
    };

    Real maxRelDiff = 0; int worstXi = 0, worstYi = 0, worstZi = 0; size_t violations = 0, total = 0;
    for (int zi = 1; zi <= N; ++zi)
        for (int yi = 1; yi <= N + 1; ++yi)
            for (int xi = 1; xi <= N; ++xi) {
                ++total;
                Real a = atCpp(xi, yi, zi), b = atFortran(xi, yi, zi);
                Real d = relDiff(a, b);
                if (d >= 1e-6) ++violations;
                if (d > maxRelDiff) { maxRelDiff = d; worstXi = xi; worstYi = yi; worstZi = zi; }
            }
    std::cout << "[PotentialAsymmetricBoundary] " << violations << "/" << total
              << " physical points differ between C++'s direct construction and Fortran's "
              << "permuted construction by more than 1e-6 under ASYMMETRIC per-role boundary "
              << "values; worst relative diff = " << maxRelDiff
              << " at physical point (xi=" << worstXi << ",yi=" << worstYi << ",zi=" << worstZi << ")"
              << ", C++=" << atCpp(worstXi, worstYi, worstZi) << " vs Fortran=" << atFortran(worstXi, worstYi, worstZi) << "\n";
    EXPECT_LT(maxRelDiff, 1e-6)
        << violations << "/" << total << " physical points differ by more than 1e-6 between C++'s "
        << "direct GpuSolverSetup.cu-style construction and Fortran's actual init_eigen_decomp_d "
        << "permuted construction for Potential, under ASYMMETRIC per-role Dirichlet boundary "
        << "values (1,2,3 / 4,5,6) that break the symmetry the earlier uniform-RHS/zero-boundary "
        << "test could not probe. If this fails where the symmetric version passed, EigenDecomp3d's "
        << "numerics are genuinely sensitive to which physical axis occupies which role, and "
        << "GpuSolverSetup.cu's direct (unpermuted) role assignment for potential is a real bug.";
}

TEST(ThomasAxisAssignment, PotentialYZRoleSwapMatchesTranspose) {
    // The asymmetric-boundary-value test above (PotentialFortranPermutationMatchesCppWithAsymmetricBoundaryValues)
    // came back bit-identical to the plain symmetric version -- same worst
    // point, same value, same relative diff to the last digit. That's not a
    // robust pass: it means the boundary values never actually disturbed
    // anything. The reason is structural, not an API misunderstanding --
    // xAxis/yAxis/zAxis in both of those tests are built by calling
    // computeAxisSpacingForTest with IDENTICAL arguments three times, so
    // they're the same data. Permuting which one occupies which role is
    // undetectable no matter what RHS or boundary values sit on top, because
    // there's nothing to tell apart.
    //
    // This is a direct port of the already-proven VyRealMeshYZRoleSwapMatchesTranspose
    // methodology instead: three DELIBERATELY DISTINCT arrays (different
    // sizes, different random content, via the same generateAxisDeltas/rng
    // pattern already used and validated by the Vy role-swap tests), with
    // the actual swap that differs between Fortran and C++ for Potential.
    //
    // Potential's X-role is VariableDeltaLapl in BOTH Fortran's permuted
    // mapping and C++'s direct mapping (see HARTMANN1000_INVESTIGATION.md) --
    // only Y-role and Z-role differ: C++'s direct GpuSolverSetup.cu
    // construction puts FluxLapl on Y-role and the second VariableDeltaLapl
    // on Z-role; Fortran's permutation puts them the other way around. That's
    // exactly a Y<->Z content swap, structurally identical to what
    // VyRealMeshYZRoleSwapMatchesTranspose already proved harmless for
    // EigenDecompThomas. This checks whether EigenDecomp3d is equally
    // forgiving -- with no Thomas role to fall back on as a safety net.
    Handles hands(3);
    using Real = double;

    const int nx1 = 12, nyLen = 9, nzLen = 15;

    std::mt19937 rng(24601);
    std::vector<Real> A = generateAxisDeltas<Real>(nx1, eigen::VariableDeltaLapl, rng);  // X-role, fixed throughout
    std::vector<Real> B = generateAxisDeltas<Real>(nyLen, eigen::FluxLapl, rng);          // original: Y-role
    std::vector<Real> C = generateAxisDeltas<Real>(nzLen, eigen::VariableDeltaLapl, rng); // original: Z-role

    const Real helmholtzShift = Real(1000.0);
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    // original: X-role=A(VariableDeltaLapl), Y-role=B(FluxLapl), Z-role=C(VariableDeltaLapl)
    // -- matches C++'s direct GpuSolverSetup.cu kind pattern for potential exactly.
    GridDim dimOriginal(/*rows=*/nyLen, /*cols=*/nx1, /*layers=*/nzLen);
    // swapped: X-role=A unchanged, Y-role=C, Z-role=B -- matches Fortran's
    // permuted kind pattern for potential exactly.
    GridDim dimSwapped(/*rows=*/nzLen, /*cols=*/nx1, /*layers=*/nyLen);

    std::vector<Real> xOriginalHost(dimOriginal.size()), xSwappedHost(dimSwapped.size());
    bool originalOk = false, swappedOk = false;
    std::string originalErr, swappedErr;

    XYZ<std::vector<Real>> deltasOriginal(A, B, C);
    XYZ<eigen::LaplOperatorT> kindOriginal(eigen::VariableDeltaLapl, eigen::FluxLapl, eigen::VariableDeltaLapl);
    try {
        buildBoundaryConfigAndLaunch<Real>(dimOriginal, deltasOriginal, allDirichlet, allDirichlet, zeroR3, zeroR3, kindOriginal, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecomp3d<Real> ed(boundaryHost.forDevice(), hands, helmholtzShift);
                auto rhs = SimpleArray<Real>::createFilled(dimOriginal.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimOriginal.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);
                xOriginalHost = x.toHost(hands[0]);
            });
        originalOk = true;
    } catch (const std::exception& e) { originalErr = e.what(); }

    XYZ<std::vector<Real>> deltasSwapped(A, C, B);
    XYZ<eigen::LaplOperatorT> kindSwapped(eigen::VariableDeltaLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    try {
        buildBoundaryConfigAndLaunch<Real>(dimSwapped, deltasSwapped, allDirichlet, allDirichlet, zeroR3, zeroR3, kindSwapped, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecomp3d<Real> ed(boundaryHost.forDevice(), hands, helmholtzShift);
                auto rhs = SimpleArray<Real>::createFilled(dimSwapped.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimSwapped.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);
                xSwappedHost = x.toHost(hands[0]);
            });
        swappedOk = true;
    } catch (const std::exception& e) { swappedErr = e.what(); }

    std::cout << "[PotentialYZRoleSwap diag] ORIGINAL (X=A/Y=B/Z=C, kind=Var/Flux/Var) construction: "
              << (originalOk ? "OK" : ("THREW: " + originalErr)) << "\n";
    std::cout << "[PotentialYZRoleSwap diag] SWAPPED  (X=A/Y=C/Z=B, kind=Var/Var/Flux) construction: "
              << (swappedOk ? "OK" : ("THREW: " + swappedErr)) << "\n";

    ASSERT_TRUE(originalOk && swappedOk)
        << "At least one construction threw before any numeric comparison could run -- see the "
        << "[PotentialYZRoleSwap diag] lines above for exactly which one and why. "
        << "original: " << (originalOk ? "ok" : originalErr) << " | "
        << "swapped: " << (swappedOk ? "ok" : swappedErr);

    for (Real v : xOriginalHost) ASSERT_TRUE(std::isfinite(v)) << "original construction produced a non-finite value -- not a valid baseline.";
    for (Real v : xSwappedHost)  ASSERT_TRUE(std::isfinite(v)) << "swapped construction produced a non-finite value -- not a valid baseline.";

    auto atOriginal = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(yi - 1) + (size_t)dimOriginal.rows * ((size_t)(zi - 1) + (size_t)dimOriginal.layers * (size_t)(xi - 1));
        return xOriginalHost[idx];
    };
    // Swapped's 2nd argument is its Y-role index (native C/Z-index in
    // "original" terms), 3rd argument is its Z-role index (native B/Y-index).
    auto atSwapped = [&](int xi, int yRoleIdx, int zRoleIdx) -> Real {
        size_t idx = (size_t)(yRoleIdx - 1) + (size_t)dimSwapped.rows * ((size_t)(zRoleIdx - 1) + (size_t)dimSwapped.layers * (size_t)(xi - 1));
        return xSwappedHost[idx];
    };

    auto relDiff = [](Real a, Real b) {
        Real absA = std::abs(a), absB = std::abs(b);
        Real scale = absA > absB ? absA : absB;
        if (scale < Real(1e-300)) scale = Real(1e-300);
        return std::abs(a - b) / scale;
    };

    Real maxRelDiff = 0;
    int worstXi = 0, worstYi = 0, worstZi = 0;
    size_t violations = 0, total = 0;
    for (int zi = 1; zi <= nzLen; ++zi) {
        for (int yi = 1; yi <= nyLen; ++yi) {
            for (int xi = 1; xi <= nx1; ++xi) {
                ++total;
                Real original = atOriginal(xi, yi, zi);
                Real swapped = atSwapped(xi, /*Y-role=C/Z-native-index=*/ zi, /*Z-role=B/Y-native-index=*/ yi);
                Real d = relDiff(original, swapped);
                if (d >= 1e-6) ++violations;
                if (d > maxRelDiff) { maxRelDiff = d; worstXi = xi; worstYi = yi; worstZi = zi; }
            }
        }
    }
    std::cout << "[PotentialYZRoleSwapMatchesTranspose] " << violations << "/" << total
              << " points violate 1e-6 after swapping which array (FluxLapl B vs VariableDeltaLapl C) "
              << "occupies the Y-role vs the Z-role under EigenDecomp3d; worst relative diff = " << maxRelDiff
              << " at physical point (xi=" << worstXi << ",yi=" << worstYi << ",zi=" << worstZi << ")\n";
    EXPECT_LT(maxRelDiff, 1e-6)
        << violations << "/" << total << " points differ by more than 1e-6 between the Y=B/Z=C "
        << "construction and the Y=C/Z=B construction, read back at the corresponding physical point, "
        << "under EigenDecomp3d. If this fails where Vy's analogous EigenDecompThomas test passed, "
        << "EigenDecomp3d's Y-role and Z-role are NOT interchangeable -- which would mean Fortran's "
        << "init_eigen_decomp_d permutation for potential (which swaps exactly this pair) is not a "
        << "harmless relabeling: GpuSolverSetup.cu's direct role assignment for potential is a real, "
        << "fixable C++-only bug, consistent with the observed Potential(-6118) vs Fortran(692) "
        << "mismatch at iteration 2 of the real Hartmann=1000 run.";
}

// Neither existing EigenDecompThomas role-swap test actually covers Vx's or
// Vz's real scenario. VyRealMeshYZRoleSwapMatchesTranspose moves
// VariableDeltaLapl between the two eigen-transformed roles (Y<->Z, never
// touching the Thomas-swept X-role) and passed cleanly -- solid evidence,
// but only for that one pair. VyRealMeshXZRoleSwapMatchesTranspose, despite
// its name, does NOT move VariableDeltaLapl at all: it holds it fixed on
// Y-role in both constructions and only swaps which of two FluxLapl arrays
// sits on X vs Z. So the one thing neither test checks is whether it
// matters for VariableDeltaLapl itself to move onto or off of the
// Thomas-swept X-role -- which is exactly Vx's situation (Fortran's
// init_eigen_decomp_d forwarding puts Vx's VariableDeltaLapl axis on
// Y-role; GpuSolverSetup.cu's direct C++ construction puts it on X-role
// instead -- an X<->Y move) and, structurally, Vz's situation too
// (Fortran puts Vz's VariableDeltaLapl axis on X-role; direct C++ puts it
// on Z-role -- an X<->Z move). This test checks Vx's X<->Y move directly,
// holding Z-role's content fixed throughout exactly as
// VyRealMeshXZRoleSwapMatchesTranspose holds Y-role's content fixed. If it
// passes, combined with the already-proven Y~Z interchangeability (Vy's
// test above), transitivity (X~Y and Y~Z implies X~Z) covers Vz's X<->Z
// move too, with no third test needed. If it fails, this is a second real
// bug in the same family as Potential's confirmed EigenDecomp3d
// role-sensitivity, affecting EigenDecompThomas instead -- meaning this
// file's earlier "CLOSED" status for Thomas role assignment (based on
// analogy to Vy rather than a direct check) was wrong, and Vx and Vz both
// need the same kind of role-permutation fix already applied to Potential
// (see HARTMANN1000_INVESTIGATION.md).
TEST(ThomasAxisAssignment, VxRealMeshXYRoleSwapMatchesTranspose) {
    Handles hands(3);
    using Real = double;

    const int nxLen = 9, nyLen = 12, nzLen = 15;

    std::mt19937 rng(24601);
    std::vector<Real> A = generateAxisDeltas<Real>(nxLen, eigen::VariableDeltaLapl, rng);
    std::vector<Real> B = generateAxisDeltas<Real>(nyLen, eigen::FluxLapl, rng);
    std::vector<Real> C = generateAxisDeltas<Real>(nzLen, eigen::FluxLapl, rng);

    const Real shiftVelocity = Real(1.5) / (Real(1e-4) * (Real(1) / std::sqrt(Real(1.85185185e7))));
    XYZ<bool> allDirichlet(false, false, false);
    XYZ<Real> zeroR3(0.0, 0.0, 0.0);

    // original: X-role=A(len nxLen, VariableDeltaLapl), Y-role=B(len nyLen), Z-role=C(len nzLen)
    // -- matches GpuSolverSetup.cu's direct C++ construction for Vx exactly.
    GridDim dimOriginal(/*rows=*/nyLen, /*cols=*/nxLen, /*layers=*/nzLen);
    // swapped: X-role=B(len nyLen), Y-role=A unchanged, Z-role=C unchanged
    // -- matches Fortran's init_eigen_decomp_d-permuted construction for Vx exactly.
    GridDim dimSwapped(/*rows=*/nxLen, /*cols=*/nyLen, /*layers=*/nzLen);

    std::vector<Real> xOriginalHost(dimOriginal.size()), xSwappedHost(dimSwapped.size());

    bool originalOk = false, swappedOk = false;
    std::string originalErr, swappedErr;

    XYZ<std::vector<Real>> deltasOriginal(A, B, C);
    XYZ<eigen::LaplOperatorT> kindOriginal(eigen::VariableDeltaLapl, eigen::FluxLapl, eigen::FluxLapl);
    try {
        buildBoundaryConfigAndLaunch<Real>(dimOriginal, deltasOriginal, allDirichlet, allDirichlet, zeroR3, zeroR3, kindOriginal, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

                auto rhs = SimpleArray<Real>::createFilled(dimOriginal.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimOriginal.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);

                xOriginalHost = x.toHost(hands[0]);
            });
        originalOk = true;
    } catch (const std::exception& e) {
        originalErr = e.what();
    }

    XYZ<std::vector<Real>> deltasSwapped(B, A, C);
    XYZ<eigen::LaplOperatorT> kindSwapped(eigen::FluxLapl, eigen::VariableDeltaLapl, eigen::FluxLapl);
    try {
        buildBoundaryConfigAndLaunch<Real>(dimSwapped, deltasSwapped, allDirichlet, allDirichlet, zeroR3, zeroR3, kindSwapped, hands[0],
            [&](const auto& boundaryHost) {
                EigenDecompThomas ed(boundaryHost, hands, shiftVelocity);

                auto rhs = SimpleArray<Real>::createFilled(dimSwapped.size(), 1.0, hands[0]);
                auto x = SimpleArray<Real>::createFilled(dimSwapped.size(), 0, hands[0]);
                ed.solve(x, rhs, hands[0]);

                xSwappedHost = x.toHost(hands[0]);
            });
        swappedOk = true;
    } catch (const std::exception& e) {
        swappedErr = e.what();
    }

    std::cout << "[VxXYRoleSwap diag] ORIGINAL (X-role=A/Y-role=B) construction: "
              << (originalOk ? "OK" : ("THREW: " + originalErr)) << "\n";
    std::cout << "[VxXYRoleSwap diag] SWAPPED  (X-role=B/Y-role=A) construction: "
              << (swappedOk ? "OK" : ("THREW: " + swappedErr)) << "\n";

    ASSERT_TRUE(originalOk && swappedOk)
        << "At least one construction threw before any numeric comparison could run -- see the "
        << "[VxXYRoleSwap diag] lines above for exactly which one and why. "
        << "original: " << (originalOk ? "ok" : originalErr) << " | "
        << "swapped: " << (swappedOk ? "ok" : swappedErr);

    for (Real v : xOriginalHost) ASSERT_TRUE(std::isfinite(v)) << "original construction produced a non-finite value -- not a valid baseline.";
    for (Real v : xSwappedHost)  ASSERT_TRUE(std::isfinite(v)) << "swapped construction produced a non-finite value -- not a valid baseline.";

    auto atOriginal = [&](int xi, int yi, int zi) -> Real {
        size_t idx = (size_t)(yi - 1) + (size_t)dimOriginal.rows * ((size_t)(zi - 1) + (size_t)dimOriginal.layers * (size_t)(xi - 1));
        return xOriginalHost[idx];
    };
    // Swapped's 1st argument is its X-role index (native B/Y-index in
    // "original" terms), 2nd argument is its Y-role index (native A/X-index).
    auto atSwapped = [&](int xRoleIdx, int yRoleIdx, int zi) -> Real {
        size_t idx = (size_t)(yRoleIdx - 1) + (size_t)dimSwapped.rows * ((size_t)(zi - 1) + (size_t)dimSwapped.layers * (size_t)(xRoleIdx - 1));
        return xSwappedHost[idx];
    };

    auto relDiff = [](Real a, Real b) {
        Real absA = std::abs(a), absB = std::abs(b);
        Real scale = absA > absB ? absA : absB;
        if (scale < Real(1e-300)) scale = Real(1e-300);
        return std::abs(a - b) / scale;
    };

    Real maxRelDiff = 0;
    int worstXi = 0, worstYi = 0, worstZi = 0;
    size_t violations = 0, total = 0;
    for (int zi = 1; zi <= nzLen; ++zi) {
        for (int yi = 1; yi <= nyLen; ++yi) {
            for (int xi = 1; xi <= nxLen; ++xi) {
                ++total;
                Real original = atOriginal(xi, yi, zi);
                // original's (xi,yi) [native A-index, native B-index] maps to
                // swapped's (xRole=yi [native B-index], yRole=xi [native A-index]).
                Real swapped = atSwapped(/*xRole=*/ yi, /*yRole=*/ xi, zi);
                Real d = relDiff(original, swapped);
                if (d >= 1e-6) ++violations;
                if (d > maxRelDiff) { maxRelDiff = d; worstXi = xi; worstYi = yi; worstZi = zi; }
            }
        }
    }
    std::cout << "[VxRealMeshXYRoleSwapMatchesTranspose] " << violations << "/" << total
              << " points violate 1e-6 after swapping which array (VariableDeltaLapl A vs FluxLapl B) "
              << "occupies the Thomas-swept X-role vs the eigen-transformed Y-role; worst relative "
              << "diff = " << maxRelDiff << " at physical point (xi=" << worstXi << ",yi=" << worstYi
              << ",zi=" << worstZi << ")\n";
    EXPECT_LT(maxRelDiff, 1e-6)
        << violations << "/" << total << " points differ by more than 1e-6 between the X=A/Y=B "
        << "construction and the X=B/Y=A construction, read back at the corresponding physical point, "
        << "under EigenDecompThomas. If this fails where Vy's analogous Y<->Z test passed, "
        << "EigenDecompThomas's X-role (Thomas-swept) and Y-role (eigen-transformed) are NOT "
        << "interchangeable when the VariableDeltaLapl axis moves between them -- which would mean "
        << "Fortran's init_eigen_decomp_d permutation (which does exactly this for Vx, and by "
        << "transitivity the structurally identical X<->Z move for Vz) is not a harmless relabeling "
        << "there either: GpuSolverSetup.cu's direct role assignment for Vx (and Vz) would be a real, "
        << "fixable C++-only bug of the same family already fixed for Potential.";
}
