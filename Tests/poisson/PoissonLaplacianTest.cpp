/**
 * @file PoissonLaplacianTest.cpp
 * @brief The Laplacian battery: for every kind of segment and every combination of boundary conditions, the banded Laplacian built by
 * poisson::laplacian is solved with the eigendecomposition solvers and with the immersed equation, and the answers are checked.
 *
 * Covers src/poisson/Laplacian1d.cu, src/poisson/Poisson.cu and src/poisson/Eigen.cu. The same battery also exercises
 * src/solvers/EigenDecomp/EigenDecomp3d.cu, EigenDecompThomas.cu and src/immersedBoundary/ImmersedEquation.cu.
 *
 * The shared checks are in common/EigenSolverChecks.h. Suite: LaplacianMath.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "common/AxisDeltas.h"
#include "common/EigenSolverChecks.h"
#include "immersedBoundary/ImmersedEquation.h"
#include "poisson/Laplacian1d.cuh"
#include "poisson/Poisson.cuh"
#include "solvers/EigenDecomp/EigenDecomp3d.cuh"

template <typename Real, typename Int, typename BoundaryConfigT>
SparseCSR<Real, Int> basics(const BoundaryConfigT& boundary, size_t n, std::vector<Real>& x0Host, SquareMat<Real>& lhsOperator, std::vector<Int>& rowOffsetsB, std::vector<Real>& valuesB, std::vector<Int>& colIndsB, Handle& hand) {

    std::mt19937 rng(42); // Deterministic seed for reproducible testing
    std::uniform_real_distribution<Real> dist(-5.0, 5.0);
    for (size_t i = 0; i < n; ++i) x0Host[i] = dist(rng);

    auto B = SparseCSR<Real, Int>::create(n, valuesB, rowOffsetsB, colIndsB, hand);

    poisson::laplacian<Real>(boundary, hand).getDense(lhsOperator, hand);
    auto denseB = Mat<Real>::create(rowOffsetsB.size() - 1, n, hand);
    B.getDense(denseB, hand);
    denseB.mult(denseB, &lhsOperator, &hand, &GPUScalar<Real>::get(2, hand), &GPUScalar<Real>::get(1, hand), true, false);

    return B;
}

template <typename Real, typename Int, typename segX, typename segY, typename segZ>
void verifyImmersedEqWithBoundary(const BoundaryConfig<Real, segX, segY, segZ>& boundary, Handle& hand, Real tolerance, const std::string& locMsg, Mat<Real> bufferNXNPlus5) {
    std::stringstream errorMsg;
    errorMsg << locMsg << '\n';
    const size_t n = boundary.dim().size();

    // 1. Setup sparse boundary matrix B
    std::vector<Real> x0Host(n);
    auto lhsOperator = bufferNXNPlus5.sqSubMat(0, 3, n);

    std::vector<Int> rowOffsetsB = {0, 2, 4};
    std::vector<Int> colIndsB = {0, 1, 0, 1};
    std::vector<Real> valuesB = {1.0, -1.0, -1.0, 1.0};
    //const BoundaryConfig<Real>& boundary, size_t n, std::vector<Real>& x0Host, Mat<Real>& lhsOperator, std::vector<Real>& rowOffsetsB, std::vector<Real>& valuesB, std::vector<Real>& colIndsB, Handle& hand
    auto B = basics<Real, Int>(boundary, n, x0Host, lhsOperator, rowOffsetsB, valuesB, colIndsB, hand);
    size_t numB = B.offsets.size() - 1;

    std::vector<Real> fHost(numB);
    for (size_t i = 0; i < numB; ++i) fHost[i] = static_cast<Real>((i + 1) * (i + 1));

    auto x0 = bufferNXNPlus5.col(0);
    x0.set(x0Host.data(), hand);
    auto f = SimpleArray<Real>::create(fHost, hand);

    // 3. Construct explicit manufactured system: p0 = L x0 + 2 B^T B x0 - 2 B^T f - bc
    auto p0 = bufferNXNPlus5.col(1);
    poisson::laplacian<Real>(boundary, hand).bandedMult(x0, p0, &hand, GPUScalar<Real>::get(1, hand), GPUScalar<Real>::get(0, hand), false);

    auto rhs = bufferNXNPlus5.col(2);

    auto tempB = SimpleArray<Real>::create(numB, hand);
    auto sparseWorkSpace = SimpleArray<Real>::create(B.multWorkspaceSize(tempB, p0, GPUScalar<Real>::get(2, hand), GPUScalar<Real>::get(1, hand), true, hand), hand);

    lhsOperator.mult(x0, p0, &hand, &GPUScalar<Real>::get(1, hand), &GPUScalar<Real>::get(0, hand), false);

    B.mult(f, p0, GPUScalar<Real>::get(-2, hand), GPUScalar<Real>::get(1, hand), true, sparseWorkSpace, hand);           // p0 -= 2 B^T f

    B.mult(f, rhs, GPUScalar<Real>::get(2, hand), GPUScalar<Real>::get(0, hand), true, sparseWorkSpace, hand);           // p0 -= 2 B^T f

    SimpleArray<Real> bc = poisson::boundaryCorrection<Real>(boundary, hand);
    p0.add(bc, &GPUScalar<Real>::get(-1, hand), &hand); // p0 -= bc

    rhs.add(bc, &GPUScalar<Real>::get(1, hand), &hand);
    rhs.add(p0, &GPUScalar<Real>::get(1, hand), &hand);


    errorMsg << "x0 = " << GpuOut<Real>(x0, hand) << "\nf = " << GpuOut<Real>(f, hand) << "\np0 = " << GpuOut<Real>(p0, hand) << '\n';


    // 5. Solve using immersed equation
    std::vector<Real> p0Host = p0.toHost(hand), resultX(n, 0);

    ImmersedEq<Real, Int> imEq(boundary, numB, B.values.size(), p0Host.data(), fHost.data(), 1, 1e-13, 1000);
    imEq.solve(resultX.data(), B.values.size(), rowOffsetsB.data(), colIndsB.data(), valuesB.data());
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    // 6. Validate recovered solution (ASSERT_NEAR will trigger immediate test exit on failure)

    auto resultDevice = bufferNXNPlus5.col(4 + n);
    resultDevice.set(resultX.data(), hand);

    SimpleArray<Real>& lhsMultX = p0;
    lhsOperator.mult(resultDevice, lhsMultX, &hand, &GPUScalar<Real>::get(1, hand), &GPUScalar<Real>::get(0, hand), false);

    std::vector<Real> lhsHost = lhsMultX.toHost(hand), rhsHost = rhs.toHost(hand);

    for (size_t i = 0; i < n; ++i)
        ASSERT_NEAR( lhsHost[i], rhsHost[i], tolerance) << locMsg << " - Residual mismatch at index " << i << "\nlhs = " << lhsHost[i] << " rhs = " << rhsHost[i] << '\n' << errorMsg.str();
}

template <typename Real>
void boundaryBattery(
    XYZ<bool> startIsN, XYZ<bool> endIsN, XYZ<Real> startVal, XYZ<Real> endVal,
    GridDim dim, const XYZ<std::vector<Real>>& deltas, XYZ<eigen::LaplOperatorT> isStag,
    Handles& hands, double tolerance, Mat<Real> bufferNXNPlus5) {

    std::stringstream ss;
    ss << "startIsNeuman = " << startIsN
       << " endIsNeumann = " << endIsN
       << " isStagered = " << isStag
       << " startVal = " << startVal
       << " endVal = " << endVal
       << " dim = " << dim
       << "var spacing = (" << (deltas.x.size() > 1) << ", " << (deltas.y.size() > 1) << ", " << (deltas.z.size() > 1) << ")";

    std::string locMsg = ss.str();

    // Use the factory to deduce segment types at runtime and execute the tests
    buildBoundaryConfigAndLaunch<Real>(dim, deltas, startIsN, endIsN, startVal, endVal, isStag, hands[0], [&](const auto& boundaryHost) {

        // Deduce uniformity at compile time
        using Config = std::decay_t<decltype(boundaryHost)>;
        // boundaryHost.{x,y,z} are AxisSegmentHost<...>, not segments, so
        // comparing against UniformSegment directly was always false and the
        // orthonormality check never ran.  Compare the host's SegmentType.
        constexpr bool isXUniform = std::is_same_v<typename std::decay_t<decltype(boundaryHost.x)>::SegmentType, UniformSegment<Real>>;
        constexpr bool isYUniform = std::is_same_v<typename std::decay_t<decltype(boundaryHost.y)>::SegmentType, UniformSegment<Real>>;
        constexpr bool isZUniform = std::is_same_v<typename std::decay_t<decltype(boundaryHost.z)>::SegmentType, UniformSegment<Real>>;

        // Unconditionally instantiate the operators
        Laplacian1d<Real> laplacian1d(boundaryHost.forDevice(), hands[0]);
        Eigen<Real> laplacianEigen = Eigen<Real>::make(boundaryHost.forDevice(), hands);

        // 1. Check X
        checkEigens(
            laplacian1d.dense(0, hands[0]),
            laplacianEigen.vecs.x,
            laplacianEigen.vals.x,
            hands[0],
            locMsg,
            isXUniform // Test orthonormality only if true
        );

        // 2. Check Y
        checkEigens(
            laplacian1d.dense(1, hands[1]),
            laplacianEigen.vecs.y,
            laplacianEigen.vals.y,
            hands[1],
            locMsg,
            isYUniform
        );

        // 3. Check Z (if 3D)
        if (dim.numDims() == 3) {
            checkEigens(
                laplacian1d.dense(2, hands[2]),
                laplacianEigen.vecs.z,
                laplacianEigen.vals.z,
                hands[2],
                locMsg,
                isZUniform
            );
        }

        // 4. Always run shared verification tests
        verifyEigenSolverIdentity(dim, boundaryHost, hands, tolerance, locMsg);
        verifyImmersedEqWithBoundary<Real, int32_t>(boundaryHost.forDevice(), hands[0], tolerance, locMsg, bufferNXNPlus5);
    });
}

template <typename Real>
XYZ<std::vector<Real>> generateDeltas(const GridDim& dim, eigen::LaplOperatorT kind, size_t seedBase) {
    std::mt19937 rng(seedBase); // Deterministic seed
    return XYZ<std::vector<Real>>(
        generateAxisDeltas<Real>(dim.cols, kind, rng),
        generateAxisDeltas<Real>(dim.rows, kind, rng),
        dim.layers > 1 ? generateAxisDeltas<Real>(dim.layers, kind, rng) : std::vector<Real>{1.0}
    );
}

template<typename Real>
void laplacianBattery(int kindLo, int kindHi, bool fullValueMatrix) {
    Handles hands(3);

    size_t maxDim = 20;
    size_t startRowsCols = 2;
    size_t dimStepSize = 6;

    size_t n = maxDim * maxDim * maxDim;
    auto buffer = Mat<Real>::create(n, n + 5, hands[0]);

    size_t count = 0;

    // Non-zero boundary values only exercise the RHS correction; one mixed
    // combination catches sign errors without the 2^6 value matrix. Without
    // the full matrix the only non-zero value is the one on the z end, which
    // is why z1Val always runs over both 0 and 1 below.
    const size_t valMax = fullValueMatrix ? 2 : 1;

     for (size_t x0IsN = 0; x0IsN < 2; ++x0IsN)
         for (size_t x1IsN = 0; x1IsN < 2; ++x1IsN)
             for (size_t y0IsN = 0; y0IsN < 2; ++y0IsN)
                 for (size_t y1IsN = 0; y1IsN < 2; ++y1IsN)
                     for (size_t z0IsN = 0; z0IsN < 2; ++z0IsN)
                         for (size_t z1IsN = 0; z1IsN < 2; ++z1IsN)
                             for (int isStag = kindLo; isStag <= kindHi; ++isStag)
                                 for (size_t x0Val = 0; x0Val < valMax; ++x0Val)
                                     for (size_t x1Val = 0; x1Val < valMax; ++x1Val)
                                         for (size_t y0Val = 0; y0Val < valMax; ++y0Val)
                                             for (size_t y1Val = 0; y1Val < valMax; ++y1Val)
                                                 for (size_t z0Val = 0; z0Val < valMax; ++z0Val)
                                                     for (size_t z1Val = 0; z1Val < 2; ++z1Val)
                                                         for (size_t rows = startRowsCols; rows < maxDim; rows+= dimStepSize)
                                                             for (size_t cols = startRowsCols; cols < maxDim; cols += dimStepSize)
                                                                 for (size_t layers = 1; layers < maxDim; layers += dimStepSize) {
                                                                     GridDim dim(rows, cols, layers);
                                                                     XYZ<bool> startIsN(x0IsN, y0IsN, z0IsN);
                                                                     XYZ<bool> endIsN(x1IsN, y1IsN, z1IsN);
                                                                     XYZ<Real> startVal(static_cast<Real>(x0Val), static_cast<Real>(y0Val), static_cast<Real>(z0Val));
                                                                     XYZ<Real> endVal(static_cast<Real>(x1Val), static_cast<Real>(y1Val), static_cast<Real>(z1Val));
                                                                     auto laplOp = static_cast<eigen::LaplOperatorT>(isStag);
                                                                     // Degenerate z-axis (2D case) must stay uniform: a
                                                                     // variable/flux kind with a single delta has no nodes.
                                                                     auto laplOpZ = dim.layers > 1 ? laplOp : eigen::UniformDeltaNodeCenteredLapl;
                                                                     XYZ<eigen::LaplOperatorT> isStagered(laplOp, laplOp, laplOpZ);

                                                                     // Deltas must match the segment kind (uniform kinds ignore
                                                                     // all but d[0]; FluxLapl requires a wall-to-wall cell tiling).
                                                                     size_t seedBase = dim.rows * dim.cols * dim.layers + startIsN.x + isStag;

                                                                     XYZ<std::vector<Real>> deltas = generateDeltas<Real>(dim, laplOp, seedBase);

                                                                     double tolerance = 1e-11 * std::sqrt(static_cast<double>(dim.size()));


                                                                     ++count;
                                                                     // if (count % 500 == 0)
                                                                     //     std::cout << "  [battery] config " << count
                                                                     //               << "  kind=" << isStag
                                                                     //               << " dim=(" << rows << "," << cols << "," << layers << ")"
                                                                     //               << " N=(" << x0IsN << x1IsN << y0IsN << y1IsN << z0IsN << z1IsN << ")"
                                                                     //               << std::endl;

                                                                     boundaryBattery<Real>(
                                                                         startIsN,
                                                                         endIsN,
                                                                         startVal,
                                                                         endVal,
                                                                         dim,
                                                                         deltas,
                                                                         isStagered,
                                                                         hands, tolerance,
                                                                         buffer.subMat(0, 0, dim.size(), dim.size() + 5)
                                                                     );
                                                                 }
    std::cout << "  [battery] completed " << count << " configurations" << std::endl;
}

// Fast, targeted: only the new FluxLapl kind, every BC combination and dim,
// homogeneous + one nonzero value pattern.  Fails within seconds if the flux
// operator or its eigendecomposition is wrong.
TEST(LaplacianMath, fluxLaplacian) {
    laplacianBattery<double>(eigen::FluxLapl, eigen::FluxLapl, false);
}

// All four kinds with the reduced value matrix -- the routine regression run.
TEST(LaplacianMath, laplacian) {
    laplacianBattery<double>(eigen::UniformDeltaNodeCenteredLapl, eigen::FluxLapl, false);
}
