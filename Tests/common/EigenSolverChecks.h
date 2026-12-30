/**
 * @file EigenSolverChecks.h
 * @brief Checks that an eigendecomposition and the solvers built on it are right, shared by the Poisson and the EigenDecomp tests.
 *
 *  - checkEigens confirms L V = V Lambda for a banded Laplacian and its eigenvectors.
 *  - verifyEigenSolverIdentity solves L x = L x0 with EigenDecomp3d and EigenDecompThomas and compares with x0.
 */
#ifndef CUDABANDED_TESTS_EIGENSOLVERCHECKS_H
#define CUDABANDED_TESTS_EIGENSOLVERCHECKS_H

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <string>

#include "poisson/Poisson.cuh"
#include "solvers/EigenDecomp/EigenDecomp2d.h"
#include "solvers/EigenDecomp/EigenDecomp3d.cuh"
#include "solvers/EigenDecomp/EigenDecompThomas.cuh"

/**
 * Examines eigen vectors and values, confiriming all vectors have norm 1, they are all orthonormal to one another,
 * and that L V = V Lambda.
 * @tparam T
 * @param L The 1d laplacian.
 * @param V The eigenvectors for the 1d laplacian.  Each column is a vector.
 * @param lambda The eigen values.
 * @param hand The context.
 * @param errorMsg Anthing that should be appended to an error message.
 * @param tol The tolerance.
 */
/**
 * Examines eigen vectors and values, confirming L V = V Lambda for all systems.
 * For uniform spacing, additionally confirms orthonormality (V^T V = I).
 */
template<typename T>
static void checkEigens(const SquareMat<T>& L, const SquareMat<T>& V, const Vec<T>& lambda, Handle& hand, const std::string& errorMsg, bool uniformDelta, T tol = 1e-8) {

    // std::cout << "checkEigens L = \n" << GpuOut<T>(L, hand) << std::endl << "V = \n" << GpuOut<T>(V, hand) << std::endl << "lambda = " << GpuOut<T>(lambda, hand) << std::endl;

    // ---------------------------------------------------------
    // UNIVERSAL CHECK: L * V = V * Lambda
    // ---------------------------------------------------------
    auto LV = SquareMat<T>::create(V._rows, hand);
    L.mult(V, &LV, &hand, &GPUScalar<T>::get(1, hand), &GPUScalar<T>::get(0, hand), false, false);

    auto VLambda = SquareMat<T>::create(V._rows, hand);
    auto Lambda = SquareMat<T>::create(V._cols, hand);
    Lambda.fill(0, hand);
    Lambda.diag(0).set(lambda, hand);
    V.mult(Lambda, &VLambda, &hand, false, false);

    // Calculate Residual: LV - VLambda
    auto diff = SquareMat<T>::create(V._rows, hand);
    diff.set(LV, hand);
    diff.add(VLambda, diff, GPUScalar<T>::get(1, hand), GPUScalar<T>::get(-1, hand), false, false, hand);

    std::vector<T> diffHost = diff.toHost(hand);

    for (size_t i = 0; i < diffHost.size(); ++i) {
        ASSERT_NEAR(diffHost[i], 0, tol)
            << errorMsg << "\nUniversal Eigenpair Check Failed (L * V != V * Lambda) at flat index " << i
            << " (row " << i % V._cols << ", col " << i / V._cols << ")"
            << " residual = " << diffHost[i];
    }

    // ---------------------------------------------------------
    // UNIFORM-ONLY CHECK: Orthonormality (V^T * V = I)
    // ---------------------------------------------------------
    if (uniformDelta) {
        auto VTV = SquareMat<T>::create(V._cols, hand);
        // V^T * V
        V.mult(V, &VTV, &hand, &GPUScalar<T>::get(1, hand), &GPUScalar<T>::get(0, hand), true, false);

        auto I = SquareMat<T>::create(V._cols, hand).setToIdentity(hand);

        auto orthoDiff = SquareMat<T>::create(V._cols, hand);
        orthoDiff.set(VTV, hand);
        orthoDiff.add(I, orthoDiff, GPUScalar<T>::get(1, hand), GPUScalar<T>::get(-1, hand), false, false, hand);

        std::vector<T> orthoHost = orthoDiff.toHost(hand);

        for (size_t i = 0; i < orthoHost.size(); ++i) {
            ASSERT_NEAR(orthoHost[i], 0, tol)
                << errorMsg << "\nUniform Basis is not orthonormal (V^T * V != I) at flat index " << i
                << " (row " << i % V._cols << ", col " << i / V._cols << ")"
                << " residual = " << orthoHost[i];
        }
    }
}

/**
 * Verifies the numerical identity of the EigenDecomposition solver.
 * Performs a round-trip operation: rhs = L * x_orig, then x_final = L^-1 * rhs.
 *
 * @tparam Real Floating point type (float or double).
 * @param dim The dimensions of the grid.
 * @param boundary Configuration for boundary conditions.
 * @param hands Handles for stream management; at least 3.
 * @param tolerance Maximum allowable difference for numerical validation.
 * @param msg Description of the configuration, appended to failure messages.
 */
template<typename Real, typename segX, typename segY, typename segZ>
void verifyEigenSolverIdentity(const GridDim& dim, const BoundaryConfigHost<Real, segX, segY, segZ>& boundary, Handles& hands, Real tolerance, std::string& msg) {

    auto laplacian = poisson::laplacian<Real>(boundary.forDevice(), hands[0]);

    // std::cout << "verifyEigenSolverIdentity banded laplacian = \n" << GpuOut<Real>(laplacian, hands[0]) << std::endl;
    // std::cout << "verifyEigenSolverIdentity dense laplacian = \n" << GpuOut<Real>(laplacian.getDense(hands[0]), hands[0]) << std::endl;

    auto x = SimpleArray<Real>::create(dim.size(), hands[0]);

    std::vector<Real> xCpuOrig(dim.size());

    std::mt19937 rng(0);
    std::uniform_real_distribution<Real> dist(-1, 1);

    for (size_t i = 0; i < dim.size(); ++i) xCpuOrig[i] = dist(rng);
    x.set(xCpuOrig.data(), hands[0]);

    auto rhs = SimpleArray<Real>::create(dim.size(), hands[0]);
    laplacian.bandedMult(x, rhs, &hands[0], GPUScalar<Real>::get(1, hands[0]), GPUScalar<Real>::get(0, hands[0]), false);

    // std::cout << "init x = " << GpuOut<Real>(x, hands[0]) << std::endl;
    // std::cout << "rhs = " << GpuOut<Real>(rhs, hands[0]) << std::endl;

    x.fill(0, hands[0]);

    if (dim.numDims() == 2) {
        EigenDecomp2d<Real> ed(boundary.forDevice(), hands);
        ed.solve(x, rhs, hands[0]);
    } else {
        EigenDecomp3d<Real> ed(boundary.forDevice(), hands);
        ed.solve(x, rhs, hands[0]);
    }
    // std::cout << "verifyEigenSolverIdentity x_solution = \n" << GpuOut<Real>(x, hands[0]) << std::endl;
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    laplacian.bandedMult(x, rhs, &hands[0], GPUScalar<Real>::get(1, hands[0]), GPUScalar<Real>::get(-1, hands[0]), false);

    auto normDevice = x.get(0);
    Real normHost[1];
    rhs.norm(normDevice, hands[0]);
    normDevice.get(normHost, hands[0]);

    // std::cout << "verifyEigenSolverIdentity norm = \n" << normHost[0] << std::endl;

    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    ASSERT_NEAR(normHost[0], 0, tolerance) << " || L_i x - rhs|| > " << tolerance << std::endl << msg;

    if (dim.numDims()== 3) {
        EigenDecompThomas ed(boundary, hands);

        x.set(xCpuOrig.data(), hands[0]);
        laplacian.bandedMult(x, rhs, &hands[0], GPUScalar<Real>::get(1, hands[0]), GPUScalar<Real>::get(0, hands[0]), false);
        x.fill(0, hands[0]);

        ed.solve(x, rhs, hands[0]);
        // std::cout << "verifyEigenSolverIdentity x_Thomas = \n" << GpuOut<Real>(x, hands[0]) << std::endl;

        laplacian.bandedMult(x, rhs, &hands[0], GPUScalar<Real>::get(1, hands[0]), GPUScalar<Real>::get(-1, hands[0]), false);
        auto normDevice = x.get(0);
        Real normHost[1];
        rhs.norm(normDevice, hands[0]);
        normDevice.get(normHost, hands[0]);

        // std::cout << "verifyEigenSolverIdentity norm Thomas = \n" << normHost[0] << std::endl;
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        ASSERT_NEAR(normHost[0], 0, tolerance) << " Thomas || L_i x - rhs|| > " << tolerance;
    }
}

#endif // CUDABANDED_TESTS_EIGENSOLVERCHECKS_H
