/**
 * @file AttractorDimTest.cu
 * @brief Tests for AttractorDim (src/ODE/AttractorDim.h): the Kaplan-Yorke dimension from known spectra, and of the Lorenz attractor.
 * Suites: AttractorDimension, and ODELyapunov for the run on the Lorenz system.
 */

#include "ODE/AttractorDim.h"
#include "ODE/Lorenz.cuh"
#include "ODE/LyapunovExponent.h"
#include "deviceArrays/headers/Handles.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/Vec.h"
#include "math/Real3d.h"

#include <gtest/gtest.h>
#include <cmath>
#include <vector>

/**
 * @brief Checks the Kaplan-Yorke formula against spectra with known
 *        answers. No GPU work.
 *
 * The Lorenz spectrum (0.9056, 0, -14.5723) gives 2 + 0.9056 / 14.5723,
 * about 2.0621. A spectrum with no non-negative exponent has dimension
 * zero, one whose running sum never goes negative saturates at its own
 * length, and the input need not arrive sorted.
 */
TEST(AttractorDimension, KaplanYorkeFromKnownSpectra) {
    EXPECT_NEAR(AttractorDim<double>::kaplanYorke({0.9056, 0.0, -14.5723}), 2.0621, 1e-3);
    EXPECT_NEAR(AttractorDim<double>::kaplanYorke({-14.5723, 0.0, 0.9056}), 2.0621, 1e-3);
    EXPECT_DOUBLE_EQ(AttractorDim<double>::kaplanYorke({-0.5, -1.0}), 0.0);
    EXPECT_DOUBLE_EQ(AttractorDim<double>::kaplanYorke({0.5, 0.25}), 2.0);
}

/**
 * @brief Computes the Kaplan-Yorke dimension of the Lorenz attractor
 *        through AttractorDim, on three handles.
 *
 * The known value is about 2.06. The tolerance of 0.05 is generous: it
 * is the exponents' error divided by |lambda_3|, near 14.6, so the
 * 0.08 that the individual exponents are held to costs about 0.005
 * here.
 */
TEST(ODELyapunov, ComputesLorenzAttractorDimension) {
    constexpr double stepSize = 0.005;
    constexpr size_t N = 3;
    constexpr size_t numExponents = 3;

    Handles hands(numExponents);
    Lorenz<double> equation(stepSize, hands[0]);

    auto lyapunovBuffer = Mat<double>::create(N, LyapunovExponent<double>::bufferColumns(equation, numExponents), hands[0]);
    auto lyapunovSingletons = Vec<double>::create(LyapunovExponent<double>::numSingletons(numExponents), hands[0]);
    LyapunovExponent<double> lyapunov(equation, lyapunovBuffer, lyapunovSingletons, hands);
    AttractorDim<double> attractorDim(lyapunov);

    auto initialPoint = Vec<double>::create(std::vector<double>{1.0, 1.0, 1.0}, hands[0]);

    constexpr size_t numIntervals = 2500;
    constexpr size_t stepsPerInterval = 20;
    constexpr double epsilon = 1e-8;

    const double dimension = attractorDim.compute(initialPoint, numIntervals, stepsPerInterval, epsilon, stepSize, 0, euclideanNorm<double>());

    EXPECT_NEAR(dimension, 2.0621, 0.05);
}
