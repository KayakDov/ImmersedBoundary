/**
 * @file NormTest.cu
 * @brief Tests for the norms of src/ODE/Norm.h: the Euclidean norm, the absolute value of one entry, and the Euclidean norm of a window of rows. Suite: ODENorm.
 */

#include "ODE/Norm.h"
#include "deviceArrays/headers/Singleton.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/handle.h"

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>

namespace {

/// @return The length of `values`, which are put on the GPU, as euclideanLengthOnTheHost reads it.
template<typename Real>
Real lengthOnTheHost(const std::vector<Real>& values) {
    Handle handle;
    const Vec<Real> vec = Vec<Real>::create(values, handle);
    Singleton<Real> scratch = Singleton<Real>::create(handle);
    return euclideanLengthOnTheHost(vec, scratch, handle);
}

/// @return What `norm` measures of `values`, which are put on the GPU.
template<typename Real>
Real measured(const Norm<Real>& norm, const std::vector<Real>& values) {
    Handle handle;
    const Vec<Real> vec = Vec<Real>::create(values, handle);
    Singleton<Real> result = Singleton<Real>::create(handle);
    norm.measure(vec, result, handle);
    return result.get(handle);
}

}

TEST(ODENorm, TheEuclideanNormIsTheLengthOfTheWholeVector) {
    EXPECT_NEAR(measured<double>(euclideanNorm<double>(), {3.0, 4.0, 12.0}), 13.0, 1e-12);
}

TEST(ODENorm, OneEntryIsMeasuredByItsAbsoluteValue) {
    const std::vector<double> values = {-3.0, 4.0, -12.0};
    EXPECT_DOUBLE_EQ(measured<double>(Norm1d<double>(0), values), 3.0);
    EXPECT_DOUBLE_EQ(measured<double>(Norm1d<double>(1), values), 4.0);
    EXPECT_DOUBLE_EQ(measured<double>(Norm1d<double>(2), values), 12.0);
}

TEST(ODENorm, OneEntryInSinglePrecisionIsMeasuredToo) {
    EXPECT_FLOAT_EQ(measured<float>(Norm1d<float>(1), {1.0f, -2.5f, 3.0f}), 2.5f);
}

TEST(ODENorm, AWindowOfRowsIsMeasuredByItsEuclideanLength) {
    EXPECT_NEAR(measured<double>(NormRows<double>(1, 2), {100.0, 3.0, 4.0, 100.0}), 5.0, 1e-12);
}

TEST(ODENorm, AWindowOfOneRowIsMeasuredLikeThatRowAlone) {
    const std::vector<double> values = {100.0, -7.0, 100.0};
    EXPECT_NEAR(measured<double>(NormRows<double>(1, 1), values), measured<double>(Norm1d<double>(1), values), 1e-12);
}

TEST(ODENorm, TheLengthOnTheHostIsTheEuclideanLengthInEitherPrecision) {
    EXPECT_NEAR(lengthOnTheHost<double>({3.0, 4.0, 12.0}), 13.0, 1e-12);
    EXPECT_NEAR(lengthOnTheHost<float>({3.0f, 4.0f, 12.0f}), 13.0f, 1e-5f);
}

TEST(ODENorm, TheLengthOnTheHostIsNotFiniteWhenAnEntryIsNaNOrInfinite) {
    const double nan = std::numeric_limits<double>::quiet_NaN(), infinity = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(std::isfinite(lengthOnTheHost<double>({1.0, nan, 2.0})));
    EXPECT_FALSE(std::isfinite(lengthOnTheHost<double>({1.0, infinity, 2.0})));
    EXPECT_FALSE(std::isfinite(lengthOnTheHost<float>({1.0f, static_cast<float>(nan), 2.0f})));
    EXPECT_FALSE(std::isfinite(lengthOnTheHost<float>({1.0f, static_cast<float>(infinity), 2.0f})));
}

TEST(ODENorm, TheLengthOnTheHostOfEntriesThatAreFiniteIsFiniteEvenWhenTheirSquaresWouldNotBe) {
    EXPECT_TRUE(std::isfinite(lengthOnTheHost<float>({1e30f, 1e30f}))) << "the norm of the library scales, so the squares do not overflow";
}
