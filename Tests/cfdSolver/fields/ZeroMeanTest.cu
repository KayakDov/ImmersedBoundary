/**
 * @file ZeroMeanTest.cu
 * @brief GoogleTest verification of subtractMean (src/cfdSolver/fields/ZeroMean.h): that the mean of the numbers goes to zero, that the differences between the numbers stay, that
 * a part of a longer array leaves the rest as it was, that it works in single precision, and that the stream has nothing left to do when the call returns, which arrays on several
 * streams that are as long as the pressure of a fine grid need.
 *
 * The tests need a GPU.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <type_traits>
#include <vector>

#include "deviceArrays/headers/Handles.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/SimpleArray.h"
#include "fields/ZeroMean.h"

namespace {

/// @return `count` numbers that differ from one another, around 3.
template<typename Real>
std::vector<Real> numbersAroundThree(size_t count) {
    std::vector<Real> numbers(count);
    for (size_t at = 0; at < count; ++at) numbers[at] = static_cast<Real>(3.0 + std::sin(0.7 * static_cast<double>(at)));
    return numbers;
}

/// @return The numbers of `array`, once they have been copied to the host.
template<typename Real>
std::vector<Real> hostCopyOf(const Vec<Real>& array, Handle& hand) {
    std::vector<Real> numbers(array.size());
    array.get(numbers.data(), hand);
    hand.synch();
    return numbers;
}

/// @return The mean of `numbers`.
template<typename Real>
double meanOf(const std::vector<Real>& numbers) {
    return std::accumulate(numbers.begin(), numbers.end(), 0.0) / static_cast<double>(numbers.size());
}

/// @return `numbers` after `subtractMean` has been called on all of them, on the GPU.
template<typename Real>
std::vector<Real> withTheMeanSubtracted(const std::vector<Real>& numbers, Handle& hand) {
    Vec<Real> array = Vec<Real>::create(numbers, hand);
    subtractMean<Real>(array, hand);
    return hostCopyOf(array, hand);
}

/// Expects the mean of `after` to be zero and each difference between its numbers to be the difference that `before` has, to `tolerance`.
template<typename Real>
void expectOnlyTheMeanGone(const std::vector<Real>& after, const std::vector<Real>& before, double tolerance) {
    ASSERT_EQ(after.size(), before.size());
    EXPECT_NEAR(meanOf(after), 0.0, tolerance);
    for (size_t at = 0; at < after.size(); ++at) EXPECT_NEAR(after[at] - after[0], before[at] - before[0], tolerance) << "number " << at;
}

}

/// The mean of the numbers is zero afterwards, and each difference between two of them is as it was.
TEST(ZeroMeanTest, TheMeanGoesAndTheDifferencesStay) {
    Handle hand;
    const std::vector<double> before = numbersAroundThree<double>(1000);
    expectOnlyTheMeanGone(withTheMeanSubtracted(before, hand), before, 1e-12);
}

/// In single precision the mean is zero to the precision of the numbers, and the differences stay.
TEST(ZeroMeanTest, TheMeanGoesAndTheDifferencesStayInSinglePrecision) {
    Handle hand;
    const std::vector<float> before = numbersAroundThree<float>(2000);
    expectOnlyTheMeanGone(withTheMeanSubtracted(before, hand), before, 1e-5);
}

/// @return `numbers` from number `first` on, `count` of them.
std::vector<double> partOf(const std::vector<double>& numbers, size_t first, size_t count) {
    const auto begin = numbers.begin() + static_cast<std::ptrdiff_t>(first);
    return std::vector<double>(begin, begin + static_cast<std::ptrdiff_t>(count));
}

/// A part of a longer array loses its own mean, and the numbers around it are as they were.
TEST(ZeroMeanTest, OnlyThePartThatIsGivenChanges) {
    Handle hand;
    const std::vector<double> before = numbersAroundThree<double>(30);
    Vec<double> array = Vec<double>::create(before, hand);
    subtractMean<double>(array.subVec(10, 12), hand);
    const std::vector<double> after = hostCopyOf(array, hand);
    EXPECT_EQ(partOf(after, 0, 10), partOf(before, 0, 10));
    EXPECT_EQ(partOf(after, 22, 8), partOf(before, 22, 8));
    expectOnlyTheMeanGone(partOf(after, 10, 12), partOf(before, 10, 12), 1e-12);
}

/// A second call finds nothing more to take out.
TEST(ZeroMeanTest, ASecondCallChangesNothing) {
    Handle hand;
    const std::vector<double> once = withTheMeanSubtracted(numbersAroundThree<double>(500), hand);
    const std::vector<double> twice = withTheMeanSubtracted(once, hand);
    for (size_t at = 0; at < once.size(); ++at) EXPECT_NEAR(twice[at], once[at], 1e-12) << "number " << at;
}

namespace {

constexpr size_t kPressureOfAFineGrid = 3442951;  ///< The numbers of the pressure of a grid of 150 intervals on each side, 151 cubed.
constexpr size_t kLongArray = 1000000;            ///< The length of the arrays that several streams take the mean out of.
constexpr size_t kStreams = 3;                    ///< The number of the streams, as many as a measurement of three exponents has.

/// @return How far the mean of numbers that are taken out of the GPU may be from zero in numbers of type `Real`, for arrays as long as the longest of these tests.
template<typename Real>
double meanToleranceForLongArrays() { return std::is_same_v<Real, float> ? 1e-4 : 1e-10; }

/// @return The most that a number of `after` is from what it is in `before` with the mean of `before` taken out.
template<typename Real>
double largestChangeBesidesTheMean(const std::vector<Real>& after, const std::vector<Real>& before) {
    const double mean = meanOf(before);
    double largest = 0.0;
    for (size_t at = 0; at < after.size(); ++at) largest = std::max(largest, std::abs(static_cast<double>(after[at]) - (static_cast<double>(before[at]) - mean)));
    return largest;
}

/// Expects the stream of `hand` to have nothing left to do once the mean of `count` numbers has been taken out on it, which nothing waited for but the call.
template<typename Real>
void expectTheStreamIdleAfterTakingTheMeanOutOf(size_t count) {
    Handle hand;
    Vec<Real> array = Vec<Real>::createFilled(count, static_cast<Real>(2), hand);
    subtractMean<Real>(array, hand);
    EXPECT_EQ(cudaStreamQuery(hand), cudaSuccess);
}

/// @return One array of `count` random numbers for each handle, in the columns of a matrix that the first handle made, once the first handle has finished making it.
template<typename Real>
Mat<Real> randomArraysOn(Handles& hands, size_t count) {
    Mat<Real> arrays = Mat<Real>::create(count, hands.size(), hands[0]);
    hands[0].synch();
    for (size_t at = 0; at < hands.size(); ++at) arrays.col(at).fillRandom(&hands[at], at);
    return arrays;
}

/// @return The columns of `arrays`, each on the host, once the handles are done.
template<typename Real>
std::vector<std::vector<Real>> columnsOnTheHost(const Mat<Real>& arrays, Handles& hands) {
    hands.synch();
    std::vector<std::vector<Real>> columns;
    for (size_t at = 0; at < arrays._cols; ++at) columns.push_back(hostCopyOf(arrays.col(at), hands[0]));
    return columns;
}

/// Expects every column of `after` to have a mean of zero and to differ from the same column of `before` by that mean alone.
template<typename Real>
void expectEveryColumnToHaveLostOnlyItsMean(const std::vector<std::vector<Real>>& after, const std::vector<std::vector<Real>>& before) {
    ASSERT_EQ(after.size(), before.size());
    for (size_t at = 0; at < after.size(); ++at) {
        EXPECT_NEAR(meanOf(after[at]), 0.0, meanToleranceForLongArrays<Real>()) << "array " << at;
        EXPECT_LT(largestChangeBesidesTheMean(after[at], before[at]), meanToleranceForLongArrays<Real>()) << "array " << at;
    }
}

/// Expects the means of arrays on several streams, taken out one stream after another with no waiting between them, to be gone and nothing else of them to have changed.
template<typename Real>
void expectSeveralStreamsToTakeTheirMeansOut(size_t count) {
    Handles hands(kStreams);
    Mat<Real> arrays = randomArraysOn<Real>(hands, count);
    const std::vector<std::vector<Real>> before = columnsOnTheHost(arrays, hands);
    for (size_t at = 0; at < hands.size(); ++at) subtractMean<Real>(arrays.col(at), hands[at]);
    expectEveryColumnToHaveLostOnlyItsMean(columnsOnTheHost(arrays, hands), before);
}

}

/// The stream has nothing left to do when the call returns, so the arrays that the call made for itself are freed after the GPU has finished with them: the library frees without waiting.
TEST(ZeroMeanTest, TheStreamHasNothingLeftToDoWhenTheCallReturns) {
    expectTheStreamIdleAfterTakingTheMeanOutOf<double>(kPressureOfAFineGrid);
}

/// The same in single precision.
TEST(ZeroMeanTest, TheStreamHasNothingLeftToDoWhenTheCallReturnsInSinglePrecision) {
    expectTheStreamIdleAfterTakingTheMeanOutOf<float>(kPressureOfAFineGrid);
}

/// Arrays on several streams that take their means out one after another, with no waiting between the calls, lose their means and nothing else.
TEST(ZeroMeanTest, ArraysOnSeveralStreamsLoseTheirMeansAndNothingElse) {
    expectSeveralStreamsToTakeTheirMeansOut<double>(kLongArray);
}

/// The same in single precision.
TEST(ZeroMeanTest, ArraysOnSeveralStreamsLoseTheirMeansAndNothingElseInSinglePrecision) {
    expectSeveralStreamsToTakeTheirMeansOut<float>(kLongArray);
}
