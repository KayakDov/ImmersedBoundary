/**
 * @file ZeroMeanTest.cu
 * @brief GoogleTest verification of subtractMean (src/cfdSolver/fields/ZeroMean.h): that the mean of the numbers goes to zero, that the differences between the numbers stay, that
 * a part of a longer array leaves the rest as it was, and that it works in single precision.
 *
 * The tests need a GPU.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <vector>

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
