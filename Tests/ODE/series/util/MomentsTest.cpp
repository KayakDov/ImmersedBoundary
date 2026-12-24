/**
 * @file MomentsTest.cpp
 * @brief GoogleTest verification of the mean and the standard deviation of a signal, of a stretch of it, and of every few rows of it. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "ODE/series/util/Moments.h"

using namespace series;

namespace {

/// The eight numbers whose mean is 5 and whose standard deviation, dividing by their number, is 2.
const std::vector<double> kEight = {2, 4, 4, 4, 5, 5, 7, 9};

/// @return `kEight` with `before` copies of 1000 in front of it and `after` behind it.
std::vector<double> padded(size_t before, size_t after) {
    std::vector<double> x(before + kEight.size() + after, 1000.0);
    std::copy(kEight.begin(), kEight.end(), x.begin() + before);
    return x;
}

/// @return `kEight` with `between` copies of 1000 after each number.
std::vector<double> spread(size_t between) {
    std::vector<double> x(kEight.size() * (between + 1), 1000.0);
    for (size_t i = 0; i < kEight.size(); ++i) x[i * (between + 1)] = kEight[i];
    return x;
}

}  // namespace

/// The mean and the standard deviation of a whole signal divide by the number of samples.
TEST(MomentsTest, ASignalHasItsMeanAndItsDeviation) {
    const Moments moments = momentsOf(kEight);
    EXPECT_DOUBLE_EQ(moments.mean, 5.0);
    EXPECT_DOUBLE_EQ(moments.deviation, 2.0);
}

/// A stretch of a signal has the moments of the numbers in it and no others, wherever it starts.
TEST(MomentsTest, AStretchStartsWhereItIsToldTo) {
    for (size_t before : {0u, 1u, 5u}) {
        const Moments moments = momentsOfRange(padded(before, 3), before, kEight.size());
        EXPECT_DOUBLE_EQ(moments.mean, 5.0) << "starting at " << before;
        EXPECT_DOUBLE_EQ(moments.deviation, 2.0) << "starting at " << before;
    }
}

/// Every few rows of a signal have the moments of the rows that are taken, and not of those between them.
TEST(MomentsTest, StridedRowsSkipTheRowsBetween) {
    for (size_t between : {0u, 1u, 3u}) {
        const Moments moments = momentsOfStrided(spread(between), 0, between + 1, kEight.size());
        EXPECT_DOUBLE_EQ(moments.mean, 5.0) << between << " rows between";
        EXPECT_DOUBLE_EQ(moments.deviation, 2.0) << between << " rows between";
    }
}

/// Strided rows that start after the first, in a stretch that starts after the first, are those that were asked for.
TEST(MomentsTest, AStrideAndAStartCanBeGivenTogether) {
    const std::vector<double> x = {1000, 1000, 2, 1000, 4, 1000, 4, 1000, 4, 1000, 5, 1000, 5, 1000, 7, 1000, 9};
    const Moments moments = momentsOfStrided(x, 2, 2, kEight.size());
    EXPECT_DOUBLE_EQ(moments.mean, 5.0);
    EXPECT_DOUBLE_EQ(moments.deviation, 2.0);
}

/// A signal that does not change has no deviation.
TEST(MomentsTest, ASteadySignalHasNoDeviation) {
    const Moments moments = momentsOf(std::vector<double>(10, 3.5));
    EXPECT_DOUBLE_EQ(moments.mean, 3.5);
    EXPECT_DOUBLE_EQ(moments.deviation, 0.0);
}
