/**
 * @file ArrayComparisonTest.cpp
 * @brief Tests of how the tests compare numbers and arrays of numbers: agree(), cellsThatDiffer() and largestRelativeDifference().
 */

#include <gtest/gtest.h>

#include <vector>

#include "common/ArrayComparison.h"

using test_arrays::agree;
using test_arrays::cellsThatDiffer;
using test_arrays::largestRelativeDifference;

/// Two numbers agree when they differ by less than the tolerance times the larger of their magnitudes, and two zeros agree.
TEST(ArrayComparisonTest, TwoNumbersAgreeToTheLargerMagnitude) {
    EXPECT_TRUE(agree(1.0, 1.0 + 1e-13, 1e-12));
    EXPECT_FALSE(agree(1.0, 1.1, 1e-12));
    EXPECT_TRUE(agree(0.0, 0.0, 1e-12));
}

/// A cell that is nearly zero is judged against the largest number of the arrays, so rounding is not held to a standard that it cannot meet.
TEST(ArrayComparisonTest, ASmallCellIsJudgedAgainstTheLargestNumber) {
    EXPECT_EQ(cellsThatDiffer({1.0, 1e-20}, {1.0, 3e-20}, 1e-12), 0u);
    EXPECT_EQ(cellsThatDiffer({1.0, 1e-20}, {1.0 + 1e-6, 1e-20}, 1e-12), 1u);
}

/// The smallest tolerance at which no cell differs is the largest difference as a fraction of the largest number of either array.
TEST(ArrayComparisonTest, TheLargestRelativeDifferenceIsTheSmallestToleranceThatFindsNoDifferingCell) {
    const std::vector<double> a{1.0, 2.0, -4.0, 0.0}, b{1.0, 2.0 + 4e-9, -4.0, 0.0};
    const double largest = largestRelativeDifference(a, b);
    EXPECT_NEAR(largest, 1e-9, 1e-15);
    EXPECT_EQ(cellsThatDiffer(a, b, largest), 0u);
    EXPECT_EQ(cellsThatDiffer(a, b, 0.5 * largest), 1u);
}

/// Arrays of zeros do not differ, and no division by their largest number, which is zero, is made.
TEST(ArrayComparisonTest, ArraysOfZerosDoNotDiffer) {
    EXPECT_EQ(largestRelativeDifference({0.0, 0.0}, {0.0, 0.0}), 0.0);
}
