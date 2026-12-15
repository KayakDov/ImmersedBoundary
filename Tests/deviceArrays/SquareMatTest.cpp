/**
 * @file SquareMatTest.cpp
 * @brief Tests for SquareMat (src/deviceArrays/headers/SquareMat.h): the create method that takes host values.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "deviceArrays/headers/SquareMat.h"
#include "deviceArrays/headers/handle.h"

/**
 * @brief create(std::vector, Handle&) takes the side from the square root of the length and the values column by column.
 */
TEST(SquareMatCreate, FromVectorIsColumnMajor) {
    Handle hand;
    const std::vector<double> values = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto mat = SquareMat<double>::create(values, hand);
    ASSERT_EQ(mat._rows, 3u);
    ASSERT_EQ(mat._cols, 3u);
    EXPECT_EQ(mat.toHost(hand), values);
}

/**
 * @brief One value makes a one by one matrix.
 */
TEST(SquareMatCreate, FromOneValueIsOneByOne) {
    Handle hand;
    auto mat = SquareMat<double>::create(std::vector<double>{5.0}, hand);
    EXPECT_EQ(mat._rows, 1u);
    EXPECT_EQ(mat.toHost(hand)[0], 5.0);
}

/**
 * @brief A large perfect square makes the matrix whose side is its square root.
 */
TEST(SquareMatCreate, FromTenThousandValuesIsHundredByHundred) {
    Handle hand;
    auto mat = SquareMat<double>::create(std::vector<double>(10000, 2.0), hand);
    EXPECT_EQ(mat._rows, 100u);
    EXPECT_EQ(mat._cols, 100u);
}

/**
 * @brief A count that is not a perfect square does not make a square matrix.
 */
TEST(SquareMatCreate, FromVectorThrowsWhenTheCountIsNotASquare) {
    Handle hand;
    const std::vector<double> sixValues(6, 1.0);
    EXPECT_THROW(SquareMat<double>::create(sixValues, hand), std::invalid_argument);
}

/**
 * @brief A count one short of a perfect square is rejected too, so rounding the square root cannot let it through.
 */
TEST(SquareMatCreate, FromVectorThrowsWhenTheCountIsOneBelowASquare) {
    Handle hand;
    const std::vector<double> eightValues(8, 1.0);
    EXPECT_THROW(SquareMat<double>::create(eightValues, hand), std::invalid_argument);
}
