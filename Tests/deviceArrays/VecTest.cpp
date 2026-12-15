/**
 * @file VecTest.cpp
 * @brief Tests for Vec (src/deviceArrays/headers/Vec.h): the create methods that take host values.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/handle.h"

/**
 * @brief create(std::vector, Handle&) makes a vector with the length and the values of the host vector.
 */
TEST(VecCreate, FromVectorCopiesLengthAndValues) {
    Handle hand;
    const std::vector<double> values = {3.0, -1.0, 4.5, 0.0, 2.0};
    auto vec = Vec<double>::create(values, hand);
    EXPECT_EQ(vec.size(), values.size());
    EXPECT_EQ(vec.toHost(hand), values);
}

/**
 * @brief The device vector does not depend on the host vector after create returns: changing the source later changes nothing.
 */
TEST(VecCreate, FromVectorIsIndependentOfTheSourceAfterwards) {
    Handle hand;
    std::vector<double> source = {1.0, 2.0, 3.0};
    auto vec = Vec<double>::create(source, hand);
    std::fill(source.begin(), source.end(), -1.0);
    EXPECT_EQ(vec.toHost(hand), (std::vector<double>{1.0, 2.0, 3.0}));
}

/**
 * @brief A temporary vector can be passed.
 */
TEST(VecCreate, FromTemporaryVector) {
    Handle hand;
    auto vec = Vec<int32_t>::create(std::vector<int32_t>{5, 6, 7}, hand);
    EXPECT_EQ(vec.toHost(hand), (std::vector<int32_t>{5, 6, 7}));
}

/**
 * @brief A std::vector with the single element 3 makes a vector of length one holding 3.
 *
 * A bare {3} would select create(size_t length, Handle&) and make a vector of length three, which is why the tests and
 * the callers name the vector type.
 */
TEST(VecCreate, OneElementVectorHoldsThatElement) {
    Handle hand;
    auto vec = Vec<double>::create(std::vector<double>{3.0}, hand);
    EXPECT_EQ(vec.size(), 1u);
    EXPECT_EQ(vec.toHost(hand)[0], 3.0);
}

/**
 * @brief createFilled with zero makes every element zero.
 */
TEST(VecCreateFilled, ZeroFillsEveryElement) {
    Handle hand;
    auto vec = Vec<double>::createFilled(6, 0.0, hand);
    EXPECT_EQ(vec.toHost(hand), std::vector<double>(6, 0.0));
}

/**
 * @brief createFilled with a nonzero value makes every element that value, including the last one of an odd length.
 */
TEST(VecCreateFilled, NonZeroValueFillsEveryElement) {
    Handle hand;
    auto vec = Vec<double>::createFilled(1001, 2.5, hand);
    EXPECT_EQ(vec.toHost(hand), std::vector<double>(1001, 2.5));
}

/**
 * @brief createFilled works for an integer element type.
 */
TEST(VecCreateFilled, IntegerValueFillsEveryElement) {
    Handle hand;
    auto vec = Vec<int32_t>::createFilled(9, -3, hand);
    EXPECT_EQ(vec.toHost(hand), std::vector<int32_t>(9, -3));
}

/**
 * @brief createFilled makes a vector of the requested length.
 */
TEST(VecCreateFilled, LengthIsTheRequestedLength) {
    Handle hand;
    EXPECT_EQ(Vec<float>::createFilled(17, 1.0f, hand).size(), 17u);
}
