/**
 * @file SimpleArrayTest.cpp
 * @brief Tests for SimpleArray (src/deviceArrays/headers/SimpleArray.h): the create methods that take host values.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/handle.h"

/**
 * @brief create(std::vector, Handle&) makes an array with the length and the values of the host vector.
 */
TEST(SimpleArrayCreate, FromVectorCopiesLengthAndValues) {
    Handle hand;
    const std::vector<double> values = {8.0, 6.0, 7.0, 5.0};
    auto array = SimpleArray<double>::create(values, hand);
    EXPECT_EQ(array.size(), values.size());
    EXPECT_EQ(array.toHost(hand), values);
}

/**
 * @brief A temporary vector can be passed.
 */
TEST(SimpleArrayCreate, FromTemporaryVector) {
    Handle hand;
    auto array = SimpleArray<int32_t>::create(std::vector<int32_t>{2, 4, 6}, hand);
    EXPECT_EQ(array.toHost(hand), (std::vector<int32_t>{2, 4, 6}));
}

/**
 * @brief createFilled with zero makes every element zero.
 */
TEST(SimpleArrayCreateFilled, ZeroFillsEveryElement) {
    Handle hand;
    auto array = SimpleArray<double>::createFilled(5, 0.0, hand);
    EXPECT_EQ(array.toHost(hand), std::vector<double>(5, 0.0));
}

/**
 * @brief createFilled with a nonzero value makes every element that value.
 */
TEST(SimpleArrayCreateFilled, NonZeroValueFillsEveryElement) {
    Handle hand;
    auto array = SimpleArray<double>::createFilled(37, 1.25, hand);
    EXPECT_EQ(array.toHost(hand), std::vector<double>(37, 1.25));
}

/**
 * @brief createFilled makes an array of the requested size.
 */
TEST(SimpleArrayCreateFilled, SizeIsTheRequestedSize) {
    Handle hand;
    EXPECT_EQ(SimpleArray<int32_t>::createFilled(12, 4, hand).size(), 12u);
}
