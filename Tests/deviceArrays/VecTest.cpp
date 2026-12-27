/**
 * @file VecTest.cpp
 * @brief Tests for Vec (src/deviceArrays/headers/Vec.h): the create methods that take host values, and fillRandom.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "common/ArrayComparison.h"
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

namespace {

/**
 * @brief The numbers that fillRandom puts in a new vector of `length` when it is given `seed`.
 */
template<typename T>
std::vector<T> randomNumbers(size_t length, uint64_t seed) {
    Handle hand;
    auto vec = Vec<T>::create(length, hand);
    vec.fillRandom(&hand, seed);
    return vec.toHost(hand);
}

/**
 * @return Whether every number is above 0 and at most 1, the range of the uniform numbers that fillRandom draws.
 */
template<typename T>
bool allAboveZeroAtMostOne(const std::vector<T>& numbers) {
    return std::all_of(numbers.begin(), numbers.end(), [](T x) { return x > T(0) && x <= T(1); });
}

/**
 * @return The mean of `numbers`.
 */
template<typename T>
double meanOf(const std::vector<T>& numbers) {
    return std::accumulate(numbers.begin(), numbers.end(), 0.0) / numbers.size();
}

}  // namespace

/**
 * @brief Every double that fillRandom draws is above 0 and at most 1.
 */
TEST(VecFillRandom, DoublesLieAboveZeroAndAtMostOne) {
    EXPECT_TRUE(allAboveZeroAtMostOne(randomNumbers<double>(100000, 7)));
}

/**
 * @brief Every float that fillRandom draws is above 0 and at most 1.
 */
TEST(VecFillRandom, FloatsLieAboveZeroAndAtMostOne) {
    EXPECT_TRUE(allAboveZeroAtMostOne(randomNumbers<float>(100000, 7)));
}

/**
 * @brief The doubles are uniform: their mean is within 0.01 of a half, which is ten standard errors for this many numbers.
 */
TEST(VecFillRandom, DoublesHaveAMeanOfAboutAHalf) {
    EXPECT_NEAR(meanOf(randomNumbers<double>(100000, 7)), 0.5, 0.01);
}

/**
 * @brief The floats are uniform: their mean is within 0.01 of a half.
 */
TEST(VecFillRandom, FloatsHaveAMeanOfAboutAHalf) {
    EXPECT_NEAR(meanOf(randomNumbers<float>(100000, 7)), 0.5, 0.01);
}

/**
 * @brief The same seed gives the same numbers.
 */
TEST(VecFillRandom, TheSameSeedGivesTheSameNumbers) {
    EXPECT_EQ(test_arrays::cellsThatDiffer(randomNumbers<double>(5000, 11), randomNumbers<double>(5000, 11), 0.0), 0u);
}

/**
 * @brief Another seed gives other numbers: of 5000, more than 4950 differ from those of the first seed.
 */
TEST(VecFillRandom, AnotherSeedGivesOtherNumbers) {
    EXPECT_GT(test_arrays::cellsThatDiffer(randomNumbers<double>(5000, 11), randomNumbers<double>(5000, 12), 0.0), 4950u);
}

/**
 * @brief Each number has a generator of its own, started from the seed with the number's position as its sequence, so a longer vector starts with the numbers of a
 * shorter one.
 */
TEST(VecFillRandom, ALongerVectorStartsWithTheNumbersOfAShorterOne) {
    const auto shorter = randomNumbers<double>(3000, 5), longer = randomNumbers<double>(9001, 5);
    EXPECT_EQ(test_arrays::cellsThatDiffer(shorter, std::vector<double>(longer.begin(), longer.begin() + shorter.size()), 0.0), 0u);
}
