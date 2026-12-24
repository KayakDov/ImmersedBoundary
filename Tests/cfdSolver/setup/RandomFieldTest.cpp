/**
 * @file RandomFieldTest.cpp
 * @brief GoogleTest verification, without a GPU, of the values that random_field draws for a random start: that the same seed and stream give the same values and any other
 * gives other ones, that uniform values lie in their range and spread evenly and gaussian values have the mean and standard deviation asked for, that single precision rounds
 * the double precision values, and that the first values of a stream are the ones that the engine of the standard gives, which are the same on every computer.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <vector>

#include "config/RandomStart.h"
#include "setup/RandomField.h"

namespace {

constexpr int kSeed = 12345;
constexpr size_t kMany = 200000;

/// @return The values that the start gives in double precision, from the seed of the tests and the stream.
std::vector<double> drawn(const RandomStart& start, int stream, size_t count) { return random_field::draw<double>(start, kSeed, stream, count); }

/// @return The mean of the values.
double meanOf(const std::vector<double>& values) { return std::accumulate(values.begin(), values.end(), 0.0) / (double)values.size(); }

/// @return The mean of the squares of the distances of the values from `center`.
double varianceAround(const std::vector<double>& values, double center) {
    double sum = 0.0;
    for (const double value : values) sum += (value - center) * (value - center);
    return sum / (double)values.size();
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------
// The same values, and other ones
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomFieldTest, TheSameSeedAndStreamGiveTheSameValues) {
    const RandomStart start = RandomStart::gaussian(1.0, 2.0);
    EXPECT_EQ(drawn(start, 2, 1000), drawn(start, 2, 1000));
}

TEST(RandomFieldTest, AnotherSeedOrAnotherStreamGivesOtherValuesAtEveryPlace) {
    const RandomStart start = RandomStart::uniform(0.0, 1.0);
    const std::vector<double> base = drawn(start, 0, 100);
    const std::vector<double> otherSeed = random_field::draw<double>(start, kSeed + 1, 0, 100);
    const std::vector<double> otherStream = drawn(start, 1, 100);
    for (size_t i = 0; i < base.size(); ++i) {
        EXPECT_NE(otherSeed[i], base[i]) << i;
        EXPECT_NE(otherStream[i], base[i]) << i;
    }
}

TEST(RandomFieldTest, ALongerDrawBeginsWithTheValuesOfAShorterOne) {
    const RandomStart start = RandomStart::gaussian(0.0, 1.0);
    const std::vector<double> shorter = drawn(start, 3, 50);
    const std::vector<double> longer = drawn(start, 3, 500);
    EXPECT_TRUE(std::equal(shorter.begin(), shorter.end(), longer.begin()));
}

TEST(RandomFieldTest, ADrawOfNoValuesIsEmpty) {
    EXPECT_TRUE(drawn(RandomStart::uniform(0.0, 1.0), 0, 0).empty());
}

TEST(RandomFieldTest, TheStreamsOfASeedShareNoValue) {
    const RandomStart start = RandomStart::uniform(0.0, 1.0);
    std::set<double> seen;
    for (int stream = 0; stream < 5; ++stream)
        for (const double value : drawn(start, stream, 1000)) EXPECT_TRUE(seen.insert(value).second) << "stream " << stream;
}

// ------------------------------------------------------------------------------------------------------------------
// The first values of a stream, which the standard fixes
// ------------------------------------------------------------------------------------------------------------------

/// The values were computed by an implementation of the algorithms of the standard (the expansion of a seed by std::seed_seq, and std::mt19937_64) that shares no code with the
/// program, and the program's own engine gave the same ones. A uniform start from 0 to 1 is the 53 high bits of each integer of the engine, scaled, so the values are exact.
TEST(RandomFieldTest, TheFirstUniformValuesOfAStreamAreTheOnesThatTheEngineOfTheStandardGives) {
    const RandomStart unit = RandomStart::uniform(0.0, 1.0);
    EXPECT_EQ(drawn(unit, 0, 3), (std::vector<double>{0x1.8f8b32f23abbp-3, 0x1.b440be3f438c7p-1, 0x1.4305e64216f02p-1}));
    EXPECT_EQ(drawn(unit, 1, 3), (std::vector<double>{0x1.7c76aed8cfadcp-2, 0x1.df5a63e7a1498p-4, 0x1.af21b5cc358cp-2}));
    EXPECT_EQ(drawn(unit, 4, 3), (std::vector<double>{0x1.0d2d8f752cbb8p-1, 0x1.adad4bf203d5dp-1, 0x1.cc611e78e95f9p-1}));
}

TEST(RandomFieldTest, TheFirstGaussianValuesOfAStreamAreTheOnesThatTheTransformGives) {
    const std::vector<double> values = drawn(RandomStart::gaussian(0.0, 1.0), 0, 3);
    EXPECT_NEAR(values[0], 0.39410137380001448, 1e-13);
    EXPECT_NEAR(values[1], 0.17772745222867789, 1e-13);
    EXPECT_NEAR(values[2], -0.022871393214082377, 1e-13);
}

// ------------------------------------------------------------------------------------------------------------------
// Uniform values
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomFieldTest, UniformValuesLieBetweenTheLowAndTheHigh) {
    for (const RandomStart& start : {RandomStart::uniform(-1e-6, 1e-6), RandomStart::uniform(5.0, 5.5), RandomStart::uniform(-1e300, 1e300), RandomStart::uniform(-3.0, -2.0)}) {
        SCOPED_TRACE(start.text());
        const std::vector<double> values = drawn(start, 0, 50000);
        EXPECT_GE(*std::min_element(values.begin(), values.end()), start.low());
        EXPECT_LE(*std::max_element(values.begin(), values.end()), start.high());
    }
}

TEST(RandomFieldTest, UniformValuesSpreadEvenlyOverTheRange) {
    const RandomStart start = RandomStart::uniform(-2.0, 4.0);
    const std::vector<double> values = drawn(start, 0, kMany);
    const double center = meanOf(values);
    EXPECT_NEAR(center, 1.0, 5.0 * 6.0 / std::sqrt(12.0 * (double)kMany));
    EXPECT_NEAR(varianceAround(values, center), 36.0 / 12.0, 0.02 * 36.0 / 12.0);
    std::vector<size_t> perTenth(10, 0);
    for (const double value : values) ++perTenth[std::min<size_t>(9, (size_t)((value + 2.0) / 0.6))];
    for (const size_t count : perTenth) EXPECT_NEAR((double)count, (double)kMany / 10.0, 6.0 * std::sqrt((double)kMany * 0.1 * 0.9));
}

TEST(RandomFieldTest, ALowEqualToTheHighGivesThatValueEverywhere) {
    for (const double value : drawn(RandomStart::uniform(0.3, 0.3), 0, 1000)) EXPECT_EQ(value, 0.3);
}

// ------------------------------------------------------------------------------------------------------------------
// Gaussian values
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomFieldTest, GaussianValuesHaveTheMeanAndTheStandardDeviationAsked) {
    const RandomStart start = RandomStart::gaussian(3.0, 0.5);
    const std::vector<double> values = drawn(start, 0, kMany);
    const double center = meanOf(values);
    EXPECT_NEAR(center, 3.0, 5.0 * 0.5 / std::sqrt((double)kMany));
    EXPECT_NEAR(varianceAround(values, center), 0.25, 0.02 * 0.25);
}

TEST(RandomFieldTest, AboutTwoThirdsOfTheGaussianValuesLieWithinOneStandardDeviationOfTheMeanAndAlmostNoneBeyondFour) {
    const std::vector<double> values = drawn(RandomStart::gaussian(0.0, 1.0), 0, kMany);
    const auto within = [&](double limit) { return (double)std::count_if(values.begin(), values.end(), [&](double value) { return std::abs(value) < limit; }) / (double)kMany; };
    EXPECT_NEAR(within(1.0), 0.6827, 0.01);
    EXPECT_NEAR(within(2.0), 0.9545, 0.005);
    EXPECT_GT(within(4.0), 0.9995);
}

TEST(RandomFieldTest, ABellCurveIsSymmetricAboutItsMean) {
    const std::vector<double> values = drawn(RandomStart::gaussian(0.0, 1.0), 0, kMany);
    const double above = (double)std::count_if(values.begin(), values.end(), [](double value) { return value > 0.0; });
    EXPECT_NEAR(above / (double)kMany, 0.5, 0.01);
}

TEST(RandomFieldTest, AStandardDeviationOfZeroGivesTheMeanEverywhere) {
    for (const double value : drawn(RandomStart::gaussian(-0.75, 0.0), 0, 1000)) EXPECT_EQ(value, -0.75);
}

TEST(RandomFieldTest, NoGaussianValueReachesTheLargestMagnitudeThatTheStartPromises) {
    const RandomStart start = RandomStart::gaussian(0.0, 1.0);
    const std::vector<double> values = drawn(start, 0, 1000000);
    const double largest = std::max(std::abs(*std::min_element(values.begin(), values.end())), std::abs(*std::max_element(values.begin(), values.end())));
    EXPECT_LT(largest, random_field::largestMagnitudeThatCanBeDrawn(start));
    EXPECT_TRUE(std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); }));
}

// ------------------------------------------------------------------------------------------------------------------
// The largest magnitude, and the precision
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomFieldTest, TheLargestMagnitudeOfAUniformStartIsTheLargerEndAndOfAGaussianStartNineDeviationsFromTheMean) {
    EXPECT_EQ(random_field::largestMagnitudeThatCanBeDrawn(RandomStart::uniform(-3.0, 2.0)), 3.0);
    EXPECT_EQ(random_field::largestMagnitudeThatCanBeDrawn(RandomStart::uniform(1.0, 2.5)), 2.5);
    EXPECT_EQ(random_field::largestMagnitudeThatCanBeDrawn(RandomStart::gaussian(-1.0, 0.5)), 5.5);
    EXPECT_EQ(random_field::largestMagnitudeThatCanBeDrawn(RandomStart::gaussian(2.0, 0.0)), 2.0);
}

TEST(RandomFieldTest, SinglePrecisionValuesAreTheDoublePrecisionValuesRounded) {
    for (const RandomStart& start : {RandomStart::uniform(-1.0, 1.0), RandomStart::gaussian(0.0, 1e-5)}) {
        SCOPED_TRACE(start.text());
        const std::vector<double> wide = drawn(start, 2, 5000);
        const std::vector<float> narrow = random_field::draw<float>(start, kSeed, 2, 5000);
        ASSERT_EQ(narrow.size(), wide.size());
        for (size_t i = 0; i < wide.size(); ++i) EXPECT_EQ(narrow[i], (float)wide[i]) << i;
    }
}
