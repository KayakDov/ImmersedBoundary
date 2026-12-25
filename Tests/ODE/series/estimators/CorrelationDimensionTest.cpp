/**
 * @file CorrelationDimensionTest.cpp
 * @brief GoogleTest verification of the correlation dimension of a recorded signal: the counting of pairs against distributions whose
 * answer is known exactly, the finding of the scaling region against sums made to have a given power law, and the whole estimate on
 * signals whose dimension is known. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "ODE/series/estimators/CorrelationDimension.h"
#include "common/TestEmbeddings.h"
#include "common/TestSignals.h"

using namespace series;
using namespace test_signals;

namespace {

constexpr double kSqrt12 = 3.4641016151377544;

/// @return An embedding of `n` independent samples uniform on an interval of unit variance, which has `dimension` coordinates a vector.
DelayEmbedding uniformEmbedding(size_t n, size_t dimension, size_t theiler, unsigned seed) {
    std::mt19937_64 engine(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<float> z(n);
    for (float& v : z) v = static_cast<float>((uniform(engine) - 0.5) * kSqrt12);
    return embeddingOfSamples(std::move(z), dimension, 1, theiler);
}

/// @return The fraction of pairs whose distance is below the upper edge of bin b, in dimension m.
double fractionBelow(const CorrelationSums& sums, size_t m, size_t b) {
    std::uint64_t within = 0;
    for (size_t k = 0; k <= b; ++k) within += sums.counts[(m - 1) * kBins + k];
    return static_cast<double>(within) / static_cast<double>(sums.pairs);
}

/// @return The distance at the upper edge of bin b.
double radiusAt(size_t b) { return binUpperRadius(b); }

/// @return The bin whose upper edge is the first at or above distance r.
size_t binAbove(double r) {
    size_t b = 0;
    while (radiusAt(b) < r) ++b;
    return b;
}

/// @return Sums made by hand, whose pairs within distance r are (r / r0)^d[m - 1] of `pairs`, for r up to r0.
CorrelationSums powerLawSums(const std::vector<double>& dimensions, double r0, double pairs) {
    CorrelationSums sums(dimensions.size());
    sums.pairs = static_cast<std::uint64_t>(pairs);
    for (size_t m = 1; m <= dimensions.size(); ++m) {
        long long previous = 0;
        for (size_t b = 0; b < kBins && radiusAt(b) < r0; ++b) {
            const long long within = std::llround(pairs * std::pow(radiusAt(b) / r0, dimensions[m - 1]));
            sums.counts[(m - 1) * kBins + b] = static_cast<std::uint64_t>(within - previous);
            previous = within;
        }
    }
    return sums;
}

/// @return The settings of the search for the scaling region that these tests use.
ScalingSettings scalingSettings() { return {1000, 0.05, 8, 12, 0.5, 0.05, 0.2}; }

}  // namespace

/// For points uniform on an interval the fraction of pairs closer than r is 2s - s^2, with s = r over the length of the interval.
TEST(CorrelationDimensionTest, CountsThePairsOfAUniformIntervalAsTheirDistributionSays) {
    const DelayEmbedding e = uniformEmbedding(3000, 1, 0, 11);
    const CorrelationSums sums = countPairs(e, 3000, 1.0, 2);
    for (double r : {0.05, 0.1, 0.2, 0.4, 0.8}) {
        const size_t b = binAbove(r);
        const double s = radiusAt(b) / kSqrt12;
        EXPECT_NEAR(fractionBelow(sums, 1, b), 2 * s - s * s, 0.02 * (2 * s - s * s)) << "r = " << r;
    }
}

/// For vectors of two independent coordinates uniform on an interval the fraction of pairs closer than r in the plane is
/// pi s^2 - 8/3 s^3 + s^4/2, so the second dimension is counted, with the delay between the coordinates.
TEST(CorrelationDimensionTest, CountsThePairsOfAUniformSquareAsTheirDistributionSays) {
    DelayEmbedding e = uniformEmbedding(4000, 2, 1, 12);
    const CorrelationSums sums = countPairs(e, 4000, 1.0, 2);
    for (double r : {0.05, 0.1, 0.2, 0.4, 0.8}) {
        const size_t b = binAbove(r);
        const double s = radiusAt(b) / kSqrt12;
        const double expected = 3.141592653589793 * s * s - 8.0 / 3.0 * s * s * s + 0.5 * s * s * s * s;
        EXPECT_NEAR(fractionBelow(sums, 2, b), expected, 0.03 * expected) << "r = " << r;
    }
}

/// The pairs counted are all those that are more than the Theiler window apart, no more and no fewer.
TEST(CorrelationDimensionTest, SkipsThePairsInsideTheTheilerWindow) {
    const DelayEmbedding e = uniformEmbedding(60, 1, 4, 13);
    std::uint64_t expected = 0;
    for (size_t i = 0; i < 60; ++i)
        for (size_t j = 0; j < 60; ++j) if ((i > j ? i - j : j - i) > 4) ++expected;
    EXPECT_EQ(countPairs(e, 60, 1.0, 1).pairs, expected);
}

/// The sums come out the same whatever the number of threads that make them.
TEST(CorrelationDimensionTest, TheThreadsDoNotChangeTheCounts) {
    const DelayEmbedding e = uniformEmbedding(2000, 3, 5, 14);
    const CorrelationSums one = countPairs(e, 500, 1.0, 1), four = countPairs(e, 500, 1.0, 4);
    EXPECT_EQ(one.pairs, four.pairs);
    EXPECT_EQ(one.counts, four.counts);
}

/// A sum made to follow r^d is read back as the dimension d, for several d at once.
TEST(CorrelationDimensionTest, ReadsThePowerOfASum) {
    const CorrelationSums sums = powerLawSums({1.0, 2.0, 2.5, 3.0}, 1.0, 1e10);
    const std::vector<DimensionAtEmbedding> found = correlationDimensions(sums, scalingSettings());
    ASSERT_EQ(found.size(), 4u);
    const double expected[] = {1.0, 2.0, 2.5, 3.0};
    for (size_t m = 0; m < 4; ++m) {
        ASSERT_TRUE(found[m].found) << m;
        EXPECT_NEAR(found[m].dimension, expected[m], 0.02) << m;
        EXPECT_LT(found[m].spread, 0.05) << m;
    }
}

/// Pairs that are exactly at distance zero, as the repeats of a periodic orbit are, add the same amount to the sum at every distance. The
/// sum is flat where that amount is the larger, and the scaling region is found above it, where the sum rises again.
TEST(CorrelationDimensionTest, AFlatStretchIsNotAScalingRegion) {
    const double pairs = 1e10, offset = 1e-3;
    CorrelationSums sums(1);
    sums.pairs = static_cast<std::uint64_t>(pairs);
    long long previous = 0;
    for (size_t b = 0; b < kBins && binUpperRadius(b) < 1.0; ++b) {
        const long long within = std::llround(pairs * (offset + binUpperRadius(b) * binUpperRadius(b)));
        sums.counts[b] = static_cast<std::uint64_t>(within - previous);
        previous = within;
    }
    const DimensionAtEmbedding found = correlationDimensions(sums, scalingSettings()).front();
    ASSERT_TRUE(found.found);
    EXPECT_GT(found.dimension, 1.5) << "the flat stretch has slope near 0, and the sum approaches slope 2 only slowly above it";
    EXPECT_LT(found.dimension, 2.1);
    EXPECT_GT(found.radiusLow, 0.035) << "the region is above the flat stretch, which ends near 0.03";
}

/// With too few pairs no scaling region is claimed.
TEST(CorrelationDimensionTest, TooFewPairsGiveNoScalingRegion) {
    const CorrelationSums sums = powerLawSums({2.0}, 1.0, 500);
    EXPECT_FALSE(correlationDimensions(sums, scalingSettings()).front().found);
}

namespace {
/// @return A scaling region that was found, at embedding dimension `m`, with the mean slope `d`.
DimensionAtEmbedding at(size_t m, double d) { return {m, true, d, 0.01, 0.1, 0.2, 1e-4, 1e-3}; }
}

/// The dimension is saturated from the first dimension of the vectors at which it stays within the tolerance for three in a row.
TEST(CorrelationDimensionTest, SaturationIsWhereTheDimensionStopsGrowing) {
    const std::vector<DimensionAtEmbedding> values = {at(1, 1.0), at(2, 1.7), at(3, 2.05), at(4, 2.1), at(5, 2.0), at(6, 2.1), at(7, 2.05)};
    const DimensionVerdict v = saturation(values, 0.2);
    ASSERT_TRUE(v.saturated);
    EXPECT_EQ(v.embeddingDimension, 3u);
    EXPECT_NEAR(v.dimension, 2.06, 0.02);
    EXPECT_NEAR(v.spread, 0.05, 1e-9);
}

/// A dimension that grows by one with every dimension of the vectors, as it does for noise, never saturates.
TEST(CorrelationDimensionTest, GrowthIsNotSaturation) {
    const std::vector<DimensionAtEmbedding> values = {at(1, 1.0), at(2, 2.0), at(3, 3.0), at(4, 4.0), at(5, 4.9), at(6, 5.8)};
    EXPECT_FALSE(saturation(values, 0.2).saturated);
}

/// A dimension of the vectors with no scaling region interrupts the run of three.
TEST(CorrelationDimensionTest, AMissingValueBreaksTheRun) {
    std::vector<DimensionAtEmbedding> values = {at(1, 1.0), at(2, 2.0), at(3, 2.0), at(4, 2.0), at(5, 2.0)};
    values[3].found = false;
    EXPECT_FALSE(saturation(values, 0.2).saturated);
}

/// The most a record can show is two log10 of the number of independent points in it.
TEST(CorrelationDimensionTest, RuelleLimit) {
    EXPECT_DOUBLE_EQ(ruelleLimit(1000.0), 6.0);
    EXPECT_DOUBLE_EQ(ruelleLimit(0.5), 0.0);
}

namespace {

/// @return The correlation dimensions of a signal by the whole path: scales, embedding, pairs, scaling regions.
std::vector<DimensionAtEmbedding> dimensionsOf(const RecordedSeries& s, size_t column, size_t references) {
    const DelayEmbedding e = embeddingOf(s, column, 8, 40000);
    ScalingSettings settings = scalingSettings();
    settings.minPairs = std::max<std::uint64_t>(settings.minPairs, references);
    return correlationDimensions(countPairs(e, std::min(references, e.vectors()), 1.0, 2), settings);
}

}  // namespace

/// The Lorenz attractor has correlation dimension 2.05 (Grassberger and Procaccia, 1983), which the signal x shows from dimension 3 on.
TEST(CorrelationDimensionTest, LorenzHasDimensionTwoPointZeroFive) {
    const std::vector<DimensionAtEmbedding> found = dimensionsOf(sharedLorenz(), 0, 3000);
    const DimensionVerdict v = saturation(found, 0.2);
    ASSERT_TRUE(v.saturated);
    EXPECT_NEAR(v.dimension, 2.05, 0.15);
    EXPECT_LE(v.embeddingDimension, 4u);
}

/// The Roessler attractor has correlation dimension about 2.0, which the signal x shows too. The bound is for this orbit, which is the same on every computer (TestSignals.cpp): the estimate
/// from another start is 1.87 on average, 1.48 to 2.08 in 200 starts near this one, and 32 of those 200 were not within 0.2 of 2.
TEST(CorrelationDimensionTest, RoesslerHasDimensionAboutTwo) {
    const DimensionVerdict v = saturation(dimensionsOf(sharedRoessler(), 0, 3000), 0.2);
    ASSERT_TRUE(v.saturated);
    EXPECT_NEAR(v.dimension, 2.0, 0.2);
}

/// Motion on a torus, two incommensurate frequencies, has dimension 2, which shows once the vectors are long enough not to cross themselves.
TEST(CorrelationDimensionTest, AQuasiPeriodicSignalHasDimensionTwo) {
    const RecordedSeries torus = twoFrequencySeries(100000, 0.01, 7.123456789);
    const DimensionVerdict v = saturation(dimensionsOf(torus, 0, 3000), 0.2);
    ASSERT_TRUE(v.saturated);
    EXPECT_NEAR(v.dimension, 2.0, 0.25);
}

/// A periodic signal is a closed curve: dimension 1.
TEST(CorrelationDimensionTest, APeriodicSignalHasDimensionOne) {
    const RecordedSeries sine = sineSeries(100000, 0.01, 7.123456789);
    const std::vector<DimensionAtEmbedding> found = dimensionsOf(sine, 0, 3000);
    ASSERT_TRUE(found[3].found);
    EXPECT_NEAR(found[3].dimension, 1.0, 0.35);
}

/// White noise fills whatever space it is given: its dimension is the dimension of the vectors, and never saturates.
TEST(CorrelationDimensionTest, NoiseNeverSaturates) {
    const RecordedSeries noise = noiseSeries(100000, 0.01, 7);
    const std::vector<DimensionAtEmbedding> found = dimensionsOf(noise, 0, 3000);
    EXPECT_FALSE(saturation(found, 0.2).saturated);
    ASSERT_TRUE(found[2].found);
    EXPECT_NEAR(found[2].dimension, 3.0, 0.3);
}
