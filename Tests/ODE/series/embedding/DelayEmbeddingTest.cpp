/**
 * @file DelayEmbeddingTest.cpp
 * @brief GoogleTest verification of the thinning and normalising of a recorded signal into delay vectors. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <cmath>

#include "ODE/series/embedding/DelayEmbedding.h"
#include "common/TestSignals.h"

using namespace series;
using namespace test_signals;

namespace {

/// @return An embedding of the Lorenz x signal with the delay and the limits given.
DelayEmbedding lorenzEmbedding(double delayTime, size_t maxPoints, double samplesPerDelay) {
    const RecordedSeries& lorenz = sharedLorenz();
    const SignalScales scales = findScales(lorenz.signal(0), lorenz.step());
    return makeEmbedding(lorenz.signal(0), lorenz.step(), scales, {delayTime, samplesPerDelay, 8, maxPoints, 3.0});
}

}  // namespace

/// The thinned signal has zero mean and unit standard deviation, whatever the signal's own scale was.
TEST(DelayEmbeddingTest, TheThinnedSignalIsNormalised) {
    const DelayEmbedding e = lorenzEmbedding(0.45, 1000000, 10);
    double sum = 0, squares = 0;
    for (float v : e.z) { sum += v; squares += static_cast<double>(v) * v; }
    EXPECT_NEAR(sum / static_cast<double>(e.z.size()), 0.0, 1e-4);
    EXPECT_NEAR(squares / static_cast<double>(e.z.size()), 1.0, 1e-4);
}

/// A delay spans about the number of samples asked for: the stride is the delay divided by the samples per delay, in rows.
TEST(DelayEmbeddingTest, ADelaySpansAboutTheSamplesAskedFor) {
    const DelayEmbedding e = lorenzEmbedding(0.45, 1000000, 10);
    EXPECT_EQ(e.stride, 5u);
    EXPECT_NEAR(e.step, 0.05, 1e-12);
    EXPECT_EQ(e.delay, 9u);
    EXPECT_EQ(e.vectors(), e.z.size() - 7 * e.delay);
}

/// The Theiler window is at least as long as one vector, so that a vector is never paired with one that shares its samples.
TEST(DelayEmbeddingTest, TheTheilerWindowCoversTheLengthOfAVector) {
    const DelayEmbedding e = lorenzEmbedding(0.45, 1000000, 10);
    EXPECT_GE(e.theiler, 7 * e.delay);
}

/// A cap on the number of samples raises the stride, but never so far that a delay spans fewer than four samples.
TEST(DelayEmbeddingTest, ACapOnThePointsRaisesTheStrideWithinLimits) {
    const DelayEmbedding capped = lorenzEmbedding(0.45, 20000, 10);
    EXPECT_EQ(capped.stride, 5u) << "100000 rows over 20000 points is a stride of 5 already";
    const DelayEmbedding harder = lorenzEmbedding(0.45, 10000, 10);
    EXPECT_EQ(harder.stride, 10u);
    EXPECT_EQ(harder.delay, 5u) << "the delay of 0.45 is 4.5 samples of 0.1, rounded";
    const DelayEmbedding limited = lorenzEmbedding(0.45, 1000, 10);
    EXPECT_EQ(limited.stride, 11u) << "never coarser than four samples to a delay";
    EXPECT_EQ(limited.z.size(), 1000u) << "and then only the first points are kept";
}

/// A record too short for even a few vectors of the largest dimension is refused.
TEST(DelayEmbeddingTest, ARecordThatIsTooShortIsRefused) {
    const RecordedSeries sine = sineSeries(2000, 0.01, 7.0);
    const SignalScales scales = findScales(sine.signal(0), 0.01);
    EXPECT_THROW(makeEmbedding(sine.signal(0), 0.01, scales, {6.0, 10, 8, 100000, 3.0}), UnsuitableSignal);
}
