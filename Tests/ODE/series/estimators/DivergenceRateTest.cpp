/**
 * @file DivergenceRateTest.cpp
 * @brief GoogleTest verification of the largest Lyapunov exponent read from how neighbouring orbits part in a recorded signal. The
 * exponents of the Lorenz and Roessler systems and of the logistic map are known. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <cmath>

#include "ODE/series/estimators/DivergenceRate.h"
#include "common/TestEmbeddings.h"
#include "common/TestSignals.h"

using namespace series;
using namespace test_signals;

namespace {

/// @return The settings of the fit that these tests use.
DivergenceFitSettings fitSettings() { return {0.7, 0.1, 0.6, 4}; }

/// @return A curve that starts at ln 0.01, rises at `rate` per unit of time and stops at ln 1, in steps of 0.05.
DivergenceCurve riseThenStop(double rate) {
    DivergenceCurve curve{3, 100, {}, {}};
    for (size_t k = 0; k <= 300; ++k) {
        curve.time.push_back(0.05 * static_cast<double>(k));
        curve.meanLn.push_back(std::min(std::log(0.01) + rate * curve.time.back(), 0.0));
    }
    return curve;
}

/// @return The fit of the divergence of a signal in vectors of `dimension`, with the delay 1.5 decorrelation times.
DivergenceFit fitOf(const RecordedSeries& s, size_t column, size_t dimension) {
    const DelayEmbedding e = embeddingOf(s, column, 8, 40000);
    return fitDivergence(divergenceCurve(e, dimension, 2000, std::min<size_t>(20 * e.delay, 400), 2), fitSettings());
}

}  // namespace

/// A curve that rises in a straight line and then stops gives the slope of the straight part.
TEST(DivergenceRateTest, ReadsTheSlopeOfAStraightRise) {
    const DivergenceFit fit = fitDivergence(riseThenStop(0.5), fitSettings());
    ASSERT_TRUE(fit.found);
    EXPECT_NEAR(fit.rate, 0.5, 1e-9);
    EXPECT_NEAR(fit.rise, std::log(100.0), 1e-9);
}

/// A curve that does not rise by enough has no exponent to read: that is what motion that is not chaotic looks like.
TEST(DivergenceRateTest, AFlatCurveHasNoRise) {
    DivergenceCurve flat = riseThenStop(0.5);
    for (double& v : flat.meanLn) v = -3.0 + 0.0001 * v;
    EXPECT_FALSE(fitDivergence(flat, fitSettings()).found);
}

/// A curve that jumps to its top in a step or two has no straight part: that is what noise looks like.
TEST(DivergenceRateTest, ACurveThatJumpsHasNoStraightPart) {
    DivergenceCurve jump{3, 100, {}, {}};
    for (size_t k = 0; k <= 100; ++k) { jump.time.push_back(0.05 * static_cast<double>(k)); jump.meanLn.push_back(k == 0 ? -4.0 : -0.2); }
    const DivergenceFit fit = fitDivergence(jump, fitSettings());
    EXPECT_FALSE(fit.found);
    EXPECT_GT(fit.rise, 3.0);
}

/// A fit between two given times uses just those samples.
TEST(DivergenceRateTest, FitsBetweenGivenSamples) {
    DivergenceCurve curve = riseThenStop(0.5);
    for (size_t k = 100; k <= 200; ++k) curve.meanLn[k] = curve.meanLn[100] + 1.0 * (curve.time[k] - curve.time[100]);
    const DivergenceFit fit = fitDivergenceBetween(curve, 110, 190);
    ASSERT_TRUE(fit.found);
    EXPECT_NEAR(fit.rate, 1.0, 1e-9);
    EXPECT_FALSE(fitDivergenceBetween(curve, 110, 112).found);
}

/// The largest Lyapunov exponent of the Lorenz system is 0.9056 (Sprott), which the signal x gives to within ten percent.
TEST(DivergenceRateTest, LorenzExponent) {
    const DivergenceFit fit = fitOf(sharedLorenz(), 0, 3);
    ASSERT_TRUE(fit.found);
    EXPECT_NEAR(fit.rate, 0.9056, 0.1);
}

/// The same for the signal z, which looks quite different from x.
TEST(DivergenceRateTest, LorenzExponentFromTheOtherSignals) {
    for (size_t column : {1u, 2u}) {
        const DivergenceFit fit = fitOf(sharedLorenz(), column, 4);
        ASSERT_TRUE(fit.found) << column;
        EXPECT_NEAR(fit.rate, 0.9056, 0.15) << column;
    }
}

/// The largest Lyapunov exponent of the Roessler system is 0.0714, which the signal x gives to within twenty percent.
TEST(DivergenceRateTest, RoesslerExponent) {
    const DivergenceFit fit = fitOf(sharedRoessler(), 0, 3);
    ASSERT_TRUE(fit.found);
    EXPECT_NEAR(fit.rate, 0.0714, 0.015);
}

/// Periodic and quasi-periodic motion do not part exponentially: the curve does not rise enough to have a fit.
TEST(DivergenceRateTest, RegularMotionHasNoExponent) {
    const DivergenceFit sine = fitOf(sineSeries(100000, 0.01, 7.123456789), 0, 3);
    EXPECT_FALSE(sine.found);
    EXPECT_LT(sine.rise, 0.7);
    const DivergenceFit torus = fitOf(twoFrequencySeries(100000, 0.01, 7.123456789), 0, 5);
    EXPECT_FALSE(torus.found);
    EXPECT_LT(torus.rise, 0.7);
}

/// Noise parts at once: there is a rise, but no straight part to read an exponent from.
TEST(DivergenceRateTest, NoiseHasNoStraightPart) {
    const DivergenceFit noise = fitOf(noiseSeries(100000, 0.01, 9), 0, 4);
    EXPECT_FALSE(noise.found);
    EXPECT_GT(noise.rise, 0.7);
}

/// The logistic map x -> 4 x (1 - x) has the exponent ln 2 per step, exactly: a check that the time of the curve is in the units of the file.
TEST(DivergenceRateTest, LogisticMapExponentIsLnTwoPerStep) {
    double x = 0.3141592;
    const RecordedSeries logistic = sampled([&](double, size_t) { const double value = x; x = 4 * x * (1 - x); return value; }, 60000, 1.0);
    const DivergenceFit fit = fitOf(logistic, 0, 2);
    ASSERT_TRUE(fit.found);
    EXPECT_NEAR(fit.rate, std::log(2.0), 0.1);
}

/// The curve does not depend on how many threads make it.
TEST(DivergenceRateTest, TheThreadsDoNotChangeTheCurve) {
    const DelayEmbedding e = embeddingOf(sharedLorenz(), 0, 8, 20000);
    const DivergenceCurve one = divergenceCurve(e, 3, 500, 60, 1), three = divergenceCurve(e, 3, 500, 60, 3);
    ASSERT_EQ(one.meanLn.size(), three.meanLn.size());
    for (size_t k = 0; k < one.meanLn.size(); ++k) EXPECT_NEAR(one.meanLn[k], three.meanLn[k], 1e-12) << k;
}
