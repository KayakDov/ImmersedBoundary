/**
 * @file SignalScalesTest.cpp
 * @brief GoogleTest verification of the time scales that are read from a recorded signal. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <cmath>

#include "ODE/series/embedding/SignalScales.h"
#include "common/TestSignals.h"

using namespace series;
using namespace test_signals;

namespace {
constexpr double kPi = 3.141592653589793;
}

/// The autocorrelation of a sine is a cosine of the lag, whatever the sampling.
TEST(SignalScalesTest, TheAutocorrelationOfASineIsACosine) {
    std::vector<double> z(4000);
    for (size_t k = 0; k < z.size(); ++k) z[k] = std::sin(2 * kPi * static_cast<double>(k) / 50.0);
    const std::vector<double> rho = autocorrelation(z, 30);
    for (size_t lag = 0; lag < rho.size(); ++lag) EXPECT_NEAR(rho[lag], std::cos(2 * kPi * static_cast<double>(lag) / 50.0), 0.02) << lag;
}

/// The autocorrelation stops after the first lag at which it is negative: nothing later is needed to find the zero.
TEST(SignalScalesTest, TheAutocorrelationStopsAfterItsFirstNegativeLag) {
    std::vector<double> z(4000);
    for (size_t k = 0; k < z.size(); ++k) z[k] = std::sin(2 * kPi * static_cast<double>(k) / 50.0);
    const std::vector<double> rho = autocorrelation(z, 1000);
    ASSERT_GT(rho.size(), 2u);
    EXPECT_LT(rho.back(), 0.0);
    EXPECT_GE(rho[rho.size() - 2], 0.0);
}

/// A crossing is found between the two samples that straddle the level, at the fraction of the way that the line through them gives.
TEST(SignalScalesTest, FindsACrossingBetweenSamples) {
    bool found = false;
    EXPECT_DOUBLE_EQ(firstCrossing({1.0, 0.5, 0.0}, 0.25, found), 1.5);
    EXPECT_TRUE(found);
    firstCrossing({1.0, 0.9, 0.8}, 0.25, found);
    EXPECT_FALSE(found);
}

/// For a sine of period P the autocorrelation falls to 1/e after P acos(1/e) / 2 pi = 0.190 P and reaches zero after P/4.
TEST(SignalScalesTest, TheScalesOfASineAreThoseOfACosine) {
    const RecordedSeries sine = sineSeries(60000, 0.01, 7.0);
    const SignalScales scales = findScales(sine.signal(0), sine.step());
    EXPECT_NEAR(scales.decorrelationTime, 7.0 * std::acos(std::exp(-1.0)) / (2 * kPi), 0.03);
    EXPECT_TRUE(scales.crossesZero);
    EXPECT_NEAR(scales.firstZeroTime, 7.0 / 4, 0.03);
    EXPECT_NEAR(scales.deviation, 1 / std::sqrt(2.0), 1e-3);
}

/// The scale is the same whether the signal is recorded every 0.01 or every 0.002: it is a property of the signal.
TEST(SignalScalesTest, TheScaleDoesNotDependOnHowOftenTheSignalIsRecorded) {
    const RecordedSeries coarse = sineSeries(50000, 0.01, 7.0), fine = sineSeries(250000, 0.002, 7.0);
    EXPECT_NEAR(findScales(coarse.signal(0), coarse.step()).decorrelationTime, findScales(fine.signal(0), fine.step()).decorrelationTime, 0.02);
}

/// The Lorenz signal x decorrelates after about 0.3 time units, far sooner than it first crosses zero.
TEST(SignalScalesTest, LorenzDecorrelatesLongBeforeItCrossesZero) {
    const SignalScales scales = findScales(sharedLorenz().signal(0), 0.01);
    EXPECT_GT(scales.decorrelationTime, 0.2);
    EXPECT_LT(scales.decorrelationTime, 0.45);
    EXPECT_GT(scales.firstZeroTime, 5 * scales.decorrelationTime);
}

/// White noise decorrelates within a sample.
TEST(SignalScalesTest, NoiseDecorrelatesWithinASample) {
    const RecordedSeries noise = noiseSeries(50000, 0.01, 3);
    EXPECT_LT(findScales(noise.signal(0), 0.01).decorrelationTime, 0.01);
}

/// A constant signal, a signal that is too short and a signal that only drifts are refused, each with its own reason.
TEST(SignalScalesTest, RefusesASignalThatHasNoScale) {
    const RecordedSeries constant = sampled([](double, size_t) { return 3.0; }, 5000, 0.01);
    EXPECT_THROW(findScales(constant.signal(0), 0.01), UnsuitableSignal);
    const RecordedSeries drift = sampled([](double t, size_t) { return 0.001 * t; }, 100000, 0.01);
    EXPECT_THROW(findScales(drift.signal(0), 0.01), UnsuitableSignal);
    EXPECT_THROW(findScales(std::vector<double>(100, 1.0), 0.01), UnsuitableSignal);
}
